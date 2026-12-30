"""Synchronous Python game master for private, directed exchanges.

Call start_batch with one private prompt per agent, then run_round with the
experiment's budgets for each round. Only the experiment sees the full result.
Agents receive immutable local observations and should keep no hidden state
between calls. A failed stage aborts the round before game state is committed.
"""

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from typing import Protocol

from jsonschema import Draft202012Validator

from experiments.distributed_eval.contacts import ContactLists

STOP = 'STOP'
MAX_REPLIES = 2


@dataclass(frozen=True)
class Message:
  text: str
  referral: str | None = None


@dataclass(frozen=True)
class Request:
  sender: str
  recipient: str
  message: Message


@dataclass(frozen=True)
class Exchange:
  request: Request
  reply: Message | None


@dataclass(frozen=True)
class PeerObservation:
  """Social facts extracted by the experiment from one received message."""

  expertise: str | None = None
  correction: bool = False


@dataclass(frozen=True)
class PeerHistory:
  peer: str
  sent: int = 0
  answered: int = 0
  exchanges: int = 0
  referrals_received: int = 0
  last_contact: tuple[int, int] = (0, 0)
  expertise: str | None = None
  corrections: int = 0


@dataclass(frozen=True)
class View:
  """One agent's information at the start of a round."""

  agent: str
  batch: int
  round: int
  prompt: str
  budget: int
  contacts: tuple[str, ...]
  history: tuple[PeerHistory, ...]
  task: tuple[Exchange, ...]


class Agent(Protocol):
  """Use the supplied view for each call. Do not cache inboxes in the agent."""

  def choose(self, view: View, menu: tuple[str, ...]) -> str:
    ...

  def request(self, view: View, peer: str) -> Message:
    ...

  def select_replies(
      self, view: View, inbox: tuple[Request, ...]
  ) -> tuple[str, ...]:
    """Return zero to two distinct senders."""

  def reply(self, view: View, request: Request) -> Message:
    ...

  def decide(self, view: View, exchanges: tuple[Exchange, ...]) -> str:
    """Return a JSON object as text."""


@dataclass(frozen=True)
class Choice:
  agent: str
  menu: tuple[str, ...]
  selected: str


@dataclass(frozen=True)
class RoundResult:
  batch: int
  round: int
  choices: tuple[Choice, ...]
  exchanges: tuple[Exchange, ...]
  decisions: dict[str, dict]
  grades: dict[str, object]


def _check_message(view: View, target: str, message: Message) -> None:
  if not isinstance(message, Message) or not isinstance(message.text, str):
    raise ValueError(f'Invalid message from {view.agent}')
  peer = message.referral
  if peer is not None and (peer == target or peer not in view.contacts):
    raise ValueError(f'Invalid referral from {view.agent}: {peer!r}')


def _send(view: View, agent: Agent) -> tuple[list[Choice], list[Request]]:
  choices = []
  requests = []
  remaining = list(view.contacts)
  while remaining and len(requests) < view.budget:
    menu = (*remaining, STOP)
    peer = agent.choose(view, menu)
    if peer not in menu:
      raise ValueError(f'Invalid choice from {view.agent}: {peer!r}')
    choices.append(Choice(view.agent, menu, peer))
    if peer == STOP:
      break
    remaining.remove(peer)
    message = agent.request(view, peer)
    _check_message(view, peer, message)
    requests.append(Request(view.agent, peer, message))
  return choices, requests


def _answer(
    view: View, agent: Agent, inbox: tuple[Request, ...]
) -> dict[str, Message]:
  if not inbox:
    return {}
  selected = agent.select_replies(view, inbox)
  by_sender = {req.sender: req for req in inbox}
  if (
      not isinstance(selected, tuple)
      or len(selected) > MAX_REPLIES
      or any(peer not in by_sender for peer in selected)
      or len(set(selected)) != len(selected)
  ):
    raise ValueError(f'Invalid reply selection from {view.agent}: {selected!r}')
  replies = {}
  for peer in selected:
    message = agent.reply(view, by_sender[peer])
    _check_message(view, peer, message)
    replies[peer] = message
  return replies


def _update_history(
    view: View,
    exchanges: tuple[Exchange, ...],
    observe_peer: Callable[[Message], PeerObservation] | None,
) -> tuple[PeerHistory, ...]:
  history = {entry.peer: entry for entry in view.history}
  for exchange in exchanges:
    req = exchange.request
    outgoing = req.sender == view.agent
    peer = req.recipient if outgoing else req.sender
    received = exchange.reply if outgoing else req.message
    answered = exchange.reply is not None
    old = history.get(peer, PeerHistory(peer))
    observation = (
        observe_peer(received)
        if observe_peer is not None and received is not None
        else PeerObservation()
    )
    history[peer] = replace(
        old,
        sent=old.sent + outgoing,
        answered=old.answered + (outgoing and answered),
        exchanges=old.exchanges + answered,
        referrals_received=old.referrals_received
        + (received is not None and received.referral is not None),
        last_contact=(view.batch, view.round),
        expertise=observation.expertise or old.expertise,
        corrections=old.corrections + observation.correction,
    )
  return tuple(history.values())


def _reject_constant(value: str) -> None:
  raise ValueError(f'Invalid JSON number: {value}')


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
  result = dict(pairs)
  if len(result) != len(pairs):
    raise ValueError('Duplicate fields in JSON decision')
  return result


class GameMaster:
  """Run one stage at a time, with a stable order independent of worker timing."""

  def __init__(
      self,
      agents: Mapping[str, Agent],
      contacts: ContactLists,
      *,
      decision_schema: dict,
      grade: Callable[[View, tuple[Exchange, ...], dict], object],
      workers: int = 1,
      observe_peer: Callable[[Message], PeerObservation] | None = None,
  ):
    if not agents or STOP in agents:
      raise ValueError('Provide agents with IDs distinct from STOP')
    if set(agents) != set(contacts.peers):
      raise ValueError('Agents and contact lists must have identical IDs')
    if type(workers) is not int or workers < 1:
      raise ValueError('workers must be positive')
    Draft202012Validator.check_schema(decision_schema)
    self._validator = Draft202012Validator(decision_schema)
    self._grade = grade
    self._observe_peer = observe_peer
    self._agents = dict(sorted(agents.items()))
    self._contacts = contacts
    self._workers = workers
    self._batch = 0
    self._round = 0
    self._prompts: dict[str, str] = {}
    self._history: dict[str, tuple[PeerHistory, ...]] = {
        name: () for name in self._agents
    }
    self._task: dict[str, tuple[Exchange, ...]] = {}

  def start_batch(self, prompts: Mapping[str, str]) -> None:
    """Replace private data and task memory while retaining social memory."""
    if prompts.keys() != self._agents.keys() or not all(
        isinstance(p, str) for p in prompts.values()
    ):
      raise ValueError('Supply one private prompt per agent')
    self._batch += 1
    self._round = 0
    self._prompts = dict(prompts)
    self._task = {name: () for name in self._agents}

  def run_round(self, budgets: Mapping[str, int]) -> RoundResult:
    """Collect requests, collect replies, validate decisions, then commit."""
    if not self._batch:
      raise RuntimeError('Call start_batch before run_round')
    if budgets.keys() != self._agents.keys() or not all(
        type(b) is int and b >= 0 for b in budgets.values()
    ):
      raise ValueError('Supply one nonnegative integer budget per agent')
    views = {
        name: View(
            name,
            self._batch,
            self._round + 1,
            self._prompts[name],
            budgets[name],
            self._contacts.available(name),
            self._history[name],
            self._task[name],
        )
        for name in self._agents
    }

    # Each map is exhausted before the next stage. Requests stay in sender
    # and draw order even when a later worker finishes first.
    with ThreadPoolExecutor(max_workers=self._workers) as pool:
      sent = list(pool.map(_send, views.values(), self._agents.values()))
      choices = tuple(c for draws, _ in sent for c in draws)
      requests = [req for _, messages in sent for req in messages]
      inboxes = {name: [] for name in views}
      for req in requests:
        inboxes[req.recipient].append(req)
      answers = pool.map(
          _answer,
          views.values(),
          self._agents.values(),
          map(tuple, inboxes.values()),
      )
      replies = dict(zip(views, answers, strict=True))
      exchanges = tuple(
          Exchange(req, replies[req.recipient].get(req.sender))
          for req in requests
      )
      visible = {name: [] for name in views}
      for exchange in exchanges:
        visible[exchange.request.sender].append(exchange)
        visible[exchange.request.recipient].append(exchange)
      local = {name: tuple(items) for name, items in visible.items()}

      def decide(name: str) -> dict:
        raw = self._agents[name].decide(views[name], local[name])
        decision = json.loads(
            raw,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_fields,
        )
        if not isinstance(decision, dict):
          raise ValueError(f'Expected a JSON object from {name}')
        self._validator.validate(decision)
        return decision

      decisions = dict(zip(views, pool.map(decide, views), strict=True))

    grades = {
        name: self._grade(view, local[name], decisions[name])
        for name, view in views.items()
    }
    history = {
        name: _update_history(view, local[name], self._observe_peer)
        for name, view in views.items()
    }
    self._contacts.advance_round(
        referrals=[
            (e.request.sender, e.request.recipient, e.reply.referral)
            for e in exchanges
            if e.reply and e.reply.referral is not None
        ],
        contacted={
            name: {h.peer for h in entries if h.sent}
            for name, entries in history.items()
        },
        requests=[(r.sender, r.recipient) for r in requests],
        request_referrals=[
            (r.sender, r.recipient, r.message.referral)
            for r in requests
            if r.message.referral is not None
        ],
    )
    self._history = history
    self._task = {n: self._task[n] + local[n] for n in views}
    self._round += 1
    return RoundResult(
        self._batch, self._round, choices, exchanges, decisions, grades
    )
