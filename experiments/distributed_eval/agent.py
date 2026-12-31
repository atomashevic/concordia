"""Concordia entities for the synchronous game master.

The runner owns committed history. Every model call gets a fresh projection
of its starting view plus only the inputs for that action. No call reads the
agent's logs or an earlier action's prompt.
"""

from collections.abc import Callable, Mapping
from dataclasses import asdict
import json

from concordia.agents.entity_agent_with_logging import EntityAgentWithLogging
from concordia.language_model.language_model import LanguageModel
from concordia.typing import entity
from concordia.typing import entity_component
from experiments.distributed_eval.records import record_action
from experiments.distributed_eval.runner import (
    Exchange,
    MAX_REPLIES,
    Message,
    Request,
    STOP,
    View,
)


def _json(data: object) -> str:
  return json.dumps(data, ensure_ascii=False, separators=(',', ':'))


class BoundedMemory(entity_component.ContextComponent):
  """Render a fixed window of prior exchanges and one history per known peer."""

  def __init__(
      self,
      *,
      recent_limit: int,
      group_labels: Mapping[str, str] | None,
      summarize: Callable[[tuple[Exchange, ...]], str] | None,
  ):
    if type(recent_limit) is not int or recent_limit < 0:
      raise ValueError('recent_limit must be a nonnegative integer')
    self._limit = recent_limit
    self._groups = group_labels
    self._summarize = summarize
    self._snapshot = ''

  def load(self, view: View) -> None:
    if view.agent != self.get_entity().name:
      raise ValueError('View belongs to another agent')
    recent = view.task[-self._limit :] if self._limit else ()
    self._snapshot = _json({
        'agent': view.agent,
        'batch': view.batch,
        'round': view.round,
        'budget': view.budget,
        'contacts': view.contacts,
        'history': [asdict(h) for h in view.history],
        'private': view.prompt,
        'evidence': self._summarize(view.task) if self._summarize else '',
        'recent': [asdict(e) for e in recent],
    })

  def pre_act(self, action_spec: entity.ActionSpec) -> str:
    del action_spec
    if not self._snapshot:
      raise RuntimeError('Load a private view before acting')
    if self._groups is None:
      return self._snapshot
    data = json.loads(self._snapshot)
    data['groups'] = {peer: self._groups[peer] for peer in data['contacts']}
    return _json(data)

  def get_state(self) -> entity_component.ComponentState:
    return {'snapshot': self._snapshot}

  def set_state(self, state: entity_component.ComponentState) -> None:
    snapshot = state['snapshot']
    if not isinstance(snapshot, str) or (
        snapshot and json.loads(snapshot)['agent'] != self.get_entity().name
    ):
      raise ValueError('Invalid memory snapshot for this agent')
    self._snapshot = snapshot


class DirectAct(
    entity_component.ActingComponent, entity_component.ComponentWithLogging
):
  """Use the model's choice directly. Keep diagnostics out of agent memory."""

  def __init__(self, model: LanguageModel, decision_schema: dict):
    super().__init__()
    self._model = model
    self._schema = decision_schema

  def get_action_attempt(
      self,
      context: entity_component.ComponentContextMapping,
      action_spec: entity.ActionSpec,
  ) -> str:
    prompt = context['memory'] + '\n' + action_spec.call_to_action
    log = {'action': action_spec.tag}
    if action_spec.output_type == entity.OutputType.CHOICE:
      menu = action_spec.options
      index, answer, info = self._model.sample_choice(prompt, menu)
      if not 0 <= index < len(menu) or menu[index] != answer:
        raise ValueError('Choice index and selected option disagree')
      log.update(menu=menu, info=dict(info))
    elif action_spec.output_type == entity.OutputType.FREE:
      limit = 60 if action_spec.tag in ('request', 'reply') else 1024
      if hasattr(self._model, 'sample_with_info'):
        schema = self._schema if action_spec.tag == 'decide' else None
        answer, log['info'] = self._model.sample_with_info(
            prompt, max_tokens=limit, schema=schema
        )
      else:
        answer = self._model.sample_text(prompt, max_tokens=limit)
    else:
      raise ValueError(f'Unsupported action: {action_spec.output_type}')
    self._logging_channel({**log, 'response': answer})
    return answer

  def get_state(self) -> entity_component.ComponentState:
    # The model is injected at construction. No prior action is replayed.
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    if state:
      raise ValueError('DirectAct has no persistent action state')


def _message(text: str) -> Message:
  """Parse an optional final referral line without scanning quoted prose."""
  body, _, last = text.rstrip().rpartition('\n')
  if last.startswith('refer:'):
    return Message(body.rstrip(), last.removeprefix('refer:').strip())
  return Message(text)


class ConcordiaAgent(EntityAgentWithLogging):
  """Implement the runner's Agent protocol with Concordia action specs."""

  def __init__(
      self,
      name: str,
      model: LanguageModel,
      *,
      decision_schema: dict,
      group_labels: Mapping[str, str] | None = None,
      recent_limit: int = 4,
      allow_referrals: bool = True,
      summarize: Callable[[tuple[Exchange, ...]], str] | None = None,
  ):
    self._schema = decision_schema
    self._model = model
    self._allow_referrals = allow_referrals
    self._memory = BoundedMemory(
        recent_limit=recent_limit,
        group_labels=group_labels,
        summarize=summarize,
    )
    super().__init__(
        agent_name=name,
        act_component=DirectAct(model, decision_schema),
        context_components={'memory': self._memory},
    )

  def record_config(self):
    return dict(
        model=type(self._model).__qualname__,
        settings=self._model.record_config()
        if hasattr(self._model, 'record_config')
        else {},
        groups=self._memory._groups,
        recent_limit=self._memory._limit,
        **({} if self._allow_referrals else dict(allow_referrals=False)),
        schema=self._schema,
    )

  def _ask(
      self,
      view: View,
      action: str,
      instruction: str,
      *,
      menu: tuple[str, ...] = (),
      **data,
  ) -> str:
    self._memory.load(view)
    payload = {'action': action, 'instruction': instruction, **data}
    if menu:
      spec = entity.choice_action_spec(
          call_to_action=_json({**payload, 'menu': menu}),
          options=menu,
          tag=action,
      )
    else:
      spec = entity.free_action_spec(call_to_action=_json(payload), tag=action)
    answer = self.act(spec)
    record_action(self)
    return answer

  def choose(self, view: View, menu: tuple[str, ...]) -> str:
    # Each prior request removes one peer. STOP stays on the menu.
    sent = len(view.contacts) - (len(menu) - 1)
    return self._ask(
        view,
        'choose',
        'Choose a peer to contact or STOP.',
        menu=menu,
        remaining=view.budget - sent,
    )

  def _message_instruction(self, instruction):
    if self._allow_referrals:
      return instruction + ' Optionally end with a separate line "refer: ID".'
    return instruction + ' Use one line of plain text without referrals.'

  def _parse_message(self, text):
    return _message(text) if self._allow_referrals else Message(text)

  def request(self, view: View, peer: str) -> Message:
    return self._parse_message(
        self._ask(
            view,
            'request',
            self._message_instruction('Write a private request.'),
            recipient=peer,
        )
    )

  def select_replies(
      self, view: View, inbox: tuple[Request, ...]
  ) -> tuple[str, ...]:
    remaining = [r.sender for r in inbox]
    selected = []
    while remaining and len(selected) < MAX_REPLIES:
      peer = self._ask(
          view,
          'select_replies',
          'Choose a sender to answer or STOP.',
          menu=(*remaining, STOP),
          inbox=[asdict(r) for r in inbox],
          remaining=MAX_REPLIES - len(selected),
      )
      if peer == STOP:
        break
      selected.append(peer)
      remaining.remove(peer)
    return tuple(selected)

  def reply(self, view: View, request: Request) -> Message:
    return self._parse_message(
        self._ask(
            view,
            'reply',
            self._message_instruction('Reply privately using prior evidence.'),
            request=asdict(request),
        )
    )

  def decide(self, view: View, exchanges: tuple[Exchange, ...]) -> str:
    return self._ask(
        view,
        'decide',
        'Return one JSON object matching the schema.',
        schema=self._schema,
        exchanges=[asdict(e) for e in exchanges],
    )
