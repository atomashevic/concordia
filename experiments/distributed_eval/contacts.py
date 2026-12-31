"""Contact lists for distributed multi-criteria evaluation."""

from collections.abc import Iterable, Mapping, Sequence, Set
import random
from typing import Literal


class ContactLists:
  """Keep contact eligibility separate from peer memory and group labels."""

  def __init__(
      self,
      peers: Sequence[str],
      *,
      seed: int,
      contact_mode: Literal['sparse', 'full'] = 'sparse',
  ):
    if contact_mode not in ('sparse', 'full'):
      raise ValueError(f'Unknown contact_mode: {contact_mode}')
    if len(set(peers)) != len(peers):
      raise ValueError('Peer IDs must be unique')
    if contact_mode == 'sparse' and len(peers) < 7:
      raise ValueError('Sparse mode requires at least seven agents')
    self.contact_mode = contact_mode
    rng = random.Random(seed)
    self._contacts = {}
    for agent in peers:
      others = [peer for peer in peers if peer != agent]
      if contact_mode == 'sparse':
        others = rng.sample(others, 6)
      self._contacts[agent] = tuple(others)

  @property
  def peers(self) -> tuple[str, ...]:
    return tuple(self._contacts)

  def available(self, agent: str) -> tuple[str, ...]:
    return self._contacts[agent]

  def restore(self, ordered: Mapping[str, Sequence[str]]) -> None:
    """Restore outgoing lists without losing their eviction order."""
    if ordered.keys() != self._contacts.keys():
      raise ValueError('Contact roster mismatch')
    updated = {}
    for name in self.peers:
      peers = tuple(ordered[name])
      expected = set(self.peers) - {name}
      if (
          len(set(peers)) != len(peers)
          or not set(peers) <= expected
          or (self.contact_mode == 'full' and set(peers) != expected)
          or (self.contact_mode == 'sparse' and not 6 <= len(peers) <= 14)
      ):
        raise ValueError('Invalid contact list')
      updated[name] = peers
    self._contacts = updated

  def advance_round(
      self,
      referrals: Iterable[tuple[str, str, str]],
      contacted: Mapping[str, Set[str]],
      *,
      requests: Iterable[tuple[str, str]] = (),
      request_referrals: Iterable[tuple[str, str, str]] = (),
  ) -> None:
    """Apply incoming requests and referrals at the round boundary.

    Pass (requester, recipient) pairs including unanswered requests. Triples
    append a peer named by the requester (request_referrals) or the recipient
    (referrals). Both imply a request. Check against the original lists so a
    peer learned this round cannot be referred until the next round.
    """
    if self.contact_mode == 'full':
      return
    updated = self._contacts.copy()
    attempted = set()

    def add(agent: str, peer: str) -> None:
      current = updated[agent]
      if peer == agent or peer in current or (agent, peer) in attempted:
        return
      # Request and referral records can describe the same addition. Do not
      # reinsert an evicted peer when we encounter the second record.
      attempted.add((agent, peer))
      if len(current) == 14:
        seen = contacted.get(agent, set())
        oldest = next((p for p in current if p not in seen), None)
        if oldest is None:
          return
        current = tuple(p for p in current if p != oldest)
      updated[agent] = current + (peer,)

    for sender, recipient in requests:
      if recipient in self._contacts[sender]:
        add(recipient, sender)
    for sender, recipient, peer in request_referrals:
      if recipient in self._contacts[sender]:
        add(recipient, sender)
        if peer in self._contacts[sender]:
          add(recipient, peer)
    for agent, respondent, peer in referrals:
      if respondent not in self._contacts[agent]:
        continue
      add(respondent, agent)
      if peer in self._contacts[respondent]:
        add(agent, peer)
    self._contacts = updated
