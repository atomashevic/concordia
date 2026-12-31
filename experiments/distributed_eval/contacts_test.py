"""Tests for contact eligibility and referral timing."""

import unittest

from experiments.distributed_eval.contacts import ContactLists

PEERS = tuple(f'Peer_{i:02}' for i in range(1, 31))


class ContactListsTest(unittest.TestCase):

  def test_full(self):
    lists = ContactLists(PEERS, seed=1, contact_mode='full')
    lists.advance_round([(PEERS[0], PEERS[1], PEERS[2])], {})
    for agent in PEERS:
      self.assertCountEqual(lists.available(agent), set(PEERS) - {agent})

  def test_sparse(self):
    lists = ContactLists(PEERS, seed=1)
    replay = ContactLists(PEERS, seed=1, contact_mode='sparse')
    for agent in PEERS:
      peers = lists.available(agent)
      self.assertEqual(peers, replay.available(agent))
      self.assertEqual(len(peers), 6)
      self.assertEqual(len(set(peers)), 6)
      self.assertNotIn(agent, peers)

  def test_request_without_reply_adds_sender_once(self):
    lists = ContactLists(PEERS, seed=1)
    a = PEERS[0]
    b = next(p for p in lists.available(a) if a not in lists.available(p))
    before = lists.available(b)
    lists.advance_round([], {a: {b}}, requests=[(a, b), (a, b)])
    self.assertEqual(lists.available(b), before + (a,))

  def test_referrals_use_previous_round(self):
    lists = ContactLists(PEERS, seed=1)
    a = PEERS[0]
    b = lists.available(a)[0]
    c = next(p for p in lists.available(b) if p not in (a, *lists.available(a)))
    d = next(p for p in lists.available(c) if p not in (a, *lists.available(a)))
    before = lists.available(a)
    previous_c = lists.available(c)
    lists.advance_round([(a, b, c), (a, b, c), (a, c, d)], {})
    self.assertEqual(lists.available(a), before + (c,))
    self.assertIn(a, lists.available(b))
    self.assertEqual(lists.available(c), previous_c)
    lists.advance_round([(a, c, d)], {})
    self.assertEqual(lists.available(a), before + (c, d))

  def test_capacity(self):
    lists = ContactLists(PEERS, seed=1)
    a = PEERS[0]
    b = lists.available(a)[0]
    seen = {a: {b}}
    for _ in range(9):
      before = lists.available(a)
      respondent, peer = next(
          (r, p)
          for r in before
          for p in lists.available(r)
          if p not in (a, *before)
      )
      lists.advance_round([(a, respondent, peer)], seen)
    self.assertEqual(lists.available(a), (b,) + before[2:] + (peer,))
    self.assertEqual(len(lists.available(a)), 14)
    full = lists.available(a)
    r, p = next(
        (r, p) for r in full for p in lists.available(r) if p not in (a, *full)
    )
    lists.advance_round([(a, r, p)], {a: set(full)})
    self.assertEqual(lists.available(a), full)
    sender = next(s for s in PEERS if s not in full and a in lists.available(s))
    lists.advance_round([], {a: set(full)}, requests=[(sender, a)])
    self.assertEqual(lists.available(a), full)
    lists.advance_round([], seen, requests=[(sender, a)])
    self.assertEqual(lists.available(a), (b,) + full[2:] + (sender,))

  def test_invalid_mode(self):
    with self.assertRaises(ValueError):
      ContactLists(PEERS, seed=1, contact_mode='unknown')

  def test_invalid_peers(self):
    for peers in (PEERS[:6], PEERS + PEERS[:1]):
      with self.assertRaises(ValueError):
        ContactLists(peers, seed=1)

  def test_ineligible_peers_cannot_expand_lists(self):
    lists = ContactLists(PEERS, seed=1)
    a = PEERS[0]
    b = lists.available(a)[0]
    stranger = next(
        p
        for p in PEERS
        if p not in (a, *lists.available(a), *lists.available(b))
    )
    before = lists.available(stranger)
    lists.advance_round(
        [(a, b, stranger)],
        {},
        requests=[(a, stranger)],
        request_referrals=[(a, stranger, b), (a, b, stranger)],
    )
    self.assertEqual(lists.available(stranger), before)
    self.assertNotIn(stranger, lists.available(a))
    self.assertNotIn(stranger, lists.available(b))
