"""Offline tests of the game master, including real concurrent stage ordering."""

import json
import threading
import unittest

from jsonschema import ValidationError

from experiments.distributed_eval.contacts import ContactLists
from experiments.distributed_eval.runner import GameMaster, Message, STOP

SCHEMA = {
    'type': 'object',
    'properties': {'candidate': {'type': 'string'}},
    'required': ['candidate'],
    'additionalProperties': False,
}


class Script:
  """One script per agent. Record exactly what the game master supplies."""

  def __init__(self, targets=(), answers=()):
    self.targets = targets
    self.answers = answers
    self.request_referral = None
    self.reply_referral = None
    self.inbox = ()
    self.reply_inputs = []
    self.observations = []
    self.decision = '{"candidate": "C1"}'

  def choose(self, view, menu):
    draw = len(view.contacts) + 1 - len(menu)
    return self.targets[draw] if draw < len(self.targets) else STOP

  def request(self, view, peer):
    return Message(f'{view.agent} asks {peer}', self.request_referral)

  def select_replies(self, view, inbox):
    self.inbox = inbox
    return self.answers

  def reply(self, view, request):
    self.reply_inputs.append((view, request))
    return Message(
        f'{view.agent} answers {request.sender}', self.reply_referral
    )

  def decide(self, view, exchanges):
    self.observations.append((view, exchanges))
    return self.decision


def grade(view, exchanges, decision):
  return decision['candidate'] == 'C1', len(exchanges)


def make_game(agents, *, workers=1, grader=grade, contacts=None):
  if contacts is None:
    contacts = ContactLists(tuple(agents), seed=9, contact_mode='full')
  gm = GameMaster(
      agents, contacts, decision_schema=SCHEMA, grade=grader, workers=workers
  )
  gm.start_batch({n: f'private-{n}' for n in agents})
  return gm


def scenario():
  return {
      'A': Script(('B', 'C')),
      'B': Script(answers=('D', 'A')),
      'C': Script(('B',)),
      'D': Script(('B',)),
      'E': Script(),
  }


BUDGETS = {'A': 2, 'B': 0, 'C': 1, 'D': 2, 'E': 2}


class RunnerTest(unittest.TestCase):

  def test_private_round(self):
    agents = scenario()
    result = make_game(agents).run_round(BUDGETS)
    self.assertEqual((result.batch, result.round), (1, 1))
    self.assertEqual(
        [(c.agent, c.selected) for c in result.choices],
        [
            ('A', 'B'),
            ('A', 'C'),
            ('C', 'B'),
            ('D', 'B'),
            ('D', STOP),
            ('E', STOP),
        ],
    )
    self.assertEqual(result.choices[1].menu, ('C', 'D', 'E', STOP))
    self.assertEqual(
        [
            (e.request.sender, e.request.recipient, e.reply is not None)
            for e in result.exchanges
        ],
        [
            ('A', 'B', True),
            ('A', 'C', False),
            ('C', 'B', False),
            ('D', 'B', True),
        ],
    )
    # B can reply despite zero outgoing budget. C declines its only request.
    self.assertEqual([r.sender for r in agents['B'].inbox], ['A', 'C', 'D'])
    self.assertEqual([r.sender for r in agents['C'].inbox], ['A'])
    self.assertEqual(
        result.grades,
        {
            'A': (True, 2),
            'B': (True, 3),
            'C': (True, 2),
            'D': (True, 1),
            'E': (True, 0),
        },
    )
    for name, script in agents.items():
      view, visible = script.observations[0]
      self.assertEqual(view.prompt, f'private-{name}')
      self.assertEqual(view.task, ())
      self.assertEqual(
          visible,
          tuple(
              e
              for e in result.exchanges
              if name in (e.request.sender, e.request.recipient)
          ),
      )
      self.assertEqual(result.decisions[name], {'candidate': 'C1'})
    self.assertEqual(
        agents['A'].observations[0][1][0].reply.text, 'B answers A'
    )
    self.assertIn(
        'A asks C', agents['C'].observations[0][1][0].request.message.text
    )

  def test_no_same_round_forwarding_and_batch_reset(self):
    agents = scenario()
    gm = make_game(agents)
    gm.run_round(BUDGETS)
    b = agents['B']
    self.assertEqual([r.sender for _, r in b.reply_inputs], ['D', 'A'])
    for view, req in b.reply_inputs:
      self.assertEqual(view.task, ())
      self.assertEqual(view.history, ())
      self.assertNotIn('C asks B', req.message.text)
    gm.run_round(BUDGETS)
    self.assertIn(
        'C asks B', [e.request.message.text for e in b.reply_inputs[2][0].task]
    )
    gm.start_batch({n: 'new private data' for n in agents})
    result = gm.run_round(BUDGETS)
    self.assertEqual((result.batch, result.round), (2, 1))
    view = agents['A'].observations[-1][0]
    self.assertEqual(view.prompt, 'new private data')
    self.assertEqual(view.task, ())
    by_peer = {h.peer: h for h in view.history}
    self.assertEqual((by_peer['B'].sent, by_peer['B'].answered), (2, 2))
    self.assertEqual((by_peer['C'].sent, by_peer['C'].answered), (2, 0))
    self.assertEqual(by_peer['C'].last_contact, (1, 2))
    self.assertEqual(by_peer['C'].exchanges, 0)
    self.assertEqual(b.reply_inputs[-1][0].task, ())

  def test_reverse_completion_order(self):
    reference = make_game(scenario()).run_round(BUDGETS)
    agents = scenario()
    finished = []
    gates = {n: threading.Event() for n in agents}
    gates['E'].set()

    class Reverse(Script):

      def decide(self, view, exchanges):
        if not gates[view.agent].wait(5):
          raise TimeoutError('Decisions did not run concurrently')
        finished.append(view.agent)
        if view.agent != 'A':
          gates[{'E': 'D', 'D': 'C', 'C': 'B', 'B': 'A'}[view.agent]].set()
        return super().decide(view, exchanges)

    scripts = {
        n: Reverse(s.targets, s.answers) for n, s in reversed(agents.items())
    }
    # Keep the same menu order while changing registration and worker order.
    contacts = ContactLists(tuple(agents), seed=9, contact_mode='full')
    result = make_game(scripts, workers=5, contacts=contacts).run_round(BUDGETS)
    self.assertEqual(finished, ['E', 'D', 'C', 'B', 'A'])
    self.assertEqual(result, reference)

  def test_sparse_referrals_in_both_directions(self):
    agents = {f'P{i:02}': Script() for i in range(30)}
    lists = ContactLists(tuple(agents), seed=1)
    a = 'P00'
    b, c = [p for p in lists.available(a) if a not in lists.available(p)][:2]
    x = next(
        p for p in lists.available(a) if p != b and p not in lists.available(b)
    )
    y = next(
        p for p in lists.available(c) if p != a and p not in lists.available(a)
    )
    agents[a].targets = (b, c)
    agents[a].request_referral = x
    agents[c].answers = (a,)
    agents[c].reply_referral = y
    gm = make_game(agents, contacts=lists)
    gm.run_round({n: 2 if n == a else 0 for n in agents})
    self.assertNotIn(x, agents[b].observations[0][0].contacts)
    self.assertNotIn(y, agents[a].observations[0][0].contacts)
    self.assertIn(a, lists.available(b))
    self.assertIn(x, lists.available(b))
    self.assertIn(y, lists.available(a))
    agents[c].answers = ()
    gm.start_batch(dict.fromkeys(agents, 'new'))
    agents[b].targets = (a, x)
    result = gm.run_round({n: 2 if n == b else 0 for n in agents})
    self.assertEqual([e.request.recipient for e in result.exchanges], [a, x])
    self.assertEqual(
        agents[b].observations[-1][0].history[0].referrals_received, 1
    )

  def test_invalid_actions(self):
    for field, value in [
        ('targets', ('A',)),
        ('targets', ('B', 'B')),
        ('targets', ('Z',)),
        ('request_referral', 'Z'),
        ('request_referral', 'B'),
        ('answers', ('A', 'C', 'D')),
        ('answers', ('A', 'A')),
        ('answers', ('E',)),
        ('reply_referral', 'D'),
    ]:
      with self.subTest(field=field, value=value):
        agents = scenario()
        actor = 'A' if field in ('targets', 'request_referral') else 'B'
        setattr(agents[actor], field, value)
        with self.assertRaises(ValueError):
          make_game(agents).run_round(BUDGETS)
    agents = scenario()
    agents['A'].request = lambda *_: None
    with self.assertRaises(ValueError):
      make_game(agents).run_round(BUDGETS)

  def test_failed_decision_never_commits(self):
    agents = scenario()
    gm = make_game(agents)
    for raw, error in [
        ('bad', json.JSONDecodeError),
        ('[]', ValueError),
        ('{"candidate": NaN}', ValueError),
        ('{"candidate":"C1","candidate":"C2"}', ValueError),
        ('{}', ValidationError),
    ]:
      with self.subTest(raw=raw):
        agents['D'].decision = raw
        with self.assertRaises(error):
          gm.run_round(BUDGETS)
    agents['D'].decision = '{"candidate":"C1"}'
    self.assertEqual(
        gm.run_round(BUDGETS), make_game(scenario()).run_round(BUDGETS)
    )
    view = agents['A'].observations[-1][0]
    self.assertEqual((view.history, view.task), ((), ()))

  def test_invalid_configuration_and_inputs(self):
    contacts = ContactLists(('A', 'B'), seed=1, contact_mode='full')
    for agents in [{}, {STOP: Script()}, scenario()]:
      with self.assertRaises(ValueError):
        make_game(agents, contacts=contacts)
    with self.assertRaises(ValueError):
      make_game(scenario(), workers=0)
    agents = {'A': Script(), 'B': Script()}
    gm = GameMaster(agents, contacts, decision_schema=SCHEMA, grade=grade)
    with self.assertRaises(RuntimeError):
      gm.run_round({})
    with self.assertRaises(ValueError):
      gm.start_batch({'A': 'only'})
    gm.start_batch(dict.fromkeys(agents, 'prompt'))
    for bad in [{}, {'A': 1, 'B': -1}, {'A': True, 'B': 2}]:
      with self.assertRaises(ValueError):
        gm.run_round(bad)

  def test_grader_failure_leaves_sparse_contacts_unchanged(self):
    agents = {f'P{i}': Script() for i in range(12)}
    lists = ContactLists(tuple(agents), seed=1)
    before = {name: lists.available(name) for name in agents}
    a, b = next((s, r) for s in agents for r in before[s] if s not in before[r])
    agents[a].targets = (b,)

    def fail_grade(*_):
      raise RuntimeError('grader failed')

    gm = make_game(agents, contacts=lists, grader=fail_grade)
    with self.assertRaisesRegex(RuntimeError, 'grader failed'):
      gm.run_round(dict.fromkeys(agents, 1))
    self.assertEqual({name: lists.available(name) for name in agents}, before)

  def test_mutual_requests_stay_distinct(self):
    agents = {'A': Script(('B',), ('B',)), 'B': Script(('A',))}
    gm = make_game(agents)
    result = gm.run_round({'A': 4, 'B': 4})
    self.assertEqual(len(result.choices), 2)
    self.assertEqual(
        [e.reply for e in result.exchanges], [None, Message('A answers B')]
    )
    gm.run_round({'A': 0, 'B': 0})
    for peer, count in [('A', 0), ('B', 1)]:
      (entry,) = agents[peer].observations[-1][0].history
      self.assertEqual(
          (entry.sent, entry.answered, entry.exchanges), (1, count, 1)
      )

  def test_pilot_size(self):
    """Use deterministic choices for a full 30-agent schedule in both modes."""

    for mode in ('sparse', 'full'):
      with self.subTest(mode=mode):
        agents = {f'Peer_{i:02}': Cycling() for i in range(1, 31)}
        lists = ContactLists(tuple(agents), seed=2, contact_mode=mode)
        gm = make_game(agents, contacts=lists, workers=4)
        serial = make_game(
            {name: Cycling() for name in agents},
            contacts=ContactLists(tuple(agents), seed=2, contact_mode=mode),
        )
        for batch in range(1, 6):
          if batch > 1:
            gm.start_batch(dict.fromkeys(agents, f'batch {batch}'))
            serial.start_batch(dict.fromkeys(agents, f'batch {batch}'))
          for step in range(1, 9):
            result = gm.run_round(dict.fromkeys(agents, 2))
            self.assertEqual(result, serial.run_round(dict.fromkeys(agents, 2)))
            self.assertEqual((result.batch, result.round), (batch, step))
            self.assertEqual(len(result.decisions), 30)
            self.assertEqual(len(result.grades), 30)
            self.assertEqual(len(result.exchanges), 60)
            pairs = {
                (e.request.sender, e.request.recipient)
                for e in result.exchanges
            }
            self.assertEqual(len(pairs), 60)
            for name, agent in agents.items():
              view, local = agent.observations[-1]
              self.assertEqual(len(set(view.contacts)), len(view.contacts))
              self.assertNotIn(name, view.contacts)
              if mode == 'full':
                self.assertEqual(len(view.contacts), 29)
              else:
                self.assertTrue(6 <= len(view.contacts) <= 14)
              self.assertEqual(
                  sum(h.sent for h in view.history),
                  2 * ((batch - 1) * 8 + step - 1),
              )
              if step == 1:
                self.assertFalse(view.task)
              replies = [
                  e for e in local if e.request.recipient == name and e.reply
              ]
              self.assertLessEqual(len(replies), 2)


class Cycling(Script):

  def choose(self, view, menu):
    index = (view.batch * 8 + view.round) % (len(menu) - 1)
    return menu[index]

  def select_replies(self, view, inbox):
    return tuple(req.sender for req in inbox[:2])

  def request(self, view, peer):
    return Message('request', next(p for p in view.contacts if p != peer))

  def reply(self, view, request):
    return Message(
        'reply', next(p for p in view.contacts if p != request.sender)
    )
