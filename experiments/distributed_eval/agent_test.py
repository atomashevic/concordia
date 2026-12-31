"""Offline tests of Concordia acting, private prompts and persistent history."""

from dataclasses import replace
import json
import unittest

from concordia.language_model.language_model import LanguageModel
from concordia.typing import entity, entity_component
from experiments.distributed_eval.agent import ConcordiaAgent
from experiments.distributed_eval.contacts import ContactLists
from experiments.distributed_eval.runner import (
    Exchange,
    GameMaster,
    Message,
    PeerObservation,
    Request,
    STOP,
    View,
)
from experiments.distributed_eval.runner_test import (
    BUDGETS,
    Cycling,
    SCHEMA,
    grade,
    make_game,
    scenario,
)


class FakeModel(LanguageModel):
  """Read only the model prompt and menu, never the game master's state."""

  def __init__(self, targets=(), answers=()):
    self.targets = targets
    self.answers = answers
    self.calls = []

  def _read(self, prompt, limit=None):
    memory, action = map(json.loads, prompt.split('\n'))
    self.calls.append((memory, action, limit))
    return memory, action

  def sample_choice(self, prompt, responses, *, seed=None):
    memory, action = self._read(prompt)
    if action['menu'] != list(responses):
      raise AssertionError('Inconsistent menu')
    if action['action'] == 'choose':
      order = self.targets
      draw = memory['budget'] - action['remaining']
    else:
      order = self.answers
      draw = len(action['inbox']) + 1 - len(responses)
    answer = order[draw] if draw < len(order) else STOP
    return responses.index(answer), answer, {'mock': True}

  def sample_text(self, prompt, *, max_tokens, **kwargs):
    memory, action = self._read(prompt, max_tokens)
    name = memory['agent']
    match action['action']:
      case 'request':
        return f"{name} asks {action['recipient']}"
      case 'reply':
        return f"{name} answers {action['request']['sender']}"
      case 'decide':
        return '{"candidate":"C1"}'
      case _:
        raise AssertionError(action)


def build(name, model, **kwargs):
  return ConcordiaAgent(name, model, decision_schema=SCHEMA, **kwargs)


def view():
  return View('A', 1, 1, 'A only', 2, ('B', 'C'), (), ())


class AgentTest(unittest.TestCase):

  def test_scripted_parity_and_prompt_visibility(self):
    scripts = scenario()
    models = {n: FakeModel(s.targets, s.answers) for n, s in scripts.items()}
    agents = {n: build(n, m) for n, m in models.items()}
    original = make_game(scripts)
    gm = make_game(agents, workers=4)
    self.assertEqual(gm.run_round(BUDGETS), original.run_round(BUDGETS))
    for name, model in models.items():
      for memory, action, limit in model.calls:
        self.assertEqual(memory['agent'], name)
        self.assertEqual(memory['private'], f'private-{name}')
        self.assertEqual(memory['recent'], [])
        self.assertEqual(memory['history'], [])
        self.assertNotIn('groups', memory)
        if action['action'] in ('request', 'reply'):
          self.assertEqual(limit, 60)
          self.assertNotIn('inbox', action)
      decision = model.calls[-1][1]
      self.assertEqual(decision['schema'], SCHEMA)
      self.assertEqual(
          agents[name].get_last_log()['__act__']['action'], 'decide'
      )
      for exchange in decision['exchanges']:
        req = exchange['request']
        self.assertIn(name, (req['sender'], req['recipient']))
    self.assertEqual(models['E'].calls[-1][1]['exchanges'], [])
    self.assertIn('A asks C', json.dumps(models['C'].calls[-1]))
    replies = [a for _, a, _ in models['B'].calls if a['action'] == 'reply']
    self.assertEqual([a['request']['sender'] for a in replies], ['D', 'A'])
    self.assertNotIn('C asks B', json.dumps(replies))
    self.assertNotIn('D asks B', json.dumps(replies[1]))
    self.assertNotIn('A asks B', json.dumps(replies[0]))
    self.assertIn('C asks B', json.dumps(models['B'].calls[-1]))
    self.assertEqual(gm.run_round(BUDGETS), original.run_round(BUDGETS))
    self.assertIn('C asks B', json.dumps(models['B'].calls[-1][0]['recent']))

  def test_batch_memory_and_observable_expertise(self):
    models = {
        'A': FakeModel(('B',)),
        'B': FakeModel(answers=('A',)),
        'C': FakeModel(),
    }
    agents = {n: build(n, m) for n, m in models.items()}

    def interpret(message):
      if message.text == 'B answers A':
        return PeerObservation('Capacity', correction=True)
      return PeerObservation()

    gm = GameMaster(
        agents,
        ContactLists(tuple(agents), seed=1, contact_mode='full'),
        grade=grade,
        decision_schema=SCHEMA,
        observe_peer=interpret,
    )
    gm.start_batch(dict.fromkeys(agents, 'C1=3'))
    gm.run_round({'A': 1, 'B': 0, 'C': 0})
    gm.start_batch(dict.fromkeys(agents, 'C2=1'))
    gm.run_round(dict.fromkeys(agents, 0))
    memory = models['A'].calls[-1][0]
    self.assertEqual(memory['private'], 'C2=1')
    self.assertNotIn('C1=3', json.dumps(agents['A'].get_state()))
    self.assertEqual(memory['recent'], [])
    self.assertEqual(memory['contacts'], ['B', 'C'])
    (entry,) = memory['history']
    self.assertEqual(entry['peer'], 'B')
    self.assertEqual(entry['expertise'], 'Capacity')
    self.assertEqual(entry['corrections'], 1)
    self.assertEqual((entry['sent'], entry['answered']), (1, 1))
    for n in ('B', 'C'):
      self.assertNotIn('Capacity', json.dumps(models[n].calls[-1]))

  def test_history_window_and_evidence(self):
    task = tuple(
        Exchange(Request('B', 'A', Message(f'item {i}')), None)
        for i in range(20)
    )
    for limit in (0, 4):
      model = FakeModel()
      agent = build(
          'A',
          model,
          recent_limit=limit,
          summarize=lambda past: f'{len(past)} items',
      )
      agent.choose(replace(view(), task=task), ('B', 'C', STOP))
      memory = model.calls[-1][0]
      self.assertEqual(memory['evidence'], '20 items')
      self.assertEqual(len(memory['recent']), limit)
      self.assertNotIn('item 0', json.dumps(memory))
      if limit:
        self.assertEqual(
            memory['recent'][0]['request']['message']['text'], 'item 16'
        )
    with self.assertRaises(ValueError):
      build('A', FakeModel(), recent_limit=-1)

  def test_labels_state_and_diagnostics(self):
    groups = {'A': 'own', 'B': 'G2', 'C': 'G3', 'D': 'unlisted'}
    model = FakeModel(('C',))
    agent = build('A', model, group_labels=groups)
    self.assertEqual(agent.choose(view(), ('B', 'C', STOP)), 'C')
    memory = model.calls[-1][0]
    self.assertEqual(memory['groups'], {'B': 'G2', 'C': 'G3'})
    self.assertEqual(
        agent.get_last_log()['__act__'],
        {
            'action': 'choose',
            'menu': ('B', 'C', STOP),
            'info': {'mock': True},
            'response': 'C',
        },
    )
    state = json.loads(json.dumps(agent.get_state()))
    restored = build('A', FakeModel(), group_labels=groups)
    restored.set_state(state)
    self.assertEqual(restored.get_state(), state)
    spec = entity.free_action_spec(call_to_action='test')
    self.assertEqual(
        json.loads(restored.get_component('memory').pre_act(spec)), memory
    )
    self.assertNotIn('groups', json.dumps(state))
    acting = restored.get_act_component()
    acting.set_state({})
    with self.assertRaises(ValueError):
      acting.set_state({'bad': 1})
    with self.assertRaises(ValueError):
      acting.get_action_attempt(
          {'memory': ''}, entity.float_action_spec(call_to_action='test')
      )
    with self.assertRaises(ValueError):
      agent.choose(replace(view(), agent='B'), ('A', STOP))
    other = build('B', FakeModel()).get_component('memory')
    with self.assertRaises(ValueError):
      other.set_state(state['context_components']['memory'])
    with self.assertRaises(RuntimeError):
      other.pre_act(spec)

  def test_free_text_and_referrals(self):
    model = FakeModel()
    agent = build('A', model)
    model.sample_text = lambda *args, **kw: 'request\nrefer: C\n'
    self.assertEqual(agent.request(view(), 'B'), Message('request', 'C'))
    model.sample_text = lambda *args, **kw: 'answer\nrefer: C'
    request = Request('B', 'A', Message('question'))
    self.assertEqual(agent.reply(view(), request), Message('answer', 'C'))
    plain = 'I refer: C in prose.'
    model.sample_text = lambda *args, **kw: plain
    self.assertEqual(agent.request(view(), 'B'), Message(plain))

  def test_no_resampling_after_invalid_choice(self):
    model = FakeModel()
    agent = build('A', model)
    model.sample_choice = lambda *_: (0, 'C', {})
    with self.assertRaises(ValueError):
      agent.choose(view(), ('B', 'C', STOP))
    self.assertEqual(agent.get_phase(), entity_component.Phase.READY)
    self.assertEqual(agent.get_last_log(), {})

  def test_pilot_size_parity(self):
    class CyclingModel(LanguageModel):

      def sample_choice(self, prompt, responses, *, seed=None):
        memory, action = map(json.loads, prompt.split('\n'))
        index = 0
        if action['action'] == 'choose':
          index = (memory['batch'] * 8 + memory['round']) % (len(responses) - 1)
        return index, responses[index], {}

      def sample_text(self, prompt, **kwargs):
        memory, action = map(json.loads, prompt.split('\n'))
        if action['action'] == 'decide':
          return '{"candidate":"C1"}'
        if action['action'] == 'request':
          recipient = action['recipient']
        else:
          recipient = action['request']['sender']
        peer = next(p for p in memory['contacts'] if p != recipient)
        return f"{action['action']}\nrefer: {peer}"

    names = tuple(f'Peer_{i:02}' for i in range(1, 31))
    for mode in ('sparse', 'full'):
      with self.subTest(mode=mode):
        agents = {n: build(n, CyclingModel()) for n in names}
        gm = make_game(
            agents,
            contacts=ContactLists(names, seed=2, contact_mode=mode),
            workers=4,
        )
        reference = make_game(
            {n: Cycling() for n in names},
            contacts=ContactLists(names, seed=2, contact_mode=mode),
        )
        for batch in range(1, 6):
          if batch > 1:
            for game in (gm, reference):
              game.start_batch(dict.fromkeys(names, f'batch {batch}'))
          for _ in range(8):
            budgets = dict.fromkeys(names, 2)
            self.assertEqual(
                gm.run_round(budgets), reference.run_round(budgets)
            )
