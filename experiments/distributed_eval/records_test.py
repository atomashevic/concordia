"""Round recovery and private event routing, with no inference server."""

import json
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from experiments.distributed_eval.agent_test import FakeModel, build
from experiments.distributed_eval.contacts import ContactLists
from experiments.distributed_eval.records import RunStore
from experiments.distributed_eval.runner import GameMaster, STOP
from experiments.distributed_eval.runner_test import (
    BUDGETS,
    Cycling,
    SCHEMA,
    grade,
    scenario,
)


class ScoredModel(FakeModel):

  def sample_choice(self, prompt, responses, **kw):
    i, answer, _ = super().sample_choice(prompt, responses, **kw)
    codes = dict(zip('ABCDE', responses))
    return (
        i,
        answer,
        dict(
            probabilities=dict.fromkeys(responses, 1 / len(responses)),
            code_map=codes,
            seed=47,
            code='ABCDE'[i],
            eval_count=1,
            prompt_eval_count=18,
        ),
    )

  def sample_with_info(self, prompt, *, schema, max_tokens):
    return self.sample_text(prompt, max_tokens=max_tokens), dict(
        eval_count=12, prompt_eval_count=15, done_reason='stop'
    )


def models():
  return {n: ScoredModel(a.targets, a.answers) for n, a in scenario().items()}


def game(store, *, resume=False, workers=3, agents=None, mode='full'):
  agents = agents or {n: build(n, m) for n, m in models().items()}
  contacts = ContactLists(tuple(agents), seed=2, contact_mode=mode)
  gm = GameMaster(
      agents,
      contacts,
      decision_schema=SCHEMA,
      grade=grade,
      records=store,
      resume=resume,
      workers=workers,
  )
  if not resume:
    gm.start_batch({n: f'private-{n}' for n in agents})
  return gm


class RecordsTest(unittest.TestCase):

  def setUp(self):
    self.folder = tempfile.TemporaryDirectory(dir=Path(__file__).parents[2])
    self.addCleanup(self.folder.cleanup)
    self.root = Path(self.folder.name)

  def store(self, name='run', config=None):
    s = RunStore(
        self.root / name,
        run_id='pilot',
        config=config or {},
        rng=random.Random(9),
    )
    self.addCleanup(s.close)
    return s

  def test_process_restart_and_exact_events(self):
    uninterrupted = self.store('reference')
    gm = game(uninterrupted, workers=1)
    gm.run_round(BUDGETS)
    second = gm.run_round(BUDGETS)
    # Exit without closing the database or running Python cleanup.
    subprocess.run(
        [
            sys.executable,
            '-c',
            """
import os,random,sys
from experiments.distributed_eval.records_test import game,BUDGETS,RunStore
store=RunStore(sys.argv[1],run_id='pilot',config={},rng=random.Random(9))
game(store).run_round(BUDGETS)
os._exit(0)
""",
            str(self.root / 'run'),
        ],
        check=True,
        cwd=Path(__file__).parents[2],
    )
    restored = self.store()
    other = game(restored, resume=True)
    self.assertEqual(other.position, (1, 2))
    self.assertEqual(second, other.run_round(BUDGETS))
    self.assertEqual(list(uninterrupted.events()), list(restored.events()))
    self.assertEqual((self.root / 'run').stat().st_mode & 0o777, 0o600)

  def test_every_draw_and_private_messages(self):
    store = self.store()
    mm = models()
    agents = {n: build(n, m) for n, m in mm.items()}
    gm = game(store, agents=agents)
    gm.run_round(BUDGETS)
    events = list(store.events())
    self.assertEqual(len(events), sum(len(m.calls) for m in mm.values()))
    draws = [
        e
        for e in events
        if e['action'] == 'select_replies' and e['agent'] == 'B'
    ]
    self.assertEqual([e['selected'] for e in draws], ['D', 'A'])
    self.assertEqual(draws[1]['menu'], ['A', 'C', STOP])
    for d in draws:
      self.assertEqual(d['probability_coverage'], 'complete')
      self.assertEqual(set(d['menu']), set(d['info']['probabilities']))
      self.assertEqual(d['info']['code_map'][d['info']['code']], d['selected'])
      self.assertEqual(d['info']['seed'], 47)
    for e in events:
      self.assertIn('prompt_eval_count', e['info'])
    messages = {e['message_id']: e for e in events if 'message_id' in e}
    self.assertEqual(len(messages), 6)
    self.assertEqual(
        sum(m.get('answered', False) for m in messages.values()), 2
    )
    for e in events:
      if e['action'] == 'decide':
        self.assertEqual(
            set(e['message_ids']),
            {
                mid
                for mid, m in messages.items()
                if e['agent'] in (m['agent'], m['recipient'])
            },
        )
      if e['action'] == 'reply':
        parent = messages[e['request_id']]
        self.assertEqual(
            (parent['agent'], parent['recipient']), (e['recipient'], e['agent'])
        )
    self.assertNotIn('A asks B', json.dumps(mm['E'].calls))
    self.assertNotIn('code_map', json.dumps(mm['A'].calls))
    self.assertNotIn('D asks B', json.dumps(mm['A'].calls))
    self.assertTrue(any(e.get('selected') == STOP for e in events))

  def test_timeout_rolls_back_and_is_not_stop(self):
    store = self.store()
    mm = models()
    agents = {n: build(n, m) for n, m in mm.items()}
    gm = game(store, agents=agents)
    gm.run_round(BUDGETS)
    before = list(store.events())

    def fail(*args):
      raise TimeoutError('timeout')

    mm['B'].sample_choice = fail
    with self.assertRaises(TimeoutError):
      gm.run_round(BUDGETS)
    self.assertEqual(gm.position, (1, 2))
    self.assertEqual(before, list(store.events()))
    self.assertEqual(
        store.db.execute(
            'SELECT agent,action,error_type FROM errors'
        ).fetchall(),
        [('B', 'select_replies', 'TimeoutError')],
    )
    self.assertEqual(list(store.errors())[0]['round'], 2)
    self.assertEqual(game(store, resume=True).run_round(BUDGETS).round, 2)

  def test_failed_checkpoint_is_atomic(self):
    store = self.store()
    gm = game(store)
    store.db.execute("""CREATE TRIGGER break_commit BEFORE INSERT ON checkpoint
        BEGIN SELECT RAISE(ABORT,'simulated failure'); END""")
    with self.assertRaises(sqlite3.IntegrityError):
      gm.run_round(BUDGETS)
    self.assertEqual(gm.position, (1, 1))
    self.assertEqual(list(store.events()), [])
    store.db.execute('DROP TRIGGER break_commit')
    resumed = game(store, resume=True)
    resumed.run_round(BUDGETS)
    with self.assertRaisesRegex(RuntimeError, 'Stale'):
      gm.run_round(BUDGETS)
    self.assertEqual(gm.position, (1, 1))

  def test_sparse_resume_across_batches(self):
    def sparse(store, resume):
      return game(
          store,
          agents={f'P{i}': Cycling() for i in range(16)},
          mode='sparse',
          resume=resume,
      )

    def step(gm, store):
      return gm.run_round(
          {f'P{i}': store.rng.randrange(1, 4) for i in range(16)}
      )

    a, b = self.store('a'), self.store('b')
    left, right = sparse(a, False), sparse(b, False)
    for _ in range(3):
      self.assertEqual(step(left, a), step(right, b))
      b.close()
      b = self.store('b')
      right = sparse(b, True)
    prompts = {f'P{i}': 'next' for i in range(16)}
    left.start_batch(prompts)
    right.start_batch(prompts)
    right = sparse(b, True)
    self.assertEqual(right.position, (2, 1))
    self.assertEqual(step(left, a), step(right, b))
    self.assertEqual(list(a.events()), list(b.events()))
    self.assertTrue(any(e.get('referral') for e in a.events()))

  def test_reject_incompatible_or_damaged_checkpoint(self):
    store = self.store()
    with self.assertRaisesRegex(ValueError, 'Missing'):
      game(store, resume=True)
    game(store).run_round(BUDGETS)
    with self.assertRaisesRegex(ValueError, 'Existing'):
      game(store)
    with self.assertRaisesRegex(ValueError, 'configuration'):
      game(self.store(config={'seed': 1}), resume=True)
    with store.db:
      store.db.execute("UPDATE checkpoint SET state='{}'")
    with self.assertRaisesRegex(ValueError, 'Damaged'):
      game(store, resume=True)

  def test_config_and_permissions(self):
    store = self.store()
    game(store)
    agents = {n: build(n, m, recent_limit=1) for n, m in models().items()}
    with self.assertRaisesRegex(ValueError, 'configuration'):
      game(store, resume=True, agents=agents)
    path = self.root / 'public'
    path.touch()
    path.chmod(0o644)
    with self.assertRaises(PermissionError):
      self.store('public')
    with self.assertRaisesRegex(ValueError, 'RunStore'):
      game(None, resume=True)

  def test_missing_event_and_invalid_contacts(self):
    store = self.store()
    game(store).run_round(BUDGETS)
    with store.db:
      store.db.execute('DELETE FROM events WHERE seq=1')
    with self.assertRaisesRegex(ValueError, 'missing events'):
      game(store, resume=True)
    contacts = ContactLists(('A', 'B'), seed=0, contact_mode='full')
    with self.assertRaises(ValueError):
      contacts.restore({'A': ['B']})
    with self.assertRaises(ValueError):
      contacts.restore({'A': ['B'], 'B': ['B']})
    self.assertEqual(contacts.available('B'), ('A',))

  def test_failed_batch_save_and_invalid_decision(self):
    store = self.store()
    agents = scenario()
    gm = game(store, agents=agents)
    agents['A'].decision = 'broken'
    with self.assertRaises(ValueError):
      gm.run_round(BUDGETS)
    self.assertEqual(list(store.events()), [])
    self.assertEqual(len(list(store.errors())), 1)
    store.db.execute("""CREATE TRIGGER reject_batch BEFORE INSERT ON checkpoint
        BEGIN SELECT RAISE(ABORT,'reject batch'); END""")
    with self.assertRaises(sqlite3.IntegrityError):
      gm.start_batch(dict.fromkeys(agents, 'changed'))
    self.assertEqual(gm.position, (1, 1))
