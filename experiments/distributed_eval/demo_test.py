"""Offline handover checks for the five-clue task."""

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from experiments.distributed_eval import demo


class DemoTest(unittest.TestCase):

  def setUp(self):
    temp = tempfile.TemporaryDirectory(dir=Path(__file__).parents[2])
    self.addCleanup(temp.cleanup)
    self.path = Path(temp.name) / 'demo.sqlite'

  def test_default_backend_and_explicit_fallback(self):
    with mock.patch.object(
        demo, 'LlamaCppModel', side_effect=demo.ScriptedModel
    ) as llama, mock.patch.object(
        demo, 'OllamaModel', side_effect=demo.ScriptedModel
    ) as ollama:
      demo.run(self.path, through=1)
      demo.main(['--db', str(self.path), '--resume', '--through', '2'])
      self.assertEqual(llama.call_count, 2)
      ollama.assert_not_called()
      path = self.path.with_name('ollama.sqlite')
      demo.main(['--backend', 'ollama', '--db', str(path), '--through', '1'])
      ollama.assert_called_once()
      self.assertEqual(demo.inspect_run(path)['backend'], 'ollama')

  def test_resume_and_inspection(self):
    demo.run(self.path, backend='scripted', through=1)
    self.assertEqual(demo.inspect_run(self.path)['decisions'], 5)
    resumed = demo.run(self.path, backend='scripted', resume=True)
    self.assertEqual(
        resumed,
        demo.run(self.path.with_name('reference.sqlite'), backend='scripted'),
    )
    self.assertEqual(
        demo.run(self.path, backend='scripted', resume=True), resumed
    )
    audit = demo.inspect_run(self.path)
    self.assertEqual(audit['decisions'], 15)
    self.assertEqual(audit['errors'], 0)
    final = [e for e in resumed if e['action'] == 'decide' and e['round'] == 3]
    self.assertEqual(len(final), 5)
    for decision in final:
      self.assertEqual(decision['decision']['answer'], 'C4')
      self.assertTrue(decision['grade']['sufficient'])

  def test_refusal_and_delayed_forwarding(self):
    events = demo.run(self.path, backend='scripted')
    first = [e for e in events if e['round'] == 1]
    refusal = next(
        e
        for e in first
        if e['agent'] == 'Peer_02' and e['action'] == 'select_replies'
    )
    self.assertEqual(refusal['selected'], 'STOP')
    request = next(
        e for e in first if e['action'] == 'request' and e['agent'] == 'Peer_01'
    )
    self.assertFalse(request['answered'])
    self.assertEqual(request['recipient'], 'Peer_02')
    decision = next(
        e for e in first if e['action'] == 'decide' and e['agent'] == 'Peer_02'
    )
    self.assertIn('K1', decision['decision']['clues'])
    sent = [
        e
        for e in events
        if e['agent'] == 'Peer_02' and e['action'] == 'request'
    ]
    self.assertNotIn('K1', sent[0]['text'])
    self.assertIn('K1=C5', sent[1]['text'])
    # Peer_03 can use the incoming K2 only after it has generated its reply.
    reply = next(
        e for e in first if e['agent'] == 'Peer_03' and e['action'] == 'reply'
    )
    self.assertEqual(reply['text'], 'K3=C6')
    self.assertNotIn(
        request['message_id'],
        next(
            e['message_ids']
            for e in first
            if e['agent'] == 'Peer_03' and e['action'] == 'decide'
        ),
    )

  def test_audit_detects_cross_agent_visibility(self):
    demo.run(self.path, backend='scripted', through=1)
    db = sqlite3.connect(self.path)
    try:
      with db:
        seq, raw = db.execute(
            "SELECT seq,data FROM events WHERE action='decide' LIMIT 1"
        ).fetchone()
        event = json.loads(raw)
        event['message_ids'].append('other-private-message')
        db.execute(
            'UPDATE events SET data=? WHERE seq=?', (json.dumps(event), seq)
        )
    finally:
      db.close()
    with self.assertRaisesRegex(ValueError, 'visibility'):
      demo.inspect_run(self.path)
