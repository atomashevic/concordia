"""Offline checks for the Ollama request and response contract."""

import json
import math
import unittest
from unittest import mock

from concordia.language_model.language_model import InvalidResponseError
from experiments.distributed_eval.agent import ConcordiaAgent
from experiments.distributed_eval.llm_adapter import OllamaModel
from experiments.distributed_eval.runner import STOP, View
import urllib3


class OllamaTest(unittest.TestCase):

  def setUp(self):
    self.model = OllamaModel()
    self.addCleanup(self.model.close)
    patch = mock.patch.object(urllib3.PoolManager, 'request')
    self.request = patch.start()
    self.addCleanup(patch.stop)
    self.menu = tuple(f'Peer_{i:02}' for i in range(1, 30)) + (STOP,)

  def respond(self, content, **fields):
    data = dict(message={'content': content}, done=True, eval_count=5)
    data.update(fields)
    self.request.return_value = urllib3.HTTPResponse(
        body=json.dumps(data).encode(), status=200
    )

  def test_invalid_configuration_and_menus(self):
    with self.assertRaises(ValueError):
      OllamaModel(concurrency=0)
    for menu in ((), (STOP, STOP), (1, STOP)):
      with self.assertRaises(ValueError):
        self.model.sample_choice('Choose', menu)
    self.request.assert_not_called()

  def test_partial_token_scores_do_not_invalidate_a_choice(self):
    tokens = [dict(token='"STOP"', top_logprobs=[dict(token='"', logprob=-1)])]
    self.respond('"STOP"', logprobs=tokens)
    _, answer, info = self.model.sample_choice('Choose', self.menu)
    self.assertEqual(answer, STOP)
    self.assertIsNone(info['probabilities'])

  def test_full_menu(self):
    self.respond('"Peer_29"')
    index, answer, info = self.model.sample_choice('Choose', self.menu, seed=8)
    self.assertEqual((index, answer), (28, 'Peer_29'))
    self.assertIsNone(info['probabilities'])
    self.assertEqual(info['eval_count'], 5)
    body = self.request.call_args.kwargs['json']
    self.assertEqual(body['format']['enum'], list(self.menu))
    self.assertFalse(body['think'])
    self.assertFalse(body['stream'])
    self.assertEqual(body['options']['seed'], 8)
    self.assertEqual(body['options']['num_ctx'], 4096)
    self.assertEqual(body['keep_alive'], '2m')
    self.request.assert_called_once()

  def test_stop_and_coverage(self):
    entries = [
        dict(token=json.dumps(peer), logprob=math.log(0.05))
        for peer in self.menu[-20:]
    ]
    tokens = [dict(token='"STOP"', top_logprobs=entries)]
    self.respond('"STOP"', logprobs=tokens)
    index, answer, info = self.model.sample_choice('Choose', self.menu)
    self.assertEqual((index, answer), (29, STOP))
    self.assertEqual(info['logprobs'], tokens)
    self.assertIsNone(info['probabilities'])
    self.respond('"STOP"', logprobs=tokens)
    _, _, info = self.model.sample_choice('Choose', self.menu[-20:])
    self.assertAlmostEqual(info['probabilities'][STOP], 0.05)
    self.respond('"STOP"', logprobs=tokens * 2)
    self.assertIsNone(
        self.model.sample_choice('Choose', self.menu)[2]['probabilities']
    )

  def test_invalid_choice_never_becomes_stop(self):
    for content in ('STOP', '"Peer_99"', '', 'null', '{"answer":'):
      with self.subTest(content=content):
        self.respond(content)
        with self.assertRaises(InvalidResponseError):
          self.model.sample_choice('Choose', self.menu)
    self.assertEqual(self.request.call_count, 5)

  def test_missing_context_or_incomplete_response(self):
    for fields in ({'prompt_eval_count': 4096}, {'done': False}):
      self.respond('"STOP"', **fields)
      with self.assertRaises(InvalidResponseError):
        self.model.sample_choice('Choose', self.menu)

  def test_optional_logprobs(self):
    model = OllamaModel(logprobs=False)
    self.addCleanup(model.close)
    self.respond('"STOP"')
    self.assertEqual(model.sample_choice('Choose', self.menu)[1], STOP)
    self.assertNotIn('logprobs', self.request.call_args.kwargs['json'])

  def test_failure_is_not_a_refusal(self):
    self.request.return_value = urllib3.HTTPResponse(status=503, body=b'busy')
    with self.assertRaises(RuntimeError):
      self.model.sample_choice('Choose', self.menu)
    self.request.side_effect = urllib3.exceptions.ReadTimeoutError(
        None, '', 'slow'
    )
    with self.assertRaises(TimeoutError):
      self.model.sample_choice('Choose', self.menu)
    self.assertFalse(self.request.call_args.kwargs['retries'])
    self.assertEqual(self.request.call_count, 2)

  def test_free_text(self):
    self.respond('hello')
    self.assertEqual(self.model.sample_text('Ask', terminators=['!']), 'hello')
    body = self.request.call_args.kwargs['json']
    self.assertNotIn('format', body)
    self.assertEqual(body['options']['stop'], ['!'])

  def test_agent_decision_schema_and_diagnostics(self):
    schema = {'type': 'object', 'required': ['candidate']}
    agent = ConcordiaAgent('A', self.model, decision_schema=schema)
    view = View('A', 1, 1, 'private', 1, ('B',), (), ())
    self.respond('{"candidate":"C1"}')
    self.assertEqual(agent.decide(view, ()), '{"candidate":"C1"}')
    self.assertEqual(self.request.call_args.kwargs['json']['format'], schema)
    self.assertEqual(agent.get_last_log()['__act__']['info']['eval_count'], 5)
    for bad in ('{}', '{'):
      self.respond(bad)
      with self.assertRaises(InvalidResponseError):
        self.model.sample_with_info('Decide', schema=schema, max_tokens=128)
