"""Check llama.cpp request construction and strict action validation offline."""

import json
import unittest
from unittest import mock

from concordia.language_model.language_model import InvalidResponseError
from experiments.distributed_eval.agent import ConcordiaAgent
from experiments.distributed_eval.llama_adapter import CODES, LlamaCppModel
from experiments.distributed_eval.runner import STOP, View
import urllib3


class LlamaCppTest(unittest.TestCase):

  def setUp(self):
    self.calls = []
    self.mutate = lambda data: None
    self.text = 'Hello'
    patch = mock.patch.object(
        urllib3.PoolManager, 'request', side_effect=self.respond
    )
    self.request = patch.start()
    self.addCleanup(patch.stop)
    self.model = LlamaCppModel(run_seed=47)
    self.addCleanup(self.model.close)
    self.menu = tuple(f'Peer_{i:02}' for i in range(1, 30)) + (STOP,)

  def respond(self, method, url, **kwargs):
    body = kwargs['json']
    self.assertFalse(kwargs['retries'])
    if url.endswith('/tokenize'):
      data = dict(tokens=[ord(body['content'])])
    elif url.endswith('/apply-template'):
      data = dict(prompt=body['messages'][0]['content'])
    else:
      self.calls.append(body)
      data = dict(
          stop=True,
          truncated=False,
          tokens_evaluated=100,
          content=self.text,
          tokens_predicted=1,
      )
      if 'n_probs' in body:
        n = body['n_probs']
        entries = [dict(token=c, id=ord(c), prob=1 / n) for c in CODES[:n]]
        data.update(
            content='A',
            completion_probabilities=[dict(entries[0], top_probs=entries)],
        )
      self.mutate(data)
    return urllib3.HTTPResponse(status=200, body=json.dumps(data).encode())

  def test_full_menu(self):
    index, answer, info = self.model.sample_choice('choose', self.menu)
    self.assertEqual(self.menu[index], answer)
    self.assertEqual(info['code_map']['A'], answer)
    self.assertEqual(info['probabilities'], dict.fromkeys(self.menu, 1 / 30))
    (call,) = self.calls
    self.assertEqual(call['n_predict'], 1)
    self.assertEqual(call['top_k'], 30)
    self.assertEqual(call['samplers'], ['top_k', 'temperature'])
    self.assertTrue(call['post_sampling_probs'])
    self.assertEqual(call['logit_bias'], [[ord(c), 64.0] for c in CODES])

  def test_paired_assignments(self):
    def draw(private, remaining):
      prompt = json.dumps(dict(agent='A', batch=1, round=1, private=private))
      prompt += '\n' + json.dumps(dict(action='choose', remaining=remaining))
      return self.model.sample_choice(prompt, self.menu)[2]

    first = draw('one', 2)
    other = draw('two', 2)
    self.assertEqual(first['code_map'], other['code_map'])
    self.assertEqual(first['seed'], other['seed'])
    self.assertNotEqual(first['code_map'], draw('one', 1)['code_map'])
    self.assertEqual(
        self.model.sample_choice('choose', [STOP], seed=7)[1], STOP
    )
    self.assertEqual(self.calls[-1]['seed'], 7)

  def test_invalid_menu(self):
    for menu in ([], [STOP, STOP], [*self.menu, 'extra'], [1]):
      with self.assertRaises(ValueError):
        self.model.sample_choice('choose', menu)
    self.assertFalse(self.calls)

  def test_bad_tokenizer(self):
    for tokens in ([1, 2], [1]):
      self.request.side_effect = lambda *a, **kw: urllib3.HTTPResponse(
          status=200, body=json.dumps(dict(tokens=tokens)).encode()
      )
      with self.assertRaises(ValueError):
        LlamaCppModel()

  def test_invalid_probabilities_abort_without_retry(self):
    for change in (
        lambda row: row['top_probs'].pop(),
        lambda row: row['top_probs'][-1].update(prob=0.1),
        lambda row: row['top_probs'][-1].update(prob=float('nan')),
        lambda row: row['top_probs'][-1].update(token='A', id=ord('A')),
        lambda row: row['top_probs'][-1].update(token='!', id=33),
        lambda row: row.update(token='B'),
        lambda row: row.update(prob=1),
    ):
      self.mutate = lambda data: change(data['completion_probabilities'][0])
      with self.assertRaises(InvalidResponseError):
        self.model.sample_choice('choose', self.menu)
    self.assertEqual(len(self.calls), 7)

  def test_free_text_and_schema(self):
    self.assertEqual(self.model.sample_text('ask', terminators=['!']), 'Hello')
    self.assertEqual(self.calls[-1]['stop'], ['!'])
    schema = {'type': 'object', 'required': ['candidate']}
    agent = ConcordiaAgent('A', self.model, decision_schema=schema)
    view = View('A', 1, 1, 'private', 2, ('B',), (), ())
    self.text = '{"candidate":"C1"}'
    self.assertEqual(agent.decide(view, ()), self.text)
    self.assertEqual(self.calls[-1]['json_schema'], schema)
    for self.text in ('{}', '{'):
      with self.assertRaises(InvalidResponseError):
        self.model.sample_with_info('decide', schema=schema, max_tokens=20)

  def test_error_is_not_stop(self):
    self.mutate = lambda data: data.update(truncated=True)
    with self.assertRaises(InvalidResponseError):
      self.model.sample_choice('choose', self.menu)
    self.request.side_effect = urllib3.exceptions.ReadTimeoutError(
        None, '', 'slow'
    )
    with self.assertRaises(TimeoutError):
      self.model.sample_choice('choose', self.menu)

  def test_http_and_template_errors(self):
    with self.assertRaises(ValueError):
      LlamaCppModel(concurrency=0)
    self.request.side_effect = None
    self.request.return_value = urllib3.HTTPResponse(status=503, body=b'busy')
    with self.assertRaises(RuntimeError):
      self.model.sample_text('ask')
    for body in (b'{}', b'{"error":"unavailable"}', b'{'):
      self.request.return_value = urllib3.HTTPResponse(status=200, body=body)
      with self.assertRaises(InvalidResponseError):
        self.model.sample_text('ask')
