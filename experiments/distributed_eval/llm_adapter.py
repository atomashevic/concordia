"""Shared, bounded Ollama client for synchronous Concordia agents."""

import json
import math
import time

from concordia.language_model import language_model as lm
from jsonschema import Draft202012Validator, ValidationError
import urllib3


def _probabilities(tokens, menu):
  """Only accept a complete distribution over whole, single-token answers."""
  if not isinstance(tokens, list) or len(tokens) != 1:
    return None
  try:
    entries = tokens[0]['top_logprobs']
    probs = {json.loads(e['token']): math.exp(e['logprob']) for e in entries}
  except (KeyError, TypeError, ValueError, OverflowError):
    return None
  if (
      len(entries) == len(menu)
      and probs.keys() == set(menu)
      and math.isclose(sum(probs.values()), 1, abs_tol=1e-6)
  ):
    return probs
  return None


class OllamaModel(lm.LanguageModel):
  """Share one instance across all agents. The game master schedules calls."""

  def __init__(
      self,
      *,
      endpoint='http://127.0.0.1:11435/api/chat',
      model='qwen3.8:27b',
      concurrency=1,
      timeout=120,
      logprobs=True,
  ):
    if type(concurrency) is not int or concurrency < 1:
      raise ValueError('concurrency must be positive')
    self._client = urllib3.PoolManager(maxsize=concurrency, block=True)
    self._endpoint = endpoint
    self._model = model
    self._timeout = timeout
    self._logprobs = logprobs

  def record_config(self):
    return dict(
        endpoint=self._endpoint, model=self._model, logprobs=self._logprobs
    )

  def close(self):
    self._client.clear()

  def sample_with_info(
      self,
      prompt,
      *,
      max_tokens,
      schema=None,
      choice=False,
      seed=None,
      timeout=None,
      **options,
  ):
    options.update(num_ctx=4096, num_predict=max_tokens)
    if seed is not None:
      options['seed'] = seed
    body = dict(
        model=self._model,
        stream=False,
        think=False,
        keep_alive='2m',
        messages=[dict(role='user', content=prompt)],
        options=options,
    )
    if schema is not None:
      body['format'] = schema
    if choice and self._logprobs:
      body.update(logprobs=True, top_logprobs=20)
    start = time.monotonic()
    try:
      response = self._client.request(
          'POST',
          self._endpoint,
          json=body,
          retries=False,
          redirect=False,
          timeout=self._timeout if timeout is None else timeout,
      )
    except urllib3.exceptions.TimeoutError as exc:
      raise TimeoutError('Ollama request timed out') from exc
    if response.status != 200:
      raise RuntimeError(
          f'Ollama HTTP {response.status}: {response.data[:256]!r}'
      )
    try:
      data = response.json()
      text = data['message']['content']
      if (
          data.get('done') is not True
          or data.get('error')
          or not isinstance(text, str)
          or not text.strip()
      ):
        raise ValueError('Empty or incomplete output')
      if data.get('prompt_eval_count', 0) >= options['num_ctx']:
        raise ValueError('Prompt exhausts the context window')
      if schema is not None:
        Draft202012Validator(schema).validate(json.loads(text))
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
      raise lm.InvalidResponseError(
          f'Invalid Ollama response: {type(exc).__name__}'
      ) from exc
    info = {
        key: data.get(key)
        for key in (
            'model',
            'done_reason',
            'prompt_eval_count',
            'eval_count',
            'total_duration',
            'load_duration',
            'prompt_eval_duration',
            'eval_duration',
        )
    }
    info['seconds'] = time.monotonic() - start
    if choice:
      tokens = data.get('logprobs')
      info.update(
          logprobs=tokens, probabilities=_probabilities(tokens, schema['enum'])
      )
    return text, info

  def sample_choice(self, prompt, responses, *, seed=None):
    menu = list(responses)
    if (
        not menu
        or not all(isinstance(x, str) for x in menu)
        or len(set(menu)) != len(menu)
    ):
      raise ValueError('Expected distinct options')
    schema = {'type': 'string', 'enum': menu}
    text, info = self.sample_with_info(
        prompt + '\nReturn one JSON string from ' + json.dumps(menu),
        schema=schema,
        choice=True,
        max_tokens=32,
        seed=seed,
    )
    answer = json.loads(text)
    return menu.index(answer), answer, info

  def sample_text(
      self,
      prompt,
      *,
      max_tokens=lm.DEFAULT_MAX_TOKENS,
      terminators=lm.DEFAULT_TERMINATORS,
      temperature=lm.DEFAULT_TEMPERATURE,
      top_p=lm.DEFAULT_TOP_P,
      top_k=lm.DEFAULT_TOP_K,
      timeout=lm.DEFAULT_TIMEOUT_SECONDS,
      seed=None,
  ):
    text, _ = self.sample_with_info(
        prompt,
        max_tokens=max_tokens,
        stop=list(terminators),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        timeout=timeout,
        seed=seed,
    )
    return text
