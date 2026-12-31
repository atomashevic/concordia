"""Concordia calls to a local llama.cpp server with complete choice scores."""

import json
import math
import random
import string
import time

from concordia.language_model import language_model as lm
from jsonschema import Draft202012Validator, ValidationError
import urllib3

CODES = string.ascii_uppercase + 'abcd'


def _draw_key(prompt):
  """Pair code assignments across conditions without using private evidence."""
  try:
    memory, action = map(json.loads, prompt.split('\n'))
    return (
        memory['agent'],
        memory['batch'],
        memory['round'],
        action['action'],
        action['remaining'],
    )
  except (ValueError, TypeError, KeyError):
    # Standalone LanguageModel calls have no game-master coordinates.
    return prompt


def _distribution(data, mapping, ids):
  """Reject incomplete support. Never normalize, retry or resample a draw."""
  try:
    (row,) = data['completion_probabilities']
    selected = data['content']
    if (
        data['tokens_predicted'] != 1
        or row['token'] != selected
        or row['id'] != ids[selected]
        or selected not in mapping
    ):
      raise ValueError('Choice and token disagree')
    probs = {}
    for item in row['top_probs']:
      code, p = item['token'], item['prob']
      if (
          item['id'] != ids[code]
          or code in probs
          or type(p) not in (int, float)
          or not 0 < p <= 1
      ):
        raise ValueError('Bad code or probability')
      probs[code] = p
    if (
        probs.keys() != mapping.keys()
        or not math.isclose(math.fsum(probs.values()), 1, abs_tol=1e-6)
        or row['prob'] != probs[selected]
    ):
      raise ValueError('Incomplete or inconsistent action probabilities')
    return {peer: probs[code] for code, peer in mapping.items()}
  except (TypeError, ValueError, KeyError) as exc:
    raise lm.InvalidResponseError(
        'Invalid llama.cpp choice distribution'
    ) from exc


class LlamaCppModel(lm.LanguageModel):
  """One shared model per run. The server draws the action in one token."""

  def __init__(
      self,
      *,
      endpoint='http://127.0.0.1:11436',
      run_seed=0,
      concurrency=1,
      timeout=120,
  ):
    if type(concurrency) is not int or concurrency < 1:
      raise ValueError('concurrency must be positive')
    self._client = urllib3.PoolManager(maxsize=concurrency, block=True)
    self._endpoint = endpoint.rstrip('/')
    self._timeout = timeout
    self._run_seed = run_seed
    self._ids = {}
    try:
      for code in CODES:
        tokens = self._post('tokenize', content=code, add_special=False).get(
            'tokens'
        )
        if (
            not isinstance(tokens, list)
            or len(tokens) != 1
            or type(tokens[0]) is not int
            or tokens[0] in self._ids.values()
        ):
          raise ValueError(f'Expected a unique single token for {code}')
        self._ids[code] = tokens[0]
    except Exception:
      self.close()
      raise

  def record_config(self):
    return dict(
        endpoint=self._endpoint, run_seed=self._run_seed, codes=self._ids
    )

  def close(self):
    self._client.clear()

  def _post(self, path, *, timeout=None, **body):
    try:
      response = self._client.request(
          'POST',
          f'{self._endpoint}/{path}',
          json=body,
          retries=False,
          redirect=False,
          timeout=self._timeout if timeout is None else timeout,
      )
    except urllib3.exceptions.TimeoutError as exc:
      raise TimeoutError(f'llama.cpp {path} timed out') from exc
    if response.status != 200:
      raise RuntimeError(f'llama.cpp {path} HTTP {response.status}')
    try:
      data = response.json()
      if not isinstance(data, dict) or 'error' in data:
        raise ValueError()
      return data
    except ValueError as exc:
      raise lm.InvalidResponseError(f'Invalid {path} response') from exc

  def _complete(
      self, prompt, *, max_tokens, seed=None, timeout=None, **options
  ):
    start = time.monotonic()
    formatted = self._post(
        'apply-template',
        timeout=timeout,
        messages=[dict(role='user', content=prompt)],
    )
    if not isinstance(formatted.get('prompt'), str) or not formatted['prompt']:
      raise lm.InvalidResponseError('Missing chat template output')
    if seed is not None:
      options['seed'] = seed
    data = self._post(
        'completion',
        prompt=formatted['prompt'],
        timeout=timeout,
        n_predict=max_tokens,
        stream=False,
        **options,
    )
    if (
        data.get('stop') is not True
        or data.get('truncated') is not False
        or not isinstance(data.get('content'), str)
        or not data['content'].strip()
    ):
      raise lm.InvalidResponseError('Incomplete, truncated or empty completion')
    info = dict(
        prompt_eval_count=data.get('tokens_evaluated'),
        eval_count=data.get('tokens_predicted'),
        done_reason=data.get('stop_type'),
        model=data.get('model'),
        seconds=time.monotonic() - start,
        timings=data.get('timings'),
        seed=seed,
    )
    return data, info

  def sample_choice(self, prompt, responses, *, seed=None):
    menu = list(responses)
    if (
        not 1 <= len(menu) <= len(CODES)
        or not all(isinstance(x, str) for x in menu)
        or len(set(menu)) != len(menu)
    ):
      raise ValueError('Expected 1–30 distinct string options')
    rng = random.Random(json.dumps([self._run_seed, _draw_key(prompt)]))
    shuffled = menu.copy()
    rng.shuffle(shuffled)
    mapping = dict(zip(CODES[: len(menu)], shuffled, strict=True))
    if seed is None:
      seed = rng.randrange(2**32 - 1)
    # Adding the same constant preserves relative logits. Top-k then keeps
    # exactly the menu, which we verify against the returned token IDs.
    data, info = self._complete(
        prompt
        + '\nReturn only the single letter for your choice. Codes: '
        + json.dumps(mapping, ensure_ascii=False),
        max_tokens=1,
        seed=seed,
        temperature=1.0,
        logit_bias=[[self._ids[c], 64.0] for c in mapping],
        samplers=['top_k', 'temperature'],
        top_k=len(menu),
        n_probs=len(menu),
        post_sampling_probs=True,
    )
    probabilities = _distribution(data, mapping, self._ids)
    answer = mapping[data['content']]
    info.update(
        probabilities=probabilities, code_map=mapping, code=data['content']
    )
    return menu.index(answer), answer, info

  def sample_with_info(self, prompt, *, max_tokens, schema=None, **options):
    if schema is not None:
      options['json_schema'] = schema
    data, info = self._complete(prompt, max_tokens=max_tokens, **options)
    text = data['content']
    if schema is not None:
      try:
        Draft202012Validator(schema).validate(json.loads(text))
      except (ValueError, ValidationError) as exc:
        raise lm.InvalidResponseError('Invalid llama.cpp decision') from exc
    return text, info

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
    return self.sample_with_info(
        prompt,
        max_tokens=max_tokens,
        stop=list(terminators),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        timeout=timeout,
        seed=seed,
    )[0]
