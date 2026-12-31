"""Live Phase 3 benchmark. Run only after checking both servers and GPU load."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import statistics
import subprocess
import threading
import time

import urllib3

from experiments.distributed_eval.agent import ConcordiaAgent
from experiments.distributed_eval.llama_adapter import LlamaCppModel
from experiments.distributed_eval.llm_adapter import OllamaModel
from experiments.distributed_eval.runner import (
    Exchange,
    Message,
    PeerHistory,
    Request,
    STOP,
    View,
)

SCHEMA = {
    'type': 'object',
    'properties': {'candidate': {'enum': ['C1', 'C2', 'C3']}},
    'required': ['candidate'],
    'additionalProperties': False,
}


def run_call(model, i):
  names = tuple(f'Peer_{j:02}' for j in range(30))
  name = names[i]
  peers = tuple(p for p in names if p != name)
  inbox = tuple(
      Request(peer, name, Message(f'C1 item {peer} scores 2. What is yours?'))
      for peer in peers[:4]
  )
  recent = tuple(Exchange(r, Message('My C1 score is 1.')) for r in inbox)
  view = View(
      name,
      1,
      3,
      'Choose the candidate with the lowest penalty. '
      'Your scores are C1=1, C2=2, C3=3. Ask for missing scores.',
      2,
      peers,
      tuple(PeerHistory(p, 1, 1, 1) for p in peers),
      recent,
  )
  agent = ConcordiaAgent(name, model, decision_schema=SCHEMA)
  start = time.monotonic()
  try:
    match i % 4:
      case 0:
        agent.choose(view, (*peers, STOP))
      case 1:
        agent.reply(view, inbox[0])
      case 2:
        agent.decide(view, tuple(Exchange(r, None) for r in inbox))
      case 3:
        agent.request(view, peers[0])
    log = agent.get_last_log()['__act__']
    info = log['info']
    result = dict(
        action=log['action'],
        prompt=info['prompt_eval_count'],
        output=info['eval_count'],
        reason=info['done_reason'],
        probabilities=info.get('probabilities') is not None,
    )
  except Exception as exc:
    result = dict(error=repr(exc))
  result.update(i=i, seconds=time.monotonic() - start)
  print(json.dumps(result), flush=True)
  return result


def benchmark(workers=1, model_class=LlamaCppModel):
  model = model_class(concurrency=workers)
  samples = []
  stop = threading.Event()

  def monitor():
    while not stop.is_set():
      samples.append(
          int(
              subprocess.check_output([
                  'nvidia-smi',
                  '-i',
                  '0',
                  '--query-gpu=memory.used',
                  '--format=csv,noheader,nounits',
              ])
          )
      )
      stop.wait(0.5)

  with ThreadPoolExecutor(1) as sampler:
    monitoring = sampler.submit(monitor)
    try:
      start = time.monotonic()
      with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda i: run_call(model, i), range(12)))
      elapsed = time.monotonic() - start
    finally:
      stop.set()
      model.close()
    monitoring.result()
  valid = [r for r in results if 'error' not in r]
  print(
      json.dumps(
          dict(
              workers=workers,
              peak_mib=max(samples),
              rpm=60 * len(valid) / elapsed,
              median_s=statistics.median(r['seconds'] for r in valid)
              if valid
              else None,
              failures=len(results) - len(valid),
          )
      ),
      flush=True,
  )


def run_suite(counts):
  # Use a dedicated server. Reset the prompt cache before each warm-up.
  for count in counts:
    response = urllib3.request(
        'POST',
        'http://127.0.0.1:11435/api/chat',
        json={'model': 'qwen3.8:27b', 'keep_alive': 0, 'messages': []},
        retries=False,
        timeout=120,
    )
    if response.status != 200:
      raise RuntimeError(response.data)
    warmup = OllamaModel(timeout=300)
    try:
      if 'error' in run_call(warmup, 12):
        raise SystemExit('Warm-up failed')
    finally:
      warmup.close()
    benchmark(count, OllamaModel)


def check_draws(model, prompt, draws=256):
  """Keep the menu and code assignment fixed and vary only the sampling seed."""
  menu = [f'Peer_{i:02}' for i in range(1, 30)] + [STOP]
  counts = dict.fromkeys(menu, 0)
  expected = dict.fromkeys(menu, 0.0)
  max_error = 0.0
  for seed in range(draws):
    _, answer, info = model.sample_choice(prompt, menu, seed=seed)
    counts[answer] += 1
    probabilities = info['probabilities']
    max_error = max(max_error, abs(sum(probabilities.values()) - 1))
    for action in menu:
      expected[action] += probabilities[action]
  print(
      json.dumps(
          dict(
              prompt=prompt,
              draws=draws,
              observed=counts,
              expected=expected,
              max_sum_error=max_error,
          )
      ),
      flush=True,
  )


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--dedicated-server',
      action='store_true',
      help=(
          'Select Ollama and confirm this process can unload the model on'
          ' 11435.'
      ),
  )
  parser.add_argument('--workers', type=int, nargs='+')
  parser.add_argument(
      '--llama',
      action='store_true',
      help='Use a fresh single-slot llama.cpp server on 11436 (default).',
  )
  parser.add_argument(
      '--check-draws',
      action='store_true',
      help='Run two 256-draw llama.cpp calibration checks.',
  )
  args = parser.parse_args()
  if args.check_draws:
    if args.llama or args.dedicated_server or args.workers:
      parser.error('Use --check-draws alone')
    model = LlamaCppModel()
    try:
      check_draws(
          model,
          'Choose one peer to contact or STOP. All peers have the same'
          ' history.',
      )
      check_draws(model, 'Pick one at random.')
    finally:
      model.close()
    raise SystemExit(0)
  if args.llama or not args.dedicated_server:
    if args.dedicated_server or args.workers:
      parser.error('Use --workers only with --dedicated-server for Ollama.')
    model = LlamaCppModel()
    try:
      if 'error' in run_call(model, 12):
        raise SystemExit('Warm-up failed')
    finally:
      model.close()
    benchmark()
  else:
    run_suite(args.workers or [1, 2, 4])
