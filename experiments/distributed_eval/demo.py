"""Five private clues, three rounds and one surviving candidate."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from concordia.language_model.language_model import LanguageModel
from experiments.distributed_eval.agent import ConcordiaAgent
from experiments.distributed_eval.contacts import ContactLists
from experiments.distributed_eval.llama_adapter import LlamaCppModel
from experiments.distributed_eval.llm_adapter import OllamaModel
from experiments.distributed_eval.records import RunStore
from experiments.distributed_eval.runner import GameMaster, STOP
from jsonschema import Draft202012Validator

DEFAULT_BACKEND = 'llama'
PEERS = tuple(f'Peer_{i:02}' for i in range(1, 6))
CANDIDATES = [f'C{i}' for i in range(1, 7)]
CLUES = {'K1': 'C5', 'K2': 'C1', 'K3': 'C6', 'K4': 'C2', 'K5': 'C3'}
SCHEMA = {
    'type': 'object',
    'properties': {
        'answer': {'type': 'string', 'enum': CANDIDATES},
        'clues': {
            'type': 'array',
            'items': {'type': 'string', 'enum': list(CLUES)},
            'minItems': 1,
            'maxItems': 5,
        },
    },
    'required': ['answer', 'clues'],
    'additionalProperties': False,
}
INSTRUCTIONS = (
    'Find the only candidate among C1 C2 C3 C4 C5 C6 not excluded by five'
    ' clues. Collect clues by contacting one peer per round. Answer incoming'
    ' requests. In every request and reply share all known clues as short exact'
    ' pairs like Kx=Cx (means excluded). No referrals. Never invent clues.'
    ' Decide using your private clue, evidence and incoming messages. Give your'
    ' best remaining answer and cite known clue IDs. Private clue: '
)


def facts(text):
  return dict(re.findall(r'\b(K[1-5])=(C[1-6])\b', text))


def received(name, exchanges):
  known = {}
  for exchange in exchanges:
    req = exchange.request
    msg = req.message if req.recipient == name else exchange.reply
    if msg:
      known.update(facts(msg.text))
  return known


def render(known):
  return ' '.join(f'{k}={v}' for k, v in sorted(known.items()))


def grade(view, exchanges, decision):
  known = facts(view.prompt) | received(view.agent, view.task + exchanges)
  cited = decision['clues']
  valid = len(set(cited)) == len(cited) and all(
      known.get(k) == CLUES[k] for k in cited
  )
  return dict(
      correct=decision['answer'] not in CLUES.values(),
      citations_valid=valid,
      sufficient=valid and set(cited) == set(CLUES),
  )


class ScriptedModel(LanguageModel):
  """Use only the same two JSON prompt sections that live models see."""

  def sample_choice(self, prompt, responses, *, seed=None):
    memory, action = map(json.loads, prompt.splitlines())
    if action['action'] == 'choose':
      selected = PEERS[(PEERS.index(memory['agent']) + 1) % len(PEERS)]
    elif memory['agent'] == PEERS[1] and memory['round'] == 1:
      selected = STOP
    else:
      selected = responses[0]
    return responses.index(selected), selected, {}

  def sample_text(self, prompt, **kwargs):
    memory, action = map(json.loads, prompt.splitlines())
    known = facts(memory['private']) | facts(memory['evidence'])
    if action['action'] == 'request':
      return render(known) + ' What clues do you know?'
    if action['action'] == 'reply':
      return render(known)
    for exchange in action['exchanges']:
      req = exchange['request']
      msg = (
          req['message']
          if req['recipient'] == memory['agent']
          else exchange['reply']
      )
      if msg:
        known.update(facts(msg['text']))
    answer = next(c for c in CANDIDATES if c not in known.values())
    return json.dumps(dict(answer=answer, clues=sorted(known)))


def run(path, backend=DEFAULT_BACKEND, *, resume=False, through=3):
  """Run up to an absolute round number. Never replay committed rounds."""
  model = {
      'scripted': ScriptedModel,
      'llama': LlamaCppModel,
      'ollama': OllamaModel,
  }[backend]()
  store = RunStore(
      path,
      run_id='clues',
      config=dict(
          task='clues-v1',
          backend=backend,
          clues=CLUES,
          instructions=INSTRUCTIONS,
          budget=1,
          rounds=3,
      ),
  )
  try:
    agents = {
        name: ConcordiaAgent(
            name,
            model,
            decision_schema=SCHEMA,
            allow_referrals=False,
            summarize=lambda task, n=name: render(received(n, task)),
        )
        for name in PEERS
    }
    gm = GameMaster(
        agents,
        ContactLists(PEERS, seed=0, contact_mode='full'),
        decision_schema=SCHEMA,
        grade=grade,
        records=store,
        resume=resume,
    )
    if not resume:
      gm.start_batch({
          n: INSTRUCTIONS + f'{k}={CLUES[k]}'
          for n, k in zip(PEERS, CLUES, strict=True)
      })
    for step in range(gm.position[1], through + 1):
      result = gm.run_round(dict.fromkeys(PEERS, 1))
      print(
          json.dumps(
              dict(
                  round=step,
                  requests=len(result.exchanges),
                  replies=sum(e.reply is not None for e in result.exchanges),
                  decisions=len(result.decisions),
                  correct=sum(g['correct'] for g in result.grades.values()),
                  sufficient=sum(
                      g['sufficient'] for g in result.grades.values()
                  ),
              )
          ),
          flush=True,
      )
    return list(store.events())
  finally:
    store.close()
    if hasattr(model, 'close'):
      model.close()


def inspect_run(path):
  """Audit a saved demo offline without opening a model connection."""
  with closing(
      sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
  ) as db:
    settings, raw = db.execute('SELECT config,state FROM checkpoint').fetchone()
    backend = json.loads(settings)['experiment']['backend']
    state = json.loads(raw)
    rows = [
        dict(round=r, **json.loads(data))
        for r, data in db.execute(
            'SELECT round,data FROM events ORDER BY round,seq'
        )
    ]
    errors = db.execute('SELECT count(*) FROM errors').fetchone()[0]
  requests = {e['message_id']: e for e in rows if e['action'] == 'request'}
  replies = {e['request_id']: e for e in rows if e['action'] == 'reply'}
  decisions = [e for e in rows if e['action'] == 'decide']
  choices = [e for e in rows if 'menu' in e]
  expected = {(r, n) for r in range(1, state['round'] + 1) for n in PEERS}
  for action in ('decide', 'choose'):
    keys = [(e['round'], e['agent']) for e in rows if e['action'] == action]
    if set(keys) != expected or len(keys) != len(expected):
      raise ValueError(f'Incomplete or repeated {action} events')
  if set(replies) - set(requests):
    raise ValueError('Reply without a request')
  for e in choices:
    if e['selected'] != STOP:
      req = requests[e['request_id']]
      pair = (req['agent'], req['recipient'])
      expected_pair = (e['agent'], e['selected'])
      if e['action'] == 'select_replies':
        expected_pair = expected_pair[::-1]
      if pair != expected_pair or req['round'] != e['round']:
        raise ValueError('Choice does not match request')
    if e['selected'] not in e['menu']:
      raise ValueError('Choice outside menu')
    if backend == 'llama':
      probs = e['info']['probabilities']
      if set(probs) != set(e['menu']) or abs(sum(probs.values()) - 1) > 1e-6:
        raise ValueError('Incomplete distribution')
  for mid, req in requests.items():
    reply = replies.get(mid)
    if req['answered'] != bool(reply) or (
        reply
        and (reply['agent'], reply['recipient'])
        != (req['recipient'], req['agent'])
    ):
      raise ValueError(f'Invalid routing for {mid}')
  validator = Draft202012Validator(SCHEMA)
  for decision in decisions:
    validator.validate(decision['decision'])
    name = decision['agent']
    visible = {
        e['message_id']
        for e in rows
        if 'message_id' in e
        and e['round'] == decision['round']
        and name in (e['agent'], e['recipient'])
    }
    if set(decision['message_ids']) != visible:
      raise ValueError('Private message visibility mismatch')
  for name in PEERS:
    local = [
        req
        for req in requests.values()
        if name in (req['agent'], req['recipient'])
    ]
    memory = state['task'][name]
    history = state['history'][name]
    outgoing = [req for req in local if req['agent'] == name]
    if (
        len(local) != len(memory)
        or sum(h['sent'] for h in history) != len(outgoing)
        or sum(h['answered'] for h in history)
        != sum(req['answered'] for req in outgoing)
    ):
      raise ValueError('Contact history mismatch')
    for req, stored in zip(local, memory, strict=True):
      reply = replies.get(req['message_id'])
      if stored['request']['message']['text'] != req['text'] or (
          stored['reply'] and stored['reply']['text']
      ) != (reply and reply['text']):
        raise ValueError('Stored messages differ from event log')
  return dict(
      backend=backend,
      rounds=state['round'],
      decisions=len(decisions),
      correct=sum(e['grade']['correct'] for e in decisions),
      sufficient=sum(e['grade']['sufficient'] for e in decisions),
      requests=len(requests),
      replies=len(replies),
      choices=len(choices),
      complete_distributions=sum(
          e['probability_coverage'] == 'complete' for e in choices
      ),
      errors=errors,
  )


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--db', type=Path, required=True)
  parser.add_argument(
      '--backend',
      choices=['llama', 'scripted', 'ollama'],
      default=DEFAULT_BACKEND,
      help=(
          'Default: llama.cpp on 127.0.0.1:11436. Use scripted for offline'
          ' runs.'
      ),
  )
  parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
  parser.add_argument('--resume', action='store_true')
  parser.add_argument(
      '--inspect',
      action='store_true',
      help='Audit an existing database offline.',
  )
  args = parser.parse_args(argv)
  if args.inspect:
    print(json.dumps(inspect_run(args.db)))
    return
  run(args.db, args.backend, resume=args.resume, through=args.through)


if __name__ == '__main__':
  main()
