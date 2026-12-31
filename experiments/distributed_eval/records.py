"""Private experiment records. Agents never receive the database or event log."""

from collections import defaultdict, deque
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import json
import os
import random
import sqlite3


def _dump(value):
  return json.dumps(
      value, allow_nan=False, separators=(',', ':'), sort_keys=True
  )


# Each game-master callback runs synchronously on one worker. In particular,
# select_replies may call the model twice before returning to the game master.
_capture = ContextVar('distributed_eval_capture', default=None)


def record_action(agent):
  logs = _capture.get()
  if logs is not None:
    logs.append(deepcopy(agent.get_last_log()['__act__']))


class RoundTrace:
  """Buffer diagnostics by agent until all parallel stages have completed."""

  def __init__(self, agents):
    self.logs = {name: defaultdict(deque) for name in agents}
    self.selected = {}
    self.raw_decisions = {}
    self.failures = {}

  def call(self, name, method, view, *args):
    token = _capture.set(self.logs[view.agent][name])
    try:
      answer = method(view, *args)
      if name == 'select_replies':
        self.selected[view.agent] = answer
      return answer
    except Exception as exc:
      self.failures[id(exc)] = (view.agent, name)
      raise
    finally:
      _capture.reset(token)

  def events(self, result, budgets):
    """Assign message IDs in request order, independent of worker timing."""
    events = []
    inbox = {n: {} for n in self.logs}
    visible = {n: [] for n in self.logs}
    prefix = f'{result.batch}.{result.round}.'

    def emit(agent, action, **fields):
      logs = self.logs[agent][action]
      log = logs.popleft() if logs else {}
      info = log.get('info', {})
      if 'menu' in fields:
        probs = info.get('probabilities')
        fields['probability_coverage'] = (
            'complete'
            if probs is not None and set(probs) == set(fields['menu'])
            else 'unavailable'
        )
      events.append(
          dict(
              agent=agent,
              action=action,
              info=info,
              raw=log.get(
                  'response',
                  self.raw_decisions.get(agent) if action == 'decide' else None,
              ),
              **fields,
          )
      )

    def message(sender, recipient, msg, mid, parent=None, **fields):
      emit(
          sender,
          'reply' if parent else 'request',
          message_id=mid,
          request_id=parent or mid,
          recipient=recipient,
          text=msg.text,
          referral=msg.referral,
          **fields,
      )
      for name in (sender, recipient):
        visible[name].append(mid)

    numbered = enumerate(result.exchanges, 1)
    for choice in result.choices:
      name = choice.agent
      peer = choice.selected
      mid = None
      if peer != 'STOP':
        i, exchange = next(numbered)
        mid = prefix + str(i)
        inbox[peer][name] = (mid, exchange)
      emit(name, 'choose', menu=choice.menu, selected=peer, request_id=mid)
      if mid:
        message(
            name,
            peer,
            exchange.request.message,
            mid,
            answered=exchange.reply is not None,
        )

    for name, requests in inbox.items():
      if not requests:
        continue
      selected = self.selected[name]
      draws = self.logs[name]['select_replies']
      if draws:
        while draws:
          log = draws[0]
          peer = log['response']
          emit(
              name,
              'select_replies',
              menu=log['menu'],
              selected=peer,
              request_id=requests[peer][0] if peer in requests else None,
              inbox={p: item[0] for p, item in requests.items()},
          )
      else:
        # A scripted policy returns one tuple. Do not invent model draws.
        emit(
            name,
            'select_replies',
            menu=list(requests),
            selected=selected,
            inbox={p: item[0] for p, item in requests.items()},
        )
      for peer in selected:
        mid, exchange = requests[peer]
        message(name, peer, exchange.reply, mid + '.reply', mid)

    for name, decision in result.decisions.items():
      emit(
          name,
          'decide',
          decision=decision,
          grade=result.grades[name],
          budget=budgets[name],
          message_ids=visible[name],
      )
    if any(q for logs in self.logs.values() for q in logs.values()):
      raise RuntimeError('Unlinked model calls')
    return events


class RunStore:
  """One private SQLite file per run. Only the coordinator writes to it."""

  def __init__(self, path, *, run_id, config, rng=None):
    if not isinstance(run_id, str) or not run_id:
      raise ValueError('Supply a run ID')
    self.run_id = run_id
    self.config = deepcopy(config)
    self.rng = rng if rng is not None else random.Random(0)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
      if os.fstat(fd).st_mode & 0o077:
        raise PermissionError('Run records require a private file (0600)')
    finally:
      os.close(fd)
    self.db = sqlite3.connect(path)
    self.db.executescript("""
        CREATE TABLE IF NOT EXISTS checkpoint(
          singleton INTEGER PRIMARY KEY CHECK(singleton=1),
          run_id TEXT, config TEXT, batch INTEGER, next_round INTEGER,
          state TEXT, checksum TEXT, event_count INTEGER);
        CREATE TABLE IF NOT EXISTS events(
          run_id TEXT, batch INTEGER, round INTEGER, seq INTEGER,
          agent TEXT, action TEXT, data TEXT,
          PRIMARY KEY(run_id,batch,round,seq));
        CREATE TABLE IF NOT EXISTS errors(
          run_id TEXT, batch INTEGER, round INTEGER, agent TEXT,
          action TEXT, error_type TEXT, detail TEXT);
    """)

  def close(self):
    self.db.close()

  def load(self, settings, resume):
    signature = _dump(dict(version=1, experiment=self.config, **settings))
    row = self.db.execute('SELECT * FROM checkpoint').fetchone()
    if row is None:
      if resume or self.db.execute('SELECT 1 FROM events LIMIT 1').fetchone():
        raise ValueError('Missing checkpoint')
      self._settings = signature
      return None
    if not resume:
      raise ValueError('Existing run requires resume=True')
    _, run, config, batch, step, raw, checksum, count = row
    if run != self.run_id or config != signature:
      raise ValueError('Run or configuration mismatch')
    if (
        hashlib.sha256(raw.encode()).hexdigest() != checksum
        or self.db.execute('SELECT count(*) FROM events').fetchone()[0] != count
    ):
      raise ValueError('Damaged checkpoint or missing events')
    state = json.loads(raw)
    if (state['batch'], state['round'] + 1) != (batch, step):
      raise ValueError('Invalid checkpoint position')
    self._settings = signature
    return state

  def commit(self, previous, state, events):
    batch, step = state['batch'], state['round']
    raw = _dump(state)
    checksum = hashlib.sha256(raw.encode()).hexdigest()
    with self.db:
      self.db.execute('BEGIN IMMEDIATE')
      row = self.db.execute(
          'SELECT run_id,config,batch,next_round,event_count FROM checkpoint'
      ).fetchone()
      expected = (self.run_id, self._settings, previous[0], previous[1] + 1)
      if (row is None and previous != (0, 0)) or (row and row[:4] != expected):
        raise RuntimeError('Stale checkpoint')
      self.db.executemany(
          'INSERT INTO events VALUES (?,?,?,?,?,?,?)',
          (
              (self.run_id, batch, step, i, e['agent'], e['action'], _dump(e))
              for i, e in enumerate(events, 1)
          ),
      )
      self.db.execute(
          'INSERT OR REPLACE INTO checkpoint VALUES (1,?,?,?,?,?,?,?)',
          (
              self.run_id,
              self._settings,
              batch,
              step + 1,
              raw,
              checksum,
              (row[4] if row else 0) + len(events),
          ),
      )

  def error(self, batch, step, exc, source):
    with self.db:
      self.db.execute(
          'INSERT INTO errors VALUES (?,?,?,?,?,?,?)',
          (self.run_id, batch, step, *source, type(exc).__name__, str(exc)),
      )

  def errors(self):
    for batch, step, agent, action, kind, detail in self.db.execute(
        'SELECT batch,round,agent,action,error_type,detail FROM errors WHERE'
        ' run_id=? ORDER BY rowid',
        (self.run_id,),
    ):
      yield dict(
          run_id=self.run_id,
          batch=batch,
          round=step,
          agent=agent,
          action=action,
          error_type=kind,
          detail=detail,
      )

  def events(self):
    """Experiment-only access to original messages and model metadata."""
    for batch, step, seq, raw in self.db.execute(
        'SELECT batch,round,seq,data FROM events WHERE run_id=? ORDER BY'
        ' batch,round,seq',
        (self.run_id,),
    ):
      yield dict(
          run_id=self.run_id,
          batch=batch,
          round=step,
          seq=seq,
          **json.loads(raw),
      )
