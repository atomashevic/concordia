# Concordia implementation plan

Aleksandar builds the reusable simulation in `experiments/distributed_eval/`. Milica Marković supplies the first experiment's scores, prompts, evidence checks, grading, baseline policies and analysis. [DESIGN.md](DESIGN.md) defines the research design.

Phases 1–5 are implemented with Python 3.14. The default inference backend is llama.cpp. Upstream Concordia is unchanged. The [handover guide](experiments/distributed_eval/README.md) covers the five-agent demo.

## 1. Python game master

The [game master](experiments/distributed_eval/runner.py) controls timing, routing and visibility. The experiment supplies agents, a JSON Schema and a grader. Call `start_batch(prompts)` with one private prompt per agent, then `run_round(budgets)` once per round. Each call returns the choices, exchanges, validated decisions and grades.

1. Freeze memory and contact lists. Assign each agent its outgoing budget.
2. Let each agent choose one peer at a time without replacement or stop. Collect private requests before delivery. Each request costs one unit.
3. Deliver complete inboxes. Each recipient chooses up to two requests to answer and can decline all of them. Generate each reply from the original request and the recipient's starting knowledge. Exclude other incoming messages from the reply prompt.
4. Deliver replies. Agents use all received messages, including unanswered requests, in their end-of-round JSON decisions. Validate decisions and call the grader.
5. Commit memory, reciprocal access and referrals in a stable order. Clear task memory at batch boundaries. Retain social memory.

[Contact lists](experiments/distributed_eval/contacts.py) accept referrals in requests and replies, including unanswered requests. The sender must know the referred peer at the start of the round.

Each agent callback must use only its supplied observations. The game master withholds other incoming messages when generating a reply. Agent implementations must keep the inbox out of subsequent reply prompts. Invalid actions, invalid JSON or grading errors abort the round before the game master updates state.

**Offline verification.** The [scripted tests](experiments/distributed_eval/runner_test.py) compare one and four workers over five batches of eight rounds with 30 agents in both contact modes. The scripts exercise the protocol using a toy decision schema. Run from the repository root.

```bash
uv venv --python 3.14 .venv  # Only for a new checkout
uv pip install jsonschema absl-py pytest-xdist coverage urllib3
export COVERAGE_FILE=.venv/.coverage
.venv/bin/python -m coverage run --branch -m pytest -n 0 -q experiments/distributed_eval
.venv/bin/python -m coverage report -m experiments/distributed_eval/{contacts,runner,agent,llama_adapter,llm_adapter,records}.py
```

## 2. Concordia agents and memory

Create one [ConcordiaAgent](experiments/distributed_eval/agent.py) per peer. Pass the same decision schema to each agent and to the game master.

```python
from experiments.distributed_eval.llama_adapter import LlamaCppModel

model = LlamaCppModel(run_seed=42)
agents = {
    name: ConcordiaAgent(name, model, decision_schema=schema)
    for name in contacts.peers
}
gm = GameMaster(agents, contacts, decision_schema=schema, grade=grade)
gm.start_batch(private_prompts)
result = gm.run_round(budgets)
```

- `BoundedMemory` renders the agent's private prompt, contacts, peer histories and last four exchanges. Pass `group_labels` to display the groups of current contacts. The optional `summarize` function receives the agent's prior exchanges in the current batch and returns a compact evidence tally.
- The game master retains social history across batches. Its optional `observe_peer` function maps a received message to a `PeerObservation` containing expertise and a correction flag. Without this function, the runner records interaction counts only.
- `DirectAct` calls the model for partner and reply choices, messages and JSON decisions. A final line of the form `refer: Peer_07` supplies a referral. Only reply selection sees the full inbox before decisions. Each reply sees one request and the starting memory.
- Component state stores the rendered starting view. The game master owns committed state. Phase 4 restores committed state.

The [agent tests](experiments/distributed_eval/agent_test.py) replay both contact modes through Concordia with a fake model. They compare every round with phase 1 and inspect the prompts for visibility, delayed forwarding and memory resets. Phase 3 measures token use with populated inboxes. The four-exchange limit applies to prior conversations only.

## 3. Ollama adapter (fallback)

Create one [OllamaModel](experiments/distributed_eval/llm_adapter.py) and pass it to all agents. Set `concurrency` and the game master's `workers` to the same value. Call `model.close()` after the run. The game master serializes each agent's actions and waits at each stage.

The adapter sends the eligible options as a JSON string enum and validates the selected option. It sends the decision schema to Ollama and validates the returned JSON locally. Requests and replies use free text. An invalid response, timeout or HTTP failure aborts the round. The adapter never draws a replacement or converts an error to STOP.

Each agent exposes its most recent call under `get_last_log()['__act__']`. The `info` field includes token counts, timings and the finish reason. Choices also include raw token log probabilities when available. The `probabilities` field is null unless one token represents the entire answer and the alternatives cover the exact menu with total probability one. Set `logprobs=False` for servers without token scores. Phase 4 captures each call before the next action replaces it.

| Setting | Starting value |
|---|---|
| Endpoint | `http://127.0.0.1:11435/api/chat` |
| Model | `qwen3.8:27b`, Q4_K_M |
| Request settings | `think=false`, `options.num_ctx=4096`, `keep_alive="2m"` |
| Existing server settings | `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0` |
| Concurrent requests | 1 for development, then benchmark 1, 2 and 4 |

[Offline tests](experiments/distributed_eval/llm_adapter_test.py) cover 29 peers plus STOP, invalid outputs, HTTP errors, timeouts, context exhaustion and probability coverage.

**A30 benchmark.** Check GPU use, CPU load, RAM, disk space and loaded models on both ports before starting. Use a dedicated server on 11435. The [benchmark](experiments/distributed_eval/benchmark.py) unloads the specified model before each condition to clear the prompt cache. Never point it at a shared service. Leave port 11434 unchanged.

```bash
nohup .venv/bin/python -m experiments.distributed_eval.benchmark --dedicated-server >.venv/benchmark.log 2>&1 </dev/null &
```

Each condition excludes one warm-up call and runs the same 12 prompts, three per action type. Each view has 29 peer histories and four prior exchanges. Decisions include four current requests. Throughput divides successful calls by elapsed minutes. Median latency covers successful calls. Peak memory is total device use sampled every 0.5 seconds, including other jobs.

**31 December 2026.** The shared A30 on `pvgpu1` ran Ollama 0.40.25-rc0 with the settings above. Other jobs were active. Server logs confirmed full prompt evaluation for the retained trials. We discarded two trials that reused cached prompts.

| Workers | Successful calls/min | Median latency (s) | Peak device memory (MiB) | Failures |
|---|---:|---:|---:|---:|
| 1 | 14.47 | 4.13 | 19,224 | 0/12 |
| 2 | 14.32 | 8.10 | 19,224 | 0/12 |
| 4 | 14.14 | 10.94 | 19,224 | 0/12 |

Use one worker for the pilot. The short runs showed similar throughput and the lowest median latency with one worker. Prompts used 1,710–2,030 tokens. In a separate check with 29 short requests, reply selection used 3,194 and 3,183 input tokens. The decision used 3,065. Recheck the 4,096-token limit with the experiment's actual messages and schema. None of the nine measured partner choices yielded a complete action distribution. Peer IDs spanned multiple tokens.

## 3b. llama.cpp for complete action probabilities

Use [LlamaCppModel](experiments/distributed_eval/llama_adapter.py) for the experiment. Ollama remains available for runs that do not require full choice probabilities. The [launcher](experiments/distributed_eval/serve_llama.sh) uses the llama.cpp executable bundled with Ollama and the existing Qwen Q4_K_M model blob on the shared home directory. It starts a separate, single-slot server with thinking off. It does not require an Ollama service. The executable, CUDA library directory and model path are specific to this installation.

Check the GPU, RAM, load, disk and loaded models on ports 11434 and 11435 first. Start a fresh server on an unused port 11436. Run the benchmark once per fresh server to avoid prompt cache reuse. Run the two commands after the server reports healthy, waiting for each job to finish before starting the next.

```bash
nohup bash experiments/distributed_eval/serve_llama.sh >.venv/llama-server.log 2>&1 </dev/null &
server_pid=$!
curl --retry 20 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:11436/health
nohup .venv/bin/python -m experiments.distributed_eval.benchmark >.venv/llama-bench.log 2>&1 </dev/null &
wait $!
nohup .venv/bin/python -m experiments.distributed_eval.benchmark --check-draws >.venv/llama-draws.log 2>&1 </dev/null &
wait $!
kill -TERM "$server_pid"
```

For a simulation, keep the server running and use the phase 2 example with one shared model. Close the client when the run ends.

```python
from experiments.distributed_eval.llama_adapter import LlamaCppModel

model = LlamaCppModel(run_seed=42)
```

The client verifies 30 distinct single-token codes at startup. It permutes the menu, including STOP, using the run seed, agent, batch, round, action and remaining budget or reply capacity. Matched draws with the same ordered menu and these same inputs get the same code assignment. The run seed controls choices. Free text and JSON decisions still use server randomness by default.

For each choice, llama.cpp adds 64 to every eligible logit, keeps the highest K logits for K available actions, and samples once at temperature 1. The common offset preserves relative logits. The adapter checks that the returned token IDs cover exactly the menu, that the selected token agrees with its probability and that the probabilities sum to one within 0.000001. Any mismatch aborts the draw. The client never renormalizes or resamples. A grammar alone left ineligible tokens in the returned scores on the tested build.

The choice log contains `info.probabilities` keyed by peer ID and STOP, `info.code_map`, `info.code` and `info.seed`. These probabilities are conditional on the prompt and code assignment. Phase 4 persists the metadata at every draw, including the first of two reply selections.

**31 December 2026, pvgpu1.** The bundled server reported 1.2.0-dev, commit `22089e2be`. All 12 benchmark calls succeeded. At one worker it completed 13.47 calls/min with median latency 4.35 s and peak device memory 16,990 MiB. All three partner draws returned 30 probabilities. The same cases used 96 extra input tokens per partner choice for the code mapping. The GPU was shared and the two backends were timed separately.

Two fixed prompts each used 256 sampling seeds. All 512 distributions covered 29 peers and STOP. Maximum absolute deviation of the probability sum from one was below 0.000000017. The equal-history prompt produced 249 stops against 252.19 expected. The second prompt produced 22 distinct actions. Its two most probable actions occurred 80 and 55 times against 78.42 and 63.57 expected. Expected counts sum reported probabilities over draws. Rare actions have few observations.

A 29-request inbox used 3,290 and 3,276 input tokens for reply selection and 3,065 for the decision. A three-agent round produced three requests, two replies and three valid decisions. One request reached the 60-token output cap. Preserve the finish reason when recording messages.

**Sensitivity to code assignment.** In a separate check we rotated the ordered menu left by one position between calls, holding the equal-history prompt and run seed fixed. Across 30 assignments the STOP probability ranged from 0.7288 to 0.9926. The rotation changes all assignments together, so this check cannot separate letter effects from position effects. Keep matched code assignments across paired conditions and vary the run seed across replicates.

## 4. Private messages, logs and checkpoints

Use one [RunStore](experiments/distributed_eval/records.py) per run. The SQLite file contains private prompts and all messages. Keep it outside version control. The store creates the file with mode 0600. Only the experiment coordinator should open it.

```python
import random
from experiments.distributed_eval.records import RunStore

store = RunStore(
    '.venv/pilot.sqlite', run_id='pilot', rng=random.Random(42),
    config={'task': 'toy-v1', 'grader': 'v1', 'seed': 42},
)
try:
    gm = GameMaster(
        agents, contacts, decision_schema=schema, grade=grade,
        records=store, resume=resume,
    )
    if not resume:
        gm.start_batch(private_prompts)
    batch, next_round = gm.position
    result = gm.run_round(budgets)
finally:
    store.close()
```

Set `resume=False` for a new run. For recovery, reconstruct the same agents and initial contact lists, reopen the file with the same run ID and configuration, and pass `resume=True`. Use `gm.position` to schedule the next round or start the next batch. Use `store.rng` for experiment draws such as budgets. After an exception, retry with the same budgets or reopen the checkpoint and redraw them. The game master saves at each batch start and commits each completed round's events and checkpoint in one transaction. A stale writer cannot overwrite a newer round.

The checkpoint holds private prompts, task exchanges, ordered contacts, peer histories, agent component states and Python random generator state. Recovery checks the configuration, state checksum, event count and restored fields. Custom agents with mutable state must implement `get_state()` and `set_state(data)`. Supply JSON-compatible state, grades and metadata. Include external model and experiment versions, callback settings and policy parameters in `config`. Recovery does not recreate external services or their random state. Live generations for an unfinished round can change.

Iterate over `store.events()` for committed records in batch, round and sequence order. Each choice records its menu, selection, probability coverage and available model metadata. Messages include original text, parsed referrals and a message ID unique within the run. Join replies to requests on run ID and request ID. Requests record whether a reply arrived. Each decision lists the visible message IDs, budget, decision and grade. Agents receive only their private views and incident exchanges. The experiment can inspect `store.errors()` for failed attempts without counting them as STOP or refusals.

[Recovery tests](experiments/distributed_eval/records_test.py) compare a process exit after round one against uninterrupted execution. They also exercise a failed checkpoint write, a timeout during reply selection, concurrent workers, changing sparse contacts, private routing, batch reset and damaged records.

## 5. Handover to Milica

The [demo](experiments/distributed_eval/demo.py) uses one private exclusion clue per agent, full contact access, one outgoing request per agent per round and three rounds. The [handover guide](experiments/distributed_eval/README.md) includes the shared interpreter, launch and recovery commands, sample logs and a task replacement example.

**31 December 2026, pvgpu1.** Each completed run produced 15 schema-valid decisions. The inspection command checked message visibility, request and reply links, choice menus, saved exchanges and contact counts. The llama.cpp run resumed in a new process after round one. The scripted tests demonstrate refusal and delayed forwarding.

| Backend | Requests | Replies | Correct answers | Decisions citing all five verified clues | Complete distributions / choice calls |
|---|---:|---:|---:|---:|---:|
| Scripted | 15 | 14 | 9/15 | 9/15 | Not applicable |
| llama.cpp | 14 | 10 | 4/15 | 0/15 | 27/27 |
| Ollama | 12 | 7 | 8/15 | 0/15 | 0/24 |

Choice calls include outgoing partner choices and reply selections. Each run used the same task. One run per backend cannot establish a difference in model accuracy. The initial llama.cpp attempt failed before the first commit when an agent referred the recipient to itself. The demo now disables referrals. Other tasks retain the default referral behavior.

The scripted launch and resume commands passed with the shared interpreter. Access checks for `mmilica` passed on the checkout and runtime paths used by the demo. Execution under Milica's account has not been verified.
