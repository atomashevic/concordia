# Concordia implementation plan

Aleksandar builds the reusable simulation in `experiments/distributed_eval/`. Milica Marković supplies the first experiment's scores, prompts, evidence checks, grading, baseline policies and analysis. [DESIGN.md](DESIGN.md) defines the research design.

Phases 1 and 2 run offline with Python 3.14. Upstream Concordia is unchanged. Phases 3–5 remain open.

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
uv pip install jsonschema absl-py pytest-xdist coverage
export COVERAGE_FILE=.venv/.coverage
.venv/bin/python -m coverage run --branch -m pytest -n 0 -q experiments/distributed_eval
.venv/bin/python -m coverage report -m experiments/distributed_eval/{contacts,runner,agent}.py
```

## 2. Concordia agents and memory

Create one [ConcordiaAgent](experiments/distributed_eval/agent.py) per peer. Pass the same decision schema to each agent and to the game master.

```python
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
- Component state stores the rendered starting view. The game master owns committed state. Restoring a complete run belongs to phase 4.

The [agent tests](experiments/distributed_eval/agent_test.py) replay both contact modes through Concordia with a fake model. They compare every round with phase 1 and inspect the prompts for visibility, delayed forwarding and memory resets. Phase 3 must measure token use with populated inboxes. The four-exchange limit applies to prior conversations only.

## 3. Ollama adapter

Implement Concordia's `LanguageModel` in `llm_adapter.py`. Support free text, schema-validated JSON and direct choice among eligible peer IDs plus STOP. Return the selected option and available metadata. Python never resamples the model's choice. Flag invalid outputs separately from voluntary stops and refusals.

Use one shared HTTP client and a bounded worker pool across all agents. Serialize each agent's choices and wait for all agents at each stage.

| Setting | Starting value |
|---|---|
| Endpoint | `http://127.0.0.1:11435/api/chat` |
| Model | `qwen3.8:27b`, Q4_K_M |
| Request settings | `think=false`, `options.num_ctx=4096`, `keep_alive="2m"` |
| Existing server settings | `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0` |
| Concurrent requests | 1 for development, then benchmark 1, 2 and 4 |

**Test.** Mock HTTP responses for 29 peers plus STOP, malformed JSON, timeouts and missing probabilities. Record complete choice probabilities only when the response supports them. A top-20 list cannot cover 30 actions. Keep the pilot runnable without probability estimates.

**A30 preflight.** Check GPU use and models on ports 11434 and 11435. Both share one GPU. Wait for sufficient memory and leave other jobs and server settings untouched. Compare peak VRAM, requests per minute, median latency and failures on identical populated prompts. Use the fastest stable configuration that fits on the GPU. Steps 1–4 can run offline while the GPU is busy.

## 4. Private messages, logs and checkpoints

In `records.py`, link choices, requests, replies, referrals and decisions by run, batch, round, agent and message IDs. Log menus, STOP, probability coverage, message text, token counts and errors. Link replies to requests and expose only the reply outcome to the sender. Give the experiment access to original messages for evidence tracking.

Commit each completed round's events and checkpoint together. Save the configuration, next round, agent states, ordered contact lists, contact history, task state and random generator state. Validate restored state before continuing.

**Test.** Interrupt a scripted run after round one and resume it. Require the same events as an uninterrupted run, without omissions or duplicates. Verify that a third agent cannot see a private exchange. Check that a failed model call never appears as a deliberate refusal.

## 5. Handover to Milica

Build `demo.py` with five agents, full contact access and three rounds. Give each agent a private clue and ask for a JSON answer with supporting clue IDs. Run the same loop with scripted agents and then with Ollama. Full access avoids drawing six contacts from four available peers.

**Acceptance.** The live run produces 15 valid decisions. Check the logs for private routing, agent choices and memory updates. Use scripted tests to demonstrate refusals and delayed forwarding even if the live agents never decline. Confirm that Milica can run the example from the shared checkout.

Include the tested setup, launch and resume commands, configuration, sample logs and a short example showing how to replace the toy task without editing the game master.
