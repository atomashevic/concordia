# Five-agent Concordia demo

Run from the shared checkout on `pvgpu1`. **llama.cpp is the default** for the demo, its Python entry point and the benchmark. Live runs need a server listening on `127.0.0.1:11436`. Use `--backend scripted` to develop and test the task without a server. Inspection always runs offline.

Each agent knows one clue. For example, `K1=C5` excludes candidate C5. The five clues jointly exclude every candidate except C4. Agents send at most one request and answer up to two per round. Each agent can contact all four peers. The demo disables referrals.

## Run without a GPU

Use a new directory for each run. Keep the same directory when resuming. The following commands run one round, resume through round three and audit the database.

```bash
cd /home/atomasevic/concordia-milica
python_demo="$PWD/.venv/demo/bin/python"
demo=experiments.distributed_eval.demo
out=$(mktemp -d "$HOME/concordia-demo.XXXXXX")
echo "$out"
"$python_demo" -sB -m "$demo" --backend scripted --db "$out/scripted.sqlite" --through 1
"$python_demo" -sB -m "$demo" --backend scripted --db "$out/scripted.sqlite" --resume
"$python_demo" -sB -m "$demo" --db "$out/scripted.sqlite" --inspect
```

The scripted run produces this output before inspection.

```jsonl
{"round": 1, "requests": 5, "replies": 4, "decisions": 5, "correct": 0, "sufficient": 0}
{"round": 2, "requests": 5, "replies": 5, "decisions": 5, "correct": 4, "sufficient": 4}
{"round": 3, "requests": 5, "replies": 5, "decisions": 5, "correct": 5, "sufficient": 5}
```

Peer_02 declines Peer_01's request in round one. It can use K1 immediately for its own decision and send K1 to Peer_03 starting in round two. The [tests](demo_test.py) verify this timing.

Each round has five decisions. `correct` counts answers equal to C4. `sufficient` counts decisions citing all five distinct clue IDs with the correct exclusions available to that agent, regardless of its answer. The toy grader reads literal pairs such as `K1=C5` from private clues and received messages. The last reported pair per clue replaces earlier reports. This simple parser cannot assess paraphrases or independent verification.

## Run with Qwen

The client and server must be on the same host. Use one backend at a time. The server operator checks GPU load, memory and the existing services before starting a model. The [llama.cpp launcher](serve_llama.sh) uses the model owner's local installation. See [server setup](../../implementation.md#3b-llamacpp-for-complete-action-probabilities). The client needs no access to the model owner's private files. Use llama.cpp for complete action probabilities.

After the server is ready, reuse the shell variables above. This example runs all three rounds in a detached process.

```bash
curl -fsS http://127.0.0.1:11436/health
nohup "$python_demo" -sB -m "$demo" --db "$out/llama.sqlite" >"$out/llama.log" 2>&1 </dev/null &
job=$!
wait "$job"
cat "$out/llama.log"
"$python_demo" -sB -m "$demo" --db "$out/llama.sqlite" --inspect
```

For the Ollama fallback, use a dedicated server on port 11435 with `qwen3.8:27b`. Add `--backend ollama` and use a new database and log. Check readiness with `curl -fsS http://127.0.0.1:11435/api/version`.

To resume after an interruption, run the same command with `--resume` and append to the log with `>>`. Use the original output directory, database and backend. The checkpoint contains the last completed round. The server may generate different messages for the unfinished round. Inspection works without a server and checks the saved choices, routing, decisions and memory. A completed demo has 15 schema-valid decisions. Correct answers and complete evidence are separate outcomes.

## Adapt the task

[demo.py](demo.py) contains the task, scripted policy and launch code. To change the exclusions, replace `CLUES` with five distinct exclusions and start a new database. For example, replacing `'K5': 'C3'` with `'K5': 'C4'` makes C3 the survivor. The grader derives the answer from the exclusions.

For the research experiment, supply the new schema to both the agents and game master. Replace the private prompts, evidence summary and grader. The grader receives the starting view, current private exchanges and validated decision. Pass the budget dictionary to `run_round`. Keep the [game master](runner.py) unchanged. Use a new task identifier in the run configuration.

## Independent installation

The shared demo interpreter is local to the checkout. For a fresh checkout with uv, run these commands from the repository root and use the resulting interpreter.

```bash
uv venv --python 3.14.2 "$HOME/.venvs/concordia-demo"
python_demo="$HOME/.venvs/concordia-demo/bin/python"
uv pip install --python "$python_demo" jsonschema==4.26.0 absl-py==2.5.1 urllib3==2.8.1
```
