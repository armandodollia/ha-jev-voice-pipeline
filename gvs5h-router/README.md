# gvs5h-router

[The gateway](../scripts/gateway.py) gives your apps one OpenAI-compatible address for the models on your machines. `gvs5h-router` finds the servers and lists each model as `model@machine`.

## Quick start on one machine

Start a local chat model in Ollama, llama.cpp, LM Studio, vLLM or [another supported server](#which-servers-it-finds). You need Python 3.11 or newer and Git. These commands use Bash on macOS or Linux. In Git Bash on Windows, use `python` for `python3`, `.venv/Scripts/activate` for `.venv/bin/activate` and `$(pwd -W)` for `$PWD`.

> **Before you run the solver**
>
> The solver runs model-written code on the computer where you start it, even when the model runs elsewhere. It has no container or OS sandbox. Worker copies and command timeouts don't prevent access to your files or environment variables. Run it in a VM, a container or a separate account without access to your personal files or credentials. You can use the gateway alone and skip the solver.

### Start the gateway

```bash
git clone https://github.com/armandodollia/ha-jev-voice-pipeline
cd ha-jev-voice-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install ./gvs5h-router
gvs5h-router setup
```

`setup` finds the model server and starts the gateway once to get a first answer from it. If that works, it writes the gateway's settings and key. Then it prints the command that starts the gateway for good, and the address and key file for your apps. These settings keep the gateway on this computer and use only the models it finds.

If `setup` finds no server, it asks for the port or address. You can also pass it with `--server 9000`, plus `--server-key-file <file>` if the server wants a key. If port 8090 is taken, pick another one for the gateway with `--port` and use it below too. You can run `setup` again at any time. It keeps your settings and key.

Now start the gateway and leave it running.

```bash
python scripts/gateway.py
```

### Connect an app

Use `http://127.0.0.1:8090/v1` as the address, the text in `scripts/secrets/gateway-key.txt` as the key and `auto` as the model. For the solver, open a second terminal in the cloned repo and run the following.

```bash
source .venv/bin/activate
export GVS5H_GATEWAY_BASE=http://127.0.0.1:8090/v1
export GVS5H_GATEWAY_KEY_FILE="$PWD/scripts/secrets/gateway-key.txt"
```

### Run the solver

In the same terminal, install the [solver](../gvs5h-local/README.md). Check for `Gateway: OK`, your `model@machine` and the `solo` and `batch` presets before continuing. Cached presets can still say `source=remote` when the gateway is down.

```bash
pip install -e ./gvs5h-local
gvs5h-presets
```

Give it an empty folder and a check it can run locally. This example works without model tool calls.

```bash
mkdir first-task
GVS5H_WORKER_TOOLS=0 gvs5h-solve --preset auto --workdir first-task \
  --task 'Write add.py with a function add(a, b) that returns their sum.' \
  --output-file add.py --verify-cmd 'python -c "from add import add; assert add(2, 3) == 5"'
```

A passing run prints `[PASS]` and writes `first-task/add.py`. For independent tasks, `gvs5h-batch` prints results only after the whole batch finishes. Use `--checkpoint progress.jsonl` to follow completed tasks. See [how the gateway builds solver presets](../gvs5h-local/README.md#gateways-with-only-added-machines).

## Which servers it finds

| Server | Context size | Tool support | Slots | Loaded or not |
|---|---|---|---|---|
| Ollama | when loaded or configured | yes | no | yes |
| LM Studio | while a model is loaded | yes | yes | yes |
| llama.cpp (`llama-server`) | yes | yes | yes | yes |
| vLLM, SGLang | if reported | no | no | yes |
| MLX (`mlx_lm.server`) | if reported | no | no | no |
| Basalt, Strata, Splash | yes | no | yes | yes |
| Anything else with `/v1/models` | if reported | no | no | no |

"No" means discovery leaves that field unknown. You can [set context, tools and slots yourself](#settings).

Discovery checks common ports including 11434, 1234, 8000 and 8080. It identifies each server by its replies. Ollama cloud models are left out, since a prompt sent to them leaves your machine.

If discovery shows `needs_key`, configure the [server key](#settings). If it can't identify a server reliably, it can mark it `unclear` and leave out its models. For example, Ollama with only `/v1` exposed can hide which models run in the cloud.

## Add another machine

Keep `host` set to `127.0.0.1` if only local apps need the gateway. It can still reach other machines. For apps on other computers, change `host` in `scripts/config.json` to an address they can reach and restart the gateway. If omitted, `host` defaults to `0.0.0.0` (all IPv4 interfaces) and `port` to `8090`.

### On the other machine

If the server listens only on localhost, run the agent there. Copy `cluster.key` from the gateway machine (it's in the [settings folder](#settings)) into the current directory on this machine. With uv installed, run the following.

```bash
uv tool install "git+https://github.com/armandodollia/ha-jev-voice-pipeline#subdirectory=gvs5h-router"
gvs5h-router agent --key-file cluster.key
```

`pipx install` works with the same address. The agent listens on this machine and its Tailscale address, port 8791. It passes on chat, completion and embedding requests only, so nobody can pull or delete models through it. Without Tailscale, give it an address with `--host`.

`gvs5h-router service` prints how to start the agent at login, for the machine you run it on.

### Back on the gateway machine

Use the virtual environment from the quick start.

```bash
gvs5h-router scan                  # your computers on Tailscale. Nothing is contacted yet
gvs5h-router nodes add gaming-pc   # a Tailscale name, or any address
gvs5h-router models                # everything found, on every machine
```

The gateway polls about every 30 seconds. You can add models and machines without restarting it.

`scan` leaves out phones, tagged devices, and machines owned by someone else. `gvs5h-router nodes never work-laptop` makes sure a machine is never contacted, even by `scan --probe`.

`nodes add` also refuses a machine when Tailscale can't confirm it is yours, because it would get your cluster key. That includes tagged machines. If a tagged machine is your own, add it with its normal network address or put it in the [settings](#settings) yourself.

### If the gateway already serves its own models

Leave `only_added_machines` out. Install `./gvs5h-router` in the gateway environment or copy the `gvs5h_router` package beside `gateway.py`. Run `python -m gvs5h_router init` and add machines as the same user who runs the gateway. In this mode the gateway skips local discovery. The gateway's own models, keys and routing stay as they are.

- Added models are listed as `model@machine`. You ask for them by name. The gateway's own `auto` models don't pick them.
- Model servers the gateway already handles are not listed twice, as long as you add the machine under the same address.

## Use it

Point an OpenAI-compatible client at `http://<gateway>:8090/v1` and use the gateway key. With `only_added_machines` enabled, you can use these names.

| Model name | What you get |
|---|---|
| `auto` | favors a higher tier among models that fit |
| `auto-fast` | favors a lower tier among models that fit |
| `qwen3:8b` | that model, preferring loaded copies with less work |
| `qwen3:8b@gaming-pc` | that model on that machine, never a substitute |

When two servers on one machine have a model with the same name, the port is added, as in `qwen3:8b@gaming-pc:1234`. `gvs5h-router models` shows the names.

Both automatic choices check the estimated prompt size, media and tool support. They prefer rated models, account for load and use model size to estimate a missing tier. They won't load a model on a server that is busy with another one, or one that looks too big for its machine. You can still ask for it by name. If the first server fails before the reply starts, the gateway can try up to two more. Once a stream starts, it can't switch servers.

The `X-GVS5H-Served-Model` header tells you which model answered.

To give an app its own key, put one in `scripts/secrets/keys/<name>.txt`. Delete the file to stop it. Everyone with a key can use the added models.

## Models that repeat themselves

The gateway checks chat replies for exact repetition. It looks for at least four copies of a pattern up to 2,000 characters long, covering at least 2,000 characters of thinking or 16,000 characters of an answer. It can retry once at a temperature of at least 0.9.

- For a plain request, the gateway asks the server to stream and rebuilds the JSON reply. If the model loops, you see only the retry when it succeeds. If the gateway can't reconstruct a normal text reply, it can resend the original plain request.
- For a stream, the retry continues in the same stream if only thinking has gone out. Once the client has seen answer text, the gateway ends a loop with `finish_reason: "length"`. If the retry loops or can't start, the gateway marks the reply as cut short with the same finish reason.

The gateway skips solver requests, requests with multiple choices or `logprobs`, and plain requests with tools. Set `"loop_guard": false` in `scripts/config.json` to disable both gateway checks. The [solver checks its own runs](../gvs5h-local/README.md#loop-judge).

### Optional decision models

A loop judge can catch a model that keeps making the same point in different words. It reads the last 6,000 characters of thinking in the background. After a positive result it checks again after another 3,000 characters. It takes two consecutive positive results to stop the model. The judge only sees thinking. Errors and responses that take three seconds or longer count as a no.

By default the gateway enables the judge only if it loads a local loop model. Set `"loop_judge": false` to disable it or `true` to use a decision server when there's no local loop model. Set `decision_url` to the server's base URL. The gateway appends `/v1/decision`. That endpoint must understand the [loop question](../scripts/loop_guard.py). Without a local model, the judge checks highly compressible thinking or starts checking after 50,000 characters, then waits 25,000 characters after each negative result.

The task model is [published on Hugging Face](https://huggingface.co/mandododo/gvs5h-task-classifier). It says whether a prompt is trivial, which kind of tools it needs and whether a solver can start on it right away. Download it in the cloned repo.

```bash
pip install -r scripts/small_models/requirements.txt huggingface_hub
hf download mandododo/gvs5h-task-classifier --include "tasks/*" --local-dir weights
```

Then set `"small_models"` in `scripts/config.json` to the full path of the `weights` folder and restart the gateway. The loop model isn't published. You can use your own weights for either model, and either subfolder can be missing.

```text
weights/
  loops/model.json
  tasks/model.json
  tasks/model.onnx
  tasks/tokenizer.json
```

- [loops](../scripts/small_models/loops.py) runs on the CPU every 6,000 characters with no extra packages. Its JSON contains `window`, `bias`, `cutoff` and `weights`. Each row in `weights` is `[name, weight, mean, scale]`. Use the [feature names](../scripts/small_models/features.py) the detector computes.
- [tasks](../scripts/small_models/tasks.py) answers the questions about a prompt that its JSON lists. The gateway uses it directly with `only_added_machines`. Otherwise it steps in if the decision server fails to connect, returns a 5xx error or takes more than two seconds. Its JSON sets the question and answer order (`heads`), which answers to return (`use`), `temperature`, `cutoff` and the [encoder](../scripts/small_models/encoder.py) limits (`chars_from_start`, `chars_from_end`, `max_tokens`, `tokens_from_start`).

If either model fails to load, the gateway logs the error and runs without both.

## Where tools run

The gateway and agent forward tool calls. The client decides whether to run them. The solver runs commands on its own machine with the permissions of the account that started it.

## Settings

`~/.config/gvs5h-router/cluster.json`, or `%APPDATA%\gvs5h-router\cluster.json` on Windows. Set `GVS5H_ROUTER_HOME` to change the directory for both `cluster.json` and `cluster.key`. Every field in this example is optional.

```json
{
  "nodes": {
    "gaming-pc": { "host": "gaming-pc.example.ts.net" }
  },
  "models": {
    "qwen3:8b": { "tier": 3, "context": 32768, "alias": "coder" },
    "old-model@gaming-pc": { "hidden": true }
  },
  "never": ["work-laptop"],
  "ports": [9000],
  "local": {
    "engines": [{ "url": "http://127.0.0.1:8095", "api_key_file": "~/.config/engine.key" }]
  }
}
```

- Rate a model with `tier` from 1 to 5. Higher is better.
- Set `context` to the server's actual token limit if discovery misses it. The gateway otherwise assumes up to 4,096 tokens. For Ollama, set `OLLAMA_CONTEXT_LENGTH` on the server too.
- Fill in missing `tools`, `slots` or `modalities` under `models`. Use `drop_params` to omit fields a server rejects, e.g. `["reasoning_effort"]`.
- `gvs5h-router setup --server <port or address>` adds a server on this machine to `local.engines` for you.
- Add extra ports under `ports`. A nonempty `local.ports` list replaces the defaults on this machine.
- For a server that needs a key, add `--server-key-file <file>` to that command. On a machine that runs the agent, set `local.engines` yourself, with the base URL without `/v1` and the key file path.

## Limits

- All agents share the cluster key and can read prompts sent to them. If the key leaks, stop the agents, delete `cluster.key` on each machine including the gateway, then run `gvs5h-router init` on the gateway. Copy the new key to each agent and restart it with `--key-file`.
- Traffic is plain HTTP. Tailscale encrypts it between machines. On a normal network, others could read it.
- The gateway can't switch off tools that a model server runs by itself. Leave such features off in the server, for example built-in web search or MCP tools.
- It doesn't start or stop model servers on added machines, or free the GPU when a game starts there.

## Tests

```bash
cd gvs5h-router
uv run python -m unittest discover -s tests -t .
```
