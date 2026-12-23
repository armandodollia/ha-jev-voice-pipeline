# gvs5h-router

Lets the gateway in this repo ([`scripts/gateway.py`](../scripts/gateway.py)) use models on any of your machines. It finds the model servers, keeps track of what they serve, and sends each request to one that can handle it. You don't list models by hand.

The gateway is the one address your apps talk to. This package adds machines to it. It also has the small agent that runs on those machines.

It runs on macOS, Linux and Windows with Python 3.11 or newer.

## Which servers it finds

| Server | Context size | Tool support | Slots | Loaded or not |
|---|---|---|---|---|
| Ollama | while a model is loaded | yes | no | yes |
| LM Studio | while a model is loaded | yes | yes | yes |
| llama.cpp (`llama-server`) | yes | yes | yes | yes |
| vLLM, SGLang | yes | no | no | yes |
| MLX (`mlx_lm.server`) | no | no | no | no |
| Basalt, Strata, Splash | yes | no | yes | yes |
| Anything else with `/v1/models` | if reported | no | no | no |

"No" means the server doesn't report it. The router leaves it unknown instead of guessing, and you can [set it yourself](#settings).

It looks at the usual ports (11434, 1234, 8000, 8080 and a few more) and recognises a server by its replies, not its port. Ollama cloud models are left out, since a prompt sent to them leaves your machine.

A server that gives errors or asks for a login where others say what they are is shown as `unclear`, and its models aren't used. The same goes for an Ollama that only lets `/v1` through, because its list there doesn't say which models run in the cloud.

## Set up

**1. The gateway**

On the machine that is always on:

```bash
git clone https://github.com/armandodollia/ha-jev-voice-pipeline && cd ha-jev-voice-pipeline
python3 -m venv .venv
.venv/bin/pip install ./gvs5h-router
.venv/bin/gvs5h-router init                 # makes the cluster key and lists the models on this machine
mkdir scripts/secrets
.venv/bin/python -c "import json, secrets, pathlib; p = pathlib.Path('scripts'); (p / 'secrets/gateway-key.txt').write_text(secrets.token_urlsafe(32)); (p / 'config.json').write_text(json.dumps(dict(only_added_machines=True)))"
.venv/bin/python scripts/gateway.py         # http://<this machine>:8090/v1
```

The long line writes the gateway's key and settings. On Windows, use `python` instead of `python3`, `.venv\Scripts\` instead of `.venv/bin/`, and run the lines of the first block one at a time.

`only_added_machines` matters. Without it the gateway expects the exact machines and models of this repo's owner. With it, it only uses this machine and the ones you add.

It listens on every network address, and each request needs the key from `gateway-key.txt`. Add `"host": "127.0.0.1"` to `config.json` to keep it to this machine, or `"port"` to change the port.

**2. Each other machine**

Most model servers only listen on their own machine, so a small agent shares them. Copy `cluster.key` from the gateway's machine (`init` prints where it is), then:

```bash
uv tool install "git+https://github.com/armandodollia/ha-jev-voice-pipeline#subdirectory=gvs5h-router"
gvs5h-router agent --key-file cluster.key
```

`pipx install` works with the same address. The agent listens on this machine and its Tailscale address, port 8791. It passes on chat, completion and embedding requests only, so nobody can pull or delete models through it. Without Tailscale, give it an address with `--host`.

`gvs5h-router service` prints how to start the agent at login, for the machine you run it on.

**3. Back on the gateway's machine**

```bash
gvs5h-router scan                  # your computers on Tailscale. Nothing is contacted yet
gvs5h-router nodes add gaming-pc   # a Tailscale name, or any address
gvs5h-router models                # everything found, on every machine
```

The gateway picks up new machines and models within about 30 seconds, without a restart.

`scan` leaves out phones, tagged devices, and machines owned by someone else. `gvs5h-router nodes never work-laptop` makes sure a machine is never contacted, even by `scan --probe`.

`nodes add` also refuses a machine when Tailscale can't confirm it is yours, because it would get your cluster key. That includes tagged machines. If a tagged machine is your own, add it with its normal network address or put it in the [settings](#settings) yourself.

### If the gateway already serves its own models

Leave `only_added_machines` out. Put the `gvs5h_router` folder beside `gateway.py` and add machines with `python -m gvs5h_router nodes add ...`. The gateway's own models, keys and routing stay as they are.

- Added models are listed as `model@machine`. You ask for them by name. The gateway's own `auto` models don't pick them.
- Model servers the gateway already handles are not listed twice, as long as you add the machine under the same address.

## Use it

Point any OpenAI-compatible client at `http://<gateway>:8090/v1`.

| Model name | What you get |
|---|---|
| `auto` | the strongest model that fits the request |
| `auto-fast` | the smallest model that fits |
| `qwen3:8b` | that model, on whichever machine is least busy |
| `qwen3:8b@gaming-pc` | that model on that machine, never a substitute |

When two servers on one machine have a model with the same name, the port is added, as in `qwen3:8b@gaming-pc:1234`. `gvs5h-router models` shows the names.

`auto` checks context length, images and tools first. Then it prefers models you rated, models that are already loaded, and bigger ones. It won't unload a model that is in use, or load one that looks too big for its machine. If nothing else fits, you get an error that says so, and you can still ask for that model by name. If a machine fails before the reply starts, the gateway tries another one. Once a reply has started it can't switch, so the stream ends with an error.

The `X-GVS5H-Served-Model` header tells you which model answered.

To give an app its own key, put one in `scripts/secrets/keys/<name>.txt`. Delete the file to stop it. Everyone with a key can use the added models.

### Models that repeat themselves

Sometimes a model gets stuck and writes the same text until it runs out of room. The gateway stops it and asks once more, with settings that make repetition less likely.

- If the app wants the reply in one piece, it only sees the second try. A plain request with tools is left alone, because servers treat an unfinished tool call differently in a stream.
- If the reply is streamed and the model was still thinking, the second try follows in the same stream.
- If the answer had already started, it can't be taken back. The stream ends with `finish_reason: "length"`, like any reply that was cut off.

It takes 2,000 characters of exact repetition while thinking, or 16,000 in an answer, so tables and padding are left alone. Solver runs have their own check. `"loop_guard": false` in the gateway's `config.json` turns this off.

If you have a server with `/v1/decision`, set `decision_url` and `"loop_judge": true` in `config.json`. The gateway then also asks it about long or very repetitive thinking, which catches a model that goes in circles in other words. Without one, only exact repetition is caught.

### With the GVS5H solver

[`gvs5h-local`](../gvs5h-local/README.md) works with whatever the gateway finds:

```bash
export GVS5H_GATEWAY_BASE=http://127.0.0.1:8090/v1
export GVS5H_GATEWAY_KEY_FILE=~/ha-jev-voice-pipeline/scripts/secrets/gateway-key.txt
gvs5h-solve --preset auto ...
```

With `only_added_machines`, the gateway builds three presets from your live models: `solo` (your best model), `batch` (every slot) and `team` (your best model, with others checking its work).

The solver and its tools run on the machine you start it on. The gateway only gets the model requests.

### Where tools run

A model never runs anything. It can only ask for a tool, and the app that sent the request decides whether to run it, on the machine that app is on. The gateway and the agent pass the question and the answer along as text. So a coding app works on the files of the machine it runs on, wherever the model is.

## Settings

`~/.config/gvs5h-router/cluster.json`, or `%APPDATA%\gvs5h-router\cluster.json` on Windows. Everything is optional.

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

- `tier`: your own rating, higher is better. A model's size says little about how good it is, so rate the ones you know.
- `context`: needed when a server doesn't report it. Until then the gateway assumes 4096 tokens. For Ollama, set `OLLAMA_CONTEXT_LENGTH` on that machine too, because it cuts long prompts without an error.
- `tools`, `slots`, `modalities`: fill in what a server doesn't report.
- `ports`: extra ports to look at.
- `engines`: a server that needs its own key, or runs at an unusual address. Set this on the machine it runs on.

## Limits

- Your own machines all hold the same key and can read the prompts sent to them. Don't give that key to anyone else. If you did, delete `cluster.key` everywhere and run `gvs5h-router init` for a new one.
- Traffic is plain HTTP. Tailscale encrypts it between machines. On a normal network, others could read it.
- The gateway can't switch off tools that a model server runs by itself. Leave such features off in the server, for example built-in web search or MCP tools.
- It doesn't start or stop model servers on added machines, or free the GPU when a game starts there.
- The solver runs the code its models write on your machine, without a container.

## Tests

```bash
cd gvs5h-router
uv run python -m unittest discover -s tests -t .
```
