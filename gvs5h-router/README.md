# gvs5h-router

One address for every model on your own machines. The router finds your model servers, keeps track of what they serve, and sends each request to one that can handle it. You don't list models by hand.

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

## Set up

Install it on every machine that has models, and on the one that will run the router:

```bash
uv tool install "git+https://github.com/armandodollia/ha-jev-voice-pipeline#subdirectory=gvs5h-router"
```

`pipx install` works with the same address.

**1. On the router machine**

```bash
gvs5h-router init     # makes a key and lists the models on this machine
gvs5h-router serve    # http://127.0.0.1:8790/v1
```

To reach the router from your other devices, use `gvs5h-router serve --host tailscale`.

**2. On each other machine**

Most model servers only listen on their own machine, so a small agent shares them. Copy `cluster.key` from the router machine (`init` prints where it is), then:

```bash
gvs5h-router agent --key-file cluster.key
```

The agent listens on this machine and its Tailscale address, port 8791. It passes on chat, completion and embedding requests only, so nobody can pull or delete models through it. Without Tailscale, give it an address with `--host`.

**3. Back on the router machine**

```bash
gvs5h-router scan                  # your computers on Tailscale. Nothing is contacted yet
gvs5h-router nodes add gaming-pc   # a Tailscale name, or any address
gvs5h-router models                # everything found, on every machine
```

Restart the router after adding a machine. After that, models you add or remove on it show up within about 30 seconds.

`scan` leaves out phones, tagged devices, and machines owned by someone else. `gvs5h-router nodes never work-laptop` makes sure a machine is never contacted, even by `scan --probe`.

**Start at login:** `gvs5h-router service serve` or `gvs5h-router service agent` prints the launchd, systemd or Task Scheduler setup for the machine you run it on.

## Use it

Point any OpenAI-compatible client at `http://<router>:8790/v1` with the cluster key as the API key.

| Model name | What you get |
|---|---|
| `auto` | the strongest model that fits the request |
| `auto-fast` | the smallest model that fits |
| `qwen3:8b` | that model, on whichever machine is least busy |
| `qwen3:8b@gaming-pc` | that model on that machine, never a substitute |

`auto` checks context length, images and tools first. Then it prefers models you rated, models that are already loaded, and bigger ones. It won't unload a model that is in use. If a machine fails before the reply starts, the router tries another one. Once a reply has started it can't switch, so the stream ends with an error.

The `X-GVS5H-Served-Model` header tells you which model answered.

### With the GVS5H solver

[`gvs5h-local`](../gvs5h-local/README.md) works with whatever the router finds:

```bash
export GVS5H_GATEWAY_BASE=http://127.0.0.1:8790/v1
export GVS5H_GATEWAY_KEY_FILE=~/.config/gvs5h-router/cluster.key
gvs5h-solve --preset auto ...
```

The router builds three presets from your live models: `solo` (your best model), `batch` (every free slot) and `team` (your best model, with others checking its work).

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
- `context`: needed when a server doesn't report it. Until then the router assumes 4096 tokens. For Ollama, set `OLLAMA_CONTEXT_LENGTH` on that machine too, because it cuts long prompts without an error.
- `tools`, `slots`, `modalities`: fill in what a server doesn't report.
- `ports`: extra ports to look at.
- `engines`: a server that needs its own key, or runs at an unusual address. Set this on the machine it runs on.

## Limits

- This version is for one person's machines. Every machine holds the same key and can read the prompts sent to it. Sharing with friends over Tailscale is planned as a follow-up and needs separate keys and limits on what gets sent.
- Traffic is plain HTTP. Tailscale encrypts it between machines. On a normal network, others could read it.
- It doesn't start or stop model servers, or free the GPU when a game starts. `scripts/gateway.py` in this repo does that for its own machines.
- The solver runs the code its models write on your machine, without a container.

## Tests

```bash
cd gvs5h-router
uv run python -m unittest discover -s tests -t .
```
