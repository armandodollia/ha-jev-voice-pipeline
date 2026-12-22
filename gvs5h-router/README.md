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

`nodes add` also refuses a machine when Tailscale can't confirm it is yours, because it would get your cluster key. That includes tagged machines. If a tagged machine is your own, add it with its normal network address or put it in the [settings](#settings) yourself.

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

Give an app its own key with `gvs5h-router clients add <name>`, so it doesn't need the cluster key. `clients remove <name>` stops it at once.

### Inside a gateway you already have

If `scripts/gateway.py` from this repo already serves your models, don't run `gvs5h-router serve` next to it. Put the `gvs5h_router` folder beside `gateway.py` and add machines there with `python -m gvs5h_router nodes add ...`. The gateway picks them up within about 30 seconds, without a restart, and its own models, keys and routing stay as they are.

- Added models are listed as `model@machine`, your own and friends'. You ask for them by name. The gateway's `auto` models don't pick them.
- A chat the gateway answered with one of its own models counts as private, so it can't move to a friend's machine later.
- Everyone with a key to the gateway can use the added models, also the friends' ones.
- Model servers the gateway already handles are not listed twice, as long as you add the machine under the same address.

### With the GVS5H solver

[`gvs5h-local`](../gvs5h-local/README.md) works with whatever the router finds:

```bash
export GVS5H_GATEWAY_BASE=http://127.0.0.1:8790/v1
export GVS5H_GATEWAY_KEY_FILE=~/.config/gvs5h-router/cluster.key
gvs5h-solve --preset auto ...
```

The router builds three presets from your live models: `solo` (your best model), `batch` (every free slot) and `team` (your best model, with others checking its work).

## Use a friend's machine

A friend can let your router use models on their machine over Tailscale. It works in one direction: you use theirs, they don't get access to yours. They get their own key for this one pairing and never see your cluster key.

**1. Your friend, on their machine**

```bash
gvs5h-router share new     # they pick the models and get a join code
gvs5h-router agent         # keep this running
```

`share new` also explains how to share the machine with you in the Tailscale admin console. The code works once and expires after 24 hours. They should send it privately, like a password.

**2. You, on the router machine**

Accept the Tailscale share, then:

```bash
gvs5h-router nodes add gvs5h-join-...   # shows their models and asks before adding
```

Restart the router. Their models are listed as `model@machine`. The router has to run on a machine you are signed in to as yourself, because tagged machines can't reach shared ones.

**What your friend controls**

| `gvs5h-router ...` | What it does |
|---|---|
| `share list` | who is paired, and with which models |
| `share models <name>` | change which models they can use |
| `share limit 2` | how many requests can run at once. It starts at 1 |
| `share pause`, `share resume` | refuse new requests for a while |
| `share remove <name>` | end the pairing and stop its running requests |

A request can make their model server load a model they shared, and that may push out the one they are using.

You end a pairing with `gvs5h-router nodes remove <machine>`. Either way the key stops working at once.

### What gets sent there

Your friend can read everything you send to their machine, so requests are private unless you mark them. A private request only goes to your own machines. If only a friend could answer it, it fails and says so. There are three ways to mark a request as shareable:

- Ask for the full id, such as `qwen3:8b@daves-pc`. A plain `qwen3:8b` always means your own copy.
- Send the header `X-GVS5H-Share: friends`. `auto` can then pick a friend's machine too. Any other value makes the request private.
- Use a key made with `gvs5h-router clients add <name> --share-with-friends`. Everything sent with that key is shareable.

Marking a request covers all of it, including earlier messages in the chat.

- After one private message, that chat stays private, also after a restart. Start a new one to share. The router recognises a chat by the session id header that many clients send, such as `X-Session-Id`.
- Without a session id, you can continue a chat only with the friend who already has all of it. The router compares the earlier messages with what it sent there. If anything differs, or the router was restarted, start a new chat.
- User ids and metadata are never sent. Image links and `/v1/completions` are refused.
- Replies are cut down to text, reasoning text, token counts and tool calls.
- Friends' models are not in the solver's presets or catalog, so solver runs don't use them.

### Where tools run

A model never runs anything. It can only ask for a tool, and the app that sent the request decides whether to run it, on the machine that app is on. The router and the agent pass the question and the answer along as text.

- If you use a friend's model in your coding app, its tools work on your files, and never on your friend's machine.
- If a friend uses your model, its tools work on their machine, and never on yours.
- Only tools that the app runs itself are passed on, and a friend's model can only ask for those.

What a tool can reach on the app's machine is up to the app. If that machine can log in to your other machines, for example with an SSH key, a command run there can reach them too. Keep your app's permission prompts on for models you don't fully trust. What a tool returns, such as the text of a file, is sent to the model with the next message.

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

- Your own machines all hold the same key and can read the prompts sent to them. Never give that key to a friend. If you did, delete `cluster.key` everywhere and run `gvs5h-router init` for a new one.
- The router can't tell whether a friend's machine really runs the model it lists, or what happens to a prompt once it is there. Treat its answers as text from a stranger. A model on a friend's machine can ask your app to run harmful commands, like any other model.
- The router only knows the messages that went through it. If a chat with a session id also used another provider, those messages are sent along when you mark the next one as shareable.
- The router's memory of a private chat is deleted 180 days after it was last used.
- Sharing a machine in Tailscale can expose its other ports too. The agent only guards its own port, so your friend should limit access for shared users to port 8791 in their Tailscale access rules.
- Sharing has no allowed hours, and doesn't pause by itself when a game starts.
- Traffic is plain HTTP. Tailscale encrypts it between machines. On a normal network, others could read it.
- The router can't switch off tools that a model server runs by itself. Leave such features off in the server, for example built-in web search or MCP tools.
- It doesn't start or stop model servers, or free the GPU when a game starts. `scripts/gateway.py` in this repo does that for its own machines.
- The solver runs the code its models write on your machine, without a container.

## Tests

```bash
cd gvs5h-router
uv run python -m unittest discover -s tests -t .
```
