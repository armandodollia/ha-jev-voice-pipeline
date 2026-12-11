# Home LLM GPU Kit

[Benchmarks](docs/BENCHMARKS.md) · [Choose an Engine](#choose-an-engine) · [Quick Start](#1-install-on-the-pc) · [Multi-Machine Cluster](#5-multi-machine-cluster) · [Model Gateway](#6-model-gateway) · [Clients](#7-clients-opencode-t3-code-hermes)

Run a local AI and voice stack across a Windows gaming PC, an optional second GPU worker, and an Apple Silicon Mac, wired into Home Assistant Assist, a Pebble watch, and coding agents (OpenCode, T3 Code, Hermes) over Tailscale. On the gaming PC, the VRAM supervisor unloads models automatically when a game or Apollo stream starts so the GPU stays responsive without driver resets.

## Current 3-Machine Stack (December 2026)

```mermaid
flowchart LR
    subgraph Clients["Clients (LAN and Tailscale)"]
        HA["Home Assistant (homellm_assist + Wyoming)"]
        Watch["Pebble Watch (Wristotle)"]
        Agents["OpenCode and T3 Code"]
        Hermes["Hermes (Desktop and Remote ACP)"]
    end

    subgraph Entry["Entry Points (RTX 4090 Desktop)"]
        Router["router.py (8080 LLM, 8082 Jev, 10300 STT, 10200 TTS)"]
        Relay["ha_relay.py and speech_api.py (Tailscale 443 and 8443)"]
        GW["gateway.py (8090 / Tailscale 8446, per-machine keys)"]
    end

    subgraph Compute["3-Machine Compute Cluster"]
        PC4090["RTX 4090 Desktop (basalt_ada 0.5.7: Qwen4 1M, Qwen4 Swarm 6x, Swift 128K)"]
        MacM5["Apple M5 Pro MacBook Pro (Splash 1.8.0: Qwen4 IQ3_XXS + DFlash2, 256K)"]
        PC3080["RTX 3080 Worker (llama.cpp Jev: Gemma 4 E4B/12B, Whisper STT, Piper TTS)"]
    end

    HA --> Router
    Watch --> Relay
    Relay --> Router
    Agents --> GW
    Hermes --> GW

    Router --> PC4090
    Router --> PC3080
    GW --> PC4090
    GW --> MacM5
    GW --> PC3080
```

| Machine | Engine & Active Models | Role & Availability |
|---|---|---|
| **RTX 4090 Desktop** (24 GB VRAM, 64 GB RAM, Windows) | [`basalt_ada` 0.5.7](docs/engines/basalt-ada.md): `ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP` at 1M context (`qwen4-35b-a3b`), 6-slot 256K parallel batching (`qwen4-35b-a3b-swarm`, `G=8` decode fix), on-demand `Swift-FN-IQ3_S` (`qwen3.8-flash-next`, 128K), and `qwen4-cleanup` (`low` effort, `minMaxTokens: 512`) for keyboard dictation cleanup | Primary coding, agent, swarm, and cleanup node. Unloads automatically when a game or Apollo stream starts |
| **Apple M5 Pro MacBook Pro** (20-core GPU, 24 GB unified RAM, macOS) | [`Splash 1.8.0`](docs/engines/splash.md): `ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS` + `incoai/Qwen4-35B-A3B-DFlash2` (`qwen4-m5-pro`, 256K context, `--max-memory 14G`, `--kv-format nvfp4`, `--idle-release 10m`) | Independent external backend behind `gateway.py`. Runs in parallel with the 4090 and 3080, releases RAM after 10 min idle, and wakes in ~1 to 8 s on demand |
| **RTX 3080 Worker** (10 GB VRAM, 32 GB RAM, Windows) | `llama.cpp` Jev: `Gemma 4 E4B QAT` decisions (`143/143`, 144 ms median / 167 ms p95 live), `Gemma 4 12B` chat (`gemma-3080` / `gemma-worker`), Wyoming Whisper STT, and Piper TTS | Dedicated Home Assistant decision and voice node, plus short-chat fallback while the 4090 games |

### Core Services

| Piece | What it does | Port |
|---|---|---|
| **Big-model engine** (`basalt_ada`, Basalt, Strata, or Splash) | Serves Qwen4 35B-A3B (1M / 6-slot 256K) and Swift Flash-Next 125B MoE for agents and chat | 8081 (local) / 8095 (remote) |
| **llama-server** ([thecodacus/llama.cpp `parallel-decision`](https://github.com/thecodacus/llama.cpp/tree/parallel-decision)) | OpenAI-compatible chat API plus Jev-mode `POST /v1/decision` (enum/boolean answers with probabilities in one forward pass) | 8080 |
| **VRAM tier supervisor** (`scripts/homellm.ps1`) | Keeps the best fitting model loaded under `home` and steps down or unloads as games or GPU jobs need VRAM | - |
| **Router** (`scripts/router.py`, multi-PC) | Owns the public LLM, Jev decision, Whisper, and Piper ports, forwards connections to the 4090 or 3080, applies the E4B decision profile, and wakes workers with Wake-on-LAN | 8080, 8082, 10300, 10200 (public), 8079 (control) |
| **Model gateway** (`scripts/gateway.py`) | Single authenticated OpenAI-compatible endpoint routing across the 4090, M5 Pro, and 3080 with per-machine keys, gaming request hold, and HA decision cache re-warm | 8090 (Tailscale HTTPS 8446) |
| **Whisper & Piper** (Wyoming) | GPU speech-to-text (biased with HA entity names) and CPU text-to-speech for Assist | 10300 (STT), 10200 (TTS) |
| **Speech API & Assist relay** | OpenAI `/v1/audio/*` wrapper for Whisper/Piper and Assist pipeline relay for Wristotle on Pebble | 10310 (HTTPS 443), 10320 (HTTPS 8443) |

---

## Choose an Engine

Pick the big-model engine that matches your hardware and OS, then follow its dedicated guide. Full side-by-side numbers live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Hardware | RAM | Engine | Measured / Reported Speed | Max Context | OS | Kit Integration |
|---|---|---|---|---|---|---|
| **RTX 40 (sm_89), 24 GB** | 64 GB | [**basalt_ada**](docs/engines/basalt-ada.md) (our 4090 default, source build) | **246.5 tok/s** Qwen4 1M (7/7 strict), **306-328 tok/s** local 6-slot swarm, **146 tok/s** Swift IQ3_S (*ours*, RTX 4090) | **1M** (Qwen4), **256K** (6x swarm / Swift NVMe park) | Windows (tested), Linux untested | `strata.engine = "basalt"`, tested |
| **Apple Silicon (24 GB+ unified)** | 24 GB+ unified | [**Splash 1.8.0**](docs/engines/splash.md) (our M5 Pro node, Homebrew) | **120.8 tok/s** sustained, **109.4 tok/s** at 20K, **5/5** pass on Qwen4 `IQ3_XXS` + DFlash2 (*ours*, M5 Pro 20-core) | **256K** (`nvfp4` KV, 14G cap, 10m idle release) | macOS 26+ (arm64) | External backend via `gateway.py` (`qwen4-m5-pro`), tested |
| **RTX 50 / Blackwell (sm_120)** | ~64 GB+ for experts | [**Basalt**](docs/engines/basalt.md) (prebuilt or source) | IQ3_S 137-187 tok/s on RTX 5060 Ti / 5080 16 GB, ~375 on RTX 5090 (*their hardware*, Basalt community) | 262K | Windows, Linux | `strata.engine = "basalt"`, **untested** (no Blackwell card here) |
| **RTX 20/30/40/50, AMD, Intel, Mac** | see Strata table | [**Strata**](docs/engines/strata.md) (prebuilt default) | 105-140 tok/s Swift IQ3_XXS (*ours*, RTX 4090), see [community benchmarks](https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md) | 128K (Swift) | Windows, Linux, macOS | `strata.engine = "strata"`, tested on Windows NVIDIA |
| **<= 12-16 GB VRAM or < 64 GB RAM** | 30 GB+ and ~137 GB free NVMe | [**Strata-HotRod**](docs/engines/hotrod.md) (3-tier VRAM/RAM/NVMe) | IQ3_S 50-70 tok/s short, 34-45 tok/s long (*their hardware*, RTX 3060 12 GB, 30 GB RAM) | 131K (262K fits) | **Linux only** | External backend via `gateway.py` (`hotrod`), **untested** |

- *Ours* means measured directly on this repo's RTX 4090, RTX 3080, or M5 Pro hardware. *Theirs* means reported by the upstream project or community.
- None of the five big-model engines implements `/v1/decision`. Keep [Jev decisions on a worker](#jev-decisions-on-a-worker) (or on a local `llama-server` tier in a single-PC setup).

---

## VRAM Tiering, TDR Protection, and Gaming

On a single Windows PC (before adding a big-model tier or a second worker), `scripts/homellm.ps1` manages `llama-server` and Whisper across four default VRAM tiers (`llm.tiers` in `config.json`). "Other programs" means everything on the GPU except the kit's own services (games, stream encoders, desktop apps, training runs).

| Tier | Other programs use | Runs | Measured VRAM (RTX 4090) |
|---|---|---|---|
| `full` | under 10 GB | Gemma 4 12B UD-Q4_K_XL + Whisper | ~10 GB + ~1.4 GB |
| `small` | 10 to 14.5 GB | Qwen3.5 4B UD-Q4_K_XL + Whisper | ~5 GB + ~1.4 GB |
| `voice` | 14.5 to 19 GB | Whisper only (no LLM) | ~1.4 GB |
| `none` | 19 GB or more | nothing | 0 |

The supervisor polls per-process GPU memory from Windows performance counters every 5 s. It downgrades immediately when other programs cross a limit, and only upgrades after usage stays 1.5 GB under the limit for 90 s (`llm.upgradeDelaySec`). Whisper uses `int8_float16` (`voice.computeType`).

**Picking limits:** set each tier's `maxOthersMiB` to `card VRAM - tier footprint - safety margin`. Leaving ~3 GB of margin on a 24 GB card gives games room to allocate memory before the supervisor steps down without paging textures to system RAM. Scale these limits down for smaller cards.

### Gaming and Unloading

- **No model loads while a game or stream runs (`llm.noLoadsDuringActivity: true`):** loading a model mid-game on an RTX 4090 caused Windows GPU driver resets (TDR) 9 to 16 s into the load. While a game or Apollo/Sunshine stream is active, the supervisor only unloads. Smaller fallback loads, upgrades, and crash restarts wait until the game ends. Outside games, a downgrade unloads immediately and waits `llm.downgradeLoadDelaySec` (60 s) before loading the smaller tier.
- **Game-start drop (`llm.activityMaxTier`):** many games size their texture pool from free VRAM at launch. The moment a game or stream starts, the supervisor drops straight to `activityMaxTier` (default `small`) and polls every `llm.activityPollSec` (2 s). With `noLoadsDuringActivity` enabled, the active model unloads immediately (measured: Strata 23.7 GB -> 0.95 GB in 6 s, Basalt gone within 12 s) and nothing loads until the game closes.
- **What happens to requests mid-game:** Home Assistant voice and decisions continue on the RTX 3080 worker through `router.py`. Through `gateway.py`, short non-tool chats fall back to Gemma on the 3080, agent/tool requests for the 4090 wait cleanly in the hold queue (`whenDown: "hold"`), and `qwen4-m5-pro` on the MacBook Pro keeps serving normally. If the worker's Whisper disappears mid-game, local Whisper (~1.4 GB) starts on the 4090 so voice keeps working.

### Long GPU Jobs

The supervisor treats training runs like games and steps the LLM down as training allocates VRAM. If a training script calls `home` as a teacher model, a silent step-down from a big model to a 4B model will degrade generated data. Pin the tier while the job runs:

```powershell
.\status.ps1 -Mode full    # pin Gemma + Whisper (VRAM checks paused)
.\status.ps1 -Mode auto    # return to automatic tiers
```

While pinned on a 24 GB card, Gemma (~10 GB) + Whisper (~1.4 GB) + desktop (~1 to 2 GB) leaves ~11 GB free. Data generators can also read `state\status.json` before each batch and pause whenever `tier` changes.

---

## 1. Install on the PC

### Prerequisites

**GPU PC (Windows 10/11):**

| Requirement | Notes |
|---|---|
| NVIDIA GPU + driver | Default build targets RTX 40 (`cudaArch` `89`). Use `86` for RTX 30 or `120` for RTX 50 |
| [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) | Workload *Desktop development with C++* (builds `llama-server`) |
| [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads) | CUDA 13 is also required for Basalt / `basalt_ada` |
| [Python 3.12](https://www.python.org/downloads/) (3.10 to 3.13) | Used by voice services, router, and gateway |
| [Tailscale](https://tailscale.com/download/windows) | Optional: remote access and HTTPS certificates for watch and clients (`winget install Tailscale.Tailscale`) |
| [Apollo](https://github.com/ClassicOldSong/Apollo) or [Sunshine](https://github.com/LizardByte/Sunshine) | Optional: stream detection hooks |
| ~25 GB free disk | Base build, Python venvs, and starter models (add ~31.5 to 120 GB for Basalt/Swift packs) |

**Home Assistant:** 2025.x or newer with [HACS](https://hacs.xyz/).

**Pebble watch (Android phone):**

| App | Source | Role |
|---|---|---|
| **Pebble app** (Core Devices) or **microPebble** | Google Play / vendor site | Pairs the watch with the phone |
| **Wristotle Companion** | [F-Droid](https://f-droid.org/en/packages/com.lazydevs.wristotle/) or [Codeberg releases](https://codeberg.org/wristotle/wristotle-companion/releases) | Turns watch dictation into voice commands |
| **Wristotle watch app** | [rePebble store](https://apps.repebble.com/wristotle_6a0e71faced0bb000943bc90) or [Rebble store](https://apps.rebble.io/en_US/application/6a0e71faced0bb000943bc90) | Watch client |
| **Tailscale** | Google Play | Connects phone to the tailnet |

Spoken replies on the watch require a model with a speaker (Pebble Time 2, Pebble Round 2).

### Run the Installer

```powershell
# In an elevated PowerShell inside this folder
Set-ExecutionPolicy -Scope Process Bypass
.\install.ps1 -CheckOnly      # creates config.json, checks prerequisites, changes nothing
notepad config.json           # set homeAssistant.url and review tailscale settings
.\install.ps1                 # builds llama-server (15-30 min), downloads models, sets up voice, tasks, firewall, Tailscale
```

`install.ps1` is safe to re-run. Useful switches: `-SkipVoice`, `-SkipBuild`, `-Rebuild`, `-SkipModels`, `-SkipApollo`, `-SkipTailscale`, `-SkipTasks`, `-NoTokenPrompt`.

During setup, you can paste a Home Assistant long-lived access token (see step 3.1). It is saved to `hass_token.txt` (restricted to your user, Administrators, and SYSTEM) so Whisper biases recognition toward your Home Assistant entity and area names.

Day-to-day commands:

```powershell
.\status.ps1              # current tier, VRAM, service health, tailnet URLs, recent switches
.\status.ps1 -Mode full   # pin a tier (full|small|voice|none), or -Mode auto to resume automatic control
.\uninstall.ps1           # removes tasks, firewall rules, hooks, and tailnet routes (keeps files)
```

Give the PC a **DHCP reservation** in your router so its LAN IP never changes.

### Main Settings (`config.json`)

| Setting | Default | Notes |
|---|---|---|
| `homeAssistant.url` | `http://homeassistant.local:8123` | LAN address of HA (Whisper hints and Assist relay) |
| `llm.tiers[]` | full / small / voice / none | Best first: `name`, `maxOthersMiB`, `whisper`, optional `model` or `external` |
| `llm.tiers[].model.*` | Gemma 4 12B / Qwen3.5 4B | Hugging Face GGUF `repo`/`file`, `ctx`, `decisionSeqs`, `chatTemplateKwargs`, `extraArgs` |
| `llm.tiers[].model.chatTemplateKwargs` | `{"enable_thinking": false}` | Keep thinking off for voice (thinking slows replies ~4x) |
| `llm.tiers[].remoteStt` / `remoteDecision` | `false` | Require a healthy worker Whisper or Jev decision backend before loading this tier |
| `llm.tiers[].upgradeMarginMiB` | `vram.upgradeMarginMiB` | Per-tier hysteresis margin (tight top tiers use a smaller margin) |
| `llm.upgradeDelaySec` | `90` | Idle time under the VRAM limit before upgrading (300 s recommended for big MoE tiers) |
| `llm.downgradeLoadDelaySec` | `60` | Outside games, wait time after unloading before loading the smaller tier |
| `llm.noLoadsDuringActivity` | `true` | Only unload during games/streams to prevent driver TDR resets |
| `llm.activityMaxTier` | `small` | Immediate cap when a game or stream starts (`""` disables the cap) |
| `llm.activityPollSec` | `2` | VRAM check interval during games/streams (5 s otherwise) |
| `vram.upgradeMarginMiB` / `headroomMiB` | `1536` / `1024` | Global upgrade margin and free headroom |
| `voice.computeType` | `int8_float16` | Whisper precision (`float16` uses roughly double the VRAM) |
| `llm.cudaArch` | `89` | CUDA compute capability for `llama-server` build |
| `voice.whisperModel` / `language` | `large-v3-turbo` / `en` | Faster-Whisper model and language |
| `voice.piperVoice` | `en_US-hfc_female-medium` | Any [Piper voice](https://huggingface.co/rhasspy/piper-voices) |
| `voice.endpointingSec` | `0.8` | Silence window before finalizing a transcript |

---

## 2. Tailscale (Remote Access)

Tailscale gives the watch, laptop, and remote clients valid HTTPS certificates over your private tailnet. Nothing is exposed to the public internet (the kit uses `tailscale serve`, never `funnel`).

```json
"tailscale": {
  "enabled": true,
  "login": true,
  "authKeyFile": "",
  "hostname": "",
  "unattended": true,
  "allowTailnetFirewall": true,
  "serve": {
    "speechApi": 443,
    "haRelay": 8443,
    "llm": 0,
    "gateway": 8446
  },
  "advertiseLanRoute": false
}
```

What `install.ps1` configures:

1. Runs `tailscale up --unattended` (or uses `authKeyFile`) so the PC stays connected across reboots without interactive login.
2. Allows `100.64.0.0/10` through the Windows firewall when `allowTailnetFirewall` is enabled.
3. Publishes each non-zero port in `serve` with `tailscale serve --bg --https=<port>`. Enable **MagicDNS** and **HTTPS Certificates** in the Tailscale admin console (DNS page) first.
4. Optionally advertises your LAN subnet when `advertiseLanRoute` is true (not required for the watch because the Assist relay reaches HA on the LAN).

Run `.\status.ps1` to print the live tailnet URLs.

**Phone setup:** install Tailscale, sign into your tailnet, and enable **Always-on VPN** in Android VPN settings. If `*.ts.net` fails to resolve, set Android **Private DNS** to *Off* or *Automatic*, or enable *Use Tailscale DNS* in the Tailscale app.

**Shared tailnets:** restrict published ports with a Tailscale ACL grant (tag the PC `tag:homellm` first):

```json
"grants": [
  { "src": ["you@example.com"], "dst": ["tag:homellm"], "ip": ["443", "8443", "8446", "8080", "10200", "10300", "10310"] }
]
```

---

## 3. Home Assistant Setup

### 3.1 User and Token

1. **Settings -> People -> Users -> Add user**, e.g. `homellm` (non-administrator).
2. Sign in as that user -> **Profile -> Security -> Long-lived access tokens -> Create token**.
3. Use this token during `install.ps1` (Whisper name hints) and in Wristotle (step 4.4).

### 3.2 Conversation Agent

1. In HACS (**HACS -> Custom repositories**), add `https://github.com/skye-harris/hass_local_openai_llm` as type *Integration*, install **Local OpenAI LLM**, and restart Home Assistant.
2. Add integration **Local OpenAI LLM**: server type **llama.cpp**, URL `http://<PC-LAN-IP>:8080/v1`, empty API key.
3. Add a conversation agent: model `home`, LLM API **Assist**, *Enable thinking* **off**, *Use loaded model* off, temperature **0.1 to 0.3**, date/time injection on (keeps the prompt cacheable), history ~5 turns.
4. Starter system prompt for 4B to 12B voice models:

```text
You are a voice assistant for Home Assistant. Replies are spoken aloud.
Answer in one short sentence. Confirm actions directly without explaining how.
Plain text only: no markdown, lists, asterisks or emoji.
Only say an action happened if the tool call succeeded; if it failed, say "Sorry, I couldn't do that."
Never guess a device state.
The request comes from speech recognition and may contain misheard words; use the closest matching device or area name.
Don't end with a question unless the request is truly ambiguous.
Never control: <locks, alarm, garage door>
```

Home Assistant already injects tool rules, exposed entities, and live-state guidance, so keep those out of your custom prompt.

> Do not use *Local LLMs* (`acon96/home-llm`) v0.4.11 on HA 2026.9+: it crashes with `module 'probatio._vol_shim.validators' has no attribute '_WithSubValidators'` before calling the server.

### 3.3 Speech-to-Text and Text-to-Speech

1. **Add integration -> Wyoming Protocol** -> host `<PC-LAN-IP>`, port `10300` (Whisper).
2. **Add integration -> Wyoming Protocol** -> host `<PC-LAN-IP>`, port `10200` (Piper).

Stop the built-in HA Whisper/Piper add-ons so they do not conflict.

### 3.4 Voice Assistant Pipeline

Under **Settings -> Voice assistants**, create or edit your pipeline:

- Conversation agent: your Local OpenAI LLM agent (or `homellm_assist` from step 3.7)
- *Prefer handling commands locally*: **on**
- Speech-to-text: `faster-whisper`, English
- Text-to-speech: `piper`, voice `hfc_female` (or your configured voice)
- Set it as the **preferred** assistant (the watch relay targets the preferred pipeline)

### 3.5 Exposed Entities

Under **Settings -> Voice assistants -> Expose**, keep exposed entities **under ~30** and add **aliases** for hard-to-hear names. Every exposed entity goes into both the LLM context and Whisper's name hints.

### 3.6 Jev-Mode Decisions

Copy the installer-generated `homeassistant\homellm.yaml` to `/config/packages/` and enable packages in `configuration.yaml`:

```yaml
homeassistant:
  packages: !include_dir_named packages
```

This adds `script.homellm_decide` for multiple-choice automations with probabilities.

### 3.7 Decision-First Assist Agent (`homellm_assist`)

`homeassistant\custom_components\homellm_assist` runs as a conversation agent in front of your fallback LLM agent. For every utterance, it queries `/v1/decision` with fixed-choice schemas so the model cannot hallucinate a device name:

- **action:** `turn_on`, `turn_off`, `open`, `close`, `set_brightness`, `brighten`, `dim`, `set_color`, `set_temperature`, `warmer`, `cooler`, or `other`
- **device:** each exposed device appears once by primary name, with aliases documented in instructions (`Other names: Car = Driveway Car Lock`) so confidence does not split across aliases
- **values:** color (red, orange, yellow, green, cyan, blue, purple, magenta, pink, white), white temperature (warm/soft 2700 K, neutral 4000 K, cool 5000 K, daylight 6500 K, or 2000 to 6500 K), and brightness

**Brightness rules:**

- Spoken percentages (`5%`, `twenty five percent`) are parsed directly from text for exact 0 to 100 values (avoiding digit scoring confusion between 5 and 50). The model's bucketed guess is used only when no number is spoken.
- Relative `brighten` / `dim` steps: explicit `"by 30 percent"` uses 30 points, `"a little"` uses 10, `"a lot"` uses 40, and unspecified uses 20.
- Dimming floors at 1% (never turns off). Brightening an off light turns it on at that level. `"Dim ... to 12 percent"` sets 12%.
- With a spoken percentage, the action confidence threshold drops to 0.5 because `set`, `dim`, and `brighten` all converge to the same target.

**Warmer / cooler:** shifts color temperature by the configured step (default 500 K, `0.6x` for "a little", `2x` for "a lot"), clamped to the light's supported range.

When action (default 0.7), device (0.6), and value (0.5) pass confidence checks and match the entity's capabilities, `homellm_assist` executes and replies in 0.1 to 0.6 s. Everything else (general questions, multi-device requests, unknown devices, low confidence) passes unchanged to your fallback LLM agent.

**Doors and locks (locks, garage/gate/door covers):**

- Only `open`/`close` or `lock`/`unlock`, one device at a time.
- Stricter 0.9 confidence gate on both action and device (Configure -> security threshold).
- No-op check skips commands that would not change state (protecting single-pulse toggle garage openers).
- Excluded from room and whole-house commands. Alarms never run on the fast path.

**Room and house scopes:**

| Scope | Example | Targets |
|---|---|---|
| One device | "close the master bedroom shades" | That single device |
| This room | "close the shades", "turn off the lights" | Every exposed device of that kind in the voice satellite's area |
| Named room | "turn off the TV room lights" | That kind in the named area |
| Whole house | "close all the shades" | That kind everywhere |

- Supported device kinds: lights, shades, switches, and fans (brightness, color, and color temperature skip unsupported lights).
- `"This room"` requires a voice satellite assigned to an area. Requests from phones, the watch, or the web UI go to the fallback agent.
- Naming a group controls it as one device, while `"each"`, `"every"`, `"all"`, `"both"`, or `"individually"` targets individual exposed devices. In room/house commands, groups with unexposed members are used while groups whose members are all exposed are skipped.
- YAML entities need a `unique_id` to receive an area assignment.

**Install `homellm_assist`:**

1. Copy `homeassistant\custom_components\homellm_assist` to `/config/custom_components/` and restart HA.
2. Add **Home LLM Assist** under Settings -> Devices & services. Set the decision URL (`http://<pc>:8082/v1/decision` when using the worker decision port, or `:8080/v1/decision` on a single PC) and pick your fallback conversation agent.
3. Select **Home LLM Assist** as the conversation agent in your Assist pipeline. Decisions log at `INFO` under `custom_components.homellm_assist`.

---

## 4. Pebble Watch (Wristotle)

Voice flows from the watch -> phone -> **Whisper on the PC** -> **Assist pipeline via `ha_relay.py`** -> **Piper on the PC** -> watch speaker, all over Tailscale. Home Assistant stays private on your LAN.

### 4.1 Pair the Watch

Install the **Pebble app** (Core Devices) or **microPebble** on Android and pair the watch.

### 4.2 Install Wristotle

1. Install **Wristotle Companion** from F-Droid or Codeberg.
2. Install the **Wristotle watch app** from the rePebble or Rebble store.
3. Grant the setup permissions in Wristotle Companion.
4. Enable **Show advanced settings** in Wristotle **Settings**.

### 4.3 Speech-to-Text on the PC

**Settings -> Voice & AI -> Models & learning -> Speech-to-text:**

| Field | Value |
|---|---|
| Mode | **Cloud primary, local fallback** |
| Base URL | `https://<pc>.<your-tailnet>.ts.net/v1` (from `.\status.ps1`) |
| API key | empty |
| Model | `whisper` (any value works) |

Tap **Test connection** (an empty transcript on silence is expected because VAD filters silence). Keep the phone's local Whisper model downloaded as offline fallback.

### 4.4 Home Assistant Commands

**Settings -> Voice & AI -> Home Assistant:**

| Field | Value |
|---|---|
| Base URL | `https://<pc>.<your-tailnet>.ts.net:8443` (no trailing path) |
| Long-lived access token | Token from step 3.1 |
| Response timeout | **20** seconds |
| Custom trigger words | Optional, e.g. `jarvis` (built-in: "hey home assistant", "home assistant", "hass") |

`ha_relay.py` routes calls through your **preferred Assist pipeline**, forwards your token to HA, and preserves follow-up conversation context for 5 minutes.

### 4.5 Spoken Replies from Piper

**Settings -> Voice & AI -> Speech:**

1. Enable **Speak on watch**.
2. Under **Speak which replies?**, select **Home Assistant** (plus any others you want spoken).
3. Mode: **Cloud primary - HTTP first, Android fallback**.
4. HTTP endpoint: Base URL `https://<pc>.<your-tailnet>.ts.net/v1`, Model `tts-1`, Voice `alloy` (uses the PC's default Piper voice, or pass an explicit Piper voice name).
5. Verify with **Test -> Speak on watch (primary only)**.

### 4.6 Ask Agent Through the Assist Pipeline (Optional)

`ha_relay.py` also exposes `/v1/chat/completions`, so Wristotle's **Ask Agent** can run through your Assist pipeline without MCP setup.

**Settings -> Voice & AI -> Ask Agent:**

| Field | Value |
|---|---|
| Provider | **OpenAI-compatible** |
| Endpoint URL | `https://<pc>.<your-tailnet>.ts.net:8443/v1/chat/completions` |
| API key | Home Assistant token from step 3.1 |
| Model | `assist` |
| Routing | **Send unrecognised speech to Ask Agent** (recommended) |
| Response timeout | **20** seconds |
| Turns to remember | **0** (HA tracks 5 minutes of follow-up context itself) |

| Routing mode | Behavior | Phone calls / texts |
|---|---|---|
| Off (default) | Ask Agent only on trigger words | Unaffected |
| **Send unrecognised speech to Ask Agent** | On-phone commands first, unmatched speech goes to Assist | Unaffected (recommended) |
| Ask Agent only | Every utterance goes to Assist | Lost (Assist cannot place calls/texts) |

### 4.7 Weather Questions

`"What's the weather"` is intercepted locally by Wristotle (current conditions only, requires recent phone location). Say **"weather in `<city>`"** or route through Home Assistant with *"home assistant, what's the weather?"* / *"ask agent, what's the weather tomorrow?"* (expose a weather entity and a small `weather.get_forecasts` script for multi-day forecasts).

### 4.8 Try It

Press dictation on the watch and say *"Home assistant, turn on the kitchen light."* Check `logs\speechApi.err.log` and `logs\haRelay.err.log` on the PC to see the transcript and reply.

---

## 5. Multi-Machine Cluster

### Router and Worker Takeover

In a multi-PC setup, the 4090 desktop runs as the **orchestrator** with `scripts/router.py` (`HomeRouter` task) owning the public ports (LLM `8080`, Jev decisions `8082`, Whisper `10300`, Piper `10200`). Its own local services move to `cluster.localPorts` (`127.0.0.1:8081`, `10301`, `10201`). Clients keep talking to the orchestrator and never notice backend transitions.

- **Routing rules:** while a game or stream runs on the 4090 (or during a local model swap plus a 30 s grace window), traffic shifts to a healthy worker. Kinds in `cluster.preferWorkers` (for example `["decision", "stt", "tts"]`) always route to the worker first so the 4090 keeps 100% of its VRAM for Basalt. If no backend is ready yet, new connections wait up to `cluster.waitForBackendSec` (30 s) rather than failing immediately.
- **Router concurrency and cancellation hardening:** `router.py` enables `TCP_NODELAY` on both client and backend sockets, listens with `backlog=256`, and relays bidirectional streams with `asyncio.wait(..., return_when=asyncio.FIRST_COMPLETED)` so the peer task cancels and both sockets close immediately when either side disconnects.
- **Worker lifecycle and Wake-on-LAN:** workers poll `GET http://<orchestrator>:8079/assignment`, load models when asked (immediately on game start or after 15 s of local downtime), and release after 60 s of idle healthy orchestrator operation. If a worker with a configured `mac` has not polled for 20 s while needed, the router sends Wake-on-LAN packets every minute (up to 5 retries).
- **Measured handoff:** 103 requests across a stream start, stream end, and Gemma swap produced 0 failures (the single request landing right at stream start waited 14 s while the worker spun up).

**Setup:**

1. **Orchestrator:** set `cluster.role` to `"orchestrator"` and add your worker under `cluster.workers` (`name`, `host`, optional `mac`). Re-run `install.ps1`.
2. **Worker:** copy `config.worker.example.json` to `config.json` (set `cluster.role: "worker"`, `cluster.name`, `cluster.orchestrator: "http://<orchestrator-ip>:8079"`, and tiers sized for its VRAM), plus `scripts\`, `llama.cpp\build\bin\` (built for the worker's `cudaArch`, e.g. `86` for RTX 30-series), `models\`, and `requirements-stt.txt`.
3. Run `scripts\install-worker.ps1` as Administrator on the worker. Check state anytime with `.\status.ps1` or `GET http://<orchestrator>:8079/status`.

### Jev Decisions on a Worker

Our reference RTX 3080 worker runs **Gemma 4 E4B QAT UD-Q4_K_XL** (4K context, f16 KV, 24 decision sequences) alongside CUDA Whisper `large-v3-turbo` and CPU Piper, freeing the RTX 4090 for Basalt while leaving ~5.5 GiB of VRAM free on the 3080.

1. On the worker, put `llm._exampleJevTier` from [config.worker.example.json](config.worker.example.json) first in `llm.tiers`, stage the GGUF in `models\`, and run `scripts\install-worker.ps1`.
2. On the orchestrator, set `cluster.decisionPort` to `8082`, add `"decision"` (plus `"stt"` and `"tts"`) to `cluster.preferWorkers`, and copy `decisionProfile` from `cluster._exampleDecisionWorker` onto your worker entry.
3. Re-run `install.ps1` and point `homellm_assist` at `http://<orchestrator>:8082/v1/decision`.

`router.py` spawns a loopback `scripts/decision_profile.py` proxy for the worker that checks the loaded model and applies the tuned 9-field Home LLM Assist prompt profile and transcript normalizer (handling trailing cancellations and `"pull down/up"` shade phrasing) without touching non-HA decision payloads.

**Measured live accuracy:** tuned Gemma 4 E4B passed **143/143** live through the router at **144 ms median / 167 ms p95** with **0 fallback actions** (up from 122/143 bare). See [docs/BENCHMARKS.md#live-decision-route](docs/BENCHMARKS.md#live-decision-route).

### Local Big-Model Tier (Basalt or Strata)

On the RTX 4090 desktop (24 GB VRAM, 64 GB RAM), the top external tier (`llm._exampleStrataTier`, `strata.engine = "basalt"`) launches `armandodollia/basalt_ada` `v0.5.7` via `scripts/strata-serve.ps1` (`HomeLLM Strata` user task) bound to `127.0.0.1:8081`:

- **Default (`home` -> `qwen4-35b-a3b`):** `ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP.basalt` at **1M context** (`1,048,576` tokens, `int8` KV, `spec=8` MTP, `vision=dynamic`). Passed 7/7 strict at 246.5 tok/s and 5/5 cold recall at 1,046,931 prompt tokens.
- **6-slot parallel batching (`qwen4-swarm` -> `qwen4-35b-a3b-swarm`):** 256K context with `parallel: 6` enabled by the `G=8` segmented decode attention fix (`306 to 328 tok/s` local aggregate, `2.94 s` / `218.3 tok/s` 6-way over Tailscale).
- **On-demand 125B MoE (`qwen3.8-flash-next`):** `Swift-FN-IQ3_S.basalt` at 128K context in the multi-model config (or 256K standalone with direct NVMe conversation parking).

Follow [docs/engines/basalt-ada.md](docs/engines/basalt-ada.md) for the RTX 4090 setup, [docs/engines/basalt.md](docs/engines/basalt.md) for RTX 50 Blackwell, or [docs/engines/strata.md](docs/engines/strata.md) for prebuilt Strata.

**Switching local engines:** change `strata.engine` (`"basalt"` or `"strata"`), then bounce the tier with `.\status.ps1 -Mode none` followed by `.\status.ps1 -Mode auto`. Both installs stay on disk.

### External Backends (M5 Pro Splash and Remote HotRod)

External machines run their own inference servers and plug straight into `gateway.py` with `healthCheck: true`, `backendKeyFile`, and **no `requireTier`**:

- **Apple M5 Pro MacBook Pro ([docs/engines/splash.md](docs/engines/splash.md)):** runs **Splash 1.8.0** persistently via `clients/splash-m5-serve.example.sh` and `clients/com.user.splash-m5.example.plist` on port `8095`. Serves `ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS` + `DFlash2` (`qwen4-m5-pro`, 256K context, `--max-memory 14G`, `--kv-format nvfp4`, `--idle-release 10m`) at **120.8 tok/s sustained / 109.4 tok/s at 20K (5/5 pass)**. Executes concurrently alongside both the RTX 4090 and RTX 3080 (2.19x speedup on 4-way 3-machine probes) and stays up while the 4090 games.
- **Remote Linux low-VRAM box ([docs/engines/hotrod.md](docs/engines/hotrod.md)):** runs **Strata-HotRod** on a Linux machine and routes through `gateway.py` (`swift-hotrod-remote`).

### Single-GPU 27B Fallback (Without 64 GB RAM)

If your 24 GB card does not have 64 GB of system RAM for a big MoE tier, you can still run a dense 27B coding model (`Swift 1.5 Qwen3.8 27B Q4_K_M`) at 96K context in a `remoteStt: true` tier while the worker handles Whisper and Piper (~21.7 GB VRAM total, leaving ~2.8 GB headroom). Keep `enable_thinking: false` as the server default and pass `"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "medium"}` per agent request.

---

## 6. Model Gateway

`scripts/gateway.py` (`HomeLLM Gateway` task, `gateway.enabled: true`) exposes one OpenAI-compatible API (`127.0.0.1:8090`, published over Tailscale HTTPS on port `8446`) in front of all three machines.

### Current Gateway Model Aliases

| Gateway Model ID | Target Machine & Backend | Context | Notes |
|---|---|---|---|
| `qwen4-35b-a3b` | RTX 4090 (`basalt_ada` -> `home`) | 1,048,576 | Default chat/coding model. Falls back to `gemma-worker` for small non-tool chats while gaming, holds tool/long requests |
| `qwen4-35b-a3b-swarm` | RTX 4090 (`basalt_ada` -> `qwen4-swarm`) | 262,144 | 6-slot true parallel batching for multi-agent swarms |
| `qwen4-m5-pro` | Apple M5 Pro (`Splash 1.8.0` -> `qwen4-m5-pro`) | 262,144 | Independent external node, runs concurrently with 4090 and 3080 (`whenDown: "fail"`) |
| `qwen3.8-flash-next` | RTX 4090 (`basalt_ada` -> `qwen3.8-flash-next`) | 131,072 | On-demand Swift 1.5 Flash-Next 125B MoE |
| `qwen4-cleanup` | RTX 4090 (`basalt_ada` -> `home`) | 1,048,576 | Keyboard dictation cleanup (`effort: "low"`, `minMaxTokens: 512`, 14/16 pass at 341 ms median) |
| `gemma-worker` / `gemma-worker-think` | RTX 3080 (`llama.cpp` -> `home`) | 4,096 | Chat-only worker fallback (`chatOnly: true`, strips tools and trims history) |
| `jev-decision` | RTX 3080 (`router.py` -> `/v1/decision`) | 4,096 | Turns chat messages (`options: a \| b`, `[a\|b]`, bullets, or yes/no) into fixed-choice Jev calls |

### Gateway Model Config Fields (`config.json`)

| Field | Meaning |
|---|---|
| `url`, `kind` | Backend base URL (`chat`) or `jev` fixed-choice adapter |
| `backendKeyFile`, `backendModel` | Git-ignored file containing the backend's bearer token (re-read per call, used by Splash and HotRod) and backend model alias |
| `effort` / `think` | Forces `reasoning_effort` (`none`/`low`/`medium`/`high`/`xhigh`) or `enable_thinking`. Omit both to pass client effort selectors straight through |
| `reasoningBudget` | Hard cap on thinking tokens (`reasoning_budget_tokens`) |
| `minMaxTokens` | Minimum floor enforced on `max_tokens` and `max_completion_tokens` (used by `qwen4-cleanup` so keyboard clients with short caps never truncate thinking + output) |
| `chatOnly`, `promptBudget`, `maxReply` | Strips tools, shortens long system prompts, and trims old turns for small-context models |
| `requireTier`, `requireModel`, `healthCheck` | Availability gates checking `state\status.json`, `/props`, and `GET <url>/health` |
| `fallback`, `whenDown` | While unavailable: route short non-tool prompts to `fallback`, otherwise `"fail"` (503) or `"hold"` |

### Hardening and Operational Features

- **Parallel connection pool & instant disconnect cleanup:** `gateway.py` runs `aiohttp` with `handler_cancellation=True`, `TCPConnector(limit=100, limit_per_host=0)` (so 6-way parallel `qwen4-35b-a3b-swarm` requests to `127.0.0.1:8081` are never throttled per host), and immediate upstream `up.close()` inside `except BaseException` when a client drops mid-stream or mid-hold.
- **Session affinity headers:** forwards `BASALT_SESSION_HEADERS` (`x-llm-flow-id`, `x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id`) to both Basalt and Splash so multi-turn conversations hit warm prompt caches.
- **Gaming hold queue (`whenDown: "hold"`):** while the 4090 is gaming or swapping tiers, tool requests and long prompts stay open with keepalives every 15 s (SSE comment lines for streams, leading spaces for JSON) up to `hold.maxHours` (4 h). Once the tier returns, the request executes normally without forcing any GPU load during the game. Set client timeouts above 4 h (`15300` s in the templates below).
- **Per-machine API keys:** every request requires `Authorization: Bearer <key>`. `gateway.keyFile` is the `default` key, and each `<label>.txt` in `gateway.keyDir` grants a revocable key for one machine (logged as `[<label>]` in `logs\gateway.log`). Generate keys with `[Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))` in PowerShell 7 and copy them out of band (for example via Taildrop).
- **`POST /v1/decision` and HA cache re-warm:** proxies raw Jev decisions for external tools and then re-sends Home Assistant's live decision payload (`scripts/ha_payload.py`, rebuilt every 15 min) so the next voice command stays a cache hit (0.3 s vs 1.0 s cold).

---

## 7. Clients (OpenCode, T3 Code, Hermes)

Templates live in `clients\`. Replace `<pc>.<your-tailnet>.ts.net` with your orchestrator's Tailscale MagicDNS name and keep bearer keys in `chmod 600` files.

### OpenCode and T3 Code (`clients/opencode.example.json`)

Copy to `~/.config/opencode/opencode.json` (also read by T3 Code's OpenCode provider):

- One provider `home` (`@ai-sdk/openai-compatible`) pointing at `https://<pc>.<your-tailnet>.ts.net:8446/v1`, `apiKey` set to `{file:~/.config/opencode/home-gateway.key}`, and `timeout: 15300000` ms (> 4 h hold queue).
- Default model `home/qwen4-35b-a3b` (1M context), plus `qwen4-35b-a3b-swarm` (256K, 6x parallel), `qwen4-m5-pro` (256K on the MacBook Pro), `qwen3.8-flash-next` (128K), `gemma-worker` (4K chat-only), and `jev-decision` (4K).
- Models expose `none`, `low` (with `reasoning_budget_tokens: 4096`), `medium`, `high`, and `xhigh` variants so T3 Code builds its **Reasoning** selector automatically.

### Hermes (`clients/hermes-config.example.yaml`)

Merge into your Hermes `config.yaml`:

- Provider `home-4090` pointing at `http://127.0.0.1:8090/v1` on the gaming PC (or the tailnet gateway URL elsewhere), with `qwen4-35b-a3b` as default and `qwen4-35b-a3b-swarm` and `qwen4-m5-pro` listed alongside it.
- Set `request_timeout_seconds`, `stale_timeout_seconds`, and `agent.gateway_timeout` to `15300` so held requests survive long gaming sessions.
- Set per-model defaults under `agent.reasoning_overrides` (for example `qwen4-35b-a3b: xhigh`). Never hard-code `extra_body.chat_template_kwargs.reasoning_effort` on the provider because it outranks per-request `reasoning_effort` and breaks the UI effort selector.

### Remote Hermes ACP Bridge with Multi-Profile Routing (`clients/hermes_acp_bridge.py`)

Stdlib-only Python 3.9+ ACP stdio bridge that lets T3 Code on your Mac or laptop drive Hermes on the gaming PC over tailnet HTTPS (`:8445`). Streams `/api/sessions/{id}/chat/stream`, turns dangerous-command approvals into native ACP permission prompts, and exposes both **Model** and **Reasoning effort** selectors.

1. Copy `clients/hermes_acp_bridge.py` to `~/.local/share/hermes-remote/` and save your Hermes API key in `~/.config/hermes-remote/key` (`chmod 600`).
2. Set `HERMES_URL=https://<pc>.<your-tailnet>.ts.net:8445` and verify with `python3 ~/.local/share/hermes-remote/hermes_acp_bridge.py --check`.
3. Register it in T3 Code settings as an ACP provider running `/usr/bin/python3` with the bridge path.
4. **Isolated profiles:** pass `--profile <name>` (or set `HERMES_PROFILE=<name>`) to target a separate Hermes instance at `/p/<name>` with its own key file `~/.config/hermes-remote/<name>.key` and isolated memory.
5. Known limitation: Hermes' session stream does not emit thinking-token chunks yet, so remote T3 Code displays final answers while the selected `reasoning_effort` still takes effect server-side.

### T3 Code Notes

- **Refreshing cached model lists:** after editing `opencode.json`, toggle the provider instance off and back on in T3 Settings (or flip `enabled` in `~/.t3/userdata/settings.json`) instead of restarting T3.
- **Sharing Tailscale port 443 with T3 remote access:** if T3 remote access claims `https://<pc>.<your-tailnet>.ts.net/`, add a dedicated path route for the watch Speech API:

```powershell
tailscale serve --bg --https=443 --set-path=/v1/audio http://127.0.0.1:10310/v1/audio
```

---

## 8. Operations and Reference

### Measuring Accuracy (Eval)

```powershell
# Rebuild live HA decision payload and score a Jev server
voice\stt\Scripts\python.exe scripts\ha_payload.py
voice\stt\Scripts\python.exe eval\run_eval.py http://<server>:<port> <label> [eval\cases.json]
```

`ha_payload.py` requires an admin HA token to read registries. Start `eval\cases.json` from `eval\cases.example.json` using your own devices and areas. On Apple Silicon, run `python3 eval/bench_splash_m5.py` to benchmark Splash 1.8.0 candidates.

### Activity Detection

Games and streams hold back model loads (`noLoadsDuringActivity`) and trigger immediate unloading (`activityMaxTier`). A game counts as running when Steam reports an active app or a process launches from a Steam library, `C:\Program Files\Epic Games`, `C:\Program Files\EA Games`, Ubisoft's `games` directory, or `C:\XboxGames`. Add extra executables (such as Battle.net titles) to `games.txt` and exclude false positives (Wallpaper Engine is excluded by default) in `ignore.txt`. Apollo/Sunshine stream state is hooked by `install.ps1` via `scripts\apollo-stream.ps1`.

### Security Notes

- Firewall rules open service ports only to your **local subnet** and, when enabled, your **tailnet** (`100.64.0.0/10`), never the public internet.
- `gateway.py`, Splash (`SPLASH_API_KEY`), and HotRod (`STRATA_API_KEY`) require bearer keys stored in git-ignored files (`gateway-keys\`, `backend-keys\`, `~/.config/splash/api.key`). Delete a machine's key file to revoke access immediately.
- Use a non-admin Home Assistant user for `hass_token.txt`. `ha_relay.py` never stores tokens and passes each caller's token directly to HA.

### Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| HA Wyoming spins or Assist hangs at STT | Windows created a **Block** firewall rule for Python. Re-run `install.ps1 -SkipBuild -SkipModels` |
| Every LLM call fails after ~16 s with empty server logs | Windows created a **Block** rule for `llama-server.exe`. Re-run `install.ps1 -SkipBuild -SkipModels` |
| "Unexpected error during intent recognition" | On HA 2026.9+, switch from *Local LLMs* to *Local OpenAI LLM* (step 3.2) |
| Voice replies take > 1 s | Thinking is enabled. Keep `enable_thinking: false` in config and *Enable thinking* off in HA |
| Device names misheard | Configure `hass_token.txt` (step 3.1) for Whisper hints and add HA entity aliases |
| Piper exits right after "Ready" | Re-apply the Windows patch: `voice\tts\Scripts\python.exe scripts\patch_piper.py` |
| Stuck on a small tier | Check `.\status.ps1` for VRAM used by other apps or a leftover `state\override.txt` |
| Strata/Basalt tier skips for 15 min | `HomeLLM Strata` needs an active logged-on user session plus healthy worker STT/decisions (`remoteStt`, `remoteDecision`). Check `logs\strata-serve.log` |
| Basalt loads then immediately unloads | Supervisor is counting Basalt's VRAM as another app. Ensure `external.processMatch` matches your Basalt path and config filename |
| Basalt returns "unknown model" | Apply `basalt\patches\0001-any-model-name.patch` (re-apply after `git pull`) or set `backendModel` in `gateway.models` |
| Basalt 256K Swift slow on chat switch (~38 s) | Enable `conversation-cache-disk-direct: true` on the direct-parking build ([basalt-ada.md](docs/engines/basalt-ada.md#6-256k-swift-context-on-64-gb-ram-direct-nvme-parking)) |
| `qwen4-m5-pro` returns 503 or Host error | Check the MacBook is awake, `launchctl print gui/$(id -u)/com.user.splash-m5` is running, and `--allowed-host` matches the URL host in `config.json` |
| Gateway answers 503 "isn't loaded" | `requireTier`/`requireModel`/`healthCheck` failed and `whenDown` is `"fail"`. Pick another model or enable `"hold"` |
| Agent request hangs while gaming | Expected with `whenDown: "hold"` (`HOLD` in `logs\gateway.log`). Raise client timeout above `hold.maxHours` (`15300` s) |
| T3 Code effort selector has no effect on Hermes | Remove `extra_body.chat_template_kwargs` from Hermes' provider config and update `clients/hermes_acp_bridge.py` |
| Watch speech returns 404 after T3 remote access | Re-add the `/v1/audio` Tailscale serve path route (see T3 Code Notes) |

Logs live in `logs\`: `supervisor.log`, `server-<tier>.err.log`, `voice.log`, `whisper.err.log`, `piper.err.log`, `speechApi.err.log`, `haRelay.err.log`, `router.log`, `gateway.log`, `strata-serve.log`.

### Layout

```text
install.ps1 / uninstall.ps1 / status.ps1
config.example.json               -> config.json (orchestrator / single PC)
config.worker.example.json        -> config.json (worker PC)
games.txt, ignore.txt             game detection allow/ignore lists
scripts/
  homellm.ps1                     VRAM tier supervisor (task HomeLLM)
  voice.ps1                       voice supervisor (task HomeVoice)
  router.py                       multi-PC TCP router, Wake-on-LAN, decision port (task HomeRouter)
  decision_profile.py             tuned Gemma E4B prompt profile and transcript normalizer
  gateway.py                      authenticated multi-machine model gateway (task HomeLLM Gateway)
  ha_payload.py                   rebuilds live HA decision payload (gateway re-warm and eval)
  strata-serve.ps1                launches local Basalt or Strata external tier (task HomeLLM Strata)
  install-worker.ps1              worker PC installer
  speech_api.py / ha_relay.py     OpenAI speech wrapper and Assist pipeline relay for Wristotle
  patch_piper.py                  Windows fix for wyoming-piper
  apollo-stream.ps1               Apollo/Sunshine stream flag hook
  common.ps1                      shared PowerShell helpers
docs/
  BENCHMARKS.md                   full recorded benchmark tables across all machines
  engines/
    basalt-ada.md                 RTX 4090 / sm_89 setup (basalt_ada 0.5.7: Qwen4 1M, 6x swarm, Swift)
    splash.md                     Apple Silicon M5 Pro setup (Splash 1.8.0 + DFlash2)
    basalt.md                     RTX 50 / Blackwell setup
    strata.md                     prebuilt multi-GPU Strata setup
    hotrod.md                     remote Linux low-VRAM Strata-HotRod setup
basalt/                           basalt_home.example.json, qwen4-swift.example.json,
                                  basalt_blackwell.example.json, build_ada_local.bat, patches/
engines/hotrod/                   run-hotrod.example.sh, config-additions.example.json
clients/                          opencode.example.json, hermes-config.example.yaml,
                                  hermes_acp_bridge.py, splash-m5-serve.example.sh,
                                  com.user.splash-m5.example.plist
eval/                             run_eval.py, bench_splash_m5.py, cases.example.json, results/
homeassistant/                    custom_components/homellm_assist/ and homellm.template.yaml
```

### Credits

- Inspired by Codacus' video [*Can You Run Any LLM in Jev Mode Using llama.cpp?*](https://www.youtube.com/watch?v=bcGO7xre46o) and [thecodacus/llama.cpp `parallel-decision`](https://github.com/thecodacus/llama.cpp/tree/parallel-decision).
- Big-model engines: [armandodollia/basalt_ada](https://github.com/armandodollia/basalt_ada), [Ex3c4Def/basalt_ada](https://github.com/Ex3c4Def/basalt_ada), [jesdga95/basalt](https://github.com/jesdga95/basalt), [incoai/splash](https://github.com/incoai/splash), [Niko1221/Strata](https://github.com/Niko1221/Strata), and [sangharshadhyeta/Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod).
- Model license note: Swift 1.5 models use the Swift Open License v1.0 (free for personal use and organizations under US$1M revenue). Check each model card before commercial use.
