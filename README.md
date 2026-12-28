# Home LLM GPU Kit

[Benchmarks](docs/BENCHMARKS.md) · [Tool-Mode Benchmarks](docs/benchmarks-programmatic-tools.md) · [Choose an Engine](#choose-an-engine) · [Quick Start](#1-install-on-the-pc) · [Multi-Machine Cluster](#5-multi-machine-cluster) · [Model Gateway](#6-model-gateway) · [GVS5H Local & Skills](#7-gvs5h-local-auto-orchestrator-and-skills) · [Clients](#8-clients-opencode-t3-code-hermes)

Already running Ollama, llama.cpp, LM Studio or vLLM? Follow the [one-machine gateway quick start](gvs5h-router/README.md#quick-start-on-one-machine) to get a first answer, try the solver and add other machines. You can use your own hardware without any of the machines below.

Run a local AI, voice, and multi-agent batch stack across an always-on Linux/Steam Deck control plane, a thin RTX 4090 gaming PC, an RTX 3080 Strata worker, an Apple M5 Pro MacBook Pro, and a dedicated PlayStation 5 `PS5LM` decision node. Wire it into Home Assistant Assist, a Pebble watch (Wristotle + Rebble ASR), a live 4-node telemetry PWA (`monitor/`), and coding agents (OpenCode, T3 Code, Hermes, and `gvs5h-local`) over Tailscale. On both Windows gaming PCs, VRAM and game supervisors unload models automatically when a game or Apollo stream starts so GPUs stay responsive without driver resets.

## Current 5-Node Stack (December 2026)

```mermaid
flowchart LR
    subgraph Clients["Clients (LAN and Tailscale)"]
        HA["Home Assistant (homellm_assist + Wyoming)"]
        Watch["Pebble Watch (Wristotle + Rebble ASR)"]
        Agents["OpenCode, T3 Code, gvs5h-local (MCP/ACP)"]
        Hermes["Hermes (default gvs5h-auto)"]
        PWA["llm-monitor PWA (4-node telemetry + push)"]
    end

    subgraph ControlPlane["Always-On Linux / Steam Deck Control Plane"]
        GW["gateway.py (:8090 / tsdproxy HTTPS, gvs5h-auto, /monitor/state)"]
        Router["router.py (:8079/:8082/:8088) + decision_profile.py (:18182)"]
        Voice["Wyoming Whisper/Piper + stt_http (:10310) + ha_relay (:10320) + rebble_asr (:10330)"]
    end

    subgraph Compute["4-Node Inference Cluster"]
        PC4090["RTX 4090 Desktop (basalt_ada 0.11.0-ada.3 :8081 + status-server :8089)"]
        MacM5["Apple M5 Pro (Splash 1.8.1 :8095 + :8096 control, 15G cap, 1m profile)"]
        PC3080["RTX 3080 Worker (64GB RAM, Strata v0.2.37 :8080 + game-watch :8089)"]
        PS5["PlayStation 5 (PS5LM :8081 Gemma 4 E4B, decision_seqs=64)"]
    end

    HA --> Router
    HA --> Voice
    Watch --> GW
    Watch --> Voice
    Agents --> GW
    Hermes --> GW
    PWA --> GW

    Router --> PS5
    Router --> PC4090
    GW --> Router
    GW --> Voice
    GW --> PC4090
    GW --> MacM5
    GW --> PC3080
    GW --> PS5
```

| Node | Engine & Active Profiles | Role & Availability |
|---|---|---|
| **Linux / Steam Deck Control Plane** (always on) | `home-llm-gateway`, `home-llm-router`, `home-llm-decision`, `home-llm-ps5lm-watch`, Wyoming Whisper/Piper (**715 ms** E2E voice), `stt_http.py`, `ha_relay.py`, `rebble_asr_server.py`, `tsdproxy`, and `llm-monitor` PWA (`monitor/`) | Always-on API ingress, Tailscale publishing, voice stack, 4-node telemetry, and push alerts even when gaming PCs are off or busy |
| **RTX 4090 Desktop** (24 GB VRAM, 64 GB RAM, **CachyOS Linux**, +700 MHz VRAM OC, 450 W) | [`basalt_ada` 0.11.0-ada.3](docs/engines/basalt-ada.md) (`main` / `ada-home-0.11.0-ada.3`, `-mtune=native`, CUDA 13.5, `io_uring` + `O_DIRECT`, `qwen4exp;mistral5;deepseek41;museglimmer`, `model-cache-mib: 28672`) on `:8081` + `homellm-status.service` on `:8089` with Linux `idle-sleep`: (1) `home` (`CodeAgent-v3-IQ4NL-MTP`, 28.5 GiB pack with 10.73 GiB `IQ4_NL` PLE table + `ple-io: ram`, `22x 1M` elastic KV, `vram-reserve-mib: 512`, 4 GiB RAM + 50 GiB disk conversation cache, **307.8 tok/s** live solo) + `home-batch` (`32x 1M`, `int8`, `spec: 0`, `ple-io: ram`, **806 med / 870 peak decode, 311.4 E2E**, **765 t/s** on <4K prompts), (2) **Muse Glimmer 1.5 30B Heretic NVFP4** (`muse-glimmer-1.5` `8x 512K` / auto-1M via `muse-glimmer-1.5-1m`, DFlash-2 `spec: 16`, 4 GiB RAM + 50 GiB disk cache, vision + FFmpeg 9 video, **104.6/383.6 t/s** 1-slot / **219 t/s** 8-slot; `muse-glimmer-1.5-swarm` `22x 64K` `fp8` @ **291.9 t/s** agg), (3) **Mistral 5 Nano 95B-A7B Unbound MXFP4** (`mistral5-nano` `512K` fast default with `expert-profile` + `ram-reserve-mib: 1024` @ **220 t/s** conv / **1,064 t/s** struct on `ada.3`, auto-promoted >420K tokens to `mistral5-nano-1m` `1x 1M`, plus `mistral5-nano-vision` `256K`), and (4) explicit/overnight **DeepSeek-V4.1-Flash-1214 Abliterated EXL3 2.28bpw** (`deepseek-v4.1-flash`, `1M`, `spec: 6 + route-prior: 0.1 + route-tail-skip: 3 + prompt-replay` @ **58.1 t/s** weighted / **84.3 t/s** struct / **33.4-35.2 t/s** warm long-ctx, 0 loops across 147.7K tokens, `tariff_amendments` 4000/4000, gated `supports_tools: false` / `overnight_only: true`). Packs live on a cool Gen4 NVMe (`ext4`) | Primary coding, swarm, mid-tier dense 30B, frontier 95B escalation, and explicit overnight 763B node. Always-on Linux server with `idle-sleep` + `model-cache-mib` RAM parking |
| **RTX 3080 Worker** (10 GB VRAM, **64 GB RAM**, Windows `High performance`) | [`Strata v0.2.37`](docs/engines/strata.md) (`engines/strata-3080/` on Gen4 SN850X): 5-profile auto-swap covering `CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS` (`strata-q4-lite 0.1.89`: `1x 1M` default @ **200-236 t/s** with `STRATA_ADAPT_FETCH=2`, `1x 256K` @ **244-286 t/s**, `4x 32K` and `8x 16K` @ **167+ t/s** with `STRATA_BATCH_DF2=1`) plus on-demand **`mistral5-3080`** (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` + CPU Pixtral vision via `strata-nemochonk 0.1.88`, `1x 1M` elastic, **50.2-61.8 t/s**, zero SSD spill), `idle_unload_s: 600`, and `game-watch-3080.ps1` (`:8089/status`) | Parallel swarm worker, cross-family white-box auditor, long-context test board peer, cutoff summarizer, and 95B/35B 4090 gaming fallback |
| **Apple M5 Pro MacBook Pro** (20-core GPU, 24 GB unified RAM, macOS) | [`Splash 1.8.1`](docs/engines/splash.md): `CodeAgent-v3-GSQ-RCO` GGUF (abliterated Qwen4 35B-A3B `IQ3_XXS`, text-only) + DFlash2 with **`15G` cap**, `--kv-format nvfp4`, `--idle-release 10m`, `--offline`, and the `1m` profile (`1x 1M`) for every M5 name (`qwen4-m5-pro`, `-1m`, `-swarm`, `-micro`, `-512k`), with `512x2` (`2x 512K`) still selectable via `:8096` | Independent external backend behind `gateway.py`, plus automatic offline direct-local Splash fallback when away from home. Stays online while desktops game |
| **PlayStation 5** (16 GB unified RAM) | `PS5LM` (`llama.cpp` Jev): `Gemma 4 E4B QAT UD-Q4_K_XL` (`decision_seqs=64`, f16 KV, **143/143** HA voice eval at **341 ms** median, paired 60-prompt 3-field `gvs5h-auto` classifier: **60/60** trivial, **60/60** UI/visual, **59/60** hard coding at `P>=0.80` with 0 FN at **269.8 ms** median vs 353.0 ms concurrent legacy = **1.31x** faster) | Dedicated `/v1/decision` node for Home Assistant voice commands, `gvs5h-auto` smart routing, and `gvs5h-local` task/tooling triage |

### Core Services

| Piece | What it does | Port |
|---|---|---|
| **Model gateway** (`scripts/gateway.py` + `scripts/gvs5h_routing.py` + `scripts/chats.py` + `scripts/failing_checks.py` + `scripts/loop_guard.py` + `control-plane/cluster_catalog.json`) | Authenticated OpenAI endpoint backed by a single declarative capability catalog and shared routing engine: self-adapting `gvs5h-auto` (single-call PS5 `P>=0.80`, modality/tool aware, 420K/360K hysteresis promotion, >220K vision overflow), `gvs5h-daily`, `/v1/gvs5h/{presets,catalog,route,lease}` (409 lease conflict protection), `X-GVS5H-Served-Model` / `X-GVS5H-Served-Profile` headers, 5-profile `Strata3080Coordinator` (slot-capped + 45s dwell guard), `SplashM5Coordinator`, Desktop `:8089/status` polling, `/v1/audio/*` proxy, gaming hold queue, HA cache re-warm, and 4-node `/monitor/state` | 8090 (`tsdproxy` HTTPS 443) |
| **Router & decision profile** (`scripts/router.py`, `scripts/decision_profile.py`) | Owns public LLM/decision/Wyoming ports, routes `/v1/decision` to PS5 first (4090 fallback), applies tuned E4B voice profile and transcript normalizer, exposes `/stats`, and sends Wake-on-LAN | 8079 (control), 8082 (decision), 8088 (LLM), 18182 (decision profile) |
| **Monitoring PWA** (`monitor/`) | Dockerized live 4-node telemetry dashboard, SQLite usage history (alerts and the text of prompts, replies and errors are deleted after 7 days), responsive wide/foldable layout, and debounced Web Push alerts | 8080 (`tsdproxy` HTTPS 443) |
| **Big-model engines** (`basalt_ada`, Strata, Splash) | Serve Qwen4 35B-A3B (`22` unified slots up to 1M on 4090 with `IQ4_NL` PLE + `ple-io: ram`, `1x 1M` on M5 Pro, `1x 1M` / `1x 256K` / `4x 32K` / `8x 16K` on 3080), Muse Glimmer 1.5 30B (`8x 512K` / `1x 1M` / `22x 64K` on 4090), Mistral 5 Nano 95B (`1x 512K` fast / `1x 1M` auto-promoted / `1x 256K` vision on 4090, plus `1x 1M` Compact + CPU vision on 64GB 3080), and DeepSeek V4.1 Flash 1214 (`1x 1M` DSpark `spec: 6` overnight on 4090) | 8081 (4090), 8080 (3080), 8095/8096 (M5 Pro) |
| **VRAM & game supervisors** (`scripts/homellm.ps1`, `scripts/status-server.py`, `engines/strata-3080/game-watch-3080.ps1`) | Unload models immediately on game/stream start, guard against idle-unload/swap counter straddles, and serve `:8089/status` to the control plane | 8089 |
| **Voice & watch relays** (`scripts/stt_http.py`, `scripts/speech_api.py`, `scripts/ha_relay.py`, `scripts/rebble_asr_server.py`) | Wyoming Whisper/Piper on control plane, OpenAI `/v1/audio/*`, Wristotle Assist relay, and Rebble-ASR Speex dictation server for Pebble | 10300 (STT), 10200 (TTS), 10310 (HTTP audio), 10320 (HA relay, HTTPS 8443), 10330 (Rebble ASR, HTTPS 8447) |
| **GVS5H local orchestrator & skills** (`gvs5h-local/`, `skills/`) | Multi-machine solver (MCP + CLI + native T3 Code ACP), 31/27/7-arm context autoscaling, temporary worker directories with `run_python`, instant cancel/steering, PS5 `tooling_domain` and `tool_mode` routing, and 5 reusable agent skills | stdio (MCP / ACP) |

---

## Choose an Engine

Pick the big-model engine that matches your hardware and OS, then follow its dedicated guide. Full side-by-side numbers live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Hardware | RAM | Engine | Measured / Reported Speed | Max Context | OS | Kit Integration |
|---|---|---|---|---|---|---|
| **RTX 40 (sm_89), 24 GB** | 64 GB | [**basalt_ada**](docs/engines/basalt-ada.md) (our 4090 default, `v0.11.0-ada.3`) | **307.8 tok/s** Qwen4 `home` (`IQ4_NL` PLE + `ple-io: ram`, **806-870 tok/s** `home-batch` 32x `spec=0`), **104.6/383.6 tok/s** Muse Glimmer 1.5 (`219 t/s` @ 8 slots, `292 t/s` @ 22 slots), **220/1,064 tok/s** Mistral 5 Nano `512K` (`ada.3` + `expert-profile`), **58.1 weighted / 84.3 struct / 33.4-35.2 warm long-ctx tok/s** DeepSeek V4.1 Flash EXL3 2.28bpw (`spec=6, skip=3`, 0 loops) (*ours*, CachyOS RTX 4090 +700 MHz OC) | **1M** (`22x`/`32x` Qwen4, `1x` Mistral/Glimmer/DeepSeek), **512K** fast default (`8x` Glimmer, `1x` Mistral) | **CachyOS Linux** (primary), Windows | `basalt.service` / `strata.engine = "basalt"`, tested |
| **Apple Silicon (24 GB+ unified)** | 24 GB+ unified | [**Splash 1.8.1**](docs/engines/splash.md) (our M5 Pro node, Homebrew) | **103 to 109 tok/s** total at 1 to 4 streams on `512x2`, **116.7 tok/s** on `1m`, 260K-token prefill in 130 s (*ours*, M5 Pro 20-core) | **1M** x1 (`1m`, default) / **512K** x2 (`512x2`), `15G` cap, `nvfp4` KV | macOS 26+ (arm64) | External backend via `gateway.py` (`qwen4-m5-pro*`) + offline direct local fallback, tested |
| **RTX 3080 10 GB / multi-GPU** | **64 GB** (32 GB+ for Qwen4 only) | [**Strata v0.2.37**](docs/engines/strata.md) (our 3080 worker + prebuilt default) | 5-profile worker: `CodeAgent-v3` (`200-236 tok/s` `1x 1M`, `244-286 tok/s` `1x 256K`, `167+ tok/s` `8x 16K`) + `mistral5-3080` Compact (`50.2-61.8 tok/s`, `3,100 tok/s` pp, CPU vision, 0 SSD spill) (*ours*) | **1M** (`1x` Qwen4 or Mistral 5 Compact), **256K** (`1x`), **32K** (`4x`), **16K** (`8x`) | Windows, Linux, macOS | `engines/strata-3080/` + `strata.engine = "strata"`, tested |
| **RTX 50 / Blackwell (sm_120)** | ~64 GB+ for experts | [**Basalt**](docs/engines/basalt.md) (prebuilt or source) | IQ3_S 137-187 tok/s on RTX 5060 Ti / 5080 16 GB, ~375 on RTX 5090 (*their hardware*, Basalt community) | 262K | Windows, Linux | `strata.engine = "basalt"`, **untested** (no Blackwell card here) |
| **<= 12-16 GB VRAM or < 64 GB RAM** | 30 GB+ and ~137 GB free NVMe | [**Strata-HotRod**](docs/engines/hotrod.md) (3-tier VRAM/RAM/NVMe) | IQ3_S 50-70 tok/s short, 34-45 tok/s long (*their hardware*, RTX 3060 12 GB, 30 GB RAM) | 131K (262K fits) | **Linux only** | External backend via `gateway.py` (`hotrod`), **untested** |

- *Ours* means measured directly on this repo's RTX 4090, RTX 3080, M5 Pro, PS5, or Steam Deck hardware. *Theirs* means reported by the upstream project or community.
- None of the five big-model engines implements `/v1/decision`. Keep [Jev decisions on the PS5 or a `llama-server` worker](#jev-decisions-on-ps5-or-a-worker).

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
- **What happens to requests mid-game:** Home Assistant voice and decisions stay online on the Linux control plane and PS5 (`PS5LM`) through `router.py`. Through `gateway.py`, prompts up to ~900K tokens fall back to `qwen4-3080` on the RTX 3080 (`1x 1M`, or `qwen4-m5-pro` on the MacBook Pro), and larger requests for the 4090 wait cleanly in the hold queue (`whenDown: "hold"`). On a single-PC or two-PC Windows setup without a dedicated control plane, the worker's Whisper and decision server take over instead.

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

On a two-PC Windows setup (before moving routing and voice to the always-on Linux control plane below), the 4090 desktop runs as the **orchestrator** with `scripts/router.py` (`HomeRouter` task) owning the public ports (LLM `8080`, Jev decisions `8082`, Whisper `10300`, Piper `10200`). Its own local services move to `cluster.localPorts` (`127.0.0.1:8081`, `10301`, `10201`). Clients keep talking to the orchestrator and never notice backend transitions.

- **Routing rules:** while a game or stream runs on the 4090 (or during a local model swap plus a 30 s grace window), traffic shifts to a healthy worker. Kinds in `cluster.preferWorkers` (for example `["decision", "stt", "tts"]`) always route to the worker first so the 4090 keeps 100% of its VRAM for Basalt. If no backend is ready yet, new connections wait up to `cluster.waitForBackendSec` (30 s) rather than failing immediately.
- **Router concurrency and cancellation hardening:** `router.py` enables `TCP_NODELAY` on both client and backend sockets, listens with `backlog=256`, and relays bidirectional streams with `asyncio.wait(..., return_when=asyncio.FIRST_COMPLETED)` so the peer task cancels and both sockets close immediately when either side disconnects.
- **Worker lifecycle and Wake-on-LAN:** workers poll `GET http://<orchestrator>:8079/assignment`, load models when asked (immediately on game start or after 15 s of local downtime), and release after 60 s of idle healthy orchestrator operation. If a worker with a configured `mac` has not polled for 20 s while needed, the router sends Wake-on-LAN packets every minute (up to 5 retries).
- **Measured handoff:** 103 requests across a stream start, stream end, and Gemma swap produced 0 failures (the single request landing right at stream start waited 14 s while the worker spun up).

**Setup:**

1. **Orchestrator:** set `cluster.role` to `"orchestrator"` and add your worker under `cluster.workers` (`name`, `host`, optional `mac`). Re-run `install.ps1`.
2. **Worker:** copy `config.worker.example.json` to `config.json` (set `cluster.role: "worker"`, `cluster.name`, `cluster.orchestrator: "http://<orchestrator-ip>:8079"`, and tiers sized for its VRAM), plus `scripts\`, `llama.cpp\build\bin\` (built for the worker's `cudaArch`, e.g. `86` for RTX 30-series), `models\`, and `requirements-stt.txt`.
3. Run `scripts\install-worker.ps1` as Administrator on the worker. Check state anytime with `.\status.ps1` or `GET http://<orchestrator>:8079/status`.

### Always-On Linux Control Plane (`control-plane/` and `monitor/`)

Moving `gateway.py`, `router.py`, `decision_profile.py`, Wyoming Whisper/Piper (**715 ms** E2E voice), `stt_http.py`, `ha_relay.py`, `rebble_asr_server.py`, `tsdproxy`, and `llm-monitor` onto a low-power always-on Linux box (such as a docked Steam Deck) decouples home voice, API ingress, and monitoring from both gaming PCs:

- **Systemd user units (`control-plane/systemd/*.service`):** run `home-llm-decision`, `home-llm-router`, `home-llm-gateway`, `home-llm-stt-http`, `home-llm-ha-relay`, `home-llm-rebble-asr`, and `home-llm-ps5lm-watch` with automatic restart.
- **Tailscale ingress (`control-plane/tsdproxy/*.example.yaml`):** publishes `https://llm-api.your-tailnet.ts.net` (`443` -> gateway + `/v1/audio/*`, `8443` -> `ha_relay.py`, `8447` -> `rebble_asr_server.py`) and `https://llm.your-tailnet.ts.net` (`443` -> `llm-monitor` PWA), tailnet-only with no public Funnel.
- **Thin RTX 4090 GPU node:** the desktop runs only `homellm.ps1` (polling `cluster.routerStatusUrl` on the control plane), `basalt_ada` on `:8081`, and `scripts/status-server.py` on `:8089/status`. `gateway.py` polls `:8089/status` every 2 s and mirrors it atomically to `state/desktop-status.json`.
- **Live telemetry & Web Push PWA (`monitor/`):** Dockerized dashboard polling `/monitor/state` for all 4 inference nodes (RTX 4090, M5 Pro, RTX 3080, PS5), recording SQLite usage/throughput history, adapting to foldable and wide screens, and sending debounced Web Push alerts when nodes go offline, overheat, or spike errors.

### Jev Decisions on PS5 or a Worker

Home Assistant voice decisions run on a dedicated PlayStation 5 running **`PS5LM`** (`Gemma 4 E4B QAT UD-Q4_K_XL`, 4K context, f16 KV, `decision_seqs=64`), freeing the RTX 3080 to serve Strata Qwen4. `scripts/decision_profile.py` (using `scripts/normalize.py` and `scripts/specialize_payload.py`) wraps the decision backend on `127.0.0.1:18182`, applies the tuned 9-field Home LLM Assist prompt profile and transcript normalizer, and exposes `/stats` telemetry for `monitor/`.

**Measured live accuracy:**
- **PS5 (`PS5LM`, `decision_seqs=64`):** **143/143** HA voice eval pass at **341 ms** median with **0 fallback actions**.
- **RTX 3080 (`llama.cpp` Jev, `decision_seqs=24`):** **143/143** live through the router at **144 ms median / 167 ms p95** with **0 fallback actions** (up from 122/143 bare). See [docs/BENCHMARKS.md#live-decision-route](docs/BENCHMARKS.md#live-decision-route).

**PS5LM auto-restart (`control-plane/ps5lm-watch/`):** PS5LM can crash (for example after a burst of cancelled decision requests), and without a decision worker the 4090 supervisor won't run Basalt. `home-llm-ps5lm-watch` on the control plane checks `PS5LM_HOST:8081/health` every 20 s and relaunches PS5LM through the PS5's Payload Manager (`GET :8084/loadpayload:/data/pldmgr/payloads/launch-PPSA99575.elf`, healthy about 60 s later). PS5LM runs as the PS5's foreground app (`eboot.bin`), so:

- **Crashed (no `eboot.bin`):** relaunch after 3 failed checks (about 1 min).
- **Hung (`eboot.bin` alive, API dead):** kill it with Payload Manager's `/process_kill` and relaunch after 6 failed checks (about 2 to 3 min), so a busy PS5LM isn't killed.
- **PS5 off or in rest mode (`:8084` unreachable):** do nothing. Payload Manager's autoload starts PS5LM at boot.
- **At most 3 launches an hour**, then it backs off. The monitor's `PS5LM Offline` push alert still fires.

Before gaming on the PS5, pause it so the game isn't killed: `ps5lm-watch pause 3` (hours, max 24), `ps5lm-watch resume`, `ps5lm-watch status`, or ask a GVS5H ACP session ("pause the PS5LM watcher for 3 hours"), which calls its `ps5lm_watch` tool (set `GVS5H_PS5LM_WATCH_SSH=user@<control-plane-ip>` when the bridge runs elsewhere). Any app seen running while paused with PS5LM down counts as the game and is never killed, even after the pause ends. PS5LM relaunches once it exits.

### RTX 4090 Big-Model Tier (`basalt_ada 0.11.0-ada.1`)

On the RTX 4090 desktop (24 GB VRAM, 64 GB RAM), the top external tier (`strata.engine = "basalt"`) launches `armandodollia/basalt_ada` `v0.11.0-ada.1` (`main` / `ada-home-0.11.0-ada.1`, built with `-DBASALT_HOST_TUNE=native`, rebased on `KurrynDev13/Basalt-Ada` `v0.11.0-ada.1` + `host_pin_one_card()` + home patches) using [`basalt/basalt_home.example.json`](basalt/basalt_home.example.json):

- **One entry for every Qwen4 name (`home` + `home-batch`):** `CodeAgent-v3-BF16-MTP.basalt` (Private-AI-US Qwen4 35B-A3B CodeAgent-v3, abliterated) with `home` (`max-running: 22`, `vram-reserve-mib: 512`, up to **1M** context per slot, `int8` KV, `spec=8` MTP, `idle-sleep: 300`, leaving **32.2 GiB** free OS RAM, **249 tok/s** solo and **760 med / 810 peak** decode on 14.3K clusters) plus `home-batch` / `qwen4-35b-a3b-batch` (`max-running: 32`, `int8`, `spec=0`, `vram-reserve-mib: 512`, **806 med / 870 peak decode, 311.4 E2E** on 14.3K clusters, **765 tok/s** on <4K prompts).
- **On-demand Frontier 95B MoE (`mistral5-nano` + `-1m` + `-vision`):** `Mistral-5-Nano-95B-A7B-Unbound-MXFP4.basalt` (`nokeepai/Mistral-5-Nano-95B-A7B-Unbound-Basalt`, 55.15 GiB) replaces Swift 1.5 125B completely. `mistral5-nano` runs **512K fast default** (`max-running: 1`, `fp8` KV, vision off, `ram-reserve-mib: 3072`, `idle-sleep: 180`), hitting **157.4-159.3 t/s** sustained on CachyOS +700 MHz OC (**75/76 = 98.7%** solo on Suite 4 Hardcore in **44.2 min** with 0 loops and 0 retries; prior OpenUncensored **76/76** in 55.3 min and **80/80 = 100%** on Suite 6 Frontier Extreme matching Opus 5.5 high and Sonnet 5.5 high). Prompts >420K tokens auto-promote to `mistral5-nano-1m` (`1M`) with 360K hysteresis; image prompts <=220K tokens auto-promote to `mistral5-nano-vision` (`256K`, `vision: "dynamic"`) while >220K image prompts overflow to `muse-glimmer-1.5` (`512K` vision).
- **On-demand Muse Glimmer 1.5 30B (`muse-glimmer-1.5`, `-1m`, `-swarm`):** `Muse-Glimmer-1.5-30B-Heretic-NVFP4.basalt` (`L3Digital`, 17.98 GiB, fits 100% in 24 GB VRAM, 3.0 s cold load) runs `8x 512K` (`nvfp4` KV, DFlash-2 `spec: 16`, images + FFmpeg 9 video, **104.6 t/s conv / 383.6 t/s struct** 1-slot, **219 t/s** 8-slot, auto-promoted >420K tokens to `muse-glimmer-1.5-1m` `1x 1M`) plus `muse-glimmer-1.5-swarm` (`22x 64K`, `fp8` KV, `spec: 0`, **291.9 t/s** agg).
- **On-demand explicit overnight DeepSeek V4.1 Flash 1214 (`deepseek-v4.1-flash`):** [Dynamic vision](docs/BENCHMARKS.md#deepseek-dynamic-vision) accepts images in the same 1M profile. The pack must include `vision/mmproj`. `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` on cool Gen4 NVMe runs `1M` context, `max-running: 1`, `fp8` KV, `spec: 3`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, `script-filter: "auto"`, `idle-sleep: 180` (**33.4-35.2 t/s** warm, 0 loops across 147.7K generated tokens, `tariff_amendments` **4000/4000** in 33.4m; +50% faster than `skip=5` with no token bloat, while retiring `route-tail-skip: 2` which caused loops and ~2x token bloat; [full sweep](docs/BENCHMARKS.md#deepseek-v41-flash-on-basalt-0110-ada1-long-context-routing-and-anti-loop-sweep-december-24-2026)). Gated as `auto_selectable: false`, `supports_tools: false`, `overnight_only: true` in `cluster_catalog.json` because wall-clock time is slower than `nano-solo`.
- **Keep the packs on a cool NVMe drive.** Basalt reads n-gram rows from the pack on every decode step. A drive that thermal-throttles next to the 4090 drops decode from ~170 to 30-60 tok/s per stream until a reload. See [pack placement](docs/engines/basalt-ada.md#pack-placement-ssd-temperature) and the [benchmarks](docs/BENCHMARKS.md#codeagent-v3-on-basalt-073-december-2026).

### RTX 3080 5-Profile Worker (`Strata v0.2.37`, 64 GB RAM) and Apple M5 Pro (`Splash 1.8.1`)

- **RTX 3080 Worker ([docs/engines/strata.md](docs/engines/strata.md)):** runs **Strata `v0.2.37`** (`engines/strata-3080/` on Gen4 SN850X, 64 GB RAM, Windows `High performance`) serving `CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS` (`strata-q4-lite 0.1.89`: `1x 1M` default `qwen4-3080` @ **200-236 t/s** with `STRATA_ADAPT_FETCH=2`, `1x 256K` `qwen4-3080-256k` @ **244-286 t/s**, `4x 32K` `qwen4-3080-swarm` and `8x 16K` `qwen4-3080-micro` @ **167+ t/s** with `STRATA_BATCH_DF2=1`) plus on-demand **`mistral5-3080`** (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` + CPU Pixtral vision via `strata-nemochonk 0.1.88`, `1x 1M` elastic, **50.2-61.8 t/s**, zero SSD spill), with `idle_unload_s: 600` and `game-watch-3080.ps1` auto-offloading on game launch.
- **Apple M5 Pro MacBook Pro ([docs/engines/splash.md](docs/engines/splash.md)):** runs **Splash `1.8.1`** (`Private-AI-US/Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO-GGUF`, `15G` cap, `--kv-format nvfp4`, `--idle-release 10m`, `--offline`) on the `1m` profile (1 lane x 1M, 116.7 tok/s) for every M5 name, so batch arms never trigger a swap. `clients/splash-m5-control.example.py` (`:8096`) can still switch to `512x2` (2 lanes x 512K, `--expert-memory 6656M`), but it adds nothing: 103 to 109 tok/s total at 1 to 4 streams, a second request waits 14 to 34 s for a Splash memory claim, and more lanes were slower (4 lanes 82 tok/s, 5 lanes 46). Only ~38% of the experts fit in the 24 GB, so extra lanes compete for SSD reads instead of batching.
- **Remote Linux low-VRAM box ([docs/engines/hotrod.md](docs/engines/hotrod.md)):** runs **Strata-HotRod** on Linux behind `gateway.py`.

### Single-GPU 27B Fallback (Without 64 GB RAM)

If your 24 GB card does not have 64 GB of system RAM for a big MoE tier, you can still run a dense 27B coding model (`Swift 1.5 Qwen3.8 27B Q4_K_M`) at 96K context in a `remoteStt: true` tier while the worker handles Whisper and Piper (~21.7 GB VRAM total, leaving ~2.8 GB headroom). Keep `enable_thinking: false` as the server default and pass `"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "medium"}` per agent request.

---

## 6. Model Gateway

[`scripts/gateway.py`](scripts/gateway.py) serves an OpenAI-compatible API on `0.0.0.0:8090` by default. It reads `config.json` beside the script. For the Linux control plane, copy [gateway.example.json](control-plane/gateway.example.json) there and edit the backend URLs. When updating a deployed gateway, copy `gateway.py`, `gvs5h_routing.py`, `loop_guard.py`, `chats.py` and `failing_checks.py` together.

### Use your own machines

`gvs5h-router setup` gets a gateway running on your own hardware ([quick start](gvs5h-router/README.md#quick-start-on-one-machine)). It finds your model server, gets a first answer through the gateway, then writes the settings and key. It sets `"only_added_machines": true`, so the gateway looks for local model servers and checks machines you add with `gvs5h-router nodes add`. It lists chat models as `model@machine` at `GET /v1/models` and builds solver presets from them. Ask for `auto` to favor a stronger model or `auto-fast` to favor a smaller one. Use the full ID to pick a specific machine.

To [add machines to the home cluster](gvs5h-router/README.md#if-the-gateway-already-serves-its-own-models), leave `only_added_machines` at its default of `false`. Ask for added models by name. The home aliases below still use the home catalog.

### Which model a chat gets

`gvs5h-auto` picks a model for the first message and keeps the chat on it for up to 30 minutes between messages, so the model doesn't have to read the chat again.

- The gateway knows a chat by the ID its client sends (such as `x-session-id`), or by the messages in the chat if it sends none. Hermes needs no setting for this.
- A short reply (up to 60 characters, such as "yes, go on") counts as at least as hard as the job it belongs to.
- A chat moves to a stronger model when a new message is judged as hard coding, or when the same command has failed three times in the job without passing in between. It moves only if a stronger model is free and DeepSeek would not have to be unloaded for it. It never moves to DeepSeek by itself.
- A chat leaves its model when that model can't take the request, for example because its PC is off or the chat no longer fits. A chat that was sent to another PC can come back once the 4090 is idle.

`gvs5h-daily` keeps its model the same way but never moves up.

### Repeating answers and thinking

The [loop guard](scripts/loop_guard.py) is on by default. It stops exact repetition after at least 2,000 characters of thinking or 16,000 characters of answer text. The gateway can retry once at a temperature of at least 0.9. Once a client has received answer text in a stream, the gateway ends a loop with `finish_reason: "length"`. It skips solver calls, multiple choices, `logprobs` and non-streaming requests with tools. Set `"loop_guard": false` to turn off both gateway checks.

The optional judge also catches thinking that repeats the same points in different words. It needs two positive results at least 3,000 characters apart. Leave `loop_judge` unset or `null` to enable it only when a local loop model loads. Set it to `false` to disable judging or `true` to allow the decision server at `decision_url` to judge when there's no local model. A busy PS5 can delay voice commands.

### Small decision models

Set `small_models` to the parent folder of either or both models. The gateway runs them on its CPU. The task model is [on Hugging Face](https://huggingface.co/mandododo/gvs5h-task-classifier), the loop model isn't published. See [how to download it or use your own](gvs5h-router/README.md#optional-decision-models).

- `loops/` checks thinking every 6,000 characters, with a follow-up after 3,000 more if it suspects a loop. It needs no extra packages.
- `tasks/` answers supported questions about prompts, such as whether a request is trivial. It takes over if the decision server is unreachable, returns a 5xx error or hasn't answered in two seconds. With `only_added_machines`, supported decision requests go straight to the local model.

### Current Gateway Model Aliases

| Gateway Model ID | Target Machine & Backend | Context | Notes |
|---|---|---|---|
| **`gvs5h-auto`** | **PS5 smart cluster router** -> 4090 / M5 Pro / 3080 | 1,048,576 | Virtual default alias (used by Hermes and OpenCode). Classifies prompts via PS5 `/v1/decision`, sets reasoning effort by task ([below](#reasoning-effort-by-task)), escalates hard coding/reasoning (`needs_apex=true`) to **Mistral 5 Nano 95B** (`mistral5-nano` 1M at `max` effort, or `mistral5-nano-vision` when an image is attached), reuses warm 4090 models without swapping for everyday work, and overflows/offloads cleanly to M5 Pro or 3080 when the 4090 is busy or gaming |
| **`gvs5h-daily`** | **Zero-95B-swap cluster router** -> 4090 / M5 Pro / 3080 | 1,048,576 | PC-friendly daily endpoint. Skips PS5 classification (always `high` effort), never swaps the 4090 into 95B Mistral 5 Nano (keeping `CodeAgent-v3` with 32.2 GiB free OS RAM and 22 slots), and overflows/offloads to M5 Pro or 3080 |
| `qwen4-35b-a3b` | RTX 4090 (`basalt_ada` -> `home`) | 1,048,576 | CodeAgent-v3, 22 slots (`vram-reserve-mib: 512`), **249 t/s** solo. Falls back to `qwen4-3080` up to ~900K tokens while gaming, holds larger requests |
| `qwen4-35b-a3b-batch` | RTX 4090 (`basalt_ada` -> `home-batch`) | 1,048,576 | CodeAgent-v3 bulk batch alias, **32 slots** (`int8`, `spec: 0`, `vram-reserve-mib: 512`, **806-870 t/s** decode, **311.4 E2E**, **765 t/s** <4K) |
| `qwen4-35b-a3b-swarm` | RTX 4090 (`basalt_ada` -> `home`) | 262,144 | Same `home` entry, advertised at 256K for multi-agent swarms |
| `qwen4-35b-a3b-swarm-32k` | RTX 4090 (`basalt_ada` -> `home`) | 32,768 | Same `home` entry, advertised at 32K for the 31-arm and 27-arm GVS5H batch pools |
| `qwen4-35b-a3b-micro` | RTX 4090 (`basalt_ada` -> `home`) | 16,384 | Same `home` entry, advertised at 16K for compact batches |
| `qwen4-m5-pro-1m` / `qwen4-m5-pro` (+ `-512k`, `-swarm`, `-micro`) | Apple M5 Pro (`Splash 1.8.1`, `:8096` coordinator) | 1,048,576 | `1m` (1 lane) for every name. `512x2` (2 lanes x 512K) only by hand. `SplashM5Coordinator` drains in-flight calls before switching between them. Text only (the CodeAgent-v3 pack has no vision projector). |
| `qwen4-3080` / `-256k` / `-swarm` / `-micro` | RTX 3080 (`Strata v0.2.37`, SSH coordinator) | 1,048,576 / 262,144 / 32,768 / 16,384 | `1x 1M` default (**200-236 t/s**, `STRATA_ADAPT_FETCH=2`), `1x 256K` (**244-286 t/s**), `4x 32K`, and `8x 16K` (**167+ t/s**) auto-swapped via `Strata3080Coordinator` with 45s dwell guard and game-watch protection |
| `mistral5-3080` | RTX 3080 64 GB (`Strata v0.2.37` `nemochonk`) | 1,048,576 | On-demand 95B frontier offload & cross-family white-box auditor (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` + CPU Pixtral vision, **50.2-61.8 t/s**, 35.4 s load, zero SSD spill) |
| `muse-glimmer-1.5` / `-1m` / `-swarm` | RTX 4090 (`basalt_ada`) | 524,288 (auto-1M) / 1,048,576 / 65,536 | **Muse Glimmer 1.5 30B Heretic NVFP4**: `8x 512K` (`nvfp4`, DFlash-2 `spec: 16`, vision+video, **104.6/383.6 t/s** 1-slot, **219 t/s** 8-slot, auto-promoted >420K tokens to `-1m` `1x 1M`) + `-swarm` (`22x 64K` `fp8`, **291.9 t/s** agg) |
| `mistral5-nano` / `mistral5-nano-1m` | RTX 4090 (`basalt_ada`) | 524,288 (auto-1M) / 1,048,576 | Auto-escalated frontier **Mistral 5 Nano 95B-A7B Unbound MXFP4** (1-slot, `fp8` KV, `512K` fast default @ **157-159 t/s** warm, 75/76 Suite 4, auto-promoted >420K tokens to `mistral5-nano-1m`; images auto-promote to `mistral5-nano-vision`) |
| `mistral5-nano-vision` | RTX 4090 (`basalt_ada`) | 262,144 | On-demand Pixtral vision alias (`vision: "dynamic"`, dedicated conv-cache) auto-selected by `gateway.py` whenever a `mistral5-nano` request includes an image |
| `deepseek-v4.1-flash` | RTX 4090 (`basalt_ada`) | 1,048,576 | Explicit overnight **DeepSeek V4.1 Flash 1214 Abliterated EXL3 2.28bpw** (1-slot, `fp8` KV, DSpark `spec: 3`, `route-prior: 0.1`, `route-tail-skip: 3`, **33.4-35.2 t/s** warm, 0 loops across 147.7K tokens). Excluded from `gvs5h-auto` / `gvs5h-daily` warm-reuse, unclamped reasoning effort |
| `qwen4-cleanup` | RTX 4090 (`basalt_ada` -> `home`) | 1,048,576 | Keyboard dictation cleanup (`effort: "low"`, `minMaxTokens: 512`, 14/16 pass at 341 ms median) |
| `jev-decision` | PS5 (`PS5LM` via `router.py` -> `/v1/decision`) | 4,096 | Fixed-choice Jev calls (`options: a \| b`, `[a\|b]`, bullets, or yes/no), GVS5H routing + live ACP progress watchdog, and automatic HA cache re-warm |

### Reasoning effort by task

On the home cluster, `gvs5h-auto` asks the decision model whether the prompt is trivial, involves a difficult coding task or asks for visual work. The default confidence threshold for `hard_coding` is 0.80 (`ps5_swap_confidence_min`). The gateway takes the normal and hard-task effort levels from the [catalog](control-plane/cluster_catalog.json). A client that asks for `none`, `off`, `minimal`, `low` or `medium` keeps it (mapped through the target model's catalog `effort_map` and `supported_efforts`) on both normal and hard tasks, and unclamped models honor any explicit effort. `gvs5h-daily` skips classification.

On Basalt 0.7.3, `xhigh` scored 87/108 on the coding bench against 80/108 for `high` ([benchmarks](docs/BENCHMARKS.md#codeagent-v3-on-basalt-073-december-2026)). Tests: `tests/test_gateway_effort.py`.

### Hardening and Operational Features

- The gateway closes active generation requests when clients disconnect. It gives outstanding decision calls up to 30 seconds more to finish because interrupting a call can crash PS5LM.
- **Drain-then-swap coordinators (`Strata3080Coordinator`, `SplashM5Coordinator`):** concurrent calls on the active profile never serialize. A request for another profile drains in-flight calls to zero before running a single swap (`switch-strata-3080.ps1` over SSH for 3080, `POST :8096/switch` for M5 Pro).
- **Gaming hold queue (`HOLD_MAX_HOURS` = 4 h):** while the 4090 is gaming, prompts up to `STRATA_3080_PROMPT_BUDGET` (~900K tokens) offload to `qwen4-3080` if available. Larger requests stay open with keepalives every 15 s until Basalt returns without loading anything on the gaming GPU.
- **Per-machine API keys & `/v1/audio/*` passthrough:** every LLM/decision/monitor call requires `Authorization: Bearer <key>` (`secrets/gateway-key.txt` + `secrets/keys/<label>.txt`, re-read per request). `/v1/audio/*` proxies directly to local `stt_http.py` (`127.0.0.1:10310`) for watch dictation.
- **4-node `/monitor/state` & HA cache re-warm:** aggregates live telemetry across RTX 4090, M5 Pro, RTX 3080, and PS5 for `monitor/`, and re-warms Home Assistant's live `/v1/decision` prefix after non-HA decision calls.
- **Probe grace:** node probes time out after 4 s, and a node whose probes fail right after a good poll keeps its last good state for 30 s (120 s for Basalt while the supervisor still has it as the active tier) with `stale: true`, so one slow reply from a busy node doesn't mark it offline or strip it from the GVS5H pools. Gaming and VRAM-blocked states still show immediately.

---

## 7. `gvs5h-local` Auto Orchestrator and Skills

[The solver](gvs5h-local/README.md) writes code and runs your verification command. It can retry with the output from a failed check.

> **Before you run the solver**
>
> The CLI, MCP server and T3 Code ACP bridge can run model-written code on the machine running the solver, even if the model is remote. There's no container or OS sandbox. Temporary worker folders and command timeouts don't stop code from accessing files or environment variables available to your account. Use a VM, a container or a separate user without access to your personal files or credentials.

From the repo root, install with `pip install -e ./gvs5h-local` in a Python 3.11 or newer virtual environment. [Connect it to the gateway](gvs5h-local/README.md#connect-to-the-gateway) and check `gvs5h-presets` before running a task.

- `gvs5h-solve` runs one task. `gvs5h-batch` runs independent tasks from JSON or JSONL and prints results only after the whole batch finishes. Use `--checkpoint progress.jsonl` to track completed tasks and resume.
- `gvs5h-mcp` provides `gvs5h_presets`, `gvs5h_solve` and `gvs5h_batch`. [T3 Code](clients/t3-code-gvs5h.example.json) can use `gvs5h-acp` for chat and workspace tools.

With only added machines, the solver uses the gateway's catalog. `auto` selects `solo` for one task and `batch` for many. If another eligible server is available, select `team` to have peers write tests. The solver [checks its own runs for loops](gvs5h-local/README.md#loop-judge). Set `GVS5H_LOOP_JUDGE=1` or `0` to override the top-level `loop_judge` setting in the returned presets.

### Home cluster features

- **Context autoscaling (41 / 31 / 27 / 7 arms):** in `auto` mode, `gvs5h_batch` inspects prompt + `context_files` sizes and picks **`cascade-batch-32`** (41 arms: `32x 4090 home-batch spec=0 + 1x M5 Pro + 8x 3080 16K` at `minimal` effort with no gate, for verified bulk waves with tools off), **`cascade-fast-22`** (31 arms: `22x 4090 32K + 1x M5 Pro + 8x 3080 16K` at `minimal` effort with no gate, for zero-swap verified batches with tools off and `<= 20K` chars), **`cascade-32`** (same pool at `medium` with the PS5 gate, for unverified compact batches), **`cascade-28-32k`** (27 arms: `22x 4090 32K + 1x M5 Pro + 4x 3080 32K`, `<= 56K` chars or tools on), or **`cascade-8`** (`6x 4090 256K + 1x M5 Pro`, `> 56K` chars). The M5 Pro is capped at 1 lane (`m5_max_lanes: 1`, gated by Splash's own memory governor instead of macOS free %) and slow nodes escalate their wave tail to the 4090. Slot counts come from the [4090 slot count sweep](docs/BENCHMARKS.md#4090-slot-count-sweep), automatically stripping any gaming GPU.
- **Auto Frontier 95B Mistral 5 Nano escalation & shared SwarmBoard:** in `auto` mode, hard coding/reasoning tasks flagged by PS5 (`needs_apex=true`) swap the RTX 4090 to **Mistral 5 Nano 95B-A7B** (`mistral5-nano`, 1M ctx, `xhigh`/`max`): **`nano-solo`** (verified **76/76 = 100%** solo on Suite 4 Hardcore, auto-escalates to **`gvs5h-nano-swarm32k`** on verify failure), **`gvs5h-nano-swarm32k`** (`1x mistral5-nano` manager + `4x 3080 32K` + `1x M5 Pro` test board, **80/80 = 100%** on Suite 6 Frontier Extreme matching Opus 5.5 high and Sonnet 5.5 high), **`gvs5h-nano-board`** (`1x mistral5-nano` lead + `M5 Pro` + `3080-256k` for >120K-char prompts), and **`gvs5h-nano-audit`** (1-slot sequential white-box Mistral 5 Nano adversarial auditor). Full unified swarm & cluster report and shareable chart live in [`docs/SWARM_BENCHMARKS.md`](docs/SWARM_BENCHMARKS.md) (runnable SwarmBoard suites in [`eval/swarm_board/README.md`](eval/swarm_board/README.md)).
- The home gateway serves shared presets at `/v1/gvs5h/presets`. If it's unavailable, the solver tries cached presets and then local ones. With a local Splash key, it can [use Splash directly](gvs5h-local/README.md#direct-local-splash).
- **`daily` mode:** Hermes-safe daily driver (`daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`) that never swaps the 4090 off `home` and caps itself to at most 1 of the 2 `home` slots so Hermes always keeps a free slot while parallel exploration/testing runs on M5 Pro and 3080.
- **`gvs5h-overnight` mode (DeepSeek V4.1 Flash 1214 + max-context helpers):** explicit overnight deep-work mode pairing `deepseek-v4.1-flash` (RTX 4090, 1M ctx, 2-rd `xhigh` manager/worker + sequential `high` white-box auditor) with full max-context Qwen4 helper subagents on the other machines (`qwen4-m5-pro` 1M on Apple M5 Pro and `qwen4-3080-256k` 256K on RTX 3080) for `swarm_explore`, parallel test boards, cutoff summaries, and session compaction, plus PS5 `jev-decision` (4K) triage/watchdog. Every machine stays locked to its maximum context window with zero profile swaps on the 3080 or M5 Pro.
- Tool workers edit temporary workspace copies. The `run_python` tool provides a `ws` helper for file operations and shell commands. Disabling `ws.write` and `ws.edit` for scouts still leaves Python and shell access.
- **PS5 `tool_mode` auto-routing:** `GVS5H_WORKER_TOOLS=auto` (default) picks `none` (single-shot, which unlocks 31-arm `cascade-fast-22` / `cascade-32` on compact batches), `python` (`run_python`, used uniformly across all 3 Qwen4 nodes: 4090, 3080, and M5 Pro Splash `CodeAgent-v3`), or `standard` (`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`). Set `0`, `standard`, or `python` to force a mode.
- **Instant steering and cancel (<500 ms):** cancels active solves, races, and verification subprocesses and force-closes upstream gateway sockets so GPU slots free immediately.
- **PS5 `tooling_domain` discovery:** the same PS5 `/v1/decision` pass per task or batch has workers reuse native host libraries and repo helper scripts instead of hand-rolling standard primitives.
- **PS5 `jev-decision` progress watchdog & stagnation guard:** `gvs5h-acp` keeps unlimited rounds for genuine multi-step work (`GVS5H_ACP_MAX_ROUNDS=0`) while tracking call/output novelty, duplicate calls, explore counts, and error streaks. On stagnation signals or periodically from round 8 onward (every 6 rounds), it asks PS5 `jev-decision` (`~0.2s` strict enum: `continue`, `nudge_synthesize`, or `force_wrap`, with offline heuristic fallback) whether the loop is advancing or spinning.
- **Basalt KV prefix caching, context-scaled compaction, and Splash lane gating:** `gvs5h-acp` scales compaction to model context (`140K` for 1M models, `96K` for 256K, `46K` cap for smaller models, tail shrunk `<= 55%` of trigger), keeps system prompts and turn-1 `<t3_code_instructions>` prefix-stable across multi-turn chats, keeps `x-llm-flow-id` constant across rounds and unique per parallel solver arm (moving per-round IDs to `x-client-request-id`), and gates `swarm_explore` with a dynamic slot queue + `m5_max_lanes` semaphore so M5 Pro never queues two scouts at once.
- **Compact LLM tool wire format:** tool results passed into model context across `gvs5h-acp`, `swarm_explore`, and `worker_agent` use a 1-line `k=v` header plus raw unescaped body instead of escaped JSON, shrinking `cluster_status` by ~98% (`6.2 KB -> ~120 B`) and `swarm_explore` by `28%` while keeping full `rawOutput` dicts for T3 Code UI.

### Swarm & Cluster Benchmarks

![December 2026 Cluster Benchmarks (CachyOS 4090 Basalt 0.11.0-ada.3 + 64GB 3080 + M5 Pro + PS5)](docs/assets/gvs5h-dec2026-cluster-benchmarks.png)

![Basalt-Ada v0.11.0-ada.3 Tuning Rundown: Spec Sweep, GCC PGO ABBA, IQ4_NL PLE Repack & Model Parking](docs/assets/basalt-ada-0110-ada3-tuning-benchmarks.png)

![GVS5H 4-Machine Local Cluster Complete Benchmark Report](docs/assets/gvs5h-complete-cluster-benchmarks.png)

![DeepSeek V4.1 Flash on Basalt v0.11.0-ada.1..ada.3 Long-Context Routing, Anti-Loop & Spec Sweep](docs/assets/deepseek-v41-basalt-011-routing-benchmarks.png)

Full breakdown across all 8 benchmark campaigns (SwarmBoard Suites 1 to 5, multi-GPU slot sweeps, `run_python` tool benchmarks, multi-tier cascades, and live firmware waves) is in [`docs/SWARM_BENCHMARKS.md`](docs/SWARM_BENCHMARKS.md). Detailed 5-suite SwarmBoard chart and runnable harnesses live in [`eval/swarm_board/README.md`](eval/swarm_board/README.md).

### Worker tool-mode benchmarks

Full results and method are in [docs/benchmarks-programmatic-tools.md](docs/benchmarks-programmatic-tools.md). The table compares `run_python` with the 6-tool `standard` loop (negative percentages are savings).

| Workload | RTX 4090 | RTX 3080 | M5 Pro |
|---|---|---|---|
| 5 workspace tasks, prompt tokens / time | -45.5% / -22% | -31.1% / -7.6% | -30.0% ptok / -17.8% ctok (`ShortThink-CodeAgent`, stock baseline was +6% / +151%) |
| 22-service fan-out with hashing | 3/3 vs 0/3, 48x faster | 3/3 vs 0/3, 44x faster | 3/3 vs 0/3, 7.2x faster |
| 22-service blast radius, prompt tokens / speed | 12.8x less / 2.1x faster | 12.8x less / 3.1x faster | 5.9x less / 1.5x faster |

For self-contained prompts, `none` used 8x to 12.5x fewer prompt tokens than either tool mode.

### Included Agent Skills (`skills/`)

The [agent skills](skills/) include examples for the home cluster. Check `gvs5h-presets` for the models and presets your gateway serves.

- [`skills/local-gvs5h/SKILL.md`](skills/local-gvs5h/SKILL.md): quick routing, mode, and slot-limit reference for `gvs5h-local`.
- [`skills/gvs5h-swarm/SKILL.md`](skills/gvs5h-swarm/SKILL.md): Hermes routing guide that keeps routine chat single-agent and invokes `gvs5h_local` MCP tools (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`) only when multi-GPU verification or parallel batches help.
- [`skills/local-gpu-batch/SKILL.md`](skills/local-gpu-batch/SKILL.md) (+ `references/patterns.md`): 4-stage local GPU wave playbook (deterministic pass first, fast-fail `--max-iters 2` to `3`, live execution probes, daemonized wave driver, batched `nano-solo` / `gvs5h-nano-swarm32k` hard-queue escalation).
- [`skills/hybrid-gpu-cloud-batch/SKILL.md`](skills/hybrid-gpu-cloud-batch/SKILL.md) (+ `references/shard-patterns.md`): combine up to 31 local GPU arms with multi-provider cloud `delegate_task` shards with zero file/git collisions.
- [`skills/rea-firmware-map/SKILL.md`](skills/rea-firmware-map/SKILL.md) (+ `references/bootstrap-and-ledgers.md`, `references/gpu-rebuild-and-verify.md`): end-to-end embedded firmware reverse engineering, byte-exact source rebuild, and Unicorn behavioral verification backed by `local-gpu-batch`.

---

## 8. Clients (OpenCode, T3 Code, Hermes)

Templates live in `clients\`. Replace `llm-api.your-tailnet.ts.net` with your control-plane Tailscale MagicDNS hostname and keep bearer keys in `chmod 600` files.

### OpenCode and T3 Code (`clients/opencode.example.json`, `clients/t3-code-gvs5h.example.json`)

- Copy `clients/opencode.example.json` to `~/.config/opencode/opencode.json`: defaults to `home/gvs5h-auto` at `https://llm-api.your-tailnet.ts.net/v1` (`timeout: 15300000` ms) with all 4090, M5 Pro, 3080, Mistral 5 Nano 95B (1M), DeepSeek V4.1 Flash 1214 (1M), and PS5 `jev-decision` models and reasoning-effort variants.
- Register `gvs5h-mcp` and `gvs5h-acp` in T3 Code using `clients/t3-code-gvs5h.example.json` for native `auto` / `daily` / `gvs5h-overnight` / `gvs5h-relay` cluster orchestration.

### Hermes (`clients/hermes-config.example.yaml`)

Merge into your Hermes `config.yaml`:

- Defaults to **`gvs5h-auto`** (`provider: "custom:home-4090"`) pointing at the control-plane gateway (`http://<control-plane-ip>:8090/v1` on LAN or `https://llm-api.your-tailnet.ts.net/v1` over Tailscale), with **`gvs5h-daily`** (zero-95B-swap option for lightweight or secondary profiles) and all 4090, M5 Pro, and 3080 models listed alongside it.
- Includes a `mcp_servers.gvs5h_local` block (`python -m gvs5h_local.mcp_server`) so Hermes can invoke `gvs5h_presets`, `gvs5h_solve`, and `gvs5h_batch` on demand. Install [`skills/gvs5h-swarm/SKILL.md`](skills/gvs5h-swarm/SKILL.md) into Hermes' skills directory so routine chat stays single-agent on `gvs5h-auto`.
- Set `request_timeout_seconds`, `stale_timeout_seconds`, `agent.gateway_timeout`, and `agent.local_stream_stale_timeout` to `15300` so held requests survive long gaming sessions.
- Set per-model defaults under `agent.reasoning_overrides`. Never hard-code `extra_body.chat_template_kwargs.reasoning_effort` on the provider because it overrides the UI effort selector. With `gvs5h-auto` the gateway picks the effort by task, so leave it unset there.
- `delegation.max_iterations: 100` gives subagents room for long coding tasks. The `loopwatch` plugin ([`clients/hermes-plugins/loopwatch`](clients/hermes-plugins/loopwatch)) stops unattended agent loops. It counts tool calls since the last sign of progress, identical repeated calls and narration, and when a counter trips it asks the gateway's `/v1/decision` endpoint whether the agent is stuck. A confident yes nudges the model, and repeated nudges or hard caps block further tool calls until it gives its final answer. Copy it to `$HERMES_HOME/plugins/loopwatch`, enable it under `plugins.enabled`, and tune it with `LOOPWATCH_*` environment variables (log: `$HERMES_HOME/logs/loopwatch.log`).

### Remote Hermes ACP Bridge with Multi-Profile Routing (`clients/hermes_acp_bridge.py`)

Stdlib-only Python 3.9+ ACP stdio bridge that lets T3 Code on another machine drive Hermes over tailnet HTTPS (`:8445`). Defaults to `custom:home-4090:gvs5h-auto` (with `custom:home-4090:gvs5h-daily` right underneath in the model selector), streams `/api/sessions/{id}/chat/stream`, turns dangerous-command approvals into native ACP permission prompts, and supports isolated profiles (`--profile <name>` or `HERMES_PROFILE`).

### T3 Code Notes

- **Refreshing cached model lists:** after editing `opencode.json`, toggle the provider instance off and back on in T3 Settings (or flip `enabled` in `~/.t3/userdata/settings.json`) instead of restarting T3.
- **Sharing Tailscale port 443 with T3 remote access:** if T3 remote access claims `https://<pc>.<your-tailnet>.ts.net/`, add a dedicated path route for the watch Speech API:

```powershell
tailscale serve --bg --https=443 --set-path=/v1/audio http://127.0.0.1:10310/v1/audio
```

---

## 9. Operations and Reference

### Measuring Accuracy (Eval)

```powershell
# Rebuild live HA decision payload and score a Jev server
voice\stt\Scripts\python.exe scripts\ha_payload.py
voice\stt\Scripts\python.exe eval\run_eval.py http://<server>:<port> <label> [eval\cases.json]
```

`ha_payload.py` requires an admin HA token to read registries. Start `eval\cases.json` from `eval\cases.example.json` using your own devices and areas. On Apple Silicon, run `python3 eval/bench_splash_m5.py` to benchmark Splash candidates.

### Activity Detection

Games and streams hold back model loads (`noLoadsDuringActivity`) and trigger immediate unloading (`activityMaxTier`). A game counts as running when Steam reports an active app or a process launches from a Steam library, `C:\Program Files\Epic Games`, `C:\Program Files\EA Games`, Ubisoft's `games` directory, or `C:\XboxGames`. Add extra executables (such as Battle.net titles) to `games.txt` and exclude false positives (Wallpaper Engine is excluded by default) in `ignore.txt`. Apollo/Sunshine stream state is hooked by `install.ps1` via `scripts\apollo-stream.ps1`.

### Security Notes

- Firewall rules open service ports only to your **local subnet** and, when enabled, your **tailnet** (`100.64.0.0/10`), never the public internet.
- `gateway.py`, Splash (`SPLASH_API_KEY`), and HotRod (`STRATA_API_KEY`) require bearer keys stored in git-ignored files (`gateway-keys\`, `backend-keys\`, `~/.config/splash/api.key`). Delete a machine's key file to revoke access immediately.
- Use a non-admin Home Assistant user for `hass_token.txt`. `ha_relay.py` never stores tokens and passes each caller's token directly to HA.

### Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| `auto` returns 404 or the solver says there are no models | Check `gvs5h-router models` for a chat model. If your server is missing, run `gvs5h-router setup --server <port or address>` in the repo. Allow about 30 seconds for the next poll. |
| Solver lists home presets instead of `solo` and `batch` | Check `only_added_machines`, `GVS5H_GATEWAY_BASE` (including `/v1`) and `GVS5H_GATEWAY_KEY_FILE`. Unset `GVS5H_PRESETS_FILE` to allow remote presets. |
| `gvs5h-batch` is quiet | Results print at the end. Follow the JSONL file specified with `--checkpoint` for progress. |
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
| Basalt 256K Swift slow on chat switch (~38 s) | Enable `conversation-cache-disk-direct: true` on the direct-parking build ([basalt-ada.md](docs/engines/basalt-ada.md#6-historical-note-256k-swift-context-on-64-gb-ram-direct-nvme-parking-pre-0100)) |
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
  homellm.ps1                     VRAM tier supervisor (polls control-plane router or local state)
  status-server.py                read-only HTTP :8089/status mirror for Desktop state/status.json
  voice.ps1                       voice supervisor (task HomeVoice)
  router.py                       multi-PC TCP router, Wake-on-LAN, decision port
  decision_profile.py             tuned Gemma E4B prompt profile, normalizer, and /stats telemetry
  normalize.py / specialize_payload.py  decision transcript normalizer and prompt profiles
  gateway.py                      authenticated gateway (gvs5h-auto, gvs5h-daily, /v1/gvs5h/{catalog,route,lease,presets}, 3080/M5 coordinators, /monitor/state, /v1/audio/*)
  gvs5h_routing.py                shared pure-Python capability catalog & unified routing core (mirrored with gvs5h-local)
  chats.py, failing_checks.py     which chat and job a request belongs to, and whether the same check keeps failing in it
  loop_guard.py                   checks for repeated text and can retry a chat request once
  small_models/                   CPU inference for optional loop and task models (weights are downloaded separately)
  ha_payload.py                   rebuilds live HA decision payload (gateway re-warm and eval)
  strata-serve.ps1                launches local Basalt or Strata external tier
  install-worker.ps1              worker PC installer
  speech_api.py / stt_http.py     OpenAI speech wrapper in front of Wyoming Whisper/Piper
  ha_relay.py / rebble_asr_server.py  Wristotle Assist relay and Rebble-ASR Speex dictation server
  patch_piper.py                  Windows fix for wyoming-piper
  apollo-stream.ps1               Apollo/Sunshine stream flag hook
  common.ps1                      shared PowerShell helpers
control-plane/
  cluster_catalog.json            single declarative capability catalog for all nodes, profiles, modalities, and routing metadata
  router.example.json             always-on Linux control-plane router config
  gateway.example.json            gateway addresses, discovery mode and loop settings
  systemd/*.service               systemd user units for gateway, router, decision, voice relays, PS5LM watcher
  ps5lm-watch/ps5lm_watch.py      PS5LM auto-restart via Payload Manager (pause/resume/status for gaming)
  tsdproxy/*.example.yaml         Tailscale ingress templates (llm-api and llm-monitor)
monitor/                          Dockerized 4-node telemetry and Web Push alert PWA
gvs5h-router/                     setup command, local and remote model discovery, machine agent and generated presets
gvs5h-local/                      coding and batch solver (MCP, CLI, T3 Code ACP)
  gvs5h_local/served.py           uses the catalog and presets generated by the gateway
  gvs5h_local/loop_judge.py       checks reasoning during solver runs
skills/                           local-gvs5h, gvs5h-swarm, local-gpu-batch, hybrid-gpu-cloud-batch, rea-firmware-map
docs/
  BENCHMARKS.md                   full recorded benchmark tables across all machines
  SWARM_BENCHMARKS.md             unified 4-machine swarm and multi-GPU benchmark report
  engines/
    basalt-ada.md                 RTX 4090 / sm_89 setup (basalt_ada 0.7.3: CodeAgent-v3 22 slots up to 1M, 256K / 2x128K 125B)
    splash.md                     Apple Silicon M5 Pro setup (Splash 1.8.1 + DFlash2, 15G cap, 1m default / 512x2 manual)
    basalt.md                     RTX 50 / Blackwell setup
    strata.md                     prebuilt multi-GPU Strata and RTX 3080 4-profile worker setup
    hotrod.md                     remote Linux low-VRAM Strata-HotRod setup
basalt/                           basalt_home.example.json, qwen4-swift.example.json,
                                  basalt_blackwell.example.json, build_ada_local.bat, patches/
engines/
  strata-3080/                    RTX 3080 4-profile configs (256k/64k/swarm/micro) + switch/game-watch/launcher scripts
  hotrod/                         run-hotrod.example.sh, config-additions.example.json
clients/                          opencode.example.json, hermes-config.example.yaml,
                                  hermes_acp_bridge.py, t3-code-gvs5h.example.json,
                                  hermes-plugins/loopwatch (stops repeated failing tool calls),
                                  splash-m5-serve/switch/control scripts and LaunchAgent plists
tests/                            unit tests (gateway probe grace and effort by task, decision profile, PS5LM watcher)
eval/                             run_eval.py, bench_splash_m5.py, cases.example.json, results/
homeassistant/                    custom_components/homellm_assist/ and homellm.template.yaml
```

### Credits

- Inspired by Codacus' video [*Can You Run Any LLM in Jev Mode Using llama.cpp?*](https://www.youtube.com/watch?v=bcGO7xre46o) and [thecodacus/llama.cpp `parallel-decision`](https://github.com/thecodacus/llama.cpp/tree/parallel-decision).
- Big-model engines: [armandodollia/basalt_ada](https://github.com/armandodollia/basalt_ada), [Ex3c4Def/basalt_ada](https://github.com/Ex3c4Def/basalt_ada), [jesdga95/basalt](https://github.com/jesdga95/basalt), [incoai/splash](https://github.com/incoai/splash), [Niko1221/Strata](https://github.com/Niko1221/Strata), and [sangharshadhyeta/Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod).
- Model license note: Swift 1.5 models use the Swift Open License v1.0 (free for personal use and organizations under US$1M revenue). Check each model card before commercial use.

### License

This repository uses the [Apache License 2.0](LICENSE). Third-party engines and models keep their own licenses. The Basalt code in `basalt/patches/` is MIT-licensed.
