# Strata (Prebuilt Multi-GPU Engine and RTX 3080 4-Profile Worker)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md) · [basalt_ada](basalt-ada.md) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata-HotRod](hotrod.md)

[Strata](https://github.com/Niko1221/Strata) is both the kit's prebuilt multi-GPU engine (`strata.engine = "strata"`) and the active inference runtime on our **RTX 3080 10 GB worker** (Strata `0.1.75.2`). It keeps hot experts in VRAM, overflows cold experts to system RAM, supports DFlash2 speculative decoding and CPU vision, and serves the OpenAI and Anthropic APIs.

| Setting | Value |
|---|---|
| GPUs (Strata's README) | NVIDIA RTX 20 / 30 / 40 / 50, AMD Radeon RX 7000 / 9000 and AI PRO R9700, RX 6800/6900 (experimental), Intel Arc (Linux), Apple Silicon, Strix Halo, DGX Spark |
| OS | Windows 10/11 and Linux x86-64 (desktop app or Terminal), macOS 15+ on Apple Silicon |
| Measured RTX 3080 10 GB (`0.1.75.2`) | `CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS` + DFlash2 + CPU vision across 4 auto-swapped profiles: `1x 256K` (`qwen4-3080-256k`), `2x 64K` (`qwen4-3080`), `4x 32K` (`qwen4-3080-swarm`), and `8x 16K` (`qwen4-3080-micro`, **3.19 GiB** expert cache, **167 tok/s** at 8 streams) |
| Measured RTX 4090 + 64 GB | Swift 1.5 IQ3_XXS at 128K context: 105 to 140 tok/s decode, ~4.5K tok/s prompt reading at 57 to 98K, 23 s load, 23.7 GB VRAM |
| API | OpenAI- and Anthropic-compatible, `strata serve --profile <json> --host <ip> --port <port>` |

## RTX 3080 4-Profile Auto-Swap Worker (`engines/strata-3080/`)

With Home Assistant `/v1/decision` offloaded to the PS5 (`PS5LM`) and Wyoming Whisper/Piper on the Linux control plane, the RTX 3080 (10 GB VRAM, 32 GB RAM) runs **Strata `0.1.75.2`** serving `CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS` with DFlash2, `k8v4` KV cache, CPU vision (`strata-vision.exe`, 8 threads), `idle_unload_s: 600`, and `min_free_vram_mib: 8500`.

Four configs live in [`engines/strata-3080/`](../../engines/strata-3080/):

| Profile | Config Template | Gateway Model ID | Slots x Context | Notes |
|---|---|---|---|---|
| `256k` | [`strata-3080-256k.example.json`](../../engines/strata-3080/strata-3080-256k.example.json) | `qwen4-3080-256k` | `1x 256K` | Long-context test board peer (`gvs5h-swift-board`, `gvs5h-qwen4-256k-board`, `gvs5h-daily-256k`, `swift-2x128k-board`, `gvs5h-offload`) |
| `64k` (default) | [`strata-3080-64k.example.json`](../../engines/strata-3080/strata-3080-64k.example.json) | `qwen4-3080` | `2x 64K` | Everyday fallback, 4090 gaming offload, and `home-race` / `daily` / `gvs5h-daily` workers |
| `swarm` | [`strata-3080-swarm.example.json`](../../engines/strata-3080/strata-3080-swarm.example.json) | `qwen4-3080-swarm` | `4x 32K` | Auto-swapped by `gateway.py` (`Strata3080Coordinator`) in ~12.6 s for `gvs5h-swift-swarm32k`, `cascade-28-32k`, `offload-batch-32k`, and `3080-swarm` |
| `micro` | [`strata-3080-micro.example.json`](../../engines/strata-3080/strata-3080-micro.example.json) | `qwen4-3080-micro` | `8x 16K` | Auto-swapped for 31-arm `cascade-fast-22` / `cascade-32`, `offload-batch-16k`, and `3080-micro` (**3.19 GiB** VRAM expert cache, **167 tok/s** aggregate) |

Supporting worker scripts in [`engines/strata-3080/`](../../engines/strata-3080/):

- [`strata-3080.ps1`](../../engines/strata-3080/strata-3080.ps1): foreground launcher run by the `\HomeStrata` scheduled task on port `8080`.
- [`switch-strata-3080.ps1`](../../engines/strata-3080/switch-strata-3080.ps1): SSH-invoked profile switcher (`-Profile 256k|64k|swarm|micro`) called by `Strata3080Coordinator` in `scripts/gateway.py` after draining in-flight requests to zero. Refuses to swap while a game is active (`GAMING_ACTIVE`).
- [`game-watch-3080.ps1`](../../engines/strata-3080/game-watch-3080.ps1): lightweight SYSTEM scheduled task (`\HomeStrataGameWatch`) that detects Steam/Epic/EA/Ubisoft games and non-Strata GPU VRAM pressure, unloads and stops `\HomeStrata` immediately on game start, restarts it 15 s after the game exits, and serves `GET http://<worker-3080-ip>:8089/status` for fast LAN checks by `gateway.py`.

## Single-PC / RTX 4090 Strata Terminal Setup

### 1. Install

Install Strata **Terminal** as your normal user:

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

Open a new terminal afterward. Strata's guides: [install](https://github.com/Niko1221/Strata/blob/main/docs/INSTALL.md), [models](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md), [terminal](https://github.com/Niko1221/Strata/blob/main/docs/TERMINAL_LAUNCH.md).

### 2. Model

Download the model and write its run profile without starting the server:

```powershell
strata install --family swift --model IQ3_XXS --context 131072 --vision gpu --port 8081 --no-browser --yes --setup --no-start
strata update    # downloads the engine and test-starts it once, free the GPU first
```

Edit the generated `strata-<model>.json` in `%LOCALAPPDATA%\Strata\install\` and add:

```json
"reasoning_effort": "none",
"aliases": ["home"]
```

### 3. Point the Kit at It

In `config.json`:

```json
"strata": {
  "engine": "strata",
  "runConfig": "%LOCALAPPDATA%\\Strata\\install\\strata-swift-iq3_xxs.json",
  "strataCmd": ""
}
```

- Put `llm._exampleStrataTier` **first** in `llm.tiers`. Set `external.pathPrefix` to `C:\Users\<you>\AppData\Local\Strata\` so the supervisor counts Strata's VRAM as its own.
- Re-run `install.ps1` to register the `HomeLLM Strata` task for your user.

## Gaming and Idle Unload

On the RTX 4090, the supervisor unloads Strata within seconds when a game or stream starts (tested: 23.7 GB down to 0.95 GB in 6 s). On the RTX 3080, `game-watch-3080.ps1` offloads Strata immediately on game detection and `idle_unload_s: 600` releases VRAM after 10 minutes idle. Both `gateway.py` and `gvs5h-local` detect gaming state via `:8089/status` and route around the busy GPU automatically.

## Caveats

- Without an active logged-on Windows session, the user task on the 4090 cannot start and the tier is skipped for `external.blockMinutes`. On the RTX 3080 worker, `\HomeStrata` and `\HomeStrataGameWatch` run as SYSTEM tasks so no interactive login is needed.
- Strata fills available VRAM for its expert cache, so the 4090 supervisor plans with `external.estMiB` rather than live process memory.
- No `/v1/decision`: keep Jev decisions on the PS5 (`PS5LM`) or a `llama-server` worker.
