# Strata (Prebuilt Multi-GPU Engine and RTX 3080 6-Profile Worker)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md) · [basalt_ada](basalt-ada.md) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata-HotRod](hotrod.md)

[Strata](https://github.com/Niko1221/Strata) is both the kit's prebuilt multi-GPU engine (`strata.engine = "strata"`) and the active inference runtime on our **RTX 3080 10 GB + 64 GB RAM worker** (Strata `v0.2.37` on Gen4 `WD_BLACK SN850X`). It keeps hot experts in VRAM, overflows cold experts to pinned system RAM with zero SSD spill, supports DFlash2 speculative decoding and CPU vision, and serves the OpenAI and Anthropic APIs.

| Setting | Value |
|---|---|
| GPUs (Strata's README) | NVIDIA RTX 20 / 30 / 40 / 50, AMD Radeon RX 7000 / 9000 and AI PRO R9700, RX 6800/6900 (experimental), Intel Arc (Linux), Apple Silicon, Strix Halo, DGX Spark |
| OS | Windows 10/11 and Linux x86-64 (desktop app or Terminal), macOS 15+ on Apple Silicon |
| Measured RTX 3080 10 GB + 64 GB RAM (`v0.2.37`) | `CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS` (`strata-q4-lite 0.1.89`, `STRATA_ADAPT_FETCH=2` + Windows High Performance: **200-236 tok/s** on `1x 1M`, **244 cold / 286 warm tok/s** on `1x 256K`, **193.5 cold / 239-251 warm tok/s** on `2x 64K`, **167+ tok/s** agg on `8x 16K`) across Qwen4 profiles plus on-demand **`mistral5-3080`** (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` + CPU Pixtral vision via `strata-nemochonk 0.1.88`, `NCX_PROMO_BUDGET=4`, `1x 1M`, **3,100 tok/s** prefill, **50.2-61.8 tok/s** decode, zero SSD spill) |
| Measured RTX 4090 + 64 GB | Swift 1.5 IQ3_XXS at 128K context: 105 to 140 tok/s decode, ~4.5K tok/s prompt reading at 57 to 98K, 23 s load, 23.7 GB VRAM |
| API | OpenAI- and Anthropic-compatible, `strata serve --profile <json> --host <ip> --port <port>` |

## RTX 3080 6-Profile Auto-Swap Worker (`engines/strata-3080/`)

With Home Assistant `/v1/decision` offloaded to the PS5 (`PS5LM`) and Wyoming Whisper/Piper on the Linux control plane, the RTX 3080 (10 GB VRAM, 64 GB RAM, Gen4 SN850X) runs **Strata `v0.2.37`** serving both `CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS` (`strata-q4-lite 0.1.89`, DFlash2, `k8v4` KV cache, CPU vision) and on-demand **`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata`** (`strata-nemochonk 0.1.88` NCX + CPU Pixtral vision), with `idle_unload_s: 600` and `min_free_vram_mib: 8500`.

Six configs live in [`engines/strata-3080/`](../../engines/strata-3080/):

| Profile | Config Template | Gateway Model ID | Slots x Context | Notes |
|---|---|---|---|---|
| `1m` (default) | [`strata-3080-1m.example.json`](../../engines/strata-3080/strata-3080-1m.example.json) | `qwen4-3080` (`qwen4-3080-1m`) | `1x 1M` | Everyday default (`STRATA_ADAPT_FETCH=2`, `--kv k8v4 --kv-resident 20480`, `--ple-io direct`, **200-236 tok/s**, 12-20 s load, 29-33.6 / 63.9 GiB RAM), 4090 gaming offload, and long-context worker |
| `256k` | [`strata-3080-256k.example.json`](../../engines/strata-3080/strata-3080-256k.example.json) | `qwen4-3080-256k` | `1x 256K` | Long-context test board peer (**244 cold / 286 warm tok/s** with `STRATA_ADAPT_FETCH=2`; `gvs5h-nano-board`, `gvs5h-glimmer-board`, `gvs5h-overnight`, `gvs5h-qwen4-256k-board`, `gvs5h-daily-256k`, `gvs5h-offload`) |
| `64k` (legacy) | [`strata-3080-64k.example.json`](../../engines/strata-3080/strata-3080-64k.example.json) | legacy `64k` | `2x 64K` | Optional 2-slot 64K config (`STRATA_BATCH_DF2=1`, **193.5 cold / 239-251 warm tok/s**, 166 tok/s agg at 2x) |
| `swarm` | [`strata-3080-swarm.example.json`](../../engines/strata-3080/strata-3080-swarm.example.json) | `qwen4-3080-swarm` | `4x 32K` | Auto-swapped by `gateway.py` (`Strata3080Coordinator`) in ~14-18 s (`STRATA_BATCH_DF2=1`) for `gvs5h-nano-swarm32k`, `cascade-28-32k`, `offload-batch-32k`, and `3080-swarm` |
| `micro` | [`strata-3080-micro.example.json`](../../engines/strata-3080/strata-3080-micro.example.json) | `qwen4-3080-micro` | `8x 16K` | Auto-swapped (`STRATA_BATCH_DF2=1`) for 31-41 arm `cascade-fast-22` / `cascade-32` / `cascade-batch-32`, `offload-batch-16k`, and `3080-micro` (**167+ tok/s** aggregate) |
| `mistral5` | [`strata-3080-mistral5.example.json`](../../engines/strata-3080/strata-3080-mistral5.example.json) | `mistral5-3080` | `1x 1M` + CPU vision | On-demand 95B frontier offload & cross-family white-box auditor (`Compact.strata`, `NCX_PROMO_BUDGET=4`, **50.2-61.8 tok/s**, 35.4 s swap, 3,100 tok/s prefill, zero SSD spill on 64 GB RAM) |

Supporting worker scripts in [`engines/strata-3080/`](../../engines/strata-3080/):

- [`strata-3080.ps1`](../../engines/strata-3080/strata-3080.ps1): foreground launcher run by the `\HomeStrata` scheduled task on port `8080`.
- [`switch-strata-3080.ps1`](../../engines/strata-3080/switch-strata-3080.ps1): SSH-invoked profile switcher (`-Profile 1m|256k|64k|swarm|micro|mistral5`) called by `Strata3080Coordinator` in `scripts/gateway.py` after draining in-flight requests to zero. Refuses to swap while a game is active (`GAMING_ACTIVE`).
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
