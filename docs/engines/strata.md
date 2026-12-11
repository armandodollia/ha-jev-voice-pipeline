# Strata (Prebuilt Multi-GPU Engine)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md) · [basalt_ada](basalt-ada.md) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata-HotRod](hotrod.md)

[Strata](https://github.com/Niko1221/Strata) is the kit's prebuilt default big-model engine (`strata.engine = "strata"`). Pick it when you want a one-command install without compiling from source, or when your GPU is not covered by [basalt_ada](basalt-ada.md), [Basalt](basalt.md), or [Splash](splash.md). It holds GPU experts in VRAM, overflows experts to system RAM, and reads from SSD only if RAM runs short.

| Setting | Value |
|---|---|
| GPUs (Strata's README) | NVIDIA RTX 20 / 30 / 40 / 50, AMD Radeon RX 7000 / 9000 and AI PRO R9700, RX 6800/6900 (experimental), Intel Arc (Linux), Apple Silicon, Strix Halo, DGX Spark |
| OS | Windows 10/11 and Linux x86-64 (desktop app or Terminal), macOS 15+ on Apple Silicon. **This kit's supervisor scripts are Windows-only** |
| RAM + VRAM for weights (Strata's `docs/MODELS.md`) | Q2_0 37.6 GB, IQ2_XS 39.2 GB, IQ3_XXS 47.0 GB, IQ3_S 54.8 GB, plus room for OS and context. Swift 1.5 matches the original size |
| Measured here | RTX 4090 + 64 GB, Swift 1.5 IQ3_XXS at 128K context: 105 to 140 tok/s decode, ~4.5K tok/s prompt reading at 57 to 98K, 23 s load, 23.7 GB VRAM |
| API | OpenAI- and Anthropic-compatible, `strata serve --profile <json> --host <ip> --port <port>` |

## 1. Install

Install the Strata **Terminal** as your normal user (it installs into your profile):

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

Open a new terminal afterward. Strata's guides: [install](https://github.com/Niko1221/Strata/blob/main/docs/INSTALL.md), [models](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md), [terminal](https://github.com/Niko1221/Strata/blob/main/docs/TERMINAL_LAUNCH.md).

## 2. Model

Download the model and write its run profile without starting the server (the kit's supervisor manages the process). On a 24 GB card with 64 GB RAM for Swift 1.5:

```powershell
strata install --family swift --model IQ3_XXS --context 131072 --vision gpu --port 8081 --no-browser --yes --setup --no-start
strata update    # downloads the engine and test-starts it once; free the GPU first
```

Pick a smaller quant on less RAM (`--model IQ2_XS` or `Q2_0`), or `--family qwen` for the base model. Run `strata launch --plan --family qwen --model iq2_xs` to inspect memory requirements before downloading.

Edit the generated `strata-<model>.json` in `%LOCALAPPDATA%\Strata\install\` and add:

```json
"reasoning_effort": "none",
"aliases": ["home"]
```

That keeps voice and mail requests fast by default while routing the gateway's `home` alias to the model. Our measured RTX 4090 engine flags: `--max-context 131072 --kv int8 --kv-resident 32768 --vram-reserve-mib 700 --spec 4 --spec-min-p 0.5 --prompt-cache-spread` with GPU vision enabled.

## 3. Point the Kit at It

In `config.json`:

```json
"strata": {
  "engine": "strata",
  "runConfig": "%LOCALAPPDATA%\\Strata\\install\\strata-swift-iq3_xxs.json",
  "strataCmd": ""
}
```

- Put `llm._exampleStrataTier` **first** in `llm.tiers`. Set `external.pathPrefix` to your Strata folder (`C:\Users\<you>\AppData\Local\Strata\`) so the supervisor counts Strata's VRAM as its own. `upgradeDelaySec` 300 waits 5 idle minutes before loading because pinning RAM can briefly stall the desktop.
- The engine binds to `cluster.localPorts.llm` (8081) on an orchestrator, or `llm.port` on a single PC.
- Re-run `install.ps1` to register the `HomeLLM Strata` task for your user.

**Gateway (`gateway.models`):** the example `swift-1.5-125b-strata` entry works out of the box (`url` `http://127.0.0.1:8081`, `requireTier` `strata`, `healthCheck` true, `whenDown` `hold`, `ctx` 131072).

## Gaming

The supervisor unloads Strata within seconds when a game or stream starts (tested: 23.7 GB down to 0.95 GB in 6 s) and reloads it after the game plus `upgradeDelaySec`. Requests in between go to the worker fallback or wait in the gateway hold queue ([README > Gaming and Unloading](../../README.md#gaming-and-unloading)).

## Caveats

- Without an active logged-on Windows session, the user task cannot start and the tier is skipped for `external.blockMinutes`.
- Strata fills available VRAM for cache, so the supervisor plans with `external.estMiB` rather than live process memory.
- No `/v1/decision`: keep Jev decisions on a worker ([README > Jev decisions on a worker](../../README.md#jev-decisions-on-a-worker)).
- Only the Windows Terminal install on an RTX 4090 is tested with this kit.
