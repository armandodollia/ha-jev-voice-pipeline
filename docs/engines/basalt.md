# Basalt (RTX 50-series, Blackwell / sm_120)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md) · [basalt_ada](basalt-ada.md) · [Splash (Apple Silicon)](splash.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Basalt](https://github.com/jesdga95/basalt) is a Strata fork for **NVIDIA Blackwell (compute capability 12.0) only** (RTX 50-series and RTX PRO Blackwell cards). It keeps experts that do not fit in VRAM in system RAM, supports multi-GPU setups, and serves the OpenAI and Anthropic APIs. On a 50-series card, pick Basalt. For an RTX 40 card use [basalt_ada](basalt-ada.md), for Apple Silicon use [Splash](splash.md), and for other GPUs use [Strata](strata.md).

> **Untested with this kit.** We do not have a Blackwell card here. The kit uses the same `strata.engine = "basalt"` launcher as the Ada fork, so it should work, but nobody has tested this page end to end.

| Setting | Value |
|---|---|
| GPU | NVIDIA Blackwell, sm_120, with CUDA 13 |
| OS (Basalt's README) | Linux x86-64 with AVX2, or Windows 10 1903+ x64. Basalt tests and benchmarks on Linux ("quality is not measured on Windows"). **This kit's scripts are Windows-only** |
| RAM | Enough for experts outside VRAM. Basalt's community bench excludes rows that spill experts to SSD |
| Toolchain (source build) | CMake 3.24+, Ninja, x64 VS 2022 prompt on Windows (GCC 13+ on Linux), CUDA 13, Python 3.10+ with `requirements.txt`. Or skip building with release archives |
| Speed (**their hardware**, single card, Basalt community runs) | IQ3_S: RTX 5060 Ti 16 GB 137 to 159 tok/s, RTX 5080 16 GB 138 to 187 tok/s, RTX 5090 32 GB ~375 tok/s. NVFP4 on RTX 5090: 305 to 386 tok/s ([basalt.jgulfo.com/community](https://basalt.jgulfo.com/community/)) |
| Context | Flash-Next up to 262,144 (longer with YaRN) |
| API | `bin\basalt serve --config <json>`, binds to `127.0.0.1` by default, host/port from the config's `server` block |

## 1. Install

**Release archive (simplest):** download `basalt-vX.Y.Z-windows-x64.zip` from [releases](https://github.com/jesdga95/basalt/releases) and unzip it. It requires a current NVIDIA driver (R580 branch or newer), CUDA 13 runtime libraries (cudart, cuBLAS) on `PATH`, and a Python venv in the archive's top folder:

```powershell
cd basalt-vX.Y.Z-windows-x64
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`bin\basalt serve` picks up that `.venv` automatically.

**Or build from source** (Basalt's `docs/platforms.md`), from an x64 VS 2022 developer prompt:

```bat
git clone https://github.com/jesdga95/basalt && cd basalt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
pip install -r requirements.txt
```

Executables land in `bin\` either way. `-DBASALT_MODELS=qwen4exp` builds Flash-Next only (omit it to build every supported model).

## 2. Model

Official packs live on [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt), including `Qwen3.8-FN-NVFP4-DQ6_K`, `NVFP4-DQ8`, and Unsloth quantizations (`UD-IQ1_S` through `Q8_0`):

```powershell
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

For Swift 1.5 or GSQ-RCO IQ3_S / IQ3_XXS files there is no official pack, so convert the GGUF with `tools/convert/convert.py` as shown in [basalt-ada.md](basalt-ada.md#3-models). Size the model to your combined RAM + VRAM (NVFP4 is larger than IQ3_S).

## 3. Basalt Config

Start from [`basalt/basalt_blackwell.example.json`](../../basalt/basalt_blackwell.example.json) and replace the `<you>` paths and pack name. It sets alias `home`, int8 KV, 262144 context with 32768 cells resident, `reasoning-effort` none, resident experts, a learned expert profile, and a 50 GB conversation cache on disk. `server.port` must match the tier's LLM port (8081 on an orchestrator). See Basalt's [configuration docs](https://github.com/jesdga95/basalt/blob/main/docs/configuration/index.md) for every key.

- Upstream Basalt does not include the Ada fork's `conversation-cache-disk-direct`. Parking a conversation requires its full state free in RAM first, so on 64 GB long conversations may skip parking (see [basalt-ada.md](basalt-ada.md#6-historical-note-256k-swift-context-on-64-gb-ram-direct-nvme-parking-pre-0100)). On 96 GB+ RAM this is not an issue.
- Do not bind `host` to `0.0.0.0` without an API key (`--api-key-file <path>`, passed in `strata.basalt.args`). The kit's router and gateway connect on `127.0.0.1`, so local binding is enough.

## 4. Point the Kit at It

```json
"strata": {
  "engine": "basalt",
  "basalt": {
    "root": "C:\\Users\\<you>\\llm\\basalt-vX.Y.Z-windows-x64",
    "config": "C:\\Users\\<you>\\llm\\basalt-models\\basalt_blackwell.json",
    "exe": "",
    "args": [],
    "cudaPath": "",
    "venvScripts": "",
    "anyModelName": false
  }
}
```

- `root` is the unzipped archive or checkout (`bin\basalt.exe` under it, overridden by `exe`). Set `cudaPath` or `venvScripts` only if CUDA 13 is not on `PATH` or your venv lives outside the archive. `anyModelName` has no effect without the Ada fork patch, and the gateway sends the configured alias anyway.
- Put `llm._exampleStrataTier` first in `llm.tiers` and re-run `install.ps1`. Its `processMatch` matches `\basalt...\bin\basalt` paths and `basalt_home.json` / `basalt_blackwell.json`. If you rename the folder or config, update `processMatch` so the supervisor does not mistake Basalt's VRAM for a game.
- Size `external.estMiB` (21000 is tuned for 24 GB) and `maxOthersMiB` to your card.
- **Gateway:** point your `gateway.models` entry at `http://127.0.0.1:8081` and match `ctx` to your `max-context`.

## Gaming

The supervisor unloads Basalt when a game or Apollo/Sunshine stream starts and reloads it afterward ([README > Gaming and Unloading](../../README.md#gaming-and-unloading)). Per-model `idle-unload` (`1200 s` on `home`, `600 s` on 125B profiles) is also supported and enabled in [`basalt/basalt_home.example.json`](../../basalt/basalt_home.example.json) so idle GPUs spin down automatically without waiting for a tier switch.

## Caveats

- Blackwell only upstream (sm_120 kernels). RTX 40 cards need [basalt_ada](basalt-ada.md).
- Windows limits (from Basalt's `docs/platforms.md`): a display-attached GPU can hit the driver TDR timeout (raise `TdrDelay`), large pages require "Lock pages in memory", `idle-sleep` is Linux-only, and greedy output can vary slightly on a display GPU.
- No `/v1/decision`: keep Jev decisions on the PS5 or a worker ([README > Jev decisions on PS5 or a worker](../../README.md#jev-decisions-on-ps5-or-a-worker)).
