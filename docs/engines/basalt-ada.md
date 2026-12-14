# basalt_ada (RTX 40-series, Ada / sm_89)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#qwen4-and-swift-on-basalt) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Basalt](https://github.com/jesdga95/basalt) is Blackwell-only upstream. [Ex3c4Def/basalt_ada](https://github.com/Ex3c4Def/basalt_ada) (branch `fork_4090`) ports it to the RTX 4090 (sm_89) with fallback kernels for what Ada lacks (TMA, clusters, FP4 MMAs). [armandodollia/basalt_ada](https://github.com/armandodollia/basalt_ada) builds on top of `fork_4090` with the December 2026 `v0.5.7` production fixes for Qwen4 1M context, 6-slot parallel batching, tool-call repair, template-aware effort probing, and direct-to-NVMe conversation parking for 256K Swift on 64 GB RAM.

| Setting | Value |
|---|---|
| GPU | RTX 40 (sm_89). Tested on an RTX 4090 24 GB |
| OS | Windows (tested here). Linux builds are untested by us |
| RAM | 64 GB tested (Qwen4 1M, 6x 256K, 8x 32K, 8x 16K, and 256K Swift with direct parking) |
| Disk | ~31.5 GB for `ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP.basalt`, ~85 GB for `Swift-FN-IQ3_S.basalt`, plus 50 GB NVMe cache |
| Toolchain | Visual Studio 2022 C++ tools, CUDA 13 toolkit (no-admin redistributable tree works), CMake 3.24+, Ninja, Python 3.10+ with Basalt's `requirements.txt` |
| Measured Qwen4 (`v0.5.7`) | **246.5 tok/s** decode (7/7 strict), **5/5 cold recall at 1,046,931 tokens**, **306 to 328 tok/s** local 6-slot aggregate, **138 tok/s** at **100% cache hit** on 8x 32K (`qwen4-swarm-32k`) |
| Measured Swift IQ3_S (256K) | **146 tok/s** decode near empty, **125.4 tok/s** at 256K context (133 / 128 / 125 at 125K / 195K / 244K), ~6.6K tok/s prefill at 57 to 98K, 244K cold in 38 s |
| API | OpenAI and Anthropic, `bin\basalt.exe serve --config <json>`, host/port from the config's `server` block |

## What `armandodollia/basalt_ada` `v0.5.7` Adds

1. **ThinkingCap Qwen4 35B-A3B at 2x 512K / 1M context (`home`):** default alias serves `ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP.basalt` at `1,048,576` tokens (`parallel: 2`, `kv=int8`, `spec=8` MTP, `mtp-window=32768`, `vision=dynamic`, `reasoning-effort=low`, `idle-unload: 1200`). Passed cold 5/5 recall at 1,046,931 prompt tokens (zero cached tokens) and 7/7 strict on the 4-way Basalt A/B suite at 246.3 to 246.5 tok/s decode.
2. **6-slot 256K, 8-slot 32K, and 8-slot 16K parallel batching (`qwen4-swarm`, `qwen4-swarm-32k`, `qwen4-micro`):** patching `qsa_decode_attn_batch<8, true>` fixed segmented decode attention for Qwen4's GQA group size (`G=8`), unlocking 6 concurrent 256K slots (`306 to 328 tok/s` local aggregate, `2.94 s` / `218.3 tok/s` 6-way over Tailscale), **8 concurrent 32K slots** (`qwen4-swarm-32k`, **138 tok/s** at **100% cache hit**, backing the 16-arm and 20-arm GVS5H pools), and **8 concurrent 16K slots** (`qwen4-micro`), all with `idle-unload: 600`.
3. **Cyber control vectors (`project`, layers 12 to 29):** enabled by default across `home`, `qwen4-swarm`, `qwen4-swarm-32k`, and `qwen4-micro` (`experimental-speed-projection: true`), with twin `*-uncensored` entries using the full refusal-projection vector via hardlinked pack aliases.
4. **Qwen4 streaming and non-streaming JSON tool-call repair:** repairs malformed JSON argument payloads in both streaming SSE chunks and non-streaming completions so coding agents (OpenCode, T3 Code, Hermes, `gvs5h-local`) do not drop tool calls mid-turn.
5. **Template-aware `reasoning_effort` probing:** `serve/models/qwen.py` inspects the loaded chat template to distinguish `high` from `xhigh` on `v0.5.7` (matching upstream `fork_4090` 0.7.0+'s `serve/models/qwen4.py`), instead of silently collapsing both to `xhigh`.
6. **On-demand 256K `Swift-FN-IQ3_S` switching (`qwen3.8-flash-next`):** multi-model config serves Qwen4 by default, switches to `qwen4-swarm` / `qwen4-swarm-32k` / `qwen4-micro` for parallel batches, and switches to `Swift-FN-IQ3_S` at full **256K context** (**125.4 tok/s**, `idle-unload: 600`, direct NVMe conversation parking) when requested by `gvs5h-auto` or `apex-*` presets.
7. **Per-model `idle-unload` and thin GPU node mode:** `home` and `home-uncensored` unload after `1200 s` (20 min) idle, and swarm/micro/125B profiles unload after `600 s` (10 min) idle so VRAM returns to rest automatically. When running the RTX 4090 as a thin GPU node behind a Linux control plane, `scripts/status-server.py` exposes `state/status.json` on `:8089/status` while `basalt_home.example.json` binds `0.0.0.0:8081` on LAN.

## 1. Get the Fork

```powershell
git clone https://github.com/armandodollia/basalt_ada
cd basalt_ada
git apply <kit>\basalt\patches\0001-any-model-name.patch   # optional: any model name reaches the default alias
```

Check [armandodollia/basalt_ada](https://github.com/armandodollia/basalt_ada#basalt-ada-fork-and-home-assistant) for the current production branch and release tag (`v0.5.7`). The earlier single-commit direct-parking branch is [`conv-cache-disk-direct`](https://github.com/armandodollia/basalt_ada/tree/conv-cache-disk-direct).

## 2. Build for sm_89

Copy [`basalt/build_ada_local.bat`](../../basalt/build_ada_local.bat) into the checkout, set its `CUDA`, `VENV`, and `VCVARS` paths, and run it. It configures CMake with `-DCMAKE_CUDA_ARCHITECTURES=89` into `build-ada` and ends with `BUILD OK` in `build_local.log`. Executables land in `bin\`.

When building for both Qwen4 and Swift Flash-Next, make sure your `-DBASALT_MODELS` list includes Qwen4 as well as `qwen4exp` (or omit `-DBASALT_MODELS` to build all supported architectures).

## 3. Models

### Default: ThinkingCap Qwen4 35B-A3B (`IQ4_XS-MTP`)

Convert the GGUF + mmproj into a `.basalt` pack with MTP weights enabled (`ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP.basalt`, 31.5 GiB on disk). Keep stock `UD-Q4_K_XL-MTP.basalt` (35.5 GiB) around as a rollback option.

For the 6-slot `qwen4-swarm` alias, point `basalt_home.json` at a separate pack path (or hardlink/copy such as `ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP-swarm.basalt`) configured with `"max-context": 262144` and `"parallel": 6`.

### On-demand: Swift 1.5 Flash-Next (`IQ3_S`)

Download the Swift 1.5 Flash-Next IQ3_S GGUF (both shards) and its mmproj from [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), then convert it:

```powershell
python tools/convert/convert.py --gguf <IQ3_S-00001-of-0000N.gguf> --mmproj <mmproj.gguf> --out Swift-FN-IQ3_S.basalt
```

IQ3_S has about 40% less error than IQ3_XXS (KLD 0.145 vs 0.240, from the model card). **4-bit (NVFP4) was rejected on 64 GB:** more accurate (KLD ~0.07), but 18% of experts spill to SSD and decode drops to 47 tok/s. Worth revisiting on 96 to 128 GB RAM.

## 4. Basalt Config

Start from [`basalt/basalt_home.example.json`](../../basalt/basalt_home.example.json) for the full 7-model RTX 4090 profile (`home` 2x 512K/1M, `home-uncensored`, `qwen4-swarm` 6x 256K, `qwen4-swarm-32k` 8x 32K, `qwen4-micro` 8x 16K, `qwen3.8-flash-next` 256K, and `qwen3.8-flash-next-uncensored` 256K, with cyber cvec `project:12-29` and per-model `idle-unload` timers of `1200 s` / `600 s`), or [`basalt/qwen4-swift.example.json`](../../basalt/qwen4-swift.example.json) for a minimal 2-model setup.

Core 3-alias serving layout (`server.port` must match `cluster.localPorts.llm`, 8081 on an orchestrator):

```json
{
  "version": 2,
  "models": [
    {
      "resident-experts": true,
      "vram-reserve-mib": 1536,
      "model": "C:/Users/<you>/llm/basalt-models/ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP.basalt",
      "alias": "home",
      "gpu": "0",
      "max-context": 1048576,
      "kv": "int8",
      "vision": "dynamic",
      "reasoning-effort": "low",
      "spec": 8,
      "mtp-window": 32768
    },
    {
      "resident-experts": true,
      "vram-reserve-mib": 1536,
      "model": "C:/Users/<you>/llm/basalt-models/ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP-swarm.basalt",
      "alias": "qwen4-swarm",
      "gpu": "0",
      "max-context": 262144,
      "parallel": 6,
      "kv": "int8",
      "vision": "dynamic",
      "reasoning-effort": "low",
      "spec": 8,
      "mtp-window": 32768
    },
    {
      "resident-experts": true,
      "vram-reserve-mib": 800,
      "expert-profile-save": "C:/Users/<you>/llm/basalt-models/swift-iq3s-learned.prof",
      "conversation-cache-disk-mib": 51200,
      "conversation-cache-dir": "C:/Users/<you>/llm/basalt-models/conv-cache",
      "model": "C:/Users/<you>/llm/basalt-models/Swift-FN-IQ3_S.basalt",
      "alias": "qwen3.8-flash-next",
      "gpu": "0",
      "kv": "int8",
      "max-context": 131072,
      "kv-resident": 32768,
      "vision": "dynamic",
      "reasoning-effort": "none"
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8081,
    "allowed-host": ["*"]
  }
}
```

Replace the `<you>` paths. The learned expert profile (`expert-profile-save`) improves which Swift experts stay in VRAM over the first few sessions. Vision image reads take 1.1 s for the first image and 0.11 s after.

## 5. Point the Kit at It

In `config.json`:

```json
"strata": {
  "engine": "basalt",
  "basalt": {
    "root": "C:\\Users\\<you>\\llm\\basalt_ada",
    "config": "C:\\Users\\<you>\\llm\\basalt-models\\basalt_home.json",
    "exe": "",
    "args": [],
    "cudaPath": "C:\\Users\\<you>\\llm\\cuda-redist\\cuda-13.x",
    "venvScripts": "C:\\Users\\<you>\\llm\\basalt_venv\\Scripts",
    "anyModelName": true
  }
}
```

- Put `llm._exampleStrataTier` first in `llm.tiers`. Its `processMatch` already recognizes Basalt's processes, so the supervisor counts Basalt's VRAM as its own instead of treating it like a game.
- Re-run `install.ps1` to register the `HomeLLM Strata` task for your user.
- **Gateway aliases:** `config.example.json` wires `qwen4-35b-a3b` -> `home`, `qwen4-35b-a3b-swarm` -> `qwen4-swarm`, `qwen3.8-flash-next` -> `qwen3.8-flash-next`, and `qwen4-cleanup` -> `home` (`effort: "low"`, `minMaxTokens: 512`).
- **Switching back to Strata:** set `strata.engine` to `"strata"` and run `.\status.ps1 -Mode none` followed by `.\status.ps1 -Mode auto`. Both installs stay intact.

## 6. 256K Swift Context on 64 GB RAM (Direct NVMe Parking)

When running Swift 1.5 at full 256K context (`"max-context": 262144`) on 64 GB RAM, set `"kv": "int8"`, `"kv-resident": 32768`, and in `engine`: `"conversation-cache-disk-direct": true`, `"conversation-cache-disk-mib": 51200`, and `"conversation-cache-dir"` on an NVMe drive. Leave `conversation-cache-min-free-mib` at its default **2560 (2.5 GB)**. `conversation-cache-disk-chunk-mib` (default 8, range 1 to 1024) sets the direct write staging buffer.

- **Why direct parking matters:** Basalt parks idle conversations on disk so switching back skips a full prefill. Unpatched, it copies the entire conversation state into RAM first (~17.8 MB per 1K tokens, or 4.3 GB at 244K) and only parks if that much RAM is free above the 2.5 GB floor. At 256K on 64 GB only 5 to 5.6 GB is free, so chats above ~110K could not park (`skip parking (snapshot 4345 MiB exceeds available budget)`) and switching back cost a 38 s re-read. `conversation-cache-disk-direct` streams KV through one 8 MiB buffer (admission needs only ~118 MB plus the buffer), produces identical cache files, and yields to arriving requests.
- **Measured (RTX 4090, 64 GB, PCIe 4.0 NVMe):** a 244K conversation parks in 2.1 s and restores in 1.2 to 1.4 s (vs 38 s). A 59K chat restores in 0.9 s (vs 8.9 s). Recall hit 5/5 after restore, lowest free RAM stayed at 6.9 GB in the test (5.9 GB in daily use), and decode stayed unchanged (128 / 132 / 129 tok/s at 1.7K / 125K / 244K). Follow-ups in the same conversation take 0.2 s.
- **Keep `conversation-cache-min-free-mib` >= 2560:** lowering it eats the physical RAM margin Windows needs while Basalt memory-maps the model file.
- **Rejected: smaller `resident-budget-gib` (39.5 -> 36.7 -> 34.9 GiB):** raised idle free RAM, but long prompts pulled experts through a memory-mapped view that grew back into RAM, driving free RAM under load down to 2.6 to 2.9 GB and cutting 244K decode from 125 to 118 tok/s.
- **Without direct parking:** stay at 128K on 64 GB RAM (as in the multi-model Qwen4 + Swift profile), or upgrade to 96 GB+ RAM.

## Gaming

A game or Apollo/Sunshine stream start unloads Basalt automatically (tested: Basalt gone within 12 s, 4090 back to 1.1 GB used). While the game runs, `gateway.py` sends small non-tool chats to the RTX 3080 worker and holds agent/tool requests until Basalt reloads after the game plus `upgradeDelaySec` ([README > Gaming and Unloading](../../README.md#gaming-and-unloading)).

## Caveats

- A fork of a fork: upstream merges can break Ada fallbacks. Rebuild and re-test after `git pull`, and re-apply `0001-any-model-name.patch` if you use it.
- Basalt's Windows notes apply: a display-attached GPU can hit Windows TDR timeout (raise `TdrDelay`), and large pages require the "Lock pages in memory" user right.
- No `/v1/decision`: keep Jev decisions on the RTX 3080 worker ([README > Jev decisions on a worker](../../README.md#jev-decisions-on-a-worker)).
- At 256K Swift on 64 GB RAM, free RAM sits around 5.9 to 6.9 GB. Keep other heavy RAM workloads off the desktop while Swift is loaded.
