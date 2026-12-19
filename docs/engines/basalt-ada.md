# basalt_ada (RTX 40-series, Ada / sm_89)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#qwen4-and-swift-on-basalt) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Basalt](https://github.com/jesdga95/basalt) is Blackwell-only upstream. [Ex3c4Def/basalt_ada](https://github.com/Ex3c4Def/basalt_ada) (branch `fork_4090`) ports it to the RTX 4090 (sm_89) with fallback kernels for what Ada lacks (TMA, clusters, FP4 MMAs). [armandodollia/basalt_ada](https://github.com/armandodollia/basalt_ada) carries this kit's production build on top of it. Since December 16, 2026 that is **0.7.3** on branch `ada-home` serving **CodeAgent-v3** (an abliterated Qwen4 35B-A3B coding fine-tune) for every Qwen4 name.

| Setting | Value |
|---|---|
| GPU | RTX 40 (sm_89). Tested on an RTX 4090 24 GB |
| OS | Windows (tested here). Linux builds are untested by us |
| RAM | 64 GB tested |
| Disk | ~60 GB for `CodeAgent-v3-BF16-MTP.basalt`, ~82 GiB for `Swift-FN-IQ3_S.basalt`, plus 50 GB NVMe conversation cache. **Keep the packs on an SSD that stays cool** (see [Pack placement](#pack-placement-ssd-temperature)) |
| Toolchain | Visual Studio 2022 C++ tools, CUDA 13 toolkit (no-admin redistributable tree works), CMake 3.24+, Ninja, Python 3.10+ with Basalt's `requirements.txt` |
| Measured CodeAgent-v3 (0.7.3) | **~172 tok/s per stream** at 2 streams, ~107 at 4, ~65 at 8 (~520 aggregate). All experts on the GPU (13.8 GiB), KV capped at ~16.4 GiB. Loads in 16 to 45 s from a cool NVMe |
| Measured Swift IQ3_S (256K) | **146 tok/s** decode near empty, **125.4 tok/s** at 256K context. Loads in 101 s from a cool NVMe (540 s from a throttling one) |
| API | OpenAI and Anthropic, `bin\basalt.exe serve --python <release>\.venv\Scripts\python.exe --config <json>`, host/port from the config's `server` block |

## Production build: 0.7.3 (`ada-home`)

1. **One Basalt entry for every CodeAgent-v3 name.** `basalt_home.example.json` has a single `home` entry (`max-running: 22`, up to 1M context per slot from a shared elastic int8 KV, `spec: 8` MTP). The gateway sends `qwen4-35b-a3b`, `-swarm`, `-micro`, `-swarm-32k` and the legacy `-uncensored` names all as Basalt model `home`. Separate aliases for the same pack made Basalt load separate copies and swap between them (80 to 412 s each time).
2. **`max-running`, not `parallel`.** 0.7.3 refuses `parallel` (`--parallel is not an engine flag`). The `qwen4exp` engine allows up to 64 slots (`kMaxBatchSlots`). 22 was the fastest count in a sweep from 8 to 30 ([slot count sweep](../BENCHMARKS.md#4090-slot-count-sweep)). Above that, total decode drops, mostly because the MTP verify window holds 256 rows (`kVerifyMaxT`) and each slot uses up to 9 rows with `spec: 8`, so past ~28 active slots a step splits into two verify passes.
3. **Experts stay on the GPU at every slot count tried (8 to 30).** 0.7.3 caps the elastic KV at ~16.4 GiB and keeps all experts in VRAM (`loaded 14.7GiB cuda0=13.8GiB ram=0.9GiB`). The older `v0.5.7`-based build with `parallel: 8` at 1M context planned KV for 96.9 GiB and pushed 9.4 GiB of experts to RAM, which cut decode to 25 to 70 tok/s per stream. If you run the older build, keep `parallel` at 2 for 1M context.
4. **BF16 attention K/V is served natively.** The CodeAgent-v3 GSQ-RCO pack keeps `attn_k`/`attn_v` at BF16. 0.7.3 reads them through its BF16 GEMV in decode and the BF16 product in prefill, so the older build's BF16 K/V patch is not needed.
5. **Tool-call booleans come back as JSON booleans** (`"on": false`). The older build returned `"False"` strings.
6. **Thinking-loop guard for repeated phrases** (commit `7997f6d11`). 0.7.3 only ended a thinking loop when one token repeated. The guard from the older build also ends a phrase of 2 to 32 tokens repeating back to back.
7. **Reasoning effort:** the Qwen4 template knows `xhigh`, `high` and `low` (`off` disables thinking). The server default stays `low`; clients and the gateway send the level per request ([README > Reasoning effort by task](../../README.md#reasoning-effort-by-task)).

The `v0.5.7`-era work (1M recall, 6-slot `G=8` batching fix, tool-call repair, direct NVMe parking for 256K Swift) is described in [Earlier Basalt Ada builds](../BENCHMARKS.md#earlier-basalt-ada-builds-on-the-4090) and still applies to Swift.

## Pack placement (SSD temperature)

Basalt reads n-gram (PLE) rows from the pack with direct I/O on every decode window, and the GPU waits on those reads at layer 1. On the test desktop the system SSD (an SPCC M.2) sits next to the 4090, heats past its 75 C first throttle stage under load, and then stalls random 4K reads for ~100 ms (p50 98 ms, p99 298 ms at QD16, 196 reads/s). Decode fell from ~170 to 30 to 60 tok/s per stream 15 to 35 minutes into steady load and stayed there until the model was reloaded. The GPU showed 96 to 99% util at only 127 to 149 W, because it was spin-waiting on the host. A profile showed every stage unchanged except the layer-1 wait (1.2 ms healthy, 18 to 66 ms throttled).

Moving the packs to a second NVMe that stays cooler fixed it: 15 minutes and 141 requests at 4 streams with no decay (lowest 85 tok/s per stream), and a later 2-hour run at 8 to 11 streams held ~57 tok/s per stream. Loads also got faster (v3 16 s vs 582 s, Swift 101 s vs 540 s). If decode slows down over time with high GPU util and low power, check the drive temperature before blaming the engine.

## 1. Get the Fork

```powershell
git clone https://github.com/armandodollia/basalt_ada
cd basalt_ada
git apply <kit>\basalt\patches\0001-any-model-name.patch   # optional: any model name reaches the default alias
```

The production branch is `ada-home` (0.7.3 plus this kit's ports). Build it into its own release folder (for example `releases\qwen4-073`) with that folder's `.venv`, and keep the previous release folder untouched as the rollback. The older `v0.5.7`-based BF16 K/V build is branch `releases/qwen4-bf16-kv`. The earlier single-commit direct-parking branch is [`conv-cache-disk-direct`](https://github.com/armandodollia/basalt_ada/tree/conv-cache-disk-direct).

## 2. Build for sm_89

Copy [`basalt/build_ada_local.bat`](../../basalt/build_ada_local.bat) into the checkout, set its `CUDA`, `VENV`, and `VCVARS` paths, and run it. It configures CMake with `-DCMAKE_CUDA_ARCHITECTURES=89` into `build-ada` and ends with `BUILD OK` in `build_local.log`. Executables land in `bin\`.

When building for both Qwen4 and Swift Flash-Next, make sure your `-DBASALT_MODELS` list includes Qwen4 as well as `qwen4exp` (or omit `-DBASALT_MODELS` to build all supported architectures).

## 3. Models

### Default: CodeAgent-v3 (Qwen4 35B-A3B, `IQ3_XXS` GSQ-RCO, BF16 attention K/V)

Private-AI-US `Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO` (`IQ3_XXS`). It is already abliterated, so no control vector is needed. Convert the GGUF + mmproj into a `.basalt` pack with MTP weights (`CodeAgent-v3-BF16-MTP.basalt`, ~60 GB) and keep its `attn_k`/`attn_v` at BF16 (`--compat-bf16`). IQ3_XXS is the only quant of this fine-tune, and ISTA's GSQ-RCO IQ3_XXS scores 100.2% of BF16, so a bigger quant would not buy accuracy and would not fit.

It replaced ThinkingCap and Swift 1.5 as the apex coding model after an isolated bench ([Benchmarks > CodeAgent-v3 on Basalt 0.7.3](../BENCHMARKS.md#codeagent-v3-on-basalt-073-december-2026)). Every Qwen4 alias points at this one pack through the single `home` entry.

### On-demand: Swift 1.5 Flash-Next (`IQ3_S`)

Download the Swift 1.5 Flash-Next IQ3_S GGUF (both shards) and its mmproj from [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), then convert it:

```powershell
python tools/convert/convert.py --gguf <IQ3_S-00001-of-0000N.gguf> --mmproj <mmproj.gguf> --out Swift-FN-IQ3_S.basalt
```

IQ3_S has about 40% less error than IQ3_XXS (KLD 0.145 vs 0.240, from the model card). **4-bit (NVFP4) was rejected on 64 GB:** more accurate (KLD ~0.07), but 18% of experts spill to SSD and decode drops to 47 tok/s. Worth revisiting on 96 to 128 GB RAM.

## 4. Basalt Config

Start from [`basalt/basalt_home.example.json`](../../basalt/basalt_home.example.json), the production 0.7.3 profile: one CodeAgent-v3 `home` entry (`max-running: 22`, up to 1M per slot, `idle-unload: 1200`) plus the two on-demand Swift entries (`qwen3.8-flash-next`, `qwen3.8-flash-next-uncensored`, 256K, `idle-unload: 600`). [`basalt/qwen4-swift.example.json`](../../basalt/qwen4-swift.example.json) is a minimal 2-model setup.

The layout below is the older `v0.5.7` multi-alias form, kept for that build (`parallel` instead of `max-running`). `server.port` must match `cluster.localPorts.llm`, 8081 on an orchestrator:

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
    "root": "C:\\Users\\<you>\\llm\\basalt_ada\\releases\\qwen4-073",
    "config": "C:\\Users\\<you>\\llm\\basalt-models\\basalt_home.json",
    "exe": "",
    "args": ["--python", "C:\\Users\\<you>\\llm\\basalt_ada\\releases\\qwen4-073\\.venv\\Scripts\\python.exe"],
    "cudaPath": "C:\\Users\\<you>\\llm\\cuda-redist\\cuda-13.x",
    "venvScripts": "C:\\Users\\<you>\\llm\\basalt_venv\\Scripts",
    "anyModelName": true
  }
}
```

- Put `llm._exampleStrataTier` first in `llm.tiers`. Its `processMatch` already recognizes Basalt's processes, so the supervisor counts Basalt's VRAM as its own instead of treating it like a game.
- Re-run `install.ps1` to register the `HomeLLM Strata` task for your user.
- **Gateway aliases:** every Qwen4 name (`qwen4-35b-a3b`, `-swarm`, `-micro`, `-swarm-32k`, the legacy `-uncensored` names, `qwen4-cleanup` with `effort: "low"`) goes to Basalt model `home`. `qwen3.8-flash-next` goes to Swift and is only picked by `gvs5h-auto` when the prompt names Swift or 125B.
- **Switching builds:** stop Basalt (supervisor override `none`), swap `strata-serve`'s release folder and the config's `max-running` / `parallel` key together (each build refuses the other's), then release the override.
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

- Keep the packs off a drive that throttles near the GPU ([Pack placement](#pack-placement-ssd-temperature)).
- On the 6-seed codebench, 0.7.3 at `high` scored 80/108 against 89/108 for the older build (paired p=0.11), while `xhigh` scored 87/108. Logit agreement between the builds is 98% top-1 (KL 0.011), the same size as the older build's own spec 0 vs spec 8 difference, so no numerical cause was found.
- A fork of a fork: upstream merges can break Ada fallbacks. Rebuild and re-test after `git pull`, and re-apply `0001-any-model-name.patch` if you use it.
- Basalt's Windows notes apply: a display-attached GPU can hit Windows TDR timeout (raise `TdrDelay`), and large pages require the "Lock pages in memory" user right.
- No `/v1/decision`: keep Jev decisions on the PS5 or a worker ([README > Jev decisions on PS5 or a worker](../../README.md#jev-decisions-on-ps5-or-a-worker)).
- At 256K Swift on 64 GB RAM, free RAM sits around 5.9 to 6.9 GB. Keep other heavy RAM workloads off the desktop while Swift is loaded.
