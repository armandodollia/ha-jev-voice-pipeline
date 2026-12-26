# basalt_ada (RTX 40-series, Ada / sm_89)

[README](../../README.md) · [Benchmarks](../BENCHMARKS.md#qwen4-and-swift-on-basalt) · [Splash (Apple Silicon)](splash.md) · [Basalt (Blackwell)](basalt.md) · [Strata](strata.md) · [Strata-HotRod](hotrod.md)

[Basalt](https://github.com/jesdga95/basalt) is Blackwell-only upstream. [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.11.0-ada.3`) and [Ex3c4Def/basalt_ada](https://github.com/Ex3c4Def/basalt_ada) (`fork_4090`) port it to Ada (RTX 4090, `sm_89`). [armandodollia/basalt_ada](https://github.com/armandodollia/basalt_ada) (`main` / `ada-home-0.11.0-ada.3`) carries this kit's production **v0.11.0-ada.3** build (built on CachyOS Linux with CUDA 13.5, `io_uring` + `O_DIRECT`, `-DBASALT_HOST_TUNE=native`, and `-DBASALT_MODELS="qwen4exp;mistral5;deepseek41;museglimmer"`, plus `+700 MHz` real VRAM OC via `nvidia-vram-oc.service`). It serves **CodeAgent-v3** (`home`, `CodeAgent-v3-IQ4NL-MTP.basalt` with `10.73 GiB` `IQ4_NL` PLE table + `ple-io: ram`, 22 slots, `vram-reserve-mib: 512`, 4 GiB RAM + 50 GiB disk conversation cache; plus `home-batch`, 32 slots, `int8`, `spec: 0`, `ple-io: ram`), **Muse Glimmer 1.5 30B Heretic NVFP4** (`muse-glimmer-1.5` `8x 512K` / auto-1M via `muse-glimmer-1.5-1m`, 4 GiB RAM + 50 GiB disk cache + `muse-glimmer-1.5-swarm` `22x 64K`), **Mistral 5 Nano 95B-A7B Unbound MXFP4** (`mistral5-nano` `512K` fast default / auto-1M via `mistral5-nano-1m` + `mistral5-nano-vision` `256K` on-demand Pixtral, with `expert-profile` + `ram-reserve-mib: 1024`), and on-demand explicit overnight **DeepSeek-V4.1-Flash-1214 Abliterated EXL3 2.28bpw** (`deepseek-v4.1-flash`, 1M text, DSpark `spec: 6`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, `prompt-replay: true`), with Linux RAM model parking (`model-cache-mib: 28672`).

![Basalt-Ada v0.11.0-ada.3 Tuning Rundown](../assets/basalt-ada-0110-ada3-tuning-benchmarks.png)

| Setting | Value |
|---|---|
| GPU | RTX 40 (sm_89). Tested on an RTX 4090 24 GB (`+700 MHz` real VRAM OC: `11201 MHz` P0 / `10951 MHz` CUDA P2) |
| OS | **CachyOS Linux** (`znver4`, `nvidia-open 620.85.02`, `O_DIRECT` + `io_uring`, Linux `idle-sleep` + `model-cache-mib: 28672` RAM model parking). Windows also tested earlier |
| RAM | 64 GB DDR5 tested |
| Disk | **28.5 GiB** for `CodeAgent-v3-IQ4NL-MTP.basalt` (repacked from `55.9 GiB` BF16 PLE -> `10.73 GiB` `IQ4_NL` PLE), **17.98 GiB** for `Muse-Glimmer-1.5-30B-Heretic-NVFP4.basalt`, **55.2 GiB** for `Mistral-5-Nano-Uncensored-MXFP4.basalt`, **349 GiB** for `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` (241.2 GiB for `UD-IQ1_M`), plus 50 GB NVMe conversation caches on a cool Gen4 NVMe (`ext4`/`XFS`, see [Pack placement](#pack-placement-ssd-temperature)) |
| Toolchain | Linux: GCC 13+, CMake 3.30+, Ninja, CUDA 13.5 toolkit, `uv`, FFmpeg 9 runtime libs (for video input). Windows: VS 2022 C++, CUDA 13, CMake, Ninja |
| Measured CodeAgent-v3 (0.11.0-ada.3, CachyOS) | `home` (`CodeAgent-v3-IQ4NL-MTP`, `ple-io: ram`, `22x`, `spec: 8`, `vram-reserve-mib: 512`): **307.8 tok/s** live solo (`ttft=0.1s`, `36 GiB` RAM used / `26 GiB` free, zero low-RAM warnings; earlier `0.10.0` `BF16` direct I/O: **249 tok/s** solo, **760 med / 810 peak** decode on 14.3K clusters), `idle-sleep: 300s`. `home-batch` (`32x`, `int8`, `spec: 0`, `ple-io: ram`): **806 med / 870 peak** decode (**311.4 E2E**, +9%) on 14.3K clusters, **765 tok/s** on <4K prompts, `idle-sleep: 180s` |
| Measured Muse Glimmer 1.5 30B Heretic NVFP4 (0.11.0-ada.3, CachyOS) | Fits **100% in 24 GB VRAM** (3.0s cold load; parks in RAM at `25.2 GiB` under `model-cache-mib: 28672`). 1-slot warm (`--kv nvfp4 --spec 16`): **104.6 t/s conv / 383.6 t/s struct** (98.3% accept) / **73.0 t/s prose** / **1,927 t/s** pp16k. Live HTTP: **219.0 t/s** agg at 8x 512K (`muse-glimmer-1.5`), **291.9 t/s** agg at 22x 64K `fp8` `--spec 0` (`muse-glimmer-1.5-swarm`). Vision + FFmpeg 9 video |
| Measured Mistral 5 Nano MXFP4 (0.11.0-ada.3, CachyOS + OC) | **`512K` default (`mistral5-nano`, `expert-profile` + `ram-reserve-mib: 1024`):** **220.3 t/s conv / 1,064 t/s struct / 219.7 t/s prose** (`basalt-bench`, `ada.3`), 9.1s cold load; auto-promoted >420K tokens to **`1M` (`mistral5-nano-1m`):** **131 t/s conv / 262 t/s struct** (`0.10.0`). `max-running: 1`, `idle-sleep: 180s` |
| Measured DeepSeek-V4.1-Flash-1214 EXL3 2.28bpw (0.11.0-ada.3, CachyOS + `-mtune=native`) | **`spec: 6`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, `prompt-replay: true`, `ram-reserve-mib: 1024`:** mirrored sweep **28.0 t/s conv / 84.3 t/s struct / 30.9 t/s prose / 58.1 t/s weighted** (+8.6% weighted and +19.2% struct over `spec: 3`; `spec: 8` clamped to 6; earlier Stage 2 long-ctx warm **33.4-35.2 t/s**, 70-74% VRAM hit, 0 loops across 147.7K tokens, `tariff_amendments` 4000/4000; [full sweep](../BENCHMARKS.md#basalt-ada-v0110-ada3-tuning-rundown-spec-sweep-gcc-pgo-abba-iq4_nl-ple-repack-and-model-parking-december-26-2026)), `kv: fp8`, `1M` context, `max-running: 1`, `script-filter: "auto"`, `idle-sleep: 180s` |
| API | OpenAI and Anthropic, `bin/basalt serve --config /home/<you>/llm/basalt_home.json` (`systemd` `basalt.service` with `BASALT_ANY_MODEL_NAME=1`) |

## Production build: 0.10.0 (`main` / `ada-home-0.10.0`)

Rebased onto `KurrynDev13/Basalt-Ada` `v0.10.0-ada.1` plus `host_pin_one_card()` from `Ex3c4Def/basalt_ada` `fork_4090` (lifts Windows WDDM's 50% RAM / 24x VRAM pinning cap on single-card machines, pinning 25/29 Mistral 5 Nano layers in host VMM and cutting SSD spill from 3.4 GiB to 2.0 GiB). Upstream `v0.10.0` natively handles direct disk conversation parking (`conversation-cache-disk-mib`), so the old custom `conversation-cache-disk-direct` patch is dropped. The custom `/v1/decision` endpoint patch is also dropped (PS5 `PS5LM` handles `/v1/decision`).

- **Mistral 5 Nano 95B-A7B (`mistral5-nano` + `mistral5-nano-vision`):** converted from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` v2 into a single 55.1 GiB MXFP4 `.basalt` pack (`kv: fp8` beats `int8` by +9.1% warm on the 4090). Text requests use `mistral5-nano` (`max-context: 1048576`, `max-running: 1`, vision off, zero KV pre-reservation hit vs 256K). Image requests auto-promote in `gateway.py` to `mistral5-nano-vision` (`256K`, `vision: "dynamic"`, own `conversation-cache-dir`), avoiding 3.11 GiB of page-locked vision RAM during text coding.
- **Why `max-running: 1` for Mistral 5 Nano:** testing `max-running: 2` on `v0.10.0` at `1M`, `524K`, `256K`, and `128K` (even 1,000-token prompts with 3.86 GiB free RAM and 0 RAM guard warnings) crashes the `mistral5` engine with exit code 1 as soon as the second slot starts prefill. Keeping `max-running: 1` is rock-solid.
- **Why `home` (`CodeAgent-v3`) stays `gvs5h-daily` default:** `mistral5-nano` leaves ~3.2 to 4.4 GiB free OS RAM on a 64 GB desktop (with `ram-reserve-mib: 3072`), whereas `home` leaves **32.2 GiB** free OS RAM across 22 concurrent slots.
- **On-demand experimental overnight DeepSeek-V4.1-Flash-1214 (`deepseek-v4.1-flash`):** converted from `etemiz/DeepSeek-V4.1-Flash-1214-uncensored-GGUF` (`UD-IQ1_M`, itself quantized from `benthecarman`'s 1214 release) into a single **241.2 GiB** `.basalt` pack on cool NVMe (`kv: fp8`, `max-context: 1048576`, `max-running: 1`, DSpark `spec: 3`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, `idle-sleep: 180`). Note that `Xylolabs` `IQ2_XXS` uses a `Q2_K` Engram table that `deepseek41` in `v0.10.0` rejects (it requires `IQ4_NL`, `Q5_K`, `Q6_K`, `MXFP4`, or `MXFP8`). **Live quality gate note:** while pinned KV prefix reuse works cleanly on `0.10.0` (99.43% hit, 4.5x prefill speedup from 16.87s to 3.71s), live probes on `UD-IQ1_M` + `route-tail-skip=3` failed OpenAI tool calling (0/2 emitted) and hit zero-width-space `</think>` repetition loops at `max`/`xhigh`. Keep `deepseek-v4.1-flash` gated as `auto_selectable: false`, `supports_tools: false`, `overnight_only: true` in `cluster_catalog.json` until a higher-fidelity quant or router config passes live verification.

### Inherited CodeAgent-v3 (`home`) notes (since 0.7.3)

1. **One Basalt entry for every CodeAgent-v3 name.** `basalt_home.example.json` has a single `home` entry (`max-running: 22`, up to 1M context per slot from a shared elastic int8 KV, `spec: 8` MTP). The gateway sends `qwen4-35b-a3b`, `-swarm`, `-micro`, `-swarm-32k` and the legacy `-uncensored` names all as Basalt model `home`. Separate aliases for the same pack made Basalt load separate copies and swap between them (80 to 412 s each time).
2. **`max-running`, not `parallel`.** 0.7.3 refuses `parallel` (`--parallel is not an engine flag`). The `qwen4exp` engine allows up to 64 slots (`kMaxBatchSlots`). 22 was the fastest count in a sweep from 8 to 30 ([slot count sweep](../BENCHMARKS.md#4090-slot-count-sweep)). Above that, total decode drops, mostly because the MTP verify window holds 256 rows (`kVerifyMaxT`) and each slot uses up to 9 rows with `spec: 8`, so past ~28 active slots a step splits into two verify passes.
3. **Experts stay on the GPU at every slot count tried (8 to 30).** 0.7.3 caps the elastic KV at ~16.4 GiB and keeps all experts in VRAM (`loaded 14.7GiB cuda0=13.8GiB ram=0.9GiB`). The older `v0.5.7`-based build with `parallel: 8` at 1M context planned KV for 96.9 GiB and pushed 9.4 GiB of experts to RAM, which cut decode to 25 to 70 tok/s per stream. If you run the older build, keep `parallel` at 2 for 1M context.
4. **BF16 attention K/V is served natively.** The CodeAgent-v3 GSQ-RCO pack keeps `attn_k`/`attn_v` at BF16. 0.7.3 reads them through its BF16 GEMV in decode and the BF16 product in prefill, so the older build's BF16 K/V patch is not needed.
5. **Tool-call booleans come back as JSON booleans** (`"on": false`). The older build returned `"False"` strings.
6. **Thinking-loop guard for repeated phrases** (commit `7997f6d11`). 0.7.3 only ended a thinking loop when one token repeated. The guard from the older build also ends a phrase of 2 to 32 tokens repeating back to back.
7. **Reasoning effort:** the Qwen4 template knows `xhigh`, `high` and `low` (`off` disables thinking). The server default stays `low`, and clients and the gateway send the level per request ([README > Reasoning effort by task](../../README.md#reasoning-effort-by-task)).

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

When building for Qwen4, Mistral 5 Nano, DeepSeek V4.1 Flash, and Muse Glimmer 1.5 together, pass `-DBASALT_MODELS="qwen4exp;mistral5;deepseek41;museglimmer"` (or omit `-DBASALT_MODELS` to build all supported architectures).

## 3. Models

### Default: CodeAgent-v3 (Qwen4 35B-A3B, `IQ3_XXS` GSQ-RCO, BF16 attention K/V)

Private-AI-US `Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO` (`IQ3_XXS`). It is already abliterated, so no control vector is needed. Convert the GGUF + mmproj into a `.basalt` pack with MTP weights (`CodeAgent-v3-BF16-MTP.basalt`, ~60 GB) and keep its `attn_k`/`attn_v` at BF16 (`--compat-bf16`). IQ3_XXS is the only quant of this fine-tune, and ISTA's GSQ-RCO IQ3_XXS scores 100.2% of BF16, so a bigger quant would not buy accuracy and would not fit.

It replaced ThinkingCap as the default 35B coding model after an isolated bench ([Benchmarks > CodeAgent-v3 on Basalt 0.7.3](../BENCHMARKS.md#codeagent-v3-on-basalt-073-december-2026)). Every Qwen4 alias points at this one pack through the single `home` entry, while `gvs5h-auto` escalates hard coding and reasoning tasks (`needs_125b=true`) to Swift 1.5 125B (`xhigh`).

### On-demand: Swift 1.5 Flash-Next (`IQ3_S`)

Download the Swift 1.5 Flash-Next IQ3_S GGUF (both shards) and its mmproj from [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), then convert it:

```powershell
python tools/convert/convert.py --gguf <IQ3_S-00001-of-0000N.gguf> --mmproj <mmproj.gguf> --out Swift-FN-IQ3_S.basalt
```

IQ3_S has about 40% less error than IQ3_XXS (KLD 0.145 vs 0.240, from the model card). **4-bit (NVFP4) was rejected on 64 GB:** more accurate (KLD ~0.07), but 18% of experts spill to SSD and decode drops to 47 tok/s. Worth revisiting on 96 to 128 GB RAM.

## 4. Basalt Config

Start from [`basalt/basalt_home.example.json`](../../basalt/basalt_home.example.json), the production CachyOS `v0.11.0-ada.3` (`-mtune=native`) profile with 9 aliases, Linux `idle-sleep`, and `model-cache-mib: 28672` RAM model parking: `home` (`CodeAgent-v3-IQ4NL-MTP`, `ple-io: ram`, `max-running: 22`, `vram-reserve-mib: 512`, up to 1M elastic KV, 4 GiB RAM + 50 GiB disk conversation cache, `idle-sleep: 300`), `home-batch` (`CodeAgent-v3-IQ4NL-MTP`, `ple-io: ram`, `max-running: 32`, `int8`, `spec: 0`, `vram-reserve-mib: 512`, `idle-sleep: 180`), `mistral5-nano` (`1x 512K` fast default, `fp8` KV, `ram-reserve-mib: 1024`, opt-in `expert-profile`, auto-promoted >420K tokens to `mistral5-nano-1m` `1x 1M`), `mistral5-nano-vision` (`1x 256K`, `vision: "dynamic"`), `deepseek-v4.1-flash` (`1x 1M`, `fp8` KV, DSpark `spec: 6`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, `prompt-replay: true`, `script-filter: "auto"`), `muse-glimmer-1.5` (`8x 512K`, `nvfp4` KV, DFlash-2 `spec: 16`, 4 GiB RAM + 50 GiB disk cache, `vision: "dynamic"`, auto-promoted >420K tokens to `muse-glimmer-1.5-1m` `1x 1M`), and `muse-glimmer-1.5-swarm` (`22x 64K`, `fp8` KV, `spec: 0`, text-only).

Replace the `<you>` paths and keep `server.port` matched to `cluster.localPorts.llm` (`8081`). The learned expert profile (`expert-profile-save`) improves which Swift experts stay in VRAM over the first few sessions. Vision image reads take 1.1 s for the first image and 0.11 s after.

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
- **Gateway aliases:** every Qwen4 name (`qwen4-35b-a3b`, `-swarm`, `-micro`, `-swarm-32k`, the legacy `-uncensored` names, `qwen4-cleanup` with `effort: "low"`) goes to Basalt model `home`. `mistral5-nano` (`1x 1M` text) and `mistral5-nano-vision` (`1x 256K` on-demand vision) serve Mistral 5 Nano 95B-A7B, which `gvs5h-auto` auto-escalates to when PS5 flags `needs_apex=true` plus hard coding or hard reasoning. `deepseek-v4.1-flash` (`1x 1M` text, `spec: 0`) serves DeepSeek-V4.1-Flash-1214 Uncensored UD-IQ1_M for explicit overnight runs (`gvs5h-overnight`) and is excluded from `gvs5h-auto` / `gvs5h-daily` warm-reuse.
- **Switching builds:** stop Basalt (supervisor override `none`), swap `strata-serve`'s release folder and the config's `max-running` / `parallel` key together (each build refuses the other's), then release the override.
- **Switching back to Strata:** set `strata.engine` to `"strata"` and run `.\status.ps1 -Mode none` followed by `.\status.ps1 -Mode auto`. Both installs stay intact.

## 6. Historical Note: 256K Swift Context on 64 GB RAM (Direct NVMe Parking, pre-0.10.0)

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
- With `mistral5-nano` loaded on 64 GB RAM, free OS RAM sits around **3.2 to 4.4 GiB** (`ram-reserve-mib: 3072`). Keep `home` (`CodeAgent-v3`, 32.2 GiB free RAM) for `gvs5h-daily` and desktop multitasking.
