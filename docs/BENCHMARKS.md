# Benchmarks

[README](../README.md) · [Swarm & cluster benchmarks](SWARM_BENCHMARKS.md) · [basalt_ada](engines/basalt-ada.md) · [Splash (Apple Silicon)](engines/splash.md) · [Basalt (Blackwell)](engines/basalt.md) · [Strata](engines/strata.md) · [Strata-HotRod](engines/hotrod.md)

Recorded runs for this voice pipeline and its local model stack. Voice accuracy counts expected fields and confidence gates. "Action on fallback" counts a selected device action on an input labeled `other`. Replays sent scoring requests and did not actuate devices. Each table lists its own case count because the suites grew over time.

## Current stack at a glance (December 2026)

| Role / route | Machine & runtime | Model / quant | Key measured result | Details |
|---|---|---|---|---|
| **SwarmBoard & 95B frontier solvers** | 4090 + M5 Pro + 3080 + PS5 | `nano-solo` default (`mistral5-nano`), opt-in `gvs5h-nano-swarm32k` / `gvs5h-nano-audit` | `nano-solo` **76/76 (100%)** Suite 4 in 55.3m (frontier default); historical `gvs5h-nano-swarm32k` **80/80 (100%)** Suite 6 in 168.3m (post-R3 Suite 4 57/76 in 132.5m -> opt-in / verify-fail fallback) | [Swarm benchmarks](SWARM_BENCHMARKS.md) |
| **4090 default chat & coding** | RTX 4090 (CachyOS, +700 MHz VRAM OC), `basalt_ada` `0.11.0-ada.3` | `CodeAgent-v3-IQ4NL-MTP` (`home`, 10.73 GiB `IQ4_NL` PLE + `ple-io: ram`, 22 slots, `vram-reserve-mib: 512`, `spec: 8`, 4 GiB RAM + 50 GiB disk cache, `idle-sleep: 300s`) | **307.8 tok/s** live solo (`ttft=0.1s`, 26 GiB free RAM; earlier `0.10.0` direct I/O: 249 solo, **760 med / 810 peak** decode on 14.3K clusters), **87/108** codebench `xhigh`, 38/40 tools | [v0.11.0-ada.3 tuning](#basalt-ada-v0110-ada3-tuning-rundown-spec-sweep-gcc-pgo-abba-iq4_nl-ple-repack-and-model-parking-december-26-2026) |
| **4090 bulk batch alias** | RTX 4090 (CachyOS, +700 MHz VRAM OC), `basalt_ada` `0.11.0-ada.3` | `CodeAgent-v3-IQ4NL-MTP` (`home-batch` / `qwen4-35b-a3b-batch`, `ple-io: ram`, 32 slots, `int8`, `spec: 0`, `vram-reserve-mib: 512`) | **806 med / 870 peak** decode (**311.4 E2E**, +9%) on 14.3K JSON clusters; **765 tok/s** on <4K prompts (vs 472 on `spec=8`) | [basalt_ada](engines/basalt-ada.md) |
| **4090 mid-tier dense 30B** | RTX 4090 (CachyOS), `basalt_ada` `0.11.0-ada.3` | `Muse-Glimmer-1.5-30B-Heretic-NVFP4` (`8x 512K` / auto-1M + `22x 64K` swarm, DFlash-2 `spec: 16`, 4 GiB RAM + 50 GiB disk cache, vision+video) | **104.6 conv / 383.6 struct** 1-slot, **219 t/s** agg at 8x 512K, **291.9 t/s** agg at 22x 64K; Suite 4 `glimmer-solo` **75/76** (17.6m) & **76/76 (100%)** (18.7m) across 2 runs (**151/152 = 99.3%**) | [Swarm benchmarks](SWARM_BENCHMARKS.md) |
| **4090 frontier 95B MoE** | RTX 4090 (CachyOS), `basalt_ada` `0.11.0-ada.3` | `Mistral-5-Nano-95B-A7B-Unbound-MXFP4` (`mistral5-nano` `512K` fast / auto-1M >420K + `256K` Pixtral vision, `expert-profile` + `ram-reserve-mib: 1024`) | **220.3 conv / 1,064 struct / 219.7 prose t/s** (`basalt-bench` on `ada.3`); sustained Suite 4 **75/76** in 44.2m at 158 t/s, 0 loops (prior OpenUncensored **76/76** & **80/80** Suite 6) | [Swarm benchmarks](SWARM_BENCHMARKS.md) |
| **4090 overnight 763B MoE** | RTX 4090 (CachyOS), `basalt_ada` `0.11.0-ada.3` (`-mtune=native`) | `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl` (`1x 1M`, `fp8`, `spec: 6`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, `prompt-replay: true`) | **58.1 weighted / 84.3 struct / 28.0 conv t/s** (`spec: 6` mirrored sweep, +8.6% weighted / +19.2% struct vs `spec: 3`); warm long-ctx **33.4-35.2 t/s**, **0 loops** across 147.7K tokens, `tariff_amendments` **4000/4000**; **explicit/overnight only** (`supports_tools: false`) | [v0.11.0-ada.3 tuning](#basalt-ada-v0110-ada3-tuning-rundown-spec-sweep-gcc-pgo-abba-iq4_nl-ple-repack-and-model-parking-december-26-2026) |
| **M5 Pro node** | Apple M5 Pro 24 GiB, **Splash 1.8.1** + DFlash2 | `CodeAgent-v3` `IQ3_XXS` (`1m` default / `512x2`, **15G cap**, `nvfp4`, text-only) | **116.7 tok/s** peak on `1m` (`nvfp4` 93.8 live median vs `int8` 85.5), 260K prefill in 130 s then 77 tok/s, `m5_max_lanes: 1` | [Apple Silicon M5 Pro](#apple-silicon-m5-pro-splash-181-24-gib-unified-ram) |
| **3080 6-profile Strata worker** | RTX 3080 10 GiB + **64 GiB RAM**, **Strata v0.2.37** | `CodeAgent-v3` (`strata-q4-lite 0.1.89`, `STRATA_BATCH_DF2=1`) + `mistral5-3080` Compact 1M (`strata-nemochonk 0.1.88`, CPU vision) | `qwen4-3080` `1m` default: **200-236 tok/s**; `256k`: **244 cold / 286 warm tok/s**; `64k`: **193.5-251 tok/s**; `micro` 8x: **167+ tok/s**; `mistral5-3080` Compact 1M: **50.2-61.8 tok/s** (3,100 t/s 4K pp) | [Strata](engines/strata.md) |
| **PS5 dedicated decisions & router** | PlayStation 5, **PS5LM** (`decision_seqs=64`) | `Gemma 4 E4B QAT UD-Q4_K_XL` (tuned) | **143/143** HA voice eval (341 ms), paired 60-prompt 1-call `gvs5h-auto` classifier: **60/60** `is_trivial`, **60/60** `ui_visual`, **59/60** (98.3%, 0 FN) `hard_coding` at **269.8 ms** median vs 353.0 ms concurrent 2-call (**1.31x** faster) | [Live decision route](#live-decision-route) |
| **Control-plane voice (STT + TTS)** | Steam Deck (Linux), Wyoming Whisper + Piper | `faster-whisper` + `piper` | **715 ms** E2E voice pipeline latency, always-on independent of gaming PCs | [Historical 20-Arm Milestone & Voice](#4-historical-20-arm-milestone-ps5-decisions-and-control-plane-voice) |

![December 2026 Cluster Benchmarks (CachyOS 4090 Basalt 0.11.0-ada.3 + 64GB 3080 + M5 Pro + PS5)](assets/gvs5h-dec2026-cluster-benchmarks.png)

![Basalt-Ada v0.11.0-ada.3 Tuning Rundown: Spec Sweep, GCC PGO ABBA, IQ4_NL PLE Repack & Model Parking](assets/basalt-ada-0110-ada3-tuning-benchmarks.png)

![GVS5H 4-Machine Local Cluster Complete Benchmark Report](assets/gvs5h-complete-cluster-benchmarks.png)

![DeepSeek V4.1 Flash on Basalt v0.11.0-ada.1..ada.3 Long-Context Routing, Anti-Loop & Spec Sweep](assets/deepseek-v41-basalt-011-routing-benchmarks.png)

## DeepSeek dynamic vision

On December 26, 2026, the RTX 4090 ran DeepSeek V4.1 Flash 1214 EXL3 2.28bpw on Basalt Ada 0.11.0-ada.3 with 1M context, FP8 KV and DSpark spec 6. The same pack served text and images. With `"vision": "dynamic"`, Basalt borrows GPU space from cached experts to encode images and returns it afterward.

| Gateway request | Basalt decode (tokens/s) | End-to-end seconds |
|---|---|---|
| Text, vision off | 17.6, 17.5, 20.3 | 11.31, 11.61, 10.22 |
| Text, dynamic vision | 18.6, 22.5, 27.4 | 10.32, 8.78, 7.09 |
| Text after three images | 22.6 | 8.45 |

Each text pass started with an unmeasured warm-up, then three matched CPU cache locality prompts capped at 160 output tokens with reasoning off. The final text check used a different prompt on the same topic. Basalt restarted between passes and had more RAM available for experts in the second pass. These samples show no observed text slowdown, but they can't isolate the effect of the vision setting.

Three different 640×480 PNGs each used 206 image tokens. Basalt logged 489, 476 and 478 ms for media processing. Time to first token was 5.4, 4.7 and 4.8 seconds. The gateway returned complete answers in 6.87, 5.93 and 6.05 seconds. DeepSeek correctly read MX724, JK518 and TZ936 and identified the red circle, blue square and green triangle. This checks simple printed text and shapes only.

## Basalt-Ada v0.11.0-ada.3 Tuning Rundown: Spec Sweep, GCC PGO ABBA, IQ4_NL PLE Repack and Model Parking (December 26, 2026)

Hardware: RTX 4090 (24 GB VRAM, `+700 MHz` OC) + Ryzen 7 7800X3D + 62 GiB DDR5 RAM on CachyOS Linux, `armandodollia/basalt_ada` `v0.11.0-ada.3` (`27adf9667`, `-DBASALT_HOST_TUNE=native`, CUDA 13.5).

### 1. DeepSeek-V4.1-Flash `spec` 3 vs 6 vs 8 (mirrored `3 -> 6 -> 8 -> 8 -> 6 -> 3`)

Measured with `basalt-bench -t conv,struct,prose --seed 1` on `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` (`--kv fp8 --max-context 1048576 --vram-reserve-mib 0 --ram-reserve-mib 1024 --draft-experts 32 --route-prior 0.1 --route-tail-skip 3 --prompt-replay`, 138 RAM experts/layer + 24 VRAM copies/layer):

| `spec` | `conv` (runs / mean) | `prose` (runs / mean) | `struct` (runs / mean) | Weighted mean |
|---|---:|---:|---:|---:|
| `3` | 26.54, 26.21 (**26.38 t/s**) | 31.33, 32.47 (**31.90 t/s**) | 70.69, 70.77 (**70.73 t/s**) | **53.45 t/s** |
| **`6` (live winner)** | 28.08, 27.94 (**28.01 t/s**, +6.2%) | 30.25, 31.46 (**30.86 t/s**, -3.3%) | 85.19, 83.44 (**84.32 t/s**, +19.2%) | **58.06 t/s (+8.6%)** |
| `8` (clamped to 6) | 27.86, 28.09 (**27.98 t/s**) | 31.50, 30.12 (**30.81 t/s**) | 84.91, 83.75 (**84.33 t/s**) | **58.23 t/s (+8.9%)** |

### 2. GCC PGO vs Stock (`BASALT_HOST_TUNE=native`) ABBA (`stock -> pgo -> pgo -> stock`)

`llvm-bolt` was not installed. GCC PGO (`BASALT_PGO=GENERATE` -> trained on Mistral 5 Nano + DeepSeek -> `BASALT_PGO=USE`) showed ~0% net on Mistral 5 and +0.5% to +1.6% on DeepSeek, all inside run-to-run / draft-acceptance spread, so the clean 4-model stock binary was kept:

| Model / Fixture | Stock (A1, A2 / mean) | PGO (B1, B2 / mean) | Delta | Notes |
|---|---:|---:|---:|---|
| Mistral 5 `conv` (`spec=4`) | 218.6, 221.9 (**220.25**) | 215.2, 217.9 (**216.55**) | -1.68% | Slightly lower draft acc on PGO |
| Mistral 5 `struct` (`spec=4`) | 1018.3, 1064.4 (**1041.35**) | 1064.9, 1065.9 (**1065.40**) | +2.31% | Stock A1 draft-len outlier (14.52 vs 17.13) |
| Mistral 5 `prose` (`spec=4`) | 218.9, 220.5 (**219.70**) | 217.6, 229.3 (**223.45**) | +1.71% | PGO B2 acc spike (50.8% vs 44.7-46.0%) |
| DeepSeek `conv` (`spec=6`) | 27.2, 26.8 (**27.00**) | 27.9, 27.2 (**27.55**) | +2.04% | Output-length drift (972/1050 vs 841/812 tok) |
| DeepSeek `struct` (`spec=6`) | 85.6, 84.9 (**85.25**) | 85.0, 86.4 (**85.70**) | +0.53% | Cleanest (identical 6,461 tok, 99.4% acc) |
| DeepSeek `prose` (`spec=6`) | 31.2, 30.6 (**30.90**) | 31.5, 31.3 (**31.40**) | +1.62% | Within spread |

### 3. `CodeAgent-v3` PLE Repack (`BF16` -> `IQ4_NL`) and `model-cache-mib: 28672`

- `CodeAgent-v3-BF16-MTP.basalt` (`55.92 GiB`) carried a **38.15 GiB BF16** n-gram (PLE) table, so enabling `"ple-io": "ram"` hit 59/62 GiB RAM, tripped the 2048 MiB low-RAM guard, and caused a 40.5 s OOM-collision swap.
- Repacking `per_layer_token_embd.weight` to `IQ4_NL` via Basalt's `model_sections.iq4_nl` shrank the pack to **`28.50 GiB`** (`-27.42 GiB`; `10.73 GiB` PLE table, 17/17 sections SHA-256 verified). With `"ple-io": "ram"`, `home` uses `36 GiB` / `26 GiB` free RAM with zero low-RAM warnings and runs **307.8 tok/s** live solo (`ttft=0.1 s`).
- With `"model-cache-mib": 28672` on Linux: `home` on `ple-io: direct` (`26.0 GiB`) parks in RAM in 1.0 s and wakes in **2.1 s** (5.7x faster than a 12.0 s cold load); with `IQ4_NL` + `ple-io: ram` (`36.6 GiB` total), `muse-glimmer-1.5` (`25.2 GiB`) parks in RAM instead while `home` cold-loads in 12 to 14 s.

## DeepSeek V4.1 Flash on Basalt 0.11.0-ada.1: Long-Context Routing and Anti-Loop Sweep (December 24, 2026)

Hardware: RTX 4090 (24 GB VRAM, `+700 MHz` OC) + 64 GB DDR5 RAM on CachyOS Linux, `armandodollia/basalt_ada` `v0.11.0-ada.1` (`08a0a6a7a`, built with `-DBASALT_HOST_TUNE=native` and CUDA 13.5), serving `DeepSeek-V4.1-Flash-1214-EXL3-2.280bpw-abl.basalt` (349 GB on Gen4 NVMe, 10,480 experts / 96.5 GiB spilled to SSD, `kv: fp8`, `1M` context, `temperature=1.0`, `top_p=0.95`, `presence_penalty=0.15`).

Earlier runs with `route-tail-skip: 2` and `spec: 8` hit 42 to 47 tok/s raw decode, but dropping ranks 2 to 5 (up to 4 of 6 routed experts whenever off-GPU) caused two real repetition loops (`rrule` ran to 278K tokens before cancellation, `unified_patch` looped) and ~2x token bloat on passing runs (54 to 65K tokens vs 30 to 32K with tail-skip off). Turning tail-skip off eliminated loops but cut decode to 18.5 to 19.3 tok/s.

### Stage 1 and 1b: Cold 42,443-Token Sweep (14 Configs, 2,048 High-Effort Tokens)

Every config ran from a fresh model swap with an identical 42,443-token prompt (~89 s prefill, 467 to 485 tok/s) and 2,048 high-effort tokens. Zero loops triggered in any run.

| Config | `spec` | `route-prior` | `route-tail-skip` | Cold decode (tok/s) | VRAM hit | SSD miss | Draft acc / dl |
|---|---:|---:|---:|---:|---:|---:|---|
| **`s3_p10_skip3` (live winner)** | **3** | **0.1** | **3** | **26.0** | **59.7%** | **5.1%** | **71% / 2.1** |
| `s6_p10_skip3` | 6 | 0.1 | 3 | 25.5 | 56.8% | 5.5% | 75% / 2.2 |
| `s6_p10_skip4` | 6 | 0.1 | 4 | 22.2 | 51.6% | 6.6% | 79% / 2.3 |
| `s6_p15_skip5` | 6 | 0.15 | 5 | 21.8 | 63.5% | 5.2% | 72% / 1.8 |
| `s3_p10_skip4` | 3 | 0.1 | 4 | 20.9 | 55.0% | 6.5% | 75% / 2.0 |
| `s6_p10_skip5` (~0 KLD ref) | 6 | 0.1 | 5 | 20.8 | 56.6% | 5.5% | 74% / 2.0 |
| `baseline_s3_p10_off` (prev live) | 3 | 0.1 | off | 19.2 | 56.6% | 6.6% | 73% / 2.0 |
| `s6_p10_off` | 6 | 0.1 | off | 19.2 | 47.8% | 7.4% | 83% / 2.4 |
| `s3_p10_skip5` | 3 | 0.1 | 5 | 19.0 | 50.7% | 7.4% | 77% / 2.2 |
| `exact_s3_skip5` | 3 | off | 5 | 17.5 | 44.7% | 8.3% | 75% / 2.1 |
| `s0_p10_skip5` (no drafter) | 0 | 0.1 | 5 | 17.0 | 62.8% | 5.8% | off |
| `s0_p10_off` (no drafter) | 0 | 0.1 | off | 16.2 | 61.0% | 6.0% | off |
| `exact_s0_skip5` (no drafter) | 0 | off | 5 | 16.0 | 56.1% | 6.6% | off |
| `exact_s3_off` (zero lossy flags) | 3 | off | off | 14.9 | 46.2% | 9.7% | 77% / 2.0 |

- **Keep DSpark on:** disabling drafting (`spec: 0`) reclaimed 2.41 GiB of VRAM and raised VRAM hit rate to 61 to 63%, but losing the 2.0 to 2.4x speculative token multiplier dropped decode by 2.0 to 3.8 tok/s.
- **Cold vs warm:** long prefills empty the VRAM copy slots and refill them during decode, so 2K-token cold probes read ~30% lower than steady-state warm decode.

### Stage 2: Warm Long-Context Head-to-Head (`skip=3` vs `skip=5`, Max Effort)

Both configs ran full unconstrained `max` effort (`max_tokens=80000`) on `tariff_amendments` (17.5K prompt: full customs tariff prose plus 64 amending orders, graded against 4,000 hidden cases) and `jq_engine` (16.3K prompt), checked with both Basalt's phrase-loop guard and `gvs5h-local`'s streaming repetition detector.

| Config | Task | Tokens | Warm decode | Wall time | VRAM hit | SSD miss | Loops | Hidden grade |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`spec=3, prior=0.1, skip=3`** | `tariff_amendments` | 67,707 | **35.2 tok/s** | **33.4 min** | **74.2%** | **2.8%** | **0** | **4000/4000 pass** |
| `spec=6, prior=0.1, skip=5` | `tariff_amendments` | 66,106 | 23.4 tok/s | 48.9 min | 57.4% | 5.0% | 0 | 4000/4000 pass |
| **`spec=3, prior=0.1, skip=3`** | `jq_engine` | 80,000 (cap) | **33.4 tok/s** | **41.4 min** | **70.4%** | **2.7%** | **0** | cap reached |
| `spec=6, prior=0.1, skip=5` | `jq_engine` | 80,000 (cap) | 22.3 tok/s | 61.1 min | 59.1% | 5.1% | 0 | cap reached |

- **Result:** `spec: 3, draft-experts: 32, route-prior: 0.1, route-tail-skip: 3` ran **50% faster** than `skip=5` (saving 15.5 min on `tariff_amendments` and 19.7 min on `jq_engine`, peaking at 49.4 tok/s warm) and **~1.8x faster** than `skip` off (~19 tok/s), with zero loops across 147,707 generated tokens, no token bloat (+2.4% vs `skip=5`), and 4000/4000 hidden accuracy. Locked in as the live `deepseek-v4.1-flash` config in [`basalt/basalt_home.example.json`](../basalt/basalt_home.example.json).

## Machines

| Machine | CPU | GPU | Memory | Runtime |
| --- | --- | --- | --- | --- |
| Linux / Steam Deck control plane | AMD Custom APU 0405 | AMD RDNA 2 iGPU | 16 GiB unified | Always-on Linux control plane: `gateway.py` + shared `gvs5h_routing.py` / `cluster_catalog.json`, `router.py`, `decision_profile.py`, Wyoming Whisper/Piper, `stt_http.py`, `ha_relay.py`, `rebble_asr_server.py`, `tsdproxy`, `llm-monitor` PWA |
| 4090 desktop (always-on Linux node) | AMD Ryzen 7 7800X3D | NVIDIA RTX 4090, 24 GiB (+700 MHz VRAM OC, 450 W) | 64 GiB DDR5 | **CachyOS Linux**, CUDA 13.5 (`nvidia-open 620.85.02`, `O_DIRECT`/`io_uring`). `basalt_ada` `0.11.0-ada.3` (`-mtune=native`) on `:8081` (9 aliases + `idle-sleep` + `model-cache-mib: 28672`) + `homellm-status.service` on `:8089` |
| 3080 worker | AMD Ryzen 7 5800X | NVIDIA RTX 3080, 10 GiB | **64 GiB DDR4** | Windows (`High performance`), CUDA 13. **Strata `v0.2.37`** on Gen4 SN850X (6-profile auto-swap: `1x 1M` default / `1x 256K` / `2x 64K` / `4x 32K` / `8x 16K` Qwen4 + `1x 1M` `mistral5-3080` Compact + CPU vision) + `game-watch-3080.ps1` |
| Mac | Apple M5 Pro | 20-core Apple GPU | 24 GiB unified | macOS. Splash `1.8.1` (Metal + DFlash2, `15G` cap, `nvfp4`, text-only, `1m` default / `512x2` via `:8096`) |
| PlayStation 5 | AMD Zen 2 8-core | AMD RDNA 2 iGPU | 16 GiB unified | `PS5LM` dedicated `/v1/decision` node (`Gemma 4 E4B QAT`, `decision_seqs=64`, f16 KV) |

## CodeAgent-v3 on Basalt 0.7.3 (December 2026)

Every machine now runs Private-AI-US `Qwen4-35B-A3B-Abliterated-CodeAgent-v3-GSQ-RCO`: a BF16-attention MTP pack on the 4090 and `IQ3_XXS` on the M5 Pro and 3080. It's already abliterated, so the cyber control vector is gone. The 4090 runs it on `basalt_ada` 0.7.3 (branch `ada-home`) as a single `home` entry.

### Why CodeAgent-v3 (isolated bench, 4090)

The bench has 18 coding and terminal tasks (each checked by tests or by the resulting files) and 40 tool-calling cases, 2 samples per task here.

| Model | Code + terminal | Tools | Median time per task |
|---|---|---|---|
| **CodeAgent-v3 BF16-attn MTP** (Basalt) | **31/36** | **39/40** | **~19 s** |
| CodeAgent-v3 Q8_0 attention (Basalt) | 26/36 | 38/40 | about 2.5% faster than BF16 |
| Swift 1.5 Flash-Next 125B `IQ3_S` (Basalt) | 29/36 | 36/40 | ~193 s |

After the later Hardcore 10-way (76 hidden assertions) and Overnight Ultra-Hard (60 clean assertions) benchmarks showed 35B capping out at 78.9% while Swift 1.5 hit 96.1% to 100%, `gvs5h-auto` was updated to auto-escalate to Swift 1.5 125B (`xhigh`) when PS5 flags `needs_125b=true` plus hard coding or hard reasoning, while `gvs5h-daily` stays zero-swap 35B ([Swarm benchmarks](SWARM_BENCHMARKS.md)).

### Codebench, 6 seeds (108 runs per row)

Same 18 tasks, 6 samples each (fixed seeds per sample, temperature 0.6, top-p 0.95, top-k 20), 2 requests at a time. "Old build" is the pre-0.7.3 Basalt with a BF16 attention patch. It ran `parallel 8` at 1M context, which put 9.4 GiB of experts in system RAM, hence its slow streams. p-values are paired (same task and seed) against the old build.

| Run | Pass | Coding | Terminal | Median time | Tokens (median) | p vs old |
|---|---|---|---|---|---|---|
| Old build, `high` | **89/108** | 64/72 | 25/36 | 46 s | 2,670 | |
| 0.7.3 `high`, pack on throttling SSD | 78/108 | 57/72 | 21/36 | 19 s | 2,601 | 0.035 |
| 0.7.3 `xhigh`, pack on throttling SSD | 76/108 | 54/72 | 22/36 | 21 s | 3,142 | |
| 0.7.3 `high`, pack on cool SSD | 80/108 | 57/72 | 23/36 | 85 s* | 2,648 | 0.11 |
| **0.7.3 `xhigh`, pack on cool SSD** | **87/108** | 62/72 | 25/36 | 96 s* | 2,992 | **0.83** |

\* The two cool-SSD runs ran at the same time (4 streams), so their times aren't comparable with the other rows. No run hit the token limit. The `xhigh` run on the throttling SSD had 8 request errors, counted as fails.

`xhigh` against `high` on the cool SSD is 87 vs 80 (p = 0.28). That isn't conclusive on its own, but it closes the gap to the old build, and `xhigh` costs about 13% more tokens. The gateway uses `xhigh` only for hard coding prompts (see [README: Reasoning effort by task](../README.md#reasoning-effort-by-task)).

| Task | Old build | 0.7.3 high (hot SSD) | 0.7.3 xhigh (hot SSD) | 0.7.3 high (cool SSD) | 0.7.3 xhigh (cool SSD) |
|---|---|---|---|---|---|
| lru_ttl | 6/6 | 6/6 | 4/6 | 6/6 | 6/6 |
| expr_eval | 4/6 | 3/6 | 5/6 | 5/6 | 6/6 |
| toposort_cycle | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| csv_parse | 5/6 | 2/6 | 1/6 | 2/6 | 1/6 |
| semver_sort | 4/6 | 6/6 | 4/6 | 4/6 | 6/6 |
| bisect_debug | 6/6 | 5/6 | 6/6 | 5/6 | 6/6 |
| token_bucket | 6/6 | 5/6 | 6/6 | 5/6 | 6/6 |
| bank_deadlock | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| dijkstra_path | 6/6 | 6/6 | 5/6 | 5/6 | 6/6 |
| roman_strict | 6/6 | 5/6 | 6/6 | 5/6 | 6/6 |
| cron_next | 5/6 | 4/6 | 2/6 | 4/6 | 3/6 |
| largest_logs | 6/6 | 6/6 | 5/6 | 6/6 | 6/6 |
| json_pointer_patch | 4/6 | 3/6 | 3/6 | 4/6 | 4/6 |
| sort_photos | 4/6 | 2/6 | 4/6 | 3/6 | 5/6 |
| count_5xx | 5/6 | 4/6 | 3/6 | 4/6 | 4/6 |
| git_pickaxe | 6/6 | 5/6 | 5/6 | 5/6 | 6/6 |
| fix_wc_script | 3/6 | 2/6 | 2/6 | 3/6 | 3/6 |
| merge_env | 1/6 | 2/6 | 3/6 | 2/6 | 1/6 |

A logit comparison between the two builds on the same prompts matched the top-1 token 98% of the time (KL 0.011), which is noise level. Tools bench: old build 39/40, 0.7.3 38/40. 0.7.3 also returns real JSON booleans in tool arguments, where the old build returned `"False"` strings.

### Speed and the SSD temperature problem

0.7.3 keeps all experts on the GPU (13.8 GiB) and caps KV at about 16.4 GiB (shared by all slots).

| Concurrent streams | Decode per stream |
|---|---|
| 2 | 172 tok/s |
| 4 | ~107 tok/s |
| 8 to 11 | ~57 tok/s |

At first, decode fell from ~170 to 30-60 tok/s per stream after 15 to 35 minutes of load and stayed there until the model was reloaded. Stock memory clocks and cancelling requests in bulk didn't change it. The cause was the boot SSD: Basalt reads n-gram rows from the pack on every decode window, the GPU waits for them at layer 1, and that M.2 drive sat next to the 4090 and throttled above 75 C (1,591 hours of throttling over its life). With the packs on a cooler NVMe drive, the speed held for 2 hours and load times dropped:

| Pack | Load from throttling SSD | Load from cool SSD |
|---|---|---|
| CodeAgent-v3 BF16-MTP | 582 s | 16 to 45 s |
| Swift 1.5 Flash-Next `IQ3_S` | 540 s | 101 s |

### Routing, Home Assistant and agent checks

- **Hard coding classifier** (PS5 decision model, yes/no, threshold 0.7): 18/18 test prompts, about 0.5 s, runs in parallel with routing. End to end through the gateway, an everyday prompt got `high` and a hard coding prompt got `xhigh`.
- **Home Assistant decisions** on the Deck router after the switch: 41/41 on the live eval. The HA chat fallback answered 3/3 questions correctly on CodeAgent-v3.
- **Hermes `execute_code` task** on CodeAgent-v3: 6 runs, all 15/15 checks, 50 to 177 s each.
- **loopwatch** ([plugin](../clients/hermes-plugins/loopwatch)): replayed against 5 real fix runs with 0 false alarms, stopped 3 of 3 synthetic loops (at tool calls 12, 7 and 10), and stopped a live polling loop at call 7.

### 4090 slot count sweep

Run during a real firmware-mapping batch (the S9 map: JSON-only clusters, ~7K-token prompts, `minimal` effort), restarting Basalt mid-wave at each count. "Decode" is Basalt's summed decode rate. "E2E" is the batch's own clusters-per-hour converted to output tok/s, so it includes prefill, queueing and retries. All counts loaded with `cuda0=13.8GiB ram=0.9GiB` (no expert spill).

Earlier probes, old clocks (4090 undervolt + memory overclock):

| Slots | Prompt / effort | Decode | Notes |
|---|---|---|---|
| 8 | medium | 498 tok/s | 61 tok/s per stream |
| 16 | medium | 535 tok/s | 33 per stream |
| 16 | ~4K tokens, minimal | 438 tok/s | |
| 24 | ~4K tokens, minimal | 661 tok/s | |
| 28 | ~4K tokens, minimal | 680 tok/s | best for short prompts |
| 32 | ~4K tokens, minimal | 573 tok/s | 247 W, requests queued up to 6 deep |

Wave with ~7K-token prompts, old clocks:

| Slots | Decode | E2E |
|---|---|---|
| 30 | 509 | 439 |
| 28 | 599 | 513 |
| 26 | 697 | 604 |
| 25 | 738 | 616 |
| 24 | 734 | 653 |
| 23 | 796 | 670 |

Same wave after going back to stock core voltage and a smaller memory overclock:

| Slots | Decode | E2E |
|---|---|---|
| 21 | 808 | 627 |
| **22** | **820** | **643** |
| 23 | 805 | 620 |
| 28 | ~590 | (requests queued up to 5 deep) |

Results:

- **`max-running: 22`** is the production setting. 21 to 23 are within ~4%, 22 led on both measures on the current clocks.
- The engine cap has to match the batch, not exceed it. 22 batch arms on a 28-slot engine still ran 24 requests at once (escalations and other traffic fill the spare slots) and dropped to 641 decode / 507 E2E (-21%).
- Short prompts tolerated more slots on the old clocks (28 was best at ~4K tokens). On the current clocks, 28 lost 28% decode on ~7K-token prompts.
- The cost of 22 slots: Home Assistant and Hermes requests wait behind a full batch while one runs.
- `minimal` effort on the fast arms (`fast_effort: minimal`, no gate model) used about 7x fewer tokens per cluster than `medium`, with a 100% first-pass rate on this batch.
- The M5 Pro adds little at this scale. Splash on `512x2` runs 103 to 109 tok/s total whether 1, 2 or 4 requests share it, and a 5-lane profile was slower (4 streams 82 tok/s, 5 streams 46), and a second request on `512x2` waits 14 to 34 s for a Splash memory claim, so `m5_max_lanes: 1` caps it at one request. The M5 now runs `1m` (1 lane x 1M) for every model name, and `512x2` only by hand.

The `gvs5h-local` presets follow this: `auto` routes verified compact batches to `cascade-fast-22` (22x 4090 + 1x M5 Pro + 8x 3080, `minimal`, no gate), unverified compact ones to `cascade-32` (same pool, `medium`, PS5 gate), batches up to 56K chars or with tools on to `cascade-28-32k` (22x 4090 + 1x M5 Pro + 4x 3080 32K), and larger ones to `cascade-8`.

## Live decision route

Same 143-case set on the RTX 3080. The E4B bare check used the older production-style prompt profile. The live tuned run used the deployed prompt and transcript normalizer through the router.

| Model / route | Machine | Passed | Median ms | p95 ms | Action on fallback |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B IT UD-Q4_K_XL baseline | 3080 | 142/143 | 190 | 205 | 0 |
| Gemma 4 E4B QAT UD-Q4_K_XL, bare | 3080 | 122/143 | 126 | 129 | 14 |
| Gemma 4 E4B QAT UD-Q4_K_XL, tuned live | 3080 | 143/143 | 144 | 167 | 0 |
| Gemma 4 E4B QAT UD-Q4_K_XL, tuned live (`PS5LM`, `decision_seqs=64`) | PS5 | **143/143** | **341** | - | **0** |

The deployed E4B configuration uses 4K context, 24 decision sequences and f16 KV. After rollout the worker showed 5,629 MiB free with Whisper and Piper healthy. The isolated E4B replay before deployment passed 143/143 at 159 ms p95. The earlier 3080 prompt-only A/B on the 12B scored 63/75 with the original instructions and 75/75 with the immediate-action instructions in both passes. Warm p95 was 211 ms and 210 ms respectively. The original profile chose an action on 12 fallback cases per pass, while the revised profile chose zero.

## Jev and Basalt decision experiments

These rows use the fixed-choice API. Serial and batched Basalt rows came from a separate experiment from the head-to-head and can have different scores even with the same model name.

| Model / scoring | Machine / runtime | Passed | Median s | p95 s | During chat s |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B IT UD-Q4_K_XL head-to-head | 3080 Jev | 46/49 | 0.191 | 0.206 | 0.203 (median) |
| Qwen4 35B-A3B UD-Q4_K_XL head-to-head | 4090 Basalt | 41/49 | 0.852 | 0.872 | 2.094 (median) |
| Qwen4 35B-A3B, serial | 4090 Basalt | 43/49 | 1.447 | - | 2.704 |
| Qwen4 35B-A3B, batched | 4090 Basalt | 43/49 | 0.825 | - | 2.157 |
| Swift Flash-Next IQ3_S, serial | 4090 Basalt | 46/49 | 2.887 | - | 4.844 |
| Swift Flash-Next IQ3_S, batched | 4090 Basalt | 46/49 | 2.174 | - | 3.953 |
| Qwen4 xhigh interpretation plus batched decisions | 4090 Basalt | 39/49 | 2.221 | 2.638 | - |

The initial route replay recorded these totals before the packed-scoring comparison:

| Model | Machine | Passed | Median s | p95 s |
| --- | --- | --- | --- | --- |
| Gemma 4 12B IT | 3080 Jev | 46/49 | 0.194 | 0.216 |
| Qwen4 35B-A3B | 4090 Basalt | 43/49 | 1.451 | 1.464 |
| Swift Flash-Next IQ3_S | 4090 Basalt | 46/49 | 2.833 | 2.853 |

In the original voice survey, the live 12B on the 3080 passed 41/41 saved commands (197 ms median, 208 ms p95) and 5/8 guard commands (194 ms median, 221 ms p95). The Qwen4 xhigh experiment generated a median of 244 tokens before scoring, with 1.379 s median spent on interpretation. Both the delayed-command and multi-action checks still missed. The batched API tests verified field probabilities with more than 20 choices and multi-token labels.

## Gemma candidate runs

All rows below use llama.cpp Jev on CUDA. The E2B and E4B rows use QAT UD-Q4_K_XL. The 12B rows use either QAT Q4_0 or the original IT UD-Q4_K_XL.

| Model / route | Machine | Passed | Median ms | p95 ms | Action on fallback |
| --- | --- | --- | --- | --- | --- |
| 12B QAT, expanded | 4090 | 142/143 | 100 | 113 | 0 |
| 12B QAT, frozen | 4090 | 95/95 | 105 | 116 | 0 |
| E2B, base | 4090 | 65/99 | 64 | 79 | 20 |
| E4B, initial | 4090 | 86/99 | 85 | 100 | 10 |
| E4B, base on frozen set | 4090 | 93/95 | 88 | 102 | 1 |
| E4B, step 48 LoRA | 4090 | 68/95 | 95 | 111 | 0 |
| E4B, examples profile | 4090 | 91/99 | 80 | 100 | 3 |
| E4B, refined profile | 4090 | 94/99 | 82 | 99 | 0 |
| E4B, strict profile | 4090 | 96/99 | 84 | 99 | 0 |
| E4B, final-command profile | 4090 | 99/99 | 83 | 104 | 0 |
| E4B, tuned and isolated | 4090 | 143/143 | 94 | 116 | 0 |
| E4B, tuned with Qwen4 sharing GPU | 4090 | 143/143 | 104 | 1,381 | 0 |
| 12B IT baseline, 99 cases | 3080 | 99/99 | 199 | 214 | 0 |
| 12B IT baseline, frozen | 3080 | 95/95 | 197 | 210 | 0 |
| 12B IT baseline, expanded | 3080 | 142/143 | 199 | 213 | 0 |

The E4B LoRA was trained with MLX on the Mac (726 training examples, 36 validation examples, 80 steps, rank 8 on the last eight layers). That checkpoint had 89/95 exact matches before confidence gates, with 21 correct answers below a gate. A separate 78-case teacher-label batch on fictional devices matched 78/78. No student distillation result is part of this benchmark set.

## Smaller models and alternate runtimes

Jev on the RTX 3080 and Steam Deck used the same E4B checkpoint and tuned replay. Other engines used their individual scoring adapters and the sample sizes shown below.

| Model / route | Machine | Passed | Median ms | p95 ms | Action on fallback |
| --- | --- | --- | --- | --- | --- |
| Gemma E4B + Jev | RTX 3080 | 143/143 | 138 | 145 | 0 |
| Gemma E4B + Jev | Steam Deck Vulkan | 143/143 | 1,662 | 1,702 | 0 |
| Golem / Laya Typed Decisions | Steam Deck Vulkan | 58/143 | 1,639 | 1,721 | 44 |
| Golem / Laya Multilingual | Steam Deck Vulkan | 3/24 | 615 | 637 | 7 |
| LiteRT-LM / Gemma E4B | Mac GPU | 19/24 | 18,051.5 | 21,517 | 0 |
| MNN / Gemma E4B | Mac Metal | 0/8 | 13,504 | 13,821 | 3 |
| Word/character n-gram student | Mac CPU | 56/75 | 0.61 | 0.69 | 4 |
| Word/character n-gram student | 4090 desktop CPU | 56/75 | 3.71 | 16.02 | 4 |
| Gemma E4B + Jev, CPU probe | Steam Deck CPU | 5/5 | 4,090 | 4,722 | 0 |

The n-gram latency rows summarize 300 local calls. The Deck E4B GPU run reached 2,141 MiB available RAM after the test, with Compose running. Laya Typed Decisions and Multilingual stayed above 4,451 MiB and 4,945 MiB available respectively. The Linux MNN wheel lacked OpenCL support, so a second probe used the published native runtime. Incomplete Deck runs:

| Model / runtime | Outcome |
| --- | --- |
| LiteRT-LM / Gemma E2B, Vulkan | 160 s limit reached. Host swap use grew about 1.6 GiB. |
| Golem / Gemma E2B QAT UD-Q4_K_XL, Vulkan | Stopped when host memory stalls rose during startup. |
| MNN / Gemma E2B, native Rusticl OpenCL | Reached ready. Stopped at the sustained memory-stall limit. |

## Voice chat and transcript cleanup

Generation-based voice checks on the RTX 4090 (separate from the fixed-choice decision runs). Rambler samples were timed without a numeric accuracy label. Speech rows used prerecorded test transcripts from an audio check, so the reported time measures model decision generation.

| Model | Workload | Passed or timed | Median s | p95 s |
| --- | --- | --- | --- | --- |
| Qwen4 35B-A3B | saved commands | 40/41 | 0.53 | 0.55 |
| Qwen4 35B-A3B | guard commands | 6/8 | 0.54 | 0.64 |
| Qwen4 35B-A3B | rambler | 8 timed | 0.27 | 0.33 |
| Qwen4 35B-A3B | speech to command | 3/3 | 0.53 | 0.62 |
| Swift Flash-Next IQ3_S | saved commands | 41/41 | 1.47 | 1.58 |
| Swift Flash-Next IQ3_S | guard commands | 5/8 | 1.48 | 1.53 |
| Swift Flash-Next IQ3_S | rambler | 8 timed | 0.55 | 0.84 |
| Swift Flash-Next IQ3_S | speech to command | 3/3 | 1.58 | 2.03 |

## Qwen4 and Swift on Basalt

All runs ran on the RTX 4090. Swift uses the IQ3_S pack. Prompt and decode throughput are server-reported tokens per second. The Qwen4 MTP config advertises 1,048,576 positions with int8 KV. Recall tests below give the exact input size submitted.

| Model | Workload | Input tokens | Prompt tok/s | Decode tok/s | Result |
| --- | --- | --- | --- | --- | --- |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | divisibility | 60 | 401.1 | 223.8 | Strict format mismatch |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | palindromes | 63 | 562.5 | 219.8 | Strict format mismatch |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | number puzzle | 65 | 566.2 | 239 | Strict format mismatch |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | coding trace | 88 | 456.2 | 228.5 | Strict format mismatch |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | tool call | 182 | 1,151.9 | 194.7 | Pass |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | long recall | 129577 | 11,074.7 | 173 | 3/3 recall items |
| Qwen4 35B-A3B UD-Q4_K_XL MTP | long recall | 522805 | 9,256.5 | 121.6 | 3/3 recall items |
| Swift Flash-Next IQ3_S | divisibility | 78 | 79.9 | 107.1 | Pass |
| Swift Flash-Next IQ3_S | palindromes | 81 | 285 | 135.9 | Pass |
| Swift Flash-Next IQ3_S | number puzzle | 83 | 299.2 | 131.8 | Pass |
| Swift Flash-Next IQ3_S | coding trace | 106 | 306.4 | 130.4 | Pass |
| Swift Flash-Next IQ3_S | tool call | 301 | 446.9 | 88.6 | Pass |
| Swift Flash-Next IQ3_S | Daily serving profile | 8204 | 4,368.2 | 82.1 | - |
| Swift Flash-Next IQ3_S | Daily serving profile | 524 | 672.7 | 97.3 | - |

### Qwen4 cold 1M-context recall on Basalt 0.5.7

All runs ran on the RTX 4090 against Basalt 0.5.7 (`1,048,576` max context, `kv=int8`, `spec=8` MTP, `temperature=0`, `seed=1234`, `max_tokens=1536`, `cached_tokens=0`). Each prompt placed five unique hex markers at 1%, 25%, 50%, 75%, and 99% depth.

| Pack | Effort | Prompt tokens | Output tokens | Wall s | TTFT s | Prefill tok/s | Decode tok/s | MTP accepted | Hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock UD-Q4_K_XL-MTP (cold #1) | `xhigh` | 1,046,934 | 733 | 149.80 | 143.97 | 7,308.3 | 125.3 | 461/573 (80.5%) | 5/5 |
| Stock UD-Q4_K_XL-MTP (cold #2) | `xhigh` | 1,046,930 | 503 | 145.23 | 141.33 | 7,446.1 | 128.0 | 318/396 (80.3%) | 5/5 |
| ThinkingCap IQ4_XS-MTP | `xhigh` | 1,046,931 | 236 | 142.86 | 140.11 | 7,512.0 | 84.5 | 156/189 (82.5%) | 5/5 |

### Qwen4 4-way Basalt Ada A/B (`high` vs `xhigh` + 128K cold recall)

All four packs ran on the RTX 4090 with Basalt 0.5.7 (`spec=8` MTP, `kv=int8`, `1,048,576` context, vision enabled, template-aware `high` vs `xhigh` effort fix active). The 8-case suite covers seven short tasks (scheduling reply, divisibility, palindromes, number puzzle, coding trace, dummy tool call, and a dependency bug fix) plus a 29K-token five-marker recall (`temperature=0`, `seed=1234`, `max_tokens=4096`, `cached_tokens=0`). Thinking tokens are retokenized `reasoning_content`.

| Basalt pack (disk size) | Effort | Wall s (short / 29K) | Decode tok/s | 29K prefill tok/s | MTP accepted | Gen / Think tok | Short pass (manual / strict) | 29K recall | Min free RAM / Peak VRAM (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock UD-Q4_K_XL-MTP (35.5 GiB) | `high` | 18.91 (13.99 / 4.92) | 227.7 | 11,167 | 77.9% | 3,427 / 1,489 | 7/7 (6/7*) | 5/5 | 22.3 / 22.5 |
| Stock UD-Q4_K_XL-MTP (35.5 GiB) | `xhigh` | 19.22 (13.73 / 5.49) | 228.9 | 11,405 | 77.2% | 3,606 / 1,859 | 7/7 (7/7) | 5/5 | 19.7 / 22.3 |
| GSQ-RCO IQ3_XXS (27.9 GiB) | `high` | 13.97 (10.33 / 3.64) | 324.5 | 11,954 | 80.2% | 3,338 / 1,418 | 7/7† (6/7*) | 5/5 | 34.8 / 15.7 |
| GSQ-RCO IQ3_XXS (27.9 GiB) | `xhigh` | 15.02 (10.16 / 4.86) | 325.6 | 12,105 | 79.8% | 3,804 / 1,716 | 7/7† (5/7*) | 5/5 | 35.0 / 15.7 |
| ThinkingCap IQ4_XS-MTP (31.5 GiB) | `high` | 14.25 (10.00 / 4.25) | 246.3 | 11,082 | 77.9% | 2,517 / 953 | 7/7 (7/7) | 5/5 | 30.9 / 20.9 |
| ThinkingCap IQ4_XS-MTP (31.5 GiB) | `xhigh` | 14.53 (10.24 / 4.30) | 246.5 | 11,742 | 76.7% | 2,740 / 1,012 | 7/7 (7/7) | 5/5 | 31.0 / 20.9 |
| Sparkle 2.1 IQ4_XS-MTP (31.9 GiB) | `high` | 15.53 (11.23 / 4.30) | 234.5 | 11,177 | 77.4% | 2,718 / 871 | 7/7 (6/7*) | 5/5 | 31.2 / 21.0 |
| Sparkle 2.1 IQ4_XS-MTP (31.9 GiB) | `xhigh` | 16.14 (12.13 / 4.02) | 234.6 | 11,793 | 76.7% | 3,003 / 1,071 | 7/7 (6/7*) | 5/5 | 31.2 / 21.0 |

`*` Formatting-only strict misses where the model wrapped the exact complete edited `requirements.txt` in explanation prose (or omitted `pm` on `GSQ-RCO xhigh` scheduling reply). `†` Manual inspection of `GSQ-RCO IQ3_XXS` also noted two minor 3-bit prose slips not seen on the 4-bit packs (misattributing who could meet Thursday on `high`, and an incorrect side note about `aiofiles` spooling on `xhigh` even though the actual file fix was right).

Cold 128K-token five-marker recall (`xhigh`, `cached_tokens=0`, ~129,400 prompt tokens):

| Basalt pack | Wall s | TTFT s | Prefill tok/s | Decode tok/s | Output tok | MTP accepted | Hits | Min free RAM / Peak VRAM (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock UD-Q4_K_XL-MTP | 15.03 | 11.44 | 11,413.5 | 211.3 | 762 | 76.7% | 5/5 | 15.6 / 22.3 |
| GSQ-RCO IQ3_XXS | 13.20 | 11.11 | 11,749.9 | 302.7 | 636 | 81.7% | 5/5 | 35.0 / 17.0 |
| ThinkingCap IQ4_XS-MTP | 13.56 | 11.06 | 11,793.7 | 223.3 | 562 | 79.6% | 5/5 | 30.9 / 22.2 |
| Sparkle 2.1 IQ4_XS-MTP | 12.05 | 11.02 | 11,874.2 | 209.5 | 222 | 82.4% | 5/5 | 31.1 / 22.1 |

An earlier matched Dec 8 Basalt A/B (`spec=4`, `int8` KV) also measured `GSQ-RCO IQ3_XXS` vs `Stock UD-Q4_K_XL-MTP` up to 523K tokens:

| Context tier (input tokens) | Stock prefill / decode (tok/s) | GSQ-RCO prefill / decode (tok/s) | Recall hits (both) |
| --- | --- | --- | --- |
| 32K tier (30,271) | 11,225 / 215.7 | 11,873 / 304.5 | 3/3 |
| 524K tier (129,577) | 11,603 / 190.3 | 11,860 / 271.6 | 3/3 |
| 524K tier (522,805) | 9,784 / 148.2 | 9,938 / 235.7 | 3/3 |

### Qwen4 fine-tunes on `llama.cpp` b13146 (no MTP)

Same 8-case suite on the RTX 4090 using `llama.cpp` build `13146` (`ade310008`, `--ctx-size 36864 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --fit on --fit-target 1536`, no MTP speculative decoding).

| Model (GGUF quant / size) | Effort | Wall s (short / 29K) | Decode tok/s | 29K prefill tok/s | Gen / Think tok | Short pass (manual / strict) | 29K recall | Min free RAM / Peak VRAM (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock Qwen4 (UD-Q4_K_XL, 36.2 GB) | `high` | 36.63 (24.88 / 11.75) | 122.8 | 3,467 | 3,224 / 1,320 | 7/7 (6/7*) | 5/5 | 27.7 / 22.3 |
| Stock Qwen4 (UD-Q4_K_XL, 36.2 GB) | `xhigh` | 36.70 (23.00 / 13.70) | 122.8 | 3,466 | 3,320 / 1,704 | 6/7 (6/7) | 5/5 | 27.9 / 22.3 |
| Kvark Sparkle 2.1 (IQ4_XS, 32.4 GB) | `high` | 23.69 (18.48 / 5.20) | 140.9 | 7,816 | 2,581 / 830 | 7/7 (6/7*) | 5/5 | 32.1 / 20.7 |
| Kvark Sparkle 2.1 (IQ4_XS, 32.4 GB) | `xhigh` | 24.03 (17.20 / 6.83) | 143.3 | 7,969 | 2,813 / 899 | 7/7 (6/7*) | 5/5 | 31.9 / 20.7 |
| ThinkingCap Qwen4 (IQ4_XS, 32.0 GB) | `high` | 26.56 (19.77 / 6.80) | 142.4 | 7,636 | 2,996 / 1,254 | 7/7 (7/7) | 5/5 | 31.5 / 20.5 |
| ThinkingCap Qwen4 (IQ4_XS, 32.0 GB) | `xhigh` | 22.11 (14.24 / 7.88) | 151.4 | 7,723 | 2,647 / 1,031 | 7/7 (7/7) | 5/5 | 31.8 / 20.5 |
| LeanQwen (Q4_K_M, 36.1 GB) | `high` | 26.46 (17.97 / 8.48) | 165.4 | 7,358 | 3,500 / 1,672 | 7/7 (6/7*) | 5/5 | 31.1 / 21.9 |
| LeanQwen (Q4_K_M, 36.1 GB) | `xhigh` | 22.86 (15.02 / 7.84) | 168.2 | 7,394 | 3,057 / 1,342 | 7/7 (7/7) | 5/5 | 30.8 / 21.9 |

### ThinkingCap Qwen4 dictation cleanup (Rambler + Light, thinking effort sweep)

Tested through the live Tailscale model gateway against `ThinkingCap-Qwen4-35B-A3B-IQ4_XS-MTP.basalt` on the RTX 4090 using the exact FUTO Keyboard `RemoteCleanupBackend` system prompts (11 Rambler + 5 Light multilingual cases across English, Albanian, and Greek: self-corrections, negation, swear retention, prompt-injection resistance, and rambling tangent trimming, `temperature=0.2`, `max_tokens=1024`).

| Effort | Total pass | Rambler | Light | Median ms | p95 ms | Max ms | Mean tokens | Would hit keyboard `max_tokens` cap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `none` | 13/16 | 9/11 | 4/5 | 264 | 321 | 429 | 24.4 | 0/16 |
| `low` | **14/16** | **9/11** | **5/5** | **341** | 1,242 | 1,468 | 93.4 | 2/16 |
| `medium` | 13/16 | 8/11 | 5/5 | 666 | 1,299 | 1,963 | 156.5 | 2/16 |
| `high` | 13/16 | 9/11 | 4/5 | 588 | 1,512 | 1,975 | 147.3 | 3/16 |

`low` won on accuracy (14/16, 5/5 Light) at roughly half the latency of `medium`/`high` (341 ms vs 588-666 ms median). Qwen4's native template only has four levels (`none`, `low`, `high`, `xhigh`), so `medium` maps to `high`. Because FUTO Keyboard's `RemoteCleanupBackend` caps `max_tokens` at `text.length * 2` (~160-190 tokens on short transcripts), the dedicated `qwen4-cleanup` gateway alias sets `effort: "low"` with `minMaxTokens: 512` so thinking tokens never truncate non-English self-corrections.

## Recurrent looping and speculative decoding

All rows ran on the RTX 4090. These are experimental Flash-Next adapter and Swift checkpoints. The first three sets used the Flash-Next reference pack. Started runs with no recorded output are excluded from throughput calculations. "Drafts" is accepted/proposed for MTP where recorded.

### Reference pack, 512-token smoke

| Mode | Case or input tokens | Prompt tok/s | Decode tok/s | Thinking tokens | Drafts | Reasoning result |
| --- | --- | --- | --- | --- | --- | --- |
| stock | 512 | 350.44 | 38.58 | - | - | - |
| one-pass | 512 | 26.36 | 27.04 | - | - | - |
| two-pass | 512 | 17.92 | 17.43 | - | - | - |
| stock, higher cache | 512 | 557.92 | 54.46 | - | - | - |
| one-pass, higher cache | 512 | 31.85 | 35.38 | - | - | - |
| two-pass, higher cache | 512 | 21.08 | 21.09 | - | - | - |
| stock, optimized | 512 | 823.55 | 55.21 | - | - | - |
| one-pass, optimized | 512 | 857.19 | 50.98 | - | - | - |
| two-pass, optimized | 512 | 661.16 | 29.14 | - | - | - |

### Reference pack, long input

| Mode | Case or input tokens | Prompt tok/s | Decode tok/s | Thinking tokens | Drafts | Reasoning result |
| --- | --- | --- | --- | --- | --- | --- |
| stock | 8192 | 968.52 | 68.25 | - | - | - |
| stock | 32768 | 947.29 | 61.2 | - | - | - |
| stock | 130936 | 859.91 | 44.52 | - | - | - |
| two-pass | 8192 | 19.89 | 24.2 | - | - | - |
| two-pass | 32768 | 20.08 | 20.65 | - | - | - |
| two-pass, optimized | 8192 | 774.92 | 38.01 | - | - | - |
| two-pass, optimized | 32768 | 706.29 | 30.05 | - | - | - |
| two-pass, optimized | 130936 | 633.87 | 29.08 | - | - | - |

### Reference pack, reasoning

| Mode | Case or input tokens | Prompt tok/s | Decode tok/s | Thinking tokens | Drafts | Reasoning result |
| --- | --- | --- | --- | --- | --- | --- |
| stock | divisibility | 170.58 | 46.51 | 241 | - | Pass |
| two-pass | divisibility | 20.14 | 20.6 | 435 | - | Pass |
| stock | palindromes | 175.5 | 47.78 | 206 | - | Pass |
| two-pass | palindromes | 21.71 | 20.86 | 212 | - | Pass |
| stock | number-puzzle | 177.38 | 45.68 | 381 | - | Pass |
| two-pass | number-puzzle | 21.75 | 20.63 | 218 | - | Pass |
| two-pass, optimized | divisibility | 123.65 | 30.61 | 424 | - | Pass |
| two-pass, optimized | palindromes | 123.7 | 28.92 | 169 | - | Pass |
| two-pass, optimized | number-puzzle | 138.93 | 30.11 | 247 | - | Pass |

### Swift IQ3_S, loop off, MTP, and two-pass

| Mode | Case or input tokens | Prompt tok/s | Decode tok/s | Thinking tokens | Drafts | Reasoning result |
| --- | --- | --- | --- | --- | --- | --- |
| off | 512 input tokens | 599.53 | 42.39 | - | - | - |
| off | 8192 input tokens | 755.51 | 58.8 | - | - | - |
| off | 32768 input tokens | 729.45 | 42.03 | - | - | - |
| off | 130936 input tokens | 659.69 | 38.87 | - | - | - |
| off | divisibility | 238.1 | 44.15 | 203 | - | Pass |
| off | palindromes | 246.5 | 45.45 | 344 | - | Pass |
| off | number-puzzle | 251.66 | 42.86 | 356 | - | Pass |
| mtp | 512 input tokens | 664.42 | 60.45 | - | 101/111 | - |
| mtp | 8192 input tokens | 750.75 | 70 | - | 86/140 | - |
| mtp | 32768 input tokens | 720.92 | 60.47 | - | 92/131 | - |
| mtp | 130936 input tokens | 650.6 | 50.61 | - | 93/105 | - |
| mtp | divisibility | 236.1 | 63.99 | 404 | 521/643 | Pass |
| mtp | palindromes | 246.14 | 66.95 | 344 | 424/536 | Pass |
| mtp | number-puzzle | 234.82 | 65.44 | 343 | 588/706 | Pass |
| two-pass | 512 input tokens | 633.9 | 30.85 | - | - | - |
| two-pass | 8192 input tokens | 731.53 | 35.29 | - | - | - |
| two-pass | 32768 input tokens | 668.03 | 27.59 | - | - | - |
| two-pass | 130936 input tokens | 603.71 | 25.97 | - | - | - |
| two-pass | divisibility | 179.51 | 28.24 | 352 | - | Pass |
| two-pass | palindromes | 209.1 | 29.57 | 335 | - | Pass |
| two-pass | number-puzzle | 190.99 | 27.81 | 299 | - | Pass |

The long reference run completed 130,936 input tokens in stock and optimized two-pass modes. Before optimization the long two-pass artifact completed the 8,192 and 32,768 token rows. The video smoke fixture verified video input wiring separately from the timed decision and generation workloads.

The older Strata Swift 1.5 IQ3_XXS deployment on the 4090 peaked at 23.7 GB VRAM, loaded in 23 s and measured 115-140 decode tok/s and 2,800-5,400 prompt tok/s across roughly 7K-109K input tokens. The earlier Gemma 12B IT and QAT Q4_0 41-command Jev runs on the 3080 both passed 41/41. The IT profile at 24 decision sequences took about 190 ms per decision and used about 9.4 GB with Whisper.

### Earlier Basalt Ada builds on the 4090

The Swift 1.5 IQ3_S build with direct NVMe parking and 64 GiB RAM measured 146 tok/s near empty context. It measured 133, 128 and 125 tok/s at 125K, 195K and 244K context respectively. Prompt reading at 57K-98K was about 6,600 tok/s and the 244K cold read took 38 seconds. The NVFP4 trial left about 18% of experts on disk and decoded at 47 tok/s. The lower resident-expert budget trial dropped decode at 244K from 125 to 118 tok/s and still failed to park the large conversation. See [basalt-ada.md](engines/basalt-ada.md) for settings.

## Apple Silicon M5 Pro (Splash 1.8.1, 24 GiB unified RAM)

An initial 4-way `Qwen4-35B-A3B` candidate shootout ran on the M5 Pro MacBook Pro (20-core GPU, 24 GiB unified RAM, macOS 26.5.2) with Splash `1.8.0` (`--max-memory 14G`, `--max-context 256K`, `--kv-format nvfp4`, `--idle-release 10m`, `incoai/Qwen4-35B-A3B-DFlash2`). The 6-task suite (`eval/bench_splash_m5.py`) covers strict `response_format: json_schema`, a thread-safe TTL cache coding bugfix (`max_tokens=900`), 2-tool typed function calling, `high` effort math reasoning, 20,132-token 5-marker needle recall, and sustained streaming decode.

| Candidate (disk size) | Experts in RAM (14G cap) | Avg decode | Sustained decode | 20K decode | 20K prefill | JSON schema | Coding (900 cap) | Tool calls | High reason | 20K recall |
| --- | :---: | ---: | ---: | ---: | ---: | --- | --- | :---: | --- | :---: |
| **`ThinkingCap-Qwen4-35B-A3B:IQ3_XXS`** (26.0 GiB) | **49%** | **116.2/s** | **120.8/s** | **109.4/s** | 2,322/s | Pass (97/s) | **Clean stop (716 tok)** | **2/2 (80/s)** | **Pass (563 tok)** | **5/5** |
| `Duckets/Qwen4-35B-A3B-Splash-4bit` MXFP4 (28.4 GiB) | 45% | 106.7/s | 109.8/s | 84.2/s | 2,452/s | Pass (92/s) | Overthought (hit 900) | 2/2 (69/s) | Pass (650 tok) | 5/5 |
| `ThinkingCap-Qwen4-35B-A3B:IQ4_XS` (30.0 GiB) | 36% | 83.8/s | 82.0/s | 86.8/s | 2,256/s | Pass (88/s) | Truncated (hit 900) | 2/2 (51/s) | Pass (669 tok) | 5/5 |
| `mlx-community/Qwen4-35B-A3B-3bit` Affine (23.5 GiB) | 57% | 110.9/s | 87.7/s | 112.9/s | 2,434/s | Fail (wrong risk) | 0 content (hit 900) | 0/2 | Pass (760 tok) | 5/5 |

### Historical 4-Profile Ladder Sweep (`ShortThink-CodeAgent-GSQ-RCO`, `13G` Cap)

Before standardizing on `CodeAgent-v3` with a `15G` cap and single-lane `1m` (`m5_max_lanes: 1`), we tested **Splash `1.8.1`** running **`Private-AI-US/Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-GGUF`** (`--max-memory 13G`, `--kv-format nvfp4`, `--idle-release 10m`, `--offline`, LaunchAgent `ThrottleInterval=2`) with reasoning-effort (`medium` -> `low`) and `thinking_token_budget` fixes in both `gateway.py` and `gvs5h-local`. Thinking dropped to 64 to 78 chars on coding tasks and 172 chars on ARM32 security audits (zero refusals), tool turns ran at **93 to 117.5 tok/s**, and `run_python` flipped from +6% ptok / +51% ctok (stock Qwen4) to **-30.0% ptok / -17.8% ctok** vs `standard`.

Historical 6-task wave concurrency sweep under `--max-memory 13G`:

| Profile / Config | Slots x context | Vision | Routed experts | Resident KV | Swap s | 6-task wave wall / agg tok/s | Status |
|---|---|---|---:|---:|---:|---|---|
| **`1m`** (`qwen4-m5-pro-1m`) | `1x 1,048,576` (`auto`) | **ON** (902 MiB) | 33% | 294,897 (spills to 1M) | 4.66 s | 1.32 s PNG vision test | Active production profile (now `15G` cap, `CodeAgent-v3`) |
| `256k` (`qwen4-m5-pro`) | `2x 262,144` | OFF | 43% | 172,017 | 4.55 s | 93 to 117.5 tok/s tool turns | Historical (superseded by `1m`) |
| `swarm` (`qwen4-m5-pro-swarm`) | `4x 65,536` | OFF | 43% | 147,441 | 7.14 s | 20.14 s / 91.5 tok/s (warm) | Historical (superseded by `1m`) |
| `micro` (`qwen4-m5-pro-micro`) | `5x 32,768` (`--ple-memory 256M --expert-memory 4900M`) | OFF | 39 to 42% | 286,720 (0 spill) | 5.68 s | 18.54 to 23.69 s / 77.3 to 87.9 tok/s | Historical (legacy `mbp-micro`, retired) |
| `6x 16K` (tested) | `6x 16,384` | OFF | 35% | resident | - | 26.83 s / 74.2 tok/s | Rejected (expert eviction) |
| `7x 16K` (tested) | `7x 16,384` | OFF | 33% | resident | - | 33.90 s / 59.5 tok/s | Rejected (expert eviction) |
| `6x 32K` (tested) | `6x 32,768` | OFF | 38% | resident | - | 44.43 s / 42.1 tok/s | Rejected (slot contention) |

Current production runs `CodeAgent-v3` (`15G` cap, `--kv-format nvfp4`, `1m` for every M5 model name, **116.7 tok/s** peak / **93.8 tok/s** live median, `m5_max_lanes: 1`, `512x2` manual only via `:8096`). See [Swarm Benchmarks](SWARM_BENCHMARKS.md#apple-m5-pro-splash-181-scaling-and-kv-format) and [splash.md](engines/splash.md).

## Multi-Machine Swarm & 6-Slot 4090 Batching

Measured across the 3-machine home cluster (RTX 4090 Basalt + M5 Pro Splash + RTX 3080 llama.cpp Jev) through `scripts/gateway.py` over Tailscale (`TCPConnector(limit=100, limit_per_host=0)`, `handler_cancellation=True`, `BASALT_SESSION_HEADERS` forwarding, and `router.py` `TCP_NODELAY` + `FIRST_COMPLETED` cancellation).

### 1. Controlled 4-Model / 3-Machine Concurrency Probe

| Execution mode | Models | Wall ms | Sequential sum ms | Speedup |
| --- | --- | ---: | ---: | ---: |
| 2-way parallel (4090 + M5 Pro) | `qwen3.8-flash-next@high` + `qwen4-m5-pro@low` | 4,170 | 7,617 | **1.83x** |
| 4-way parallel (4090 + M5 Pro + 3080) | `qwen3.8-flash-next@high` + `qwen4-m5-pro@low` + `gemma-3080` + `jev-decision` | 4,105 | 9,004 | **2.19x** |

### 2. Basalt 0.5.7 `G=8` Batched Decode Fix (`qwen4-35b-a3b-swarm`, 6-Slot 4090)

Patching `qsa_decode_attn_batch<8, true>` in `armandodollia/basalt_ada` enabled true 6-slot parallel batching on the RTX 4090 (`qwen4-swarm`, 256K ctx, all 10,240 experts VRAM-resident, `306-328 tok/s` local aggregate decode). Over Tailscale on a controlled 6-way parallel probe:

| Configuration | 6-way wall s | Aggregate throughput | Req/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Pre-patch serial 4090 (`qwen4-35b-a3b`) | 5.71 | 87.5 tok/s | 1.05 | 1.00x |
| Patched 6-slot 4090 (`qwen4-35b-a3b-swarm`) | **2.94** | **218.3 tok/s** | **2.04** | **1.75x** |

### 3. Multi-Tier Swarm Cascades (Synthetic JobCraft SPA & Real App Mapping)

JobCraft SPA full-gamut comparison (raw JSONs tracked in `nxy9043/ux-evaluator` under `artifacts/swarm-benchmark*.json`):

| Cascade lineup | Safe wall s | Safe flows | YOLO+Test wall s | Screens | Flows | Local unstuck | Cloud tokens vs flat |
| --- | ---: | :---: | ---: | ---: | :---: | :---: | --- |
| **4-Tier Qwen4-Swarm Cascade (x6):** Gemini 4 Neon + `qwen4-35b-a3b-swarm@low` + `qwen4-m5-pro@low` + `gemma-3080` + `jev-decision` | **38.0** | 4/4 | **130.2** | **46** | 10/10 | 9/10 local | **-66%** |
| 3-Tier Swift 1.5 Cascade (x4): Gemini 4 Neon + `qwen3.8-flash-next` + `qwen4-m5-pro` + `jev-decision` | 47.8 | 4/4 | 191.1 | 38 | 10/10 | 6/6 (0 Frontier) | -69% |
| 4-Tier Swift 1.5 Cascade (x4) | 84.6 | 4/4 | 202.6 | 39 | 10/10 | 7/8 (0 Frontier) | - |
| Flat 4090 Qwen4-Swarm Max6 (no local recovery) | 69.3 | 4/4 | 238.2 | 36 | 8/8 | 0 (8 Frontier) | baseline |

Real multi-page web app mapping progression (YOLO + Test mode):

| Run | Lineup | Wall s | Screens | Edges | Flows (steps) | Insertion points | Cloud calls / tokens |
| --- | --- | ---: | ---: | ---: | :---: | :---: | --- |
| Run 1 | 100% Local: Swift 1.5 (4090) + `qwen4-m5-pro` (x3) + `jev-decision` | 646.1 | 41 | 40 | 6 (108) | 8/10 | 0 / 0 |
| Run 2 | Gemini 4 Neon + Dual-Qwen4 (`qwen4-35b-a3b` 4090 + `qwen4-m5-pro`, x4) + `jev-decision` | 895.1 | 63 | 56 | 9 (112) | 6/10 | 17 / 176,216 |
| **Run 3** | **4-Tier Cascade (x6):** Gemini 4 Neon + `qwen4-35b-a3b-swarm` (4090) + `qwen4-m5-pro` + `gemma-3080` + `jev-decision` | **578.3** | **77** | **70** | **9 (99)** | **10/10 (100%)** | **3 / 18,541 (-89.5%)** |

### 4. Historical 20-Arm Milestone, PS5 Decisions, and Control-Plane Voice

Earlier milestone moving the stack to an always-on Linux/Steam Deck control plane, dedicated PS5 `PS5LM` decision node, Splash `1.8.1` (`13G` 4-profile `ShortThink-CodeAgent`), and RTX 3080 Strata `0.1.75.2` (originally 3-profile) verified 20 concurrent local Qwen4 arms (legacy presets `cascade-20` / `swarm-20` and `cascade-16`, later superseded by the 31-arm `cascade-fast-22` / `cascade-32` and 27-arm `cascade-28-32k` presets after the Dec 2026 4090 slot sweep above):

| Component / Profile | Machine & Engine | Verified Measurement |
| --- | --- | --- |
| `qwen4-35b-a3b-swarm-32k` (`8x 32K`) | RTX 4090, `basalt_ada` 0.5.7 | **138 tok/s** decode at **100% cache hit**, `idle-unload: 600` |
| `qwen3.8-flash-next` (`125B`, `256K`) | RTX 4090, `basalt_ada` 0.5.7 | **125.4 tok/s** decode at 256K context with direct NVMe parking |
| `qwen4-3080-micro` (`8x 16K`) | RTX 3080 10 GiB, Strata `0.1.75.2` | **3.19 GiB** expert cache in VRAM, DFlash2 + CPU vision + cyber cvec `project:12-29`, ~12.6 s profile swap |
| `qwen4-m5-pro-swarm` (`4x 64K`) & `-micro` (`5x 32K`) & `-1m` (`1x 1M + vision`) | Apple M5 Pro 24 GiB, Splash `1.8.1` (`13G` cap) | **91.5 tok/s** warm agg on `4x 64K` (43% experts), **87.9 tok/s** peak on `5x 32K` (287K resident KV), **1.32 s** vision on `1m`, **4.6 to 7.1 s** swaps via `:8096` |
| Dedicated HA `/v1/decision` (`decision_seqs=64`) | PlayStation 5, `PS5LM` (`Gemma 4 E4B QAT`) | **143/143** HA voice eval pass, **341 ms** median, 0 fallback actions |
| Control-plane Wyoming Whisper + Piper | Steam Deck (Linux) | **715 ms** E2E voice pipeline latency, independent of desktop gaming sessions |
