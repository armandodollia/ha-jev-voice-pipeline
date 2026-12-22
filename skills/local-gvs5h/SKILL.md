---
name: local-gvs5h
description: Offload coding, assembly/rebuild, reverse engineering, or parallel batch tasks with deterministic local verification to the local 4-machine GVS5H solver (RTX 4090 CachyOS Basalt 0.10.0 + Apple M5 Pro Splash 1.8.1 + 5-profile 64GB RTX 3080 Strata v0.2.37 + PS5 jev-decision) via MCP, CLI, or native T3 Code ACP.
---

# Local GVS5H Solver

Use the `gvs5h-local` MCP server (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), or T3 Code `GVS5H Local` ACP provider to run verified work locally with zero cloud tokens. Presets and the auto-batch table are served from the always-on Steam Deck control plane (`GET /v1/gvs5h/presets`, cached locally with fallback when the Deck is unreachable):

- **RTX 4090 (CachyOS Linux, Basalt `0.10.0`, CUDA 13.5, +700 MHz VRAM OC, `O_DIRECT`/`io_uring`, Linux `idle-sleep`):**
  - Unified 22-slot `home` (`qwen4-35b-a3b` `CodeAgent-v3-BF16-MTP`, `max-running: 22`, up to 1M elastic KV, **247 tok/s** decode, `idle-sleep: 300s`).
  - Mid-tier dense 30B **Muse Glimmer 1.5 Heretic NVFP4** (fits 100% in 24 GB VRAM, 3.0s cold load, 3.1x fewer output tokens than Qwen4): `muse-glimmer-1.5` (`8x 512K`, `nvfp4` KV, DFlash-2 `spec: 16`, images + FFmpeg 9 video, **104.6 t/s conv / 383.6 t/s struct** 1-slot, **219 t/s** 8-slot, auto-promoted >420K tokens -> `muse-glimmer-1.5-1m` `1x 1M`), plus `muse-glimmer-1.5-swarm` (`22x 64K`, `fp8` KV, `spec: 0`, **291.9 t/s** agg).
  - On-demand frontier **Mistral 5 Nano 95B-A7B Uncensored MXFP4**: `mistral5-nano` (`1x 512K` fast default, `fp8` KV, **151 t/s conv / 301 t/s struct** warm, auto-promoted >420K tokens -> `mistral5-nano-1m` `1x 1M` @ 131/262 t/s) and `mistral5-nano-vision` (`1x 256K`, `vision: "dynamic"`, auto-promoted on images).
  - On-demand overnight **DeepSeek-V4.1-Flash-1214 Uncensored UD-IQ1_M**: `deepseek-v4.1-flash` (`1x 1M`, `fp8` KV, DSpark `spec: 3`, `draft-experts: 32`, `route-prior: 0.1`, `route-tail-skip: 3`, **40.1 t/s conv / 123 t/s struct** warm, excluded from `gvs5h-auto`/`gvs5h-daily` warm-reuse).
- **Apple M5 Pro (Splash `1.8.1`, `CodeAgent-v3` IQ3_XXS, `15G` cap, `--kv-format nvfp4`):** Locked to `1m` (`1` lane x 1M ctx + vision, 116.7 tok/s peak / 93.8 tok/s live median, `m5_max_lanes: 1`) across every M5 model alias (`qwen4-m5-pro`, `-1m`, `-512k`, `-swarm`, `-micro`), so batches never swap it. Governed by Splash's own memory governor instead of macOS free RAM %. Maps `reasoning_effort="medium"` -> `"low"` and forwards `thinking_token_budget`. Away from home (or with `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1`), `gvs5h-local` and `gvs5h-acp` route directly to `127.0.0.1:8095` with zero PS5 stalls.
- **RTX 3080 (64 GB RAM, Strata `v0.2.37` on Gen4 SN850X, 5-profile auto-swap):**
  - `qwen4-3080-256k`: **1x 256K ctx** (long-context boards and `>120K` offload).
  - `qwen4-3080`: **2x 64K ctx** (default / mid-size boards, `strata-q4-lite 0.1.89`, **162.0 tok/s** decode).
  - `qwen4-3080-swarm`: **4x 32K ctx** (test boards and 32K batch waves).
  - `qwen4-3080-micro`: **8x 16K ctx** (stock @ 167+ tok/s aggregate without per-slot DFlash2, used by 31-arm compact batches and micro boards).
  - `mistral5-3080`: **1x 256K ctx + CPU Pixtral vision** (`Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Ultra.strata`, `strata-nemochonk 0.1.88`, **37-44 tok/s** decode, zero SSD spill on 64 GB RAM; frontier offload when 4090 is gaming/offline).
- **PS5 (`PS5LM` Gemma 4 E4B):** `jev-decision` (4K ctx, `/v1/decision`, 175 to 341 ms, pure-enum schemas). Routes `gvs5h-auto`, `tool_mode` (`none`, `python`, or `standard`), `tooling_domain`, `needs_apex`, and SwarmBoard config/triage.

## Primary modes (T3 Code dropdown + CLI/MCP default)

- **`auto` (default):** PS5 smart cluster router with automatic gaming offload and Mistral 5 Nano 95B escalation.
  - Strongest overall & 1M long-context (`needs_apex=true` + `hard_coding` / `hard_reasoning` / long-context frontier): **`nano-solo`** for verified tasks up to 1M ctx (1x `mistral5-nano` 95B 1M `xhigh`/`max`, verified **76/76 = 100%** on Suite 4 Hardcore, auto-escalates to `gvs5h-nano-swarm32k` `<=120K` or `gvs5h-nano-board` `>120K` on verify failure), **`gvs5h-nano-board`** as the strongest long-context board configuration (1x `mistral5-nano` 95B 1M lead + M5 Pro 1M + 3080 256K test board), **`gvs5h-nano-swarm32k`** for weak-verify or board tasks `<= 120K` chars (1x `mistral5-nano` 1M lead + PS5-controlled 5-peer 32K test swarm `4x 3080 32K + 1x M5 Pro 1M`, verified **80/80 = 100%** on Suite 6 Frontier Extreme matching Opus 5.5 high and Sonnet 5.5 high), or explicit **`gvs5h-nano-audit`** (1-slot sequential white-box Mistral 5 Nano adversarial code audit + 5-peer 32K test swarm).
  - Mid-tier 30B dense (Muse Glimmer 1.5 Heretic NVFP4, 8x 512K / auto-1M, vision+video): **`glimmer-solo`** (verified single-task, auto-escalates to `gvs5h-glimmer-board`), **`gvs5h-glimmer-board`** (4090 Glimmer lead + cross-family 3-peer board: 4090 Glimmer slot 2 + M5 Pro 1M + 3080 256K), **`cascade-glimmer-8`** (8x 512K wave-2 hard-queue batch @ 219 t/s agg), and **`cascade-glimmer-22`** (22x 64K fp8 swarm @ 291.9 t/s agg).
  - Normal zero-swap 35B tasks: **`home-race`** (zero-swap 2x 4090 + M5 Pro + 2x 3080 race, auto-escalates to `gvs5h-qwen4-256k-board`), **`apex-multi`** (fast 35B GVS5H, 78.9% Hardcore in 9.6m, 0 swap), **`gvs5h-qwen4-256k-board`** (zero-swap 35B `>=256K` fallback board, 20/20 on 70K repo in 3.3m & 20/20 Raft in 2.7m, 54/60 clean), or **`swarm-board-32k`** (compact 32K 3-peer board).
  - Batches (`gvs5h_batch`): auto-scales across **`cascade-fast-22`** (31 arms: `22x 4090 + 1x M5 Pro + 8x 3080 16K`, `minimal`, no gate, verified compact `<= 20K` chars with tools off, 99.8% pass across 5,006 real firmware clusters), **`cascade-32`** (31 arms, `medium`, PS5 gate, unverified `<= 20K` chars), **`cascade-28-32k`** (27 arms: `22x 4090 + 1x M5 Pro + 4x 3080 32K`, `<= 56K` chars or tools on), and **`cascade-8`** (7 arms: `6x 4090 256K + 1x M5 Pro 1M`, `> 56K` chars), with slow-slot handoff to 4090, wave-tail cutoff, and automatic gaming GPU stripping.
- **`daily`:** Hermes-safe, zero-swap daily mode. Never swaps the 4090 off `home` and caps itself to at most **1 of the 2 `home` slots** so Hermes always keeps a free slot. Routes across **`daily`**, **`daily-race`**, **`gvs5h-daily`**, **`gvs5h-daily-256k`**, and **`daily-board`**.
- **`gvs5h-overnight`:** Explicit overnight deep-work mode (never auto-picked). Runs **DeepSeek-V4.1-Flash-1214** (`deepseek-v4.1-flash` 1M ctx on 4090, 2-rd `xhigh` GVS5H manager/worker + sequential `high` white-box auditor) paired with max-context Qwen4 helper subagents on the other machines (`qwen4-m5-pro` 1M on M5 Pro + `qwen4-3080-256k` 256K on RTX 3080) for `swarm_explore`, test boards, cutoff summaries, and session compaction, plus PS5 `jev-decision` (4K) triage. Every node stays at its full maximum context window.

## Explicit presets (32 clean presets, zero legacy)

All context limits below are per slot, input plus output combined (including reasoning tokens).

- **Overnight 763B DeepSeek V4.1 Flash:** `gvs5h-overnight` (4090 `deepseek-v4.1-flash` 1M DSpark `spec: 3` lead/auditor @ 40/123 t/s + M5 Pro `qwen4-m5-pro` 1M & RTX 3080 `qwen4-3080-256k` 256K helpers).
- **Frontier 95B Mistral 5 Nano:** `nano-solo`, `gvs5h-nano-swarm32k`, `gvs5h-nano-board`, `gvs5h-nano-audit`.
- **Mid-tier 30B Dense Muse Glimmer 1.5:** `glimmer-solo`, `gvs5h-glimmer-board`, `cascade-glimmer-8`, `cascade-glimmer-22`.
- **35B Auto single & board:** `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swarm-board-32k`.
- **Auto batch (up to 31 arms):** `cascade-fast-22`, `cascade-32`, `cascade-28-32k`, `cascade-8`.
- **Daily (Hermes-safe, 0 swap):** `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload` (M5 Pro 1M lead + size-tiered 3080 `4x 32K` / `2x 64K` / `1x 256K`), `gvs5h-offload-nano` (64GB 3080 `mistral5-3080` 95B 256K GVS5H + M5 Pro 1M peer), `nano-3080-solo` (3080 standalone 95B), `offload-batch-16k` (9 arms), `offload-batch-32k` (5 arms), `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), `micro-board-16k` (2x 16K board), `mbp-1m` (1x M5 1M standalone/offline + vision).

## Rules for reliable runs

1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 `tool_mode` routing inside an isolated COW sandbox with `.git` hidden and passing edits copied back): `none` (1-shot, unlocks 31-arm `cascade-fast-22` / `cascade-32`), `python` (`run_python` + `ws` helpers across 4090, 3080, and M5 Pro, cutting prompt tokens 30 to 46% on workspace tasks and 5.9x to 100x on high-fanout tasks), or `standard` (6-tool loop). Explicit `GVS5H_WORKER_TOOLS=0|1|python` overrides when needed.
2. Always pass a fast deterministic `verify_cmd` (exit 0 = pass) and non-overlapping `output_files` for parallel batches. Pass a `checkpoint_file` (`.jsonl`) for clean resume.
3. Respect per-slot limits: `qwen4-3080-micro` (16K), `qwen4-3080-swarm` / `qwen4-35b-a3b-swarm-32k` (32K), `qwen4-3080` / `muse-glimmer-1.5-swarm` (64K), `mistral5-nano-vision` / `mistral5-3080` / `qwen4-3080-256k` / `qwen4-35b-a3b-swarm` (256K), `muse-glimmer-1.5` / `mistral5-nano` (512K fast default, auto-promoted >420K tokens to `1M`), `deepseek-v4.1-flash` / `mistral5-nano-1m` / `muse-glimmer-1.5-1m` / `qwen4-35b-a3b` / `qwen4-m5-pro` (up to 1M). Avoid concurrent batches with conflicting 3080 profiles so Strata does not ping-pong.
4. Keep `context_files` tight and do not run slow tools like Ghidra/REA inside `verify_cmd`.
5. `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch so all workers reuse native host libraries and repo helpers.
6. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms and closes gateway sockets so GPU slots free immediately.
