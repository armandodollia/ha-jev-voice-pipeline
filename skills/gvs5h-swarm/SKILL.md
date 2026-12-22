---
name: gvs5h-swarm
description: Use the local gvs5h_local MCP server for verified multi-GPU coding solves and parallel batches while keeping routine chat single-agent on gvs5h-auto.
version: 1
author: hermes
license: Apache-2.0
metadata:
  hermes:
    tags: [local-llm, swarm, mcp, parallel, coding]
---

# GVS5H Local Swarm Routing

Use `gvs5h_local` MCP tools only when local multi-GPU verification or parallel throughput helps. Presets and auto-batch rules are served by the Steam Deck control plane (`GET /v1/gvs5h/presets`, cached locally with fallback).

## Stay Single-Agent by Default

Stay single-agent on `gvs5h-auto` for normal conversation, quick Q&A, Home Assistant control, email triage, and simple 1-file edits. Do NOT call `gvs5h_solve` or `gvs5h_batch` for routine chat or trivial tasks.

## When to Call gvs5h_local Tools

- Call `gvs5h_presets` to inspect live gateway health, Splash M5 Pro status, and available GPU pools.
- Call `gvs5h_solve` for a single hard or self-contained task that benefits from iterative verification, SwarmBoard peer testing, or Mistral 5 Nano 95B escalation.
- Call `gvs5h_batch` when you have 3 or more independent verified tasks to drain in parallel across local GPUs.

## Hardware & Routing Summary

- **RTX 4090 (CachyOS Linux, Basalt `0.10.0`, CUDA 13.5, +700 MHz VRAM OC, `idle-sleep`):** Unified 22-slot `home` (`CodeAgent-v3-BF16-MTP`, `max-running: 22`, **247 tok/s** decode), mid-tier dense 30B **Muse Glimmer 1.5 Heretic NVFP4** (`muse-glimmer-1.5` `8x 512K` / auto-1M via `muse-glimmer-1.5-1m`, DFlash-2 `spec: 16`, vision+video, **104.6/383.6 t/s** 1-slot / **219 t/s** 8-slot; `muse-glimmer-1.5-swarm` `22x 64K` `fp8` @ **291.9 t/s** agg), on-demand frontier **Mistral 5 Nano 95B-A7B Uncensored MXFP4** (`mistral5-nano` `1x 512K` fast default / auto-1M via `mistral5-nano-1m` @ **151/301 t/s** warm, and `mistral5-nano-vision` `1x 256K` auto-promoted on images), plus on-demand overnight **DeepSeek-V4.1-Flash-1214 Uncensored UD-IQ1_M** (`deepseek-v4.1-flash` `1x 1M`, DSpark `spec: 3`, `route-prior: 0.1`, `route-tail-skip: 3`, **40.1/123 t/s** warm, explicit opt-in only).
- **Apple M5 Pro (Splash `1.8.1`):** `CodeAgent-v3` IQ3_XXS, `15G` cap, `--kv-format nvfp4`, locked to `1m` (1 lane x 1M, 116.7 tok/s peak / 93.8 live median, `m5_max_lanes: 1`, zero swaps across every M5 alias, governed by Splash's own memory governor).
- **RTX 3080 (64 GB RAM, Strata `v0.2.37` on Gen4 SN850X):** 5-profile auto-swap: `qwen4-3080-256k` (`1x 256K`), `qwen4-3080` (`2x 64K`, **162 t/s** decode), `qwen4-3080-swarm` (`4x 32K`), `qwen4-3080-micro` (`8x 16K` @ 167+ t/s), and `mistral5-3080` (`1x 256K` + CPU Pixtral vision, `Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Ultra.strata`, **37-44 t/s**, zero SSD spill).
- **PS5 (`PS5LM` Gemma 4 E4B):** `jev-decision` pure-enum router for `gvs5h-auto`, `tool_mode` (`none`, `python`, `standard`), `tooling_domain`, `needs_apex`, and SwarmBoard config/triage.

## Preset Selection (32 Clean Presets, Zero Legacy)

- **`auto`:** PS5 smart cluster router with automatic gaming offload, Muse Glimmer 1.5 mid-tier, and Mistral 5 Nano 95B escalation.
  - **Frontier 95B Mistral 5 Nano hard solves:** `nano-solo` (verified hard tasks, 512K/auto-1M `xhigh`/`max`, verified **76/76 = 100%** Suite 4 Hardcore, auto-escalates to `gvs5h-nano-swarm32k` on verify fail), `gvs5h-nano-swarm32k` (`<= 120K` chars weak-verify/board hard tasks: 1x Mistral 5 Nano lead + PS5-controlled 5-peer 32K test swarm `4x 3080 32K + 1x M5 Pro 1M`, verified **80/80 = 100%** Suite 6 Frontier Extreme matching Opus 5.5 high), `gvs5h-nano-board` (`> 120K` chars: 1x Mistral 5 Nano lead + M5 Pro 1M + 3080 256K test board), or explicit `gvs5h-nano-audit` (1-slot sequential white-box Mistral 5 Nano adversarial audit).
  - **Mid-tier 30B Dense Muse Glimmer 1.5:** `glimmer-solo` (8x 512K/auto-1M DFlash-2, vision+video, 3.1x fewer tokens than Qwen4), `gvs5h-glimmer-board` (cross-family 3-peer board), `cascade-glimmer-8` (`8x 512K` wave-2 hard-queue batch @ 219 t/s agg), `cascade-glimmer-22` (`22x 64K` `fp8` swarm @ 291.9 t/s agg).
  - **35B Auto single & board:** `home-race` (zero-swap fast race, auto-escalates to `gvs5h-qwen4-256k-board`), `apex-multi` (fast 35B GVS5H, 0 swap), `gvs5h-qwen4-256k-board` (all-35B `>= 256K` board, 20/20 on 70K repo in 3.3m & 20/20 Raft in 2.7m, 54/60 clean), `swarm-board-32k` (3-peer warm-32K board).
  - **Auto batch (up to 31 arms, with slow-slot 4090 handoff & wave-tail cutoff):** `cascade-fast-22` (31 arms: `22x 4090 + 1x M5 Pro + 8x 3080 16K`, `minimal`, no gate, verified compact `<= 20K` chars tools off, 99.8% pass across 5,006 firmware clusters), `cascade-32` (31 arms, `medium`, PS5 gate, unverified `<= 20K` chars), `cascade-28-32k` (27 arms: `22x 4090 + 1x M5 Pro + 4x 3080 32K`, `<= 56K` chars or tools on), and `cascade-8` (7 arms: `6x 4090 256K + 1x M5 Pro 1M`, `> 56K` chars).
- **`daily` (Hermes-safe, 0 swap, max 1 of 2 `home` slots):** Never swaps the 4090 off `home` and keeps a free slot for Hermes. Includes `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, and `daily-board`.
- **`gvs5h-overnight` (explicit overnight deep-work mode, never auto-picked):** Pairs `deepseek-v4.1-flash` (4090 1M DSpark `spec: 3` lead/worker + sequential white-box auditor, **40.1/123 t/s** warm) with max-context Qwen4 helper subagents (`qwen4-m5-pro` 1M on M5 Pro + `qwen4-3080-256k` 256K on RTX 3080) and PS5 `jev-decision` (4K) triage. Use only when the user asks for overnight DeepSeek or an explicit unattended deep solve.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload` (M5 Pro 1M lead + size-tiered 3080 `4x 32K` / `2x 64K` / `1x 256K`), `gvs5h-offload-nano` (64GB 3080 `mistral5-3080` 95B 256K GVS5H + M5 Pro 1M peer), `nano-3080-solo` (3080 standalone 95B), `offload-batch-16k` (9 arms), `offload-batch-32k` (5 arms), `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), `micro-board-16k` (2x 16K board), and `mbp-1m` (1x M5 Pro 1M standalone/offline + vision).

## Rules for Reliable Runs

- Always supply a fast deterministic `verify_cmd` that finishes in under 5 seconds and exits 0 on pass.
- Give every parallel item in `gvs5h_batch` disjoint `output_files` so workers never overwrite each other.
- Pass a `checkpoint_file` JSONL path for large batches so interrupted runs resume cleanly.
- Workers default to `GVS5H_WORKER_TOOLS=auto`: PS5 `jev-decision` picks `none` (1-shot, unlocking 31-arm `cascade-fast-22` / `cascade-32`), `python` (single `run_python` tool with COW `ws` helpers across 4090, 3080, and M5 Pro Splash), or `standard` (6-tool COW sandbox). Set `GVS5H_WORKER_TOOLS=0`, `1`, or `python` to override.
