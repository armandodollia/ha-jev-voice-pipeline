---
name: gvs5h-swarm
description: Use the local gvs5h_local MCP server for verified multi-GPU coding solves and parallel batches while keeping routine chat single-agent on gvs5h-auto.
version: 1
author: hermes
license: MIT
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
- Call `gvs5h_solve` for a single hard or self-contained task that benefits from iterative verification, SwarmBoard peer testing, or Swift 1.5 125B escalation.
- Call `gvs5h_batch` when you have 3 or more independent verified tasks to drain in parallel across local GPUs.

## Hardware & Routing Summary

- **RTX 4090 (Basalt `0.7.3`):** Unified 22-slot `home` (`CodeAgent-v3`, `max-running: 22`, 820 tok/s decode / 643 E2E), plus on-demand Swift 1.5 125B (`qwen3.8-flash-next` `1x 256K` @ 125.4 tok/s, `qwen3.8-flash-next-2x128k` `2x 128K` @ 94.5 tok/s agg).
- **Apple M5 Pro (Splash `1.8.1`):** `CodeAgent-v3` IQ3_XXS, `15G` cap, `--kv-format nvfp4`, locked to `1m` (1 lane x 1M, 116.7 tok/s peak / 93.8 live median, `m5_max_lanes: 1`, zero swaps across every M5 alias, governed by Splash's own memory governor).
- **RTX 3080 (Strata `0.1.75.2`):** 4-profile auto-swap: `qwen4-3080-256k` (`1x 256K`), `qwen4-3080` (`2x 64K`), `qwen4-3080-swarm` (`4x 32K`), `qwen4-3080-micro` (`8x 16K` stock @ 167 tok/s).
- **PS5 (`PS5LM` Gemma 4 E4B):** `jev-decision` pure-enum router for `gvs5h-auto`, `tool_mode` (`none`, `python`, `standard`), `tooling_domain`, `needs_125b`, and SwarmBoard config/triage.

## Preset Selection (25 Clean Presets, Zero Legacy)

- **`auto`:** PS5 smart cluster router with automatic gaming offload and Swift 1.5 125B escalation.
  - **125B Swift 1.5 hard solves:** `swift-solo` (verified hard tasks; auto-escalates to `gvs5h-swift-swarm32k` on verify fail; 73/76 Hardcore in 21.3m, 60/60 Overnight in 12.8m), `gvs5h-swift-swarm32k` (`<= 120K` chars weak-verify/board hard tasks: 1x 125B lead + PS5-controlled 5-peer 32K test swarm; 76/76 Hardcore in 37.2m, 60/60 Overnight in 25.6m), `gvs5h-swift-board` (`> 120K` chars: 1x 125B lead + M5 Pro 1M + 3080 256K test board), or explicit `swift-2x128k-board` (`2x 128K` 125B leads + 35B testers with `lead_only_winners: true` and `peer_check_grace_s: 180` so 35B peers cannot preempt 125B leads).
  - **35B Auto single & board:** `home-race` (zero-swap fast race, auto-escalates to `gvs5h-qwen4-256k-board`), `apex-multi` (fast 35B GVS5H, 0 swap), `gvs5h-qwen4-256k-board` (all-35B `>= 256K` board, 20/20 on 70K repo in 3.3m & 20/20 Raft in 2.7m, 54/60 clean), `swarm-board-32k` (3-peer warm-32K board).
  - **Auto batch (up to 31 arms, with slow-slot 4090 handoff & wave-tail cutoff):** `cascade-fast-22` (31 arms: `22x 4090 + 1x M5 Pro + 8x 3080 16K`, `minimal`, no gate, verified compact `<= 20K` chars tools off, 99.8% pass across 5,006 firmware clusters), `cascade-32` (31 arms, `medium`, PS5 gate, unverified `<= 20K` chars), `cascade-28-32k` (27 arms: `22x 4090 + 1x M5 Pro + 4x 3080 32K`, `<= 56K` chars or tools on), and `cascade-8` (7 arms: `6x 4090 256K + 1x M5 Pro 1M`, `> 56K` chars).
- **`daily` (Hermes-safe, 0 swap, max 1 of 2 `home` slots):** Never swaps the 4090 off `home` and keeps a free slot for Hermes. Includes `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, and `daily-board`.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload` (M5 Pro 1M lead + size-tiered 3080 `4x 32K` / `2x 64K` / `1x 256K`), `offload-batch-16k` (9 arms), `offload-batch-32k` (5 arms), `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), `micro-board-16k` (2x 16K board), and `mbp-1m` (1x M5 Pro 1M standalone/offline + vision).

## Rules for Reliable Runs

- Always supply a fast deterministic `verify_cmd` that finishes in under 5 seconds and exits 0 on pass.
- Give every parallel item in `gvs5h_batch` disjoint `output_files` so workers never overwrite each other.
- Pass a `checkpoint_file` JSONL path for large batches so interrupted runs resume cleanly.
- Workers default to `GVS5H_WORKER_TOOLS=auto`: PS5 `jev-decision` picks `none` (1-shot, unlocking 31-arm `cascade-fast-22` / `cascade-32`), `python` (single `run_python` tool with COW `ws` helpers across 4090, 3080, and M5 Pro Splash), or `standard` (6-tool COW sandbox). Set `GVS5H_WORKER_TOOLS=0`, `1`, or `python` to override.
