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

Use `gvs5h_local` MCP tools only when local multi-GPU verification or parallel throughput helps.

## Stay Single-Agent by Default

Stay single-agent on `gvs5h-auto` for normal conversation, quick Q&A, Home Assistant control, email triage, and simple 1-file edits. Do NOT call `gvs5h_solve` or `gvs5h_batch` for routine chat or trivial tasks.

## When to Call gvs5h_local Tools

- Call `gvs5h_presets` to inspect live gateway health, M5 Pro memory status, and available GPU pools.
- Call `gvs5h_solve` for a single hard or self-contained task that benefits from iterative verification and multi-GPU racing.
- Call `gvs5h_batch` when you have 3 or more independent verified tasks to drain in parallel across local GPUs.

## Preset Selection

- `auto`: PS5 smart router. For single solves it picks `home-race`, `home-split`, or `apex-cascade` (or `mbp-1m` for >240K / image prompts when the 4090 is unavailable). For batches it scales by prompt plus context size and picks `cascade-32` (32 arms: 22x 4090 32K + 2x M5 Pro 512K + 8x 3080 16K when PS5 picks `tool_mode=none` or `GVS5H_WORKER_TOOLS=0` and input is at or under 20K chars), `cascade-28-32k` (28 arms: 22x 4090 32K + 2x M5 Pro 512K + 4x 3080 32K when input is at or under 56K chars), or `cascade-8` (8x 256K slots above 56K chars).
- `daily`: Hermes-safe zero-swap parallel solve. Keeps the 4090 on its warm home model with no 125B swap and offloads extra workers to the M5 Pro and 3080.
- `apex-cascade` and `apex-single`: Use for the hardest reasoning, crypto, reverse engineering, or tricky multi-file bugs on the 4090 125B 256K model.
- `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `mbp-1m` (1x full 1M + vision), `mbp-only` (2x 256K), `mbp-swarm` (4x 64K), and `mbp-micro` (5x 32K): Standalone zero-4090 pools when you want to leave the 4090 completely free.

## Rules for Reliable Runs

- Always supply a fast deterministic `verify_cmd` that finishes in under 5 seconds and exits 0 on pass.
- Give every parallel item in `gvs5h_batch` disjoint `output_files` so workers never overwrite each other.
- Pass a `checkpoint_file` JSONL path for large batches so interrupted runs resume cleanly.
- Workers default to `GVS5H_WORKER_TOOLS=auto`: PS5 `jev-decision` picks `none` (1-shot, unlocking 32-arm `cascade-32`), `python` (single `run_python` tool with COW `ws` helpers across all 3 short-think Qwen4 nodes: 4090, 3080, and M5 Pro Splash), or `standard` (6-tool COW sandbox). Set `GVS5H_WORKER_TOOLS=0`, `1`, or `python` to override.
> **4090 slot count (Dec 2026 sweep):** Basalt runs `max-running: 22`. More concurrent requests than that slow the 4090 (30 slots: -32% e2e on ~7K-token prompts; 22 arms on a 28-slot engine: -21%). `auto` picks `cascade-fast-22` (22x 4090 + 2x M5 + 8x 3080, `fast_effort: minimal`, no gate). Pools and the auto table live in `presets.json` on the Deck, which every machine fetches (`/v1/gvs5h/presets`, cached, local fallback when the Deck is unreachable). A 3080/M5 arm whose fast attempt fails hands the task to the next free 4090 slot and moves on for verified compact batches, `cascade-32` (same pool, medium effort, PS5 gate) for unverified compact ones, `cascade-28-32k` for <= 32K contexts and `cascade-8` above that.
> **M5 Pro (Dec 2026):** Splash runs the `1m` profile (1 lane x 1M, ~117 tok/s) for every M5 name (`qwen4-m5-pro`, `-1m`, `-micro`, `-swarm`, `-512k`), so batches never swap it. A second lane (`512x2`, manual only) waits 14 to 34 s for a memory claim and adds no throughput because the M5 streams most experts from SSD.

