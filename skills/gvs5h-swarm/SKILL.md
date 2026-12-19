---
name: gvs5h-swarm
description: Use the local gvs5h_local MCP server for verified multi-GPU coding solves and parallel batches while keeping routine chat single-agent on gvs5h-auto.
version: 2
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
- Call `gvs5h_solve` for a single hard or self-contained task that benefits from iterative verification and multi-GPU racing or SwarmBoard testing.
- Call `gvs5h_batch` when you have 3 or more independent verified tasks to drain in parallel across local GPUs.

## Preset Selection

- `auto`: PS5 smart router. Escalates hard coding/reasoning tasks to Swift 1.5 125B (`swift-solo` with verify-fail auto-escalation to `gvs5h-swift-swarm32k`, or `gvs5h-swift-board` above 120K chars), routes everyday 35B tasks to `home-race` / `gvs5h-qwen4-256k-board`, and scales batches across `cascade-fast-22` (31 arms), `cascade-32` (31 arms <=20K chars), `cascade-28-32k` (27 arms <=56K chars), and `cascade-8` (7 arms >56K chars).
- `daily`: Hermes-safe zero-swap driver (`daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`). Keeps the 4090 on warm `home` with at most 1 of 2 slots and offloads parallel testers/workers to M5 Pro and 3080.
- `swift-solo` and `gvs5h-swift-swarm32k`: Peak accuracy on the hardest reasoning, crypto, reverse engineering, or subtle multi-file bugs on 4090 Swift 1.5 125B (`xhigh`).
- `gvs5h-offload`, `offload-batch-16k`, `offload-batch-32k`, `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), and `mbp-1m` (1x 1M): Zero-4090 pools when leaving the 4090 completely free.

## Rules for Reliable Runs

- Always supply a fast deterministic `verify_cmd` that finishes in under 5 seconds and exits 0 on pass.
- Give every parallel item in `gvs5h_batch` disjoint `output_files` so workers never overwrite each other.
- Pass a `checkpoint_file` JSONL path for large batches so interrupted runs resume cleanly.
- Workers default to `GVS5H_WORKER_TOOLS=auto`: PS5 `jev-decision` picks `none` (1-shot, unlocking 31-arm `cascade-fast-22` / `cascade-32`), `python` (`run_python` + COW `ws` helpers across 4090, 3080, and M5 Pro), or `standard` (6-tool COW sandbox). Set `GVS5H_WORKER_TOOLS=0`, `1`, or `python` to override.
