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

- `auto`: PS5 smart router. For single solves it picks `home-race`, `home-split`, or `apex-cascade`. For batches it scales by prompt plus context size and picks `cascade-20` (20x 16K slots with `GVS5H_WORKER_TOOLS=0` when input is at or under 20K chars), `cascade-16` (16x 32K slots when input is at or under 56K chars), or `cascade-8` (8x 256K slots above 56K chars).
- `daily`: Hermes-safe zero-swap parallel solve. Keeps the 4090 on its warm home model with no 125B swap and offloads extra workers to the M5 Pro and 3080.
- `apex-cascade` and `apex-single`: Use for the hardest reasoning, crypto, reverse engineering, or tricky multi-file bugs on the 4090 125B 256K model.
- `3080-micro`, `3080-swarm`, and `mbp-swarm`: Standalone zero-4090 pools when you want to leave the 4090 completely free.

## Rules for Reliable Runs

- Always supply a fast deterministic `verify_cmd` that finishes in under 5 seconds and exits 0 on pass.
- Give every parallel item in `gvs5h_batch` disjoint `output_files` so workers never overwrite each other.
- Pass a `checkpoint_file` JSONL path for large batches so interrupted runs resume cleanly.
- Workers run with full copy-on-write sandbox tool-calling by default (`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`). Only set `GVS5H_WORKER_TOOLS=0` for pure single-shot JSON or text batches that need no filesystem or shell tools.
