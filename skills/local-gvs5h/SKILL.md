---
name: local-gvs5h
description: Offload coding, assembly/rebuild, reverse engineering, or parallel batch tasks with deterministic local verification to the local 4-machine GVS5H solver (RTX 4090 Basalt + Apple M5 Pro Splash + 4-mode RTX 3080 Strata + PS5 jev-decision) via MCP, CLI, or native T3 Code ACP.
---

# Local GVS5H Solver

Use the `gvs5h-local` MCP server (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), or T3 Code `GVS5H Local` ACP provider to run verified work locally with zero cloud tokens:

- **RTX 4090 (Basalt):** `qwen4-35b-a3b` (`home`, unified 22-slot CodeAgent-v3 Qwen4 35B-A3B, up to 1M ctx, 20m idle spin-down), `qwen3.8-flash-next` (Swift 1.5 125B, **256K ctx**, 1x slot, 10m idle spin-down), and `qwen3.8-flash-next-2x128k` (**2x 128K** slots via `max-running: 2`). Automatically offloaded when a game is running.
- **Apple M5 Pro (Splash `1m` profile, `CodeAgent-v3` Qwen4 35B-A3B IQ3_XXS):** **1x up to 1M ctx** (`qwen4-m5-pro` / `qwen4-m5-pro-1m`), governed by Splash memory pressure (`m5_max_lanes: 1`, `free_pct` advisory). Splash reasoning fix maps `medium` -> `low` and forwards `thinking_token_budget`. Away from home (or with `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1`), `gvs5h-local` and `gvs5h-acp` route directly to `127.0.0.1:8095` with zero PS5 stalls.
- **RTX 3080 (Strata, 4-mode auto-swap):**
  - `qwen4-3080-256k`: **1x 256K ctx** (long-context boards and >120K offload).
  - `qwen4-3080`: **2x 64K ctx** (default / mid-size boards).
  - `qwen4-3080-swarm`: **4x 32K ctx** (test boards and 32K batch waves).
  - `qwen4-3080-micro`: **8x 16K ctx** (31-arm compact batches and micro boards).
- **PS5 (`PS5LM`):** `jev-decision` (4K ctx, `/v1/decision`, ~100-580 ms). Classifies work type, 125B escalation, manager need, `tooling_domain`, and `tool_mode` (`none`, `python`, or `standard`).

## Primary modes (T3 Code dropdown + CLI/MCP default)
- **`auto` (default):** PS5 smart cluster router with automatic gaming offload and Swift 1.5 125B escalation.
  - Hard tasks (`needs_125b=true` + `hard_coding` / `hard_reasoning`): **`swift-solo`** (auto-escalates to **`gvs5h-swift-swarm32k`** on verify failure), **`gvs5h-swift-swarm32k`** (125B lead + 4x 3080 32K + 1x M5 Pro test board, `<= 120K` chars), **`gvs5h-swift-board`** (`> 120K` chars with `M5 Pro + 3080-256k`), or **`swift-2x128k-board`** (explicit `2x 128K` 125B leads + 35B testers with `lead_only_winners`).
  - Normal 35B tasks: **`home-race`** (managerless 4090 + M5 Pro + 3080 race, auto-escalates to `gvs5h-qwen4-256k-board`), **`apex-multi`**, **`gvs5h-qwen4-256k-board`**, or **`swarm-board-32k`** (explicit 32K board).
  - Batches (`gvs5h_batch`): scales automatically across **`cascade-fast-22`** (31 arms), **`cascade-32`** (31 arms, `<= 20K` chars), **`cascade-28-32k`** (27 arms, `<= 56K` chars), and **`cascade-8`** (7 arms, `> 56K` chars), stripping gaming GPUs automatically.
- **`daily`:** Hermes-safe, zero-swap daily mode. Never swaps the 4090 off `home` and caps itself to at most **1 of the 2 `home` slots** so Hermes always keeps a free slot. Routes across **`daily`**, **`daily-race`**, **`gvs5h-daily`**, **`gvs5h-daily-256k`**, and **`daily-board`**.

## Explicit presets (25 clean presets, zero legacy)
All context limits below are per slot, input plus output combined (including reasoning tokens).

- **125B Swift 1.5:** `swift-solo`, `gvs5h-swift-swarm32k`, `gvs5h-swift-board`, `swift-2x128k-board`.
- **35B Auto single & board:** `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swarm-board-32k`.
- **Auto batch (up to 31 arms):** `cascade-fast-22`, `cascade-32`, `cascade-28-32k`, `cascade-8`.
- **Daily (Hermes-safe, 0 swap):** `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload` (M5 Pro + size-tiered 3080 32K/64K/256K), `offload-batch-16k` (9 arms), `offload-batch-32k` (5 arms), `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), `micro-board-16k` (2x 16K board), `mbp-1m` (1x M5 1M standalone/offline).

## Rules for reliable runs
1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 `tool_mode` routing inside an isolated COW sandbox with `.git` hidden and passing edits copied back): `none` (1-shot, unlocks 31-arm `cascade-fast-22` / `cascade-32`), `python` (`run_python` + `ws` helpers across 4090, 3080, and M5 Pro), or `standard` (6-tool loop). Explicit `GVS5H_WORKER_TOOLS=0|1|python` overrides when needed.
2. Always pass a fast deterministic `verify_cmd` (exit 0 = pass) and non-overlapping `output_files` for parallel batches. Pass a `checkpoint_file` (`.jsonl`) for clean resume.
3. Respect per-slot limits: `qwen4-3080-micro` (16K), `qwen4-3080-swarm` (32K), `qwen4-3080` (64K), `qwen3.8-flash-next-2x128k` (128K), `qwen3.8-flash-next` / `qwen4-3080-256k` (256K), `qwen4-35b-a3b` / `qwen4-m5-pro` (up to 1M). Avoid concurrent batches with conflicting 3080 profiles so Strata does not ping-pong.
4. Keep `context_files` tight and do not run slow tools like Ghidra/REA inside `verify_cmd`.
5. `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch so all workers reuse native host libraries and repo helpers.
6. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms and closes gateway sockets so GPU slots free immediately.
