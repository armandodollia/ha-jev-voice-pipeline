---
name: local-gvs5h
description: Offload coding, assembly/rebuild, reverse engineering, or parallel batch tasks with deterministic local verification to the local 4-machine GVS5H solver (RTX 4090 Basalt 0.10.0 + Apple M5 Pro Splash 1.8.1 + 4-profile RTX 3080 Strata 0.1.75.2 + PS5 jev-decision) via MCP, CLI, or native T3 Code ACP.
---

# Local GVS5H Solver

Use the `gvs5h-local` MCP server (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), or T3 Code `GVS5H Local` ACP provider to run verified work locally with zero cloud tokens. Presets and the auto-batch table are served from the always-on Steam Deck control plane (`GET /v1/gvs5h/presets`, cached locally with fallback when the Deck is unreachable):

- **RTX 4090 (Basalt `0.10.0`):** Unified 22-slot `home` (`qwen4-35b-a3b` `CodeAgent-v3-BF16-MTP`, `max-running: 22`, up to 1M ctx, 32.2 GiB free OS RAM, 152 tok/s single-stream / 820 tok/s summed decode, 20m idle spin-down), plus on-demand frontier **Mistral 5 Nano 95B-A7B Uncensored MXFP4**: `mistral5-nano` (`1x 1M` ctx, `max-running: 1`, `fp8` KV, vision off, ~136.7 tok/s warm / 159.8 tok/s answer, 10m idle spin-down) and `mistral5-nano-vision` (`1x 256K` ctx, `vision: "dynamic"`, auto-promoted by the gateway whenever an image is attached). Automatically offloaded when a game is running.
- **Apple M5 Pro (Splash `1.8.1`, `CodeAgent-v3` IQ3_XXS, `15G` cap, `--kv-format nvfp4`):** Locked to `1m` (`1` lane x 1M ctx + vision, 116.7 tok/s peak / 93.8 tok/s live median, `m5_max_lanes: 1`) across every M5 model alias (`qwen4-m5-pro`, `-1m`, `-512k`, `-swarm`, `-micro`), so batches never swap it. Governed by Splash's own memory governor instead of macOS free RAM %. Maps `reasoning_effort="medium"` -> `"low"` and forwards `thinking_token_budget`. Away from home (or with `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1`), `gvs5h-local` and `gvs5h-acp` route directly to `127.0.0.1:8095` with zero PS5 stalls.
- **RTX 3080 (Strata `0.1.75.2`, 4-profile auto-swap):**
  - `qwen4-3080-256k`: **1x 256K ctx** (long-context boards and `>120K` offload).
  - `qwen4-3080`: **2x 64K ctx** (default / mid-size boards, DFlash2).
  - `qwen4-3080-swarm`: **4x 32K ctx** (test boards and 32K batch waves).
  - `qwen4-3080-micro`: **8x 16K ctx** (stock @ 167 tok/s aggregate without per-slot DFlash2, used by 31-arm compact batches and micro boards).
- **PS5 (`PS5LM` Gemma 4 E4B):** `jev-decision` (4K ctx, `/v1/decision`, 175 to 341 ms, pure-enum schemas). Routes `gvs5h-auto`, `tool_mode` (`none`, `python`, or `standard`), `tooling_domain`, `needs_apex`, and SwarmBoard config/triage.

## Primary modes (T3 Code dropdown + CLI/MCP default)

- **`auto` (default):** PS5 smart cluster router with automatic gaming offload and Mistral 5 Nano 95B escalation.
  - Hard tasks (`needs_apex=true` + `hard_coding` / `hard_reasoning`): **`nano-solo`** for verified tasks (1x `mistral5-nano` 1M `xhigh`/`max`, verified **76/76 = 100%** on Suite 4 Hardcore, auto-escalates to **`gvs5h-nano-swarm32k`** on verify failure), **`gvs5h-nano-swarm32k`** for weak-verify or board tasks `<= 120K` chars (1x `mistral5-nano` 1M lead + PS5-controlled 5-peer 32K test swarm `4x 3080 32K + 1x M5 Pro 1M`, verified **80/80 = 100%** on Suite 6 Frontier Extreme matching Opus 5.5 high and Sonnet 5.5 high), **`gvs5h-nano-board`** for `> 120K` chars (1x `mistral5-nano` 1M lead + M5 Pro 1M + 3080 256K test board), or explicit **`gvs5h-nano-audit`** (1-slot sequential white-box Mistral 5 Nano adversarial code audit + 5-peer 32K test swarm).
  - Normal 35B tasks: **`home-race`** (zero-swap 2x 4090 + M5 Pro + 2x 3080 race, auto-escalates to `gvs5h-qwen4-256k-board`), **`apex-multi`** (fast 35B GVS5H, 78.9% Hardcore in 9.6m, 0 swap), **`gvs5h-qwen4-256k-board`** (all-35B `>=256K` board, 20/20 on 70K repo in 3.3m & 20/20 Raft in 2.7m, 54/60 clean), or **`swarm-board-32k`** (compact 32K 3-peer board).
  - Batches (`gvs5h_batch`): auto-scales across **`cascade-fast-22`** (31 arms: `22x 4090 + 1x M5 Pro + 8x 3080 16K`, `minimal`, no gate, verified compact `<= 20K` chars with tools off, 99.8% pass across 5,006 real firmware clusters), **`cascade-32`** (31 arms, `medium`, PS5 gate, unverified `<= 20K` chars), **`cascade-28-32k`** (27 arms: `22x 4090 + 1x M5 Pro + 4x 3080 32K`, `<= 56K` chars or tools on), and **`cascade-8`** (7 arms: `6x 4090 256K + 1x M5 Pro 1M`, `> 56K` chars), with slow-slot handoff to 4090, wave-tail cutoff, and automatic gaming GPU stripping.
- **`daily`:** Hermes-safe, zero-swap daily mode. Never swaps the 4090 off `home` and caps itself to at most **1 of the 2 `home` slots** so Hermes always keeps a free slot. Routes across **`daily`**, **`daily-race`**, **`gvs5h-daily`**, **`gvs5h-daily-256k`**, and **`daily-board`**.

## Explicit presets (25 clean presets, zero legacy)

All context limits below are per slot, input plus output combined (including reasoning tokens).

- **Frontier 95B Mistral 5 Nano:** `nano-solo`, `gvs5h-nano-swarm32k`, `gvs5h-nano-board`, `gvs5h-nano-audit`.
- **35B Auto single & board:** `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swarm-board-32k`.
- **Auto batch (up to 31 arms):** `cascade-fast-22`, `cascade-32`, `cascade-28-32k`, `cascade-8`.
- **Daily (Hermes-safe, 0 swap):** `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload` (M5 Pro 1M lead + size-tiered 3080 `4x 32K` / `2x 64K` / `1x 256K`), `offload-batch-16k` (9 arms), `offload-batch-32k` (5 arms), `3080-micro` (8x 16K), `3080-swarm` (4x 32K), `3080-only` (2x 64K), `micro-board-16k` (2x 16K board), `mbp-1m` (1x M5 1M standalone/offline + vision).

## Rules for reliable runs

1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 `tool_mode` routing inside an isolated COW sandbox with `.git` hidden and passing edits copied back): `none` (1-shot, unlocks 31-arm `cascade-fast-22` / `cascade-32`), `python` (`run_python` + `ws` helpers across 4090, 3080, and M5 Pro, cutting prompt tokens 30 to 46% on workspace tasks and 5.9x to 100x on high-fanout tasks), or `standard` (6-tool loop). Explicit `GVS5H_WORKER_TOOLS=0|1|python` overrides when needed.
2. Always pass a fast deterministic `verify_cmd` (exit 0 = pass) and non-overlapping `output_files` for parallel batches. Pass a `checkpoint_file` (`.jsonl`) for clean resume.
3. Respect per-slot limits: `qwen4-3080-micro` (16K), `qwen4-3080-swarm` / `qwen4-35b-a3b-swarm-32k` (32K), `qwen4-3080` (64K), `mistral5-nano-vision` / `qwen4-3080-256k` / `qwen4-35b-a3b-swarm` (256K), `mistral5-nano` / `qwen4-35b-a3b` / `qwen4-m5-pro` (up to 1M). Avoid concurrent batches with conflicting 3080 profiles so Strata does not ping-pong.
4. Keep `context_files` tight and do not run slow tools like Ghidra/REA inside `verify_cmd`.
5. `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch so all workers reuse native host libraries and repo helpers.
6. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms and closes gateway sockets so GPU slots free immediately.
