---
name: local-gvs5h
description: Offload coding, assembly/rebuild, reverse engineering, or parallel batch tasks with deterministic local verification to the local 4-machine GVS5H solver (RTX 4090 CachyOS Basalt 0.10.0 + Apple M5 Pro Splash 1.8.1 + 6-profile 64GB RTX 3080 Strata v0.2.37 + PS5 jev-decision) via MCP, CLI, or native T3 Code ACP.
---

# Local GVS5H Solver

Use the `gvs5h-local` MCP server (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), or T3 Code `GVS5H Local` ACP provider to run verified work locally with zero cloud tokens.

## Live Source of Truth (Do Not Hardcode Model Lists)

Models, slots, modalities, context limits, and presets are driven by a single capability catalog and served live by the Steam Deck control plane:

- **Live catalog & capabilities:** `GET /v1/gvs5h/catalog` (synced from `cluster_catalog.json` + live Basalt/Strata/Splash overlays)
- **Live presets & batch table:** `gvs5h_presets` / `gvs5h-presets` (`GET /v1/gvs5h/presets`, cached locally with fallback)
- **Live cluster routing dry-run:** `POST /v1/gvs5h/route`

Quick hardware snapshot (always verify live state with `gvs5h_presets`):

- **RTX 4090 (CachyOS Linux, Basalt `0.10.0`, +700 MHz VRAM OC, `idle-sleep`):** `home` (`CodeAgent-v3` 22x 1M, `vram-reserve-mib: 512`, 249 t/s solo), `home-batch` / `qwen4-35b-a3b-batch` (32x 1M `int8` `spec=0`, 806-870 t/s decode / 311.4 E2E), `muse-glimmer-1.5` (30B NVFP4 8x 512K / auto-1M >420K + 22x 64K swarm, vision+video), `mistral5-nano` (95B Unbound MXFP4 512K @ 158 t/s sustained / auto-1M >420K / `mistral5-nano-vision` 256K), and explicit/overnight `deepseek-v4.1-flash` (`EXL3 2.28bpw`, `spec=8 + route-tail-skip=2` @ 42-47 t/s, `auto_selectable: false`, `supports_tools: false`, `overnight_only: true`).
- **RTX 3080 (64 GB RAM, Strata `v0.2.37`, `STRATA_BATCH_DF2=1`):** 6-profile auto-swap with 45s dwell guard (`qwen4-3080` default `1x 1M` @ 200-236 t/s, `qwen4-3080-256k` `1x 256K` @ 244-286 t/s, `64k` `2x 64K` @ 193.5-251 t/s, `qwen4-3080-swarm` `4x 32K`, `qwen4-3080-micro` `8x 16K` @ 167+ t/s, and `mistral5-3080` Compact 1M + CPU Pixtral vision @ 50.2-61.8 t/s).
- **Apple M5 Pro (Splash `1.8.1`, `15G` cap, `nvfp4`, text-only):** `qwen4-m5-pro` locked to `1m` (`1` lane x 1M, 93.8-116.7 t/s, `m5_max_lanes: 1`), governed by Splash's memory governor. Automatic offline direct-local Splash fallback (`127.0.0.1:8095`) when away from home or with `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1`.
- **PS5 (`PS5LM` Gemma 4 E4B):** `jev-decision` single-call 3-field classifier (`is_trivial`, `hard_coding`, `ui_visual`, `P>=0.80` frontier swap gate, **269.8 ms** median vs 353.0 ms concurrent legacy 2-call = 1.31x faster; 60/60 trivial, 60/60 UI, 59/60 hard_coding with 0 FN) + `tool_mode` / `tooling_domain` triage.

## Primary Modes (T3 Code ACP Dropdown + CLI/MCP)

- **`auto` (default):** Self-adapting catalog router with modality/tool checks, warm multi-slot reuse, active-slot/lease protection, automatic gaming offload (`mistral5-3080` for frontier, `qwen4-3080` / `qwen4-m5-pro` for standard), and automatic Mistral 5 Nano 95B escalation on hard tasks:
  - **Frontier 95B:** `nano-solo` (Unbound MXFP4 75/76 Suite 4 in 44.2m at 158 t/s, prior OpenUncensored 76/76 in 55.3m, auto-escalates on failure), `gvs5h-nano-swarm32k` (verified 80/80 Suite 6, `<= 120K` chars, advisory peer test board), `gvs5h-nano-board` (`> 120K` chars), `gvs5h-nano-audit` (cross-family 3080 Qwen4 256K white-box auditor, 32K cap, zero 4090 swap).
  - **Mid-tier 30B Dense (UI/vision/video & wave-2):** `glimmer-solo` (151/152 = 99.3% across 2 Suite 4 runs in 18.2m avg, 3.0x faster than Nano), `gvs5h-glimmer-board`, `cascade-glimmer-8` (8x 512K), `cascade-glimmer-22` (22x 64K).
  - **Fast 35B single & board:** `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swarm-board-32k`.
  - **Bulk batches (up to 41 arms):** `cascade-batch-32` (41 arms: `32x` 4090 `home-batch` `spec=0` + `1x` M5 + `8x` 3080 16K), `cascade-fast-22` / `cascade-32` (31 arms), `cascade-28-32k` (27 arms), `cascade-8` (7 arms), with wave-boundary cross-family escalation and systemic >60% error circuit breaker.
- **`daily`:** Zero heavy-model swap, Hermes-safe mode (`daily`, `daily-batch`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`). Reuses warm multi-slot pools without evicting `home` or active heavy leases.
- **`gvs5h-overnight`:** Explicit opt-in unattended deep-work mode (never auto-selected). Uses `deepseek-v4.1-flash` (`EXL3 2.28bpw`, 42-47 t/s, `supports_tools: false`) only when explicitly requested; use `nano-solo` / `gvs5h-nano-swarm32k` / `gvs5h-nano-audit` for faster autonomous coding with tool support.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload-nano`, `nano-3080-solo`, `gvs5h-offload`, `offload-batch-16k`, `offload-batch-32k`, `3080-micro`, `3080-swarm`, `3080-only`, `micro-board-16k`, `mbp-1m`.

## Rules for Reliable Runs

1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 picks `none`, `python` single-tool `run_python` + COW `ws` helpers, or `standard` 6-tool loop). Override with `GVS5H_WORKER_TOOLS=0|1|python` when needed.
2. Always pass a fast deterministic `verify_cmd` (<5s, exit 0 = pass), disjoint `output_files` for parallel batches, and a `checkpoint_file` (`.jsonl`, auto-invalidated if prompt or `verify_cmd` changes).
3. Avoid launching competing batches with conflicting 3080 profiles; `gateway.py` enforces active leases (HTTP 409 on conflict) and a 45s 3080 profile dwell guard.
4. Keep `context_files` tight and never run slow tools (Ghidra/REA, full repo builds) inside `verify_cmd`.
5. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms, releases gateway leases immediately, and closes upstream sockets.
