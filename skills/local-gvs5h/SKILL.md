---
name: local-gvs5h
description: Use the GVS5H solver via MCP, CLI or T3 Code ACP for coding, assembly, rebuilds, reverse engineering and parallel batches with local verification.
---

# Local GVS5H Solver

Check `gvs5h_presets` (MCP) or `gvs5h-presets` (CLI) before choosing a preset. The gateway serves its catalog at `GET /v1/gvs5h/catalog` and presets at `GET /v1/gvs5h/presets`. Preview a chat route with `POST /v1/gvs5h/route`.

The solver runs model-written code with the local account's permissions. Worker folders and timeouts don't isolate files or environment variables. Use a VM, container or separate account without access to personal files or credentials.

## Gateway with only added machines

If the gateway generates `solo` and `batch`, leave the preset on `auto`. Use `gvs5h_solve` for one task and `gvs5h_batch` for independent tasks. Only request `team` if listed. Use the reported `model@machine` names and slot counts. Skip the home hardware and PS5 rules below. If no models are available, report that and retry once a chat model is running.

The solver checks its own streams for loops. It reads `loop_judge` from the top level of the presets response unless `GVS5H_LOOP_JUDGE` overrides it. The CLI prints batch results at the end. Use `--checkpoint` for progress.

## Home cluster hardware

- **RTX 4090 (CachyOS Linux, Basalt `0.11.0-ada.3`, +700 MHz VRAM OC, `idle-sleep`, `model-cache-mib: 28672`):** `home` (`CodeAgent-v3-IQ4NL-MTP`, `ple-io: ram`, 22x 1M, `vram-reserve-mib: 512`, 307.8 t/s live solo), `home-batch` / `qwen4-35b-a3b-batch` (32x 1M `int8` `spec=0` `ple-io: ram`, 806-870 t/s decode / 311.4 E2E), `muse-glimmer-1.5` (30B NVFP4 8x 512K / auto-1M >420K + 22x 64K swarm, vision+video), `mistral5-nano` (95B Unbound MXFP4 512K with `expert-profile` + `ram-reserve-mib: 1024` @ 220 t/s conv / 1,064 t/s struct / auto-1M >420K / `mistral5-nano-vision` 256K), and explicit/overnight `deepseek-v4.1-flash` (`EXL3 2.28bpw`, `spec=6 + route-prior=0.1 + route-tail-skip=3 + prompt-replay` @ 58.1 t/s weighted / 84.3 t/s struct / 33.4-35.2 t/s warm long-ctx, 0 loops, `auto_selectable: false`, `supports_tools: false`, `overnight_only: true`). DeepSeek accepts text and images through Basalt dynamic vision. Video is unsupported.
- **RTX 3080 (64 GB RAM, Strata `v0.2.37`, `STRATA_BATCH_DF2=1`):** 6-profile auto-swap with 45s dwell guard (`qwen4-3080` default `1x 1M` @ 200-236 t/s, `qwen4-3080-256k` `1x 256K` @ 244-286 t/s, `64k` `2x 64K` @ 193.5-251 t/s, `qwen4-3080-swarm` `4x 32K`, `qwen4-3080-micro` `8x 16K` @ 167+ t/s, and `mistral5-3080` Compact 1M + CPU Pixtral vision @ 50.2-61.8 t/s).
- **Apple M5 Pro (Splash `1.8.1`, `15G` cap, `nvfp4`, text-only):** `qwen4-m5-pro` locked to `1m` (`1` lane x 1M, 93.8-116.7 t/s, `m5_max_lanes: 1`), governed by Splash's memory governor. Automatic offline direct-local Splash fallback (`127.0.0.1:8095`) when away from home or with `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1`.
- **PS5 (`PS5LM` Gemma 4 E4B):** `jev-decision` single-call 3-field classifier (`is_trivial`, `hard_coding`, `ui_visual`, `P>=0.80` frontier swap gate, **269.8 ms** median vs 353.0 ms concurrent legacy 2-call = 1.31x faster; 60/60 trivial, 60/60 UI, 59/60 hard_coding with 0 FN) + `tool_mode` / `tooling_domain` triage.

## Home cluster modes (T3 Code ACP, CLI and MCP)

- **`auto` (default):** Self-adapting catalog router with modality/tool checks, warm multi-slot reuse, active-slot/lease protection, automatic gaming offload (`mistral5-3080` for frontier, `qwen4-3080` / `qwen4-m5-pro` for standard), and automatic Mistral 5 Nano 95B escalation on hard tasks:
  - **Frontier 95B:** `nano-solo` (Unbound MXFP4 75/76 Suite 4 in 44.2m at 158 t/s, prior OpenUncensored 76/76 in 55.3m, auto-escalates on failure), `gvs5h-nano-swarm32k` (verified 80/80 Suite 6, `<= 120K` chars, advisory peer test board), `gvs5h-nano-board` (`> 120K` chars), `gvs5h-nano-audit` (cross-family 3080 Qwen4 256K white-box auditor, 32K cap, zero 4090 swap).
  - **Mid-tier 30B Dense (UI/vision/video & wave-2):** `glimmer-solo` (151/152 = 99.3% across 2 Suite 4 runs in 18.2m avg, 3.0x faster than Nano), `gvs5h-glimmer-board`, `cascade-glimmer-8` (8x 512K), `cascade-glimmer-22` (22x 64K).
  - **Fast 35B single & board:** `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swarm-board-32k`.
  - **Bulk batches (up to 41 arms):** `cascade-batch-32` (41 arms: `32x` 4090 `home-batch` `spec=0` + `1x` M5 + `8x` 3080 16K), `cascade-fast-22` / `cascade-32` (31 arms), `cascade-28-32k` (27 arms), `cascade-8` (7 arms), with wave-boundary cross-family escalation and systemic >60% error circuit breaker.
- **`daily`:** Zero heavy-model swap, Hermes-safe mode (`daily`, `daily-batch`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`). Reuses warm multi-slot pools without evicting `home` or active heavy leases.
- **`gvs5h-overnight`:** Explicit opt-in unattended deep-work mode (never auto-selected). Uses `deepseek-v4.1-flash` (`EXL3 2.28bpw`, `LP1` zero-skip `prior=0.35 + prior-ram=0.14`, `high` default effort, `supports_tools: false`) only when explicitly requested; use `nano-solo` / `gvs5h-nano-swarm32k` / `gvs5h-nano-audit` for faster autonomous coding with tool support.
- **`deepseek-fast` (`deepseek-v4.1-flash-fast`):** Explicit opt-in fast DeepSeek alias (`P2f` routing `prior=0.50 + prior-ram=0.24 + ssd-skip=0.28 + ram-skip=0.15 + ssd-warm`, `medium` default effort, ~100 t/s bench / ~53 t/s live coding, `supports_tools: false`). Never auto-selected.
- **Gaming offload & zero-4090 standalone:** `gvs5h-offload-nano`, `nano-3080-solo`, `gvs5h-offload`, `offload-batch-16k`, `offload-batch-32k`, `3080-micro`, `3080-swarm`, `3080-only`, `micro-board-16k`, `mbp-1m`.

## Rules for Reliable Runs

1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 picks `none`, `python` single-tool `run_python` + COW `ws` helpers, or `standard` 6-tool loop). Override with `GVS5H_WORKER_TOOLS=0|1|python` when needed.
2. Always pass a fast deterministic `verify_cmd` (<5s, exit 0 = pass), disjoint `output_files` for parallel batches, and a `checkpoint_file` (`.jsonl`, auto-invalidated if prompt or `verify_cmd` changes).
3. Avoid launching competing batches with conflicting 3080 profiles; `gateway.py` enforces active leases (HTTP 409 on conflict) and a 45s 3080 profile dwell guard.
4. Keep `context_files` tight and never run slow tools (Ghidra/REA, full repo builds) inside `verify_cmd`.
5. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms, releases gateway leases immediately, and closes upstream sockets.
