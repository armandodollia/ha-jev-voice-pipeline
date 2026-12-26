---
name: gvs5h-swarm
description: Use the local gvs5h_local MCP server for verified multi-GPU coding solves and parallel batches while keeping routine chat single-agent.
version: 2
author: hermes
license: Apache-2.0
metadata:
  hermes:
    tags: [local-llm, swarm, mcp, parallel, coding]
---

# GVS5H Local Swarm Routing

Check `gvs5h_presets` for the gateway's models and presets. The solver runs model-written code on the MCP host without an OS sandbox. Use an isolated account, container or VM without access to personal files or credentials.

## Stay single-agent by default

Keep normal conversation, quick questions, Home Assistant control, email triage and simple edits in chat. Skip solver calls for routine work. Use `gvs5h-auto` on the home cluster or `auto` on a gateway with only added machines.

## When to Call `gvs5h_local` Tools

- Call `gvs5h_presets` to inspect live cluster health, active models, and available presets/pools.
- Call `gvs5h_solve` for a hard or self-contained task that benefits from iterative verification, SwarmBoard peer testing, cross-family auditing, or Mistral 5 Nano 95B escalation.
- Call `gvs5h_batch` when you have 3 or more independent verified tasks to drain in parallel across local GPUs.

With only added machines, leave the solver preset on `auto`. It picks `solo` for one task and `batch` for many. Request `team` for peer tests only when listed. Skip the home cluster routing rules below.

## Home cluster routing

- **`auto` (default):** Self-adapting catalog router (single-call 3-field PS5 `P>=0.80` frontier gate at 269.8 ms median, modality/tool checks, warm multi-slot reuse, active-slot/lease protection, automatic gaming offload):
  - **Frontier 95B (`mistral5-nano` Unbound MXFP4, 512K / auto-1M, 158 t/s):** `nano-solo` (75/76 Suite 4 in 44.2m; prior OpenUncensored 76/76), `gvs5h-nano-swarm32k` (80/80 Suite 6, `<= 120K` chars, advisory peer tests), `gvs5h-nano-board` (`> 120K` chars), `gvs5h-nano-audit` (cross-family 3080 Qwen4 256K white-box auditor, 32K cap).
  - **Mid-tier 30B Dense (`muse-glimmer-1.5`, 8x 512K / 22x 64K, vision+video):** `glimmer-solo` (151/152 = 99.3% across 2 Suite 4 runs in 18.2m avg), `gvs5h-glimmer-board`, `cascade-glimmer-8`, `cascade-glimmer-22`.
  - **Fast 35B (`home` 22x / `home-batch` 32x `spec=0` + 64GB 3080 `1x 1M` default / `BATCH_DF2=1` + text-only M5 Pro `1m`):** `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, `swarm-board-32k`, and bulk batches `cascade-batch-32` (41 arms), `cascade-fast-22` / `cascade-32` (31 arms), `cascade-28-32k` (27 arms), `cascade-8` (7 arms).
- **`daily` (Hermes-safe, 0 heavy swap):** `daily`, `daily-batch`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, `daily-board`.
- **Gaming offload (zero 4090):** `gvs5h-offload-nano` / `nano-3080-solo` (`mistral5-3080` Compact 1M @ 50-62 t/s + CPU vision), `gvs5h-offload`, `offload-batch-16k`, `offload-batch-32k`, `3080-micro`, `3080-swarm`, `3080-only` (`1x 1M` @ 200-236 t/s), `mbp-1m`.
- **`gvs5h-overnight` (explicit opt-in only):** DeepSeek V4.1 Flash with dynamic image input (`EXL3 2.28bpw`, 42-47 t/s, `supports_tools: false`, never auto-selected). Prefer `nano-solo` / `gvs5h-nano-swarm32k` / `gvs5h-nano-audit` for faster autonomous coding with tool support.

## Rules for Reliable Runs

- Always supply a fast deterministic `verify_cmd` (<5s, exit 0 on pass).
- Give every parallel item in `gvs5h_batch` disjoint `output_files` so workers never collide.
- Pass a `checkpoint_file` JSONL path for large batches so interrupted runs resume cleanly.
- Workers default to `GVS5H_WORKER_TOOLS=auto` (`none`, `python` COW `run_python`, or `standard`). Override with `GVS5H_WORKER_TOOLS=0|1|python` if needed.
