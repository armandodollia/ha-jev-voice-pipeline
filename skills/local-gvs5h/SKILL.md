---
name: local-gvs5h
description: Offload coding, assembly/rebuild, reverse engineering, or parallel batch tasks with deterministic local verification to the local 4-machine GVS5H solver (RTX 4090 Basalt + Apple M5 Pro Splash + dual-mode RTX 3080 Strata + PS5 jev-decision) via MCP, CLI, or native T3 Code ACP.
---

# Local GVS5H Solver

Use the `gvs5h-local` MCP server (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), or T3 Code `GVS5H Local` ACP provider to run verified work locally with zero cloud tokens:

- **RTX 4090 (Basalt `0.5.7`):** `qwen4-35b-a3b` (`home`, 1M ctx, 2x 512K slots, 20m idle spin-down), `qwen4-35b-a3b-swarm` (256K ctx, 6x slots, 10m idle spin-down), `qwen4-35b-a3b-swarm-32k` (**32K ctx, 8x slots**, 10m idle spin-down, used for both 20-arm and 16-arm tiers), `qwen3.8-flash-next` (125B, **256K ctx**, 1x slot, 10m idle spin-down), plus `-uncensored` variants. Automatically offloaded when a game is running.
- **Apple M5 Pro (Splash `1.8.1`, dual-mode auto-swap via `:8096`):**
  - Default `qwen4-m5-pro`: **2x 256K ctx**, 13 GiB cap, 10m idle release.
  - Swarm `qwen4-m5-pro-swarm`: **4x 32K ctx**, auto-swapped on demand in ~3 to 5s by `HomeLLM Gateway` (`SplashM5Coordinator`) when `cascade-20`, `swarm-20`, `cascade-16`, `swarm-16`, or `mbp-swarm` runs. Automatically skipped if macOS free RAM drops below 15%.
- **RTX 3080 (Strata `0.1.75.2`, 3-mode auto-swap):**
  - Default `qwen4-3080`: **2x 64K ctx**, cyber cvec `project:12-29`, DFlash2, CPU vision, 10m idle spin-down + game auto-offload (`\HomeStrataGameWatch`).
  - Swarm `qwen4-3080-swarm`: **4x 32K ctx** (same flags), auto-swapped on demand in ~12.6s when `cascade-16`, `swarm-16`, `cascade-12`, `swarm-12`, or `3080-swarm` runs.
  - Micro `qwen4-3080-micro`: **8x 16K ctx** (same flags), auto-swapped on demand when `cascade-20`, `swarm-20`, or `3080-micro` runs.
- **PS5 (`PS5LM`):** `jev-decision` (4K ctx, `/v1/decision`, ~100-580 ms). Classifies work type, 125B escalation, manager need, `tooling_domain` (so workers reuse native host libraries like `CommonCrypto`, `OpenSSL 3`, `zlib`, `xxd`, `objdump`, `otool`, `jq`, `sqlite3`, `ffmpeg` and existing repo helpers in `tools/` and `scripts/`), and `tool_mode` (`none`, `python`, or `standard`).

## Primary modes (T3 Code dropdown + CLI/MCP default)
- **`auto` (default):** PS5 smart cluster router with automatic gaming and low-RAM offload.
  - Single tasks (`gvs5h_solve`): routes everyday verified fixes to `home-race`, unverified or >64K tasks to `home-split`, and hard crypto/RE/algorithmic tasks to `apex-cascade` (256K 125B + 4-slot fast race). Reuses warm 4090 models and keeps 4090 tier sticky upward within a chat session.
  - Batches (`gvs5h_batch`): 3-tier context auto-scaling (including `context_files` sizes): picks **`cascade-20`** (20 arms: `8x 4090 32K + 4x M5 Pro 32K + 8x 3080 16K`) when PS5 classifies `tool_mode=none` (or `GVS5H_WORKER_TOOLS=0` is set) and prompt + context <= 20K chars, **`cascade-16`** (16 arms: `8x 4090 32K + 4x M5 Pro 32K + 4x 3080 32K`) when prompt + context <= 56K chars, or **`cascade-8`** (8x 256K) above 56K chars. Unavailable/gaming GPUs are stripped automatically.
- **`daily`:** Hermes-safe, PC-friendly daily mode. Never swaps the 4090 off `home` (`0.3 GiB` RAM), caps itself to at most **1 of the 2 `home` slots** so Hermes always has a free slot, pushes parallel workers/exploration to `2x M5 Pro + 2x 3080 (64K)`, and auto-skips any gaming or low-RAM machine.

## Explicit presets (still fully supported for batch scripts and campaigns)
All context limits below are per slot, input plus output combined (including reasoning tokens).

- **`cascade-20` / `swarm-20` (max 20-slot 16K compact batch):** 8x 4090 `qwen4-35b-a3b-swarm-32k` (32K) + 4x M5 Pro `qwen4-m5-pro-swarm` (32K, auto-swap) + 8x 3080 `qwen4-3080-micro` (16K, auto-swap), `cutoff_model: qwen4-3080-micro`. Best with `GVS5H_WORKER_TOOLS=0` on compact single-JSON batches (prompt + context <= 20K chars).
- **`cascade-16` / `swarm-16` (16-slot 32K batch pool):** 8x 4090 `qwen4-35b-a3b-swarm-32k` (32K) + 4x M5 Pro `qwen4-m5-pro-swarm` (32K, auto-swap) + 4x 3080 `qwen4-3080-swarm` (32K, auto-swap), `cutoff_model: qwen4-3080-swarm`.
- **`cascade-12` / `swarm-12` (legacy 12-slot mixed pool):** 6x 4090 `qwen4-35b-a3b-swarm` (256K) + 2x M5 Pro `qwen4-m5-pro` (256K) + 4x 3080 `qwen4-3080-swarm` (32K, auto-swap), `cutoff_model: qwen4-3080-swarm`.
- **`cascade-8` / `swarm-8` (8x 256K batch pool):** 6x 4090 `qwen4-35b-a3b-swarm` + 2x M5 Pro `qwen4-m5-pro`. Use when worker input + output exceeds 32K tokens (up to 256K/slot).
- **`apex-cascade` / `apex-single` / `apex-multi` (peak accuracy, 256K 125B):** `qwen3.8-flash-next` (256K) on 4090. `apex-cascade` races 4 fast Qwen4 slots (`2x M5 + 2x 3080 64K`) -> 1x 125B single-shot -> 125B + 4-slot multiagent. Batch failed tasks into one `apex-*` pass so the 4090 swaps at most once.
- **`home-race` / `home-split` / `home-1m` / `home-cascade`:** Zero-swap pools on 4090 `home` (2x 512K) + 2x M5 Pro + 2x 3080 (64K).
- **`swarm-parallel`:** 3 parallel fresh-perspective workers per round on 4090 `qwen4-35b-a3b-swarm` for stubborn tasks without leaving the swarm weights.
- **`mbp-only` (2x 256K) / `mbp-swarm` (4x 32K) / `3080-only` (2x 64K) / `3080-swarm` (4x 32K) / `3080-micro` (8x 16K):** Single-machine pools with zero 4090 usage.

## Rules for reliable runs
1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 `tool_mode` + model-aware routing inside an isolated copy-on-write per-worker sandbox with `.git` hidden, binaries zero-copy symlinked, and passing edits copied back to `workdir`):
   - `none`: self-contained prompts (compact firmware clusters, inline JSON transforms, pure Q&A) skip tool schemas completely (1 round, automatically unlocking 20-arm `cascade-20` when <= 20K chars).
   - `python`: multi-file audits, binary/RE parsing, log triage, high-fanout parallel fetches, and compile/verify loops use one `run_python` tool with pre-imported COW `ws` helpers (`ws.files`, `ws.grep`, `ws.read`, `ws.read_bytes`, `ws.write`, `ws.edit`, `ws.sh`) on RTX 4090 and RTX 3080 (`ThinkingCap` Qwen4, cutting prompt tokens 31 to 46% on workspace tasks and 12.8x to 100x on 22-fetch branching workflows). Apple M5 Pro Splash (stock Qwen4) also uses `run_python` for high-fanout inspection/batch/data/API/RE work (`research`, `bulk_batch`, `data_parse`, `web_api`, `binary_re`, plus all `swarm_explore` scouts, where it runs 1.5x to 7.2x faster with 5.9x to 100x fewer prompt tokens), and stays on `standard` 6-tool mode for general code editing.
   - `standard`: trivial single-file text edits use the 6-tool loop (`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`, default 12 rounds via `GVS5H_WORKER_TOOL_ROUNDS`).
   - Explicit overrides (`GVS5H_WORKER_TOOLS=0`, `1`, or `python`) still force a single mode when needed.
2. Always pass a fast deterministic `verify_cmd` (exit 0 = pass). Passing exact `output_files` is still recommended for parallel batches (to enforce disjoint ownership), though omitting `output_files` now also copies modified files back cleanly when a tool-calling worker passes.
3. Respect per-slot limits: `qwen4-3080-micro` is 16K/slot (`cascade-20`/`swarm-20`/`3080-micro`, unlocked automatically on `tool_mode=none` or `GVS5H_WORKER_TOOLS=0`), `qwen4-35b-a3b-swarm-32k` / `qwen4-m5-pro-swarm` / `qwen4-3080-swarm` are 32K/slot (`cascade-20`/`cascade-16`/`swarm-16`/`3080-swarm`/`mbp-swarm`), `qwen4-3080` is 64K/slot (`home-race`/`home-split`/`daily`/`3080-only`), 4090 swarm / 125B / M5 Pro default are 256K/slot, and 4090 `home` is 512K/slot (up to 1M solo). Avoid running concurrent batches that require conflicting 3080 (`64K`/`32K`/`16K`) or M5 Pro (`256K`/`32K`) profiles so nodes do not ping-pong.
4. In `gvs5h_batch`, give every parallel task non-overlapping `output_files` and never let workers edit shared repo ledgers or indexes. Pass a `checkpoint_file` (`.jsonl`) for clean resume.
5. Keep `context_files` tight and do not run slow tools like Ghidra/REA inside `verify_cmd`.
6. `solve_batch` automatically runs one PS5 `tooling_domain` + `tool_mode` check per batch (even on explicit `cascade-20` / `cascade-16` / `cascade-12`) so all workers receive host native libraries, repo helper paths, and the right execution mode.
7. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms and closes gateway sockets so GPU slots free immediately.
