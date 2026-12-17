---
name: local-gvs5h
description: Offload coding, assembly/rebuild, reverse engineering, or parallel batch tasks with deterministic local verification to the local 4-machine GVS5H solver (RTX 4090 Basalt + Apple M5 Pro Splash + dual-mode RTX 3080 Strata + PS5 jev-decision) via MCP, CLI, or native T3 Code ACP.
---

# Local GVS5H Solver

Use the `gvs5h-local` MCP server (`gvs5h_presets`, `gvs5h_solve`, `gvs5h_batch`), CLI (`gvs5h-solve`, `gvs5h-batch`, `gvs5h-presets`), or T3 Code `GVS5H Local` ACP provider to run verified work locally with zero cloud tokens:

- **RTX 4090 (Basalt `0.5.7`):** `qwen4-35b-a3b` (`home`, 1M ctx, 2x 512K slots, 20m idle spin-down), `qwen4-35b-a3b-swarm` (256K ctx, 6x slots, 10m idle spin-down), `qwen4-35b-a3b-swarm-32k` (**32K ctx, 8x slots**, 10m idle spin-down, used for both 32-arm and 28-arm tiers), `qwen3.8-flash-next` (125B, **256K ctx**, 1x slot, 10m idle spin-down), plus `-uncensored` variants. Automatically offloaded when a game is running.
- **Apple M5 Pro (Splash `1.8.1`, `Private-AI-US/Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-GGUF`, 13 GiB cap, `--idle-release 10m`, `--offline`, 4-mode auto-swap in ~4.6 to 7.1s via `:8096`):**
  - Full-context + vision `qwen4-m5-pro-1m` (alias `qwen4-m5-pro-512k`): **1x full 1M ctx + vision ON** (BF16 `mmproj`, only profile with vision loaded). Auto-selected when 4090 is unavailable and prompt >240K chars or contains images.
  - Default `qwen4-m5-pro`: **2x 256K ctx**, text-only (`--language-only`).
  - Swarm `qwen4-m5-pro-swarm`: **4x 64K ctx**, text-only, auto-swapped on demand by `HomeLLM Gateway` (`SplashM5Coordinator`) or local `:8096` when `cascade-32`, `swarm-28`, `cascade-28-32k`, `swarm-24`, or `mbp-swarm` runs. Automatically skipped if macOS free RAM drops below 15%.
  - Micro `qwen4-m5-pro-micro`: **5x 32K ctx**, text-only (287K resident KV, zero KV spill), exposed via `mbp-micro` for 5-slot standalone I/O-bound runs.
  - Splash reasoning fix active in both `gateway.py` and `gvs5h-local`: maps `reasoning_effort="medium"` -> `"low"` (preventing Splash's `medium` -> `high` upcast) and forwards `thinking_token_budget`. Away from home (or with `GVS5H_DIRECT_SPLASH=1` / `GVS5H_OFFLINE=1`), `gvs5h-local` and `gvs5h-acp` automatically route directly to `127.0.0.1:8095` + `:8096/switch` with zero PS5 stalls.
- **RTX 3080 (Strata `0.1.75.2`, 3-mode auto-swap):**
  - Default `qwen4-3080`: **2x 64K ctx**, cyber cvec `project:12-29`, DFlash2, CPU vision, 10m idle spin-down + game auto-offload (`\HomeStrataGameWatch`).
  - Swarm `qwen4-3080-swarm`: **4x 32K ctx** (same flags), auto-swapped on demand in ~12.6s when `cascade-28-32k`, `swarm-24`, `cascade-12`, `swarm-12`, or `3080-swarm` runs.
  - Micro `qwen4-3080-micro`: **8x 16K ctx** (same flags), auto-swapped on demand when `cascade-32`, `swarm-28`, or `3080-micro` runs.
- **PS5 (`PS5LM`):** `jev-decision` (4K ctx, `/v1/decision`, ~100-580 ms). Classifies work type, 125B escalation, manager need, `tooling_domain` (so workers reuse native host libraries like `CommonCrypto`, `OpenSSL 3`, `zlib`, `xxd`, `objdump`, `otool`, `jq`, `sqlite3`, `ffmpeg` and existing repo helpers in `tools/` and `scripts/`), and `tool_mode` (`none`, `python`, or `standard`).

## Primary modes (T3 Code dropdown + CLI/MCP default)
- **`auto` (default):** PS5 smart cluster router with automatic gaming and low-RAM offload.
  - Single tasks (`gvs5h_solve`): routes everyday verified fixes to `home-race`, unverified or >64K tasks to `home-split`, and hard crypto/RE/algorithmic tasks to `apex-cascade` (256K 125B single-shot racing a 4-slot fast pool). Reuses warm 4090 models and keeps 4090 tier sticky upward within a chat session.
  - Batches (`gvs5h_batch`): 3-tier context auto-scaling (including `context_files` sizes): picks **`cascade-32`** (32 arms: `22x 4090 32K + 2x M5 Pro 512K + 8x 3080 16K`) when PS5 classifies `tool_mode=none` (or `GVS5H_WORKER_TOOLS=0` is set) and prompt + context <= 20K chars, **`cascade-28-32k`** (28 arms: `22x 4090 32K + 2x M5 Pro 512K + 4x 3080 32K`) when prompt + context <= 56K chars, or **`cascade-8`** (8x 256K) above 56K chars. Unavailable/gaming GPUs are stripped automatically.
- **`daily`:** Hermes-safe, PC-friendly daily mode. Never swaps the 4090 off `home` (`0.3 GiB` RAM), caps itself to at most **1 of the 2 `home` slots** so Hermes always has a free slot, pushes parallel workers/exploration to `2x M5 Pro + 2x 3080 (64K)`, and auto-skips any gaming or low-RAM machine.

## Explicit presets (still fully supported for batch scripts and campaigns)
All context limits below are per slot, input plus output combined (including reasoning tokens).

- **`cascade-32` (`swarm-28` is the older 16x 4090 multiagent pool) (max 32-slot 16K compact batch):** 22x 4090 `qwen4-35b-a3b-swarm-32k` (32K) + 2x M5 Pro `qwen4-m5-pro-micro` (Splash `512x2`, used 1 at a time via `m5_max_lanes: 1`) + 8x 3080 `qwen4-3080-micro` (16K, auto-swap), `cutoff_model: qwen4-3080-micro`. Best with `GVS5H_WORKER_TOOLS=0` on compact single-JSON batches (prompt + context <= 20K chars).
- **`cascade-28-32k` (`swarm-24` is the older 16x 4090 multiagent pool) (28-slot 32K batch pool):** 22x 4090 `qwen4-35b-a3b-swarm-32k` (32K) + 2x M5 Pro `qwen4-m5-pro-swarm` (Splash `512x2`) + 4x 3080 `qwen4-3080-swarm` (32K, auto-swap), `cutoff_model: qwen4-3080-swarm`.
- **`cascade-12` / `swarm-12` (legacy 12-slot mixed pool):** 6x 4090 `qwen4-35b-a3b-swarm` (256K) + 2x M5 Pro `qwen4-m5-pro` (256K) + 4x 3080 `qwen4-3080-swarm` (32K, auto-swap), `cutoff_model: qwen4-3080-swarm`.
- **`cascade-8` / `swarm-8` (8x 256K batch pool):** 6x 4090 `qwen4-35b-a3b-swarm` + 2x M5 Pro `qwen4-m5-pro`. Use when worker input + output exceeds 32K tokens (up to 256K/slot).
- **`apex-cascade` / `apex-single` / `apex-multi` (peak accuracy, 256K 125B):** `qwen3.8-flash-next` (256K) on 4090. `apex-cascade` races the 125B single-shot (high effort) against 4 fast Qwen4 slots (`2x M5 + 2x 3080 64K`), first verified answer wins, then escalates to 125B + 4-slot multiagent. If the 4090 is down it falls back to fast race -> single-shot -> multiagent. Batch failed tasks into one `apex-*` pass so the 4090 swaps at most once.
- **`home-race` / `home-split` / `home-1m` / `home-cascade`:** Zero-swap pools on 4090 `home` (2x 512K) + 2x M5 Pro + 2x 3080 (64K).
- **`swarm-parallel`:** 3 parallel fresh-perspective workers per round on 4090 `qwen4-35b-a3b-swarm` for stubborn tasks without leaving the swarm weights.
- **`mbp-1m` (1x up to 1M + vision) / `mbp-only` (2x 256K) / `mbp-swarm` (4x 64K) / `mbp-micro` (5x 32K) / `3080-only` (2x 64K) / `3080-swarm` (4x 32K) / `3080-micro` (8x 16K):** Single-machine pools with zero 4090 usage.

## Rules for reliable runs
1. Workers default to `GVS5H_WORKER_TOOLS=auto` (PS5 `tool_mode` routing inside an isolated copy-on-write per-worker sandbox with `.git` hidden, binaries zero-copy symlinked, and passing edits copied back to `workdir`):
   - `none`: self-contained prompts (compact firmware clusters, inline JSON transforms, pure Q&A) skip tool schemas completely (1 round, automatically unlocking 32-arm `cascade-32` when <= 20K chars).
   - `python`: multi-file audits, binary/RE parsing, log triage, high-fanout parallel fetches, and compile/verify loops use one `run_python` tool with pre-imported COW `ws` helpers (`ws.files`, `ws.grep`, `ws.read`, `ws.read_bytes`, `ws.write`, `ws.edit`, `ws.sh`) across **all 3 short-think Qwen4 nodes** (RTX 4090 ThinkingCap, RTX 3080 ThinkingCap, and Apple M5 Pro Splash `ShortThink-CodeAgent-GSQ-RCO-GGUF`), cutting prompt tokens 30 to 46% on workspace coding (-18% completion tokens on M5 Pro) and 5.9x to 100x on high-fanout workflows.
   - `standard`: trivial single-file text edits use the 6-tool loop (`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`, default 12 rounds via `GVS5H_WORKER_TOOL_ROUNDS`).
   - Explicit overrides (`GVS5H_WORKER_TOOLS=0`, `1`, or `python`) still force a single mode when needed.
2. Always pass a fast deterministic `verify_cmd` (exit 0 = pass). Passing exact `output_files` is still recommended for parallel batches (to enforce disjoint ownership), though omitting `output_files` now also copies modified files back cleanly when a tool-calling worker passes.
3. Respect per-slot limits: `qwen4-3080-micro` is 16K/slot (`cascade-32`/`swarm-28`/`3080-micro`, unlocked automatically on `tool_mode=none` or `GVS5H_WORKER_TOOLS=0`), `qwen4-35b-a3b-swarm-32k` / `qwen4-3080-swarm` / `qwen4-m5-pro-micro` are 32K/slot (`cascade-32`/`cascade-28-32k`/`swarm-24`/`3080-swarm`/`mbp-micro`), `qwen4-3080` / `qwen4-m5-pro-swarm` are 64K/slot (`home-race`/`home-split`/`daily`/`3080-only`/`mbp-swarm`), 4090 swarm / 125B / M5 Pro default are 256K/slot, 4090 `home` is 512K/slot (up to 1M solo), and `qwen4-m5-pro-1m` (`mbp-1m`) is 1x up to 1M + vision. Avoid running concurrent batches that require conflicting 3080 (`64K`/`32K`/`16K`) or M5 Pro (`1m`/`256k`/`swarm`/`micro`) profiles so nodes do not ping-pong.
4. In `gvs5h_batch`, give every parallel task non-overlapping `output_files` and never let workers edit shared repo ledgers or indexes. Pass a `checkpoint_file` (`.jsonl`) for clean resume.
5. Keep `context_files` tight and do not run slow tools like Ghidra/REA inside `verify_cmd`.
6. `solve_batch` automatically runs one PS5 `tooling_domain` + `tool_mode` check per batch (even on explicit `cascade-32` / `cascade-28-32k` / `cascade-12`) so all workers receive host native libraries, repo helper paths, and the right execution mode.
7. Steering/cancel aborts active solves, races, and verification subprocesses in under 500 ms and closes gateway sockets so GPU slots free immediately.
> **4090 slot count (Dec 2026 sweep):** Basalt runs `max-running: 22`. More concurrent requests than that slow the 4090 (30 slots: -32% e2e on ~7K-token prompts; 22 arms on a 28-slot engine: -21%). `auto` picks `cascade-fast-22` (22x 4090 + 2x M5 + 8x 3080, `fast_effort: minimal`, no gate). Pools and the auto table live in `presets.json` on the Deck, which every machine fetches (`/v1/gvs5h/presets`, cached, local fallback when the Deck is unreachable). A 3080/M5 arm whose fast attempt fails hands the task to the next free 4090 slot and moves on for verified compact batches, `cascade-32` (same pool, medium effort, PS5 gate) for unverified compact ones, `cascade-28-32k` for <= 32K contexts and `cascade-8` above that.
> **M5 Pro (Dec 2026):** Splash runs the `1m` profile (1 lane x 1M, ~117 tok/s) for every M5 name (`qwen4-m5-pro`, `-1m`, `-micro`, `-swarm`, `-512k`), so batches never swap it. A second lane (`512x2`, manual only) waits 14 to 34 s for a memory claim and adds no throughput because the M5 streams most experts from SSD.

