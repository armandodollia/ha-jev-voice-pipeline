---
name: local-gpu-batch
description: >-
  Orchestrate high-throughput local GPU-backed batch work via GVS5H
  (`gvs5h-batch`, `gvs5h-solve`, `gvs5h-local` MCP) while minimizing both
  wall-clock time and frontier cloud token usage. Use when draining large
  queues of verified coding, reverse-engineering, migration, test-generation,
  or data-extraction tasks across the local 3-GPU pool (up to 32 arms:
  22x RTX 4090 + 4x Apple M5 Pro Splash + 8x RTX 3080 Strata, plus PS5
  jev-decision) without burning cloud context or blocking GPU slots.
---

# Local GPU Batch Orchestration

Maximize throughput on the local 3-GPU GVS5H pool (scaling automatically up to **32 arms** on `cascade-32` with 22x RTX 4090 `32K` + 2x M5 Pro Splash `1.8.1` + 8x RTX 3080 `16K` Strata, **28 arms** on `cascade-28-32k` at `32K`/`64K`, or **8 arms** on `cascade-8` at `256K`, plus PS5 `jev-decision` with 4090 fallback) while keeping frontier cloud context tiny. Use this playbook whenever a project has a queue of 8+ verifiable tasks.

For reusable packer, `--check-task` validator, merger, and autonomous wave-driver code templates, read [references/patterns.md](./references/patterns.md).

## Core architecture (4 stages)

Never throw raw work straight at an LLM. Split every large queue into four stages in order:

1. **Deterministic pass first (0 GPU, 0 cloud tokens):** Write a plain script to close everything provable mechanically (padding, alignment, schema boilerplate, mechanical renames, literal lookups). Only send genuine reasoning/code-generation work to GPUs.
2. **Pack and size deterministically:** Build one Python packer that writes compact per-task context files and a `.local/batch_<wave>.jsonl` manifest.
3. **Autonomous parallel GPU drain:** Run a thin Python wave driver that loops `refresh -> pack -> gvs5h-batch -> re-verify & merge -> cleanup failed outputs -> commit` locally, reporting only a 1-line summary per wave to the frontier agent.
4. **Batched hard-queue escalation:** Collect failures in `.local/hard_queue.jsonl`, diagnose shared prompt bugs first, then batch-retry genuine hard tasks in ONE pass on `apex-single` (125B) or `swarm-parallel` so the 4090 swaps weights at most once.

## Rules that save wall-clock time

1. **Fail fast on the batch pool (`--max-iters 2` or `3`, never `5`+):**
   On `cascade-32`/`cascade-28-32k`/`cascade-12`/`cascade-8` (and `swarm-*`), passing 35B tasks typically finish in 3 to 8 minutes (2 to 6 calls). Failing tasks with `--max-iters 5` escalate into 15 to 19 multiagent calls and block a GPU slot for 35 to 45 minutes before still failing. Cap `--max-iters 2` or `3` so hard tasks fail in under 10 minutes and move to `.local/hard_queue.jsonl`. Do **not** hardcode `"max_iters"` inside individual JSONL task records if you pass `--max-iters` on the CLI, because per-task fields silently override the CLI flag.
2. **Size tasks to the 35B output sweet spot:**
   - Cap each task around **100 to 250 output lines** (roughly 100 to 160 assembly instructions or 800 to 1,100 bytes of code). Oversized tasks silently hit output-token truncation and burn 25 to 40 minutes retrying.
   - Split large targets at clean instruction/function/file boundaries before launching.
   - Cluster small sibling items (e.g., 4 to 6 gaps from the same file, capped at ~900 to 1,100 bytes total) instead of running thousands of tiny 1-item tasks.
3. **Keep `output_files` tight, share one test harness, and use PS5 auto tool-mode routing:**
   `gvs5h_solve` and `gvs5h_batch` default to `GVS5H_WORKER_TOOLS=auto`, where PS5 `jev-decision` picks `none`, `python`, or `standard` per task/batch inside an isolated copy-on-write per-worker sandbox: self-contained prompts run 1-shot (`none`, unlocking 32-arm `cascade-32` automatically when <= 20K chars), multi-file/RE/log/high-fanout tasks use single-tool `run_python` + COW `ws` helpers across **all 3 short-think Qwen4 nodes** (RTX 4090 ThinkingCap, RTX 3080 ThinkingCap, and Apple M5 Pro Splash running `ShortThink-CodeAgent-GSQ-RCO-GGUF`, cutting prompt tokens 30 to 46% on workspace coding and 5.9x to 100x on high-fanout tasks), and trivial single-file edits use `standard`. Even with tool-calling, prefer 1 primary output file per task and put boilerplate into a shared helper module so 35B workers finish fast. Explicit `GVS5H_WORKER_TOOLS=0`, `1`, or `python` still overrides `auto` when needed.
4. **Pre-compute live execution probes and pin exact parameters:**
   Never let local 35B models guess repo APIs, constructor arity, test fixtures, or expected outputs in their head. Run fast deterministic probes during packing (using the verifier's Python venv when different from the packer venv) and write the real observed outputs into each task's context file, pin exact window/range arguments in the prompt, and attach 1 short working example (`path/to/example.py:1-70`). In practice, adding live multi-fixture probes pushed `cascade-8` from ~31% pass rate (~71 min/wave) to **94 to 100% pass rates** (10 to 30 min/wave).
   Watch Python f-string literal braces when generating prompts (`{{...}}`, never `{...}`, which prints `Ellipsis` literally and breaks worker syntax).
5. **Keep one 4090 slot pinned per wave (zero 105 to 184s weight swaps) and match per-slot context limits (input + output combined):**
   - Check `gvs5h-presets` and running processes before launching so you don't contend with another batch or benchmark. Avoid running concurrent `qwen4-3080` (`2x 64K`) and `qwen4-3080-swarm` (`4x 32K`) jobs at the same time so the 3080 does not ping-pong profiles (~12.6s swap each way).
   - **32-slot 16K & 28-slot 32K auto-scaling batch modes (recommended via `auto`):**
     - **`cascade-32` (`swarm-28` is the older 16x 4090 multiagent pool) (32 arms @ 16K):** 22x 4090 `qwen4-35b-a3b-swarm-32k` (32K) + 2x M5 Pro `qwen4-m5-pro-micro` (Splash `512x2`, used 1 at a time via `m5_max_lanes: 1`) + 8x 3080 `qwen4-3080-micro` (16K, auto-swap), `cutoff_model: qwen4-3080-micro`. Auto-selected by `auto` when PS5 predicts `tool_mode=none` (or `GVS5H_WORKER_TOOLS=0` is set) and prompt + `context_files` <= 20K chars (wave size **32 to 40**).
     - **`cascade-28-32k` (`swarm-24` is the older 16x 4090 multiagent pool) (28 arms @ 32K/64K):** 22x 4090 `qwen4-35b-a3b-swarm-32k` (32K) + 2x M5 Pro `qwen4-m5-pro-swarm` (Splash `512x2`) + 4x 3080 `qwen4-3080-swarm` (32K, auto-swap), `cutoff_model: qwen4-3080-swarm`. Auto-selected by `auto` when prompt + `context_files` <= 56K chars (wave size **24 to 32**).
     - **`cascade-12` / `swarm-12` (legacy 12-slot mixed pool):** 6x 4090 256K + 2x M5 Pro 256K + 4x 3080 32K (wave size **24**). Remember `16K` and `32K` are **per slot, input plus output combined** (including reasoning), and 60K chars of dense hex/disassembly can exceed 32K tokens, so keep dense prompts well inside the slot budget.
   - **8-slot 256K batch modes (input+output > 32K/slot, or dense hex prompts):** Use **`cascade-8`** or **`swarm-8`** (6x 4090 256K/slot + 2x M5 Pro 256K/slot, wave size 16). These omit the 3080 from primary worker slots and use `qwen4-3080` (`2x 64K`) only for short `cutoff_model` calls (automatically rerouted to M5 Pro/primary if the 3080 is gaming).
   - **Zero-4090, offline Mac, & automatic gaming offload modes:** Both the 4090 and 3080 have native idle spin-down (10m/20m) and game auto-offload, and `solver.py` automatically drops any gaming GPU (or low-RAM Mac <15% free) from the active pool while waking idle-unloaded GPUs cleanly. Away from home (or with `GVS5H_DIRECT_SPLASH=1`), `gvs5h-local` automatically runs directly against local M5 Pro Splash (`127.0.0.1:8095` + `:8096/switch`). For explicit zero-4090 pools, use **`3080-micro`** (8x `qwen4-3080-micro`, 16K/slot), **`3080-swarm`** (4x `qwen4-3080-swarm`, 32K/slot), **`3080-only`** (2x `qwen4-3080`, 64K/slot), **`mbp-1m`** (1x `qwen4-m5-pro-1m`, full 1M + vision), **`mbp-only`** (2x `qwen4-m5-pro`, 256K/slot), **`mbp-swarm`** (4x `qwen4-m5-pro-swarm`, 64K/slot), or **`mbp-micro`** (5x `qwen4-m5-pro-micro`, 32K/slot).
   - **Hermes-safe daily & large-context zero-swap modes:** Use **`daily`** (caps at 1 of 2 4090 `home` slots so Hermes always has a free slot + 2x M5 Pro + 2x 3080 64K, zero 4090 swap), **`home-race` / `home-split`** (2x 4090 `home` 512K + 2x M5 Pro + 2x 3080 64K), or **`home-1m` / `home-cascade`** (`max_context_chars: 240000`). Because pooled `home-*` presets mix 4090 and 256K/64K slots, target `qwen4-35b-a3b` directly (or single `gvs5h-solve --preset home-1m`) for guaranteed >256K single large-context reviews.
   - **Hard-queue escalation (never alternate task-by-task):** Drain all normal waves first, then run ONE **`apex-single`**, **`apex-multi`**, or **`apex-cascade`** (125B `qwen3.8-flash-next` **256K/slot** on 4090, with `apex-cascade` racing 1x 125B single-shot against 2x M5 + 2x 3080 64K -> 125B + 4-slot multiagent) pass on `.local/hard_queue.jsonl`, or **`swarm-parallel`** (3 fresh workers/round on 4090 swarm, 0 swaps) for 1 to 2 stubborn items.
   - **Fallback roles & automatic native tooling:** `solve_batch` automatically runs one PS5 `tooling_domain` + `tool_mode` check once per batch so every worker receives verified host native libraries (`CommonCrypto`, `OpenSSL 3`, `zlib`, `xxd`, `objdump`, `otool`, `jq`, `sqlite3`, `ffmpeg`), existing repo helpers (`tools/`, `scripts/`), and the right tool mode (`none`, `python`, or `standard`). If the 4090 Basalt server is offline, `gateway.py` falls back to `qwen4-3080` (`64K` ctx) for requests up to ~60K estimated tokens. PS5 `jev-decision` falls back to the 4090 (`local`), not the 3080.
6. **Make `verify_cmd` fast, strict, and shell-safe:**
   - Must run in **<5 seconds** with exit code 0 on pass and an actionable first-mismatch message on fail. Never run heavy tools (Ghidra, full repo builds, network calls) inside `verify_cmd`.
   - Never embed complex shell-quoted Python `exec(...)` in `verify_cmd`. Put validation in a dedicated subcommand (e.g., `python scripts/packer.py --check-task <id> ...`).
   - Guard against accidental inflation or partial passes (union disjoint spans, verify required filenames, reject empty fields).
   - Always pass `--checkpoint .local/gvs5h_ckpt_<wave>.jsonl` so interrupted runs resume cleanly. Once `gvs5h-batch` appends `"passed": false` to `--checkpoint`, it never touches that task's outputs again, so an outer orchestrator can safely read `--checkpoint` mid-wave to stream failed IDs to an escalation track without racing active GPU slots.

## Rules that save cloud tokens

1. **Never hand-write routine batch outputs in the frontier thread:**
   Write deterministic scripts once (packer, validator, merger, wave driver) and let local GPUs do the mechanical generation and test-fix loops.
2. **Never read raw logs, transcripts, or full dumps into cloud context:**
   - Never open `transcript.jsonl`, full `batch_*_report.json` blobs, or multi-kilobyte disassembly dumps in the orchestrator.
   - Inspect only compact 1-line-per-wave status summaries and the last ~200 characters of `verify.output` for failed tasks.
3. **Run multi-wave loops as a background daemon with periodic wakeups (never 30-min silent waits):**
   Run the resumable wave driver (`--max-waves 6` to `20`) as a daemon (`IsDaemon: true`, logging to `.local/waves_daemon.log`) that loops `refresh -> pack -> gvs5h-batch -> merge -> cleanup -> commit` autonomously, and arm a **10 to 15 minute `schedule` check-in timer** (or `NotificationTimeoutSeconds: 900` on single-wave runs). This avoids 30-minute silent-wait turn cutoffs while letting the frontier agent read only 1 summary line per wave.
4. **Enforce single-writer merges and strict isolation:**
   - Give every parallel task strictly non-overlapping `output_files`.
   - Never let local workers edit shared ledgers, indexes, or manifests.
   - Exclude spans/IDs from in-flight manifests (`--exclude-manifests`) and `.local/hard_queue.jsonl` (`--exclude-hard-queue`) before packing.
   - Delete untracked `output_files` of failed tasks immediately after merging passing ones, and stage exact verified file paths (`git add <verified files>`, never `git add -A`).

## Failure triage loop (after a multi-wave run)

Inspect `.local/inv_waves_status.json` (or equivalent status file) and the 200-char failure tails in `.local/hard_queue.jsonl`:

1. **Systemic packer/prompt/harness failure (2+ tasks hit the same import, API, fixture-guess, or omitted-file error, or the first 12 to 16 tasks show `< 15%` pass rate):**
   Bail out of the wave early instead of burning 30+ minutes on doomed retries. Fix the shared harness or packer (note: edits to a shared harness imported by workers take effect live on the next retry, while packer edits take effect on the next wave). Archive and clear `.local/hard_queue.jsonl` so failed tasks are **re-packed fresh** with the improved prompt on `auto` (`cascade-32` / `cascade-28-32k` / `cascade-8`, zero weight swap) rather than replaying stale JSONL records.
2. **Isolated reasoning/logic failure (wrong assertion, tricky control flow, edge case):**
   Keep in `.local/hard_queue.jsonl`. Once 6+ accumulate (or normal waves end), run ONE batched pass on `apex-single` (125B `qwen3.8-flash-next`, `--max-iters 3`) or `swarm-parallel` (3 parallel fresh workers, zero swap).
3. **Remaining tiny tail after `apex-single`:**
   Solve directly with the frontier model or delegate focused fixes to a subagent.

## Pre-launch checklist

- [ ] Deterministic non-LLM work filtered out first
- [ ] `gvs5h-presets` healthy and no competing `gvs5h-batch` running on the 4090
- [ ] Every task has disjoint `output_files` and no shared-ledger edits
- [ ] Task size capped to ~100 to 250 output lines / ~900 to 1,100 B code cluster
- [ ] Context file includes shared-harness boilerplate, pre-computed live execution probes, pinned window/range args, and 1 short working example
- [ ] `verify_cmd` calls a clean `--check-task` validator (<5s), includes needed toolchain `PATH`, and was smoke-tested on valid and invalid inputs
- [ ] `--checkpoint` enabled, `--max-iters 2` or `3` passed on CLI (not hardcoded in JSONL), and daemonized with a 10 to 15 min check-in timer
- [ ] Wave driver cleans up failed outputs, appends failures to `.local/hard_queue.jsonl`, and logs 1 line per wave
> **4090 slot count (Dec 2026 sweep):** Basalt runs `max-running: 22`. More concurrent requests than that slow the 4090 (30 slots: -32% e2e on ~7K-token prompts; 22 arms on a 28-slot engine: -21%). `auto` picks `cascade-fast-22` (22x 4090 + 2x M5 + 8x 3080, `fast_effort: minimal`, no gate). Pools and the auto table live in `presets.json` on the Deck, which every machine fetches (`/v1/gvs5h/presets`, cached, local fallback when the Deck is unreachable). A 3080/M5 arm whose fast attempt fails hands the task to the next free 4090 slot and moves on for verified compact batches, `cascade-32` (same pool, medium effort, PS5 gate) for unverified compact ones, `cascade-28-32k` for <= 32K contexts and `cascade-8` above that.
> **M5 Pro (Dec 2026):** Splash runs the `1m` profile (1 lane x 1M, ~117 tok/s) for every M5 name (`qwen4-m5-pro`, `-1m`, `-micro`, `-swarm`, `-512k`), so batches never swap it. A second lane (`512x2`, manual only) waits 14 to 34 s for a memory claim and adds no throughput because the M5 streams most experts from SSD.

