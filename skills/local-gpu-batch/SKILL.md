---
name: local-gpu-batch
description: >-
  Orchestrate high-throughput local GPU-backed batch work via GVS5H
  (`gvs5h-batch`, `gvs5h-solve`, `gvs5h-local` MCP) while minimizing both
  wall-clock time and frontier cloud token usage. Use when draining large
  queues of verified coding, reverse-engineering, migration, test-generation,
  or data-extraction tasks across the local 3-GPU pool (up to 31 arms:
  22x RTX 4090 + 1x Apple M5 Pro Splash + 8x RTX 3080 Strata, plus PS5
  jev-decision) without burning cloud context or blocking GPU slots.
---

# Local GPU Batch Orchestration

Maximize throughput on the local 3-GPU GVS5H pool while keeping frontier cloud context tiny. Pools and auto-routing live on the Steam Deck control plane (`GET /v1/gvs5h/presets`, cached with local fallback) and auto-scale across **31 arms** (`cascade-fast-22` / `cascade-32`: `22x` RTX 4090 CachyOS Basalt `0.10.0` `max-running: 22` @ 247 t/s single / 820+ tok/s decode + `1x` Apple M5 Pro Splash `1.8.1` `1m` `nvfp4` @ 93.8 to 116.7 tok/s + `8x` RTX 3080 64GB Strata `v0.2.37` `16K` @ 167+ tok/s), **27 arms** (`cascade-28-32k`: `22x 4090 + 1x M5 Pro + 4x 3080 32K`), or **7 arms** (`cascade-8`: `6x 4090 256K + 1x M5 Pro 1M`), plus wave-2 **Muse Glimmer 1.5** pools (`cascade-glimmer-8`: `8x 512K` DFlash-2 @ 219 t/s agg; `cascade-glimmer-22`: `22x 64K` `fp8` @ 291.9 t/s agg) and PS5 `jev-decision` (Gemma 4 E4B, pure-enum schemas). Use this playbook whenever a project has a queue of 8+ verifiable tasks.

For reusable packer, `--check-task` validator, merger, and autonomous wave-driver code templates, read [references/patterns.md](./references/patterns.md).

## Core architecture (4 stages)

Never throw raw work straight at an LLM. Split every large queue into four stages in order:

1. **Deterministic pass first (0 GPU, 0 cloud tokens):** Write a plain script to close everything provable mechanically (padding, alignment, schema boilerplate, mechanical renames, literal lookups). Only send genuine reasoning/code-generation work to GPUs.
2. **Pack and size deterministically:** Build one Python packer that writes compact per-task context files and a `.local/batch_<wave>.jsonl` manifest.
3. **Autonomous parallel GPU drain:** Run a thin Python wave driver that loops `refresh -> pack -> gvs5h-batch -> re-verify & merge -> cleanup failed outputs -> commit` locally, reporting only a 1-line summary per wave to the frontier agent.
4. **Batched hard-queue escalation:** Collect failures in `.local/hard_queue.jsonl`, diagnose shared prompt bugs first, then batch-retry genuine hard tasks in ONE pass: use **`cascade-glimmer-8`** (`8x` Muse Glimmer 1.5 30B `512K` DFlash-2 @ 219 t/s agg, 3.1x fewer output tokens than Qwen4) or **`cascade-glimmer-22`** (`22x 64K` @ 291.9 t/s agg) for wave-2 mid-tier hard queues, and **`nano-solo`** (Mistral 5 Nano 95B 512K/auto-1M `xhigh`/`max`, 151/301 t/s, verified 76/76 Suite 4, auto-escalating to `gvs5h-nano-swarm32k` on verify failure), **`gvs5h-nano-swarm32k`** (`<= 120K` chars, verified 80/80 Suite 6), **`gvs5h-nano-board`** (`> 120K` chars), or **`gvs5h-nano-audit`** for remaining frontier failures so the 4090 swaps weights at most once per tier.

## Rules that save wall-clock time

1. **Fail fast on the batch pool (`--max-iters 2` or `3`, never `5`+):**
   On `cascade-fast-22` / `cascade-32` / `cascade-28-32k` / `cascade-8`, passing 35B tasks finish in 1 to 6 calls. Failing tasks with `--max-iters 5` burn 35 to 45 minutes blocking a GPU slot before still failing. Cap `--max-iters 2` or `3` so hard tasks fail fast and move to `.local/hard_queue.jsonl`. Do **not** hardcode `"max_iters"` inside individual JSONL task records if you pass `--max-iters` on the CLI, because per-task fields silently override the CLI flag.
2. **Size tasks to the 35B output sweet spot:**
   - Cap each task around **100 to 250 output lines** (roughly 100 to 160 assembly instructions or 800 to 1,100 bytes of code). Oversized tasks hit output-token truncation and waste minutes retrying.
   - Split large targets at clean instruction/function/file boundaries before launching.
   - Cluster small sibling items (for example, 4 to 6 gaps from the same file, capped at ~900 to 1,100 bytes total) instead of running thousands of tiny 1-item tasks.
3. **Keep `output_files` tight, share one test harness, and use PS5 auto tool-mode routing:**
   `gvs5h_solve` and `gvs5h_batch` default to `GVS5H_WORKER_TOOLS=auto`, where PS5 `jev-decision` picks `none`, `python`, or `standard` per task/batch inside an isolated copy-on-write per-worker sandbox: self-contained prompts run 1-shot (`none`, unlocking 31-arm `cascade-fast-22` / `cascade-32` when `<= 20K` chars), multi-file/RE/log/high-fanout tasks use single-tool `run_python` + COW `ws` helpers across all 3 Qwen4 nodes (4090, 3080, and M5 Pro Splash, cutting prompt tokens 30 to 46% on workspace coding and 5.9x to 100x on high-fanout tasks), and trivial single-file edits use `standard`. Prefer 1 primary output file per task and put boilerplate into a shared helper module so 35B workers finish fast. Explicit `GVS5H_WORKER_TOOLS=0`, `1`, or `python` overrides `auto` when needed.
4. **Pre-compute live execution probes and pin exact parameters:**
   Never let local 35B models guess repo APIs, constructor arity, test fixtures, or expected outputs in their head. Run fast deterministic probes during packing (using the verifier's Python venv when different from the packer venv) and write the real observed outputs into each task's context file, pin exact window/range arguments in the prompt, and attach 1 short working example (`path/to/example.py:1-70`). Adding live multi-fixture probes pushed batch waves from ~31% pass rate to **94 to 100% pass rates** (and 99.8% across 5,006 real firmware clusters on `cascade-fast-22`).
   Watch Python f-string literal braces when generating prompts (`{{...}}`, never `{...}`, which prints `Ellipsis` literally and breaks worker syntax).
5. **Keep one 4090 slot pinned per wave and match per-slot context limits (input + output combined):**
   - Check `gvs5h-presets` and running processes before launching so you do not contend with another batch or benchmark. Avoid running concurrent batches with conflicting 3080 profiles (`256k` / `64k` / `32k` / `16k`) so Strata does not ping-pong.
   - **Basalt 4090 cap & M5 Pro single-lane tuning:** Basalt runs `max-running: 22` (820 tok/s decode / 643 tok/s E2E; going past 22 slots degrades throughput up to -32%). Splash locks `m5_max_lanes: 1` on `1m` (`15G` cap, `--kv-format nvfp4`, 93.8 to 116.7 tok/s) for every M5 alias with zero profile swaps, governed by Splash's own memory governor instead of macOS free %. `solver.py` automatically runs slow-slot handoff (failed 3080/M5 attempts go straight to the next free 4090 slot) and wave-tail cutoff (slow nodes stop grabbing tail items once the 4090 can clear the rest faster).
   - **Auto-scaling batch tiers (recommended via `--preset auto`):**
     - **`cascade-fast-22` (31 arms @ 16K, verified compact `<= 20K` chars, tools off):** `22x 4090 32K + 1x M5 Pro 1M + 8x 3080 16K` (`minimal` effort, no PS5 gate, 4090 heavy single-shot retry on verify fail, 99.8% pass across 5,006 firmware clusters). Recommended `--wave-size 62` (2x 31 arms).
     - **`cascade-32` (31 arms @ 16K, unverified compact `<= 20K` chars, tools off):** Same 31-arm pool with `medium` effort and PS5 `jev-decision` gate. Recommended `--wave-size 62`.
     - **`cascade-28-32k` (27 arms @ 32K, `<= 56K` chars or tools on):** `22x 4090 32K + 1x M5 Pro 1M + 4x 3080 32K` with PS5 gate and slow-slot handoff to 4090. Recommended `--wave-size 54` (2x 27 arms).
     - **`cascade-8` (7 arms @ 256K, `> 56K` chars or dense hex prompts):** `6x 4090 256K + 1x M5 Pro 1M` (`qwen4-3080` only for short cutoffs). Recommended `--wave-size 14` (2x 7 arms).
   - **Gaming offload & zero-4090 standalone modes:** Both the 4090 and 3080 auto-offload when a game starts and spin down/sleep when idle. Away from home (or with `GVS5H_DIRECT_SPLASH=1`), `gvs5h-local` routes directly to local M5 Pro Splash (`127.0.0.1:8095`). Explicit zero-4090 presets: **`gvs5h-offload-nano`** (64GB 3080 `mistral5-3080` 95B 256K GVS5H + M5 Pro 1M peer), **`nano-3080-solo`** (3080 standalone 95B), **`offload-batch-16k`** (9 arms: `1x M5 Pro + 8x 3080 16K`), **`offload-batch-32k`** (5 arms: `1x M5 Pro + 4x 3080 32K`), **`gvs5h-offload`** (M5 Pro 1M lead + size-tiered 3080 `4x 32K` / `2x 64K` / `1x 256K`), **`3080-micro`** (8x 16K), **`3080-swarm`** (4x 32K), **`3080-only`** (2x 64K), **`micro-board-16k`** (2x 16K board), and **`mbp-1m`** (1x M5 Pro 1M standalone/offline + vision).
   - **Hermes-safe daily & zero-swap 35B modes:** Use **`daily`** (4-slot batch pool capped at 1 of 2 4090 `home` slots so Hermes keeps a free slot + `1x M5 Pro + 2x 3080 64K`), **`daily-race`**, **`gvs5h-daily`**, **`gvs5h-daily-256k`**, or **`daily-board`** for zero-swap Hermes-safe work. For full-cluster zero-swap 35B single/board runs, use **`home-race`**, **`apex-multi`**, **`gvs5h-qwen4-256k-board`** (all-35B `>=256K` board, 20/20 on 70K repo in 3.3m & 20/20 Raft in 2.7m), or **`swarm-board-32k`** (3-peer warm-32K rescue for `cascade-28-32k` hard tails).
   - **Hard-queue escalation (never alternate task-by-task):** Drain all Qwen4 wave-1 queues first, then run ONE batched wave-2 Muse Glimmer 1.5 pass (for larger hard queues) and/or ONE Mistral 5 Nano 95B pass over `.local/hard_queue.jsonl` so the 4090 swaps weights at most once per tier:
     - Mid-tier wave-2 hard queue (8 to 22 slots, 3.1x fewer output tokens than Qwen4): **`cascade-glimmer-8`** (`8x` Muse Glimmer 1.5 30B `512K` DFlash-2 @ 219 t/s agg, `--wave-size 16`), **`cascade-glimmer-22`** (`22x 64K` `fp8` @ 291.9 t/s agg, `--wave-size 44`), **`glimmer-solo`**, or **`gvs5h-glimmer-board`** (cross-family 3-peer board).
     - Verified hard tasks: **`nano-solo`** (Mistral 5 Nano 95B-A7B `mistral5-nano` 512K/auto-1M `xhigh`/`max`, 151/301 t/s, 1-slot, auto-escalates to `gvs5h-nano-swarm32k` on verify failure; **76/76 = 100%** Suite 4 Hardcore).
     - Weak-verify / spec-heavy hard failures (`<= 120K` chars): **`gvs5h-nano-swarm32k`** (1x Mistral 5 Nano 512K/auto-1M lead + PS5-controlled 5-peer 32K test swarm `4x 3080 32K + 1x M5 Pro 1M`; **80/80 = 100%** Suite 6 Frontier Extreme).
     - Long-context hard failures (`> 120K` chars): **`gvs5h-nano-board`** (1x Mistral 5 Nano 512K/auto-1M lead + M5 Pro 1M + 3080 256K test board).
     - Sequential white-box adversarial audit: **`gvs5h-nano-audit`** (1-slot Mistral 5 Nano coder + 5-peer 32K fuzzing swarm + sequential Mistral 5 Nano white-box adversarial auditor before Round 2).
     - Explicit overnight deep single-task escalation (never for bulk queues): **`gvs5h-overnight`** (4090 `deepseek-v4.1-flash` 763B MoE 1M DSpark `spec: 3` @ 40.1/123 t/s lead + sequential white-box auditor + max-context `qwen4-m5-pro` 1M & `qwen4-3080-256k` 256K helpers).
     - Zero-4090-swap stubborn single-task rescue: **`gvs5h-qwen4-256k-board`** or **`swarm-board-32k`**.
   - **Automatic native tooling & fallback roles:** `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch so workers reuse native host libraries (`CommonCrypto`, `OpenSSL 3`, `zlib`, `xxd`, `objdump`, `otool`, `jq`, `sqlite3`, `ffmpeg`) and repo helpers (`tools/`, `scripts/`). If the 4090 is offline, `gateway.py` falls back to `qwen4-3080` (`64K` ctx) for requests up to ~60K tokens. PS5 `jev-decision` falls back to the 4090, not the 3080.
6. **Make `verify_cmd` fast, strict, and shell-safe:**
   - Must run in **<5 seconds** with exit code 0 on pass and an actionable first-mismatch message on fail. Never run heavy tools (Ghidra, full repo builds, network calls) inside `verify_cmd`.
   - Never embed complex shell-quoted Python `exec(...)` in `verify_cmd`. Put validation in a dedicated subcommand (for example, `python scripts/packer.py --check-task <id> ...`).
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
   Bail out of the wave early instead of burning 30+ minutes on doomed retries. Fix the shared harness or packer (edits to a shared harness imported by workers take effect live on the next retry, while packer edits take effect on the next wave). Archive and clear `.local/hard_queue.jsonl` so failed tasks are **re-packed fresh** with the improved prompt on `auto` (`cascade-fast-22` / `cascade-32` / `cascade-28-32k` / `cascade-8`, zero weight swap) rather than replaying stale JSONL records.
2. **Isolated reasoning/logic failure (wrong assertion, tricky control flow, edge case):**
   Keep in `.local/hard_queue.jsonl`. Once 6+ accumulate (or normal waves end), run ONE batched pass on `nano-solo` (auto-escalates to `gvs5h-nano-swarm32k` on verify fail) or `gvs5h-nano-swarm32k` for weak-verify/spec-heavy items, or `gvs5h-qwen4-256k-board` / `swarm-board-32k` when avoiding a 95B weight swap.
3. **Remaining tiny tail after Mistral 5 Nano escalation:**
   Solve directly with the frontier model or delegate focused fixes to a subagent.

## Pre-launch checklist

- [ ] Deterministic non-LLM work filtered out first
- [ ] `gvs5h-presets` healthy (fetched via Steam Deck `/v1/gvs5h/presets`) and no competing `gvs5h-batch` running on the 4090
- [ ] Every task has disjoint `output_files` and no shared-ledger edits
- [ ] Task size capped to ~100 to 250 output lines / ~900 to 1,100 B code cluster
- [ ] Context file includes shared-harness boilerplate, pre-computed live execution probes, pinned window/range args, and 1 short working example
- [ ] `verify_cmd` calls a clean `--check-task` validator (<5s), includes needed toolchain `PATH`, and was smoke-tested on valid and invalid inputs
- [ ] `--checkpoint` enabled, `--max-iters 2` or `3` passed on CLI (not hardcoded in JSONL), wave size matched to pool (`62` for 31-arm, `54` for 27-arm, `14` for 7-arm), and daemonized with a 10 to 15 min check-in timer
- [ ] Wave driver cleans up failed outputs, appends failures to `.local/hard_queue.jsonl`, and logs 1 line per wave
