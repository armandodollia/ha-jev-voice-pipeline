---
name: local-gpu-batch
description: >-
  Orchestrate high-throughput local GPU-backed batch work via GVS5H
  (`gvs5h-batch`, `gvs5h-solve`, `gvs5h-local` MCP) while minimizing both
  wall-clock time and frontier cloud token usage. Use when draining large
  queues of verified coding, reverse-engineering, migration, test-generation,
  or data-extraction tasks across the local 3-GPU pool (up to 41 arms:
  32x RTX 4090 `home-batch` or 22x `home` + 1x Apple M5 Pro Splash + 8x RTX 3080
  Strata, plus PS5 jev-decision) without burning cloud context or blocking GPU slots.
---

# Local GPU Batch Orchestration

Run `gvs5h-presets` before sizing a batch. If the gateway generates `solo` and `batch`, use `--preset auto` and size the wave from the reported `batch` parallelism. Skip the home cluster's GPU, PS5 and escalation rules below. `gvs5h-batch` prints results only when the whole batch finishes. Follow the JSONL file specified by `--checkpoint` for progress.

The solver runs model-written code locally without an OS sandbox. Use a VM, container or separate account without access to personal files or credentials.

## Home cluster

Maximize throughput on the local 3-GPU GVS5H pool while keeping frontier cloud context tiny. Live models, slot caps, and auto-routing live on the Steam Deck control plane (`GET /v1/gvs5h/catalog` and `GET /v1/gvs5h/presets`, cached with local fallback; inspect live with `gvs5h-presets`). Auto-batch scales across **41 arms** (`cascade-batch-32`: `32x` RTX 4090 CachyOS Basalt `0.11.0-ada.3` `home-batch` `spec=0` `ple-io=ram` @ 806-870 t/s decode / 765 t/s <4K + `1x` Apple M5 Pro Splash `1.8.1` `1m` `nvfp4` + `8x` RTX 3080 64GB Strata `v0.2.37` `16K`), **31 arms** (`cascade-fast-22` / `cascade-32` on `22x` `home` `spec=8`), **27 arms** (`cascade-28-32k`), or **7 arms** (`cascade-8`), plus wave-2 **Muse Glimmer 1.5** pools (`cascade-glimmer-8` / `cascade-glimmer-22`) and PS5 `jev-decision` single-call routing. Use this playbook whenever a project has a queue of 8+ verifiable tasks.

For reusable packer, `--check-task` validator, merger, and autonomous wave-driver code templates, read [references/patterns.md](./references/patterns.md).

## Core architecture (4 stages)

Never throw raw work straight at an LLM. Split every large queue into four stages in order:

1. **Deterministic pass first (0 GPU, 0 cloud tokens):** Write a plain script to close everything provable mechanically (padding, alignment, schema boilerplate, mechanical renames, literal lookups). Only send genuine reasoning/code-generation work to GPUs.
2. **Pack and size deterministically:** Build one Python packer that writes compact per-task context files and a `.local/batch_<wave>.jsonl` manifest.
3. **Autonomous parallel GPU drain:** Run a thin Python wave driver that loops `refresh -> pack -> gvs5h-batch -> re-verify & merge -> cleanup failed outputs -> commit` locally, reporting only a 1-line summary per wave to the frontier agent.
4. **Batched hard-queue escalation:** Collect failures in `.local/hard_queue.jsonl`, diagnose shared prompt bugs first, then batch-retry genuine hard tasks in ONE pass: use **`cascade-glimmer-8`** (`8x` Muse Glimmer 1.5 30B `512K` DFlash-2 @ 219 t/s agg, 3.1x fewer output tokens than Qwen4) or **`cascade-glimmer-22`** (`22x 64K` @ 291.9 t/s agg) for wave-2 mid-tier hard queues, and **`nano-solo`** (Mistral 5 Nano 95B Unbound MXFP4 512K/auto-1M `xhigh`/`max`, 157-159 t/s, verified 75-76/76 Suite 4, auto-escalating to `gvs5h-nano-swarm32k` on verify failure), **`gvs5h-nano-swarm32k`** (`<= 120K` chars, verified 80/80 Suite 6), **`gvs5h-nano-board`** (`> 120K` chars), or **`gvs5h-nano-audit`** for remaining frontier failures so the 4090 swaps weights at most once per tier.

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
   - Check `gvs5h-presets` and running processes before launching so you do not contend with another batch or benchmark. Avoid running concurrent batches with conflicting 3080 profiles (`1m` / `256k` / `64k` / `32k` / `16k`) so Strata does not ping-pong.
   - **Basalt 4090 caps & M5 Pro single-lane tuning:** `home` runs `22` slots (`spec=8`, `vram-reserve-mib: 512`, 249 t/s solo / 760-810 t/s decode on 14.3K clusters), while `home-batch` (`qwen4-35b-a3b-batch`) runs `32` slots (`spec=0`, `int8`, `vram-reserve-mib: 512`, 806-870 t/s decode / 311.4 E2E on 14.3K clusters and 765 t/s on <4K prompts). Splash locks `m5_max_lanes: 1` on `1m` (`15G` cap, `nvfp4`, text-only, 93.8-116.7 t/s) governed by Splash's own memory governor. `solver.py` automatically runs slow-slot handoff, dynamic wave-tail cutoff, and wave-boundary cross-family escalation with a systemic >60% identical-error circuit breaker.
   - **Auto-scaling batch tiers (recommended via `--preset auto`, verify live via `gvs5h-presets`):**
     - **`cascade-batch-32` (41 arms @ 16K, verified bulk `<4K` to `14K` prompts, tools off):** `32x 4090 home-batch spec=0 + 1x M5 Pro 1M + 8x 3080 16K` (`minimal` effort, no PS5 gate). Recommended `--wave-size 82` (2x 41 arms).
     - **`cascade-fast-22` (31 arms @ 16K, zero-swap `home` verified compact `<= 20K` chars, tools off):** `22x 4090 32K + 1x M5 Pro 1M + 8x 3080 16K` (`minimal`, no gate, 99.8% pass across 5,006 firmware clusters). Recommended `--wave-size 62`.
     - **`cascade-32` (31 arms @ 16K, unverified compact `<= 20K` chars, tools off):** Same 31-arm pool with `medium` effort and PS5 gate. Recommended `--wave-size 62`.
     - **`cascade-28-32k` (27 arms @ 32K, `<= 56K` chars or tools on):** `22x 4090 32K + 1x M5 Pro 1M + 4x 3080 32K`. Recommended `--wave-size 54`.
     - **`cascade-8` (7 arms @ 256K, `> 56K` chars or dense hex prompts):** `6x 4090 256K + 1x M5 Pro 1M`. Recommended `--wave-size 14`.
   - **Gaming offload & zero-4090 standalone modes:** Both the 4090 and 3080 auto-offload when a game starts. Away from home (`GVS5H_DIRECT_SPLASH=1`), `gvs5h-local` routes directly to local M5 Pro Splash (`127.0.0.1:8095`). Zero-4090 presets: `gvs5h-offload-nano` / `nano-3080-solo` (`mistral5-3080` 95B Compact 1M @ 50-62 t/s + CPU vision), `offload-batch-16k` (9 arms), `offload-batch-32k` (5 arms), `gvs5h-offload`, `3080-micro`, `3080-swarm`, `3080-only` (`1x 1M` @ 200-236 t/s), `micro-board-16k`, and `mbp-1m` (text-only).
   - **Hermes-safe daily & zero-swap 35B modes:** Use **`daily`** / **`daily-batch`** (zero heavy swap, concrete 4-slot pool), `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, or `daily-board`. For full-cluster zero-swap 35B single/board runs, use `home-race`, `apex-multi`, `gvs5h-qwen4-256k-board`, or `swarm-board-32k`.
   - **Hard-queue escalation (never alternate task-by-task):** Drain Qwen4 wave-1 first, then run ONE wave-2 Muse Glimmer 1.5 pass (`cascade-glimmer-8` / `cascade-glimmer-22`) and/or ONE Mistral 5 Nano 95B Unbound MXFP4 pass (`nano-solo` / `gvs5h-nano-swarm32k` / `gvs5h-nano-board` / `gvs5h-nano-audit`) over `.local/hard_queue.jsonl` (or enable `wave_escalate=True`). Keep `gvs5h-overnight` (experimental DeepSeek V4.1 Flash with dynamic image input `EXL3 2.28bpw`, `spec=6 + route-prior=0.1 + route-tail-skip=3 + prompt-replay` @ 58.1 t/s weighted / 33.4-35.2 t/s warm long-ctx, `supports_tools: false`) strictly opt-in and never for bulk queues.
   - **Automatic native tooling & fallback roles:** `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch so workers reuse native host libraries (`CommonCrypto`, `OpenSSL 3`, `zlib`, `xxd`, `objdump`, `otool`, `jq`, `sqlite3`, `ffmpeg`) and repo helpers (`tools/`, `scripts/`). If the 4090 is offline, `gateway.py` falls back to `qwen4-3080` (`1x 1M` default) for requests up to ~900K tokens. PS5 `jev-decision` falls back to the 4090, not the 3080.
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
- [ ] `gvs5h-presets` shows the expected gateway and pool, with no competing batch on those machines
- [ ] Every task has disjoint `output_files` and no shared-ledger edits
- [ ] Task size capped to ~100 to 250 output lines / ~900 to 1,100 B code cluster
- [ ] Context file includes shared-harness boilerplate, pre-computed live execution probes, pinned window/range args, and 1 short working example
- [ ] `verify_cmd` calls a clean `--check-task` validator (<5s), includes needed toolchain `PATH`, and was smoke-tested on valid and invalid inputs
- [ ] `--checkpoint` enabled, `--max-iters 2` or `3` passed on CLI (not hardcoded in JSONL), wave size matched to pool (`62` for 31-arm, `54` for 27-arm, `14` for 7-arm), and daemonized with a 10 to 15 min check-in timer
- [ ] Wave driver cleans up failed outputs, appends failures to `.local/hard_queue.jsonl`, and logs 1 line per wave
