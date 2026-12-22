---
name: hybrid-gpu-cloud-batch
description: >-
  Combine the local 3-GPU GVS5H pool (`local-gpu-batch`: up to 31 arms across
  22x RTX 4090 + 1x Apple M5 Pro Splash + 8x RTX 3080 Strata) with parallel
  cloud `delegate_task` worker shards from one or more providers the user
  chooses (Codex, Claude, Antigravity, etc.), mapping each provider's
  fast/bulk, mid/audit, and on-demand escalation model tiers automatically via
  `orchestrator_capabilities`. Maximizes wall-clock throughput and spreads
  rate limits across subscriptions while keeping the frontier orchestrator's
  context tiny. Works standalone or paired with `rea-firmware-map`. USE FOR:
  "hybrid gpu and cloud batch", "run parallel cloud workers alongside local
  gpus", "speed up local-gpu-batch with <providers>", or scaling a verified
  queue across local GPUs and multiple cloud providers.
---

# Hybrid Local GPU + Cloud Shard Orchestration

Scale verified batch queues by **10x+** over local GPUs alone by running parallel `delegate_task` shards across **one or more user-chosen providers** alongside the local 3-GPU GVS5H loop (up to 31 arms across 22x RTX 4090 CachyOS Basalt `0.10.0` + 1x Apple M5 Pro Splash `1.8.1` + 8x RTX 3080 64GB Strata `v0.2.37`, plus wave-2 `cascade-glimmer-8`/`22` Muse Glimmer 1.5 pools and PS5 `jev-decision`, with shared presets fetched from Steam Deck `GET /v1/gvs5h/presets`) without colliding on files, git, or bloating the orchestrator's context.

Always load **`local-gpu-batch`** (`~/.agents/skills/local-gpu-batch/SKILL.md`) for local GPU wave rules (deterministic pass first, `--max-iters 2` or `3` fast-fail, 35B sizing, zero weight swaps). When running firmware reverse engineering, also load **`rea-firmware-map`** (`~/.agents/skills/rea-firmware-map/SKILL.md`).

For copy-paste packer, merger, shard-prompt, and multi-provider `delegate_task` templates, read [references/shard-patterns.md](./references/shard-patterns.md).

## Four-track model routing (single or multi-provider)

Call `orchestrator_capabilities` once first, inspect the live catalog for every provider the user requested (or ask which provider(s) to use if unspecified), and bind each provider's model IDs and effort option keys (`reasoningEffort` for Codex, `effort` for Claude, `thought_level` for Antigravity, etc.) to the three cloud tiers below. If a requested provider or model is unavailable, report it and never switch unasked.

| Track | Role and volume | Partition | Example provider mappings (verify live via `orchestrator_capabilities`) |
|---|---|---|---|
| **Local GPU pool (up to 31 arms)** | `auto` (picks `cascade-fast-22` 31x `<= 20K` chars verified tools off, `cascade-32` 31x unverified `<= 20K` chars, `cascade-28-32k` 27x `<= 56K` chars or tools on, or `cascade-8` 7x `> 56K` chars) or wave-2 `cascade-glimmer-8` / `cascade-glimmer-22` or explicit `daily` / `offload-batch-16k` / `offload-batch-32k` / `3080-micro` / `3080-swarm` / `3080-only` / `mbp-1m`, `--max-iters 2` or `3` | Head-first (largest routine items) via local daemonized wave driver (`--wave-size 62` on 31-arm, `54` on 27-arm, `14` on 7-arm, `16` on `cascade-glimmer-8`) | 22x RTX 4090 CachyOS Basalt `0.10.0` (`max-running: 22`, 247 t/s single / 820+ tok/s decode; plus Muse Glimmer 1.5 `8x 512K` @ 219 t/s or `22x 64K` @ 292 t/s) + 1x Apple M5 Pro Splash `1.8.1` (`1m` `15G` `nvfp4`, `m5_max_lanes: 1`, 93.8 to 116.7 tok/s, zero swaps) + 8x RTX 3080 64GB Strata `v0.2.37` `16K` @ 167+ tok/s (or `4x 32K` / `2x 64K` / `1x 256K` / `mistral5-3080` 5-profile auto-swap) + PS5 `jev-decision`, slow-slot 4090 handoff & wave-tail cutoff, automatic gaming offload, 0 cloud quota |
| **Cloud fast/bulk tier** | 4 to 12 parallel shards total across chosen providers, 15 to 24 small items/shard | Tail-first (smallest-to-largest), reserving `--reserve-head 124` for 31-arm `cascade-fast-22`/`cascade-32` (`108` for 27-arm `cascade-28-32k`, `28` for 7-arm `cascade-8`) | Codex: `gpt-6-luna` (`reasoningEffort: medium`) / Claude: `claude-haiku-5-5` (`effort: medium`) / Antigravity: `gemini-4-hydrogen` or `gemini-4-carbon` |
| **Cloud mid/audit tier** | 2 to 6 focused shards across chosen providers (~2 to 4 KB or 1 family/shard) | Pre-indexed excluded/audit tracks (data tables with reverse xrefs, multi-file doc-to-code reviews) | Codex: `gpt-6.1-terra` (`reasoningEffort: medium` or `high`) / Claude: `claude-sonnet-5-5` (`effort: medium` or `high`) / Antigravity: `gemini-4-neon` (`thought_level: medium`) |
| **Cloud escalation tier** | On-demand only, 1 to 2 max | Deduplicated `.local/cloud_hard_queue.jsonl` / `.local/hard_queue.jsonl` failures, cross-subsystem traces, or tiny final tail | Codex: `gpt-6.2-sol` (`reasoningEffort: high`) / Claude: `claude-opus-5-5` (`effort: high`) / Antigravity: `gemini-4-neon` (`thought_level: xhigh`) |

### Multi-provider patterns (when 2+ providers are enabled)

- **Spread bulk shards across providers:** Round-robin disjoint tail shards across each requested provider's fast/bulk tier (for example, shards 1 to 4 on Codex `gpt-6-luna`, shards 5 to 8 on Claude `claude-haiku-5-5`) to multiply concurrency and avoid hitting one subscription's rate limit.
- **Mix providers by tier:** Assign each tier to whichever requested provider fits best (for example, Codex Luna for bulk tail shards + Claude Sonnet for doc-heavy audit shards + Opus or Sol on-demand for hard escalations).
- **Cross-family escalation:** When a task fails on Provider A's fast/mid tier, escalate it to Provider B's escalation model (or Provider A's escalation model) so a different model family takes a fresh pass without paying a 4090 `nano-solo` 95B weight swap.

Never spend escalation-tier quota on bulk shards. Context limits are per slot (input + output combined), and 60K chars of dense hex/disassembly can exceed 32K tokens. For single large-context local reviews (`> 32K` total tokens), **`gvs5h-nano-board`** (Mistral 5 Nano 95B 1M lead + M5 Pro 1M + 3080 256K board) or **`nano-solo`** (Mistral 5 Nano 95B 1M solo) is the strongest long-context option; for zero-swap 35B runs, use `qwen4-35b-a3b` directly (1M/slot), `gvs5h-qwen4-256k-board` (zero-swap 35B `>=256K` fallback board), `cascade-8` (7-arm 256K batch), or `mbp-1m` (1x M5 Pro 1M standalone/offline).

For Hermes-safe daily zero-swap runs on 4090 `home`, use `daily`, `daily-race`, `gvs5h-daily`, `gvs5h-daily-256k`, or `daily-board` (max 1 of 2 `home` slots). For local mid-tier dense 30B wave-2 hard queues without cloud quota, use `cascade-glimmer-8` (`8x` Muse Glimmer 1.5 512K DFlash-2 @ 219 t/s agg), `cascade-glimmer-22` (`22x 64K` fp8 @ 292 t/s agg), `glimmer-solo`, or `gvs5h-glimmer-board`. For local frontier 95B hard-queue escalation without cloud quota, use `nano-solo` (verified hard tasks, Mistral 5 Nano 512K/auto-1M `xhigh`/`max`, 151/301 t/s, 76/76 Suite 4, auto-escalates to `gvs5h-nano-swarm32k` on verify fail), `gvs5h-nano-swarm32k` (`<= 120K` chars weak-verify/spec-heavy tasks: 1x Mistral 5 Nano lead + 5-peer 32K test swarm, 80/80 Suite 6 matching Opus 5.5 high), `gvs5h-nano-board` (`> 120K` chars: 1x Mistral 5 Nano lead + M5 Pro 1M + 3080 256K test board), or `gvs5h-nano-audit` (1-slot sequential white-box Mistral 5 Nano audit), or `gvs5h-offload-nano` / `nano-3080-solo` on the 64GB 3080 when the 4090 is gaming/offline. For unattended overnight deep single-task escalation (never for bulk queues), use `gvs5h-overnight` (4090 `deepseek-v4.1-flash` 763B MoE 1M DSpark `spec: 3` @ 40.1/123 t/s lead/auditor + max-context `qwen4-m5-pro` 1M & `qwen4-3080-256k` 256K helpers). For zero-swap 35B rescue, use `gvs5h-qwen4-256k-board` or `swarm-board-32k`. Both the 4090 and 3080 auto-offload when a game starts and spin down/sleep when idle, `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch, and `GVS5H_WORKER_TOOLS=auto` automatically selects `none` (unlocking 31-arm `cascade-fast-22` / `cascade-32`), `python` (`run_python` + COW `ws` helpers across 4090, 3080, and M5 Pro), or `standard`. See [the full preset guide](../local-gvs5h/SKILL.md) for all 32 presets and slot limits.

## Rules that prevent collisions and keep orchestrator context tiny

1. **Pre-compute live execution probes and reverse xrefs in Python first:**
   - For code/verification shards, run fast deterministic probes in the packer and write exact observed outputs plus pinned window/range parameters into each `.local/gvs5h_ctx/<batch>/<id>.md`. Pre-probed shards push local 35B and fast cloud workers from ~30 to 40% to **93 to 100%** pass rates in minutes.
   - For data/audit shards, never dump 150 to 600 unindexed items into one shard (workers will verify 1 trivial item and defer the rest). Run a whole-repo Python cross-reference scan first, split into focused single-family shards (~2 to 4 KB each), and give workers pre-extracted references so even fast/mid tiers can audit rigorously without escalating to expensive models.
2. **Pre-pack shard prompt files on disk with generator guardrails and 100% partition coverage:**
   Write `.local/cloud_shards/<shard>_prompt.txt` and `<shard>.jsonl` locally, partition ranges half-open (`lo <= key < hi`), and assert both `overlap == set()` across ALL active local manifests and ALL provider shards AND `union(all_manifests) == all_remaining_items` before final sweep waves so boundary-straddling items are never silently dropped. Include compact generator guardrails (test any batch generator on 1 item first, use fresh harness instances per case, copy exact window/target params from JSONL, avoid unhashable lists in sets/dicts and double-prefixed hex literals).
3. **Send 2-line prompts to `delegate_task` and demand <=6-line replies:**
   Never inline disassembly, context files, or task lists into `delegate_task`. Pass only:
   `"In <repo>, read .local/cloud_shards/<shard>_prompt.txt and .local/cloud_shards/<shard>.jsonl and execute all items following every rule (never touch shared ledgers or git, and return only the compact <=6-line summary)."`
4. **Strict write isolation (`isolation: "shared"`, `mode: "async"`):**
   - Every shard worker (regardless of provider) writes ONLY its own disjoint per-item `output_files`.
   - Workers NEVER edit shared ledgers (`reviewed_regions.tsv`, `fragments.json`, `inventory.md`, package manifests) and NEVER run `git` commands.
   - Each worker runs every item's `verify_cmd` itself (max 3 retries per item), deletes partial outputs if an item still fails after 3 attempts, and continues to the next item.
5. **Single-writer merge, per-shard cleanup isolation, and commit timing guard:**
   - Check the active local GPU wave's checkpoint (`done=K/N`) before running `merge_cloud_shards.py --commit`. Only commit while the local wave is safely mid-batch (for example, `< N - 2` done) or right after a local wave finishes, so `.git/index.lock` and shared ledgers never race. (Because the local packer skips items whose verified output files already exist on disk, finished cloud outputs are safe even while waiting for a quiet commit window.)
   - **Per-shard manifest isolation before `--cleanup-failed`:** Never run `merge_* --cleanup-failed` on a shared multi-shard JSONL while sibling shards in that file are still running, because it will delete in-progress outputs. Keep one manifest per worker or split out only the completed shard's manifest lines before cleaning up failed outputs.
   - Re-run every `verify_cmd` locally before appending to shared ledgers, spot-check any large audit-shard claim to reject shortcut proofs (such as claiming open-consumer data via a blanket boot copy), delete failed partial outputs (`--cleanup-failed`), deduplicate failed IDs into `.local/cloud_hard_queue.jsonl`, and stage exact verified file paths (`git add <verified files>`, never `git add -A`).
6. **Mid-wave `--checkpoint` streaming escalation, early bail, and wakeup disk checks:**
   - Once `gvs5h-batch` logs `"passed": false` to `--checkpoint`, it never touches that task's outputs again. Extract already-failed task IDs from `--checkpoint` into a strictly disjoint escalation manifest mid-wave while remaining local GPU slots keep draining.
   - **Early-bail rule:** If the first 12 to 16 tasks of a local wave show `< 15%` pass rate due to a systematic harness or ISA mismatch, stop the wave early and fix the harness or escalate the tail instead of spending 30+ minutes on doomed retries.
   - **Wakeup disk/process check:** On every 10 to 15 min `schedule` check-in, inspect output file mtimes and running processes so completed shards already sitting on disk are merged promptly even if a T3 completion notification was delayed across a server restart.

## Execution loop

1. Run the deterministic pass first (0 GPU, 0 cloud tokens) per `local-gpu-batch`.
2. Start the autonomous local GPU wave loop on the head of the queue (`auto` or explicit `cascade-fast-22` / `cascade-32` with `--wave-size 62 --max-iters 3 --commit` for compact `<= 20K` char self-contained batches where PS5 picks `tool_mode=none` or `GVS5H_WORKER_TOOLS=0`, `cascade-28-32k` with `--wave-size 54` for `<= 56K` char or tool-using tasks, `cascade-8` with `--wave-size 14` for `> 56K` char prompts, or `offload-batch-16k` / `offload-batch-32k` / `3080-micro` / `3080-swarm` if explicitly avoiding the 4090, while gaming GPUs also auto-offload automatically).
3. Call `orchestrator_capabilities` once and bind the live fast/bulk, mid/audit, and escalation model IDs + effort options for every provider the user requested (plus `opencode` `home/qwen4-3080` or `hermes` `custom:home-4090:qwen4-3080` only if the user explicitly asks to include local direct routes).
4. Pack disjoint tail shards (`--reserve-head 124 --exclude-manifests <active local manifest>` for 31-arm waves of 62, `--reserve-head 108` for 27-arm waves of 54, or `--reserve-head 28` for 7-arm waves of 14) and audit shards, and assert 0 ID overlap across local and cloud shards.
5. Fan out parallel fast/bulk shards and mid/audit shards across the chosen provider(s) (`isolation: "shared"`, `mode: "async"`), respecting T3 Code's `maxBatchThreads` limit.
6. When shards return their <=6-line summaries, run `merge_cloud_shards.py --cleanup-failed --commit` during a quiet window (never while a local GPU wave is committing).
7. Repeat Steps 4 to 6 while substantial queue remains, then drain `.local/cloud_hard_queue.jsonl` / `.local/hard_queue.jsonl` with 1 to 2 on-demand escalation-tier workers (or `nano-solo` / `gvs5h-nano-swarm32k` if preserving cloud quota).
