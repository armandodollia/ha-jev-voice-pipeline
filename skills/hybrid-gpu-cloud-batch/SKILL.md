---
name: hybrid-gpu-cloud-batch
description: >-
  Combine the local 3-GPU GVS5H pool (`local-gpu-batch`: up to 32 arms across
  22x RTX 4090 + 2x M5 Pro Splash + 8x RTX 3080 Strata) with parallel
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
> **4090 slot count (Dec 2026 sweep):** Basalt runs `max-running: 22`. More concurrent requests than that slow the 4090 (30 slots: -32% e2e on ~7K-token prompts; 22 arms on a 28-slot engine: -21%). `auto` picks `cascade-fast-22` (22x 4090 + 2x M5 + 8x 3080, `fast_effort: minimal`, no gate). Pools and the auto table live in `presets.json` on the Deck, which every machine fetches (`/v1/gvs5h/presets`, cached, local fallback when the Deck is unreachable). A 3080/M5 arm whose fast attempt fails hands the task to the next free 4090 slot and moves on for verified compact batches, `cascade-32` (same pool, medium effort, PS5 gate) for unverified compact ones, `cascade-28-32k` for <= 32K contexts and `cascade-8` above that.
> **M5 Pro (Dec 2026):** Splash runs the `1m` profile (1 lane x 1M, ~117 tok/s) for every M5 name (`qwen4-m5-pro`, `-1m`, `-micro`, `-swarm`, `-512k`), so batches never swap it. A second lane (`512x2`, manual only) waits 14 to 34 s for a memory claim and adds no throughput because the M5 streams most experts from SSD.


Scale verified batch queues by **10x+** over local GPUs alone by running parallel `delegate_task` shards across **one or more user-chosen providers** alongside the local 3-GPU GVS5H loop (up to 32 arms across 22x RTX 4090 + 2x M5 Pro Splash + 8x RTX 3080 Strata) without colliding on files, git, or bloating the orchestrator's context.

Always load **`local-gpu-batch`** (`~/.agents/skills/local-gpu-batch/SKILL.md`) for local GPU wave rules (deterministic pass first, `--max-iters 2` or `3` fast-fail, 35B sizing, zero weight swaps). When running firmware reverse engineering, also load **`rea-firmware-map`** (`~/.agents/skills/rea-firmware-map/SKILL.md`).

For copy-paste packer, merger, shard-prompt, and multi-provider `delegate_task` templates, read [references/shard-patterns.md](./references/shard-patterns.md).

## Four-track model routing (single or multi-provider)

Call `orchestrator_capabilities` once first, inspect the live catalog for every provider the user requested (or ask which provider(s) to use if unspecified), and bind each provider's model IDs and effort option keys (`reasoningEffort` for Codex, `effort` for Claude, `thought_level` for Antigravity, etc.) to the three cloud tiers below. If a requested provider or model is unavailable, report it and never switch unasked.

| Track | Role and volume | Partition | Example provider mappings (verify live via `orchestrator_capabilities`) |
|---|---|---|---|
| **Local GPU pool (up to 32 arms)** | `auto` (picks `cascade-32` 32x <=16K when PS5 picks `tool_mode=none` or `GVS5H_WORKER_TOOLS=0`, `cascade-28-32k` 28x <=32K, or `cascade-8` 8x 256K) or explicit `cascade-32` / `cascade-28-32k` / `cascade-12` / `cascade-8` / `daily` / `3080-micro` / `3080-swarm` / `mbp-swarm` / `mbp-micro` / `mbp-1m`, `--max-iters 2` or `3` | Head-first (largest routine items) via local daemonized wave driver (`--wave-size 24` to `64`) | Up to 22x RTX 4090 `qwen4-35b-a3b-swarm-32k` (32K) or 6x 256K + M5 Pro `qwen4-m5-pro-swarm` (64K Splash `1.8.1` `ShortThink-CodeAgent`, auto-swap, capped at 1 lane by `m5_max_lanes`) or 5x 32K (`mbp-micro`) / 2x 256K / 1x 1M+vision (`mbp-1m`) + 8x RTX 3080 `qwen4-3080-micro` (16K) or 4x 32K Strata auto-swap + PS5 `jev-decision`, automatic gaming/low-RAM offload & offline Mac direct Splash, 0 cloud quota |
| **Cloud fast/bulk tier** | 4 to 12 parallel shards total across chosen providers, 15 to 24 small items/shard | Tail-first (smallest-to-largest), reserving `--reserve-head 112` to `128` for 32-arm `cascade-32` (`48` to `64` on 28-arm `cascade-28-32k`, `20` to `32` on 8-arm) | Codex: `gpt-6-luna` (`reasoningEffort: medium`) / Claude: `claude-haiku-5-5` (`effort: medium`) / Antigravity: `gemini-4-hydrogen` or `gemini-4-carbon` |
| **Cloud mid/audit tier** | 2 to 6 focused shards across chosen providers (~2 to 4 KB or 1 family/shard) | Pre-indexed excluded/audit tracks (data tables with reverse xrefs, multi-file doc-to-code reviews) | Codex: `gpt-6.1-terra` (`reasoningEffort: medium` or `high`) / Claude: `claude-sonnet-5-5` (`effort: medium` or `high`) / Antigravity: `gemini-4-neon` (`thought_level: medium`) |
| **Cloud escalation tier** | On-demand only, 1 to 2 max | Deduplicated `.local/cloud_hard_queue.jsonl` / `.local/hard_queue.jsonl` failures, cross-subsystem traces, or tiny final tail | Codex: `gpt-6.2-sol` (`reasoningEffort: high`) / Claude: `claude-opus-5-5` (`effort: high`) / Antigravity: `gemini-4-neon` (`thought_level: xhigh`) |

### Multi-provider patterns (when 2+ providers are enabled)
- **Spread bulk shards across providers:** Round-robin disjoint tail shards across each requested provider's fast/bulk tier (for example, shards 1 to 4 on Codex `gpt-6-luna`, shards 5 to 8 on Claude `claude-haiku-5-5`) to multiply concurrency and avoid hitting one subscription's rate limit.
- **Mix providers by tier:** Assign each tier to whichever requested provider fits best (for example, Codex Luna for bulk tail shards + Claude Sonnet for doc-heavy audit shards + Opus or Sol on-demand for hard escalations).
- **Cross-family escalation:** When a task fails on Provider A's fast/mid tier, escalate it to Provider B's escalation model (or Provider A's escalation model) so a different model family takes a fresh pass without paying a 105 to 184s 4090 `apex-single` weight swap.

Never spend escalation-tier quota on bulk shards. Context limits are per slot (input + output combined), and 60K chars of dense hex/disassembly can exceed 32K tokens. For single large-context local reviews (>32K total tokens), use `qwen4-35b-a3b` directly (1M/slot) or 256K-only presets (`swarm-8` / `cascade-8` / `mbp-only`, noting they still use `qwen4-3080` for short cutoffs). Do not assume a pooled `home-1m` batch guarantees a 1M slot, because `home-1m` mixes 2x 4090 1M slots with 2x M5 Pro 256K slots.

For one hard case, `swarm-parallel` uses three perspectives on the 4090. For daily/zero-swap runs on 4090 `home`, use `daily` (Hermes-safe, max 1 of 2 `home` slots), `home-race`, `home-split`, or `home-cascade`. The 125B model `qwen3.8-flash-next` has **256K** tokens per slot. Choose `apex-single` for one solver, `apex-multi` for multiple roles, `apex-cascade` for 1x 125B single-shot racing a 4-slot fast pool -> 125B + 4-slot multiagent escalation, or `apex-het` for 4090 planning with M5 Pro workers. Both the 4090 and 3080 auto-offload when a game starts and spin down when idle, `solve_batch` runs one PS5 `tooling_domain` + `tool_mode` check per batch so local workers reuse native OS libraries and repo helpers, and `GVS5H_WORKER_TOOLS=auto` automatically selects `none` (1-shot, unlocking 32-arm `cascade-32`), `python` (`run_python` + COW `ws` helper across all 3 short-think Qwen4 nodes: 4090, 3080, and M5 Pro Splash), or `standard` (6-tool loop). Explicit `GVS5H_WORKER_TOOLS=0|1|python` still overrides when needed. See [the full preset guide](../local-gvs5h/SKILL.md) for slot limits and cutoff models.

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
   - Check the active local GPU wave's checkpoint (`done=K/N`) before running `merge_cloud_shards.py --commit`. Only commit while the local wave is safely mid-batch (e.g., `< N - 2` done) or right after a local wave finishes, so `.git/index.lock` and shared ledgers never race. (Because the local packer skips items whose verified output files already exist on disk, finished cloud outputs are safe even while waiting for a quiet commit window.)
   - **Per-shard manifest isolation before `--cleanup-failed`:** Never run `merge_* --cleanup-failed` on a shared multi-shard JSONL while sibling shards in that file are still running, because it will delete in-progress outputs. Keep one manifest per worker or split out only the completed shard's manifest lines before cleaning up failed outputs.
   - Re-run every `verify_cmd` locally before appending to shared ledgers, spot-check any large audit-shard claim to reject shortcut proofs (such as claiming open-consumer data via a blanket boot copy), delete failed partial outputs (`--cleanup-failed`), deduplicate failed IDs into `.local/cloud_hard_queue.jsonl`, and stage exact verified file paths (`git add <verified files>`, never `git add -A`).
6. **Mid-wave `--checkpoint` streaming escalation, early bail, and wakeup disk checks:**
   - Once `gvs5h-batch` logs `"passed": false` to `--checkpoint`, it never touches that task's outputs again. Extract already-failed task IDs from `--checkpoint` into a strictly disjoint escalation manifest mid-wave while remaining local GPU slots keep draining.
   - **Early-bail rule:** If the first 12 to 16 tasks of a local wave show `< 15%` pass rate due to a systematic harness or ISA mismatch, stop the wave early and fix the harness or escalate the tail instead of spending 30+ minutes on doomed retries.
   - **Wakeup disk/process check:** On every 10 to 15 min `schedule` check-in, inspect output file mtimes and running processes so completed shards already sitting on disk are merged promptly even if a T3 completion notification was delayed across a server restart.

## Execution loop

1. Run the deterministic pass first (0 GPU, 0 cloud tokens) per `local-gpu-batch`.
2. Start the autonomous local GPU wave loop on the head of the queue (`auto` or explicit `cascade-32` with `--wave-size 64 --max-iters 3 --commit` for compact <=16K self-contained batches where PS5 picks `tool_mode=none` or `GVS5H_WORKER_TOOLS=0`, `cascade-28-32k` with `--wave-size 56` for <=32K tasks, `cascade-8` with `--wave-size 16` for >32K prompts, or `3080-micro` / `3080-swarm` / `mbp-swarm` if explicitly avoiding the 4090, while gaming GPUs also auto-offload automatically).
3. Call `orchestrator_capabilities` once and bind the live fast/bulk, mid/audit, and escalation model IDs + effort options for every provider the user requested (plus `opencode` `home/qwen4-3080` or `hermes` `custom:home-4090:qwen4-3080` only if the user explicitly asks to include local direct routes).
4. Pack disjoint tail shards (`--reserve-head 128 --exclude-manifests <active local manifest>` for 32-arm waves of 40, `--reserve-head 112` for 28-arm waves of 56, or `--reserve-head 32` for 8-arm waves of 16) and audit shards, and assert 0 ID overlap across local and cloud shards.
5. Fan out parallel fast/bulk shards and mid/audit shards across the chosen provider(s) (`isolation: "shared"`, `mode: "async"`), respecting T3 Code's `maxBatchThreads` limit.
6. When shards return their <=6-line summaries, run `merge_cloud_shards.py --cleanup-failed --commit` during a quiet window (never while a local GPU wave is committing).
7. Repeat Steps 4 to 6 while substantial queue remains, then drain `.local/cloud_hard_queue.jsonl` / `.local/hard_queue.jsonl` with 1 to 2 on-demand escalation-tier workers (or `apex-single` if preserving cloud quota).
