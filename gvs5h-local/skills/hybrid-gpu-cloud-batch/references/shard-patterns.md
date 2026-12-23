# Hybrid Local GPU + Multi-Provider Cloud Shard Patterns

Provider-agnostic templates for zero-collision head-vs-tail sharding, multi-provider `delegate_task` fan-out, compact child prompts, and single-writer shard merging.

## 1. Head-vs-tail zero-collision partitioning

The local GPU loop (`run_waves.py`) pulls from the **head** (largest items first) without needing to know about cloud shards in real time, as long as:
1. The cloud shard packer skips any item whose verified output file already exists on disk AND skips any item in the active local wave manifest (`--exclude-manifests`).
2. The cloud shard packer reserves `--reserve-head 124` (2 full 31-arm local waves of 62 on `cascade-fast-22` / `cascade-32`, `--reserve-head 108` for 27-arm waves of 54 on `cascade-28-32k`, or `--reserve-head 28` for 7-arm waves of 14 on `cascade-8`) at the top and pulls from the **tail** (smallest items first, `available[reserve_head:][::-1]`).
3. Excluded or non-uniform tracks (data-table audits, mixed-ISA code, doc-to-code reviews) go to dedicated mid/audit-tier shards with separate output prefixes (`verify_*_audit_*`, `exports/*-audit_*`).

Always run a 1-second overlap assertion across the active local manifest AND every shard manifest before spawning workers across providers:

```python
w_active = {json.loads(l)["id"] for l in Path(active_local_manifest).read_text().splitlines() if l.strip()}
seen = set()
for p in sorted(Path(".local/cloud_shards").glob("bulk_shard_*.jsonl")):
    ids = {json.loads(l)["id"] for l in p.read_text().splitlines() if l.strip()}
    assert not (ids & w_active), f"Local overlap in {p.name}: {ids & w_active}"
    assert not (ids & seen), f"Cross-shard overlap in {p.name}: {ids & seen}"
    seen |= ids
```

## 2. Shard prompt file contract (`.local/cloud_shards/<shard>_prompt.txt`)

Keep all rules, manifest paths, context file paths, and exact `verify_cmd` strings inside the on-disk prompt file rather than the `delegate_task` message (works identically for Codex, Claude, Antigravity, or any other provider):

```text
You are executing shard `bulk_shard_1` (15 items) in `/abs/path/to/repo`.

Rules (STRICT, another local GPU loop and sibling shards are running concurrently in this repo):
1. Work ONLY on the exact output_files listed in the manifest below. NEVER edit
   shared ledgers (reviewed_regions.tsv, fragments.json, inventory.md, etc.)
   and NEVER run `git` commands.
2. For each item in the manifest:
   - Read its pre-generated `context_file` (includes pre-computed live probes).
   - Write all required `output_files`.
   - Run the item's exact `verify_cmd`. If it fails, fix and re-run (max 3
     attempts per item). If still failing after 3 attempts, delete that item's
     partial output files and continue to the next item.
3. Generator hygiene (fast/bulk workers often script all items at once):
   - Smoke-test your generator on 1 item first before running the rest of the shard.
   - Always use a fresh harness/emulator instance per test case and copy the exact
     window/target parameters (`trace_window`, `stubs`, `stop_at`) from each JSONL entry.
   - Parse integers before hex formatting (`f"{v:#x}"`) to avoid `0x0x...` typos,
     and convert lists to tuples before putting fixtures into sets or dict keys.
4. Final response MUST be compact (at most 6 lines):
   `SHARD <name>: PASS P/T | PASS_IDS: [...] | FAIL_IDS: [...]`
   plus 1 short reason line per failed ID.

Manifest path: `.local/cloud_shards/bulk_shard_1.jsonl`
Items:
- `<id>` (<size>) ctx=`<context_file>` verify=`<verify_cmd>`
```

### Data/audit shard pre-indexing rule
Before spawning audit shards on excluded or non-uniform items (for example, firmware data tables or multi-file doc audits):
1. Run a fast whole-repo Python scan that pre-computes reverse cross-references (pointers, immediate pairs, callers, existing doc mentions) into `.local/cloud_shards/<audit>_xrefs.md`.
2. Split work into focused single-family shards (~2 to 4 KB or 1 logical subsystem each) rather than dumping 150+ unrelated gaps into one worker.
3. State the evidentiary bar explicitly (reject shortcut claims such as blanket boot-time memory copies) and spot-check any large verified-byte claim in the worker's `.md` + verifier script before merging.

## 3. Multi-provider `delegate_task` dispatch

Call `orchestrator_capabilities` once per thread, verify every requested provider has `canRunChildTask: true` (and `canRunCrossProviderChildTask: true` for providers other than the orchestrator's own), and check each provider's exact effort option key (`reasoningEffort` for Codex, `effort` for Claude, `thought_level` for Antigravity).

### Example A: Round-robin bulk shards across two providers (Codex + Claude)
- Shards 1 to 4 -> Provider 1 fast/bulk tier:
  ```json
  {
    "title": "Bulk shard 1 (Codex fast/bulk)",
    "role": "implementation",
    "isolation": "shared",
    "mode": "async",
    "target": {
      "providerInstanceId": "codex",
      "model": "gpt-6-luna",
      "options": {"reasoningEffort": "medium"}
    },
    "task": "In /abs/path/to/repo, read .local/cloud_shards/bulk_shard_1_prompt.txt and execute all items following every rule (never touch shared ledgers or git, and return only the <=6-line SHARD summary)."
  }
  ```
- Shards 5 to 8 -> Provider 2 fast/bulk tier:
  ```json
  {
    "title": "Bulk shard 5 (Claude fast/bulk)",
    "role": "implementation",
    "isolation": "shared",
    "mode": "async",
    "target": {
      "providerInstanceId": "claudeAgent",
      "model": "claude-haiku-5-5",
      "options": {"effort": "medium"}
    },
    "task": "In /abs/path/to/repo, read .local/cloud_shards/bulk_shard_5_prompt.txt and execute all items following every rule (never touch shared ledgers or git, and return only the <=6-line SHARD summary)."
  }
  ```

### Example B: Mix providers by tier (mid/audit + cross-family escalation)
- Audit shards -> mid/audit tier on chosen provider (for example, `codex` `gpt-6.1-terra`, `claudeAgent` `claude-sonnet-5-5`, or `antigravity` `gemini-4-neon` with `thought_level: "medium"`):
  ```json
  {
    "title": "Audit shard 1 (mid/audit tier)",
    "role": "implementation",
    "isolation": "shared",
    "mode": "async",
    "target": {
      "providerInstanceId": "<audit_provider>",
      "model": "<mid_audit_model>",
      "options": {"<effort_key>": "medium"}
    },
    "task": "In /abs/path/to/repo, read .local/cloud_shards/audit_shard_1_prompt.txt and complete the audit following every rule (exclude unverified open-consumer storage, never touch shared ledgers or git, and return only the <=6-line AUDIT_SHARD summary)."
  }
  ```
- Hard-queue escalation (on-demand only, 1 to 2 max, optionally on a different model family than the shard that failed):
  ```json
  {
    "title": "Escalation: hard queue (N items)",
    "role": "implementation",
    "isolation": "shared",
    "mode": "async",
    "target": {
      "providerInstanceId": "<escalation_provider>",
      "model": "<escalation_model>",
      "options": {"<effort_key>": "high"}
    },
    "task": "In /abs/path/to/repo, read .local/cloud_shards/escalation_hard_prompt.txt and resolve the failed items following every rule (never touch shared ledgers or git, and return only the <=6-line SHARD summary)."
  }
  ```

Keep total concurrent `delegate_task` children within `features.maxBatchThreads` returned by `orchestrator_capabilities`.

## 4. Single-writer shard merger (`scripts/merge_cloud_shards.py`)

Never trust any worker's self-reported pass without local re-verification:

1. Load all tasks from `--manifests .local/cloud_shards/bulk_shard_*.jsonl` and any `--audit-shards` (regardless of which provider ran each shard).
2. Re-run each task's exact `verify_cmd` (or audit verifier script) locally, and audit any unusually large audit-shard claim to verify it meets the repo's proof bar (never merge shortcut proofs).
3. For passing items: collect verified `output_files` and deduplicate-append rows into the shared ledger.
4. For failing items: with `--cleanup-failed`, delete partial output files and append the task JSON to `.local/cloud_hard_queue.jsonl` (deduplicating against already-passed IDs before any escalation pass).
5. Refresh repo coverage totals and, with `--commit`, stage ONLY the shared ledger plus exact verified `output_files` (never `git add -A`).
6. **Commit timing guard:** Before calling `--commit`, check the active local GPU wave's checkpoint count (`done=K/N`). Only commit while the local wave is safely mid-batch (for example, `K <= N - 3`) or right after a local wave finishes (`0/N` on the next wave). If `K >= N - 2`, wait for the local wave's commit to finish first so `.git/index.lock` never races.
7. **Daemon + async delegate heartbeat note:** When orchestrating a background local GPU daemon alongside async cloud delegates, any `schedule` timer with `TimerCondition: "any"` cancels early on incoming task completions, so re-arm a 10-minute heartbeat timer whenever checking status until both the local daemon and all cloud shards exit.
