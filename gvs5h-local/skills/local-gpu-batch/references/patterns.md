# Local GPU Batch Patterns and Templates

Reference patterns for building a deterministic packer, strict validator, single-writer merger, and autonomous multi-wave driver for `gvs5h-batch`.

## 1. Manifest task schema (`.local/batch_<wave>.jsonl`)

Each line is one independent task with disjoint `output_files`:

```json
{
  "id": "cluster_001",
  "task": "Concise task instructions pointing to .local/gvs5h_ctx/wave1/cluster_001.md ...",
  "workdir": "/abs/path/to/repo",
  "output_files": ["path/to/primary_output.py"],
  "context_files": [
    ".local/gvs5h_ctx/wave1/cluster_001.md",
    "path/to/short_working_example.py:1-70"
  ],
  "verify_cmd": "PATH=/opt/homebrew/opt/llvm/bin:$PATH /path/to/verifier_venv/bin/python -B path/to/primary_output.py && python -B scripts/pack_batch.py --check-task cluster_001 --spec ...",
  "timeout_s": 60
}
```

Key design details:
- **Do not hardcode `"max_iters"` in JSONL:** Pass `--max-iters 2` or `3` on the `gvs5h-batch` CLI instead, because a per-task `"max_iters"` field overrides the CLI flag.
- **Keep worker outputs compact via a shared harness:** Prefer 1 `output_file` per task when practical, or keep verifier scripts to 50 to 100 lines by putting all boilerplate into a shared helper imported by every worker (edits to that shared harness also take effect live on the next retry without restarting a wave).
- **Pre-compute live execution probes in the packer:** Run the packer with the verifier's Python venv (when emulator/test deps live in a separate venv) so it can execute 3 to 4 diverse deterministic probes per target and embed the real observed outputs straight into `.local/gvs5h_ctx/<wave>/<id>.md`.
- **Line-sliced examples:** Use `path/to/example.py:1-70` or `scripts/shared_harness.py:1-180` in `context_files` so local workers see exact API signatures without wasting input tokens.
- **No inline shell quoting in `verify_cmd`:** Call a `--check-task` subcommand on your packer or validator script instead of `python -c "..."`.
- **Watch Python f-string literal braces:** Always escape literal `{...}` as `{{...}}` in packer prompt templates so Python never interpolates `Ellipsis` (`...`) into worker instructions.

## 2. Packer + `--check-task` + `--plan` skeleton

```python
#!/usr/bin/env python3
from argparse import ArgumentParser
import json
from pathlib import Path

def load_excluded_ids(manifests: list[Path], hard_queue: Path | None) -> set[str]:
    skip = set()
    for p in [*manifests, *([hard_queue] if hard_queue and hard_queue.exists() else [])]:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                skip.add(json.loads(line)["id"])
    return skip

def check_task(task_id: str, expected_spec: str) -> None:
    # 1. Verify required output file(s) exist and parse cleanly
    # 2. If checking byte/line/interval coverage, merge overlapping spans first
    #    so duplicate rows cannot inflate coverage
    # 3. Print one concise OK line on success, raise AssertionError with
    #    exact first mismatch on failure
    print(f"OK: {task_id} verified")

def pack_wave(args) -> None:
    # 1. Load open work items (after deterministic filter already ran)
    # 2. Exclude IDs/spans from in-flight manifests and hard_queue.jsonl
    # 3. Bundle small sibling items by file/module up to target budget
    #    (e.g., max 1,100 bytes or ~150 lines, max 4-6 items per cluster)
    #    and split oversized items cleanly at natural boundaries
    # 4. If args.plan: print wave counts and exit without writing files
    # 5. For each selected cluster (up to args.count, typically 62 on 31-arm
    #    cascade-fast-22/cascade-32, 54 on 27-arm cascade-28-32k, or 14 on
    #    7-arm cascade-8):
    #    - Write .local/gvs5h_ctx/<batch>/<id>.md containing:
    #        * copy-paste API boilerplate (exact imports + known gotchas)
    #        * pre-extracted dependencies / resolved symbol names
    #        * compact target snippet
    #    - Append JSONL task with clean --check-task verify_cmd
    pass
```

Always smoke-test `--check-task` on one valid input and two invalid inputs (for example, overlap inflation and wrong filename/schema) before launching GPUs.

## 3. Autonomous multi-wave driver (`scripts/run_waves.py`)

Run multi-wave loops as a background daemon (`IsDaemon: true`, output redirected to `.local/waves_daemon.log`) with a **10 to 15 minute `schedule` timer** so you never hit a 30-minute silent-wait turn cutoff while the local GPUs drain 6 to 20 waves continuously:

```sh
.local/venv/bin/python -B -u scripts/run_waves.py \
  --start-wave 1 --max-waves 20 --wave-size 62 \
  --preset auto --max-iters 3 --commit > .local/waves_daemon.log 2>&1
```
*(Use `--wave-size 62` with `--preset auto` or explicit `cascade-fast-22` / `cascade-32` for compact `<= 20K` char tools-off batches on the 31-arm pool, `--wave-size 54 --preset cascade-28-32k` on the 27-arm 32K pool, `--wave-size 14 --preset cascade-8` on the 7-arm 256K pool, or `--wave-size 18 --preset offload-batch-16k` / `--wave-size 16 --preset 3080-micro` / `--wave-size 8 --preset 3080-swarm` when leaving the 4090 completely free.)*

Per-wave loop inside `scripts/run_waves.py`:

```python
for wave_idx in range(start_wave, start_wave + max_waves):
    # 1. Refresh open worklist deterministically
    # 2. Pack next wave using the verifier venv (so live probes run during packing),
    #    excluding hard_queue.jsonl and any existing verified output files.
    #    If 0 tasks packed -> break
    # 3. Run gvs5h-batch:
    #      gvs5h-batch <manifest> --preset auto --max-iters 3 \
    #        --workdir <repo> --checkpoint <ckpt> --json > <report>
    # 4. Re-verify every passing task locally via its verify_cmd:
    #      - Passing: merge into shared ledgers (single writer)
    #      - Failing: append to .local/hard_queue.jsonl AND delete any
    #        untracked output_files written by the failed task
    # 5. If --commit and passed_tasks:
    #      git add <exact verified output_files + updated shared ledgers>
    #      git commit -m "Wave N: P/T passed (...)"
    # 6. Append compact record to .local/waves_status.json and print 1 line:
    #      [Wave N] P/T passed in Xs | remaining=R | failed=[...]
    # 7. If P == 0: stop immediately so a broken prompt does not spin
```

## 4. Compact failure-tail inspection (cloud-context safe)

Never open raw `transcript.jsonl` or full `batch_*_report.json` files in the frontier agent. Run a 10-line summary command instead:

```sh
python3 -B - <<'EOF'
import json
from pathlib import Path
for p in sorted(Path(".local").glob("gvs5h_ckpt_*.jsonl")):
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    fails = [r for r in rows if not r.get("passed")]
    print(f"{p.name}: {len(rows)-len(fails)}/{len(rows)} passed")
    for r in fails:
        tail = ((r.get("verify") or {}).get("output") or r.get("error") or "")[-200:].replace("\n", " | ")
        print(f"  [FAIL] {r['task_id']} ({r.get('elapsed_s',0):.0f}s, {r.get('calls')} calls, {r.get('primary_model')}): {tail}")
EOF
```

## 5. Escalating `.local/hard_queue.jsonl` (at most one 4090 swap)

1. Group failure tails:
   - **Import / API / fixture-guess / omitted-file errors:** Fix the shared harness or packer boilerplate, archive `.local/hard_queue.jsonl` (`cp .local/hard_queue.jsonl .local/hard_queue_pass1.jsonl && : > .local/hard_queue.jsonl`), and let the packer **re-pack those items fresh** on `auto` (`cascade-fast-22` / `cascade-32` / `cascade-28-32k` / `cascade-8`, 0 swaps) instead of replaying stale manifests.
   - **Genuine hard logic / edge-case failures (verified):** Run ONE pass over `.local/hard_queue.jsonl` using `nano-solo` (Mistral 5 Nano 95B `mistral5-nano` 1M `xhigh`/`max`, auto-escalates to `gvs5h-nano-swarm32k` on verify failure, 1 swap total):
     ```sh
     gvs5h-batch .local/hard_queue.jsonl --preset nano-solo --max-iters 3 \
       --workdir "$PWD" --checkpoint .local/gvs5h_ckpt_hard_nano.jsonl --json > .local/hard_nano_report.json
     ```
   - **Weak-verify / spec-heavy hard failures:** Run `gvs5h-nano-swarm32k` (`<= 120K` chars, 1x Mistral 5 Nano Unbound MXFP4 512K/auto-1M lead + 5-peer 32K advisory test swarm), `gvs5h-nano-board` (`> 120K` chars, 1x Mistral 5 Nano lead + M5 Pro 1M + 3080 1M/256K test board), or `gvs5h-nano-audit` (cross-family 3080 Qwen4 256K white-box auditor, 32K cap, zero 4090 swap). Keep `gvs5h-overnight` (DeepSeek `EXL3 2.28bpw`, `supports_tools: false`) strictly explicit opt-in and never for autonomous tool-calling queues.
   - **For 1 to 2 stubborn tasks without swapping 4090 weights:** Use `gvs5h-solve --preset gvs5h-qwen4-256k-board` (all-35B `>=256K` board, 0 swap) or `gvs5h-solve --preset swarm-board-32k` (3-peer warm-32K rescue for `cascade-28-32k` hard tails).
2. Merge passing hard-queue items via the same single-writer merger, then solve any remaining tiny tail directly in the frontier agent or a focused subagent.
