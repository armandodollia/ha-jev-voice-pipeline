"""Command-line entry points: gvs5h-presets, gvs5h-solve, gvs5h-batch."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import served
from .gateway import check_gateway_health, check_mac_resources
from .presets import list_presets, load_config, presets_path
from .router import explain_route
from .routing_core import ACCEPTED_SOLVE_EFFORTS
from .solver import solve_batch, solve_task


def main_presets(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="List local GVS5H presets and check gateway/M5 health.")
    p.add_argument("--no-health", action="store_true", help="Skip live gateway/Mac health checks.")
    p.add_argument("--json", action="store_true", help="Output raw JSON.")
    args = p.parse_args(argv)

    cfg = load_config()
    presets = list_presets()
    source = cfg.get("_presets_source") or str(presets_path())
    out: dict[str, Any] = {
        "default_preset": cfg.get("default_preset", "auto"),
        "presets_file": str(presets_path()),
        "presets_source": source,
        "presets": presets,
    }
    if not args.no_health:
        out["gateway"] = check_gateway_health()
        if not served.discovered(cfg):
            ok, mac = check_mac_resources()
            out["mac_m5"] = {"ok": ok, **mac}

    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"Default preset: {out['default_preset']} (source={out['presets_source']})\n")
    for name, spec in presets.items():
        slot = "" if served.discovered(cfg) else f"4090={spec.get('slot_4090') or 'none'}, "
        par = spec.get("max_parallel", 1)
        print(f"  {name:15s}  [{slot}par={par}]  {spec.get('desc', '')}")
    if not args.no_health:
        gw = out["gateway"]
        print(f"\nGateway: {'OK' if gw.get('healthy') else 'UNREACHABLE'} ({gw.get('gateway_base')})")
        if gw.get("models"):
            print(f"Models:  {', '.join(gw['models'])}")
        if mac := out.get("mac_m5"):
            print(f"Mac M5:  ok={mac.get('ok')} free={mac.get('free_pct')}% splash_ready={mac.get('splash_ready')}")


def _guard_no_recursive_worker(cmd_name: str) -> None:
    if os.environ.get("GVS5H_IN_WORKER_SANDBOX") == "1":
        print(
            f"ERROR: Refusing recursive {cmd_name} inside an active GVS5H worker sandbox. "
            "You ARE the solver worker — edit files directly with write_file/edit_file and run verify_cmd.",
            file=sys.stderr,
        )
        sys.exit(2)


def main_solve(argv: list[str] | None = None) -> None:
    _guard_no_recursive_worker("gvs5h-solve")
    p = argparse.ArgumentParser(description="Solve one verified task with the local GVS5H solver.")
    p.add_argument("--preset", default="auto", help="Preset name: auto (default), daily, or any explicit preset ID")
    p.add_argument("--workdir", default=".", help="Working directory for files and verify_cmd")
    p.add_argument("--task", help="Task prompt text")
    p.add_argument("--task-file", help="Path to a file containing the task prompt")
    p.add_argument("--output-file", action="append", dest="output_files", default=[], help="Target relative output file (repeatable)")
    p.add_argument("--context-file", action="append", dest="context_files", default=[], help="Context file path or path:start-end (repeatable)")
    p.add_argument("--verify-cmd", default=None, help="Local shell command returning exit 0 on pass")
    p.add_argument("--max-iters", type=int, default=5, help="Max manager/worker iterations (default: 5)")
    p.add_argument("--timeout", type=int, default=120, help="Timeout per verify_cmd run in seconds")
    p.add_argument("--keep-failed", action="store_true", help="Keep modified files in workdir even if verify fails")
    p.add_argument("--task-id", default=None, help="Optional task ID for session headers and artifacts")
    p.add_argument(
        "--effort",
        default=None,
        choices=list(ACCEPTED_SOLVE_EFFORTS),
        help="Override reasoning effort for solver calls (default: preset-native)",
    )
    p.add_argument("--dry-run", action="store_true", help="Explain routing decision without executing inference")
    p.add_argument("--json", action="store_true", help="Print full JSON result to stdout")
    args = p.parse_args(argv)

    task_text = args.task or ""
    if args.task_file:
        task_text = Path(args.task_file).read_text(encoding="utf-8")
    if not task_text.strip():
        p.error("Provide --task or --task-file")

    if args.dry_run:
        exp = explain_route(
            task_text,
            mode=args.preset,
            has_verify_cmd=bool(args.verify_cmd),
            requested_effort=args.effort,
        )
        print(json.dumps(exp, indent=2))
        sys.exit(0)

    res = solve_task(
        task=task_text,
        workdir=args.workdir,
        preset=args.preset,
        output_files=args.output_files or None,
        context_files=args.context_files or None,
        verify_cmd=args.verify_cmd,
        max_iters=args.max_iters,
        timeout_s=args.timeout,
        apply_on_pass_only=not args.keep_failed,
        task_id=args.task_id,
        reasoning_effort=args.effort,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{status}] {res['task_id']} preset={res['preset']} model={res['primary_model']} "
            f"elapsed={res['elapsed_s']}s calls={res['calls']} ctok={res['completion_tokens']} "
            f"files={res['files_written']} artifacts={res['artifact_dir']}"
        )
        if not res["passed"] and res.get("verify"):
            print((res["verify"].get("output") or "")[-1000:])
    sys.exit(0 if res["passed"] else 1)


def main_batch(argv: list[str] | None = None) -> None:
    _guard_no_recursive_worker("gvs5h-batch")
    p = argparse.ArgumentParser(description="Run a parallel batch of independent tasks across local GPUs.")
    p.add_argument("manifest", help="Path to JSON array or JSONL file of task objects")
    p.add_argument("--preset", default="auto", help="Preset name: auto (default), daily, or any explicit preset ID")
    p.add_argument("--workdir", default=None, help="Default workdir for tasks without one")
    p.add_argument("--parallel", type=int, default=None, help="Override max concurrent tasks")
    p.add_argument("--max-iters", type=int, default=5, help="Default max iterations per task")
    p.add_argument("--timeout", type=int, default=120, help="Timeout per verify_cmd run")
    p.add_argument("--checkpoint", default=None, help="JSONL checkpoint path for resume")
    p.add_argument("--keep-failed", action="store_true", help="Keep failed writes in workdir")
    p.add_argument(
        "--effort",
        default=None,
        choices=list(ACCEPTED_SOLVE_EFFORTS),
        help="Override reasoning effort for batch tasks without a per-item reasoning_effort (default: preset-native)",
    )
    p.add_argument("--json", action="store_true", help="Print full JSON batch report")
    args = p.parse_args(argv)

    raw = Path(args.manifest).read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        tasks = json.loads(raw)
    else:
        tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]

    res = solve_batch(
        tasks=tasks,
        preset=args.preset,
        default_workdir=args.workdir or os.getcwd(),
        max_parallel=args.parallel,
        max_iters=args.max_iters,
        timeout_s=args.timeout,
        apply_on_pass_only=not args.keep_failed,
        checkpoint_file=args.checkpoint,
        reasoning_effort=args.effort,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Batch complete: {res['passed']}/{res['total']} passed "
            f"(preset={res['preset']}, conc={res['concurrency']}, "
            f"wall={res['elapsed_s']}s, agg={res['aggregate_tok_s']} tok/s)"
        )
        if res["failed_ids"]:
            print(f"Failed IDs: {', '.join(res['failed_ids'])}")
    sys.exit(0 if res["failed"] == 0 else 1)
