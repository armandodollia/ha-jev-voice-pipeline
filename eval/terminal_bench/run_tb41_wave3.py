#!/usr/bin/env python3
"""Resumable stratified 20-task Terminal-Bench 4.1 runner for Gvs5hHarborAgent.

Runs 20 deterministic CPU-only (<=8 GiB RAM) Terminal-Bench 4.1 tasks spanning
all 7 benchmark categories (Software 5, Science 4, ML 3, Operations 3,
Hardware 2, Security 2, Media 1) via Harbor 0.30.0 against local Podman/Docker.

Supports a nightly local-time window (`--start-hour 0 --stop-hour 8 --buffer-minutes 40`)
so no new tasks launch near the 08:00 cutoff and any in-flight task is stopped
cleanly at 08:00 local time without recording a partial/interrupted result.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import time
import tomllib
from pathlib import Path

TB_ROOT = Path(os.environ.get("TB41_TASKS_DIR", str(Path.home() / "p2p/tb41/terminal-bench")))
JOBS_ROOT = Path(os.environ.get("TB41_JOBS_DIR", str(Path.home() / "p2p/tb41_jobs")))
PRESET = os.environ.get("GVS5H_TB_PRESET", "gvs5h-nano-swarm32k")
OUT_JSON = JOBS_ROOT / f"tb41_{PRESET.replace('-', '_')}.json"
HARBOR = os.environ.get("HARBOR_BIN", str(Path.home() / "p2p/harbor-venv/bin/harbor"))

# Deterministic stratified 20-task slice (all CPU-only, <=8 GiB RAM, 7 categories).
# Note: `glycan-ms2-elucidation` replaces `atrx-vep-crispr` (whose upstream image tarball
# contains UID 197609 > 65535 and fails rootless Podman unpack).
TASKS_20: list[str] = [
    "batched-eval-parity",
    "biped-contact-dynamics",
    "bun-sourcemap-leak",
    "cad-model",
    "cargo-flight-dispatch",
    "coq-block-bound",
    "ctr-optimization",
    "cumulative-layout-shift",
    "data-anonymization",
    "embedding-drift-monitor",
    "fin-saccr-rwa",
    "foodstuff-beta-activity",
    "formal-crypto",
    "freecad-impeller",
    "glycan-ms2-elucidation",
    "html-js-filter",
    "kv-live-surgery",
    "layout-config-recreation",
    "mp-checkpoint-consolidation",
    "mvcc-lsm-compaction",
]


def _extract_row(tname: str, cat: str, job_name: str, trial_dir: Path, wall_s: float) -> dict:
    res = json.loads((trial_dir / "result.json").read_text(encoding="utf-8")) if (trial_dir / "result.json").exists() else {}
    trace_p = trial_dir / "agent" / "gvs5h_trace.json"
    tr = json.loads(trace_p.read_text(encoding="utf-8")) if trace_p.exists() else {}
    meta = tr.get("metadata") or {}
    rew = float(((res.get("verifier_result") or {}).get("rewards") or {}).get("reward") or 0.0)
    return {
        "task": tname,
        "category": cat,
        "preset": PRESET,
        "reward": rew,
        "passed": rew >= 1.0,
        "exception": (res.get("exception_info") or {}).get("exception_type"),
        "elapsed_s": meta.get("elapsed_s") or wall_s,
        "wall_s": wall_s,
        "n_input_tokens": (res.get("agent_result") or {}).get("n_input_tokens"),
        "n_output_tokens": (res.get("agent_result") or {}).get("n_output_tokens"),
        "peer_passed": meta.get("peer_passed"),
        "peer_total": meta.get("peer_total"),
        "ran_round2": meta.get("ran_round2"),
        "steps": meta.get("steps"),
        "job_name": job_name,
    }


def _seconds_until_cutoff(start_hour: int, stop_hour: int) -> float | None:
    """Return remaining seconds until local `stop_hour:00` if inside `[start_hour, stop_hour)`, else 0.0.

    Returns None when `stop_hour < 0` (window enforcement disabled).
    """
    if stop_hour < 0:
        return None
    now = dt.datetime.now()
    if start_hour < stop_hour:
        if not (start_hour <= now.hour < stop_hour):
            return 0.0
        cutoff = now.replace(hour=stop_hour, minute=0, second=0, microsecond=0)
        return max(0.0, (cutoff - now).total_seconds())
    # Wrap-around window (e.g. 22:00 to 08:00)
    if now.hour >= start_hour:
        cutoff = (now + dt.timedelta(days=1)).replace(hour=stop_hour, minute=0, second=0, microsecond=0)
        return max(0.0, (cutoff - now).total_seconds())
    if now.hour < stop_hour:
        cutoff = now.replace(hour=stop_hour, minute=0, second=0, microsecond=0)
        return max(0.0, (cutoff - now).total_seconds())
    return 0.0


def _stop_harbor_tree(proc: subprocess.Popen, tname: str) -> None:
    """Terminate Harbor subprocess group and stop any lingering task container."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    # Clean up any active podman container for this task
    try:
        out = subprocess.check_output(
            ["podman", "ps", "--format", "{{.ID}} {{.Names}}"],
            text=True,
            timeout=15,
        )
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and tname in parts[1]:
                subprocess.run(["podman", "rm", "-f", parts[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Terminal-Bench 4.1 20-task runner with nightly window guard")
    ap.add_argument("--start-hour", type=int, default=0, help="Local start hour (0-23, default 0)")
    ap.add_argument("--stop-hour", type=int, default=8, help="Local hard stop hour (0-23, default 8; -1 disables window)")
    ap.add_argument(
        "--buffer-minutes",
        type=int,
        default=40,
        help="Do not start a new task if fewer than this many minutes remain before stop-hour (default 40)",
    )
    args = ap.parse_args()

    rows: list[dict] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else []
    done = {r["task"] for r in rows if r.get("task") in TASKS_20 and not r.get("exception")}

    # Seed already-completed bun-sourcemap-leak smoke trial if present
    smoke_trials = sorted((JOBS_ROOT / "jobs" / "gvs5h_nano_smoke_v2").glob("bun-sourcemap-leak__*"))
    if PRESET == "gvs5h-nano-swarm32k" and "bun-sourcemap-leak" not in done and smoke_trials:
        meta_toml = tomllib.loads((TB_ROOT / "bun-sourcemap-leak" / "task.toml").read_text(encoding="utf-8")).get("metadata") or {}
        row = _extract_row("bun-sourcemap-leak", meta_toml.get("category", "?"), "gvs5h_nano_smoke_v2", smoke_trials[-1], 2383.0)
        rows = [r for r in rows if r.get("task") != "bun-sourcemap-leak"] + [row]
        done.add("bun-sourcemap-leak")
        OUT_JSON.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"SEEDED bun-sourcemap-leak: reward={row['reward']}", flush=True)

    env = dict(os.environ)
    env.setdefault("DOCKER_HOST", f"unix:///run/user/{os.getuid()}/podman/podman.sock")
    env.setdefault("GVS5H_GATEWAY_BASE", "http://127.0.0.1:8090/v1")
    env["PYTHONPATH"] = str(JOBS_ROOT)

    completed_this_run = 0
    for idx, tname in enumerate(TASKS_20, 1):
        if tname in done:
            print(f"[{idx}/20] SKIP completed {tname}", flush=True)
            continue

        rem_s = _seconds_until_cutoff(args.start_hour, args.stop_hour)
        if rem_s is not None and rem_s < max(60.0, args.buffer_minutes * 60.0):
            print(
                f"WINDOW_CUTOFF: only {rem_s / 60.0:.1f}m left before {args.stop_hour:02d}:00 local time "
                f"(buffer={args.buffer_minutes}m). Stopping cleanly with {len(done)}/20 valid tasks complete.",
                flush=True,
            )
            break

        meta_toml = tomllib.loads((TB_ROOT / tname / "task.toml").read_text(encoding="utf-8")).get("metadata") or {}
        cat = meta_toml.get("category", "?")
        job_name = f"tb41_{PRESET.replace('-', '_')}_{tname}"
        print(f"\n[{idx}/20] START {tname} ({cat}) -> {job_name} (rem_window={rem_s / 60.0:.1f}m)" if rem_s is not None else f"\n[{idx}/20] START {tname} ({cat}) -> {job_name}", flush=True)
        t0 = time.monotonic()
        proc = subprocess.Popen(
            [
                HARBOR,
                "run",
                "-p",
                str(TB_ROOT / tname),
                "--agent-import-path",
                "gvs5h_harbor_agent:Gvs5hHarborAgent",
                "--agent-kwarg",
                f"preset={PRESET}",
                "--env",
                "docker",
                "-n",
                "1",
                "--job-name",
                job_name,
            ],
            cwd=str(JOBS_ROOT),
            env=env,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=rem_s if rem_s is not None else None)
        except subprocess.TimeoutExpired:
            print(f"\nHARD_CUTOFF {args.stop_hour:02d}:00 reached during {tname}; stopping cleanly (will retry next night).", flush=True)
            _stop_harbor_tree(proc, tname)
            break

        wall_s = round(time.monotonic() - t0, 2)
        trial_dirs = sorted((JOBS_ROOT / "jobs" / job_name).glob(f"{tname}__*"))
        if trial_dirs:
            row = _extract_row(tname, cat, job_name, trial_dirs[-1], wall_s)
        else:
            row = {
                "task": tname,
                "category": cat,
                "preset": PRESET,
                "reward": 0.0,
                "passed": False,
                "exception": f"harbor_rc_{proc.returncode}",
                "elapsed_s": wall_s,
                "wall_s": wall_s,
                "job_name": job_name,
            }
        rows = [r for r in rows if r.get("task") != tname] + [row]
        if not row.get("exception"):
            done.add(tname)
        OUT_JSON.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        completed_this_run += 1
        valid_rows = [r for r in rows if r.get("task") in TASKS_20 and not r.get("exception")]
        p_cnt = sum(1 for r in valid_rows if r["passed"])
        print(
            f"[{idx}/20] DONE {tname}: reward={row['reward']} ({p_cnt}/{len(valid_rows)} valid = {100.0 * p_cnt / max(1, len(valid_rows)):.1f}%) in {wall_s}s",
            flush=True,
        )
        if completed_this_run % 4 == 0:
            subprocess.run(["podman", "image", "prune", "-f"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    valid_rows = [r for r in rows if r.get("task") in TASKS_20 and not r.get("exception")]
    p_cnt = sum(1 for r in valid_rows if r["passed"])
    print(f"\nSESSION SUMMARY: {p_cnt}/{len(valid_rows)} passed ({len(valid_rows)}/20 complete) -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
