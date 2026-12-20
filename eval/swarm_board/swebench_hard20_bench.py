#!/usr/bin/env python3
"""Suite 7: SWE-bench Verified Hard-20 Benchmark Runner.

Runs a deterministic, stratified 20-task Hard subset of the official public
`SWE-bench/SWE-bench_Verified` dataset (all 3 `>4 hours` instances plus 17
`1-4 hours` instances across all 8 repositories) across both local GVS5H
presets (`gvs5h-nano-swarm32k`, `nano-solo`, `gvs5h-swift-swarm32k`) and blind
cloud baselines (`claude-opus-5.5-high`, `claude-sonnet-5.5-high`).

Key guarantees:
- Zero future git history: each workspace is materialized from the official
  container's `/testbed` tree with `.git` stripped and re-initialized as a
  single `base` commit.
- Identical container-backed test execution (`_swebench_exec.py`) for local
  GVS5H agents (including copy-on-write `WorkerSandbox`) and cloud agents:
  computes the current unified diff against the immutable base tree, applies it
  inside an ephemeral official `swebench/sweb.eval.x86_64.*` container under
  `/opt/miniconda3/envs/testbed`, and returns stdout/stderr + exit code.
- Official grading via `python -m swebench.harness.run_evaluation`.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Deterministic stratified Hard-20 instance list from SWE-bench/SWE-bench_Verified:
# All 3 `>4 hours` tasks + 17 `1-4 hours` tasks spanning all 8 repos.
HARD20_IDS: tuple[str, ...] = (
    "astropy__astropy-13398",
    "astropy__astropy-13579",
    "django__django-10554",
    "django__django-11138",
    "django__django-11400",
    "django__django-11885",
    "pydata__xarray-3993",
    "pydata__xarray-6992",          # >4 hours
    "pylint-dev__pylint-4551",
    "pylint-dev__pylint-8898",
    "pytest-dev__pytest-10356",
    "pytest-dev__pytest-5787",
    "scikit-learn__scikit-learn-25102",
    "sphinx-doc__sphinx-11510",
    "sphinx-doc__sphinx-7590",      # >4 hours
    "sphinx-doc__sphinx-8548",
    "sympy__sympy-12489",
    "sympy__sympy-13852",
    "sympy__sympy-13878",           # >4 hours
    "sympy__sympy-14248",
)

IGNORED_WORKSPACE_FILES = {
    "_swebench_exec.py",
    ".swebench_meta.json",
    "PROBLEM.md",
}

EXEC_HELPER_TEMPLATE = '''#!/usr/bin/env python3
"""Run a command inside this task's official SWE-bench testbed container with your current edits applied.

Usage:
    python3 _swebench_exec.py "pytest testing/test_foo.py -q"
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

META = json.loads((Path(__file__).resolve().parent / ".swebench_meta.json").read_text(encoding="utf-8"))
BASE_DIR = Path(META["base_dir"])
IMAGE = META["image"]
DOCKER_SSH = META.get("docker_ssh") or os.environ.get("SWEBENCH_DOCKER_SSH", "")
CONTAINER_BIN = META.get("container_bin") or os.environ.get("SWEBENCH_CONTAINER_BIN", "podman")


def compute_patch(workdir: Path) -> bytes:
    """Compute a unified git-compatible diff of workdir relative to BASE_DIR."""
    excludes = [
        "--exclude=.git",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=*.pyo",
        "--exclude=.pytest_cache",
        "--exclude=_swebench_exec.py",
        "--exclude=.swebench_meta.json",
        "--exclude=PROBLEM.md",
        "--exclude=_peer_audit",
    ]
    proc = subprocess.run(
        ["diff", "-ruN", *excludes, str(BASE_DIR), str(workdir)],
        capture_output=True,
    )
    raw = proc.stdout.decode("utf-8", errors="replace")
    base_prefix = str(BASE_DIR).rstrip("/") + "/"
    work_prefix = str(workdir).rstrip("/") + "/"
    out_lines: list[str] = []
    for line in raw.splitlines(keepends=True):
        if line.startswith("diff -ruN "):
            continue
        if line.startswith("--- "):
            p = line[4:].split("\\t", 1)[0].strip()
            if p.startswith(base_prefix):
                rel = p[len(base_prefix):]
                out_lines.append(f"--- a/{rel}\\n")
            else:
                out_lines.append(line)
        elif line.startswith("+++ "):
            p = line[4:].split("\\t", 1)[0].strip()
            if p.startswith(work_prefix):
                rel = p[len(work_prefix):]
                out_lines.append(f"+++ b/{rel}\\n")
            else:
                out_lines.append(line)
        else:
            out_lines.append(line)
    return "".join(out_lines).encode("utf-8")


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python3 _swebench_exec.py <shell command>", file=sys.stderr)
        return 2
    cmd_str = " ".join(sys.argv[1:])
    workdir = Path.cwd().resolve()
    patch_bytes = compute_patch(workdir)
    full_img = IMAGE if IMAGE.startswith("docker.io/") else f"docker.io/{IMAGE}"
    inner = (
        "set -e; cd /testbed; "
        "cat > /tmp/_patch.diff; "
        "if [ -s /tmp/_patch.diff ]; then git apply --whitespace=nowarn /tmp/_patch.diff; fi; "
        "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && "
        + cmd_str
    )
    if DOCKER_SSH:
        remote_cmd = f"{CONTAINER_BIN} run --rm -i {shlex.quote(full_img)} bash -lc {shlex.quote(inner)}"
        run_args = ["ssh", "-o", "BatchMode=yes", DOCKER_SSH, f"bash -lc {shlex.quote(remote_cmd)}"]
    else:
        run_args = [CONTAINER_BIN, "run", "--rm", "-i", full_img, "bash", "-lc", inner]
    proc = subprocess.run(run_args, input=patch_bytes)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_meta(meta_path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(meta_path.read_text(encoding="utf-8"))
    return {r["instance_id"]: r for r in rows}


def compute_unified_patch(base_dir: Path, work_dir: Path) -> str:
    """Compute a clean unified patch (a/... b/...) of work_dir relative to base_dir."""
    excludes = [
        "--exclude=.git",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=*.pyo",
        "--exclude=.pytest_cache",
        "--exclude=_swebench_exec.py",
        "--exclude=.swebench_meta.json",
        "--exclude=PROBLEM.md",
        "--exclude=_peer_audit",
    ]
    proc = subprocess.run(
        ["diff", "-ruN", *excludes, str(base_dir), str(work_dir)],
        capture_output=True,
    )
    raw = proc.stdout.decode("utf-8", errors="replace")
    base_prefix = str(base_dir).rstrip("/") + "/"
    work_prefix = str(work_dir).rstrip("/") + "/"
    out_lines: list[str] = []
    for line in raw.splitlines(keepends=True):
        if line.startswith("diff -ruN "):
            continue
        if line.startswith("--- "):
            p = line[4:].split("\t", 1)[0].strip()
            if p.startswith(base_prefix):
                rel = p[len(base_prefix):]
                out_lines.append(f"--- a/{rel}\n")
            else:
                out_lines.append(line)
        elif line.startswith("+++ "):
            p = line[4:].split("\t", 1)[0].strip()
            if p.startswith(work_prefix):
                rel = p[len(work_prefix):]
                out_lines.append(f"+++ b/{rel}\n")
            else:
                out_lines.append(line)
        else:
            out_lines.append(line)
    return "".join(out_lines)


def prepare_workspace(
    meta: dict[str, Any],
    base_dir: Path,
    work_dir: Path,
    *,
    docker_ssh: str = "",
    container_bin: str = "podman",
    init_git: bool = True,
) -> Path:
    """Create a fresh isolated workspace for one SWE-bench instance."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(base_dir, work_dir, symlinks=True)

    (work_dir / "PROBLEM.md").write_text(
        f"# {meta['instance_id']} ({meta['repo']})\n\n{meta['problem_statement'].strip()}\n",
        encoding="utf-8",
    )
    (work_dir / ".swebench_meta.json").write_text(
        json.dumps(
            {
                "instance_id": meta["instance_id"],
                "repo": meta["repo"],
                "image": meta["image"],
                "base_dir": str(base_dir.resolve()),
                "docker_ssh": docker_ssh,
                "container_bin": container_bin,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    helper = work_dir / "_swebench_exec.py"
    helper.write_text(EXEC_HELPER_TEMPLATE, encoding="utf-8")
    helper.chmod(0o755)

    if init_git:
        subprocess.run(["git", "init", "-q"], cwd=str(work_dir), check=True)
        subprocess.run(["git", "config", "user.email", "bench@example.com"], cwd=str(work_dir), check=True)
        subprocess.run(["git", "config", "user.name", "Bench"], cwd=str(work_dir), check=True)
        exclude_p = work_dir / ".git" / "info" / "exclude"
        exclude_p.write_text("_swebench_exec.py\n.swebench_meta.json\nPROBLEM.md\n_peer_audit/\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=str(work_dir), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=str(work_dir), check=True)
    return work_dir


def build_task_prompt(meta: dict[str, Any]) -> str:
    return (
        f"You are solving a real-world GitHub issue from `{meta['repo']}` (SWE-bench Verified Hard: `{meta['instance_id']}`).\n\n"
        f"## Issue Description\n{meta['problem_statement'].strip()}\n\n"
        "## Instructions\n"
        "1. Inspect the repository in your current working directory to find the root cause.\n"
        "2. Run reproduction scripts and the repo's existing unit tests inside the official test environment using:\n"
        "   `python3 _swebench_exec.py \"<command>\"` (for example: `python3 _swebench_exec.py \"pytest path/to/test.py -q\"` "
        "or for Django `python3 _swebench_exec.py \"./tests/runtests.py <test_module>\"`).\n"
        "3. Apply a clean, minimal, backward-compatible fix directly to the source files in the repository.\n"
        "4. Verify both your reproduction test for the issue AND related existing tests pass via `_swebench_exec.py`.\n"
        "5. Do NOT leave temporary test/debug scripts behind in the repository (delete any scratch files before finishing) "
        "and do NOT modify `_swebench_exec.py`, `.swebench_meta.json`, or `PROBLEM.md`."
    )


def run_local_preset(
    meta_map: dict[str, dict[str, Any]],
    preset: str,
    base_root: Path,
    work_root: Path,
    out_preds: Path,
    out_stats: Path,
    *,
    instance_ids: list[str] | None = None,
    docker_ssh: str = "",
    container_bin: str = "podman",
) -> None:
    from gvs5h_local.solver import solve_task

    selected = instance_ids or list(HARD20_IDS)
    stats: list[dict[str, Any]] = json.loads(out_stats.read_text(encoding="utf-8")) if out_stats.exists() else []
    done_ids = {r["instance_id"] for r in stats}

    preds: dict[str, dict[str, Any]] = {}
    if out_preds.exists():
        for line in out_preds.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                preds[obj["instance_id"]] = obj

    for iid in selected:
        if iid in done_ids and iid in preds:
            print(f"Skipping completed {iid} : {preset}", flush=True)
            continue
        meta = meta_map[iid]
        base_dir = base_root / iid
        work_dir = work_root / preset / iid
        prepare_workspace(meta, base_dir, work_dir, docker_ssh=docker_ssh, container_bin=container_bin, init_git=True)
        prompt = build_task_prompt(meta)
        # Lightweight verify command: ensure workspace produces a non-empty valid git patch
        verify_cmd = (
            f"{sys.executable} -c \"import subprocess, sys; "
            "from pathlib import Path; "
            "import _swebench_exec as ex; "
            "p = ex.compute_patch(Path.cwd()); "
            "assert len(p.strip()) > 0, 'Empty patch: edit the target source files before finishing!'\""
        )
        t0 = time.monotonic()
        print(f"\n=== SWE-bench Hard20 [{iid}] : {preset} ===", flush=True)
        res = solve_task(
            task=prompt,
            workdir=str(work_dir),
            preset=preset,
            output_files=[],
            verify_cmd=verify_cmd,
            task_id=f"sweb_{iid}_{preset}",
            timeout_s=300,
            on_progress=lambda line: print(f"  {line}", flush=True),
        )
        elapsed_s = round(time.monotonic() - t0, 2)
        patch = compute_unified_patch(base_dir, work_dir)
        preds[iid] = {
            "instance_id": iid,
            "model_name_or_path": preset,
            "model_patch": patch,
        }
        out_preds.parent.mkdir(parents=True, exist_ok=True)
        out_preds.write_text(
            "\n".join(json.dumps(preds[k]) for k in sorted(preds)) + "\n",
            encoding="utf-8",
        )
        row = {
            "instance_id": iid,
            "repo": meta["repo"],
            "preset": preset,
            "smoke_passed": bool(res.get("passed")),
            "patch_bytes": len(patch.encode("utf-8")),
            "elapsed_s": elapsed_s,
            "calls": res.get("calls", 0),
            "prompt_tokens": res.get("prompt_tokens", 0),
            "completion_tokens": res.get("completion_tokens", 0),
            "artifact_dir": Path(str(res.get("artifact_dir") or "")).name,
        }
        stats = [r for r in stats if r["instance_id"] != iid] + [row]
        out_stats.parent.mkdir(parents=True, exist_ok=True)
        out_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(
            f"SAVED {iid} ({preset}): patch={row['patch_bytes']}B in {elapsed_s}s "
            f"(pt={row['prompt_tokens']:,}, ct={row['completion_tokens']:,})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 7: SWE-bench Verified Hard-20 Runner")
    ap.add_argument("--meta", type=Path, required=True, help="Path to swebench_hard20_meta.json")
    ap.add_argument("--base-root", type=Path, required=True, help="Directory of immutable base /testbed trees")
    ap.add_argument("--work-root", type=Path, default=Path("/tmp/swebench_hard20_work"))
    ap.add_argument("--docker-ssh", type=str, default=os.environ.get("SWEBENCH_DOCKER_SSH", ""))
    ap.add_argument("--container-bin", type=str, default=os.environ.get("SWEBENCH_CONTAINER_BIN", "podman"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep-workspaces", help="Materialize clean workspaces for a run label")
    p_prep.add_argument("--label", required=True)
    p_prep.add_argument("--ids", default="", help="Comma-separated instance IDs (default: all 20)")

    p_exp = sub.add_parser("export-preds", help="Export unified patches from workspaces to JSONL")
    p_exp.add_argument("--label", required=True)
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.add_argument("--ids", default="")

    p_loc = sub.add_parser("solve-local", help="Run a local GVS5H preset across Hard-20")
    p_loc.add_argument("--preset", required=True)
    p_loc.add_argument("--out-preds", type=Path, required=True)
    p_loc.add_argument("--out-stats", type=Path, required=True)
    p_loc.add_argument("--ids", default="")

    args = ap.parse_args()
    meta_map = load_meta(args.meta)

    if args.cmd == "prep-workspaces":
        ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else list(HARD20_IDS)
        for iid in ids:
            wd = prepare_workspace(
                meta_map[iid],
                args.base_root / iid,
                args.work_root / args.label / iid,
                docker_ssh=args.docker_ssh,
                container_bin=args.container_bin,
                init_git=True,
            )
            print(f"PREPPED {wd}")
    elif args.cmd == "export-preds":
        ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else list(HARD20_IDS)
        rows = []
        for iid in ids:
            wd = args.work_root / args.label / iid
            patch = compute_unified_patch(args.base_root / iid, wd) if wd.exists() else ""
            rows.append({
                "instance_id": iid,
                "model_name_or_path": args.label,
                "model_patch": patch,
            })
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        non_empty = sum(1 for r in rows if r["model_patch"].strip())
        print(f"EXPORTED {len(rows)} predictions ({non_empty} non-empty) -> {args.out}")
    elif args.cmd == "solve-local":
        ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else list(HARD20_IDS)
        run_local_preset(
            meta_map,
            args.preset,
            args.base_root,
            args.work_root,
            args.out_preds,
            args.out_stats,
            instance_ids=ids,
            docker_ssh=args.docker_ssh,
            container_bin=args.container_bin,
        )


if __name__ == "__main__":
    main()
