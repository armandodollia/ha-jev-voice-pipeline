"""General-purpose GVS5H fresh-context solver for single-file, multi-file, and text tasks."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Callable

from .board import SwarmBoard, evaluate_smolswarm_trajectory, write_trajectories_jsonl
from . import served
from .gateway import (
    GatewayLeaseConflictError,
    LeaseKeeper,
    acquire_gateway_lease,
    check_mac_resources,
    est_prompt_tokens,
    fetch_cluster_availability,
    fetch_monitor_state,
    gateway_chat,
    gateway_decision,
    parse_cluster_availability,
    release_gateway_lease,
)
from .presets import (
    build_heterogeneous_routes,
    build_multiagent_routes,
    build_role_route,
    get_catalog,
    get_preset,
    load_config,
)
from .router import (
    _estimate_item_prompt_chars,
    _is_3080_unknown_or_busy_legacy,
    _is_4090_blocked_for_auto,
    _is_m5_usable,
    _node_lease_blocks_model,
    _preset_uses_4090,
    classify_work_ps5,
    is_3080_model,
    is_4090_model,
    is_m5_model,
    resolve_batch_preset,
    resolve_task_preset,
    resolve_worker_tool_mode,
)
from .routing_core import (
    classify_failure_kind,
    classify_repro_outcome,
    expand_parametric_pool,
    inspect_request_media_and_tokens,
    next_escalation_model,
    normalize_effort_override,
    pick_cross_family_auditor,
    resolve_effort_override,
    plan_phase_topology,
)
from .telemetry import compute_dynamic_tail_cutoff, get_telemetry_store
from .tooling import build_tooling_guidance
from .proc_guard import cleanup_orphaned_sandbox_processes, run_guarded_command
from .worker_agent import MIN_ANSWER_ROOM, PYTHON_WORKER_TOOL_SPECS, WorkerSandbox, run_tool_worker


def _worker_tool_mode(ws: "LedgerWorkspace | None" = None, *, model: str | None = None) -> str:
    """Return active worker tool mode: 'off', 'standard', or 'python'."""
    # Opus #2: Never attach tools to models whose catalog marks supports_tools=False (e.g. DeepSeek UD-IQ1_M)
    if model and not get_catalog().supports_tools(model):
        return "off"
    # Preserve backwards compatibility with existing unit tests that mock solver.gateway_chat
    if getattr(gateway_chat, "__module__", "") != "gvs5h_local.gateway":
        return "off"
    requested = getattr(ws, "tool_mode", None) if ws is not None else None
    wt = getattr(ws, "work_type", None) if ws is not None else None
    dom = getattr(ws, "tooling_domain", None) if ws is not None else None
    return resolve_worker_tool_mode(requested, model=model, work_type=wt, tooling_domain=dom)


def _worker_tools_enabled(ws: "LedgerWorkspace | None" = None, *, model: str | None = None) -> bool:
    """Enable full tool-calling workers unless PS5/env selects 'none'/'off' or tests mock gateway_chat."""
    return _worker_tool_mode(ws, model=model) != "off"


def _is_4090_busy_or_protected(
    cluster: dict[str, Any] | None,
    cat: Any,
    *,
    target_family: str | None = None,
    target_profile: str | None = None,
) -> bool:
    """Return True if RTX 4090 is offline, leased, holding an overnight/unknown model, or actively busy on another profile/family."""
    from .routing_core import _active_lease_for_node

    r4 = (cluster.get("rtx4090") or {}) if isinstance(cluster, dict) else {}
    if not r4.get("available", True):
        return True
    if r4.get("leased") or _active_lease_for_node(cluster.get("leases") if isinstance(cluster, dict) else None, "rtx4090", cluster):
        return True
    act = str(r4.get("active_model") or "")
    if act and (cat.is_overnight_only(act) or cat.get(act) is None or (cat.get(act) or {}).get("unknown_live", False)):
        return True
    if int(r4.get("slots_active") or 0) > 0 and (act or r4.get("profile")):
        if target_profile is not None:
            act_prof = str(cat.profile_of(act) or r4.get("profile") or "").strip().lower()
            if act_prof and act_prof != str(target_profile).strip().lower():
                return True
        elif not act or target_family is None or cat.family_of(act) != target_family:
            return True
    return False


def _file_digest_fast(path: Path) -> str | None:
    """SHA-256 for files <=4MB, stat(size, mtime_ns) for >4MB so large projects stay fast and low-RAM."""
    try:
        if not path.is_file():
            return None
        st = path.stat()
        if st.st_size > 4 * 1024 * 1024:
            return f"stat:{st.st_size}:{st.st_mtime_ns}"
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _file_digest_matches(path: Path, expected: str | None) -> bool:
    if expected is None:
        return not path.exists()
    if expected.startswith("stat:"):
        try:
            if not path.is_file():
                return False
            st = path.stat()
            return f"stat:{st.st_size}:{st.st_mtime_ns}" == expected
        except OSError:
            return False
    return _file_sha256(path) == expected


def _path_state_digest(workdir: str, rel: str) -> str | None:
    """Digest of `rel` inside `workdir`, encoding symlink target identity (even for missing targets!)."""
    norm_rel = normalize_rel_path(rel)
    wd_real = os.path.realpath(workdir)
    target_p = validate_target_path(workdir, norm_rel)
    target_d = _file_digest_fast(target_p)
    target_rel = os.path.relpath(str(target_p), wd_real).replace(os.sep, "/")
    if target_rel != norm_rel:
        if target_d is None:
            return f"link:{target_rel}|__MISSING__"
        return f"link:{target_rel}|{target_d}"
    return target_d


def _content_state_digest(workdir: str, rel: str, content: str) -> str:
    """Compute exact baseline digest from just-published `content` without re-reading disk after callbacks."""
    norm_rel = normalize_rel_path(rel)
    wd_real = os.path.realpath(workdir)
    target_p = validate_target_path(workdir, norm_rel)
    target_rel = os.path.relpath(str(target_p), wd_real).replace(os.sep, "/")
    raw = content.encode("utf-8")
    if len(raw) > 4 * 1024 * 1024:
        d = _file_digest_fast(target_p) or hashlib.sha256(raw).hexdigest()
    else:
        d = hashlib.sha256(raw).hexdigest()
    if target_rel != norm_rel:
        return f"link:{target_rel}|{d}"
    return d


def _path_digest_matches(workdir: str, rel: str, expected: str | None) -> bool:
    """Verify `rel` inside `workdir` still matches baseline (catching content edits, symlink retargeting & new symlinks)."""
    if expected == "__CONFLICT__":
        return False
    norm_rel = normalize_rel_path(rel)
    wd_real = os.path.realpath(workdir)
    target_p = validate_target_path(workdir, norm_rel)
    cur_target_rel = os.path.relpath(str(target_p), wd_real).replace(os.sep, "/")
    if expected is None:
        raw_p = Path(wd_real) / norm_rel
        return cur_target_rel == norm_rel and not raw_p.is_symlink() and not target_p.exists()
    if expected.startswith("link:"):
        rest = expected[len("link:"):]
        exp_target_rel, _, exp_digest = rest.partition("|")
        if cur_target_rel != exp_target_rel:
            return False
        if exp_digest == "__MISSING__":
            return not target_p.exists()
        return _file_digest_matches(target_p, exp_digest)
    if cur_target_rel != norm_rel:
        return False
    return _file_digest_matches(target_p, expected)


def _lookup_baseline_digest(
    originals_digest: dict[str, str | None],
    workdir: str,
    rel: str,
    *,
    _seen: set[str] | None = None,
) -> str | None:
    """Look up baseline digest by logical path, resolving nested dir/file symlinks against the ORIGINAL snapshot."""
    norm_rel = normalize_rel_path(rel)
    if _seen is None:
        _seen = set()
    if norm_rel in _seen:
        return "__CONFLICT__"
    _seen.add(norm_rel)
    if norm_rel in originals_digest:
        return originals_digest[norm_rel]
    if rel in originals_digest:
        return originals_digest[rel]
    # Check whether `rel` traverses a recorded directory symlink (verifying ancestor link target AND resolving
    # nested children strictly from the original snapshot without following any post-snapshot retargeted child links!)
    parts = norm_rel.split("/")
    wd_real = os.path.realpath(workdir)
    for i in range(1, len(parts)):
        anc = "/".join(parts[:i])
        dl_key = f"__dirlink__:{anc}"
        if dl_key in originals_digest:
            exp_anc_target = originals_digest[dl_key]
            try:
                cur_anc_real = os.path.realpath(str(Path(wd_real) / anc))
                cur_anc_rel = os.path.relpath(cur_anc_real, wd_real).replace(os.sep, "/")
            except OSError:
                return "__CONFLICT__"
            if cur_anc_rel != exp_anc_target:
                return "__CONFLICT__"
            rem = "/".join(parts[i:])
            mapped_rel = normalize_rel_path(f"{exp_anc_target}/{rem}") if exp_anc_target and exp_anc_target != "." else rem
            sub = _lookup_baseline_digest(originals_digest, workdir, mapped_rel, _seen=_seen)
            if sub == "__CONFLICT__":
                return "__CONFLICT__"
            if sub is None:
                return f"link:{mapped_rel}|__MISSING__"
            if sub.startswith("link:"):
                return sub
            return f"link:{mapped_rel}|{sub}"
    return None


def _snapshot_workspace_digests(workdir: str) -> dict[str, str | None]:
    """Capture baseline digests for files AND symlink identities in workdir (skipping venvs & using stat for >4MB)."""
    from .worker_agent import _is_venv_dir

    out: dict[str, str | None] = {}
    wd = Path(os.path.realpath(workdir))
    wd_s = str(wd)
    skip_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache", ".pytest_cache"}
    if not wd.is_dir():
        return out
    try:
        for dp, dnames, fnames in os.walk(wd, followlinks=False):
            keep_d: list[str] = []
            for d in dnames:
                if d in skip_dirs:
                    continue
                dp_sub = Path(dp) / d
                if dp_sub.is_symlink():
                    try:
                        real_sub = os.path.realpath(str(dp_sub))
                        if os.path.isdir(real_sub) and (real_sub == wd_s or real_sub.startswith(wd_s + os.sep)):
                            rel_d = os.path.relpath(str(dp_sub), wd_s).replace(os.sep, "/")
                            rel_t = os.path.relpath(real_sub, wd_s).replace(os.sep, "/")
                            out[f"__dirlink__:{rel_d}"] = rel_t
                    except OSError:
                        pass
                    continue
                if _is_venv_dir(dp_sub):
                    continue
                keep_d.append(d)
            dnames[:] = keep_d
            for fn in fnames:
                fp = Path(dp) / fn
                rel = os.path.relpath(str(fp), wd_s).replace(os.sep, "/")
                if fp.is_symlink():
                    try:
                        sd = _path_state_digest(workdir, rel)
                        if sd is not None:
                            out[rel] = sd
                    except Exception:
                        pass
                    continue
                if not fp.is_file():
                    continue
                out[rel] = _file_digest_fast(fp)
    except OSError:
        pass
    return out


def _live_ctx_for_model(model: str, cluster: dict[str, Any] | None, cat: Any | None = None) -> int | None:
    """Return the live active node context limit for `model` when reported by `cluster`, else None."""
    if not cluster or not model:
        return None
    cat = cat or get_catalog()
    node = cat.node_of(model)
    info = cluster.get(node) if isinstance(cluster.get(node), dict) else None
    if not info:
        return None
    raw_ctx = info.get("n_ctx") or info.get("ctx")
    if not raw_ctx:
        return None
    try:
        live_c = int(raw_ctx)
    except (TypeError, ValueError):
        return None
    if live_c <= 0:
        return None
    # Match when the node is currently serving this model/profile (or is the active profile on that node)
    m_prof = cat.profile_of(model)
    act_prof = str(info.get("profile") or "").strip()
    act_model = str(info.get("active_model") or info.get("model") or "").strip()
    if (
        (act_model and cat.resolve_id(act_model) == cat.resolve_id(model))
        or (act_prof and m_prof and act_prof == m_prof)
    ):
        return live_c
    return None


def _effective_model_ctx(model: str, cluster: dict[str, Any] | None, cfg: dict[str, Any] | None = None, cat: Any | None = None) -> int:
    """Return the tightest positive context limit across catalog, static config, and live node telemetry."""
    cat = cat or get_catalog()
    cfg = cfg if cfg is not None else load_config()
    cat_c = cat.ctx_of(model, 0) if cat.get(model) else 0
    static_c = int((cfg.get("model_ctx") or {}).get(model) or 0)
    live_c = _live_ctx_for_model(model, cluster, cat) or 0
    cands = [c for c in (cat_c, static_c, live_c) if c and c > 0]
    return min(cands) if cands else 131072


def _execute_tool_worker_attempt(
    ws: LedgerWorkspace,
    *,
    role: str,
    model: str,
    route: dict[str, Any],
    workdir: str,
    output_files: list[str],
    verify_cmd: str | None,
    system_intro: str,
    user_prompt: str,
    temperature: float,
    session_suffix: str,
    timeout_s: int,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[str], None] | None = None,
    board: SwarmBoard | None = None,
    seat: str | None = None,
    wake_prompt: str | None = None,
    max_wakes: int = 1,
    max_rounds: int | None = None,
    force_tool_mode: str | None = None,
    capture_messages: bool = False,
    seed_files: dict[str, str] | None = None,
    readonly_seed_files: dict[str, str] | None = None,
    prior_messages: list[dict[str, Any]] | None = None,
    pinned_system_prompt: str | None = None,
    pinned_session_id: str | None = None,
    live_ctx: int | None = None,
) -> dict[str, Any]:
    """Run a full tool-calling worker inside an isolated copy-on-write sandbox and verify its result."""
    eff_cancel = cancel_event if cancel_event is not None else ws.cancel_event
    if eff_cancel is not None and eff_cancel.is_set():
        return {
            "files": {},
            "answer": "",
            "notes": "",
            "status": "cancelled",
            "cancelled": True,
            "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"},
        }

    tool_mode = force_tool_mode or _worker_tool_mode(ws, model=model)
    if tool_mode == "off" and board is not None:
        tool_mode = "standard"
    eff_max_rounds = max_rounds
    sbx = WorkerSandbox(workdir, output_files=output_files, tag=f"{ws.task_id}_{session_suffix}")
    try:
        if seed_files:
            for rel_p, body_txt in seed_files.items():
                try:
                    sbx.write_file(rel_p, body_txt)
                except Exception:
                    pass
        if readonly_seed_files:
            for rel_p, body_txt in readonly_seed_files.items():
                try:
                    sbx.seed_readonly_file(rel_p, body_txt)
                except Exception:
                    pass
        seed_note = (
            "\nNOTE: Prior candidate file(s) ("
            + ", ".join(sorted(seed_files.keys()))
            + ") are ALREADY present on disk in your isolated sandbox — inspect and patch them in place with "
            "`edit_file` instead of rewriting from scratch unless a clean rewrite is truly needed.\n"
            if seed_files
            else ""
        )
        if tool_mode == "python":
            target_clause = (
                "Target files to create or update via `write_file` / `edit_file` (or `ws.write` / `ws.edit`):\n"
                + "\n".join(f"- {p}" for p in output_files)
                if output_files
                else "Use `write_file` / `edit_file` to create or update the required files cleanly in your sandbox."
            )
            verify_clause = (
                f"\nVerification command (run this with `ws.sh(...)` inside `run_python` before finishing):\n{verify_cmd}"
                if verify_cmd
                else ""
            )
            board_tool_line = (
                "You also have shared team board & file-shelf tools: `post_message`, `read_messages`, "
                "`wait_for_message`, `share_file`, `list_shared_files`, and `read_shared_file`.\n"
                if (board is not None and seat)
                else ""
            )
            tool_sys = (
                f"{system_intro}\n\n"
                "You have agentic tools inside an isolated copy-on-write sandbox of the workspace: "
                "`run_python`, `write_file`, and `edit_file`.\n"
                + board_tool_line
                + "Use `write_file` to write full source files directly and `edit_file` for targeted patches "
                "(do NOT wrap large source files in triple-quoted string chunks inside `run_python`).\n"
                "Inside `run_python`, a pre-imported `ws` helper is already in scope (no import needed): "
                "`ws.files(subdir='.', glob='')`, `ws.grep(pattern, subdir='.', glob='')`, "
                "`ws.read(path, start=1, end=None)`, `ws.read_bytes(path)`, "
                "`ws.write(path, content)`, `ws.edit(path, old, new)`, and `ws.sh(cmd, timeout=60)`.\n"
                "Batch multiple file reads, searches, calculations, and verification/test commands into concise "
                "`run_python` calls and `print()` only concise facts so context stays small. "
                "Fix any errors you observe, and finish with a short factual summary."
                + seed_note
                + ws.tooling_suffix()
                + "\n\n"
                + target_clause
                + verify_clause
            )
        else:
            target_clause = (
                "Target files to create or update via `write_file` / `edit_file`:\n"
                + "\n".join(f"- {p}" for p in output_files)
                if output_files
                else "Use `write_file` / `edit_file` to create or update the required files cleanly in your sandbox."
            )
            verify_clause = (
                f"\nVerification command (run this with `run_command` to test and debug before finishing):\n{verify_cmd}"
                if verify_cmd
                else ""
            )
            board_tool_line = (
                "You also have shared team board & file-shelf tools: `post_message`, `read_messages`, "
                "`wait_for_message`, `share_file`, `list_shared_files`, and `read_shared_file`.\n"
                if (board is not None and seat)
                else ""
            )
            tool_sys = (
                f"{system_intro}\n\n"
                "You have full agentic tools inside an isolated copy-on-write sandbox of the workspace: "
                "`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, and `run_command`.\n"
                + board_tool_line
                + "Inspect any files you need, write/edit code directly with `write_file`/`edit_file`, run compilers/tests/Python "
                "scripts with `run_command`, fix any errors you observe, and finish with a short factual summary."
                + seed_note
                + ws.tooling_suffix()
                + "\n\n"
                + target_clause
                + verify_clause
            )

        eff_user_prompt = user_prompt
        if pinned_system_prompt:
            tool_sys = pinned_system_prompt
            # Keep system_prompt byte-identical across live turns so 4090 KV prefix hits 100%;
            # pass this turn's target files and verify_cmd inside the appended user turn instead.
            turn_clauses: list[str] = []
            if target_clause:
                turn_clauses.append(target_clause)
            if verify_clause:
                turn_clauses.append(verify_clause.lstrip("\n"))
            if seed_note:
                turn_clauses.append(seed_note.lstrip("\n"))
            if turn_clauses:
                eff_user_prompt = f"{user_prompt}\n\n" + "\n\n".join(turn_clauses)

        session_id = pinned_session_id or (f"gvs5h-{ws.task_id}-{session_suffix}" if session_suffix else f"gvs5h-{ws.task_id}")
        flow_id = f"{session_id}:live" if pinned_session_id else f"{session_id}:{role}"
        eff_live_ctx = live_ctx if (live_ctx and int(live_ctx) > 0) else _live_ctx_for_model(model, getattr(ws, "cluster", None))
        res = run_tool_worker(
            sbx=sbx,
            model=model,
            system_prompt=tool_sys,
            user_prompt=eff_user_prompt,
            tool_mode=tool_mode,
            reasoning_effort=route.get("reasoning_effort"),
            reasoning_budget_tokens=route.get("reasoning_budget_tokens"),
            temperature=temperature,
            session_id=session_id,
            flow_id=flow_id,
            max_rounds=eff_max_rounds,
            cancel_event=eff_cancel,
            on_step=(
                (lambda step: _emit_progress(on_progress, f"[{ws.task_id}] ({seat or model}) {step}"))
                if on_progress is not None
                else None
            ),
            board=board,
            seat=seat,
            wake_prompt=wake_prompt,
            max_wakes=max_wakes,
            capture_messages=capture_messages,
            prior_messages=prior_messages,
            run_id=getattr(ws, "run_lease_id", ws.task_id),
            live_ctx=eff_live_ctx,
        )
        ws.record_call({
            "t": round(time.time(), 3),
            "role": role,
            "model": model,
            "served_model": res.get("served_model") or model,
            "served_profile": res.get("served_profile") or "",
            "served_model_mismatch": bool(res.get("served_model_mismatch", False)),
            "seat": seat,
            "session_id": session_id,
            "tool_mode": res.get("tool_mode", tool_mode),
            "reasoning_effort": route.get("reasoning_effort"),
            "reasoning_budget_tokens": route.get("reasoning_budget_tokens"),
            "finish_reason": res.get("finish_reason"),
            "prompt_tokens": res.get("prompt_tokens"),
            "peak_prompt_tokens": res.get("peak_prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "decode_tps": res.get("decode_tps"),
            "elapsed_s": res.get("elapsed_s"),
            "rounds_ran": res.get("rounds_ran", 0),
            "tool_calls_ran": res.get("tool_calls_ran", 0),
            "wakes_used": res.get("wakes_used", 0),
            "infra_exhausted": False,
        })

        if res.get("cancelled") or (eff_cancel is not None and eff_cancel.is_set()):
            out_cancelled: dict[str, Any] = {
                "files": {},
                "answer": "",
                "notes": "",
                "status": "cancelled",
                "cancelled": True,
                "finish_reason": "cancelled",
                "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"},
            }
            if capture_messages:
                out_cancelled["messages"] = res.get("messages") or []
            return out_cancelled

        files = dict(res.get("files") or {})
        reply_text = res.get("content") or ""
        # Fallback: if a model emitted inline ### FILE: blocks instead of calling write_file, materialize them too
        if (not files or (output_files and len(files) < len(output_files))) and reply_text.strip():
            inline_blocks = parse_file_blocks(reply_text, output_files or None)
            for rel, body in inline_blocks.items():
                if rel not in files:
                    try:
                        sbx.write_file(rel, body)
                        files[rel] = body
                    except Exception:
                        pass

        # Authoritative verification on EXACTLY the publishable files (Astra #2: undeclared helper files
        # in the sandbox must NOT let a candidate pass verification if those files won't be published!).
        if output_files:
            norm_req = [normalize_rel_path(p) for p in output_files]
            missing = [p for p in norm_req if p not in files]
            if missing:
                ver: dict[str, Any] = {
                    "ran": True,
                    "passed": False,
                    "returncode": 2,
                    "elapsed_s": 0.0,
                    "output": f"Worker omitted required output_files: {', '.join(missing)}",
                }
            else:
                publishable = {p: files[p] for p in norm_req}
                files = publishable
                if verify_cmd:
                    sbx._had_subprocesses = True
                    with tempfile.TemporaryDirectory(prefix="gvs5h_ver_pub_") as vtd:
                        _materialize_isolated_snapshot(workdir, publishable, vtd)
                        ver = run_verify_cmd(vtd, verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel, host_workdir=workdir)
                else:
                    ver = {"ran": False, "passed": bool(files), "returncode": 0, "elapsed_s": 0.0, "output": ""}
        elif verify_cmd:
            sbx._had_subprocesses = True
            ver = run_verify_cmd(str(sbx.root), verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel, host_workdir=workdir)
        else:
            ver = {"ran": False, "passed": bool(files or reply_text.strip()), "returncode": 0, "elapsed_s": 0.0, "output": ""}

        if board is not None and seat:
            board.record_verify(
                seat,
                passed=bool(ver.get("passed")),
                returncode=int(ver.get("returncode", -1)),
                summary=(ver.get("output") or "")[:500],
            )

        clean_summary = strip_think(reply_text)[:3000]
        attempt_out: dict[str, Any] = {
            "files": files,
            "answer": clean_summary,
            "notes": clean_summary[:2000],
            "status": "solved" if ver.get("passed") else "progress",
            "cancelled": False,
            "finish_reason": res.get("finish_reason"),
            "tool_calls_ran": res.get("tool_calls_ran", 0),
            "served_model": res.get("served_model") or model,
            "served_model_mismatch": bool(res.get("served_model_mismatch", False)),
            "decode_tps": res.get("decode_tps"),
            "verify": ver,
        }
        if capture_messages:
            attempt_out["messages"] = res.get("messages") or []
            attempt_out["system_prompt"] = tool_sys
            attempt_out["session_id"] = session_id
            attempt_out["tool_mode"] = res.get("tool_mode", tool_mode)
        return attempt_out
    finally:
        sbx.cleanup()

MAX_TASKS = 12
MAX_PLAN_CHARS = 4000
MAX_NOTES_CHARS = 12000
LIVE_SOLVER_MAX_TOKENS = int(os.environ.get("GVS5H_LIVE_SOLVER_MAX_TOKENS", "750000"))


def _is_live_solver_model(model: str | None) -> bool:
    return bool(model and get_catalog().is_live_solver(model))


# Dynamically populated from cluster_catalog.json (backwards-compatible export)
LIVE_SOLVER_MODELS = frozenset(
    mid for mid, rec in get_catalog().all_models().items() if rec.get("live_solver")
)


def _build_live_solver_system_prompt(ws: LedgerWorkspace, *, tool_mode: str) -> str:
    """Stable task-agnostic system prompt for a persistent 1M live solver so Basalt 4090 KV prefix hits across turns."""
    use_py = (tool_mode or "standard").strip().lower() in ("python", "codeact", "py")
    if use_py:
        return (
            "You are a persistent frontier software and systems engineer working continuously across turns "
            "on this repository inside an isolated copy-on-write sandbox.\n\n"
            "You have agentic tools: `run_python`, `write_file`, and `edit_file`.\n"
            "Use `write_file` to write full source files directly and `edit_file` for targeted patches "
            "(do NOT wrap large source files in triple-quoted string chunks inside `run_python`).\n"
            "Inside `run_python`, a pre-imported `ws` helper is already in scope (no import needed): "
            "`ws.files(subdir='.', glob='')`, `ws.grep(pattern, subdir='.', glob='')`, "
            "`ws.read(path, start=1, end=None)`, `ws.read_bytes(path)`, "
            "`ws.write(path, content)`, `ws.edit(path, old, new)`, and `ws.sh(cmd, timeout=60)`.\n"
            "Remember files you already inspected, constraints from earlier turns, and verified findings so you "
            "never re-derive or loop on prior work. Each new user turn specifies that turn's concrete task, "
            "target files, and verification command. Fix any errors you observe and finish with a short factual summary."
            + ws.tooling_suffix()
        )
    return (
        "You are a persistent frontier software and systems engineer working continuously across turns "
        "on this repository inside an isolated copy-on-write sandbox.\n\n"
        "You have full agentic tools: `list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, and `run_command`.\n"
        "Remember files you already inspected, constraints from earlier turns, and verified findings so you "
        "never re-derive or loop on prior work. Each new user turn specifies that turn's concrete task, "
        "target files, and verification command. Fix any errors you observe and finish with a short factual summary."
        + ws.tooling_suffix()
    )


def _run_live_solver_turn(
    ws: LedgerWorkspace,
    full_problem: str,
    workdir: str,
    output_files: list[str],
    verify_cmd: str | None,
    route: dict[str, Any],
    *,
    live_state: dict[str, Any],
    max_iters: int = 2,
    timeout_s: int = 120,
    on_progress: Callable[[str], None] | None = None,
    worker_max_rounds: int | None = None,
    max_context_tokens: int = LIVE_SOLVER_MAX_TOKENS,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None, dict[str, Any]]:
    """Continue a persistent 1M live solver conversation across gvs5h_solve turns, resetting only at `max_context_tokens`."""
    model = str(route["model"])
    eff_tm = _worker_tool_mode(ws, model=model)
    if eff_tm == "off":
        eff_tm = "python"

    prior_msgs: list[dict[str, Any]] = []
    pinned_sys: str = ""
    pinned_sid: str = str(live_state.get("session_id") or f"gvs5h-live-{ws.task_id}")
    turns_so_far = int(live_state.get("turns") or 0)

    same_session = (
        isinstance(live_state, dict)
        and live_state.get("model") == model
        and live_state.get("workdir") == workdir
        and live_state.get("tool_mode") == eff_tm
        and isinstance(live_state.get("messages"), list)
        and len(live_state.get("messages") or []) > 0
        and isinstance(live_state.get("system_prompt"), str)
        and bool(live_state.get("system_prompt"))
    )
    if same_session:
        cand_sys = str(live_state["system_prompt"])
        cand_msgs = [dict(m) for m in live_state["messages"] if isinstance(m, dict) and m.get("role") != "system"]
        est_tok = est_prompt_tokens([{"role": "system", "content": cand_sys}] + cand_msgs + [{"role": "user", "content": full_problem}])
        if est_tok >= max_context_tokens:
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] [live-solver] context ~{est_tok:,} tok >= {max_context_tokens:,} limit -> resetting fresh solver context on {model}",
            )
            turns_so_far = 0
            pinned_sid = f"gvs5h-live-{ws.task_id}"
        else:
            pinned_sys = cand_sys
            prior_msgs = cand_msgs
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] [live-solver] continuing warm {model} turn {turns_so_far + 1} (~{est_tok:,}/{max_context_tokens:,} tok)",
            )

    if not pinned_sys:
        pinned_sys = _build_live_solver_system_prompt(ws, tool_mode=eff_tm)

    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = None
    cur_msgs = list(prior_msgs)
    cur_turns = turns_so_far

    for it in range(1, max(1, min(3, max_iters)) + 1):
        if ws.is_cancelled():
            break
        if it == 1:
            turn_prompt = (
                f"FOLLOW-UP TURN {cur_turns + 1} (the workspace on disk already reflects any passed edits from earlier turns):\n\n{full_problem}"
                if cur_msgs
                else full_problem
            )
        else:
            v_out = (last_verify or {}).get("output") or ""
            turn_prompt = (
                f"Previous attempt failed verification (rc={(last_verify or {}).get('returncode', -1)}).\n"
                f"LATEST VERIFY OUTPUT:\n{v_out[-3000:]}\n\n"
                "Fix the failure cleanly without repeating the same bug, then re-verify."
            )
        tr = _execute_tool_worker_attempt(
            ws,
            role=f"live:{cur_turns + 1}.{it}",
            model=model,
            route=route,
            workdir=workdir,
            output_files=output_files,
            verify_cmd=verify_cmd,
            system_intro="",
            user_prompt=turn_prompt,
            temperature=0.2,
            session_suffix=f"live{cur_turns + 1}_{it}",
            timeout_s=timeout_s,
            max_rounds=worker_max_rounds,
            force_tool_mode=eff_tm,
            cancel_event=ws.cancel_event,
            on_progress=on_progress,
            capture_messages=True,
            seed_files=(best_files if (it > 1 and best_files) else None),
            prior_messages=(cur_msgs if cur_msgs else None),
            pinned_system_prompt=pinned_sys,
            pinned_session_id=pinned_sid,
        )
        captured = tr.get("messages") or []
        if captured:
            cur_msgs = [dict(m) for m in captured if isinstance(m, dict) and m.get("role") != "system"]
        if ws.is_cancelled() or tr.get("cancelled"):
            break
        cur_turns += 1
        if tr.get("files"):
            best_files = tr["files"]
            ws.save_candidate(tr["files"])
        if tr.get("notes"):
            ws.append("notes.md", f"\n## live:{cur_turns}\n{tr['notes']}\n")
        last_verify = tr.get("verify")
        if last_verify and last_verify.get("ran"):
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] live turn {cur_turns} verify {'PASSED' if last_verify.get('passed') else 'FAILED'} "
                f"(rc={last_verify.get('returncode')}, {last_verify.get('elapsed_s', 0)}s, tools={tr.get('tool_calls_ran', 0)})",
            )
        if last_verify and last_verify.get("passed"):
            final_text = tr.get("answer") or tr.get("notes") or "Passed verification."
            new_est = est_prompt_tokens([{"role": "system", "content": pinned_sys}] + cur_msgs)
            new_state = {
                "model": model,
                "system_prompt": pinned_sys,
                "messages": cur_msgs,
                "workdir": workdir,
                "tool_mode": eff_tm,
                "session_id": pinned_sid,
                "turns": cur_turns,
                "est_tokens": new_est,
            }
            return True, best_files, final_text, last_verify, new_state
        if not verify_cmd and (best_files or (tr.get("answer") or "").strip()):
            final_text = tr.get("answer") or tr.get("notes") or ""
            new_est = est_prompt_tokens([{"role": "system", "content": pinned_sys}] + cur_msgs)
            new_state = {
                "model": model,
                "system_prompt": pinned_sys,
                "messages": cur_msgs,
                "workdir": workdir,
                "tool_mode": eff_tm,
                "session_id": pinned_sid,
                "turns": cur_turns,
                "est_tokens": new_est,
            }
            return True, best_files, final_text, last_verify, new_state

    new_est = est_prompt_tokens([{"role": "system", "content": pinned_sys}] + cur_msgs)
    new_state = {
        "model": model,
        "system_prompt": pinned_sys,
        "messages": cur_msgs,
        "workdir": workdir,
        "tool_mode": eff_tm,
        "session_id": pinned_sid,
        "turns": cur_turns,
        "est_tokens": new_est,
    }
    return False, best_files, final_text, last_verify, new_state
DEFAULT_ARTIFACT_ROOT = Path(
    os.path.expanduser(os.environ.get("GVS5H_STATE_DIR", "~/.local/state/gvs5h-local/runs"))
)


def _artifact_root() -> Path:
    env_dir = os.environ.get("GVS5H_STATE_DIR")
    if env_dir:
        return Path(os.path.expanduser(env_dir))
    return DEFAULT_ARTIFACT_ROOT

_VERIFY_LOCKS_GUARD = threading.Lock()
_VERIFY_LOCKS: dict[str, threading.Lock] = {}


def _get_verify_lock(workdir: str) -> threading.Lock:
    key = os.path.realpath(workdir)
    with _VERIFY_LOCKS_GUARD:
        lock = _VERIFY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _VERIFY_LOCKS[key] = lock
        return lock


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def _emit_progress(on_progress: Callable[[str], None] | None, msg: str) -> None:
    if on_progress is None:
        return
    try:
        on_progress(msg)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Text & Multi-file parsing helpers
# ---------------------------------------------------------------------------

def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def strip_code(text: str) -> str:
    return re.sub(r"```.*?```", "[code omitted -- approach only]", text or "", flags=re.DOTALL).strip()


def parse_sections(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    for line in strip_think(text).splitlines():
        s = line.strip()
        m = (
            re.match(r"^#{1,3}\s*([A-Za-z_]+)\s*$", s)
            or re.match(r"^\*\*([A-Za-z_]+)\*\*\s*:?\s*$", s)
            or re.match(r"^([A-Z_]{3,})\s*:\s*$", s)
        )
        if m:
            if cur is not None:
                out[cur] = "\n".join(buf).strip()
            cur, buf = m.group(1).upper(), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf).strip()
    return out


def parse_bullets(text: str) -> list[str]:
    items: list[str] = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(?:[-*]|\d+[.)])\s+(.*\S)", line)
        if m:
            items.append(m.group(1).strip())
    return items


def parse_tasks(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b in parse_bullets(text):
        m = re.match(r"\[\s*([a-z_ ]+?)\s*\]\s*(.*)", b, re.I)
        if m:
            raw = m.group(1).lower().replace(" ", "").replace("_", "")
            desc = m.group(2).strip()
            status = "done" if raw == "done" else ("in_progress" if raw in ("wip", "inprogress") else "pending")
        else:
            desc, status = b, "pending"
        if desc:
            out.append({"id": len(out) + 1, "desc": desc, "status": status, "result": ""})
    return out[:MAX_TASKS]


def _unwrap_fence(block: str) -> str:
    text = block.strip()
    if not text:
        return ""
    lines = text.splitlines()
    # Handle ```lang ... ``` or ````lang ... ````
    m_open = re.match(r"^(`{3,})[A-Za-z0-9_.+-]*\s*$", lines[0].strip())
    if m_open and len(lines) >= 2:
        fence = m_open.group(1)
        if lines[-1].strip() == fence:
            return "\n".join(lines[1:-1])
        # Sometimes trailing commentary follows the closing fence
        for idx in range(len(lines) - 1, 0, -1):
            if lines[idx].strip() == fence:
                return "\n".join(lines[1:idx])
    # Fallback: extract first fenced block if the whole section has prose before a fence
    m = re.search(r"```[A-Za-z0-9_.+-]*\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    return text


def normalize_rel_path(path_str: str) -> str:
    p = path_str.strip().strip("`").strip("\"'").strip()
    p = p.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def parse_file_blocks(text: str, output_files: list[str] | None = None) -> dict[str, str]:
    """Parse `### FILE: <relpath>` blocks (plus single-file `### CODE` fallback)."""
    cleaned = strip_think(text)
    expected = [normalize_rel_path(p) for p in (output_files or []) if p.strip()]
    expected_by_base: dict[str, list[str]] = {}
    for ep in expected:
        expected_by_base.setdefault(os.path.basename(ep), []).append(ep)

    files: dict[str, str] = {}
    lines = cleaned.splitlines()
    cur_file: str | None = None
    buf: list[str] = []

    file_hdr_re = re.compile(
        r"^(?:#{1,4}\s*FILE\s*:?\s*(.+?)\s*|\*\*FILE\s*:\s*(.+?)\*\*\s*:?)$",
        re.IGNORECASE,
    )
    stop_hdr_re = re.compile(
        r"^(?:#{1,3}\s*(?:NOTES|NEXT|STATUS|SUMMARY|ANSWER|PLAN|TASKS|CODE)\s*|\*\*(?:NOTES|NEXT|STATUS|SUMMARY|ANSWER)\*\*\s*:?)$",
        re.IGNORECASE,
    )

    def _flush() -> None:
        nonlocal cur_file, buf
        if cur_file is not None:
            raw = "\n".join(buf).strip()
            body = _unwrap_fence(raw)
            if body or raw:
                files[cur_file] = body + ("\n" if body and not body.endswith("\n") else "")
        cur_file = None
        buf = []

    for line in lines:
        s = line.strip()
        mf = file_hdr_re.match(s)
        if mf:
            _flush()
            raw_path = normalize_rel_path(mf.group(1) or mf.group(2) or "")
            if expected:
                if raw_path in expected:
                    cur_file = raw_path
                else:
                    matches = expected_by_base.get(os.path.basename(raw_path), [])
                    cur_file = matches[0] if len(matches) == 1 else raw_path
            else:
                cur_file = raw_path
            continue
        if cur_file is not None and stop_hdr_re.match(s):
            _flush()
            continue
        if cur_file is not None:
            buf.append(line)

    _flush()

    # Single-file fallback: accept ### CODE or single fenced block
    if not files and len(expected) == 1:
        sec = parse_sections(cleaned)
        if "CODE" in sec and sec["CODE"].strip():
            body = _unwrap_fence(sec["CODE"])
            if body.strip():
                files[expected[0]] = body + ("\n" if not body.endswith("\n") else "")
        else:
            m = re.search(r"```[A-Za-z0-9_.+-]*\s*\n(.*?)```", cleaned, re.DOTALL)
            if m and m.group(1).strip():
                body = m.group(1)
                files[expected[0]] = body + ("\n" if not body.endswith("\n") else "")

    # Strictly filter to expected output_files when specified
    if expected:
        allowed = set(expected)
        files = {k: v for k, v in files.items() if k in allowed}

    return files


def validate_target_path(workdir: str, rel_path: str) -> Path:
    norm = normalize_rel_path(rel_path)
    if not norm or norm.startswith("/") or ".." in Path(norm).parts:
        raise ValueError(f"Unsafe output file path: {rel_path}")
    if ".git" in Path(norm).parts:
        raise ValueError(f"Refusing to write inside .git: {rel_path}")
    wd_real = os.path.realpath(workdir)
    target = os.path.realpath(os.path.join(wd_real, norm))
    if os.path.commonpath([wd_real, target]) != wd_real:
        raise ValueError(f"Output path escapes workdir: {rel_path}")
    return Path(target)


# ---------------------------------------------------------------------------
# Context packing & Verification
# ---------------------------------------------------------------------------

def pack_context_files(
    workdir: str,
    context_files: list[str] | None,
    max_total_chars: int = 60000,
) -> str:
    if not context_files:
        return ""
    blocks: list[str] = []
    used = 0
    for spec in context_files:
        spec = spec.strip()
        if not spec:
            continue
        line_start: int | None = None
        line_end: int | None = None
        path_part = spec
        m = re.match(r"^(.*):(\d+)-(\d+)$", spec)
        if m and not os.path.exists(spec):
            path_part = m.group(1)
            line_start, line_end = int(m.group(2)), int(m.group(3))

        p = Path(path_part)
        if not p.is_absolute():
            p = Path(workdir) / p
        if not p.exists() or not p.is_file():
            blocks.append(f"--- CONTEXT FILE (missing): {spec} ---")
            continue

        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            blocks.append(f"--- CONTEXT FILE (read error: {e}): {spec} ---")
            continue

        if line_start is not None and line_end is not None:
            lines = text.splitlines()
            slice_lines = lines[max(0, line_start - 1):line_end]
            text = "\n".join(slice_lines)

        rem = max_total_chars - used
        if rem <= 256:
            blocks.append(f"--- CONTEXT FILE (omitted due to char budget): {spec} ---")
            continue
        if len(text) > rem:
            text = text[: rem - 80] + "\n...[truncated to fit context budget]..."
        used += len(text)
        blocks.append(f"--- CONTEXT FILE: {spec} ---\n{text}")

    return "\n\n".join(blocks)


def truncate_verify_output(text: str, max_chars: int = 4000) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    head = max_chars // 3
    tail = max_chars - head - 48
    return s[:head] + f"\n\n...[{len(s) - head - tail} chars omitted]...\n\n" + s[-tail:]


def run_verify_cmd(
    workdir: str,
    verify_cmd: str,
    timeout_s: int = 120,
    cancel_event: threading.Event | None = None,
    *,
    max_mem_mb: int | None = None,
    host_workdir: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cancel_event is not None and cancel_event.is_set():
        return {"ran": False, "passed": False, "returncode": -1, "elapsed_s": 0.0, "output": "VERIFY CANCELLED"}
    eff_cmd = verify_cmd
    if host_workdir:
        from .worker_agent import _rewrite_isolated_env_and_cmd
        eff_cmd, env = _rewrite_isolated_env_and_cmd(
            verify_cmd,
            host_workdir=host_workdir,
            isolated_root=workdir,
            env=env,
            logical_workdir=Path(os.path.abspath(host_workdir)),
        )
    eff_timeout = max(1, int(timeout_s or 120))
    sbx_root = workdir if "gvs5h_sbx_" in str(workdir) else None
    try:
        res = run_guarded_command(
            eff_cmd or verify_cmd,
            cwd=workdir,
            shell=True,
            env=env,
            timeout_s=eff_timeout,
            max_mem_mb=max_mem_mb,
            cancel_event=cancel_event,
            sandbox_root=sbx_root,
        )
        stdout = res["stdout"]
        stderr = res["stderr"]
        elapsed = res["elapsed_s"]
        if res["cancelled"]:
            return {
                "ran": True,
                "passed": False,
                "returncode": -1,
                "elapsed_s": elapsed,
                "output": "VERIFY CANCELLED",
            }
        if res["oom_killed"]:
            return {
                "ran": True,
                "passed": False,
                "returncode": -1,
                "elapsed_s": elapsed,
                "oom_killed": True,
                "peak_mem_mb": res["peak_mem_mb"],
                "output": (
                    f"VERIFY KILLED: memory footprint {res['peak_mem_mb']:.0f} MB "
                    f"exceeded limit {res['memory_limit_mb']} MB\n"
                    + truncate_verify_output((stdout or "") + "\n" + (stderr or ""), 3500)
                ).strip(),
            }
        if res["timed_out"]:
            return {
                "ran": True,
                "passed": False,
                "returncode": -1,
                "elapsed_s": elapsed,
                "timed_out": True,
                "output": f"VERIFY TIMED OUT after {eff_timeout}s\n" + truncate_verify_output((stdout or "") + "\n" + (stderr or ""), 3500),
            }
        combined = ""
        if stdout:
            combined += stdout
        if stderr:
            if combined and not combined.endswith("\n"):
                combined += "\n"
            combined += stderr
        return {
            "ran": True,
            "passed": res["returncode"] == 0,
            "returncode": res["returncode"],
            "elapsed_s": elapsed,
            "output": truncate_verify_output(combined, 4000),
        }
    except Exception as e:
        return {
            "ran": True,
            "passed": False,
            "returncode": -1,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "output": f"VERIFY ERROR: {e}",
        }


def _link_cancel_event(parent: threading.Event | None) -> tuple[threading.Event, Callable[[], None]]:
    """Create a child Event that mirrors parent cancellation and can also be triggered locally (e.g. race winner)."""
    local = threading.Event()
    if parent is None:
        return local, (lambda: None)
    if parent.is_set():
        local.set()
        return local, (lambda: None)
    stop = threading.Event()

    def _bridge() -> None:
        while not stop.is_set() and not local.is_set():
            if parent.wait(0.1):
                local.set()
                return

    threading.Thread(target=_bridge, daemon=True).start()
    return local, stop.set


# ---------------------------------------------------------------------------
# Workspace ledger helpers
# ---------------------------------------------------------------------------

class LedgerWorkspace:
    def __init__(
        self,
        artifact_dir: Path,
        task_id: str,
        cancel_event: threading.Event | None = None,
        tooling_guidance: str = "",
        tool_mode: str | None = None,
        work_type: str | None = None,
        tooling_domain: str | None = None,
    ) -> None:
        self.dir = artifact_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.task_id = task_id
        self.cancel_event = cancel_event
        self.tooling_guidance = (tooling_guidance or "").strip()
        self.tool_mode = (tool_mode or "").strip().lower() or None
        self.work_type = (work_type or "").strip().lower() or None
        self.tooling_domain = (tooling_domain or "").strip().lower() or None
        self.lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.parse_fallbacks: list[str] = []

    def tooling_suffix(self) -> str:
        return f"\n\n{self.tooling_guidance}" if self.tooling_guidance else ""

    def is_cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def read(self, name: str) -> str:
        p = self.dir / name
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def write(self, name: str, content: str) -> None:
        (self.dir / name).write_text(content, encoding="utf-8")

    def append(self, name: str, content: str) -> None:
        with self.lock:
            with open(self.dir / name, "a", encoding="utf-8") as f:
                f.write(content)

    def record_call(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self.calls.append(rec)
            with open(self.dir / "transcript.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def note_fallback(self, role: str) -> None:
        with self.lock:
            self.parse_fallbacks.append(role)

    def save_candidate(self, files: dict[str, str], subdir: str = "best_candidate") -> None:
        base = self.dir / subdir
        if base.exists():
            shutil.rmtree(base)
        for rel, content in files.items():
            dest = base / normalize_rel_path(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")


def _resolve_route(role: str, role_routes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    base_role = role.split(":", 1)[0]
    merged: dict[str, Any] = {}
    if isinstance(role_routes.get("default"), dict):
        merged.update(role_routes["default"])
    if isinstance(role_routes.get(base_role), dict):
        merged.update(role_routes[base_role])
    if isinstance(role_routes.get(role), dict):
        merged.update(role_routes[role])
    return merged


def _ws_chat(
    ws: LedgerWorkspace,
    role: str,
    messages: list[dict[str, Any]],
    role_routes: dict[str, dict[str, Any]],
    *,
    temperature: float = 0.2,
    session_suffix: str | None = None,
    meta: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    eff_cancel = cancel_event if cancel_event is not None else ws.cancel_event
    if eff_cancel is not None and eff_cancel.is_set():
        if meta is not None:
            meta["cancelled"] = True
            meta["finish_reason"] = "cancelled"
        return ""
    route = _resolve_route(role, role_routes)
    model = route["model"]
    session_id = f"gvs5h-{ws.task_id}" + (f"-{session_suffix}" if session_suffix else "")
    flow_id = f"{session_id}:{role}"
    headers = {
        "x-session-id": session_id,
        "x-llm-flow-id": flow_id,
        "X-GVS5H-Run-Id": getattr(ws, "run_lease_id", ws.task_id),
    }

    eff_messages = list(messages)
    eff_live_ctx = _live_ctx_for_model(model, getattr(ws, "cluster", None))
    if eff_live_ctx and eff_live_ctx > 0 and eff_messages:
        from .worker_agent import _trim_worker_history
        if eff_messages[0].get("role") == "system" and len(eff_messages) > 1:
            eff_messages = [eff_messages[0]] + _trim_worker_history(
                model,
                eff_messages[0],
                eff_messages[1:],
                tool_specs=[],
                thinking_budget=route.get("reasoning_budget_tokens"),
                live_ctx=eff_live_ctx,
            )

    m = meta if meta is not None else {}
    call_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "reasoning_effort": route.get("reasoning_effort"),
        "reasoning_budget_tokens": route.get("reasoning_budget_tokens"),
        "max_tokens": route.get("max_tokens"),
        "response_format": route.get("response_format"),
        "headers": headers,
        "meta": m,
    }
    if eff_cancel is not None:
        call_kwargs["cancel_event"] = eff_cancel
    resp = gateway_chat(model, eff_messages, **call_kwargs)
    ws.record_call({
        "t": round(time.time(), 3),
        "role": role,
        "model": model,
        "served_model": m.get("served_model") or m.get("model") or model,
        "served_profile": m.get("served_profile") or "",
        "served_model_mismatch": bool(m.get("served_model_mismatch", False)),
        "session_id": session_id,
        "reasoning_effort": route.get("reasoning_effort"),
        "reasoning_budget_tokens": route.get("reasoning_budget_tokens"),
        "finish_reason": m.get("finish_reason"),
        "prompt_tokens": m.get("prompt_tokens"),
        "completion_tokens": m.get("completion_tokens"),
        "ttft_s": m.get("ttft_s"),
        "elapsed_s": m.get("elapsed_s"),
        "decode_tps": m.get("decode_tps"),
        "attempts": m.get("attempts"),
        "infra_exhausted": m.get("infra_exhausted", False),
    })
    return resp


def _cutoff_summarize(
    ws: LedgerWorkspace,
    role_routes: dict[str, dict[str, Any]],
    task_desc: str,
    raw_reply: str,
    reasoning_hint: str = "",
) -> str:
    snippet = (raw_reply or reasoning_hint or "")[-7000:]
    if not snippet.strip():
        return "Worker hit output token limit with no usable text."
    try:
        summary = _ws_chat(
            ws,
            "cutoff_summary",
            [
                {
                    "role": "system",
                    "content": (
                        "A worker was cut off by the output token limit. In 3-5 crisp sentences, "
                        "summarize what it tried, any useful findings or equations, and where it got stuck. "
                        "No code blocks."
                    ),
                },
                {
                    "role": "user",
                    "content": f"TASK: {task_desc}\n\nTRUNCATED OUTPUT TAIL:\n{snippet}",
                },
            ],
            role_routes,
            temperature=0.2,
            session_suffix="cutoff",
        )
        cleaned = strip_think(summary).strip()
        return cleaned[:1500] if cleaned else snippet[-800:]
    except Exception:
        return "Cutoff tail: " + snippet[-800:]


# ---------------------------------------------------------------------------
# File staging & candidate application
# ---------------------------------------------------------------------------

def _snapshot_originals(workdir: str, output_files: list[str]) -> dict[str, str | None]:
    snap: dict[str, str | None] = {}
    for rel in output_files:
        p = validate_target_path(workdir, rel)
        snap[normalize_rel_path(rel)] = p.read_text(encoding="utf-8") if p.exists() else None
    return snap


def _write_files_to_workdir(workdir: str, files: dict[str, str]) -> list[str]:
    written: list[str] = []
    for rel, content in files.items():
        p = validate_target_path(workdir, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        written.append(normalize_rel_path(rel))
    return written


def _file_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _restore_originals(
    workdir: str,
    originals: dict[str, str | None],
    *,
    originals_digest: dict[str, str | None] | None = None,
    solver_written_digests: dict[str, set[str]] | None = None,
) -> None:
    for rel, content in originals.items():
        p = validate_target_path(workdir, rel)
        if originals_digest is not None:
            orig_d = _lookup_baseline_digest(originals_digest, workdir, rel)
            if _path_digest_matches(workdir, rel, orig_d):
                continue
            cur_d = _file_sha256(p)
            written_ds = (solver_written_digests or {}).get(rel) or set()
            # Never clobber concurrent external edits OR deliberate user deletions (cur_d is None)!
            if cur_d not in written_ds:
                continue
        if content is None:
            if p.exists():
                p.unlink()
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Prompt builders for multi-file / verified solving
# ---------------------------------------------------------------------------

def _output_contract(output_files: list[str] | None) -> str:
    if not output_files:
        return (
            "Respond with:\n"
            "### ANSWER\n<complete final answer>\n"
            "### NOTES\n<brief verification notes>\n"
            "### STATUS\nsolved | progress | blocked"
        )
    file_list = "\n".join(f"- {normalize_rel_path(p)}" for p in output_files)
    file_blocks = "\n".join(
        f"### FILE: {normalize_rel_path(p)}\n```\n<full file contents>\n```"
        for p in output_files
    )
    return (
        f"You must produce the complete contents for these exact file(s):\n{file_list}\n\n"
        f"Use this exact response format (write EVERY listed file in full, never diffs or placeholders):\n"
        f"{file_blocks}\n"
        f"### NOTES\n<concise findings, bugs fixed, edge cases checked>\n"
        f"### NEXT\n<optional bullet list of follow-ups if not yet verified>\n"
        f"### STATUS\nsolved | progress | blocked"
    )


def _format_rule(first: str, *rest: str) -> str:
    others = "".join(f", then '### {r}'" for r in rest)
    return (
        f"\n\nMANDATORY FORMAT: your reply is parsed by a program. "
        f"Start with '### {first}'{others}. Write nothing outside these sections."
    )


def _ledger_prompt(
    ws: LedgerWorkspace,
    full_problem: str,
    current_files: dict[str, str],
    last_verify: dict[str, Any] | None,
    *,
    inline_file_cap: int = 24000,
) -> str:
    parts = [f"PROBLEM & CONTEXT:\n{full_problem}"]
    plan = ws.read("plan.md").strip()
    if plan:
        parts.append(f"PLAN:\n{plan[:MAX_PLAN_CHARS]}")
    notes = ws.read("notes.md").strip()
    if notes:
        parts.append(f"ACCUMULATED NOTES (from previous fresh-context workers):\n{notes[-MAX_NOTES_CHARS:]}")
    tasks_raw = ws.read("tasks.json").strip()
    if tasks_raw:
        parts.append(f"TASKS:\n{tasks_raw}")
    if current_files:
        file_snips = []
        cap = max(1000, int(inline_file_cap))
        for rel, body in current_files.items():
            snip = (
                body
                if len(body) <= cap
                else body[:cap] + "\n...[truncated in ledger — full file is seeded on disk in your sandbox; read/edit it directly]..."
            )
            file_snips.append(f"=== CURRENT CANDIDATE FILE: {rel} ===\n{snip}")
        parts.append("\n\n".join(file_snips))
    if last_verify and last_verify.get("ran"):
        status = "PASSED (exit 0)" if last_verify.get("passed") else f"FAILED (exit {last_verify.get('returncode')})"
        parts.append(f"LATEST LOCAL VERIFY OUTPUT ({status}):\n{last_verify.get('output', '')}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Core solving loops
# ---------------------------------------------------------------------------

def _workspace_is_small(workdir: str, max_files: int = 500, max_bytes: int = 50 * 1024 * 1024) -> bool:
    skip_names = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache", ".pytest_cache"}
    n_files = 0
    total_bytes = 0
    try:
        for dirpath, dirnames, filenames in os.walk(workdir, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in skip_names]
            for fn in filenames:
                n_files += 1
                if n_files > max_files:
                    return False
                fp = Path(dirpath) / fn
                if fp.is_symlink():
                    continue
                try:
                    total_bytes += fp.stat().st_size
                except OSError:
                    pass
                if total_bytes > max_bytes:
                    return False
    except OSError:
        return False
    return True


def _evaluate_candidate(
    workdir: str,
    files: dict[str, str],
    verify_cmd: str | None,
    timeout_s: int,
    expected_files: list[str],
    lock: threading.Lock | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        return {"ran": False, "passed": False, "returncode": -1, "elapsed_s": 0.0, "output": "CANCELLED"}
    if expected_files:
        missing = [normalize_rel_path(p) for p in expected_files if normalize_rel_path(p) not in files]
        if missing:
            return {
                "ran": True,
                "passed": False,
                "returncode": 2,
                "elapsed_s": 0.0,
                "output": f"Candidate omitted required output_files: {', '.join(missing)}",
            }
    if not verify_cmd:
        return {"ran": False, "passed": bool(files), "returncode": 0, "elapsed_s": 0.0, "output": ""}

    # Stage ONLY publishable files privately in an isolated snapshot at EVERY workspace size (Astra #2:
    # >500-file projects must NEVER be mutated during verification!).
    pub_files = (
        {normalize_rel_path(p): files[normalize_rel_path(p)] for p in expected_files if normalize_rel_path(p) in files}
        if expected_files
        else dict(files)
    )
    with tempfile.TemporaryDirectory(prefix="gvs5h_eval_") as td:
        _materialize_isolated_snapshot(workdir, pub_files, td)
        return run_verify_cmd(td, verify_cmd, timeout_s=timeout_s, cancel_event=cancel_event, host_workdir=workdir)


def _run_single_retry(
    ws: LedgerWorkspace,
    full_problem: str,
    workdir: str,
    output_files: list[str],
    verify_cmd: str | None,
    route: dict[str, Any],
    cutoff_route: dict[str, Any],
    *,
    max_iters: int = 3,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
    worker_max_rounds: int | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None]:
    role_routes = {"single": route, "default": route, "cutoff_summary": cutoff_route}
    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = None

    for it in range(1, max(1, max_iters) + 1):
        if ws.is_cancelled():
            return False, best_files, final_text, last_verify

        _emit_progress(
            on_progress,
            f"[{ws.task_id}] single attempt {it}/{max(1, max_iters)} on {route['model']} (effort={route.get('reasoning_effort') or 'default'})",
        )
        user_msg = full_problem
        if it > 1 and last_verify is not None:
            user_msg = _ledger_prompt(ws, full_problem, best_files, last_verify) + (
                "\n\nFix the failure shown in LATEST LOCAL VERIFY OUTPUT from a clean perspective. "
                "Do not repeat the same bug."
            )

        if _worker_tools_enabled(ws, model=route.get("model")):
            tr = _execute_tool_worker_attempt(
                ws,
                role=f"single:{it}",
                model=route["model"],
                route=route,
                workdir=workdir,
                output_files=output_files,
                verify_cmd=verify_cmd,
                system_intro="You are an expert systems and software engineer solving a precise task.",
                user_prompt=user_msg,
                temperature=0.2,
                session_suffix=f"s{it}",
                timeout_s=timeout_s,
                max_rounds=worker_max_rounds,
                cancel_event=ws.cancel_event,
                on_progress=on_progress,
                seed_files=(best_files if (it > 1 and best_files) else None),
            )
            if ws.is_cancelled() or tr.get("cancelled"):
                return False, best_files, final_text, last_verify

            if tr["files"]:
                best_files = tr["files"]
                ws.save_candidate(tr["files"])
            if tr["notes"]:
                ws.append("notes.md", f"\n## single:{it}\n{tr['notes']}\n")
            last_verify = tr["verify"]
            if last_verify and last_verify.get("ran"):
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] single attempt {it} verify {'PASSED' if last_verify.get('passed') else 'FAILED'} "
                    f"(rc={last_verify.get('returncode')}, {last_verify.get('elapsed_s', 0)}s, tools={tr.get('tool_calls_ran', 0)})",
                )
            if last_verify and last_verify.get("passed"):
                final_text = tr["answer"] or tr["notes"] or "Passed verification."
                return True, best_files, final_text, last_verify
            if not verify_cmd and (best_files or tr["answer"].strip()):
                return True, best_files, tr["answer"], last_verify
            continue

        sys_msg = (
            "You are an expert systems and software engineer solving a precise task. "
            "Produce complete, bug-free outputs that pass every verification check."
            + ws.tooling_suffix()
            + "\n\n"
            + _output_contract(output_files)
        )

        meta: dict[str, Any] = {}
        reply = _ws_chat(
            ws,
            f"single:{it}",
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            role_routes,
            temperature=0.2,
            session_suffix=f"s{it}",
            meta=meta,
        )
        if ws.is_cancelled() or meta.get("cancelled"):
            return False, best_files, final_text, last_verify

        if meta.get("finish_reason") == "length" and not parse_file_blocks(reply, output_files):
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] single attempt {it} ran out of context -> cutoff summary via {cutoff_route['model']}",
            )
            summary = _cutoff_summarize(ws, role_routes, "single attempt", reply)
            ws.append("notes.md", f"\n## single:{it} (cutoff)\n{summary}\n")
            last_verify = {
                "ran": True, "passed": False, "returncode": 1,
                "output": f"Model ran out of context: {summary}",
            }
            continue

        if output_files:
            cand = parse_file_blocks(reply, output_files)
            if cand:
                best_files = cand
                ws.save_candidate(cand)
            sec = parse_sections(reply)
            if sec.get("NOTES"):
                ws.append("notes.md", f"\n## single:{it}\n{sec['NOTES'][:3000]}\n")
            last_verify = _evaluate_candidate(workdir, cand, verify_cmd, timeout_s, output_files, lock=verify_lock)
            if last_verify.get("ran"):
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] single attempt {it} verify {'PASSED' if last_verify.get('passed') else 'FAILED'} "
                    f"(rc={last_verify.get('returncode')}, {last_verify.get('elapsed_s', 0)}s)",
                )
            if last_verify.get("passed"):
                final_text = sec.get("NOTES") or "Passed verification."
                return True, cand, final_text, last_verify
            if not verify_cmd and cand:
                return True, cand, sec.get("NOTES") or "", last_verify
        else:
            sec = parse_sections(reply)
            final_text = sec.get("ANSWER") or strip_think(reply)
            if not verify_cmd:
                return bool(final_text.strip()), {}, final_text, None
            last_verify = _evaluate_candidate(
                workdir, {}, verify_cmd, timeout_s, [], verify_lock, cancel_event=ws.cancel_event
            )
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] single attempt {it} verify {'PASSED' if last_verify.get('passed') else 'FAILED'} "
                f"(rc={last_verify.get('returncode')}, {last_verify.get('elapsed_s', 0)}s)",
            )
            if last_verify.get("passed"):
                return True, {}, final_text, last_verify

    return False, best_files, final_text, last_verify



def _is_model_available(model: str | None, cluster: dict[str, Any] | None) -> bool:
    if not cluster or not model:
        return True
    cat = get_catalog()
    node = cat.node_of(model)
    if node in ("rtx4090", "rtx3080", "m5_pro", "ps5"):
        if not bool((cluster.get(node) or {}).get("available", True)):
            return False
        if node in ("rtx4090", "rtx3080", "m5_pro") and _node_lease_blocks_model(cluster, node, model):
            return False
        if node == "rtx3080" and _is_3080_unknown_or_busy_legacy(cluster):
            return False
        return True
    # Unknown model IDs are not fabricated as available when cluster state is known
    return bool(cat.get(model))


def _pick_live_model(
    preferred: str,
    cluster: dict[str, Any] | None,
    candidates: list[str] | None = None,
) -> str:
    if _is_model_available(preferred, cluster):
        return preferred
    cat = get_catalog()
    # Opus R17 B2: A leased 4090 frontier lead is only busy temporarily; LeaseKeeper waits for it, so never downgrade!
    if (
        cat.node_of(preferred) == "rtx4090"
        and cat.is_preserve_warm(preferred)
        and bool(((cluster or {}).get("rtx4090") or {}).get("available", True))
    ):
        return preferred
    defaults = [
        cat.default_model_for_node("m5_pro"),
        cat.default_model_for_node("rtx3080"),
        cat.default_model_for_node("rtx4090"),
    ]
    r4_blocked = _is_4090_blocked_for_auto(cluster) if cluster else False
    for m in list(candidates or []) + [d for d in defaults if d]:
        if not m or not _is_model_available(m, cluster):
            continue
        if r4_blocked and cat.node_of(m) == "rtx4090" and not cat.is_overnight_only(m):
            continue
        return m
    return preferred


def _filter_pool_for_prompt(
    models: list[str],
    prompt_text: str,
    mac_info: dict[str, Any],
    fallback_model: str,
    cluster: dict[str, Any] | None = None,
    *,
    allow_empty: bool = False,
    min_headroom_tokens: int = 2048,
) -> list[str]:
    """Filter candidate models by live node availability and catalog context capacity."""
    out: list[str] = []
    skip_m5 = bool(mac_info.get("m5_skipped_fallback_to_4090"))
    cat = get_catalog()
    cfg = load_config()
    est_toks = max(1, len(prompt_text) // 3)
    for m in models:
        if is_m5_model(m) and skip_m5:
            continue
        if cluster is not None and not _is_model_available(m, cluster):
            continue
        ctx = _effective_model_ctx(m, cluster, cfg, cat)
        # Leave comfortable room for reasoning + tool outputs (~42% reserve or min_headroom_tokens)
        safe_prompt_toks = max(1024, min(int(ctx * 0.58), ctx - min_headroom_tokens))
        if est_toks > safe_prompt_toks:
            continue
        out.append(m)
    out, _ = _cap_m5_lanes(out, mac_info)
    if out or allow_empty:
        return out
    return [_pick_live_model(fallback_model, cluster)]


def _cap_m5_lanes(pool: list[str], mac_info: dict[str, Any]) -> tuple[list[str], int | None]:
    """Keep at most the safe number of M5 entries in a pool.

    The limit is Splash's live safe lane width when known, else the `m5_max_lanes` preset value.
    A second request on the M5 only waits for a memory claim, so extra entries add no speed.
    Returns the pool and the lane limit when entries were dropped, else None.
    """
    lanes = mac_info.get("splash_safe_lanes")
    if not (isinstance(lanes, int) and lanes >= 1):
        lanes = max(1, int(load_config().get("m5_max_lanes", 1)))
    kept: list[str] = []
    m5_seen = 0
    for m in pool:
        if is_m5_model(m):
            if m5_seen >= lanes:
                continue
            m5_seen += 1
        kept.append(m)
    if len(kept) == len(pool) or not kept:
        return pool, None
    return kept, lanes


def _summarize_pool(models: list[str]) -> str:
    counts: dict[str, int] = {}
    for m in models:
        counts[m] = counts.get(m, 0) + 1
    return ", ".join(f"{m} x{n}" if n > 1 else m for m, n in counts.items())


def _run_fast_race(
    ws: LedgerWorkspace,
    full_problem: str,
    workdir: str,
    output_files: list[str],
    verify_cmd: str | None,
    fast_pool: list[str],
    fast_effort: str,
    cutoff_route: dict[str, Any],
    *,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
    efforts: list[str] | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None]:
    """Race multiple fast models in parallel (e.g. 2x M5 Pro + 2x 3080); first passing verify wins.

    ``efforts`` optionally sets a per-branch effort (aligned with ``fast_pool``); missing entries use ``fast_effort``.
    When every branch fails, the lowest-numbered branch with files is kept, so put the preferred model first.
    """
    sys_msg = (
        "You are a senior software engineer solving a focused task in one clean pass."
        + ws.tooling_suffix()
        + "\n\n"
        + _output_contract(output_files)
    )
    n_branches = len(fast_pool)
    branch_efforts = [(efforts[i] if efforts and i < len(efforts) and efforts[i] else fast_effort) for i in range(n_branches)]
    effort_note = (
        f"effort={fast_effort}"
        if all(e == fast_effort for e in branch_efforts)
        else "efforts=" + ", ".join(f"{m}:{e}" for m, e in zip(fast_pool, branch_efforts))
    )
    _emit_progress(
        on_progress,
        f"[{ws.task_id}] fast-race ({n_branches} parallel): {_summarize_pool(fast_pool)} ({effort_note})",
    )

    race_cancel, stop_link = _link_cancel_event(ws.cancel_event)

    def _run_one_fast(branch_idx: int, model_name: str) -> dict[str, Any]:
        if race_cancel.is_set():
            return {"branch": branch_idx, "model": model_name, "files": {}, "answer": "", "notes": "", "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}}
        route = build_role_route(model_name, branch_efforts[branch_idx - 1], "single")
        routes = {"single": route, "cutoff_summary": cutoff_route}
        temp = round(0.2 + 0.1 * ((branch_idx - 1) % 4), 2)
        extra = (
            ""
            if branch_idx == 1
            else "\n\nNOTE: Provide an independent, clean implementation from scratch and double-check all edge cases."
        )
        if _worker_tools_enabled(ws, model=model_name):
            tr = _execute_tool_worker_attempt(
                ws,
                role=f"single:fast{branch_idx}",
                model=model_name,
                route=route,
                workdir=workdir,
                output_files=output_files,
                verify_cmd=verify_cmd,
                system_intro="You are a senior software engineer solving a focused task cleanly.",
                user_prompt=f"PROBLEM & CONTEXT:\n{full_problem}{extra}",
                temperature=temp,
                session_suffix=f"fast{branch_idx}",
                timeout_s=timeout_s,
                cancel_event=race_cancel,
                on_progress=on_progress,
            )
            return {
                "branch": branch_idx,
                "model": model_name,
                "served_model": tr.get("served_model") or model_name,
                "served_model_mismatch": bool(tr.get("served_model_mismatch", False)),
                "decode_tps": tr.get("decode_tps"),
                "files": tr["files"],
                "answer": tr["answer"],
                "notes": tr["notes"],
                "verify": tr["verify"],
            }

        meta: dict[str, Any] = {}
        reply = _ws_chat(
            ws,
            f"single:fast{branch_idx}",
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"PROBLEM & CONTEXT:\n{full_problem}{extra}"},
            ],
            routes,
            temperature=temp,
            session_suffix=f"fast{branch_idx}",
            meta=meta,
            cancel_event=race_cancel,
        )
        if race_cancel.is_set() or meta.get("cancelled"):
            return {"branch": branch_idx, "model": model_name, "files": {}, "answer": "", "notes": "", "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}}
        sec = parse_sections(reply)
        cand = parse_file_blocks(reply, output_files) if output_files else {}
        if meta.get("finish_reason") == "length" and not cand and output_files:
            cut = _cutoff_summarize(ws, routes, "fast-race", reply)
            return {
                "branch": branch_idx,
                "model": model_name,
                "files": {},
                "answer": "",
                "notes": cut,
                "verify": {"ran": True, "passed": False, "returncode": 1, "output": f"Cutoff: {cut}"},
            }
        ver = (
            _evaluate_candidate(workdir, cand, verify_cmd, timeout_s, output_files, lock=verify_lock, cancel_event=race_cancel)
            if output_files
            else (
                _evaluate_candidate(workdir, {}, verify_cmd, timeout_s, [], lock=verify_lock, cancel_event=race_cancel)
                if verify_cmd
                else {"ran": False, "passed": True, "output": ""}
            )
        )
        return {
            "branch": branch_idx,
            "model": model_name,
            "served_model": meta.get("served_model") or model_name,
            "served_model_mismatch": bool(meta.get("served_model_mismatch", False)),
            "decode_tps": meta.get("decode_tps"),
            "files": cand,
            "answer": sec.get("ANSWER") or (strip_think(reply) if not output_files else ""),
            "notes": (sec.get("NOTES") or "")[:2000],
            "verify": ver,
        }

    results: list[dict[str, Any]] = []
    pool = ThreadPoolExecutor(max_workers=n_branches)
    try:
        pending = {pool.submit(_run_one_fast, i + 1, m) for i, m in enumerate(fast_pool)}
        while pending:
            if ws.is_cancelled():
                race_cancel.set()
                pool.shutdown(wait=False, cancel_futures=True)
                return False, {}, "", {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}
            done_futs, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for f in done_futs:
                r = f.result()
                results.append(r)
                if r["verify"].get("passed") and (r["files"] or not output_files):
                    race_cancel.set()
                    ws.winner_meta = {
                        "model": r["model"],
                        "served_model": r.get("served_model") or r["model"],
                        "served_model_mismatch": bool(r.get("served_model_mismatch", False)),
                        "decode_tps": r.get("decode_tps"),
                    }
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] fast-race PASSED on {r['model']} (branch {r['branch']}/{n_branches}, "
                        f"{r['verify'].get('elapsed_s', 0)}s)",
                    )
                    if r["files"]:
                        ws.save_candidate(r["files"])
                    if r["notes"]:
                        ws.append("notes.md", f"\n## fast-race ({r['model']} PASSED)\n{r['notes']}\n")
                    pool.shutdown(wait=False, cancel_futures=True)
                    return True, r["files"], r["answer"] or r["notes"] or "Passed verification.", r["verify"]
    finally:
        race_cancel.set()
        stop_link()
        pool.shutdown(wait=False, cancel_futures=True)

    if ws.is_cancelled() or not results:
        return False, {}, "", {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}

    results.sort(key=lambda x: x["branch"])
    chosen = next((r for r in results if r["files"]), results[0])
    if chosen["files"]:
        ws.save_candidate(chosen["files"])
    for r in results:
        ver_out = (r["verify"].get("output") or "")[:1200]
        ws.append("notes.md", f"\n## fast-race branch {r['branch']} ({r['model']})\n{r['notes'] or '(no notes)'}\nVERIFY: {ver_out}\n")
    _emit_progress(
        on_progress,
        f"[{ws.task_id}] fast-race finished 0/{n_branches} passed (best rc={chosen['verify'].get('returncode')})",
    )
    return False, chosen["files"], chosen["answer"], chosen["verify"]


def _run_parallel_race(
    ws: LedgerWorkspace,
    full_problem: str,
    workdir: str,
    output_files: list[str],
    verify_cmd: str,
    race_pool: list[str],
    *,
    fast_pool: list[str] | None = None,
    gate_tier: str | None = None,
    effort: str = "medium",
    cutoff_route: dict[str, Any],
    max_iters: int = 5,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
    worker_max_rounds: int | None = None,
    shared_required_repros: dict[str, str] | None = None,
    shared_unresolved_evidence: list[str] | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None]:
    """Managerless parallel race with guided + blind fresh-perspective retries (zero manager tax)."""
    sys_msg = (
        "You are a senior software engineer solving a verified task directly from scratch. "
        "Produce clean, complete, working code."
        + ws.tooling_suffix()
        + "\n\n"
        + _output_contract(output_files)
    )
    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = None

    for it in range(1, max(1, max_iters) + 1):
        if ws.is_cancelled():
            return False, best_files, final_text, last_verify

        round_models = (
            list(fast_pool)
            if (it == 1 and gate_tier == "fast_single" and fast_pool and len(fast_pool) >= 1)
            else list(race_pool)
        )
        n_branches = len(round_models)
        _emit_progress(
            on_progress,
            f"[{ws.task_id}] race round {it}/{max(1, max_iters)} ({n_branches} parallel, managerless): {_summarize_pool(round_models)}",
        )
        race_cancel, stop_link = _link_cancel_event(ws.cancel_event)

        def _run_branch(branch_idx: int, model_name: str, blind: bool) -> dict[str, Any]:
            if race_cancel.is_set():
                return {"branch": branch_idx, "model": model_name, "files": {}, "answer": "", "notes": "", "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}}
            route = build_role_route(model_name, effort, "single")
            routes = {"single": route, "default": route, "cutoff_summary": cutoff_route}
            temp = round(0.2 + 0.08 * ((branch_idx - 1) % 5), 2)
            if it == 1 or blind:
                user_msg = f"PROBLEM & CONTEXT:\n{full_problem}"
                if it > 1 and last_verify and last_verify.get("ran") and not last_verify.get("passed"):
                    user_msg += (
                        "\n\nINDEPENDENT FRESH APPROACH: solve from scratch without copying prior code. "
                        f"Avoid this verification failure:\n{(last_verify.get('output') or '')[:2000]}"
                    )
                elif branch_idx > 1:
                    user_msg += "\n\nProvide an independent, clean implementation from scratch and check edge cases."
            else:
                user_msg = (
                    _ledger_prompt(ws, full_problem, best_files, last_verify)
                    + "\n\nFix every remaining verification failure and return the complete updated file(s)."
                )
            if _worker_tools_enabled(ws, model=model_name):
                tr = _execute_tool_worker_attempt(
                    ws,
                    role=f"race:{it}.{branch_idx}",
                    model=model_name,
                    route=route,
                    workdir=workdir,
                    output_files=output_files,
                    verify_cmd=verify_cmd,
                    system_intro="You are a senior software engineer solving a verified task directly.",
                    user_prompt=user_msg,
                    temperature=temp,
                    session_suffix=f"r{it}b{branch_idx}",
                    timeout_s=timeout_s,
                    max_rounds=worker_max_rounds,
                    cancel_event=race_cancel,
                    on_progress=on_progress,
                    seed_files=(best_files if (it > 1 and not blind and best_files) else None),
                )
                return {
                    "branch": branch_idx,
                    "model": model_name,
                    "served_model": tr.get("served_model") or model_name,
                    "served_model_mismatch": bool(tr.get("served_model_mismatch", False)),
                    "decode_tps": tr.get("decode_tps"),
                    "files": tr["files"],
                    "answer": tr["answer"],
                    "notes": tr["notes"],
                    "verify": tr["verify"],
                }
            meta: dict[str, Any] = {}
            reply = _ws_chat(
                ws,
                f"race:{it}.{branch_idx}",
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                routes,
                temperature=temp,
                session_suffix=f"r{it}b{branch_idx}",
                meta=meta,
                cancel_event=race_cancel,
            )
            if race_cancel.is_set() or meta.get("cancelled"):
                return {"branch": branch_idx, "model": model_name, "files": {}, "answer": "", "notes": "", "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}}
            sec = parse_sections(reply)
            cand = parse_file_blocks(reply, output_files) if output_files else {}
            if meta.get("finish_reason") == "length" and not cand and output_files:
                cut = _cutoff_summarize(ws, routes, f"race round {it}", reply)
                return {
                    "branch": branch_idx,
                    "model": model_name,
                    "files": {},
                    "answer": "",
                    "notes": cut,
                    "verify": {"ran": True, "passed": False, "returncode": 1, "output": f"Cutoff: {cut}"},
                }
            ver = (
                _evaluate_candidate(workdir, cand, verify_cmd, timeout_s, output_files, lock=verify_lock, cancel_event=race_cancel)
                if output_files
                else _evaluate_candidate(workdir, {}, verify_cmd, timeout_s, [], lock=verify_lock, cancel_event=race_cancel)
            )
            return {
                "branch": branch_idx,
                "model": model_name,
                "served_model": meta.get("served_model") or model_name,
                "served_model_mismatch": bool(meta.get("served_model_mismatch", False)),
                "decode_tps": meta.get("decode_tps"),
                "files": cand,
                "answer": sec.get("ANSWER") or (strip_think(reply) if not output_files else ""),
                "notes": (sec.get("NOTES") or "")[:2000],
                "verify": ver,
            }

        results: list[dict[str, Any]] = []
        pool = ThreadPoolExecutor(max_workers=n_branches)
        try:
            pending = {
                pool.submit(_run_branch, i + 1, m, blind=(it > 1 and i >= (n_branches // 2)))
                for i, m in enumerate(round_models)
            }
            while pending:
                if ws.is_cancelled():
                    race_cancel.set()
                    pool.shutdown(wait=False, cancel_futures=True)
                    return False, best_files, final_text, last_verify

                done_futs, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                for f in done_futs:
                    try:
                        r = f.result()
                    except Exception as exc:
                        _emit_progress(on_progress, f"[{ws.task_id}] race branch error (continuing): {str(exc)[:180]}")
                        continue
                    results.append(r)
                    if r["verify"].get("passed") and (r["files"] or not output_files):
                        race_cancel.set()
                        ws.winner_meta = {
                            "model": r["model"],
                            "served_model": r.get("served_model") or r["model"],
                            "served_model_mismatch": bool(r.get("served_model_mismatch", False)),
                            "decode_tps": r.get("decode_tps"),
                        }
                        _emit_progress(
                            on_progress,
                            f"[{ws.task_id}] race round {it} PASSED on {r['model']} (branch {r['branch']}/{n_branches}, "
                            f"{r['verify'].get('elapsed_s', 0)}s)",
                        )
                        if r["files"]:
                            best_files = r["files"]
                            ws.save_candidate(best_files)
                        if r["notes"]:
                            ws.append("notes.md", f"\n## race {it} ({r['model']} PASSED)\n{r['notes']}\n")
                        pool.shutdown(wait=False, cancel_futures=True)
                        return True, best_files, r["answer"] or r["notes"] or "Passed verification.", r["verify"]
        finally:
            race_cancel.set()
            stop_link()
            pool.shutdown(wait=False, cancel_futures=True)

        if ws.is_cancelled() or not results:
            return False, best_files, final_text, last_verify


        results.sort(key=lambda x: x["branch"])
        chosen = next((r for r in results if r["files"]), results[0])
        if chosen["files"]:
            best_files = chosen["files"]
            ws.save_candidate(best_files)
        if chosen["answer"]:
            final_text = chosen["answer"]
        last_verify = chosen["verify"]
        _emit_progress(
            on_progress,
            f"[{ws.task_id}] race round {it} 0/{n_branches} passed (best rc={last_verify.get('returncode')})",
        )
        for r in results[:3]:
            ver_out = (r["verify"].get("output") or "")[:1000]
            ws.append("notes.md", f"\n## race {it} branch {r['branch']} ({r['model']})\n{r['notes'] or '(no notes)'}\nVERIFY: {ver_out}\n")

    return False, best_files, final_text, last_verify



# ---------------------------------------------------------------------------
# SmolSwarm-style peer message-board strategy (_run_swarm_board)
# ---------------------------------------------------------------------------

SWARM_BOARD_WAKE_PROMPT = (
    "Read the board (`read_messages()`) and check shared files (`list_shared_files()`). "
    "If you have not posted your plan/findings or shared a test/candidate file yet, do so now. "
    "If a teammate shared an edge-case test script, copy it into your sandbox via "
    "`read_shared_file(ref=..., save_as='_peer_tests.py')`, run it against your code, fix any failure, "
    "and post your concrete verified result before finishing."
)


def _swarm_board_system_intro(seat: str, teammates: list[str], *, seat_idx: int = 1) -> str:
    peers = ", ".join(teammates) if teammates else "your teammates"
    if seat_idx >= 3:
        role_angle = (
            "- Your primary angle (adversarial tester + independent solver): FIRST write a compact adversarial "
            "edge-case test script (e.g. `edge_tests.py`) targeting subtle corner cases, error conditions, and tricky "
            "spec interactions, and publish it with `share_file('edge_tests.py', note='...')` so all teammates can "
            "run it. THEN implement and verify your own independent solution, inspect shared files if helpful, and "
            "challenge any teammate whose approach misses an edge case.\n"
        )
    else:
        role_angle = (
            "- Your primary angle (core implementer + cross-checker): post a 1-2 sentence plan with `post_message(kind='plan')`, "
            "implement cleanly in your sandbox, and publish your candidate or reproducer with `share_file(...)`. "
            "Check `list_shared_files()` and pull any teammate's shared test script into your sandbox with "
            "`read_shared_file(ref=..., save_as='_peer_tests.py')` to stress-test your own code before finishing.\n"
        )
    return (
        f"You are {seat}, one of {len(teammates) + 1} peer engineers ({peers}) solving this same task "
        "in parallel. Each seat has its own isolated copy-on-write sandbox plus a shared message board and "
        "read-only shared file shelf.\n"
        "Work like a sharp engineering study group focused on maximum accuracy:\n"
        + role_angle
        + "- Share concrete artifacts, not giant chat dumps: keep board posts to 1-3 sentences and put test scripts, "
        "reproducers, or candidate code on the shared shelf via `share_file()`.\n"
        "- Verify independently: never blindly agree with a teammate. Run their shared tests or a different check in "
        "your own sandbox, and change your code only when a concrete failing input or bug is proven.\n"
        "- Communicate directly: address teammates by name (e.g. @agent-2), post failing assertions or tricky spec "
        "gotchas immediately, and call `read_messages()` + `list_shared_files()` before posting your final `kind='result'`."
    )


def _extract_decision_obj(out: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(out, dict):
        return {}
    found: dict[str, Any] = {}
    for k in keys:
        if k in out and out[k] is not None:
            found[k] = out[k]
    for nested_key in ("output", "decision"):
        nested = out.get(nested_key)
        if isinstance(nested, dict):
            for k in keys:
                if k in nested and nested[k] is not None and k not in found:
                    found[k] = nested[k]
    for res_item in out.get("results") or []:
        if isinstance(res_item, dict):
            fields = res_item.get("fields") or {}
            for k in keys:
                if k in fields and k not in found:
                    fv = fields[k]
                    found[k] = fv.get("value") if isinstance(fv, dict) else fv
    return found


_COACH_DIRECTIVES: dict[str, str] = {
    "diversify_and_test": (
        "Write and share a standalone adversarial edge-case test script via share_file "
        "(boundary values, malformed inputs, spec corner cases), then run teammates' shared tests "
        "via read_shared_file(save_as=...)."
    ),
    "share_failure": (
        "Post the exact failing test input, expected vs actual output, and traceback to the board, "
        "and never overwrite existing verifier/test files. Pull peer shared tests before re-running."
    ),
    "challenge_consensus": (
        "Do not stop after passing only smoke tests. Independently write a counterexample test "
        "targeting subtle spec corner cases, share it via share_file, and verify against all peer tests."
    ),
}


def _coach_board_with_decision(
    ws: LedgerWorkspace,
    board: SwarmBoard,
    seats: list[str],
    *,
    trigger: str,
    gate_model: str = "jev-decision",
) -> dict[str, Any] | None:
    """Ask PS5 jev-decision (~250ms, pure-enum schema) whether to post a targeted coaching nudge."""
    if not gate_model:
        return None
    schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["continue", "diversify_and_test", "share_failure", "challenge_consensus"],
            },
            "target_seat": {"type": "string", "enum": ["all"] + list(seats)},
        },
        "required": ["action", "target_seat"],
    }
    sh = board.list_shared_files()
    sh_list = ", ".join(f["ref"] for f in (sh.get("files") or [])[:12]) or "(none yet)"
    digest = board.compact_digest(max_chars=2100)
    instructions = (
        "You monitor a 4-agent coding swarm board to maximize accuracy. "
        "Choose action='continue' if peers are already exploring distinct angles, sharing edge-case tests, and verifying. "
        "Choose 'diversify_and_test' if plans look identical or no edge-case test file has been shared yet. "
        "Choose 'share_failure' if a seat failed verification without posting the failing input/assertion to teammates. "
        "Choose 'challenge_consensus' if peers agreed without independent testing. "
        "Pick target_seat='all' or the specific seat that needs the nudge."
    )
    ctx = f"TRIGGER: {trigger}\nSHARED FILES: {sh_list}\nBOARD:\n{digest}"[:3400]
    meta: dict[str, Any] = {}
    try:
        out = gateway_decision(instructions, [ctx], schema, model=gate_model, meta=meta)
        parsed = _extract_decision_obj(out, ("action", "target_seat", "note"))
        action = str(parsed.get("action") or "continue").strip().lower()
        target = str(parsed.get("target_seat") or "all").strip()
        note = str(parsed.get("note") or _COACH_DIRECTIVES.get(action, "")).strip()[:300]
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "board_coach",
            "model": gate_model,
            "trigger": trigger,
            "action": action,
            "target_seat": target,
            "elapsed_s": meta.get("elapsed_s"),
        })
        if action in ("diversify_and_test", "share_failure", "challenge_consensus") and note:
            tag = f"@{target}" if target in seats else "@all"
            board.post_system_note(f"[coach {tag} | {action}] {note}", kind="challenge")
            return {"action": action, "target_seat": target, "note": note}
        return {"action": "continue", "target_seat": target, "note": note}
    except Exception as exc:
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "board_coach",
            "model": gate_model,
            "trigger": trigger,
            "error": str(exc)[:200],
            "elapsed_s": meta.get("elapsed_s"),
        })
        return None


_PEER_TEST_NAME_RE = re.compile(r"(?:test|edge|check|verify|spec|suite|assert)", re.I)
_PEER_SOFT_FAIL_RE = re.compile(
    r"(?:^\s*(?:FAIL(?:ED)?\b|-\s+FAIL\b|❌)|FAILS:\s*[1-9]\d*|AssertionError:|Traceback \(most recent call last\))",
    re.M,
)


def _discover_peer_test_scripts(
    board: SwarmBoard,
    output_files: list[str],
) -> list[tuple[str, str]]:
    """Collect syntactically valid shared Python test scripts published on the board file shelf."""
    out_set = {normalize_rel_path(p) for p in (output_files or [])}
    out_names = {Path(p).name for p in out_set}
    listing = board.list_shared_files()
    scripts: list[tuple[str, str]] = []
    for entry in listing.get("files") or []:
        ref = str(entry.get("ref") or "")
        name = str(entry.get("name") or "")
        if not ref or ref.startswith("round_") or not name.endswith(".py"):
            continue
        norm_name = normalize_rel_path(name)
        if norm_name in out_set or Path(norm_name).name in out_names:
            continue
        src = board.get_shared_file_content(ref) or ""
        if not src.strip():
            continue
        if not (_PEER_TEST_NAME_RE.search(Path(name).name) or "assert " in src or "unittest" in src):
            continue
        try:
            compile(src, ref, "exec")
        except SyntaxError:
            continue
        scripts.append((ref, src))
    return scripts


def _materialize_isolated_snapshot(workdir: str, overlay_files: dict[str, str], dst_dir: str) -> None:
    """Create a complete isolated copy of `workdir` in `dst_dir`, then apply `overlay_files`.

    Preserves `.venv`, `venv`, `node_modules` (privately cloned via APFS COW on macOS) and in-tree
    symlinks (rebased inside `dst_dir`) so project verifiers pass without exposing host files to writes.
    """
    from .worker_agent import _clone_tree_isolated, _copy_symlink_isolated, _is_venv_dir

    wd_logical = Path(os.path.abspath(workdir))
    wd_path = Path(workdir).resolve()
    dst_path = Path(dst_dir).resolve()
    skip_names = {".git", "__pycache__", ".mypy_cache", ".pytest_cache"}
    runtime_env_names = {".venv", "venv", "node_modules"}
    if wd_path.exists():
        for root_str, dirnames, filenames in os.walk(wd_path, followlinks=False):
            rel_root = Path(root_str).relative_to(wd_path)
            out_dir = dst_path / rel_root
            out_dir.mkdir(parents=True, exist_ok=True)
            keep_dirs: list[str] = []
            for d in list(dirnames):
                src_d = Path(root_str) / d
                dst_d = out_dir / d
                if d in skip_names:
                    continue
                if src_d.is_symlink():
                    _copy_symlink_isolated(src_d, dst_d, wd_path, dst_path)
                    continue
                if d in runtime_env_names or _is_venv_dir(src_d):
                    _clone_tree_isolated(
                        src_d, dst_d, real_workdir=wd_path, isolated_root=dst_path, logical_workdir=wd_logical
                    )
                    continue
                keep_dirs.append(d)
            dirnames[:] = keep_dirs
            for fn in filenames:
                src_f = Path(root_str) / fn
                dst_f = out_dir / fn
                if src_f.is_symlink():
                    _copy_symlink_isolated(src_f, dst_f, wd_path, dst_path)
                    continue
                if not src_f.is_file():
                    continue
                try:
                    shutil.copy2(src_f, dst_f)
                except OSError:
                    pass
    if overlay_files:
        _write_files_to_workdir(dst_dir, overlay_files)


def _run_isolated_repro_script(
    workdir: str,
    candidate_files: dict[str, str],
    script_name: str,
    script_src: str,
    *,
    timeout_s: int = 60,
    cancel_event: threading.Event | None = None,
    is_existing_regression: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Run a reproducer/oracle test script in a complete isolated snapshot and classify the outcome.

    Returns (outcome, verify_dict) where outcome is one of:
    'PASSED', 'PROVEN_ASSERTION_BUG', 'INVALID_TEST', 'INFRA_FAILURE'.
    """
    with tempfile.TemporaryDirectory(prefix="gvs5h_iso_") as td:
        _materialize_isolated_snapshot(workdir, candidate_files, td)
        s_path = Path(td) / script_name
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(script_src, encoding="utf-8")
        rv = run_verify_cmd(
            td,
            f'PYTHONPATH=."${{PYTHONPATH:+:$PYTHONPATH}}" {sys.executable} {script_name}',
            timeout_s=timeout_s,
            cancel_event=cancel_event,
            host_workdir=workdir,
        )
        outcome = classify_repro_outcome(
            rv,
            cancelled=bool(cancel_event and cancel_event.is_set()),
            is_existing_regression=is_existing_regression,
            repro_filename=os.path.basename(script_name),
        )
        return outcome, rv


def _evaluate_peer_cross_tests(
    workdir: str,
    board: SwarmBoard,
    passing: list[dict[str, Any]],
    output_files: list[str],
    *,
    timeout_s: int = 15,
) -> dict[str, Any]:
    """Run every shared peer test script against every passing candidate in isolated temp dirs."""
    scripts = _discover_peer_test_scripts(board, output_files)
    if not scripts or not passing:
        for r in passing:
            r["peer_cross"] = {"passed": 0, "total": 0, "failed_refs": [], "fail_snippets": []}
        return {"scripts_found": len(scripts), "valid_scripts": 0, "scores": {}}

    # Run matrix: script_ref -> {seat: (status, snippet)} where status in ("pass", "fail", "invalid")
    matrix: dict[str, dict[str, tuple[str, str]]] = {ref: {} for ref, _ in scripts}
    wd_path = Path(workdir)

    for r in passing:
        seat = r["seat"]
        files = r.get("files") or {}
        with tempfile.TemporaryDirectory(prefix=f"peer_xt_{seat}_") as td:
            td_path = Path(td)
            _materialize_isolated_snapshot(workdir, files, td)
            from .worker_agent import _rewrite_isolated_env_and_cmd
            env = dict(os.environ)
            env["PYTHONPATH"] = td + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            _, env = _rewrite_isolated_env_and_cmd(
                None,
                host_workdir=workdir,
                isolated_root=td,
                env=env,
                logical_workdir=Path(os.path.abspath(workdir)),
            )
            for ref, src in scripts:
                tfile = td_path / "_peer_xtest.py"
                tfile.write_text(src, encoding="utf-8")
                try:
                    res = run_guarded_command(
                        [sys.executable, str(tfile)],
                        cwd=td,
                        shell=False,
                        env=env,
                        timeout_s=timeout_s,
                    )
                    if res["oom_killed"]:
                        matrix[ref][seat] = ("invalid", f"oom killed ({res['peak_mem_mb']:.0f}MB > {res['memory_limit_mb']}MB)")
                    elif res["timed_out"]:
                        matrix[ref][seat] = ("invalid", f"timeout after {timeout_s}s")
                    else:
                        combined = ((res["stdout"] or "") + "\n" + (res["stderr"] or "")).strip()
                        if res["returncode"] == 0 and not _PEER_SOFT_FAIL_RE.search(combined):
                            matrix[ref][seat] = ("pass", "")
                        elif res["returncode"] == 0 and _PEER_SOFT_FAIL_RE.search(combined):
                            lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
                            snip = " | ".join(lines[-3:])[:280] if lines else "soft fail"
                            matrix[ref][seat] = ("fail", snip)
                        else:
                            # Use strict classify_repro_outcome so missing fixtures (FileNotFoundError/CSV),
                            # SyntaxError, ImportError, or non-assertion crashes are marked invalid (Astra #1, Opus B5).
                            rv_peer = {
                                "ran": True,
                                "passed": False,
                                "returncode": res["returncode"],
                                "timed_out": bool(res.get("timed_out")),
                                "output": combined,
                            }
                            cls_peer = classify_repro_outcome(rv_peer, is_existing_regression=False)
                            if cls_peer != "PROVEN_ASSERTION_BUG":
                                matrix[ref][seat] = ("invalid", combined[-240:])
                            else:
                                lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
                                snip = " | ".join(lines[-3:])[:280] if lines else f"rc={res['returncode']}"
                                matrix[ref][seat] = ("fail", snip)
                except Exception as exc:
                    matrix[ref][seat] = ("invalid", str(exc)[:200])

    # Keep scripts that are not invalid on all candidates
    valid_refs = [
        ref for ref, _ in scripts
        if any(st != "invalid" for st, _ in matrix[ref].values())
    ]
    scores: dict[str, dict[str, Any]] = {}
    for r in passing:
        seat = r["seat"]
        passed_n = 0
        failed_refs: list[str] = []
        fail_snippets: list[str] = []
        for ref in valid_refs:
            st, snip = matrix[ref].get(seat, ("invalid", ""))
            if st == "pass":
                passed_n += 1
            elif st == "fail":
                failed_refs.append(ref)
                fail_snippets.append(f"[{ref}] {snip}")
        info = {
            "passed": passed_n,
            "total": len(valid_refs),
            "failed_refs": failed_refs,
            "fail_snippets": fail_snippets,
        }
        r["peer_cross"] = info
        scores[seat] = {"passed": passed_n, "total": len(valid_refs), "failed_refs": failed_refs}
    return {"scripts_found": len(scripts), "valid_scripts": len(valid_refs), "scores": scores}


def _pick_board_winner_with_decision(
    ws: LedgerWorkspace,
    board: SwarmBoard,
    results: list[dict[str, Any]],
    gate_model: str = "jev-decision",
) -> str | None:
    """Ask PS5 jev-decision (~250ms, pure-enum schema) to pick the best-verified seat."""
    valid_seats = [r["seat"] for r in results if not r.get("cancelled") and (r.get("files") or r.get("answer"))]
    if len(valid_seats) <= 1 or not gate_model:
        return valid_seats[0] if valid_seats else None
    schema = {
        "type": "object",
        "properties": {
            "winner_seat": {"type": "string", "enum": valid_seats},
        },
        "required": ["winner_seat"],
    }
    sum_lines = []
    for r in results:
        if r["seat"] not in valid_seats:
            continue
        pc = r.get("peer_cross") or {}
        pc_txt = f"peer_tests={pc.get('passed', 0)}/{pc.get('total', 0)}" if pc.get("total") else "peer_tests=none"
        if pc.get("failed_refs"):
            pc_txt += f" failed={','.join(pc['failed_refs'][:3])}"
        sum_lines.append(
            f"- {r['seat']} ({r['model']}, {pc_txt}, posts={board.seat_stats(r['seat'])['posts']}): "
            f"{(r.get('answer') or r.get('notes') or '(no summary)')[:360]}"
        )
    summaries = "\n".join(sum_lines)
    digest = board.compact_digest(max_chars=1600)
    instructions = (
        "Pick the seat whose solution is best verified. Prioritize the highest peer_tests pass count above all else; "
        "break ties by independent edge-case testing, addressing challenges on the board, and model strength."
    )
    ctx = f"BOARD:\n{digest}\n\nCANDIDATES:\n{summaries}"[:3400]
    meta: dict[str, Any] = {}
    try:
        out = gateway_decision(instructions, [ctx], schema, model=gate_model, meta=meta)
        parsed = _extract_decision_obj(out, ("winner_seat",))
        w = parsed.get("winner_seat")
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "board_decision",
            "model": gate_model,
            "winner_seat": w if isinstance(w, str) else None,
            "candidates": valid_seats,
            "elapsed_s": meta.get("elapsed_s"),
        })
        if isinstance(w, str) and w in valid_seats:
            return w
    except Exception as exc:
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "board_decision",
            "model": gate_model,
            "candidates": valid_seats,
            "error": str(exc)[:200],
            "elapsed_s": meta.get("elapsed_s"),
        })
    return None


def _run_swarm_board(
    ws: LedgerWorkspace,
    full_problem: str,
    workdir: str,
    output_files: list[str],
    verify_cmd: str | None,
    board_pool: list[str],
    *,
    effort: str = "xhigh",
    lead_effort: str | None = None,
    max_iters: int = 2,
    max_tool_rounds: int = 0,
    max_wakes: int = 1,
    max_posts_per_seat: int = 8,
    max_msg_len: int = 1200,
    collect_all: bool = False,
    collect_tail_grace_s: float = 60.0,
    require_peer_check: bool = False,
    peer_check_grace_s: float = 45.0,
    coach_model: str | None = "jev-decision",
    decision_model: str | None = "jev-decision",
    lead_only_winners: bool = False,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None, dict[str, Any]]:
    """Run N peer workers concurrently with an in-process shared message board, file shelf, and ledger rounds."""
    models = list(board_pool)
    n_agents = len(models)
    seats = [f"agent-{i + 1}" for i in range(n_agents)]
    journal_path = ws.dir / "board_journal.jsonl"
    trajectories_path = ws.dir / "swarm_trajectories.jsonl"
    board = SwarmBoard(
        task_id=ws.task_id,
        seats=seats,
        journal_path=journal_path,
        max_posts_per_seat=max_posts_per_seat,
        max_msg_len=max_msg_len,
    )

    env_collect = os.environ.get("GVS5H_SWARM_BOARD_COLLECT_ALL", "").strip().lower() in ("1", "true", "yes", "on")
    eff_collect_all = bool(collect_all or env_collect)
    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = None
    winner_seat: str | None = None
    passed_any = False
    all_trajectories: list[dict[str, Any]] = []
    agents_passed = 0
    t_board_start = time.monotonic()
    first_pass_s: float | None = None
    coach_events: list[dict[str, Any]] = []
    prev_ledger = ""
    best_overall: dict[str, Any] | None = None
    peer_cross_summary: dict[str, Any] = {
        "scripts_found": 0,
        "valid_scripts": 0,
        "best_peer_passed": 0,
        "best_peer_total": 0,
        "round2_triggered_by_peer_tests": False,
    }
    has_distinct_lead = n_agents >= 2 and models[0] != models[-1]
    lead_seats = {s for s, m in zip(seats, models) if m == models[0]}

    try:
        for it in range(1, max(1, max_iters) + 1):
            if ws.is_cancelled():
                break
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] swarm_board round {it}/{max(1, max_iters)} ({n_agents} peers, effort={effort}, "
                f"peer_check={int(require_peer_check)}, collect_all={int(eff_collect_all)}): {_summarize_pool(models)}",
            )
            round_cancel, stop_link = _link_cancel_event(ws.cancel_event)

            def _run_seat(seat_idx: int, seat_name: str, model_name: str) -> dict[str, Any]:
                if round_cancel.is_set():
                    return {
                        "seat": seat_name,
                        "branch": seat_idx,
                        "model": model_name,
                        "files": {},
                        "answer": "",
                        "notes": "",
                        "cancelled": True,
                        "finish_reason": "cancelled",
                        "messages": [],
                        "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"},
                    }
                seat_eff = lead_effort if (model_name == models[0] and lead_effort) else effort
                route = build_role_route(model_name, seat_eff, "worker")
                temp = round(0.25 + 0.08 * ((seat_idx - 1) % 4), 2)
                teammates = [s for s in seats if s != seat_name]
                sys_intro = _swarm_board_system_intro(seat_name, teammates, seat_idx=seat_idx)
                if it == 1:
                    if lead_only_winners and has_distinct_lead and seat_name not in lead_seats:
                        start_hint = (
                            f"You are {seat_name}, a dedicated adversarial edge-case tester supporting the primary lead(s). "
                            "Do NOT spend rounds competing to author the main solution — instead, write a sharp, spec-strict "
                            "edge-case test script covering tricky boundaries, error cases, and RFC/spec invariants, publish it "
                            "with `share_file`, and post concrete findings to `@agent-1` via `post_message`."
                        )
                    elif seat_idx >= 3:
                        start_hint = (
                            f"You are {seat_name}. Start by reading the board (`read_messages`) and writing a focused "
                            "adversarial edge-case test script, then publish it with `share_file('edge_tests.py', note=...)` "
                            "before implementing and verifying your own solution."
                        )
                    else:
                        start_hint = (
                            f"You are {seat_name}. Start by reading the board (`read_messages`), posting a 1-2 sentence "
                            "plan (`post_message(kind='plan')`), implementing cleanly, and running any shared teammate tests "
                            "from `list_shared_files()` via `read_shared_file(ref=..., save_as='_peer_tests.py')`."
                        )
                    user_msg = f"PROBLEM & CONTEXT:\n{full_problem}\n\n{start_hint}"
                else:
                    user_msg = (
                        f"PROBLEM & CONTEXT:\n{full_problem}\n\n"
                        f"FRESH-CONTEXT ROUND {it} LEDGER (Round {it - 1} candidate files are saved on the shared shelf):\n"
                        f"{prev_ledger}\n"
                        f"You are {seat_name}. Inspect the best prior candidate or shared tests via `list_shared_files()` "
                        "and `read_shared_file(ref='round_1/...')`, coordinate on the board, fix the remaining bugs, "
                        "and verify thoroughly."
                    )
                tr = _execute_tool_worker_attempt(
                    ws,
                    role=f"board:{it}.{seat_name}",
                    model=model_name,
                    route=route,
                    workdir=workdir,
                    output_files=output_files,
                    verify_cmd=verify_cmd,
                    system_intro=sys_intro,
                    user_prompt=user_msg,
                    temperature=temp,
                    session_suffix=f"b{it}_{seat_name}",
                    timeout_s=timeout_s,
                    cancel_event=round_cancel,
                    on_progress=on_progress,
                    board=board,
                    seat=seat_name,
                    wake_prompt=SWARM_BOARD_WAKE_PROMPT,
                    max_wakes=max_wakes,
                    max_rounds=max_tool_rounds,
                    capture_messages=True,
                )
                return {
                    "seat": seat_name,
                    "branch": seat_idx,
                    "model": model_name,
                    "served_model": tr.get("served_model") or model_name,
                    "served_model_mismatch": bool(tr.get("served_model_mismatch", False)),
                    "decode_tps": tr.get("decode_tps"),
                    "files": tr.get("files") or {},
                    "answer": tr.get("answer") or "",
                    "notes": tr.get("notes") or "",
                    "cancelled": bool(tr.get("cancelled")),
                    "finish_reason": tr.get("finish_reason"),
                    "messages": tr.get("messages") or [],
                    "verify": tr.get("verify") or {"ran": False, "passed": False, "returncode": -1, "output": ""},
                }

            results: list[dict[str, Any]] = []
            first_winner: dict[str, Any] | None = None
            first_win_mono: float | None = None
            passing_count = 0
            coached_plans = False
            coached_fail = False
            pool = ThreadPoolExecutor(max_workers=n_agents)
            try:
                pending = {
                    pool.submit(_run_seat, i + 1, seats[i], models[i])
                    for i in range(n_agents)
                }
                while pending:
                    if ws.is_cancelled():
                        round_cancel.set()
                        pool.shutdown(wait=False, cancel_futures=True)
                        break

                    # Mid-run PS5 jev-decision coach once >=2 plans exist (at most once per round).
                    if coach_model and not coached_plans and board.metrics()["total_messages"] >= min(2, n_agents):
                        coached_plans = True
                        ev = _coach_board_with_decision(ws, board, seats, trigger="initial_plans", gate_model=coach_model)
                        if ev:
                            coach_events.append(ev)

                    now_m = time.monotonic()
                    if first_win_mono is not None:
                        elapsed_since_win = now_m - first_win_mono
                        if eff_collect_all:
                            if collect_tail_grace_s > 0 and elapsed_since_win >= collect_tail_grace_s:
                                round_cancel.set()
                                _emit_progress(
                                    on_progress,
                                    f"[{ws.task_id}] swarm_board collect_all tail grace ({int(collect_tail_grace_s)}s) elapsed; cancelling {len(pending)} straggler(s)",
                                )
                                break
                        elif not verify_cmd:
                            # Unverified task: wait until >=2 seats finish + peer check/grace before deciding.
                            m_now = board.metrics()
                            enough_peers = passing_count >= min(2, n_agents) and (
                                m_now["cross_interactions"] > 0 or m_now["shared_files_count"] > 0
                            )
                            if (enough_peers and elapsed_since_win >= peer_check_grace_s) or (
                                collect_tail_grace_s > 0 and elapsed_since_win >= collect_tail_grace_s
                            ):
                                round_cancel.set()
                                _emit_progress(
                                    on_progress,
                                    f"[{ws.task_id}] swarm_board unverified peer window done ({passing_count}/{n_agents} ready); selecting winner",
                                )
                                break
                        elif require_peer_check:
                            m_now = board.metrics()
                            has_collab = m_now["cross_interactions"] > 0 or m_now["shared_files_count"] > 0
                            if lead_only_winners and has_distinct_lead:
                                lead_done = any(
                                    r.get("seat") in lead_seats
                                    and r["verify"].get("passed")
                                    and (r["files"] or not output_files)
                                    for r in results
                                )
                            else:
                                lead_done = any(r.get("seat") in lead_seats for r in results)
                            lead_ready = (not has_distinct_lead) or lead_done
                            peer_checked = passing_count >= min(2, n_agents) and has_collab and lead_ready
                            if peer_checked or elapsed_since_win >= peer_check_grace_s:
                                round_cancel.set()
                                _emit_progress(
                                    on_progress,
                                    f"[{ws.task_id}] swarm_board verified + peer check satisfied ({passing_count} passed, {m_now['shared_files_count']} shared files)",
                                )
                                break

                    done_futs, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    for f in done_futs:
                        try:
                            r = f.result()
                        except Exception as exc:
                            _emit_progress(on_progress, f"[{ws.task_id}] swarm_board seat error (continuing): {str(exc)[:180]}")
                            continue
                        results.append(r)
                        seat_ok = bool(r["verify"].get("passed")) and (bool(r["files"]) or not output_files)
                        if seat_ok:
                            passing_count += 1
                            if first_winner is None:
                                first_winner = r
                                first_win_mono = time.monotonic()
                                first_pass_s = round(first_win_mono - t_board_start, 2)
                                if not eff_collect_all and verify_cmd and not require_peer_check:
                                    round_cancel.set()
                                    _emit_progress(
                                        on_progress,
                                        f"[{ws.task_id}] swarm_board round {it} PASSED on {r['seat']} ({r['model']}, "
                                        f"{r['verify'].get('elapsed_s', 0)}s)",
                                    )
                        elif verify_cmd and coach_model and not coached_fail and pending:
                            coached_fail = True
                            ev = _coach_board_with_decision(
                                ws,
                                board,
                                seats,
                                trigger=f"{r['seat']}_verify_failed",
                                gate_model=coach_model,
                            )
                            if ev:
                                coach_events.append(ev)
            finally:
                if first_winner is not None and (verify_cmd or not pending or round_cancel.is_set()):
                    if not eff_collect_all or round_cancel.is_set():
                        round_cancel.set()
                stop_link()
                pool.shutdown(wait=not round_cancel.is_set(), cancel_futures=round_cancel.is_set())

            if ws.is_cancelled() or not results:
                break

            results.sort(key=lambda x: x["branch"])
            passing = [
                r for r in results
                if not r.get("cancelled") and r["verify"].get("passed") and (r["files"] or not output_files)
            ]
            agents_passed = len(passing)
            team_passed = len(passing) > 0

            cur_metrics = board.metrics()
            for r in results:
                if r.get("messages"):
                    st = board.seat_stats(r["seat"])
                    all_trajectories.append(
                        evaluate_smolswarm_trajectory(
                            seat=r["seat"],
                            model=r["model"],
                            task_id=ws.task_id,
                            messages=r["messages"],
                            agent_passed=r in passing,
                            team_passed=team_passed,
                            board_metrics=cur_metrics,
                            seat_posts=st["posts"],
                            saw_teammates=st["saw_teammates"],
                            finish_reason=r.get("finish_reason"),
                        )
                    )

            if team_passed:
                xt = _evaluate_peer_cross_tests(workdir, board, passing, output_files)
                valid_xt = int(xt.get("valid_scripts") or 0)
                if valid_xt > 0:
                    score_str = ", ".join(
                        f"{r['seat']}={r['peer_cross']['passed']}/{valid_xt}" for r in passing
                    )
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] peer cross-test matrix (round {it}): {score_str}",
                    )
                # If lead_only_winners is enabled on a mixed-model board (e.g. frontier 95B leads + 35B testers),
                # never let a faster 35B peer preempt a passing frontier lead.
                eligible_passing = passing
                if lead_only_winners and has_distinct_lead:
                    lead_passing = [r for r in passing if r.get("seat") in lead_seats]
                    if lead_passing:
                        eligible_passing = lead_passing
                # Rank by peer cross-test score first (preferring lead seats, then first_winner on ties)
                passing_ranked = sorted(
                    eligible_passing,
                    key=lambda r: (
                        (r.get("peer_cross") or {}).get("passed", 0),
                        1 if r.get("seat") in lead_seats else 0,
                        1 if r is first_winner else 0,
                        -r["branch"],
                    ),
                    reverse=True,
                )
                top_score = (passing_ranked[0].get("peer_cross") or {}).get("passed", 0)
                top_tied = [
                    r for r in passing_ranked
                    if (r.get("peer_cross") or {}).get("passed", 0) == top_score
                ]
                chosen = top_tied[0]
                if (not verify_cmd or require_peer_check) and len(top_tied) > 1 and decision_model:
                    decided = _pick_board_winner_with_decision(ws, board, top_tied, gate_model=decision_model)
                    if decided:
                        chosen = next((r for r in top_tied if r["seat"] == decided), chosen)

                # Track best candidate across rounds (strictly non-regressing on peer cross-tests)
                def _cand_key(c: dict[str, Any]) -> tuple[int, int]:
                    pc = c.get("peer_cross") or {}
                    tot = int(pc.get("total") or 0)
                    pas = int(pc.get("passed") or 0)
                    return (1 if (tot > 0 and pas == tot) else 0, pas)

                if best_overall is None or _cand_key(chosen) >= _cand_key(best_overall):
                    best_overall = chosen
                    peer_cross_summary["scripts_found"] = max(
                        peer_cross_summary["scripts_found"], int(xt.get("scripts_found") or 0)
                    )
                    peer_cross_summary["valid_scripts"] = max(peer_cross_summary["valid_scripts"], valid_xt)
                    peer_cross_summary["best_peer_passed"] = int((chosen.get("peer_cross") or {}).get("passed") or 0)
                    peer_cross_summary["best_peer_total"] = valid_xt
                    c_refs = list((chosen.get("peer_cross") or {}).get("failed_refs") or [])
                    peer_cross_summary["distinct_rejecting_seats"] = len(
                        {str(ref).split("/", 1)[0] for ref in c_refs if str(ref).strip()}
                    )
                    if c_refs:
                        peer_cross_summary["advisory_failed_refs"] = c_refs

                # Round 2 fix gate: if valid peer tests flagged issues, allow Round 2 to try fixing them,
                # while keeping Round 1's verified passing candidate safe in best_overall (unconfirmed blind
                # peer tests stay advisory if verify_cmd passes and NEVER roll back correct code!).
                if (
                    require_peer_check
                    and valid_xt > 0
                    and top_score < valid_xt
                    and it < max(1, max_iters)
                ):
                    peer_cross_summary["round2_triggered_by_peer_tests"] = True
                    board.snapshot_round(it, results)
                    ledger_body = board.build_round_ledger(it, results)
                    fail_block = "\n".join(
                        f"- {r['seat']} ({(r.get('peer_cross') or {}).get('passed', 0)}/{valid_xt}): "
                        + " ; ".join((r.get("peer_cross") or {}).get("fail_snippets") or [])[:400]
                        for r in passing_ranked
                    )
                    prev_ledger = (
                        ledger_body
                        + f"\n\n### PEER CROSS-TEST FAILURES TO FIX (best was {chosen['seat']} at {top_score}/{valid_xt})\n"
                        + f"Start from `round_{it}/{chosen['seat']}/...` via `read_shared_file(save_as=...)` and fix EVERY failing peer test below:\n"
                        + fail_block
                    )
                    ws.write(f"ledger_r{it}.md", prev_ledger)
                    board.post_system_note(
                        f"Round {it} candidates passed smoke but failed peer cross-tests (best {chosen['seat']}: {top_score}/{valid_xt}). "
                        f"Pull `round_{it}/{chosen['seat']}/...` and fix these peer failures in Round {it + 1}:\n{fail_block[:900]}",
                        kind="challenge",
                    )
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] peer cross-tests caught bugs (best {chosen['seat']}={top_score}/{valid_xt}); launching Round {it + 1} fix",
                    )
                    continue

                final_chosen = best_overall or chosen
                final_pc = final_chosen.get("peer_cross") or {}
                final_p_ok = int(final_pc.get("passed") or 0)
                final_p_tot = int(final_pc.get("total") or 0)
                final_refs = list(final_pc.get("failed_refs") or [])
                peer_cross_summary["distinct_rejecting_seats"] = len(
                    {str(ref).split("/", 1)[0] for ref in final_refs if str(ref).strip()}
                )
                # Opus N3 + Astra #1 + Gemini #2:
                # Unconfirmed blind peer tests are ALWAYS advisory when verify_cmd passes (whatever the count),
                # so false peer assertions never reject verified code or pollute solve_required_repros.
                # Only spec-confirmed reproducers (confirmed_repro_scripts) may block PASS.
                if final_p_tot > 0 and final_p_ok < final_p_tot:
                    peer_cross_summary["advisory_failed_refs"] = final_refs
                    peer_cross_summary["unresolved_evidence"] = [f"board_peer:{ref}" for ref in final_refs]

                passed_any = True
                winner_seat = final_chosen["seat"]
                ws.winner_meta = {
                    "seat": winner_seat,
                    "model": final_chosen.get("model"),
                    "served_model": final_chosen.get("served_model") or final_chosen.get("model"),
                    "served_model_mismatch": bool(final_chosen.get("served_model_mismatch", False)),
                    "decode_tps": final_chosen.get("decode_tps"),
                }
                best_files = dict(final_chosen["files"])
                final_text = final_chosen["answer"] or final_chosen["notes"] or "Passed verification."
                last_verify = final_chosen["verify"]
                if best_files:
                    ws.save_candidate(best_files)
                break

            chosen_fail = next((r for r in results if r["files"]), results[0])
            if chosen_fail["files"]:
                best_files = dict(chosen_fail["files"])
                ws.save_candidate(best_files)
            if chosen_fail["answer"]:
                final_text = chosen_fail["answer"]
            last_verify = chosen_fail["verify"]
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] swarm_board round {it} 0/{n_agents} passed (best rc={last_verify.get('returncode')})",
            )
            if it < max(1, max_iters):
                # GVS5H fresh-context handoff: snapshot all Round N candidates onto the shared shelf + write ledger.md
                board.snapshot_round(it, results)
                prev_ledger = board.build_round_ledger(it, results)
                ws.write(f"ledger_r{it}.md", prev_ledger)
                fail_lines = []
                for r in results:
                    vout = (r["verify"].get("output") or "").strip().splitlines()
                    tail = " | ".join(vout[-3:])[:240] if vout else f"rc={r['verify'].get('returncode')}"
                    fail_lines.append(f"{r['seat']}: {tail}")
                board.post_system_note(
                    f"Round {it} verify failed (0/{n_agents} passed). All Round {it} files saved to shared shelf (`round_{it}/...`).\n"
                    + "\n".join(fail_lines),
                    kind="finding",
                )
    finally:
        reason = "cancelled" if ws.is_cancelled() else ("solved" if passed_any else "finished")
        board.close(reason, winner=winner_seat)

    # If Round 2 had 0 passes after a Round 1 pass triggered advisory peer-test fixing, keep Round 1's
    # verified passing candidate unless spec-confirmed reproducers explicitly rejected it (Opus N3 + Astra #1 + Gemini #2)!
    if not passed_any and best_overall is not None and not peer_cross_summary.get("confirmed_repro_scripts"):
        bo_pc = best_overall.get("peer_cross") or {}
        bo_refs = list(bo_pc.get("failed_refs") or [])
        if bo_refs:
            peer_cross_summary["advisory_failed_refs"] = bo_refs
            peer_cross_summary["unresolved_evidence"] = [f"board_peer:{ref}" for ref in bo_refs]
        passed_any = True
        winner_seat = best_overall["seat"]
        ws.winner_meta = {
            "seat": winner_seat,
            "model": best_overall.get("model"),
            "served_model": best_overall.get("served_model") or best_overall.get("model"),
            "served_model_mismatch": bool(best_overall.get("served_model_mismatch", False)),
            "decode_tps": best_overall.get("decode_tps"),
        }
        best_files = dict(best_overall["files"])
        final_text = best_overall["answer"] or best_overall["notes"] or "Passed verification."
        last_verify = best_overall["verify"]
        if best_files:
            ws.save_candidate(best_files)

    if all_trajectories:
        write_trajectories_jsonl(trajectories_path, all_trajectories)

    metrics = board.metrics()
    kept_traces = sum(1 for t in all_trajectories if (t.get("filter") or {}).get("keep"))
    board_summary: dict[str, Any] = {
        **metrics,
        "winner_seat": winner_seat,
        "agents_passed": agents_passed,
        "first_pass_s": first_pass_s,
        "collect_all": eff_collect_all,
        "require_peer_check": require_peer_check,
        "coach_events": coach_events,
        "peer_cross_test": peer_cross_summary,
        "trajectories_count": len(all_trajectories),
        "trajectories_kept": kept_traces,
        "journal_path": str(journal_path),
        "shared_dir": str(board.shared_dir) if board.shared_dir else None,
        "trajectories_path": str(trajectories_path) if all_trajectories else None,
    }
    digest = board.compact_digest(max_chars=2500)
    ws.append("notes.md", f"\n## swarm_board ({winner_seat or 'no-pass'})\n{digest}\n")
    return passed_any, best_files, final_text, last_verify, board_summary

_TEST_BOARD_SLICES: tuple[tuple[str, str], ...] = (
    (
        "parser_syntax",
        "Focus ONLY on input parsing, grammar syntax, escaping, malformed/invalid inputs, and ValueError rejection cases.",
    ),
    (
        "boundaries_types",
        "Focus ONLY on boundary values, empty inputs, None/NULL/boolean/int type distinctions, negative indices, and zero/empty collections.",
    ),
    (
        "spec_precedence",
        "Focus ONLY on subtle RFC/spec precedence rules, abnormal examples, DST/timezone/leap-year or operator-order traps.",
    ),
    (
        "roundtrip_fuzz",
        "Focus ONLY on multi-step/multi-hunk/reverse roundtrips, idempotency, atomic rollback/non-mutation, and randomized/fuzz edge cases.",
    ),
    (
        "cross_integration",
        "Focus ONLY on combined cross-feature queries/scenarios that exercise multiple spec features interacting together.",
    ),
)


def _configure_test_board_with_decision(
    ws: LedgerWorkspace,
    full_problem: str,
    pool_size: int,
    *,
    gate_model: str = "jev-decision",
) -> dict[str, Any]:
    """Ask PS5 jev-decision (~200ms, pure-enum) how many parallel small-context test specialists to launch."""
    default = {"active_peers": pool_size, "focus_mode": "spec_slices", "source": "default"}
    if not gate_model or pool_size <= 2:
        return default
    schema = {
        "type": "object",
        "properties": {
            "fanout_tier": {"type": "string", "enum": ["compact_2", "wide_4", "full_pool"]},
            "focus_mode": {"type": "string", "enum": ["spec_slices", "fuzz_heavy", "integration_heavy"]},
        },
        "required": ["fanout_tier", "focus_mode"],
    }
    instructions = (
        "Choose how many parallel small-context adversarial test writers to run alongside the frontier "
        "lead implementer: 'compact_2' for simple/narrow tasks, 'wide_4' for complex multi-rule specs, "
        "'full_pool' for dense RFC/grammar/parser/database specs with many interacting edge cases."
    )
    meta: dict[str, Any] = {}
    try:
        out = gateway_decision(instructions, [full_problem[:2600]], schema, model=gate_model, meta=meta)
        parsed = _extract_decision_obj(out, ("fanout_tier", "focus_mode"))
        tier = str(parsed.get("fanout_tier") or "full_pool").strip()
        focus = str(parsed.get("focus_mode") or "spec_slices").strip()
        active = 2 if tier == "compact_2" else (min(4, pool_size) if tier == "wide_4" else pool_size)
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "test_board_config",
            "model": gate_model,
            "fanout_tier": tier,
            "focus_mode": focus,
            "active_peers": active,
            "elapsed_s": meta.get("elapsed_s"),
        })
        return {"active_peers": max(1, min(pool_size, active)), "focus_mode": focus, "fanout_tier": tier, "source": "ps5"}
    except Exception as exc:
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "test_board_config",
            "model": gate_model,
            "error": str(exc)[:200],
            "elapsed_s": meta.get("elapsed_s"),
        })
        return default


def _triage_test_board_with_decision(
    ws: LedgerWorkspace,
    passed_n: int,
    total_n: int,
    fail_snippets: list[str],
    *,
    gate_model: str = "jev-decision",
) -> str:
    """Ask PS5 jev-decision (~200ms, pure-enum) whether peer test failures warrant a frontier lead audit round."""
    if total_n <= 0 or passed_n >= total_n:
        return "accept_done"
    if not gate_model:
        return "audit_with_lead"
    schema = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["audit_with_lead", "accept_done"]},
        },
        "required": ["verdict"],
    }
    instructions = (
        "Small-context peer test scripts ran against the frontier lead's candidate solution. "
        "Choose 'audit_with_lead' if failures show real assertion mismatches, ValueError/KeyError/TypeError bugs, "
        "or missing spec behavior that the frontier manager should inspect. "
        "Choose 'accept_done' ONLY if failures are clearly broken test-script bugs (like missing helper imports)."
    )
    ctx = f"PEER TEST SCORE: {passed_n}/{total_n}\nFAILURES:\n" + "\n".join(fail_snippets[:8])
    meta: dict[str, Any] = {}
    try:
        out = gateway_decision(instructions, [ctx[:3000]], schema, model=gate_model, meta=meta)
        parsed = _extract_decision_obj(out, ("verdict",))
        verdict = str(parsed.get("verdict") or "audit_with_lead").strip()
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "test_board_triage",
            "model": gate_model,
            "verdict": verdict,
            "passed": passed_n,
            "total": total_n,
            "elapsed_s": meta.get("elapsed_s"),
        })
        return verdict if verdict in ("audit_with_lead", "accept_done") else "audit_with_lead"
    except Exception as exc:
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "test_board_triage",
            "model": gate_model,
            "error": str(exc)[:200],
            "elapsed_s": meta.get("elapsed_s"),
        })
        return "audit_with_lead"


def _run_multiagent(
    ws: LedgerWorkspace,
    full_problem: str,
    workdir: str,
    output_files: list[str],
    verify_cmd: str | None,
    role_routes: dict[str, dict[str, Any]],
    *,
    max_iters: int = 5,
    parallel_workers: int = 1,
    worker_pool: list[str] | None = None,
    pin_slot_sessions: bool = False,
    initial_files: dict[str, str] | None = None,
    initial_verify: dict[str, Any] | None = None,
    manager_decides_done: bool = False,
    test_board_pool: list[str] | None = None,
    test_board_effort: str = "medium",
    frontier_test_effort: str = "high",
    test_board_grace_s: float = 20.0,
    test_board_decision_model: str | None = "jev-decision",
    auditor_model: str | None = None,
    auditor_effort: str = "high",
    auditor_max_rounds: int = 0,
    skip_ideation: bool = False,
    pinned_lead_kv: bool = False,
    lead_r1_role: str = "none",
    escalate_worker_to_lead_on_round: int = 0,
    repair_model: str | None = None,
    audit_rounds: list[int] | None = None,
    lead_only_winners: bool = False,
    worker_effort_override: str | None = None,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
    worker_max_rounds: int | None = None,
    shared_required_repros: dict[str, str] | None = None,
    shared_unresolved_evidence: list[str] | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None]:
    cat = get_catalog()
    # 1. Primary plan (using constant pinned-prefix layout when pinned_lead_kv=True for ~99% KV cache hit!)
    if ws.is_cancelled():
        return False, dict(initial_files or {}), "", initial_verify
    plan_model = str(_resolve_route("primary_plan", role_routes).get("model", "unknown"))
    _emit_progress(on_progress, f"[{ws.task_id}] planning via {plan_model}")
    lead_pinned_sys = (
        "You are the LEAD ARCHITECT and MANAGER of a multi-model engineering team. "
        "Follow the exact ROLE INSTRUCTION at the end of the conversation."
        + ws.tooling_suffix()
    )
    plan_role_instr = (
        "ROLE: PRIMARY PLAN.\n"
        "Write a tight strategy, key edge cases/pitfalls, and 3-5 concrete tasks.\n"
        "Respond with EXACTLY:\n"
        "### PLAN\n<3-6 sentences covering architecture and edge cases>\n"
        "### TASKS\n<3-5 bullet tasks>"
        + _format_rule("PLAN", "TASKS")
    )
    mgr_suffix = "lead_kv" if pinned_lead_kv else ("mgr" if pin_slot_sessions else "")
    lead_history: list[dict[str, Any]] = []
    if pinned_lead_kv:
        lead_history = [{"role": "user", "content": f"PROBLEM & CONTEXT:\n{full_problem}\n\n{plan_role_instr}"}]
        plan_msgs = [{"role": "system", "content": lead_pinned_sys}] + lead_history
    else:
        plan_sys = (
            "You are the PRIMARY manager of a team of fresh-context engineering workers. "
            "Write a tight strategy and 3-5 concrete tasks."
            + ws.tooling_suffix()
            + "\n"
            "Respond with EXACTLY:\n"
            "### PLAN\n<3-6 sentences>\n"
            "### TASKS\n<3-5 bullet tasks>"
            + _format_rule("PLAN", "TASKS")
        )
        plan_msgs = [{"role": "system", "content": plan_sys}, {"role": "user", "content": full_problem}]
    plan_reply = _ws_chat(
        ws,
        "primary_plan",
        plan_msgs,
        role_routes,
        temperature=0.3,
        session_suffix=mgr_suffix,
    )
    if pinned_lead_kv:
        lead_history.append({"role": "assistant", "content": strip_think(plan_reply)[:6000]})
    psec = parse_sections(plan_reply)
    if "PLAN" not in psec or "TASKS" not in psec:
        ws.note_fallback("primary_plan")
    ws.write("plan.md", (psec.get("PLAN") or strip_think(plan_reply))[:MAX_PLAN_CHARS])
    tasks = parse_tasks(psec.get("TASKS", ""))
    if not tasks:
        tasks = [{"id": 1, "desc": "Implement and verify the complete solution", "status": "pending", "result": ""}]
    ws.write("tasks.json", json.dumps(tasks, indent=2))

    # 2. Ideation (prose only, anti-anchoring; skipped when folded into plan for lead_fleet/heterogeneous)
    if not skip_ideation:
        if ws.is_cancelled():
            return False, dict(initial_files or {}), "", initial_verify
        ideate_model = _resolve_route("ideation", role_routes).get("model", "unknown")
        _emit_progress(on_progress, f"[{ws.task_id}] ideation via {ideate_model}")
        ideate_sys = (
            "You are the FIRST WORKER (ideation only, NO code blocks). "
            "Identify the core constraints, pitfalls, and 2-3 concrete implementation angles.\n"
            "Respond with EXACTLY:\n"
            "### NOTES\n<concise technical analysis, prose only>\n"
            "### NEXT\n<bullet list of key checks or sub-steps>"
            + _format_rule("NOTES", "NEXT")
        )
        ideate_reply = _ws_chat(
            ws,
            "ideation",
            [
                {"role": "system", "content": ideate_sys},
                {"role": "user", "content": f"PROBLEM & CONTEXT:\n{full_problem}\n\nPLAN:\n{ws.read('plan.md')}"},
            ],
            role_routes,
            temperature=0.4,
        )
        isec = parse_sections(ideate_reply)
        if "NOTES" not in isec:
            ws.note_fallback("ideation")
        ws.append("notes.md", f"\n## ideation\n{strip_code(isec.get('NOTES') or strip_think(ideate_reply))[:6000]}\n")

    best_files: dict[str, str] = dict(initial_files or {})
    peer_audit_sandbox_files: dict[str, str] = {}
    required_repro_checks: dict[str, str] = shared_required_repros if shared_required_repros is not None else {}
    unresolved_evidence: list[str] = shared_unresolved_evidence if shared_unresolved_evidence is not None else []
    confirmed_open_failures: set[str] = set(required_repro_checks.keys())
    for rname, rsrc in required_repro_checks.items():
        peer_audit_sandbox_files[f"_peer_audit/{rname.lstrip('_')}"] = rsrc
    final_text = ""
    last_verify: dict[str, Any] | None = initial_verify
    base_worker_route = _resolve_route("worker", role_routes)
    base_worker_model = str(base_worker_route.get("model") or "unknown")
    base_worker_effort = str(worker_effort_override or base_worker_route.get("reasoning_effort") or "medium")

    def _check_required_repros(cand_files: dict[str, str]) -> tuple[bool, list[str]]:
        """Run every confirmed reproducer/oracle script against `cand_files` in an isolated snapshot."""
        if not required_repro_checks:
            return True, []
        failed_msgs: list[str] = []
        for sname, ssrc in list(required_repro_checks.items()):
            outcome, rv = _run_isolated_repro_script(
                workdir,
                cand_files,
                sname,
                ssrc,
                timeout_s=min(60, timeout_s),
                cancel_event=ws.cancel_event,
                is_existing_regression=True,
            )
            if outcome == "PROVEN_ASSERTION_BUG":
                out_snip = (rv.get("output") or "")[:500]
                failed_msgs.append(f"{sname}: {out_snip}")
            elif outcome == "INFRA_FAILURE":
                failed_msgs.append(f"{sname}: infra_failure ({(rv.get('output') or '')[:200]})")
            # INVALID_TEST is ignored as a broken test rather than blocking
        return (len(failed_msgs) == 0), failed_msgs

    def _run_lead_oracle_tests() -> None:
        """Let the Lead reuse its pinned KV prefix to emit held-out invariant tests while helpers draft."""
        if ws.is_cancelled() or not output_files:
            return
        oracle_instr = (
            "ROLE: LEAD ORACLE TESTS.\n"
            "Write ONE concise, strictly spec-compliant Python test script inside a ```python ... ``` block "
            "that imports the target module(s) from the current working directory (`sys.path.insert(0, os.getcwd())`) "
            "and tests 8-15 sharp edge-case invariants required by the spec (never assert unspecified behavior). "
            "Exit 0 on pass and raise AssertionError on any violation."
        )
        try:
            if pinned_lead_kv:
                o_msgs = [{"role": "system", "content": lead_pinned_sys}] + lead_history + [{"role": "user", "content": oracle_instr}]
            else:
                o_msgs = [
                    {"role": "system", "content": lead_pinned_sys},
                    {"role": "user", "content": f"PROBLEM & CONTEXT:\n{full_problem}\n\n{oracle_instr}"},
                ]
            o_reply = _ws_chat(
                ws,
                "lead_oracle",
                o_msgs,
                role_routes,
                temperature=0.2,
                session_suffix=mgr_suffix,
            )
            txt = strip_think(o_reply)
            m_code = re.search(r"```(?:python|py)?\s*\n(.*?)```", txt, re.DOTALL | re.IGNORECASE)
            code = (m_code.group(1) if m_code else "").strip()
            if code:
                try:
                    compile(code, "_lead_oracle_tests.py", "exec")
                except SyntaxError:
                    return
                op = ws.dir / "peer_audit" / "lead_oracle_tests.py"
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(code, encoding="utf-8")
                peer_audit_sandbox_files["_peer_audit/lead_oracle_tests.py"] = code
                # Stage as advisory evidence for white-box auditor & Round 2 review (NEVER hard-block PASS on
                # an unconfirmed blind LLM test — live testing showed blind tests can self-contradict!).
                _emit_progress(on_progress, f"[{ws.task_id}] lead oracle suite ready (_peer_audit/lead_oracle_tests.py)")
        except Exception as exc:
            _emit_progress(on_progress, f"[{ws.task_id}] lead oracle skipped: {str(exc)[:140]}")

    def _run_one_worker(
        iter_idx: int,
        branch_idx: int,
        next_instr: str,
        fresh_blind: bool,
        branch_model: str | None = None,
        branch_cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        eff_cancel = branch_cancel if branch_cancel is not None else ws.cancel_event
        if eff_cancel is not None and eff_cancel.is_set():
            return {"branch": branch_idx, "model": branch_model or base_worker_model, "cutoff": False, "notes": "", "next": "", "status": "cancelled", "files": {}, "answer": "", "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}}
        suffix = f"wrk{branch_idx}" if (pin_slot_sessions and branch_idx == 1) else f"w{iter_idx}b{branch_idx}"
        eff_model = branch_model or base_worker_model
        eff_routes = role_routes
        if branch_model and branch_model != base_worker_model:
            eff_routes = dict(role_routes)
            eff_routes["worker"] = build_role_route(branch_model, base_worker_effort, "worker")

        m_ctx = cat.ctx_of(eff_model, 131072)
        inline_cap = 4000 if m_ctx <= 65536 else 24000

        w_sys = (
            "You are a FRESH-CONTEXT WORKER executing one focused task. "
            "Produce complete, verified outputs."
            + ws.tooling_suffix()
            + "\n\n"
            + _output_contract(output_files)
        )
        if fresh_blind:
            w_user = (
                f"PROBLEM & CONTEXT:\n{full_problem}\n\n"
                f"INDEPENDENT FRESH APPROACH: solve this directly from scratch without relying on prior attempts.\n"
                f"SPECIFIC FOCUS:\n{next_instr}"
            )
            if last_verify and last_verify.get("ran") and not last_verify.get("passed"):
                w_user += f"\n\nNOTE ON PREVIOUS VERIFY FAILURE:\n{last_verify.get('output', '')[:2000]}"
        else:
            w_user = _ledger_prompt(ws, full_problem, best_files, last_verify, inline_file_cap=inline_cap) + f"\n\nASSIGNED TASK:\n{next_instr}"

        if _worker_tools_enabled(ws, model=eff_model):
            w_route = _resolve_route("worker", eff_routes)
            tr = _execute_tool_worker_attempt(
                ws,
                role=f"worker:{iter_idx}.{branch_idx}",
                model=eff_model,
                route=w_route,
                workdir=workdir,
                output_files=output_files,
                verify_cmd=verify_cmd,
                system_intro="You are a FRESH-CONTEXT WORKER executing one focused task.",
                user_prompt=w_user,
                temperature=0.2 if not fresh_blind else 0.35,
                session_suffix=suffix,
                timeout_s=timeout_s,
                max_rounds=worker_max_rounds,
                cancel_event=eff_cancel,
                on_progress=on_progress,
                seed_files=(best_files if (not fresh_blind and best_files) else None),
                readonly_seed_files=(peer_audit_sandbox_files if peer_audit_sandbox_files else None),
            )
            return {
                "branch": branch_idx,
                "model": eff_model,
                "cutoff": False,
                "notes": tr["notes"],
                "next": "",
                "status": tr["status"],
                "files": tr["files"],
                "answer": tr["answer"],
                "verify": tr["verify"],
            }

        meta: dict[str, Any] = {}
        reply = _ws_chat(
            ws,
            f"worker:{iter_idx}.{branch_idx}",
            [{"role": "system", "content": w_sys}, {"role": "user", "content": w_user}],
            eff_routes,
            temperature=0.2 if not fresh_blind else 0.35,
            session_suffix=suffix,
            meta=meta,
            cancel_event=eff_cancel,
        )
        if (eff_cancel is not None and eff_cancel.is_set()) or meta.get("cancelled"):
            return {"branch": branch_idx, "model": eff_model, "cutoff": False, "notes": "", "next": "", "status": "cancelled", "files": {}, "answer": "", "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"}}
        sec = parse_sections(reply)
        cand = parse_file_blocks(reply, output_files) if output_files else {}
        if meta.get("finish_reason") == "length" and not cand and output_files:
            cutoff_m = _resolve_route("cutoff_summary", eff_routes).get("model", cat.default_model_for_node("m5_pro"))
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] round {iter_idx} branch {branch_idx} ({eff_model}) ran out of context -> cutoff summary via {cutoff_m}",
            )
            cut_summary = _cutoff_summarize(ws, eff_routes, next_instr, reply)
            return {
                "branch": branch_idx,
                "model": eff_model,
                "cutoff": True,
                "notes": cut_summary,
                "files": {},
                "answer": "",
                "status": "progress",
                "verify": {"ran": True, "passed": False, "returncode": 1, "output": f"Worker hit token limit: {cut_summary}"},
            }

        ver = (
            _evaluate_candidate(workdir, cand, verify_cmd, timeout_s, output_files, lock=verify_lock, cancel_event=eff_cancel)
            if output_files
            else (
                _evaluate_candidate(workdir, {}, verify_cmd, timeout_s, [], lock=verify_lock, cancel_event=eff_cancel)
                if verify_cmd
                else {"ran": False, "passed": True, "output": ""}
            )
        )
        return {
            "branch": branch_idx,
            "model": eff_model,
            "cutoff": False,
            "notes": (sec.get("NOTES") or "")[:3000],
            "next": (sec.get("NEXT") or "")[:1000],
            "status": (sec.get("STATUS") or "progress").strip().lower(),
            "files": cand,
            "answer": sec.get("ANSWER") or (strip_think(reply) if not output_files else ""),
            "verify": ver,
        }

    # 2b. Optional parallel non-gating adversarial test board (wrapped in try/finally to guarantee zero leaked threads!)
    bg_test_board: SwarmBoard | None = None
    bg_test_cancel: threading.Event | None = None
    bg_test_stop_link: Callable[[], None] | None = None
    bg_test_pool: ThreadPoolExecutor | None = None
    bg_test_futs: set[Any] = set()
    bg_oracle_fut: Any = None
    bg_test_staged = False
    bg_test_evaluated = False
    auditor_ran = False

    def _teardown_bg_test_board(reason: str) -> None:
        if bg_test_cancel is not None:
            bg_test_cancel.set()
        if bg_test_stop_link is not None:
            bg_test_stop_link()
        if bg_test_pool is not None:
            bg_test_pool.shutdown(wait=False, cancel_futures=True)
        if bg_test_board is not None:
            try:
                bg_test_board.close(reason)
            except Exception:
                pass

    def _harvest_bg_test_board(cand_files: dict[str, str], winner_model: str, *, evaluate_against_cand: bool = True) -> tuple[int, int]:
        """Harvest parallel test board scripts (works after BOTH passing and failing Round 1!)."""
        nonlocal bg_test_staged, bg_test_evaluated
        if bg_test_board is None or bg_test_evaluated:
            return 0, 0
        if not evaluate_against_cand and bg_test_staged:
            return 0, 0
        if not bg_test_staged:
            if bg_test_futs:
                wait(bg_test_futs, timeout=max(1.0, float(test_board_grace_s)))
            _teardown_bg_test_board("harvested")
            bg_test_staged = True
        discovered = _discover_peer_test_scripts(bg_test_board, output_files)
        if not discovered:
            if evaluate_against_cand:
                bg_test_evaluated = True
            return 0, 0
        if not evaluate_against_cand or not cand_files:
            # Round 1 failed smoke: stage all valid peer tests so Round 2 has them immediately!
            staged_names = []
            for ref, src in discovered:
                fname = ref.replace("/", "_")
                audit_p = ws.dir / "peer_audit" / fname
                audit_p.parent.mkdir(parents=True, exist_ok=True)
                audit_p.write_text(src, encoding="utf-8")
                sbx_rel = f"_peer_audit/{fname}"
                peer_audit_sandbox_files[sbx_rel] = src
                staged_names.append(sbx_rel)
            if staged_names:
                ws.append(
                    "notes.md",
                    "\n## parallel test board harvested after failed Round 1\n"
                    + "\n".join(f"- Staged `{p}` in sandbox for Round 2" for p in staged_names)
                    + "\n",
                )
            return 0, len(discovered)

        bg_test_evaluated = True
        lead_probe = [{"seat": "lead", "branch": 1, "model": winner_model, "files": cand_files}]
        _evaluate_peer_cross_tests(workdir, bg_test_board, lead_probe, output_files)
        pc = lead_probe[0].get("peer_cross") or {}
        p_ok = int(pc.get("passed") or 0)
        p_tot = int(pc.get("total") or 0)
        fails = list(pc.get("fail_snippets") or [])
        failed_refs = set(pc.get("failed_refs") or [])
        _emit_progress(
            on_progress,
            f"[{ws.task_id}] parallel test board harvested: {p_ok}/{p_tot} peer test files passed against candidate",
        )
        if p_tot > 0:
            verdict = _triage_test_board_with_decision(
                ws, p_ok, p_tot, fails, gate_model=test_board_decision_model or ""
            )
            report_lines = [
                f"\n## parallel test board report ({p_ok}/{p_tot} passed, ps5_triage={verdict})"
            ]
            for ref, _ in discovered:
                src = bg_test_board.get_shared_file_content(ref) or ""
                if ref in failed_refs:
                    fname = ref.replace("/", "_")
                    audit_p = ws.dir / "peer_audit" / fname
                    audit_p.parent.mkdir(parents=True, exist_ok=True)
                    audit_p.write_text(src, encoding="utf-8")
                    sbx_rel = f"_peer_audit/{fname}"
                    peer_audit_sandbox_files[sbx_rel] = src
                    report_lines.append(f"- FAILED `{ref}` (available inside your sandbox at `{sbx_rel}`)")
                    # Opus #1 / Gemini B1: Blind 35B peer tests are ADVISORY evidence only!
                    # Never promote unconfirmed blind 35B peer tests into hard required_repro_checks;
                    # only white-box auditor-proven repros (_auditor_repro.py) or unanimous consensus hard-gate PASS.
                    if verdict == "audit_with_lead":
                        ev_tag = f"peer_test:{ref}"
                        if ev_tag not in unresolved_evidence:
                            unresolved_evidence.append(ev_tag)
            for sn in fails[:8]:
                report_lines.append(f"  detail: {sn}")
            report_lines.append(
                "NOTE FOR LEAD MANAGER: Inspect these advisory peer-reported failures against the exact spec. "
                "Fix real bugs; ignore any buggy/over-strict peer test assertion."
            )
            ws.append("notes.md", "\n".join(report_lines) + "\n")
        return p_ok, p_tot

    try:
        if test_board_pool and output_files:
            tb_models: list[str] = []
            if test_board_pool:
                tb_cfg = _configure_test_board_with_decision(
                    ws, full_problem, len(test_board_pool), gate_model=test_board_decision_model or ""
                )
                tb_models = list(test_board_pool)[: int(tb_cfg["active_peers"])]
                tb_seats = [f"tester-{i + 1}" for i in range(len(tb_models))]
                bg_test_board = SwarmBoard(
                    task_id=ws.task_id,
                    seats=tb_seats,
                    journal_path=ws.dir / "test_board_journal.jsonl",
                    max_posts_per_seat=3,
                    max_msg_len=500,
                )
                bg_test_cancel, bg_test_stop_link = _link_cancel_event(ws.cancel_event)
                plan_snap = ws.read("plan.md")[:2500]
                notes_snap = ws.read("notes.md")[:2500]
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] launching parallel test board ({len(tb_models)} peers, mode={tb_cfg['focus_mode']}): {_summarize_pool(tb_models)}",
                )

                def _run_bg_tester(idx: int, seat: str, tmodel: str) -> None:
                    is_frontier_peer = cat.rank_of(tmodel) >= 4
                    peer_ctx = cat.ctx_of(tmodel, 65536)
                    spec_cap = min(120000, max(6000, int(peer_ctx * 0.45)))
                    if is_frontier_peer:
                        slice_name = "deep_invariants"
                        slice_guide = (
                            "You are the frontier deep-invariant adversarial spec auditor. Focus on subtle algorithmic "
                            "invariants, multi-step state-machine / timing permutations, proof minimality, "
                            "negative rejection checks, and worst-case performance traps strictly required by the spec. "
                            "Do NOT implement a full reference module; write and publish `deep_invariants_tests.py` "
                            "via `share_file` directly so the lead receives it on time."
                        )
                        t_route = build_role_route(tmodel, frontier_test_effort, "worker")
                        t_timeout = min(120, timeout_s)
                    else:
                        slice_name, slice_guide = _TEST_BOARD_SLICES[idx % len(_TEST_BOARD_SLICES)]
                        t_route = build_role_route(tmodel, test_board_effort, "worker")
                        t_timeout = min(60, timeout_s)
                    t_sys = (
                        f"You are adversarial test specialist `{seat}` on a parallel adversarial test board "
                        f"(focus slice: `{slice_name}`). Do NOT implement the target module. "
                        f"{slice_guide}\n"
                        f"Write ONE clean, self-contained Python test file named `{slice_name}_tests.py` importing "
                        f"the target module from current directory (`sys.path.insert(0, os.getcwd())`), testing 10-20 "
                        f"sharp, strictly-spec-compliant assertions (exit non-zero on any failure, never guess ambiguous "
                        f"behavior outside the spec), then publish it via `share_file('{slice_name}_tests.py', ...)` "
                        f"and post a 1-line summary on the board."
                    )
                    t_prompt = (
                        f"PROBLEM SPEC:\n{full_problem[:spec_cap]}\n\n"
                        f"LEAD PLAN:\n{plan_snap}\n\n"
                        f"IDEATION NOTES:\n{notes_snap}\n\n"
                        f"YOUR SLICE: `{slice_name}` — {slice_guide}\n"
                        f"Publish `{slice_name}_tests.py` via `share_file` quickly and concisely."
                    )
                    try:
                        _execute_tool_worker_attempt(
                            ws,
                            role=f"test_board:{seat}",
                            model=tmodel,
                            route=t_route,
                            workdir=workdir,
                            output_files=[],
                            verify_cmd=None,
                            system_intro=t_sys,
                            user_prompt=t_prompt,
                            temperature=0.3,
                            session_suffix=f"tb_{seat}",
                            timeout_s=t_timeout,
                            max_rounds=0,
                            cancel_event=bg_test_cancel,
                            on_progress=on_progress,
                            board=bg_test_board,
                            seat=seat,
                            max_wakes=0,
                        )
                    except Exception as exc:
                        _emit_progress(on_progress, f"[{ws.task_id}] test_board {seat} error (non-blocking): {str(exc)[:140]}")

            n_bg_workers = len(tb_models)
            if n_bg_workers > 0:
                bg_test_pool = ThreadPoolExecutor(max_workers=n_bg_workers)
                for i in range(len(tb_models)):
                    bg_test_futs.add(bg_test_pool.submit(_run_bg_tester, i, f"tester-{i + 1}", tb_models[i]))

        # 3. Manager <-> fresh worker loop
        raw_pool_base = list(worker_pool) if worker_pool else None
        repairer = repair_model or plan_model
        last_passed_candidate: tuple[dict[str, str], str, dict[str, Any]] | None = None
        prev_next_instr: str | None = None
        lead_node = cat.node_of(plan_model)
        eff_max_iters = max(1, int(max_iters))
        # By default the last round is not audited: only the finalizer could still act on what the audit finds
        rounds_to_audit = audit_rounds or range(1, eff_max_iters)

        for it in range(1, eff_max_iters + 1):
            if ws.is_cancelled():
                return False, best_files, final_text, last_verify

            # Per-round worker pool selection: escalate to the repairer (the Lead by default) on Round >= escalate_worker_to_lead_on_round
            # and filter out any worker whose context window cannot fit the current rendered ledger!
            if escalate_worker_to_lead_on_round > 0 and it >= escalate_worker_to_lead_on_round:
                round_worker_pool: list[str] | None = [repairer]
            elif raw_pool_base:
                cur_ledger_preview = _ledger_prompt(ws, full_problem, best_files, last_verify, inline_file_cap=4000)
                cur_toks = max(1, len(cur_ledger_preview) // 3)
                fitting = [
                    wm for wm in raw_pool_base
                    if cur_toks + MIN_ANSWER_ROOM <= cat.ctx_of(wm, 131072)
                ]
                round_worker_pool = fitting if fitting else [plan_model]
            else:
                round_worker_pool = None

            wrk_label = _summarize_pool(round_worker_pool) if round_worker_pool else base_worker_model
            mgr_route = _resolve_route("primary_manage", role_routes)
            mgr_model = str(mgr_route.get("model", "unknown"))
            branch_count = len(round_worker_pool) if round_worker_pool else max(1, int(parallel_workers))
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] round {it}/{eff_max_iters}: manager ({mgr_model}) -> {branch_count} worker(s) ({wrk_label})",
            )
            review_rule = (
                " Passing a smoke/sample verify command is necessary but NOT sufficient: once a candidate passes smoke, "
                "audit CURRENT CANDIDATE FILE line-by-line against EVERY requirement and subtle edge case in PROBLEM & CONTEXT. "
                "Only set status='done' after all confirmed tests/reproducers pass; otherwise set status='continue' and "
                "dispatch a fresh worker to fix specific edge cases."
                if manager_decides_done
                else ""
            )
            use_json = bool(mgr_route.get("response_format"))
            if use_json:
                mgr_role_instr = (
                    "You are the PRIMARY MANAGER coordinating fresh workers.\n"
                    "Review the ledger and latest verification output. "
                    "Return JSON matching the schema: status='done' ONLY if the solution is complete and passed ALL verification & reproducer checks, "
                    "otherwise status='continue' with a sharp, concrete 'next' instruction for the next fresh worker."
                    + review_rule
                )
            else:
                mgr_role_instr = (
                    "You are the PRIMARY MANAGER coordinating fresh workers.\n"
                    "Review the ledger and latest verification output." + review_rule + " Respond with EXACTLY:\n"
                    "### STATUS\ndone | continue\n"
                    "### NEXT\n<concrete next instruction for a fresh worker>\n"
                    "### TASKS\n<updated bullet list with [done] or [todo]>"
                    + _format_rule("STATUS", "NEXT", "TASKS")
                )
            if pinned_lead_kv and mgr_model == plan_model and cat.slots_of(plan_model) == 1:
                delta_ledger = _ledger_prompt(ws, "(see PROBLEM & CONTEXT above)", best_files, last_verify)
                mgr_msgs = (
                    [{"role": "system", "content": lead_pinned_sys}]
                    + lead_history
                    + [{"role": "user", "content": f"{delta_ledger}\n\n{mgr_role_instr}"}]
                )
            else:
                mgr_msgs = [
                    {"role": "system", "content": mgr_role_instr},
                    {"role": "user", "content": _ledger_prompt(ws, full_problem, best_files, last_verify)},
                ]
            mgr_reply = _ws_chat(
                ws,
                "primary_manage",
                mgr_msgs,
                role_routes,
                temperature=0.2,
                session_suffix=mgr_suffix,
            )

            mgr_status = "continue"
            next_instr = "Implement the complete solution and fix any verification failures."
            parsed_ok = False
            if use_json:
                try:
                    j = json.loads(strip_think(mgr_reply))
                    mgr_status = str(j.get("status", "continue")).lower()
                    next_instr = str(j.get("next", next_instr)).strip() or next_instr
                    if isinstance(j.get("tasks"), list) and j["tasks"]:
                        tasks = [
                            {"id": i + 1, "desc": str(t.get("desc", "")), "status": str(t.get("status", "todo")), "result": ""}
                            for i, t in enumerate(j["tasks"][:MAX_TASKS])
                        ]
                        ws.write("tasks.json", json.dumps(tasks, indent=2))
                    parsed_ok = True
                except Exception:
                    pass
            if not parsed_ok:
                msec = parse_sections(mgr_reply)
                if "STATUS" not in msec and "NEXT" not in msec:
                    ws.note_fallback("primary_manage")
                st_raw = (msec.get("STATUS") or "").strip().lower()
                mgr_status = "done" if st_raw.startswith("done") else "continue"
                if msec.get("NEXT"):
                    next_instr = msec["NEXT"].strip()
                if msec.get("TASKS"):
                    tasks = parse_tasks(msec["TASKS"])
                    ws.write("tasks.json", json.dumps(tasks, indent=2))

            if mgr_status == "done" and not confirmed_open_failures and (
                (last_verify and last_verify.get("passed"))
                or (not verify_cmd and (best_files or final_text.strip()))
            ):
                # Re-verify required_repro_checks before accepting done!
                repro_ok, repro_fails = _check_required_repros(best_files) if best_files else (True, [])
                if repro_ok:
                    _teardown_bg_test_board("solved")
                    return True, best_files, final_text or ws.read("notes.md")[-2000:], last_verify
                confirmed_open_failures.update(repro_fails)
                ws.append("notes.md", "\n## blocked premature done (repro failed)\n" + "\n".join(repro_fails) + "\n")

            if manager_decides_done and prev_next_instr is not None and next_instr.strip().lower() == prev_next_instr:
                _emit_progress(on_progress, f"[{ws.task_id}] manager repeated identical task at round {it}; stopping")
                break
            prev_next_instr = next_instr.strip().lower()

            # Dispatch 1 or N parallel fresh-perspective workers
            n_branches = len(round_worker_pool) if round_worker_pool else max(1, int(parallel_workers))
            has_lead_in_pool = bool(round_worker_pool and any(m == plan_model for m in round_worker_pool))
            results: list[dict[str, Any]] = []
            winner: dict[str, Any] | None = None
            if n_branches == 1:
                try:
                    r0 = _run_one_worker(it, 1, next_instr, fresh_blind=False, branch_model=round_worker_pool[0] if round_worker_pool else None)
                except Exception as exc:
                    _emit_progress(on_progress, f"[{ws.task_id}] worker branch 1 raised: {str(exc)[:180]}")
                    r0 = None
                if ws.is_cancelled():
                    return False, best_files, final_text, last_verify
                if r0 is not None:
                    results.append(r0)
                    if r0["verify"].get("passed") and (r0["files"] or not output_files):
                        winner = r0
            else:
                round_cancel, stop_link = _link_cancel_event(ws.cancel_event)
                pool = ThreadPoolExecutor(max_workers=n_branches)
                try:
                    pending = {
                        pool.submit(
                            _run_one_worker,
                            it,
                            b,
                            next_instr,
                            fresh_blind=(b > 1),
                            branch_model=round_worker_pool[b - 1] if round_worker_pool else None,
                            branch_cancel=round_cancel,
                        )
                        for b in range(1, n_branches + 1)
                    }
                    while pending:
                        if ws.is_cancelled():
                            round_cancel.set()
                            pool.shutdown(wait=False, cancel_futures=True)
                            return False, best_files, final_text, last_verify

                        done_futs, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                        for f in done_futs:
                            try:
                                r = f.result()
                            except Exception as exc:
                                _emit_progress(on_progress, f"[{ws.task_id}] worker branch error (continuing): {str(exc)[:180]}")
                                continue
                            results.append(r)
                            if r["verify"].get("passed") and (r["files"] or not output_files):
                                # Never let a fast helper cancel/preempt the lead unless it passes confirmed tests (or lead_only_winners is False and no lead is racing)!
                                is_lead_branch = (r.get("model") == plan_model)
                                can_preempt = True
                                if (lead_only_winners or has_lead_in_pool) and not is_lead_branch:
                                    if bg_oracle_fut is not None and not bg_oracle_fut.done():
                                        can_preempt = False
                                    elif required_repro_checks:
                                        ok_rep, _ = _check_required_repros(r["files"])
                                        can_preempt = ok_rep
                                    else:
                                        # Let lead finish so weaker smoke pass can't beat the lead!
                                        can_preempt = False
                                if can_preempt:
                                    winner = r
                                    round_cancel.set()
                                    pool.shutdown(wait=False, cancel_futures=True)
                                    pending = set()
                                    break
                finally:
                    round_cancel.set()
                    stop_link()
                    pool.shutdown(wait=False, cancel_futures=True)
                if ws.is_cancelled():
                    return False, best_files, final_text, last_verify
                if not results:
                    # All parallel helper branches raised (Opus B8): fall back to lead instead of failing!
                    _emit_progress(on_progress, f"[{ws.task_id}] all parallel branches raised at round {it}; retrying on lead {plan_model}")
                    ws.append("notes.md", f"\n## iter {it}\nAll parallel helper branches raised; escalating to lead {plan_model}.\n")
                    if round_worker_pool != [plan_model]:
                        raw_pool_base = [plan_model]
                        repairer = plan_model
                    continue

                results.sort(key=lambda r: r["branch"])
                # Pick best passing candidate if no branch preempted early (prefer lead branch, then verified repro pass!)
                if winner is None:
                    passing_cands = [r for r in results if r["verify"].get("passed") and (r["files"] or not output_files)]
                    if passing_cands:
                        # Prefer lead branch first if lead passed
                        lead_pass = [r for r in passing_cands if r.get("model") == plan_model]
                        winner = lead_pass[0] if lead_pass else passing_cands[0]

            # Wait briefly for lead oracle tests before grading Round 1 winner!
            if bg_oracle_fut is not None:
                try:
                    bg_oracle_fut.result(timeout=min(45.0, float(timeout_s)))
                except Exception:
                    pass
                bg_oracle_fut = None

            # Check if any branch passed verification!
            if winner is not None:
                if winner["verify"].get("ran"):
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] round {it} branch {winner['branch']} ({winner.get('model', base_worker_model)}) "
                        f"verify PASSED ({winner['verify'].get('elapsed_s', 0)}s)",
                    )
                cand_files = dict(winner["files"] or {})
                # Mandatory check against all confirmed reproducers/oracle tests (Opus B3, Astra B2, Gemini B9)!
                repro_ok, repro_fails = _check_required_repros(cand_files) if cand_files else (True, [])
                if not repro_ok:
                    confirmed_open_failures.update(repro_fails)
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] round {it} passed smoke but FAILED {len(repro_fails)} confirmed reproducer(s) -> rejecting PASS",
                    )
                    ws.append(
                        "notes.md",
                        f"\n## iter {it} REJECTED (failed confirmed reproducers)\n" + "\n".join(f"- {m}" for m in repro_fails) + "\n",
                    )
                    if cand_files:
                        best_files = cand_files
                        ws.save_candidate(best_files)
                    last_verify = {
                        "ran": True,
                        "passed": False,
                        "returncode": 1,
                        "output": "Passed verify_cmd but failed confirmed reproducers:\n" + "\n".join(repro_fails),
                    }
                    continue

                # Candidate passed verify_cmd AND all existing confirmed reproducers!
                confirmed_open_failures.clear()
                if cand_files:
                    best_files = cand_files
                    ws.save_candidate(best_files)
                if winner["notes"]:
                    ws.append("notes.md", f"\n## iter {it} (branch {winner['branch']} PASSED)\n{winner['notes']}\n")
                final_text = winner["answer"] or winner["notes"] or "Passed verification."
                last_verify = winner["verify"]
                last_passed_candidate = (dict(best_files), final_text, last_verify)
                if not manager_decides_done:
                    _teardown_bg_test_board("solved")
                    return True, best_files, final_text, winner["verify"]

                # Harvest parallel test board scripts once after first passing candidate (advisory evidence only!)
                _harvest_bg_test_board(best_files, str(winner.get("model", base_worker_model)), evaluate_against_cand=True)

                # Optional white-box adversarial code audit (isolated snapshot + bounded rounds + ALL_CLEAR parsing!)
                auditor_all_clear = False
                if auditor_model and not auditor_ran and it in rounds_to_audit and best_files and not ws.is_cancelled():
                    auditor_ran = True
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] launching white-box adversarial code audit via {auditor_model} (effort={auditor_effort})",
                    )
                    aud_route = build_role_route(auditor_model, auditor_effort, "worker")
                    aud_ro_files = dict(best_files)
                    aud_ro_files.update(peer_audit_sandbox_files)
                    peer_list_note = (
                        "Failing peer test files staged read-only in your sandbox:\n"
                        + "\n".join(f"- {k}" for k in sorted(peer_audit_sandbox_files.keys()))
                        if peer_audit_sandbox_files
                        else "No failing peer test files were staged."
                    )
                    aud_sys = (
                        "You are an independent WHITE-BOX ADVERSARIAL CODE AUDITOR (frontier peer reviewer). "
                        "Do NOT edit or rewrite the target implementation file(s). Your job:\n"
                        "1. Audit the Round 1 implementation line-by-line against EVERY invariant, edge case, "
                        "timing/ordering rule, algorithmic complexity requirement, and negative rejection case in the spec.\n"
                        "2. Audit any failing peer test files under `_peer_audit/`: if a peer test contradicts the spec, "
                        "explicitly list `INVALID_PEER_TEST: <path> — <exact reason>`.\n"
                        "3. For EVERY genuine spec violation, write ONE self-contained Python reproducer `_auditor_repro.py` "
                        "that imports the target module and FAILS with AssertionError on the current implementation.\n"
                        "4. If the implementation has ZERO genuine spec bugs, write `VERDICT: ALL_CLEAR` and do not write `_auditor_repro.py`."
                    )
                    aud_prompt = (
                        f"PROBLEM & SPEC:\n{full_problem}\n\n"
                        f"TARGET FILES STAGED IN SANDBOX (read-only audit, do NOT edit them):\n"
                        + "\n".join(f"- {k}" for k in sorted(best_files.keys()))
                        + f"\n\n{peer_list_note}\n\n"
                        f"LATEST LEDGER NOTES:\n{ws.read('notes.md')[-4000:]}\n\n"
                        "Inspect the implementation carefully, triage any `_peer_audit/` failures, and if you find any real spec bugs, "
                        "write & verify `_auditor_repro.py` and summarize each proven bug."
                    )
                    try:
                        eff_aud_rounds = int(auditor_max_rounds) if int(auditor_max_rounds) > 0 else 6
                        aud_res = _execute_tool_worker_attempt(
                            ws,
                            role="adversarial_auditor",
                            model=auditor_model,
                            route=aud_route,
                            workdir=workdir,
                            output_files=[],
                            verify_cmd=None,
                            system_intro=aud_sys,
                            user_prompt=aud_prompt,
                            temperature=0.25,
                            session_suffix="auditor",
                            timeout_s=min(120, timeout_s),
                            max_rounds=eff_aud_rounds,
                            cancel_event=ws.cancel_event,
                            on_progress=on_progress,
                            force_tool_mode="python",
                            readonly_seed_files=aud_ro_files,
                        )
                        aud_summary = (aud_res.get("answer") or aud_res.get("notes") or "").strip()
                        aud_files = aud_res.get("files") or {}
                        repro_src = aud_files.get("_auditor_repro.py") or aud_files.get("_audit_repro.py")
                        if not repro_src:
                            for afn, asrc in aud_files.items():
                                if afn.endswith(".py") and asrc and asrc.strip():
                                    repro_src = asrc
                                    break
                        repro_outcome = "NO_REPRO"
                        repro_out = ""
                        if repro_src and repro_src.strip():
                            repro_outcome, rv = _run_isolated_repro_script(
                                workdir,
                                best_files,
                                "_auditor_repro.py",
                                repro_src,
                                timeout_s=min(60, timeout_s),
                                cancel_event=ws.cancel_event,
                            )
                            repro_out = (rv.get("output") or "")[:2000]
                            if repro_outcome == "PROVEN_ASSERTION_BUG":
                                aud_p = ws.dir / "peer_audit" / "auditor_repro.py"
                                aud_p.parent.mkdir(parents=True, exist_ok=True)
                                aud_p.write_text(repro_src, encoding="utf-8")
                                peer_audit_sandbox_files["_peer_audit/auditor_repro.py"] = repro_src
                                required_repro_checks["_auditor_repro.py"] = repro_src
                                confirmed_open_failures.add("_auditor_repro.py")
                                _emit_progress(
                                    on_progress,
                                    f"[{ws.task_id}] frontier white-box auditor PROVED assertion bug -> staged _peer_audit/auditor_repro.py",
                                )
                            else:
                                _emit_progress(
                                    on_progress,
                                    f"[{ws.task_id}] frontier white-box auditor repro classified as {repro_outcome} (not a proven bug)",
                                )
                        else:
                            if re.search(r"VERDICT\s*:\s*ALL_CLEAR", aud_summary, re.IGNORECASE):
                                auditor_all_clear = True
                                confirmed_open_failures.clear()
                                unresolved_evidence.clear()
                            _emit_progress(
                                on_progress,
                                f"[{ws.task_id}] frontier white-box auditor finished ({'ALL_CLEAR' if auditor_all_clear else 'no reproducer'})",
                            )
                        aud_lines = [
                            f"\n## Frontier White-Box Adversarial Audit ({'PROVEN BUGS' if repro_outcome == 'PROVEN_ASSERTION_BUG' else repro_outcome})"
                        ]
                        if repro_outcome == "PROVEN_ASSERTION_BUG":
                            aud_lines.append(
                                "- VERIFIED FAILING REPRODUCER staged in your sandbox at `_peer_audit/auditor_repro.py` "
                                "(run `PYTHONPATH=.:$PYTHONPATH python3 _peer_audit/auditor_repro.py` and fix every real spec violation)."
                            )
                            if repro_out:
                                aud_lines.append(f"  repro failure:\n{repro_out}")
                        if aud_summary:
                            aud_lines.append(aud_summary[:3500])
                        ws.append("notes.md", "\n".join(aud_lines) + "\n")
                    except Exception as exc:
                        _emit_progress(on_progress, f"[{ws.task_id}] frontier white-box auditor error (non-blocking): {str(exc)[:140]}")

                if auditor_all_clear and not confirmed_open_failures:
                    _teardown_bg_test_board("solved")
                    return True, best_files, final_text, winner["verify"]

                if it < eff_max_iters:
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] round {it} passed verify; handing back to GVS5H manager for audit/done decision",
                    )
                    continue

                # Final iteration: NEVER return PASS if confirmed failures remain open! (Opus B1, Astra B2)
                if confirmed_open_failures:
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] final round {it} blocked PASS due to {len(confirmed_open_failures)} unresolved failure(s)",
                    )
                    last_verify = {
                        "ran": True,
                        "passed": False,
                        "returncode": 1,
                        "output": f"Blocked PASS on final round due to unresolved failures: {sorted(confirmed_open_failures)}",
                    }
                    break
                return True, best_files, final_text, winner["verify"]

            # Round failed verify_cmd -> harvest peer tests now so Round 2 has them! (Opus B2)
            if bg_test_board is not None and not bg_test_evaluated:
                _harvest_bg_test_board({}, base_worker_model, evaluate_against_cand=False)

            # Guard empty results when single-branch helper raised (Astra #6 IndexError fix!)
            if not results:
                _emit_progress(on_progress, f"[{ws.task_id}] round {it} produced no worker results; retrying on lead {plan_model}")
                ws.append("notes.md", f"\n## iter {it}\nWorker raised before producing output; escalating to lead {plan_model}.\n")
                if round_worker_pool != [plan_model]:
                    raw_pool_base = [plan_model]
                    repairer = plan_model
                continue

            # Record feedback from best non-passing attempt for next fresh worker
            chosen = next((r for r in results if r["files"]), results[0])
            if chosen["files"]:
                best_files = chosen["files"]
                ws.save_candidate(best_files)
            if chosen["answer"]:
                final_text = chosen["answer"]
            last_verify = chosen["verify"]
            if last_verify and last_verify.get("ran"):
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] round {it} verify FAILED (rc={last_verify.get('returncode')}, {last_verify.get('elapsed_s', 0)}s)",
                )

            for r in results:
                tag = f"iter {it} branch {r['branch']}"
                note_body = r["notes"] or "(no notes)"
                ver_out = (r["verify"].get("output") or "")[:1500]
                ws.append("notes.md", f"\n## {tag}\n{note_body}\nVERIFY: {ver_out}\n")

            if not verify_cmd and (best_files or final_text.strip()) and chosen.get("status") == "solved":
                return True, best_files, final_text, last_verify
    finally:
        _teardown_bg_test_board("finished")

    # Only return last_passed_candidate if ZERO confirmed failures remain open (fixes Astra B2 false success!)
    if last_passed_candidate is not None and not confirmed_open_failures:
        p_files, p_text, p_ver = last_passed_candidate
        repro_ok, _ = _check_required_repros(p_files) if p_files else (True, [])
        if repro_ok:
            if p_files:
                ws.save_candidate(p_files)
            return True, p_files, p_text, p_ver

    # 4. Finalize pass if still unpassed and we have notes
    if ws.is_cancelled():
        return False, best_files, final_text, last_verify

    fin_route = _resolve_route("finalize", role_routes)
    fin_model = fin_route.get("model", "unknown")
    _emit_progress(on_progress, f"[{ws.task_id}] finalize pass via {fin_model}")
    if _worker_tools_enabled(ws, model=str(fin_model)):
        tr = _execute_tool_worker_attempt(
            ws,
            role="finalize",
            model=str(fin_model),
            route=fin_route,
            workdir=workdir,
            output_files=output_files,
            verify_cmd=verify_cmd,
            system_intro="You are the FINALIZER. Synthesize the best verified findings from the ledger and fix the remaining failure.",
            user_prompt=_ledger_prompt(ws, full_problem, best_files, last_verify),
            temperature=0.2,
            session_suffix=mgr_suffix or "fin",
            timeout_s=timeout_s,
            max_rounds=worker_max_rounds,
            cancel_event=ws.cancel_event,
            on_progress=on_progress,
            seed_files=(best_files or None),
            readonly_seed_files=(peer_audit_sandbox_files if peer_audit_sandbox_files else None),
        )
        if tr["files"]:
            best_files = tr["files"]
            ws.save_candidate(best_files)
        last_verify = tr["verify"]
        if last_verify and last_verify.get("ran"):
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] finalize verify {'PASSED' if last_verify.get('passed') else 'FAILED'} "
                f"(rc={last_verify.get('returncode')}, tools={tr.get('tool_calls_ran', 0)})",
            )
        if last_verify and last_verify.get("passed"):
            if bg_test_board is not None and not bg_test_evaluated and best_files:
                _harvest_bg_test_board(best_files, str(fin_model), evaluate_against_cand=True)
            rep_ok, rep_fails = _check_required_repros(best_files) if best_files else (True, [])
            # Gemini B1 / Astra #1: Recompute open failures from actual repro replay on the repaired candidate!
            if rep_ok:
                confirmed_open_failures.clear()
                return True, best_files, tr["answer"] or tr["notes"] or "Passed in finalize.", last_verify
            confirmed_open_failures.clear()
            confirmed_open_failures.update(rep_fails)
            last_verify = {
                "ran": True,
                "passed": False,
                "returncode": 1,
                "output": "Finalize passed verify_cmd but failed confirmed reproducers:\n" + "\n".join(rep_fails),
            }
        if not verify_cmd and (best_files or tr["answer"].strip()):
            return True, best_files, tr["answer"], last_verify
        return False, best_files, final_text, last_verify


    fin_sys = (
        "You are the FINALIZER. Synthesize the best verified findings from the ledger and fix the remaining failure.\n\n"
        + _output_contract(output_files)
    )
    fin_reply = _ws_chat(
        ws,
        "finalize",
        [
            {"role": "system", "content": fin_sys},
            {"role": "user", "content": _ledger_prompt(ws, full_problem, best_files, last_verify)},
        ],
        role_routes,
        temperature=0.2,
        session_suffix=mgr_suffix,
    )
    if output_files:
        cand = parse_file_blocks(fin_reply, output_files)
        if cand:
            best_files = cand
            ws.save_candidate(cand)
            last_verify = _evaluate_candidate(workdir, cand, verify_cmd, timeout_s, output_files, lock=verify_lock)
            if last_verify.get("ran"):
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] finalize verify {'PASSED' if last_verify.get('passed') else 'FAILED'} "
                    f"(rc={last_verify.get('returncode')})",
                )
            if last_verify.get("passed"):
                if bg_test_board is not None and not bg_test_evaluated:
                    _harvest_bg_test_board(cand, str(fin_model), evaluate_against_cand=True)
                rep_ok, rep_fails = _check_required_repros(cand)
                if rep_ok:
                    confirmed_open_failures.clear()
                    return True, cand, parse_sections(fin_reply).get("NOTES") or "Passed in finalize.", last_verify
                confirmed_open_failures.clear()
                confirmed_open_failures.update(rep_fails)
                last_verify = {
                    "ran": True,
                    "passed": False,
                    "returncode": 1,
                    "output": "Finalize passed verify_cmd but failed confirmed reproducers:\n" + "\n".join(rep_fails),
                }
    else:
        fsec = parse_sections(fin_reply)
        final_text = fsec.get("ANSWER") or strip_think(fin_reply)
        if not verify_cmd and final_text.strip():
            return True, {}, final_text, None

    return False, best_files, final_text, last_verify



# ---------------------------------------------------------------------------
# jev-decision triage gate
# ---------------------------------------------------------------------------

def _triage_complexity(ws: LedgerWorkspace, problem_text: str, gate_model: str = "jev-decision") -> str:
    """Fast PS5 /v1/decision complexity gate (4090 fallback) returning 'fast_single' or 'multiagent_standard'."""
    schema = {
        "type": "object",
        "properties": {
            "tier": {"type": "string", "enum": ["fast_single", "multiagent_standard"]},
        },
        "required": ["tier"],
    }
    instructions = (
        "Classify this engineering task by difficulty. "
        "Choose 'fast_single' if a single clean pass is likely to succeed (straightforward edit, simple data table, short routine). "
        "Choose 'multiagent_standard' if it needs careful multi-step planning, tricky bit/offset alignment, or complex verification."
    )
    snippet = problem_text[:6000]
    meta: dict[str, Any] = {}
    try:
        out = gateway_decision(
            instructions,
            [snippet],
            schema,
            model=gate_model,
            headers={"x-session-id": f"gvs5h-{ws.task_id}-gate"},
            meta=meta,
        )
        ws.record_call({
            "t": round(time.time(), 3),
            "role": "jev_gate",
            "model": gate_model,
            "elapsed_s": meta.get("elapsed_s"),
            "result": out,
        })
        # gateway /v1/decision may return {"decisions":[...]} or {"tier": ...} or {"rows":[...]}
        if isinstance(out, dict):
            if isinstance(out.get("tier"), str):
                return out["tier"]
            for key in ("decisions", "results", "rows", "outputs"):
                arr = out.get(key)
                if isinstance(arr, list) and arr:
                    first = arr[0]
                    if isinstance(first, dict):
                        tier_field = (first.get("fields") or {}).get("tier")
                        field_val = tier_field.get("value") if isinstance(tier_field, dict) else tier_field
                        val = (
                            first.get("tier")
                            or (first.get("output") or {}).get("tier")
                            or (first.get("decision") or {}).get("tier")
                            or field_val
                        )
                        if isinstance(val, str):
                            return val
    except Exception as e:
        ws.record_call({"t": round(time.time(), 3), "role": "jev_gate", "model": gate_model, "error": str(e)[:200]})
    return "multiagent_standard"


# ---------------------------------------------------------------------------
# Public API: solve_task & solve_batch
# ---------------------------------------------------------------------------

def validate_task_graph(
    subtasks: list[dict[str, Any]],
    all_output_files: list[str] | None = None,
) -> tuple[bool, list[list[dict[str, Any]]], str]:
    """Validate a Lead-planned multi-file task DAG: reject overlapping owns_files and cycles.

    Returns (ok, topological_waves, error_reason).
    """
    if not isinstance(subtasks, list) or not subtasks:
        return False, [], "empty_task_graph"
    by_id: dict[str, dict[str, Any]] = {}
    owned_by: dict[str, str] = {}
    allowed = {normalize_rel_path(p) for p in (all_output_files or []) if p and p.strip()}
    for idx, raw in enumerate(subtasks):
        if not isinstance(raw, dict):
            return False, [], f"subtask_{idx}_not_dict"
        sid = str(raw.get("id") or f"t{idx + 1}").strip()
        if not sid or sid in by_id:
            return False, [], f"duplicate_or_empty_id:{sid}"
        owns = [normalize_rel_path(p) for p in (raw.get("owns_files") or []) if str(p).strip()]
        if not owns:
            return False, [], f"subtask_{sid}_empty_owns_files"
        for f in owns:
            if allowed and f not in allowed:
                return False, [], f"subtask_{sid}_unapproved_file:{f}"
            if f in owned_by:
                return False, [], f"overlapping_ownership:{f}({owned_by[f]},{sid})"
            owned_by[f] = sid
        deps = [str(d).strip() for d in (raw.get("depends_on") or []) if str(d).strip()]
        by_id[sid] = {
            "id": sid,
            "desc": str(raw.get("desc") or raw.get("task") or "").strip(),
            "owns_files": owns,
            "interfaces": str(raw.get("interfaces") or "").strip(),
            "depends_on": deps,
            "acceptance_cmd": raw.get("acceptance_cmd"),
        }

    for sid, st in by_id.items():
        for dep in st["depends_on"]:
            if dep not in by_id or dep == sid:
                return False, [], f"invalid_dependency:{sid}->{dep}"

    # Kahn topological layering into parallel waves
    remaining = set(by_id.keys())
    done: set[str] = set()
    waves: list[list[dict[str, Any]]] = []
    while remaining:
        ready = sorted(sid for sid in remaining if all(d in done for d in by_id[sid]["depends_on"]))
        if not ready:
            return False, [], "cycle_detected"
        waves.append([by_id[sid] for sid in ready])
        for sid in ready:
            remaining.remove(sid)
            done.add(sid)
    return True, waves, ""


def solve_plan_fanout(
    *,
    task: str,
    workdir: str,
    output_files: list[str],
    context_files: list[str] | None = None,
    verify_cmd: str | None = None,
    lead_model: str | None = None,
    cluster_override: dict[str, Any] | None = None,
    timeout_s: int = 120,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[str], None] | None = None,
    burst_threshold_tasks: int = 6,
    subtasks_override: list[dict[str, Any]] | None = None,
    wave0_contracts: dict[str, str] | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """DeepSeek-led Plan-Then-Fanout engine for multi-file tasks:
    Phase 1: Lead produces validated disjoint-file DAG + optional Wave 0 contracts.
    Phase 2: Partial-file workers execute ready waves (0-swap non-4090 pool for small N,
             single 4090 Glimmer/Batch burst for large N >= burst_threshold_tasks).
    Phase 3: Merge disjoint owned files into isolated snapshot, run global verify_cmd;
             reload Lead AT MOST ONCE if any subtask or integration fails.
    """
    t0 = time.monotonic()
    eff_override = normalize_effort_override(reasoning_effort)
    cat = get_catalog()
    cluster = cluster_override if cluster_override is not None else fetch_cluster_availability()
    eff_lead = lead_model or cat.model_for_4090_tier("deepseek")
    if not _is_model_available(eff_lead, cluster):
        eff_lead = _pick_live_model(eff_lead, cluster)

    served_solo = served.auto_preset(load_config(), "task")
    lead_preset = served_solo or ("gvs5h-overnight" if cat.tier_4090_of(eff_lead) == "deepseek" else "nano-solo")

    norm_outputs = [normalize_rel_path(p) for p in (output_files or []) if p and p.strip()]
    originals = _snapshot_originals(workdir, norm_outputs) if norm_outputs else {}
    # Astra #2: Capture original digests BEFORE Phase 1 planning (including when output_files is omitted!)
    if norm_outputs:
        originals_digest_pf = {rel: _path_state_digest(workdir, rel) for rel in norm_outputs}
    else:
        originals_digest_pf = _snapshot_workspace_digests(workdir)
    merged_files: dict[str, str] = {}
    lead_reloads = 0
    burst_used = False
    burst_model: str | None = None

    # Astra #2: Honour cancellation immediately before touching any workspace or calling any model!
    if cancel_event is not None and cancel_event.is_set():
        return {
            "passed": False,
            "cancelled": True,
            "engine": "plan_fanout",
            "lead_model": eff_lead,
            "burst_used": False,
            "burst_model": None,
            "lead_reloads": 0,
            "waves": 0,
            "subtasks": 0,
            "failed_subtasks": [],
            "files_written": [],
            "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"},
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    # Phase 1: Obtain or validate task graph
    subtasks = list(subtasks_override) if subtasks_override is not None else []
    planner_supplied_graph = not bool(subtasks)
    if not subtasks:
        plan_prompt = (
            f"TASK:\n{task}\n\n"
            f"TARGET OUTPUT FILES: {json.dumps(norm_outputs)}\n\n"
            "Decompose this multi-file task into a JSON object: "
            '{"wave0_files": {"path": "content"}, "subtasks": [{"id": "t1", "owns_files": ["a.py"], '
            '"interfaces": "exact signatures", "depends_on": [], "desc": "..."}]}. '
            "Every output file must be owned by at most ONE subtask with NO cycles."
        )
        plan_route = build_role_route(eff_lead, eff_override or "low", "primary_plan")
        raw_plan = gateway_chat(
            eff_lead,
            [
                {"role": "system", "content": "You are a Lead Architect emitting a strict JSON multi-file DAG. Output ONLY valid JSON."},
                {"role": "user", "content": plan_prompt},
            ],
            temperature=0.2,
            reasoning_effort=plan_route["reasoning_effort"],
            reasoning_budget_tokens=plan_route.get("reasoning_budget_tokens"),
            response_format={"type": "json_object"},
            cancel_event=cancel_event,
        )
        try:
            txt = strip_think(raw_plan)
            m_j = re.search(r"\{.*\}", txt, re.DOTALL)
            parsed = json.loads(m_j.group(0) if m_j else txt)
            if isinstance(parsed, dict):
                if isinstance(parsed.get("wave0_files"), dict) and wave0_contracts is None:
                    wave0_contracts = {
                        normalize_rel_path(k): str(v) for k, v in parsed["wave0_files"].items() if str(k).strip()
                    }
                if isinstance(parsed.get("subtasks"), list):
                    subtasks = parsed["subtasks"]
        except Exception:
            subtasks = []

    dag_ok, waves, dag_err = validate_task_graph(subtasks, norm_outputs if norm_outputs else None)
    # Astra #2: Validate wave0_contracts paths against declared output_files so undeclared files can NEVER be written!
    safe_wave0: dict[str, str] = {}
    if wave0_contracts:
        allowed_set = set(norm_outputs) if norm_outputs else None
        for rel, body in wave0_contracts.items():
            nrel = normalize_rel_path(rel)
            validate_target_path(workdir, nrel)
            if allowed_set is not None and nrel not in allowed_set:
                dag_ok = False
                dag_err = f"wave0_files contains undeclared output path: {nrel}"
                break
            safe_wave0[nrel] = body

    if not dag_ok:
        _emit_progress(on_progress, f"[plan_fanout] invalid DAG ({dag_err}) -> falling back to single lead task")
        res = solve_task(
            task=task,
            workdir=workdir,
            preset=lead_preset,
            output_files=norm_outputs,
            context_files=context_files,
            verify_cmd=verify_cmd,
            timeout_s=timeout_s,
            cluster_override=cluster,
            cancel_event=cancel_event,
            on_progress=on_progress,
            pre_captured_originals_digest=originals_digest_pf,
            reasoning_effort=eff_override,
        )
        res["plan_fanout_fallback"] = dag_err
        return res

    # Stage EVERYTHING privately inside a temporary workspace until final verified publication! (Astra #2, Gemini B2)
    from .worker_agent import _rewrite_isolated_paths_in_text, _staged_host_context
    with tempfile.TemporaryDirectory(prefix="gvs5h_pf_stage_") as stage_dir, _staged_host_context(stage_dir, workdir):
        _materialize_isolated_snapshot(workdir, safe_wave0, stage_dir)
        for rel, body in safe_wave0.items():
            merged_files[rel] = body

        # Phase 2: Build worker pool with fast 4090 slots FIRST (Gemini B2!)
        total_subtasks = sum(len(w) for w in waves)
        non_4090_pool: list[str] = []
        if (cluster.get("m5_pro") or {}).get("available"):
            m5m = cat.default_model_for_node("m5_pro")
            if m5m:
                non_4090_pool.append(m5m)
        if (cluster.get("rtx3080") or {}).get("available"):
            r3_prof = (cluster.get("rtx3080") or {}).get("profile") or cat.profile_of(cat.default_model_for_node("rtx3080")) or "1m"
            r3m = cat.normalize_backend_model("rtx3080", None, profile=r3_prof) or cat.default_model_for_node("rtx3080")
            if r3m:
                non_4090_pool.extend([r3m] * max(1, cat.slots_of(r3m)))

        if total_subtasks >= burst_threshold_tasks and (cluster.get("rtx4090") or {}).get("available"):
            burst_cands = [
                m for m in cat.all_models().values()
                if m.get("node") == "rtx4090" and "batch_burst" in (m.get("roles") or [])
            ]
            burst_cands.sort(key=lambda x: (-int(x.get("slots") or 1), float(x.get("cold_load_s") or 10.0)))
            if burst_cands:
                bm = str(burst_cands[0]["id"])
                burst_used = True
                burst_model = bm
                wave_pool = [bm] * min(total_subtasks, int(burst_cands[0].get("slots") or 8)) + non_4090_pool
            else:
                wave_pool = ([eff_lead] if _is_model_available(eff_lead, cluster) else []) + non_4090_pool
        else:
            # Fast 4090 lead slot FIRST so small waves never idle the 4090!
            wave_pool = ([eff_lead] if _is_model_available(eff_lead, cluster) else []) + non_4090_pool
            if not wave_pool:
                wave_pool = [eff_lead]

        failed_subtasks: list[dict[str, Any]] = []
        subtask_results: list[dict[str, Any]] = []

        def _run_partial_subtask(st: dict[str, Any], slot_m: str) -> dict[str, Any]:
            sub_prompt = (
                f"OVERALL TASK:\n{task}\n\n"
                f"YOUR OWNED FILES (write ONLY these files): {json.dumps(st['owns_files'])}\n"
                f"INTERFACE CONTRACT:\n{st['interfaces']}\n\n"
                f"SUBTASK INSTRUCTIONS:\n{st['desc']}"
            )
            # Astra #2: NEVER execute untrusted shell acceptance_cmd emitted by the LLM planner!
            raw_trusted = None if planner_supplied_graph else st.get("acceptance_cmd")
            trusted_cmd = (
                _rewrite_isolated_paths_in_text(
                    raw_trusted, Path(workdir), Path(stage_dir), logical_workdir=Path(os.path.abspath(workdir))
                )
                if raw_trusted
                else raw_trusted
            )
            # Gemini B2: Use a lightweight zero-gate single-worker preset (never mbp-1m with PS5 gate + 32K cap)
            leaf_preset = served_solo or ("nano-solo" if cat.node_of(slot_m) == "rtx4090" else "nano-3080-solo")
            return solve_task(
                task=sub_prompt,
                workdir=stage_dir,
                preset=leaf_preset,
                output_files=st["owns_files"],
                context_files=context_files,
                verify_cmd=trusted_cmd,
                max_iters=2,
                timeout_s=timeout_s,
                apply_on_pass_only=True,
                task_id=f"pf_{st['id']}",
                slot_model_override=slot_m,
                cluster_override=cluster,
                cancel_event=cancel_event,
                on_progress=on_progress,
                allow_mode_reroute=False,
                in_batch_worker=True,
                reasoning_effort=eff_override,
            )

        for w_idx, wave in enumerate(waves, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            _emit_progress(on_progress, f"[plan_fanout] wave {w_idx}/{len(waves)}: {len(wave)} subtask(s) on {len(wave_pool)} slot(s)")
            with ThreadPoolExecutor(max_workers=max(1, min(len(wave), len(wave_pool)))) as ex:
                fut_map = {
                    ex.submit(_run_partial_subtask, st, wave_pool[i % len(wave_pool)]): st
                    for i, st in enumerate(wave)
                }
                for fut in as_completed(fut_map):
                    st = fut_map[fut]
                    try:
                        sr = fut.result()
                    except Exception as exc:
                        sr = {"task_id": st["id"], "passed": False, "error": str(exc)[:200]}
                    subtask_results.append(sr)
                    if sr.get("passed"):
                        for rel in st["owns_files"]:
                            p = Path(stage_dir) / rel
                            if p.is_file():
                                merged_files[rel] = p.read_text(encoding="utf-8", errors="replace")
                    else:
                        failed_subtasks.append(st)

        # Phase 3: Global integration verification on privately staged merged files
        integ_verify: dict[str, Any] | None = None
        missing_declared = [rel for rel in norm_outputs if rel not in merged_files]
        passed = (not failed_subtasks) and (not missing_declared) and not (cancel_event and cancel_event.is_set())
        if missing_declared and not failed_subtasks:
            integ_verify = {
                "ran": True,
                "passed": False,
                "returncode": 2,
                "output": f"Plan fanout omitted required output_files: {', '.join(missing_declared)}",
            }
        if passed and verify_cmd:
            with tempfile.TemporaryDirectory(prefix="gvs5h_pf_integ_") as itd:
                _materialize_isolated_snapshot(stage_dir, merged_files, itd)
                integ_verify = run_verify_cmd(
                    itd, verify_cmd, timeout_s=timeout_s, cancel_event=cancel_event, host_workdir=workdir
                )
                passed = bool(integ_verify.get("passed"))

        # At-most-once Lead reload/repair inside private staging dir if any subtask/integration failed!
        if not passed and not (cancel_event and cancel_event.is_set()):
            lead_reloads = 1
            _emit_progress(on_progress, f"[plan_fanout] reloading lead {eff_lead} once to rescue {len(failed_subtasks)} failed subtask(s) + integration")
            from .worker_agent import _rewrite_isolated_paths_in_text
            staged_verify_cmd = (
                _rewrite_isolated_paths_in_text(
                    verify_cmd, Path(workdir), Path(stage_dir), logical_workdir=Path(os.path.abspath(workdir))
                )
                if verify_cmd
                else verify_cmd
            )
            rescue_prompt = (
                f"{task}\n\n"
                f"FAILED SUBTASKS: {json.dumps([s['id'] for s in failed_subtasks])}\n"
                f"INTEGRATION VERIFY: {(integ_verify or {}).get('output', '')[:2500]}\n"
                "Fix all remaining issues and satisfy the global verification command."
            )
            rescue = solve_task(
                task=rescue_prompt,
                workdir=stage_dir,
                preset=lead_preset,
                output_files=norm_outputs,
                context_files=context_files,
                verify_cmd=staged_verify_cmd,
                max_iters=2,
                timeout_s=timeout_s,
                apply_on_pass_only=True,
                slot_model_override=eff_lead,
                cluster_override=cluster,
                cancel_event=cancel_event,
                on_progress=on_progress,
                allow_mode_reroute=False,
                in_batch_worker=True,
                reasoning_effort=eff_override,
            )
            passed = bool(rescue.get("passed"))
            integ_verify = rescue.get("verify")
            if passed:
                rescue_rels = list(dict.fromkeys(list(norm_outputs) + list(rescue.get("files_written") or [])))
                for rel in rescue_rels:
                    p = Path(stage_dir) / rel
                    if p.is_file():
                        merged_files[rel] = p.read_text(encoding="utf-8", errors="replace")

    # Single atomic publication decision — check cancellation, completeness, & concurrent edits before touching workdir!
    cancelled_now = bool(cancel_event is not None and cancel_event.is_set())
    if cancelled_now:
        passed = False
    if passed and norm_outputs:
        missing_final = [rel for rel in norm_outputs if rel not in merged_files]
        if missing_final:
            passed = False
    pf_conflict = False
    if passed and merged_files:
        for rel in list(merged_files.keys()):
            exp_pf = _lookup_baseline_digest(originals_digest_pf, workdir, rel)
            if not _path_digest_matches(workdir, rel, exp_pf):
                passed = False
                pf_conflict = True
                break
    did_publish_pf = False
    if passed and merged_files:
        _write_files_to_workdir(workdir, merged_files)
        did_publish_pf = True

    return {
        "passed": passed,
        "cancelled": cancelled_now,
        "concurrent_edit_conflict": pf_conflict,
        "conflict_reason": "Concurrent external edit detected before publication" if pf_conflict else None,
        "engine": "plan_fanout",
        "lead_model": eff_lead,
        "burst_used": burst_used,
        "burst_model": burst_model,
        "lead_reloads": lead_reloads,
        "waves": len(waves),
        "subtasks": len(subtasks),
        "failed_subtasks": [s["id"] for s in failed_subtasks],
        "files_written": sorted(merged_files.keys()) if did_publish_pf else [],
        "verify": integ_verify,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


_M5_REPROBE_INTERVAL_S = 30.0


def _cluster_availability(min_mac_free_pct: int | None = None) -> dict[str, Any]:
    """Unified offline-aware availability probe (uses local fetch_monitor_state + check_mac_resources)."""
    from . import gateway as _gw

    if served.discovered(cfg := load_config()):
        return served.cluster(cfg)
    mac_ok, mac_info = check_mac_resources(min_mac_free_pct)
    if _gw.direct_splash_forced():
        _gw._HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 30.0
        return parse_cluster_availability(None, mac_ok, mac_info, gateway_offline=True)
    mon = fetch_monitor_state(timeout=3)
    if mon is not None:
        _gw._HOME_GATEWAY_OFFLINE_UNTIL = 0.0
        return parse_cluster_availability(mon, mac_ok, mac_info)
    if mac_ok and (mac_info.get("splash_ready") or _gw._local_splash_reachable()):
        gw = _gw.check_gateway_health(timeout=2)
        if not gw.get("healthy"):
            _gw._HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 15.0
            return parse_cluster_availability(None, mac_ok, mac_info, gateway_offline=True)
    return parse_cluster_availability(mon, mac_ok, mac_info)


def _has_leases(cluster: dict[str, Any]) -> bool:
    return bool(cluster.get("leases")) or any(isinstance(n, dict) and n.get("leased") for n in cluster.values())


def _cluster_without_own_leases(run_id: str, min_mac_free_pct: int | None = None) -> dict[str, Any]:
    """Live cluster state with this run's own leases left out, so they don't make its machines look taken."""
    cluster = _cluster_availability(min_mac_free_pct)
    fresh = {
        k: {**n, "leased": False, "lease_profile": None, "lease_run_id": None}
        if isinstance(n, dict) and n.get("lease_run_id") == run_id else n
        for k, n in cluster.items()
    }
    fresh["leases"] = {lid: rec for lid, rec in (cluster.get("leases") or {}).items() if rec.get("run_id") != run_id}
    return fresh


def _effective_pool(
    preset_cfg: dict[str, Any],
    min_mac_free_pct: int | None = None,
    cluster: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    cat = get_catalog()
    pool = expand_parametric_pool(list(preset_cfg.get("pool_models") or []), cat, cluster)
    eff_cluster = cluster
    mac_info: dict[str, Any] = {}
    if eff_cluster is not None:
        m5 = eff_cluster.get("m5_pro") or {}
        mac_info = {k: v for k, v in m5.items() if k not in ("available", "state")}
        if (preset_cfg.get("uses_m5") or any(is_m5_model(m) for m in pool)) and not _is_m5_usable(eff_cluster):
            pool = [m for m in pool if not is_m5_model(m)]
            mac_info["m5_skipped_fallback_to_4090"] = True
        if not (eff_cluster.get("rtx4090") or {}).get("available", True):
            pool = [m for m in pool if not is_4090_model(m)]
            mac_info["skipped_4090"] = (eff_cluster.get("rtx4090") or {}).get("state", "unavailable")
        else:
            pool = [m for m in pool if not (is_4090_model(m) and _node_lease_blocks_model(eff_cluster, "rtx4090", m))]
        if not (eff_cluster.get("rtx3080") or {}).get("available", True) or _is_3080_unknown_or_busy_legacy(eff_cluster):
            pool = [m for m in pool if not is_3080_model(m)]
            mac_info["skipped_3080"] = (eff_cluster.get("rtx3080") or {}).get("state", "unavailable")
        else:
            pool = [m for m in pool if not (is_3080_model(m) and _node_lease_blocks_model(eff_cluster, "rtx3080", m))]
    elif preset_cfg.get("uses_m5"):
        ok, mac_info = check_mac_resources(min_mac_free_pct)
        if not ok:
            pool = [m for m in pool if not is_m5_model(m)]
            mac_info["m5_skipped_fallback_to_4090"] = True

    pool, capped = _cap_m5_lanes(pool, mac_info)
    if capped is not None:
        mac_info["m5_capped_lanes"] = capped
    return pool, mac_info


def _zero_4090_preset_unavailable(
    preset_name: str,
    pcfg: dict[str, Any],
    pool_models: list[str],
    cluster: dict[str, Any] | None,
    slot_model_override: str | None = None,
) -> bool:
    """True when a zero-4090 preset has NO eligible non-4090 model available (never spill onto 4090 or leased helper!)."""
    if slot_model_override or _preset_uses_4090(preset_name):
        return False
    if pcfg.get("pool_models"):
        return not pool_models
    primary_cfg = pcfg.get("model") or pcfg.get("heavy_model") or pcfg.get("plan_model")
    if primary_cfg:
        return not _is_model_available(str(primary_cfg), cluster)
    return False


def solve_task(
    *,
    task: str,
    workdir: str,
    preset: str = "auto",
    output_files: list[str] | None = None,
    context_files: list[str] | None = None,
    verify_cmd: str | None = None,
    max_iters: int = 5,
    timeout_s: int = 120,
    apply_on_pass_only: bool = True,
    task_id: str | None = None,
    slot_model_override: str | None = None,
    min_mac_free_pct: int | None = None,
    on_progress: Callable[[str], None] | None = None,
    sticky_4090_tier: str | None = None,
    cluster_override: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    tooling_domain: str | None = None,
    tool_mode: str | None = None,
    defer_escalation: bool = False,
    skip_fast: bool = False,
    prior_verify: dict[str, Any] | None = None,
    board_escalate_preset: str | None = None,
    shared_shelf_dir: str | None = None,
    live_solver_state: dict[str, Any] | None = None,
    allow_mode_reroute: bool = True,
    in_batch_worker: bool = False,
    allow_extreme_escalation: bool = False,
    pre_captured_originals_digest: dict[str, str | None] | None = None,
    max_context_chars_override: int | None = None,
    run_lease_id_override: str | None = None,
    shared_lease_keeper: LeaseKeeper | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Solve one task using a named GVS5H local preset (or 'auto' / 'daily' smart router).

    One outer invocation exclusively owns workspace snapshots and final file publication:
    fallbacks and cross-family escalations execute as internal attempts so repaired files
    are never rolled back by an outer finally block.
    """
    if os.environ.get("GVS5H_IN_WORKER_SANDBOX") == "1":
        raise RuntimeError(
            "Refusing recursive solve_task inside an active GVS5H worker sandbox. "
            "Edit files directly with write_file/edit_file and run verify_cmd instead."
        )
    eff_override = normalize_effort_override(reasoning_effort)
    t_start = time.monotonic()
    cat = get_catalog()
    cluster = cluster_override if cluster_override is not None else _cluster_availability(min_mac_free_pct)
    requested_preset = (preset or "auto").strip()
    route_info: dict[str, Any] | None = None
    workdir = os.path.abspath(os.path.expanduser(workdir))
    if not os.path.isdir(workdir):
        raise ValueError(f"workdir does not exist: {workdir}")
    if allow_mode_reroute and requested_preset in ("auto", "daily"):
        est_prompt_chars = _estimate_item_prompt_chars(
            {"task": task, "context_files": context_files, "workdir": workdir},
            default_workdir=workdir,
        )
        resolved_preset, route_info = resolve_task_preset(
            requested_preset,
            task_text=task,
            has_verify_cmd=bool(verify_cmd),
            prompt_chars=est_prompt_chars,
            cluster=cluster,
            sticky_4090_tier=sticky_4090_tier,
        )
        if route_info and route_info.get("summary"):
            _emit_progress(on_progress, route_info["summary"])
        preset_name, pcfg = get_preset(resolved_preset)
        # Preserve warm catalogued 3080 profile chosen by _offload_route (e.g. qwen4-3080-256k on 3080-only)
        if (
            not slot_model_override
            and preset_name == "3080-only"
            and route_info
            and route_info.get("orchestrator_model")
            and cat.node_of(str(route_info["orchestrator_model"])) == "rtx3080"
        ):
            slot_model_override = str(route_info["orchestrator_model"])
    else:
        preset_name, pcfg = get_preset(requested_preset)

    norm_outputs = [normalize_rel_path(p) for p in (output_files or []) if p.strip()]
    for rel in norm_outputs:
        validate_target_path(workdir, rel)

    eff_tooling_domain = tooling_domain or (route_info.get("tooling_domain") if route_info else None) or "none"
    eff_tool_mode = tool_mode or (route_info.get("tool_mode") if route_info else None)
    slot4090_m = pcfg.get("slot_4090")
    if (
        not tool_mode
        and eff_tool_mode == "standard"
        and (len(norm_outputs) >= 2 or (slot4090_m and _is_live_solver_model(str(slot4090_m))))
    ):
        eff_tool_mode = "python"
    eff_work_type = (route_info.get("work_type") if route_info else None) or ("bulk_batch" if slot_model_override else None)
    tooling_guidance = build_tooling_guidance(eff_tooling_domain, workdir=workdir)

    tid = task_id or hashlib.sha1(f"{time.time()}-{task[:200]}".encode("utf-8")).hexdigest()[:10]
    tid_raw = str(tid)
    tid_clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", tid_raw)[:40]
    if tid_clean != tid_raw:
        tid_safe = f"{tid_clean}_{hashlib.sha1(tid_raw.encode('utf-8')).hexdigest()[:6]}"
    else:
        tid_safe = tid_clean[:48]
    run_stamp = time.strftime("%Y%m%d-%H%M%S")
    artifact_dir = _artifact_root() / f"{run_stamp}_{tid_safe}_{uuid.uuid4().hex[:8]}"
    ws = LedgerWorkspace(
        artifact_dir,
        tid_safe,
        cancel_event=cancel_event,
        tooling_guidance=tooling_guidance,
        tool_mode=eff_tool_mode,
        work_type=eff_work_type,
        tooling_domain=eff_tooling_domain,
    )
    ws.cluster = cluster
    run_lease_id = run_lease_id_override or f"{tid_safe}-{uuid.uuid4().hex[:8]}"
    ws.run_lease_id = run_lease_id

    pool_models, mac_info = _effective_pool(pcfg, min_mac_free_pct, cluster=cluster)
    raw_primary = (
        slot_model_override
        or pcfg.get("model")
        or pcfg.get("heavy_model")
        or pcfg.get("plan_model")
        or (pool_models[0] if pool_models else cat.default_model_for_node("rtx4090"))
    )
    primary_model = _pick_live_model(str(raw_primary), cluster, pool_models)

    # Dynamic context budget derived from primary model's catalog ctx (no silent 60K cap on 1M models!)
    if max_context_chars_override is not None:
        max_ctx_chars = int(max_context_chars_override)
    elif pcfg.get("max_context_chars") is not None:
        max_ctx_chars = int(pcfg["max_context_chars"])
    else:
        max_ctx_chars = min(900000, max(60000, int(cat.ctx_of(primary_model, 131072) * 2.4)))
    ctx_blob = pack_context_files(workdir, context_files, max_total_chars=max_ctx_chars)
    full_problem = task.strip()
    if ctx_blob:
        full_problem = f"{full_problem}\n\n{ctx_blob}"
    if shared_shelf_dir:
        full_problem = (
            f"{full_problem}\n\n"
            f"SHARED DISCOVERY SHELF (file-only, no peer chat): read/append verified struct layouts, "
            f"constants, or helper notes in `{Path(shared_shelf_dir) / 'discoveries.md'}` so sibling "
            f"batch workers reuse verified findings without re-deriving them."
        )
    ws.write("task.md", full_problem)

    originals = _snapshot_originals(workdir, norm_outputs) if norm_outputs else {}
    if isinstance(pre_captured_originals_digest, dict):
        originals_digest = dict(pre_captured_originals_digest)
        for rel in norm_outputs:
            if rel not in originals_digest:
                originals_digest[rel] = _path_state_digest(workdir, rel)
    elif norm_outputs:
        originals_digest = {
            rel: _path_state_digest(workdir, rel)
            for rel in norm_outputs
        }
    else:
        # Astra #2: Capture baseline digests even when output_files is omitted so inferred outputs never clobber concurrent edits!
        originals_digest = _snapshot_workspace_digests(workdir)

    # Astra B7 / #3 / #4 + Gemini #2A: If routing marked unavailable, ANY zero-4090 preset (pool_models or single-model)
    # has no eligible non-4090 helper, OR EVERY cluster node is unavailable, return zero-call failure!
    zero_4090_empty = _zero_4090_preset_unavailable(preset_name, pcfg, pool_models, cluster, slot_model_override)
    if (route_info and route_info.get("unavailable")) or zero_4090_empty or served.nothing_available(cluster):
        return {
            "task_id": tid_raw,
            "passed": False,
            "verified": bool(verify_cmd),
            "outcome": "unavailable",
            "unavailable": True,
            "cancelled": False,
            "preset": preset_name,
            "slot_4090": pcfg.get("slot_4090"),
            "primary_model": primary_model,
            "served_model": "",
            "served_model_mismatch": False,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "calls": 0,
            "files_written": [],
            "verify": {"ran": False, "passed": False, "returncode": -1, "output": "No eligible cluster node available"},
            "error": "No eligible cluster node available",
            "artifact_dir": str(artifact_dir),
        }

    passed = False
    deferred = False
    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = prior_verify
    gate_tier: str | None = None
    board_summary: dict[str, Any] | None = None
    out_live_state: dict[str, Any] | None = None
    final_preset_name = preset_name
    final_primary_model = primary_model
    escalated_chain: list[str] = []
    active_leases: list[LeaseKeeper] = []
    ever_lease_lost = False
    ever_lease_conflict = False
    # Astra #1: Persist confirmed reproducers & unresolved peer evidence across EVERY attempt/escalation!
    solve_required_repros: dict[str, str] = {}
    solve_unresolved_evidence: list[str] = []

    def _release_leases_for_profile_change(next_node: str = "", next_profile: str = "") -> None:
        nonlocal ever_lease_lost, ever_lease_conflict
        kept: list[LeaseKeeper] = []
        for lk in active_leases:
            if next_node and lk.node == next_node and lk.profile == next_profile:
                kept.append(lk)
            else:
                # Astra #4: Stop/join heartbeat thread FIRST so any in-flight expiry/loss finishes before sampling!
                lk.stop()
                if getattr(lk, "lease_lost", False):
                    ever_lease_lost = True
                if getattr(lk, "lease_conflict", False):
                    ever_lease_conflict = True
        active_leases[:] = kept

    def _replay_solve_required_repros(cand_files: dict[str, str]) -> tuple[bool, list[str]]:
        if not solve_required_repros or not cand_files:
            return True, []
        fails: list[str] = []
        for sname, ssrc in list(solve_required_repros.items()):
            outcome, rv = _run_isolated_repro_script(
                workdir,
                cand_files,
                sname,
                ssrc,
                timeout_s=min(60, timeout_s),
                cancel_event=ws.cancel_event,
                is_existing_regression=True,
            )
            if outcome == "PROVEN_ASSERTION_BUG":
                fails.append(f"{sname}: {(rv.get('output') or '')[:500]}")
            elif outcome == "INFRA_FAILURE":
                fails.append(f"{sname}: infra_failure ({(rv.get('output') or '')[:200]})")
        return (len(fails) == 0), fails

    def _run_preset_attempt(
        cur_preset_name: str,
        cur_pcfg: dict[str, Any],
        cur_problem: str,
        *,
        attempt_slot_override: str | None = None,
        attempt_live_state: dict[str, Any] | None = None,
        attempt_initial_files: dict[str, str] | None = None,
        attempt_initial_verify: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        nonlocal gate_tier, board_summary, out_live_state, cluster
        eng = cur_pcfg["engine"]
        p_models, m_info = _effective_pool(cur_pcfg, min_mac_free_pct, cluster=cluster)
        r_primary = (
            attempt_slot_override
            or cur_pcfg.get("model")
            or cur_pcfg.get("heavy_model")
            or cur_pcfg.get("plan_model")
            or (p_models[0] if p_models else cat.default_model_for_node("rtx4090"))
        )
        p_model = _pick_live_model(str(r_primary), cluster, p_models)
        r_cutoff = cur_pcfg.get("cutoff_model") or cat.default_model_for_node("m5_pro") or cat.default_model_for_node("rtx3080")
        if attempt_slot_override and cat.node_of(str(attempt_slot_override)) == "rtx3080" and cat.node_of(str(r_cutoff)) == "rtx3080":
            r_cutoff = str(attempt_slot_override)
        c_model = _pick_live_model(str(r_cutoff), cluster, [cat.default_model_for_node("m5_pro"), p_model])
        c_route = {"model": c_model, "reasoning_effort": "none", "max_tokens": 1024}

        needs_lock = (
            int(cur_pcfg.get("parallel_workers", 1)) > 1
            or len(cur_pcfg.get("fast_pool") or []) > 1
            or len(cur_pcfg.get("worker_pool") or []) > 1
            or eng == "swarm_board"
            or not norm_outputs
        )
        v_lock = _get_verify_lock(workdir) if needs_lock else None

        a_passed = False
        a_deferred = False
        a_files: dict[str, str] = dict(attempt_initial_files or {})
        a_text = ""
        a_verify: dict[str, Any] | None = attempt_initial_verify

        _emit_progress(
            on_progress,
            f"[{tid_safe}] starting preset={cur_preset_name} engine={eng} primary={p_model}",
        )

        def _hold_lease(node: str, profile: str) -> dict[str, Any] | None:
            """Hold a gateway lease until the profile changes or the solve ends; returns the failed attempt on a conflict."""
            if any(lk.node == node and lk.profile == profile for lk in active_leases):
                return None
            lk = LeaseKeeper(
                node, profile, run_id=run_lease_id, ttl_s=90.0, renew_every_s=30.0, regain=bool(cur_pcfg.get("swap_lead_node"))
            )
            try:
                if lk.start(cancel_event=ws.cancel_event, on_progress=on_progress):
                    active_leases.append(lk)
            except GatewayLeaseConflictError as exc:
                return {
                    "passed": False,
                    "deferred": False,
                    "files": {},
                    "text": f"Lease conflict: {exc}",
                    "verify": {"ran": False, "passed": False, "returncode": 409, "output": str(exc)},
                    "primary_model": p_model,
                    "preset": cur_preset_name,
                    "lease_conflict": True,
                }
            return None

        # Acquire short-TTL heartbeat-renewed gateway lease for preserve_warm/overnight lead profiles
        if cat.is_preserve_warm(p_model) and cat.node_of(p_model) == "rtx4090" and not in_batch_worker:
            _release_leases_for_profile_change("rtx4090", cat.profile_of(p_model))
            conflict = _hold_lease("rtx4090", cat.profile_of(p_model))
            if conflict:
                return conflict
            if active_leases and _has_leases(cluster):
                # This run waited for another run's lease: its other leases end within the same second
                ws.cancel_event.wait(1.0) if ws.cancel_event is not None else time.sleep(1.0)
                cluster = ws.cluster = _cluster_without_own_leases(run_lease_id, min_mac_free_pct)

        # Live solver ONLY runs for solo single_retry presets (NEVER bypass boards/swarms/auditors! Astra #6)
        has_board_or_audit = bool(
            cur_pcfg.get("test_board_pool")
            or cur_pcfg.get("test_board_pool_by_size")
            or cur_pcfg.get("auditor_model")
            or cur_pcfg.get("auditor_policy")
        )
        use_live_solver = (
            attempt_live_state is not None
            and _is_live_solver_model(p_model)
            and eng == "single_retry"
            and not has_board_or_audit
            and _worker_tools_enabled(ws, model=p_model)
        )
        if use_live_solver:
            live_effort = eff_override or str(cur_pcfg.get("wrk_effort") or "xhigh")
            w_max_rounds = int(cur_pcfg["worker_max_rounds"]) if cur_pcfg.get("worker_max_rounds") is not None else None
            live_route = build_role_route(p_model, live_effort, "worker")
            a_passed, a_files, a_text, a_verify, out_live_state = _run_live_solver_turn(
                ws,
                cur_problem,
                workdir,
                norm_outputs,
                verify_cmd,
                live_route,
                live_state=attempt_live_state,
                max_iters=max(1, min(3, int(cur_pcfg.get("multi_max_iters") or max_iters))),
                timeout_s=timeout_s,
                on_progress=on_progress,
                worker_max_rounds=w_max_rounds,
            )
            return {"passed": a_passed, "deferred": a_deferred, "files": a_files, "text": a_text, "verify": a_verify, "primary_model": p_model, "preset": cur_preset_name}

        ps5_confirmed_offline = bool(
            isinstance(cluster, dict)
            and (
                cluster.get("direct_local_splash")
                or (
                    (cluster.get("monitor_ok") or cluster_override is not None)
                    and "ps5" in cluster
                    and not bool((cluster.get("ps5") or {}).get("available", True))
                )
            )
        )

        def _eff_ps5_decision(cfg: dict[str, Any], key: str, default_m: str = "jev-decision") -> Any:
            m_use = cfg.get(key, default_m)
            return None if (ps5_confirmed_offline and m_use == "jev-decision") else m_use

        gate_model = _eff_ps5_decision(cur_pcfg, "gate_model")
        cur_gate_tier = None
        if gate_model:
            _emit_progress(on_progress, f"[{tid_safe}] triaging via {gate_model}")
            cur_gate_tier = _triage_complexity(ws, cur_problem, gate_model)
            gate_tier = cur_gate_tier
            _emit_progress(on_progress, f"[{tid_safe}] triage ({gate_model}) -> tier={cur_gate_tier}")

        if eng == "single_retry":
            base_effort = eff_override or cur_pcfg.get("wrk_effort", "high")
            w_max_rounds = int(cur_pcfg["worker_max_rounds"]) if cur_pcfg.get("worker_max_rounds") is not None else None
            if not eff_override and cur_gate_tier == "fast_single" and base_effort == "high" and max_iters > 1 and verify_cmd:
                fast_route = build_role_route(p_model, "medium", "single")
                a_passed, a_files, a_text, a_verify = _run_single_retry(
                    ws, cur_problem, workdir, norm_outputs, verify_cmd, fast_route, c_route,
                    max_iters=1, timeout_s=timeout_s, verify_lock=v_lock,
                    on_progress=on_progress, worker_max_rounds=w_max_rounds,
                )
            if not a_passed:
                route = build_role_route(p_model, base_effort, "single")
                a_passed, a_files, a_text, a_verify = _run_single_retry(
                    ws, cur_problem, workdir, norm_outputs, verify_cmd, route, c_route,
                    max_iters=max_iters, timeout_s=timeout_s, verify_lock=v_lock,
                    on_progress=on_progress, worker_max_rounds=w_max_rounds,
                )
        elif eng in ("multiagent", "multiagent_pool", "heterogeneous", "lead_fleet"):
            is_het = eng in ("heterogeneous", "lead_fleet")
            plan_m = _pick_live_model(str(cur_pcfg.get("plan_model") or p_model), cluster, p_models)
            wrk_m = _pick_live_model(str(cur_pcfg.get("worker_model") or p_model), cluster, [plan_m] + p_models)
            if is_m5_model(wrk_m) and m_info.get("m5_skipped_fallback_to_4090"):
                wrk_m = plan_m
            if cur_gate_tier == "fast_single" and verify_cmd and not is_het:
                fast_route = build_role_route(wrk_m, eff_override or cur_pcfg.get("wrk_effort", cur_pcfg.get("worker_effort", "medium")), "single")
                _emit_progress(on_progress, f"[{tid_safe}] fast-first attempt on {wrk_m} (gated by {gate_model})")
                a_passed, a_files, a_text, a_verify = _run_single_retry(
                    ws, cur_problem, workdir, norm_outputs, verify_cmd, fast_route, c_route,
                    max_iters=1, timeout_s=timeout_s, verify_lock=v_lock,
                    on_progress=on_progress,
                )
                if a_passed:
                    _emit_progress(on_progress, f"[{tid_safe}] fast-first PASSED on {wrk_m}")
            if not a_passed:
                # Resolve test board & worker pools + auditor + cutoff through plan_phase_topology()
                # Guarantees: single 3080 profile per phase, joint M5 lane cap, live cross-family auditor!
                tb_by_size = cur_pcfg.get("test_board_pool_by_size")
                if isinstance(tb_by_size, dict):
                    p_len = len(cur_problem)
                    if p_len <= 56000 and tb_by_size.get("compact_32k"):
                        tb_raw = list(tb_by_size["compact_32k"])
                    elif p_len <= 180000 and tb_by_size.get("mid_64k"):
                        tb_raw = list(tb_by_size["mid_64k"])
                    elif tb_by_size.get("large_256k"):
                        tb_raw = list(tb_by_size["large_256k"])
                    else:
                        tb_raw = list(cur_pcfg.get("test_board_pool") or [])
                else:
                    tb_raw = list(cur_pcfg.get("test_board_pool") or [])
                tb_raw = expand_parametric_pool(tb_raw, cat, cluster)

                wp_raw = expand_parametric_pool(list(cur_pcfg.get("worker_pool") or []), cat, cluster)
                if not wp_raw and cur_pcfg.get("worker_policy") == "non_lead_size_matched":
                    # Build size-matched non-lead helper fleet automatically from catalog!
                    p_toks = max(1, len(cur_problem) // 3)
                    if (cluster.get("m5_pro") or {}).get("available"):
                        m5_d = cat.default_model_for_node("m5_pro")
                        if m5_d:
                            wp_raw.append(m5_d)
                    if (cluster.get("rtx3080") or {}).get("available") and not cur_pcfg.get("pin_3080_profile"):
                        r3_def_prof = cat.profile_of(cat.default_model_for_node("rtx3080")) or "1m"
                        r3_prof = "swarm" if p_toks <= 18000 else ("256k" if p_toks <= 180000 else r3_def_prof)
                        r3_m = cat.normalize_backend_model("rtx3080", None, profile=r3_prof) or cat.default_model_for_node("rtx3080")
                        if r3_m:
                            wp_raw.extend([r3_m] * max(1, min(2, cat.slots_of(r3_m))))

                # Cross-family auditor selection: preserve explicitly configured cross-family auditor when available
                # and context-compatible (so gvs5h-nano-audit keeps qwen4-m5-pro + 4x 3080 testers even when 3080 is warm at 256k!),
                # and fall back dynamically via pick_cross_family_auditor when missing, same-family, or offline! (Astra #3, Opus)
                raw_aud = cur_pcfg.get("auditor_model")
                aud_policy = str(cur_pcfg.get("auditor_policy") or "").strip().lower()
                p_toks_est = max(1, len(cur_problem) // 3)
                if aud_policy in ("cross_family", "cross_family_if_hard"):
                    raw_aud_ok = (
                        bool(raw_aud)
                        and _is_model_available(str(raw_aud), cluster)
                        and cat.family_of(str(raw_aud)) != cat.family_of(plan_m)
                        and p_toks_est <= int(_effective_model_ctx(str(raw_aud), cluster, cat=cat) * 0.72)
                    )
                    if raw_aud_ok:
                        eff_aud_cand = str(raw_aud)
                    else:
                        eff_aud_cand = pick_cross_family_auditor(cat, plan_m, p_toks_est, cluster, allow_swap=True)
                        if not eff_aud_cand and raw_aud and _is_model_available(str(raw_aud), cluster):
                            eff_aud_cand = str(raw_aud)
                else:
                    eff_aud_cand = raw_aud

                m5_cap = int(m_info.get("splash_safe_lanes") or load_config().get("m5_max_lanes", 1))
                swap_lead = bool(cur_pcfg.get("swap_lead_node", False))
                topo = plan_phase_topology(
                    cat,
                    lead_model=plan_m,
                    prompt_tokens=p_toks_est,
                    cluster=cluster,
                    worker_pool=wp_raw,
                    test_board_pool=tb_raw,
                    auditor_model=eff_aud_cand,
                    cutoff_model=c_model,
                    m5_max_lanes=m5_cap,
                    pin_3080_profile=cur_pcfg.get("pin_3080_profile"),
                    swap_lead_node=swap_lead,
                )
                # Acquire short-TTL heartbeat-renewed 3080 lease if pinning a single 3080 profile for the whole phase
                if topo.get("rtx3080_profile") and cur_pcfg.get("pin_3080_profile") and not in_batch_worker:
                    conflict = _hold_lease("rtx3080", topo["rtx3080_profile"])
                    if conflict:
                        return conflict

                repair_m, finalize_m = (
                    _pick_live_model(str(cur_pcfg[k]), cluster, [plan_m]) if cur_pcfg.get(k) else None
                    for k in ("repair_model", "finalize_model")
                )
                if swap_lead:
                    # The gateway only evicts an overnight lead for a run that leases the next model too
                    swap_models = [m for m in [*topo["worker_pool"], repair_m, finalize_m] if m and cat.node_of(m) == cat.node_of(plan_m)]
                    for m in dict.fromkeys(swap_models):
                        conflict = _hold_lease(cat.node_of(m), cat.profile_of(m))
                        if conflict:
                            return conflict

                worker_eff = eff_override or str(cur_pcfg.get("worker_effort", cur_pcfg.get("wrk_effort", "medium")))
                if is_het:
                    routes = build_heterogeneous_routes(
                        plan_m,
                        wrk_m,
                        plan_effort=eff_override or str(cur_pcfg.get("plan_effort", cur_pcfg.get("mgr_effort", "high"))),
                        worker_effort=worker_eff,
                        mgr_effort=eff_override or cur_pcfg.get("mgr_effort"),
                        manage_model=cur_pcfg.get("manage_model"),
                        finalize_model=finalize_m,
                        use_json_mgr=bool(cur_pcfg.get("use_json_mgr", True)),
                        cutoff_model=topo["cutoff_model"],
                    )
                else:
                    routes = build_multiagent_routes(
                        p_model,
                        mgr_effort=eff_override or str(cur_pcfg.get("mgr_effort", "low")),
                        wrk_effort=worker_eff,
                        use_json_mgr=bool(cur_pcfg.get("use_json_mgr", True)),
                        cutoff_model=topo["cutoff_model"],
                    )

                eff_wp = topo["worker_pool"] or None
                eff_tb = topo["test_board_pool"] or None
                eff_aud = topo["auditor_model"]
                a_passed, a_files, a_text, a_verify = _run_multiagent(
                    ws, cur_problem, workdir, norm_outputs, verify_cmd, routes,
                    max_iters=int(cur_pcfg.get("multi_max_iters") or max_iters),
                    parallel_workers=len(eff_wp) if eff_wp else int(cur_pcfg.get("parallel_workers", 1)),
                    worker_pool=eff_wp,
                    pin_slot_sessions=bool(cur_pcfg.get("pin_slot_sessions", is_het)),
                    initial_files=a_files or None,
                    initial_verify=a_verify,
                    manager_decides_done=bool(cur_pcfg.get("manager_decides_done", False)),
                    test_board_pool=eff_tb,
                    test_board_effort=eff_override or str(cur_pcfg.get("test_board_effort", "medium")),
                    frontier_test_effort=eff_override or "high",
                    test_board_grace_s=float(cur_pcfg.get("test_board_grace_s", 20.0)),
                    test_board_decision_model=_eff_ps5_decision(cur_pcfg, "test_board_decision_model"),
                    auditor_model=eff_aud,
                    auditor_effort=eff_override or str(cur_pcfg.get("auditor_effort", "high")),
                    auditor_max_rounds=int(cur_pcfg.get("auditor_max_rounds", 6)),
                    skip_ideation=bool(cur_pcfg.get("skip_ideation", is_het)),
                    pinned_lead_kv=bool(cur_pcfg.get("pinned_lead_kv", is_het)),
                    lead_r1_role="none",
                    escalate_worker_to_lead_on_round=int(cur_pcfg.get("escalate_worker_to_lead_on_round", 2 if is_het else 0)),
                    repair_model=repair_m,
                    audit_rounds=cur_pcfg.get("audit_rounds"),
                    lead_only_winners=bool(cur_pcfg.get("lead_only_winners", is_het)),
                    worker_effort_override=worker_eff,
                    timeout_s=timeout_s,
                    verify_lock=v_lock,
                    on_progress=on_progress,
                    worker_max_rounds=(int(cur_pcfg["worker_max_rounds"]) if cur_pcfg.get("worker_max_rounds") is not None else None),
                    shared_required_repros=solve_required_repros,
                    shared_unresolved_evidence=solve_unresolved_evidence,
                )
        elif eng == "swarm_board":
            raw_board_pool = expand_parametric_pool(
                list(cur_pcfg.get("pool_models") or [p_model] * max(2, int(cur_pcfg.get("parallel_workers", 4)))),
                cat,
                cluster,
            )
            eff_board_pool = _filter_pool_for_prompt(
                raw_board_pool, cur_problem, m_info, p_model, cluster=cluster
            )
            a_passed, a_files, a_text, a_verify, board_summary = _run_swarm_board(
                ws,
                cur_problem,
                workdir,
                norm_outputs,
                verify_cmd,
                eff_board_pool,
                effort=eff_override or cur_pcfg.get("wrk_effort", "xhigh"),
                lead_effort=eff_override or cur_pcfg.get("lead_effort"),
                max_iters=max(1, min(max_iters, int(cur_pcfg.get("board_max_iters", 2)))),
                max_tool_rounds=int(cur_pcfg.get("max_tool_rounds", 0)),
                max_wakes=int(cur_pcfg.get("max_wakes", 1)),
                max_posts_per_seat=int(cur_pcfg.get("max_posts_per_seat", 8)),
                max_msg_len=int(cur_pcfg.get("max_msg_len", 1200)),
                collect_all=bool(cur_pcfg.get("collect_all", False)),
                collect_tail_grace_s=float(cur_pcfg.get("collect_tail_grace_s", 60.0)),
                require_peer_check=bool(cur_pcfg.get("require_peer_check", False)),
                peer_check_grace_s=float(cur_pcfg.get("peer_check_grace_s", 35.0)),
                coach_model=_eff_ps5_decision(cur_pcfg, "coach_model"),
                decision_model=_eff_ps5_decision(cur_pcfg, "decision_model"),
                lead_only_winners=bool(cur_pcfg.get("lead_only_winners", False)),
                timeout_s=timeout_s,
                verify_lock=v_lock,
                on_progress=on_progress,
            )
            # Carry ONLY spec-confirmed reproducers into outer solve-scope reproducer gate;
            # unconfirmed blind peer tests stay advisory (Opus N3 + Astra #1 + Gemini #2).
            if isinstance(board_summary, dict):
                pc_s = board_summary.get("peer_cross_test") or {}
                if isinstance(pc_s.get("confirmed_repro_scripts"), dict) and pc_s["confirmed_repro_scripts"]:
                    solve_required_repros.update(pc_s["confirmed_repro_scripts"])
                for adv_ref in list(pc_s.get("advisory_failed_refs") or []):
                    ev_tag = f"board_peer:{adv_ref}"
                    if ev_tag not in solve_unresolved_evidence:
                        solve_unresolved_evidence.append(ev_tag)
        elif eng == "parallel_race":
            if not verify_cmd and cur_pcfg.get("fallback_preset"):
                fb = str(cur_pcfg["fallback_preset"])
                _emit_progress(on_progress, f"[{tid_safe}] no verify_cmd -> delegating {cur_preset_name} to {fb}")
                fb_name, fb_cfg = get_preset(fb)
                return _run_preset_attempt(
                    fb_name,
                    fb_cfg,
                    cur_problem,
                    attempt_slot_override=attempt_slot_override,
                    attempt_initial_files=a_files,
                    attempt_initial_verify=a_verify,
                )
            eff_race_pool = _filter_pool_for_prompt(
                expand_parametric_pool(list(cur_pcfg.get("pool_models") or [p_model]), cat, cluster),
                cur_problem,
                m_info,
                p_model,
                cluster=cluster,
            )
            eff_fast_pool = (
                _filter_pool_for_prompt(
                    expand_parametric_pool(list(cur_pcfg.get("fast_pool") or []), cat, cluster),
                    cur_problem,
                    m_info,
                    p_model,
                    cluster=cluster,
                )
                if cur_pcfg.get("fast_pool")
                else None
            )
            a_passed, a_files, a_text, a_verify = _run_parallel_race(
                ws,
                cur_problem,
                workdir,
                norm_outputs,
                verify_cmd or "",
                eff_race_pool,
                fast_pool=eff_fast_pool,
                gate_tier=cur_gate_tier,
                effort=eff_override or cur_pcfg.get("wrk_effort", "medium"),
                cutoff_route=c_route,
                max_iters=max_iters,
                timeout_s=timeout_s,
                verify_lock=v_lock,
                on_progress=on_progress,
            )
        elif eng in ("cascade", "cascade_pool"):
            _prob_chars_c = len(cur_problem)
            def _fits_cascade_ctx(mid_c: str | None) -> bool:
                if not mid_c:
                    return False
                c_ctx = _effective_model_ctx(str(mid_c), None, cat=cat)
                if c_ctx <= 0:
                    return True
                return _prob_chars_c <= min(900000, int(c_ctx * 2.2))

            raw_fast = attempt_slot_override or cur_pcfg.get("fast_model") or p_model
            if is_m5_model(raw_fast) and m_info.get("m5_skipped_fallback_to_4090"):
                raw_fast = cur_pcfg.get("heavy_model") or cur_pcfg.get("slot_4090") or cat.default_model_for_node("rtx4090")
            _fast_pool_cand = list(dict.fromkeys([m for m in ([p_model] + list(p_models)) if m and _fits_cascade_ctx(m)])) or list(dict.fromkeys([m for m in ([p_model] + list(p_models)) if m]))
            fast_model = _pick_live_model(str(raw_fast), cluster, _fast_pool_cand)
            _slot4 = cur_pcfg.get("slot_4090")
            _use_slot4 = bool(
                attempt_slot_override
                and (is_3080_model(attempt_slot_override) or is_m5_model(attempt_slot_override))
                and _slot4
                and _is_model_available(str(_slot4), cluster)
                and _fits_cascade_ctx(str(_slot4))
            )
            raw_heavy = (
                cur_pcfg.get("heavy_model")
                or (_slot4 if _use_slot4 else None)
                or attempt_slot_override
                or p_model
            )
            _heavy_base = list(dict.fromkeys([m for m in ([p_model, fast_model] + list(p_models)) if m]))
            _heavy_pool_cand = [m for m in _heavy_base if _fits_cascade_ctx(m)] or _heavy_base
            heavy_model = _pick_live_model(str(raw_heavy), cluster, _heavy_pool_cand)
            heavy_raced = False
            attempted_any = False
            if skip_fast and a_verify:
                pass

            if (cur_gate_tier == "fast_single" or verify_cmd) and not skip_fast:
                attempted_any = True
                raw_fast_pool = list(cur_pcfg.get("fast_pool") or []) if not attempt_slot_override else []
                eff_fast_pool = (
                    _filter_pool_for_prompt(raw_fast_pool, cur_problem, m_info, fast_model, cluster=cluster)
                    if (len(raw_fast_pool) > 1 and verify_cmd)
                    else []
                )
                fast_eff = eff_override or str(cur_pcfg.get("fast_effort", "medium"))
                race_efforts: list[str] | None = None
                if (
                    cur_pcfg.get("heavy_in_fast_race")
                    and verify_cmd
                    and not attempt_slot_override
                    and heavy_model != fast_model
                    and heavy_model not in eff_fast_pool
                ):
                    base_pool = eff_fast_pool or [fast_model]
                    eff_fast_pool = [heavy_model] + base_pool
                    race_efforts = [eff_override or str(cur_pcfg.get("wrk_effort", "high"))] + [fast_eff] * len(base_pool)
                    heavy_raced = True
                if len(eff_fast_pool) > 1:
                    a_passed, a_files, a_text, a_verify = _run_fast_race(
                        ws,
                        cur_problem,
                        workdir,
                        norm_outputs,
                        verify_cmd,
                        eff_fast_pool,
                        fast_eff,
                        c_route,
                        timeout_s=timeout_s,
                        verify_lock=v_lock,
                        on_progress=on_progress,
                        efforts=race_efforts,
                    )
                else:
                    _emit_progress(
                        on_progress,
                        f"[{tid_safe}] fast-first attempt on {fast_model} (effort={fast_eff})",
                    )
                    fast_route = build_role_route(fast_model, fast_eff, "single")
                    a_passed, a_files, a_text, a_verify = _run_single_retry(
                        ws, cur_problem, workdir, norm_outputs, verify_cmd, fast_route, c_route,
                        max_iters=1, timeout_s=timeout_s, verify_lock=v_lock,
                        on_progress=on_progress,
                    )
                    if a_passed:
                        _emit_progress(on_progress, f"[{tid_safe}] fast-first PASSED on {fast_model}")

            if not a_passed and not ws.is_cancelled() and defer_escalation:
                a_deferred = True
                _emit_progress(on_progress, f"[{tid_safe}] fast attempt failed on {fast_model}; handing to a 4090 slot")

            # Guarantee unverified cascades (e.g., cascade-glimmer-8/22, cascade-fast-22) run >= 1 attempt! (Astra B2)
            run_heavy_single = (
                not a_passed
                and not ws.is_cancelled()
                and not a_deferred
                and not heavy_raced
                and (
                    (cur_pcfg.get("heavy_single_first") and verify_cmd)
                    or (not verify_cmd and not attempted_any)
                )
            )
            if run_heavy_single:
                attempted_any = True
                heavy_effort = eff_override or cur_pcfg.get("wrk_effort", "high")
                heavy_iters = max(1, int(cur_pcfg.get("heavy_single_iters", 1)))
                _emit_progress(
                    on_progress,
                    f"[{tid_safe}] heavy single-shot on {heavy_model} (effort={heavy_effort}, iters={heavy_iters})",
                )
                heavy_single_route = build_role_route(heavy_model, heavy_effort, "single")
                heavy_prompt = cur_problem
                if a_verify and a_verify.get("ran") and not a_verify.get("passed"):
                    heavy_prompt = (
                        f"{cur_problem}\n\nPRIOR FAST-RACE VERIFY FAILURE (avoid this mistake):\n"
                        f"{(a_verify.get('output') or '')[:2000]}"
                    )
                a_passed, h_files, h_text, h_verify = _run_single_retry(
                    ws, heavy_prompt, workdir, norm_outputs, verify_cmd, heavy_single_route, c_route,
                    max_iters=heavy_iters, timeout_s=timeout_s, verify_lock=v_lock,
                    on_progress=on_progress,
                )
                if h_files:
                    a_files = h_files
                if h_text:
                    a_text = h_text
                if h_verify is not None:
                    a_verify = h_verify
                if a_passed:
                    _emit_progress(on_progress, f"[{tid_safe}] heavy single-shot PASSED on {heavy_model}")

            if not a_passed and not ws.is_cancelled() and not a_deferred and not cur_pcfg.get("skip_multiagent"):
                raw_worker_pool = list(cur_pcfg.get("worker_pool") or []) if not attempt_slot_override else []
                eff_worker_pool = (
                    _filter_pool_for_prompt(raw_worker_pool, cur_problem, m_info, heavy_model, cluster=cluster, allow_empty=True)
                    if raw_worker_pool
                    else None
                )
                cascade_mgr_eff = eff_override or cur_pcfg.get("mgr_effort", "low")
                cascade_wrk_eff = eff_override or cur_pcfg.get("wrk_effort", "medium")
                _emit_progress(
                    on_progress,
                    f"[{tid_safe}] escalating to multiagent on {heavy_model} "
                    f"(mgr={cascade_mgr_eff}, wrk={cascade_wrk_eff}"
                    + (f", pool={_summarize_pool(eff_worker_pool)}" if eff_worker_pool else "")
                    + ")",
                )
                heavy_routes = build_multiagent_routes(
                    heavy_model,
                    mgr_effort=cascade_mgr_eff,
                    wrk_effort=cascade_wrk_eff,
                    use_json_mgr=bool(cur_pcfg.get("use_json_mgr", True)),
                    cutoff_model=c_model,
                )
                a_passed, a_files, a_text, a_verify = _run_multiagent(
                    ws, cur_problem, workdir, norm_outputs, verify_cmd, heavy_routes,
                    max_iters=max_iters,
                    parallel_workers=len(eff_worker_pool) if eff_worker_pool else 1,
                    worker_pool=eff_worker_pool,
                    pin_slot_sessions=bool(cur_pcfg.get("pin_slot_sessions", False)),
                    initial_files=a_files or None,
                    initial_verify=a_verify,
                    timeout_s=timeout_s,
                    verify_lock=v_lock,
                    on_progress=on_progress,
                )

            # Fixed hard-tail board/multiagent rescue (supports BOTH swarm_board AND multiagent/lead_fleet! Fixes Opus B2, Astra B4)
            eff_board_esc = board_escalate_preset or cur_pcfg.get("board_escalate_preset")
            if eff_board_esc:
                try:
                    _, _esc_chk = get_preset(str(eff_board_esc))
                    _esc_m4 = [
                        m for m in ([_esc_chk.get("slot_4090")] + list(_esc_chk.get("pool_models") or _esc_chk.get("board_pool") or []))
                        if m and is_4090_model(str(m))
                    ]
                    if _esc_m4:
                        _esc_fam = cat.family_of(str(_esc_m4[0])) or None
                        _esc_prof = cat.profile_of(str(_esc_m4[0])) or None
                        if _is_4090_busy_or_protected(cluster, cat, target_family=_esc_fam, target_profile=_esc_prof):
                            eff_board_esc = None
                except Exception:
                    pass
            if (
                not a_passed
                and not ws.is_cancelled()
                and not a_deferred
                and eff_board_esc
                and verify_cmd
                and classify_failure_kind(a_verify, cancelled=ws.is_cancelled()) == "GENUINE_ASSERTION"
            ):
                try:
                    esc_name, esc_cfg = get_preset(str(eff_board_esc))
                    esc_eng = esc_cfg.get("engine")
                    if esc_eng == "swarm_board":
                        esc_pool, _ = _effective_pool(esc_cfg, min_mac_free_pct, cluster=cluster)
                        esc_pool = _filter_pool_for_prompt(esc_pool, cur_problem, m_info, heavy_model, cluster=cluster)
                        if len(esc_pool) >= 2:
                            _emit_progress(on_progress, f"[{tid_safe}] hard-tail board rescue via {esc_name} ({len(esc_pool)} peers)")
                            b_ok, b_files, b_text, b_verify, b_summary = _run_swarm_board(
                                ws, cur_problem, workdir, norm_outputs, verify_cmd, esc_pool,
                                effort=eff_override or str(esc_cfg.get("wrk_effort", "high")),
                                lead_effort=eff_override or esc_cfg.get("lead_effort"),
                                max_iters=1,
                                max_tool_rounds=int(esc_cfg.get("max_tool_rounds", 0)),
                                max_wakes=int(esc_cfg.get("max_wakes", 1)),
                                max_posts_per_seat=int(esc_cfg.get("max_posts_per_seat", 4)),
                                max_msg_len=int(esc_cfg.get("max_msg_len", 600)),
                                require_peer_check=bool(esc_cfg.get("require_peer_check", True)),
                                peer_check_grace_s=float(esc_cfg.get("peer_check_grace_s", 30.0)),
                                coach_model=_eff_ps5_decision(esc_cfg, "coach_model"),
                                decision_model=_eff_ps5_decision(esc_cfg, "decision_model"),
                                timeout_s=timeout_s,
                                verify_lock=v_lock,
                                on_progress=on_progress,
                            )
                            board_summary = dict(b_summary, hard_tail_rescue_preset=esc_name)
                            if b_ok:
                                a_passed, a_files, a_text, a_verify = True, (b_files or a_files), (b_text or a_text), (b_verify or a_verify)
                        else:
                            _emit_progress(on_progress, f"[{tid_safe}] hard-tail rescue {esc_name} skipped: only {len(esc_pool)} live peer(s)")
                    else:
                        # Rescue preset is multiagent / lead_fleet / heterogeneous / single_retry -> execute it directly!
                        _emit_progress(on_progress, f"[{tid_safe}] hard-tail rescue via {esc_name} (engine={esc_eng})")
                        r_out = _run_preset_attempt(
                            esc_name,
                            esc_cfg,
                            cur_problem,
                            attempt_initial_files=a_files,
                            attempt_initial_verify=a_verify,
                        )
                        board_summary = {"hard_tail_rescue_preset": esc_name, "rescue_engine": esc_eng, "passed": bool(r_out["passed"])}
                        if r_out["passed"]:
                            a_passed = True
                            a_files = r_out["files"] or a_files
                            a_text = r_out["text"] or a_text
                            a_verify = r_out["verify"] or a_verify
                except Exception as exc:
                    _emit_progress(on_progress, f"[{tid_safe}] hard-tail rescue {eff_board_esc} failed: {type(exc).__name__}: {str(exc)[:180]}")
        else:
            raise ValueError(f"Unsupported engine '{eng}' in preset '{cur_preset_name}'")

        # Astra #1: Verify winning candidate against ALL solve-scoped confirmed reproducers!
        if a_passed and a_files and solve_required_repros:
            rep_ok, rep_fails = _replay_solve_required_repros(a_files)
            if not rep_ok:
                a_passed = False
                a_verify = {
                    "ran": True,
                    "passed": False,
                    "returncode": 1,
                    "output": "Candidate passed smoke verify_cmd but failed confirmed regression tests:\n" + "\n".join(rep_fails),
                }

        return {
            "passed": a_passed,
            "deferred": a_deferred,
            "files": a_files,
            "text": a_text,
            "verify": a_verify,
            "primary_model": p_model,
            "preset": cur_preset_name,
        }

    try:
        # Execute primary attempt inside the single outer publication owner
        att = _run_preset_attempt(
            preset_name,
            pcfg,
            full_problem,
            attempt_slot_override=slot_model_override,
            attempt_live_state=live_solver_state,
            attempt_initial_files=best_files or None,
            attempt_initial_verify=last_verify,
        )
        passed = bool(att["passed"])
        deferred = bool(att["deferred"])
        best_files = dict(att["files"] or {})
        final_text = str(att["text"] or "")
        last_verify = att["verify"]
        final_preset_name = str(att["preset"])
        final_primary_model = str(att["primary_model"])

        # Guarded fallback & cross-family escalation ladder (NEVER recursive, NEVER runs inside batch workers!)
        attempted_families: set[str] = set()
        fam0 = cat.family_of(final_primary_model)
        if fam0:
            attempted_families.add(fam0)

        # 1. Explicit preset fallback_preset (for single_retry, parallel_race, live_solver, etc.) on genuine failure
        fail_kind = classify_failure_kind(
            last_verify,
            cancelled=ws.is_cancelled(),
            infra_errors=sum(1 for c in ws.calls if c.get("infra_exhausted")),
        )
        if (
            not passed
            and not deferred
            and not ws.is_cancelled()
            and not in_batch_worker
            and verify_cmd
            and pcfg.get("fallback_preset")
            and fail_kind == "GENUINE_ASSERTION"
        ):
            fb = str(pcfg["fallback_preset"])
            if preset_name == "nano-solo" and fb == "gvs5h-nano-swarm32k" and len(full_problem) > 120000:
                fb = "gvs5h-nano-board"
            _emit_progress(on_progress, f"[{tid_safe}] auto-escalating {preset_name} to {fb} after verify failure")
            escalated_chain.append(fb)
            fb_name, fb_cfg = get_preset(fb)
            fb_m = str(fb_cfg.get("model") or fb_cfg.get("slot_4090") or "")
            if fb_m:
                _release_leases_for_profile_change(cat.node_of(fb_m), cat.profile_of(fb_m))
            else:
                _release_leases_for_profile_change()
            fb_problem = full_problem
            if last_verify and last_verify.get("output"):
                fb_problem = f"{full_problem}\n\nPRIOR ATTEMPT ({preset_name}) VERIFY FAILURE:\n{(last_verify.get('output') or '')[:2500]}"
            att2 = _run_preset_attempt(
                fb_name,
                fb_cfg,
                fb_problem,
                attempt_slot_override=slot_model_override if fb_cfg.get("engine") in ("cascade_pool", "multiagent_pool") else None,
                attempt_initial_files=best_files or None,
                attempt_initial_verify=last_verify,
            )
            passed = bool(att2["passed"])
            if att2["files"]:
                best_files = dict(att2["files"])
            if att2["text"]:
                final_text = str(att2["text"])
            if att2["verify"] is not None:
                last_verify = att2["verify"]
            final_preset_name = str(att2["preset"])
            final_primary_model = str(att2["primary_model"])
            fam1 = cat.family_of(final_primary_model)
            if fam1:
                attempted_families.add(fam1)

        # 2. Automatic cross-family catalog escalation ladder for single verified Auto tasks (OFF inside batch workers!)
        if (
            not passed
            and not deferred
            and not ws.is_cancelled()
            and verify_cmd
            and not in_batch_worker
            and requested_preset == "auto"
        ):
            for _step in range(2):
                fk = classify_failure_kind(
                    last_verify,
                    cancelled=ws.is_cancelled(),
                    infra_errors=sum(1 for c in ws.calls if c.get("infra_exhausted")),
                )
                if fk != "GENUINE_ASSERTION":
                    break
                # Gemini B3: Pass active tool presence into footprint so supports_tools=False models are skipped!
                active_tools_fp = PYTHON_WORKER_TOOL_SPECS if _worker_tools_enabled(ws) else None
                fp_cur = inspect_request_media_and_tokens([{"role": "user", "content": full_problem}], tools=active_tools_fp)
                next_m = next_escalation_model(
                    cat,
                    final_primary_model,
                    attempted_families,
                    fp_cur,
                    cluster,
                    allow_extreme=allow_extreme_escalation,
                    leases=cluster.get("leases") if isinstance(cluster, dict) else None,
                    telemetry=get_telemetry_store().snapshot_all(),
                )
                if not next_m:
                    break
                # Gemini A1: Release prior profile leases before switching to a different escalation model!
                _release_leases_for_profile_change(cat.node_of(next_m), cat.profile_of(next_m))
                nfam = cat.family_of(next_m)
                if nfam:
                    attempted_families.add(nfam)
                escalated_chain.append(next_m)
                _emit_progress(on_progress, f"[{tid_safe}] cross-family escalation -> {next_m} (after {final_primary_model} failed verify)")
                esc_problem = (
                    f"{full_problem}\n\nPRIOR FAMILY ({final_primary_model}) VERIFY FAILURE:\n"
                    f"{(last_verify.get('output') if last_verify else '')[:2500]}"
                )
                esc_pcfg = {
                    "engine": "single_retry",
                    "model": next_m,
                    "wrk_effort": eff_override or ("xhigh" if cat.rank_of(next_m) >= 3 else "high"),
                    "gate_model": None,
                }
                att_x = _run_preset_attempt(
                    f"escalate:{next_m}",
                    esc_pcfg,
                    esc_problem,
                    attempt_initial_files=best_files or None,
                    attempt_initial_verify=last_verify,
                )
                passed = bool(att_x["passed"])
                if att_x["files"]:
                    best_files = dict(att_x["files"])
                if att_x["text"]:
                    final_text = str(att_x["text"])
                if att_x["verify"] is not None:
                    last_verify = att_x["verify"]
                final_primary_model = str(att_x["primary_model"])
                final_preset_name = str(att_x["preset"])
                if passed:
                    break
    finally:
        # Astra #4: Stop/join all heartbeat threads FIRST so any in-flight lease expiry/loss is settled BEFORE
        # sampling lease_lost and making the publication decision!
        for lk in active_leases:
            lk.stop()
        if shared_lease_keeper is not None:
            if hasattr(shared_lease_keeper, "settle_and_check"):
                shared_lost, shared_conflict = shared_lease_keeper.settle_and_check()
            else:
                shared_lost = bool(getattr(shared_lease_keeper, "lease_lost", False))
                shared_conflict = bool(getattr(shared_lease_keeper, "lease_conflict", False))
        else:
            shared_lost, shared_conflict = False, False
        lease_lost = ever_lease_lost or shared_lost or any(bool(getattr(lk, "lease_lost", False)) for lk in active_leases)
        lease_conflict_flag = bool(
            ever_lease_conflict
            or shared_conflict
            or (last_verify or {}).get("returncode") == 409
            or any(bool(getattr(lk, "lease_conflict", False)) for lk in active_leases)
        )
        # Astra #2: Cancellation after verification MUST NOT report passed=True or publish files!
        if ws.is_cancelled() or lease_lost or lease_conflict_flag:
            passed = False
        # Single atomic publication owner: enforce concurrent-edit + symlink-identity guard on EVERY publication policy
        # (including omitted output_files against pre-run workspace digest snapshot!).
        concurrent_conflict = False
        did_publish = False
        written_digests: dict[str, str | None] = {}
        if passed and best_files:
            for rel in list(best_files.keys()):
                expected_d = _lookup_baseline_digest(originals_digest, workdir, rel)
                if not _path_digest_matches(workdir, rel, expected_d):
                    concurrent_conflict = True
                    break
            if not concurrent_conflict:
                _write_files_to_workdir(workdir, best_files)
                did_publish = True
                # Opus + Astra #4: Compute digests immediately from the published content BEFORE callbacks/telemetry!
                written_digests = {rel: _content_state_digest(workdir, rel, body) for rel, body in best_files.items()}
            else:
                passed = False
        elif norm_outputs and (ws.is_cancelled() or lease_lost or lease_conflict_flag or (apply_on_pass_only and verify_cmd)):
            _restore_originals(workdir, originals, originals_digest=originals_digest)
        elif best_files and not (ws.is_cancelled() or lease_lost or lease_conflict_flag or (apply_on_pass_only and verify_cmd)):
            for rel in list(best_files.keys()):
                expected_d = _lookup_baseline_digest(originals_digest, workdir, rel)
                if not _path_digest_matches(workdir, rel, expected_d):
                    concurrent_conflict = True
                    break
            if not concurrent_conflict:
                _write_files_to_workdir(workdir, best_files)
                did_publish = True
                written_digests = {rel: _content_state_digest(workdir, rel, body) for rel, body in best_files.items()}

    elapsed_s = round(time.monotonic() - t_start, 2)
    status_lbl = "CANCELLED" if ws.is_cancelled() else ("PASSED" if passed else "FAILED")
    _emit_progress(
        on_progress,
        f"[{tid_safe}] done: {status_lbl} (calls={len(ws.calls)}, elapsed={elapsed_s}s)",
    )
    total_ctok = sum(int(c.get("completion_tokens") or 0) for c in ws.calls)
    total_ptok = sum(int(c.get("prompt_tokens") or 0) for c in ws.calls)
    infra_errors = sum(1 for c in ws.calls if c.get("infra_exhausted"))
    # Astra #6: Attribute serving metadata & decode speed to the ACTUAL winning candidate!
    # Prefer explicit ws.winner_meta (set by race/board on the exact winning branch/round) so neither a failed
    # 4090 primary nor a failed Round 2 skews the winning model or decode_tps.
    _NON_WINNER_ROLES = {"adversarial_auditor", "test_board", "cutoff_summary", "decision", "triage", "coach"}
    winner_calls = [
        c for c in ws.calls
        if (c.get("served_model") or c.get("model"))
        and str(c.get("model") or "") != "jev-decision"
        and str(c.get("role") or "") not in _NON_WINNER_ROLES
        and not str(c.get("role") or "").startswith(("decision", "test_board", "auditor", "adversarial_auditor"))
    ]
    wmeta = getattr(ws, "winner_meta", None) if passed else None
    if isinstance(wmeta, dict) and (wmeta.get("served_model") or wmeta.get("model")):
        actual_served_model = str(wmeta.get("served_model") or wmeta.get("model"))
        served_mismatch = bool(wmeta.get("served_model_mismatch", False))
        avg_dec = float(wmeta["decode_tps"]) if wmeta.get("decode_tps") is not None else None
    else:
        win_seat = (board_summary or {}).get("winner_seat") if isinstance(board_summary, dict) else None
        seat_winner_calls = [c for c in winner_calls if win_seat and c.get("seat") == win_seat]
        primary_winner_calls = [
            c for c in winner_calls
            if cat.resolve_id(str(c.get("model") or "")) == cat.resolve_id(final_primary_model)
        ]
        attr_calls = seat_winner_calls or primary_winner_calls or winner_calls
        actual_served_model = (
            str(attr_calls[-1].get("served_model") or attr_calls[-1].get("model") or final_primary_model)
            if attr_calls
            else final_primary_model
        )
        served_mismatch = any(bool(c.get("served_model_mismatch")) for c in attr_calls) if attr_calls else any(
            bool(c.get("served_model_mismatch")) for c in ws.calls
        )
        dec_vals = [float(c["decode_tps"]) for c in attr_calls if c.get("decode_tps")]
        avg_dec = (sum(dec_vals) / len(dec_vals)) if dec_vals else None

    # Record verified telemetry outcome (excludes mocks <2s, cancelled, lease failures, infra errors, and unverified!)
    if not lease_conflict_flag and not lease_lost:
        try:
            get_telemetry_store().record_outcome(
                requested_model=final_primary_model,
                served_model=actual_served_model,
                profile=cat.profile_of(actual_served_model),
                domain=eff_tooling_domain,
                passed=passed,
                verified=bool(verify_cmd),
                cancelled=ws.is_cancelled(),
                infra_error=bool(infra_errors > 0 and not passed),
                elapsed_s=elapsed_s,
                decode_tps=avg_dec,
                run_id=tid_safe,
            )
        except Exception:
            pass

    wrote_files = sorted(best_files.keys()) if (did_publish and best_files) else []
    result: dict[str, Any] = {
        "task_id": tid_raw,
        "passed": passed,
        "verified": bool(verify_cmd),
        "outcome": "cancelled" if ws.is_cancelled() else (("passed" if passed else "failed") if verify_cmd else "unverified"),
        "cancelled": ws.is_cancelled(),
        "lease_conflict": lease_conflict_flag,
        "lease_lost": lease_lost,
        "concurrent_edit_conflict": concurrent_conflict,
        "conflict_reason": "Concurrent external edit detected before publication" if concurrent_conflict else None,
        "preset": final_preset_name,
        "slot_4090": pcfg.get("slot_4090"),
        "primary_model": final_primary_model,
        "served_model": actual_served_model,
        "served_model_mismatch": served_mismatch,
        "decode_tps": round(avg_dec, 2) if avg_dec is not None else None,
        "escalated_chain": escalated_chain or None,
        "gate_tier": gate_tier,
        "elapsed_s": elapsed_s,
        "calls": len(ws.calls),
        "prompt_tokens": total_ptok,
        "completion_tokens": total_ctok,
        "infra_errors": infra_errors,
        "parse_fallbacks": len(ws.parse_fallbacks),
        "files_written": wrote_files,
        "written_digests": written_digests,
        "verify": last_verify,
        "notes_tail": ws.read("notes.md")[-2000:].strip(),
        "final_text": final_text[:4000] if not norm_outputs else "",
        "artifact_dir": str(artifact_dir),
        "mac_guard": mac_info or None,
    }
    if deferred:
        result["deferred_escalation"] = True
    if solve_unresolved_evidence:
        result["unresolved_evidence"] = list(solve_unresolved_evidence)
    if board_summary is not None:
        result["board"] = board_summary
    if out_live_state is not None:
        result["live_solver_state"] = out_live_state
    ws.write("result.json", json.dumps(result, indent=2))
    return result


def _task_fingerprint(
    item: dict[str, Any],
    default_workdir: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Stable content fingerprint of a batch item including context_files content SHA-256 (Astra #6)."""
    wd = str(item.get("workdir") or default_workdir or os.getcwd())
    ctx_hashes: dict[str, str | None] = {}
    for spec in sorted(str(p) for p in (item.get("context_files") or [])):
        path_part = re.sub(r":\d+-\d+$", "", spec.strip())
        p = Path(path_part)
        if not p.is_absolute():
            p = Path(wd) / p
        ctx_hashes[spec] = _file_sha256(p)
    payload: dict[str, Any] = {
        "task": str(item.get("task") or ""),
        "verify_cmd": str(item.get("verify_cmd") or ""),
        "output_files": sorted(str(p) for p in (item.get("output_files") or [])),
        "context_files": ctx_hashes,
        "workdir": str(item.get("workdir") or default_workdir or ""),
    }
    eff_fp = resolve_effort_override(item.get("reasoning_effort"), reasoning_effort)
    if eff_fp is not None:
        payload["reasoning_effort"] = eff_fp
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _extract_failure_signature(output: str) -> str:
    """Extract the substantive exception/assertion line rather than generic unittest summary lines."""
    lines = [ln.strip() for ln in str(output or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    generic_re = re.compile(r"^(?:FAILED\s*\(|Ran\s+\d+\s+test|OK$|\-+|=+)", re.IGNORECASE)
    exc_re = re.compile(r"\b(?:Error|Exception|AssertionError|FAIL:|ERROR:|Traceback)\b")
    for ln in reversed(lines):
        if exc_re.search(ln) and not generic_re.match(ln):
            return ln[:140]
    for ln in reversed(lines):
        if not generic_re.match(ln):
            return ln[:140]
    return lines[-1][:140]


def _should_abort_wave_escalation(results: list[dict[str, Any]]) -> tuple[bool, str]:
    """Systemic-failure circuit breaker: prevent climbing tiers on broken verify_cmd / OOM / mass failure."""
    if not results:
        return True, "empty_wave"
    total = len(results)
    failed = [r for r in results if not r.get("passed") and not r.get("cancelled")]
    if not failed:
        return True, "all_passed"
    # Check if failures are non-retryable infra/verify bugs
    infra_cnt = 0
    sigs: dict[str, int] = {}
    for r in failed:
        fk = classify_failure_kind(r.get("verify"), cancelled=bool(r.get("cancelled")), infra_errors=int(r.get("infra_errors") or 0))
        if fk in ("INFRA_FATAL", "CANCELLED"):
            infra_cnt += 1
        sig = _extract_failure_signature(str((r.get("verify") or {}).get("output") or ""))
        if sig:
            sigs[sig] = sigs.get(sig, 0) + 1
    if infra_cnt == len(failed):
        return True, "all_failures_infra_fatal"
    passed_cnt = total - len(failed)
    if total >= 8 and (passed_cnt / total) < 0.15:
        return True, f"low_wave1_pass_rate({passed_cnt}/{total})"
    if len(failed) >= 5 and sigs:
        top_sig_cnt = max(sigs.values())
        if (top_sig_cnt / len(failed)) >= 0.60:
            return True, f"identical_error_burst({top_sig_cnt}/{len(failed)})"
    return False, ""


def solve_batch(
    *,
    tasks: list[dict[str, Any]],
    preset: str = "auto",
    default_workdir: str | None = None,
    max_parallel: int | None = None,
    max_iters: int = 5,
    timeout_s: int = 120,
    apply_on_pass_only: bool = True,
    checkpoint_file: str | None = None,
    min_mac_free_pct: int | None = None,
    on_progress: Callable[[str], None] | None = None,
    cluster_override: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    wave_escalate: bool = False,
    max_wave3_tasks: int = 10,
    reasoning_effort: str | None = None,
    _shared_batch_written: tuple[dict[str, dict[str, str | None]], threading.Lock] | None = None,
) -> dict[str, Any]:
    """Run multiple independent tasks concurrently across the preset's GPU slot pool (zero mid-batch 4090 swaps)."""
    batch_eff_override = normalize_effort_override(reasoning_effort)
    for _it in tasks:
        if _it.get("reasoning_effort") is not None:
            normalize_effort_override(_it.get("reasoning_effort"))
    if os.environ.get("GVS5H_IN_WORKER_SANDBOX") == "1":
        raise RuntimeError(
            "Refusing recursive solve_batch inside an active GVS5H worker sandbox. "
            "Edit files directly with write_file/edit_file and run verify_cmd instead."
        )
    t0 = time.monotonic()
    cluster = cluster_override if cluster_override is not None else _cluster_availability(min_mac_free_pct)
    requested_preset = (preset or "auto").strip()
    route_info: dict[str, Any] | None = None
    if requested_preset in ("auto", "daily"):
        resolved_preset, route_info = resolve_batch_preset(
            requested_preset,
            tasks=tasks,
            cluster=cluster,
            default_workdir=default_workdir,
        )
        if route_info and route_info.get("summary"):
            _emit_progress(on_progress, route_info["summary"])
        preset_name, pcfg = get_preset(resolved_preset)
    else:
        preset_name, pcfg = get_preset(requested_preset)

    # Assign UNIQUE stable task IDs once up front avoiding collisions with explicit IDs (Astra #6)!
    used_task_ids: set[str] = {
        str(it.get("id") or it.get("task_id")).strip()
        for it in tasks
        if it.get("id") or it.get("task_id")
    }
    normalized_tasks: list[dict[str, Any]] = []
    auto_seq = 1
    for item in tasks:
        it_copy = dict(item)
        if not it_copy.get("id") and not it_copy.get("task_id"):
            while f"task_{auto_seq}" in used_task_ids:
                auto_seq += 1
            cand_id = f"task_{auto_seq}"
            used_task_ids.add(cand_id)
            it_copy["id"] = cand_id
            auto_seq += 1
        normalized_tasks.append(it_copy)
    tasks = normalized_tasks

    # Astra B7 / #3 / #4: Explicit zero-call per-item failure when routing marked unavailable OR all nodes are offline!
    # Check BEFORE any secondary PS5 classify_work_ps5 call so unavailable batches send zero network requests.
    if (route_info and route_info.get("unavailable")) or served.nothing_available(cluster):
        unavail_results = [
            {
                "task_id": str(it.get("id") or it.get("task_id") or f"task_{i + 1}"),
                "passed": False,
                "unavailable": True,
                "cancelled": False,
                "preset": preset_name,
                "primary_model": "",
                "elapsed_s": 0.0,
                "calls": 0,
                "completion_tokens": 0,
                "files_written": [],
                "error": "No eligible cluster node available",
                "verify": {"ran": False, "passed": False, "returncode": -1, "output": "No eligible cluster node available"},
            }
            for i, it in enumerate(tasks)
        ]
        return {
            "preset": preset_name,
            "slot_4090": pcfg.get("slot_4090"),
            "unavailable": True,
            "concurrency": 0,
            "total": len(tasks),
            "completed": len(unavail_results),
            "passed": 0,
            "failed": len(unavail_results),
            "resumed_from_checkpoint": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "total_completion_tokens": 0,
            "aggregate_tok_s": 0.0,
            "failed_ids": [r["task_id"] for r in unavail_results],
            "results": unavail_results,
        }

    cat = get_catalog()
    pool_models, mac_info = _effective_pool(pcfg, min_mac_free_pct, cluster=cluster)
    # Astra R18 #3: Check zero-4090 helper eligibility BEFORE calling remote PS5 classify_work_ps5 so unavailable
    # explicit zero-4090 presets make ZERO /v1/decision calls and ZERO chat calls!
    if not pool_models and _zero_4090_preset_unavailable(preset_name, pcfg, pool_models, cluster):
        unavail_results = [
            {
                "task_id": str(it.get("id") or it.get("task_id") or f"task_{i + 1}"),
                "passed": False,
                "unavailable": True,
                "cancelled": False,
                "preset": preset_name,
                "primary_model": "",
                "elapsed_s": 0.0,
                "calls": 0,
                "completion_tokens": 0,
                "files_written": [],
                "error": f"No eligible helper node available for {preset_name}",
                "verify": {"ran": False, "passed": False, "returncode": -1, "output": f"No eligible helper node available for {preset_name}"},
            }
            for i, it in enumerate(tasks)
        ]
        return {
            "preset": preset_name,
            "slot_4090": pcfg.get("slot_4090"),
            "unavailable": True,
            "concurrency": 0,
            "total": len(tasks),
            "completed": len(unavail_results),
            "passed": 0,
            "failed": len(unavail_results),
            "resumed_from_checkpoint": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "total_completion_tokens": 0,
            "aggregate_tok_s": 0.0,
            "failed_ids": [r["task_id"] for r in unavail_results],
            "results": unavail_results,
        }

    batch_tooling_domain = str((route_info or {}).get("tooling_domain") or "none")
    batch_tool_mode = (route_info or {}).get("tool_mode")
    batch_board_policy = (route_info or {}).get("board_policy") or {}
    batch_escalate_board = batch_board_policy.get("escalate_board_preset")
    batch_shared_shelf_dir: str | None = None
    if batch_board_policy.get("shared_shelf_batch"):
        shelf_path = _artifact_root() / f"batch_shelf_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}"
        shelf_path.mkdir(parents=True, exist_ok=True)
        batch_shared_shelf_dir = str(shelf_path)
    ps5_avail = bool((cluster.get("ps5") or {}).get("available", True)) if isinstance(cluster, dict) else True
    if (
        route_info is None
        and (batch_tooling_domain == "none" or not batch_tool_mode)
        and tasks
    ):
        sample_blob = "\n---\n".join(str(it.get("task") or "")[:600] for it in tasks[:3] if it.get("task"))
        if sample_blob.strip():
            cls_batch = classify_work_ps5(
                sample_blob,
                task_count=len(tasks),
                has_verify_cmd=any(bool(it.get("verify_cmd")) for it in tasks),
                decision_fn=gateway_decision,
                use_remote=ps5_avail,
            )
            if batch_tooling_domain == "none":
                batch_tooling_domain = str(cls_batch.get("tooling_domain") or "none")
            if not batch_tool_mode:
                batch_tool_mode = cls_batch.get("tool_mode")
    # Preserve warm catalogued 3080 profile chosen by _offload_route (e.g. qwen4-3080-256k on 3080-only) in solve_batch
    # ONLY when it fits the batch's largest item within the 2.2x packing budget!
    if (
        preset_name == "3080-only"
        and route_info
        and route_info.get("orchestrator_model")
        and cat.node_of(str(route_info["orchestrator_model"])) == "rtx3080"
        and route_info["orchestrator_model"] != cat.default_model_for_node("rtx3080")
    ):
        warm_r3 = str(route_info["orchestrator_model"])
        max_batch_item_chars = max(
            (_estimate_item_prompt_chars(it, default_workdir=default_workdir) for it in tasks),
            default=0,
        )
        if max_batch_item_chars <= int(cat.ctx_of(warm_r3) * 2.2):
            pool_models = [warm_r3] * max(1, min(len(pool_models) or 1, cat.slots_of(warm_r3)))
    if (
        cluster_override is None
        and pcfg.get("uses_m5")
        and mac_info.get("m5_skipped_fallback_to_4090")
    ):
        m5_init = cluster.get("m5_pro") or {}
        raw_m5 = [m for m in (pcfg.get("pool_models") or []) if is_m5_model(m)]
        if raw_m5 and m5_init.get("state") == "low_ram" and m5_init.get("splash_ready") is not False:
            # Keep one standby M5 slot so transient startup memory_pressure dips can recover mid-batch.
            pool_models = list(pool_models) + [raw_m5[0]]
            mac_info["m5_standby_reprobe"] = True

    if not pool_models:
        # Opus NB #1 + Gemini #2A + Astra #3: Zero-4090 presets (pool_models OR model-based like mbp-1m/nano-3080-solo/gvs5h-offload*)
        # must NEVER spill onto the 4090 or dispatch to a leased helper!
        if _zero_4090_preset_unavailable(preset_name, pcfg, pool_models, cluster):
            unavail_results = [
                {
                    "task_id": str(it.get("id") or it.get("task_id") or f"task_{i + 1}"),
                    "passed": False,
                    "unavailable": True,
                    "cancelled": False,
                    "preset": preset_name,
                    "primary_model": "",
                    "elapsed_s": 0.0,
                    "calls": 0,
                    "completion_tokens": 0,
                    "files_written": [],
                    "error": f"No eligible helper node available for {preset_name}",
                    "verify": {"ran": False, "passed": False, "returncode": -1, "output": f"No eligible helper node available for {preset_name}"},
                }
                for i, it in enumerate(tasks)
            ]
            return {
                "preset": preset_name,
                "slot_4090": pcfg.get("slot_4090"),
                "unavailable": True,
                "concurrency": 0,
                "total": len(tasks),
                "completed": len(unavail_results),
                "passed": 0,
                "failed": len(unavail_results),
                "resumed_from_checkpoint": 0,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "total_completion_tokens": 0,
                "aggregate_tok_s": 0.0,
                "failed_ids": [r["task_id"] for r in unavail_results],
                "results": unavail_results,
            }
        m = _pick_live_model(
            pcfg.get("model") or pcfg.get("heavy_model") or pcfg.get("plan_model") or "qwen4-35b-a3b-swarm",
            cluster,
        )
        raw_fallback_slots = [m] * int(pcfg.get("max_parallel", 1))
        # Astra B5 / #4: Cap fallback M5 pool to m5_max_lanes (1) so offline workloads NEVER flood M5 with 8 workers!
        pool_models, _ = _cap_m5_lanes(raw_fallback_slots, mac_info)
        if not pool_models:
            pool_models = [m]

    concurrency = min(
        int(max_parallel or pcfg.get("max_parallel", len(pool_models))),
        max(1, len(pool_models)),
        max(1, len(tasks)),
    )
    _emit_progress(
        on_progress,
        f"[batch] starting {len(tasks)} task(s) preset={preset_name} concurrency={concurrency}",
    )

    # Load resumable checkpoint with task fingerprint + output existence verification (Astra #6!)
    done_by_id: dict[str, dict[str, Any]] = {}
    ckpt_lock = threading.Lock()
    if checkpoint_file and os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("task_id") and rec.get("passed"):
                        done_by_id[rec["task_id"]] = rec
                except Exception:
                    continue

    cat = get_catalog()
    tel_snap = get_telemetry_store().snapshot_all()
    active_slots = pool_models[:concurrency]
    fast_4090_slots = sum(1 for m in active_slots if is_4090_model(m))
    slow_slots = len(active_slots) - fast_4090_slots
    raw_tail = pcfg.get("slow_tail_cutoff")
    if raw_tail is not None:
        tail_cutoff = max(0, int(raw_tail)) if (fast_4090_slots > 0 and slow_slots > 0) else 0
    elif fast_4090_slots > 0 and slow_slots > 0:
        fast_models = [m for m in active_slots if is_4090_model(m)]
        slow_models = [m for m in active_slots if not is_4090_model(m)]
        # Opus #7: Use loaded PER-SLOT batch speed (not single-stream speed!) so 3080/M5 stay active!
        fast_tps = cat.batch_slot_tps_of(fast_models[0])
        slow_tps = cat.batch_slot_tps_of(slow_models[0])
        tail_cutoff = compute_dynamic_tail_cutoff(fast_4090_slots, fast_tps, slow_tps)
    else:
        tail_cutoff = 0

    results: list[dict[str, Any]] = []
    skipped = 0
    completed_count = 0
    progress_lock = threading.Lock()
    pending_items: list[tuple[int, dict[str, Any]]] = []

    for idx, item in enumerate(tasks):
        tid = str(item.get("id") or item.get("task_id") or f"task_{idx + 1}")
        fp_item = _task_fingerprint(item, default_workdir, reasoning_effort=batch_eff_override)
        prev_rec = done_by_id.get(tid)
        # Astra #6: Verify fingerprint match AND that all declared output_files exist AND match recorded SHA-256 hashes!
        item_wd = str(item.get("workdir") or default_workdir or os.getcwd())
        outs_ok = True
        saved_hashes = prev_rec.get("output_hashes") if isinstance(prev_rec, dict) else None
        check_outputs: set[str] = {normalize_rel_path(str(rel)) for rel in (item.get("output_files") or []) if str(rel).strip()}
        if isinstance(prev_rec, dict):
            for rel in (prev_rec.get("files_written") or []):
                if str(rel).strip():
                    check_outputs.add(normalize_rel_path(str(rel)))
        if isinstance(saved_hashes, dict):
            for rel in saved_hashes.keys():
                if str(rel).strip():
                    check_outputs.add(normalize_rel_path(str(rel)))
        for rel_n in sorted(check_outputs):
            p_out = Path(item_wd) / rel_n
            if not p_out.exists():
                outs_ok = False
                break
            # Astra #6: Require complete recorded SHA-256 hashes before trusting any checkpoint (including implicit outputs!)
            if not isinstance(saved_hashes, dict) or rel_n not in saved_hashes:
                outs_ok = False
                break
            if _file_sha256(p_out) != saved_hashes[rel_n]:
                outs_ok = False
                break
        if prev_rec and outs_ok and (not prev_rec.get("task_fingerprint") or prev_rec.get("task_fingerprint") == fp_item):
            rec = dict(prev_rec, resumed_from_checkpoint=True)
            results.append(rec)
            skipped += 1
            completed_count += 1
            _emit_progress(
                on_progress,
                f"[batch] [{completed_count}/{len(tasks)}] {rec.get('task_id')} "
                f"{'CANCELLED' if rec.get('cancelled') else ('PASSED' if rec.get('passed') else 'FAILED')} "
                f"({rec.get('primary_model')}, {rec.get('elapsed_s', 0)}s)",
            )
        else:
            pending_items.append((idx, item))

    # Astra #2: Capture per-item baseline digests BEFORE Wave 1 so deferred M5->4090 handoffs and Wave 2/3
    # retries NEVER recapture a concurrent external edit and silently overwrite it!
    item_pre_digests: dict[str, dict[str, str | None]] = {}
    _wd_snap_cache: dict[str, dict[str, str | None]] = {}
    for idx_d, item_d in pending_items:
        tid_d = str(item_d.get("id") or item_d.get("task_id") or f"task_{idx_d + 1}")
        if isinstance(item_d.get("_pre_captured_originals_digest"), dict):
            item_pre_digests[tid_d] = dict(item_d["_pre_captured_originals_digest"])
            continue
        wd_d = str(item_d.get("workdir") or default_workdir or os.getcwd())
        outs_d = [normalize_rel_path(str(p)) for p in (item_d.get("output_files") or []) if str(p).strip()]
        if outs_d:
            item_pre_digests[tid_d] = {rel: _path_state_digest(wd_d, rel) for rel in outs_d}
        else:
            if wd_d not in _wd_snap_cache:
                _wd_snap_cache[wd_d] = _snapshot_workspace_digests(wd_d)
            item_pre_digests[tid_d] = dict(_wd_snap_cache[wd_d])

    # Opus Blocker 2: Files this batch published itself (a kept failed attempt or an earlier item in the same
    # batch) are NOT external edits: when an attempt starts, advance its baseline to the batch's own last write,
    # but ONLY if that exact version is still untouched on disk!
    if _shared_batch_written is not None:
        batch_written, batch_written_lock = _shared_batch_written
    else:
        batch_written = {}
        batch_written_lock = threading.Lock()

    def _item_baseline(tid: str, item: dict[str, Any]) -> dict[str, str | None] | None:
        base = item_pre_digests.get(tid)
        if base is None:
            return None
        base = dict(base)
        wd = os.path.realpath(str(item.get("workdir") or default_workdir or os.getcwd()))
        with batch_written_lock:
            own = dict(batch_written.get(wd) or {})
        # Always advance baseline to this batch's own last write (including symlink aliases), so BOTH external
        # edits AND external reverts back to the pre-batch version diverge from `own` and trigger a conflict!
        base.update(own)
        for rel, digest in list(base.items()):
            target = digest[len("link:"):].partition("|")[0] if (digest or "").startswith("link:") else ""
            if target and own.get(target):
                raw_d = own[target]
                if raw_d and not raw_d.startswith("link:"):
                    base[rel] = f"link:{target}|{raw_d}"
        return base

    def _record_batch_writes(item: dict[str, Any], res: dict[str, Any]) -> None:
        wd = os.path.realpath(str(item.get("workdir") or default_workdir or os.getcwd()))
        wd_map: dict[str, str | None] = {}
        for rel, digest in (res.pop("written_digests", None) or {}).items():
            if digest is None:
                continue
            wd_map[rel] = digest
            if digest.startswith("link:"):
                t_rel, _, t_d = digest[len("link:"):].partition("|")
                if t_rel and t_d and t_d != "__MISSING__":
                    wd_map[t_rel] = t_d
        if wd_map:
            with batch_written_lock:
                batch_written.setdefault(wd, {}).update(wd_map)

    work_lock = threading.Lock()
    next_idx = 0
    # Failed fast attempts from 3080/M5 slots wait here for a 4090 slot, so the slow slot moves on to
    # its next task instead of idling while the 4090 escalation runs in its thread. Cap concurrent
    # escalations on the 4090 while fresh work remains so retries can never starve all 4090 slots.
    escalations: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    slow_inflight = 0
    esc_inflight = 0
    max_esc_inflight = max(1, fast_4090_slots // 2) if fast_4090_slots > 1 else 1
    defer_slow = pcfg["engine"] == "cascade_pool" and fast_4090_slots > 0 and slow_slots > 0

    m5_live_lock = threading.Lock()
    m5_live_state: dict[str, Any] = {
        "available": bool((cluster.get("m5_pro") or {}).get("available", True)),
        "mac_info": dict(mac_info),
        "last_check": time.monotonic(),
        "resumed": False,
    }

    def _cluster_with_m5(ok: bool, info: dict[str, Any]) -> dict[str, Any]:
        c = dict(cluster)
        m5_state = "available" if ok else (
            "low_ram"
            if (info.get("free_pct") is not None and info.get("free_pct") < info.get("min_free_pct", 15))
            else "offline"
        )
        c["m5_pro"] = {"available": bool(ok), "state": m5_state, **dict(info or {})}
        return c

    def _check_m5_live() -> tuple[bool, dict[str, Any]]:
        if cluster_override is not None:
            return bool((cluster.get("m5_pro") or {}).get("available", True)), cluster
        now_m = time.monotonic()
        with m5_live_lock:
            if now_m - m5_live_state["last_check"] < _M5_REPROBE_INTERVAL_S:
                return m5_live_state["available"], _cluster_with_m5(m5_live_state["available"], m5_live_state["mac_info"])
            ok, fresh_info = check_mac_resources(min_mac_free_pct)
            prev_ok = m5_live_state["available"]
            m5_live_state["available"] = bool(ok)
            m5_live_state["mac_info"] = dict(fresh_info or {})
            m5_live_state["last_check"] = time.monotonic()
            if ok and not prev_ok:
                m5_live_state["resumed"] = True
                _emit_progress(
                    on_progress,
                    f"[batch] M5 Pro resumed (free_pct={fresh_info.get('free_pct')}, splash_ready={fresh_info.get('splash_ready')})",
                )
            elif not ok and prev_ok:
                _emit_progress(
                    on_progress,
                    f"[batch] M5 Pro paused (free_pct={fresh_info.get('free_pct')}, splash_ready={fresh_info.get('splash_ready')})",
                )
            return m5_live_state["available"], _cluster_with_m5(m5_live_state["available"], m5_live_state["mac_info"])

    def _slot_worker(slot_model: str) -> None:
        nonlocal next_idx, completed_count, slow_inflight, esc_inflight
        is_slow = not is_4090_model(slot_model)
        is_m5_slot = is_m5_model(slot_model)
        m5_only_pool = all(is_m5_model(m) for m in active_slots)
        m5_down_since: float | None = None
        defer = defer_slow and is_slow
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return
            slot_cluster = cluster
            if is_m5_slot and cluster_override is None:
                with work_lock:
                    rem_now = len(pending_items) - next_idx
                if rem_now <= 0 or (tail_cutoff > 0 and rem_now <= tail_cutoff):
                    return
                m5_ok, slot_cluster = _check_m5_live()
                if not m5_ok:
                    if m5_down_since is None:
                        m5_down_since = time.monotonic()
                    if m5_only_pool and (time.monotonic() - m5_down_since) >= 30.0:
                        # Bounded exit when the sole M5 lane stays unavailable (fixes infinite wait!)
                        return
                    time.sleep(min(1.0, max(0.02, _M5_REPROBE_INTERVAL_S / 4.0)))
                    continue
                m5_down_since = None
            prior: dict[str, Any] | None = None
            took_esc = False
            with work_lock:
                rem = len(pending_items) - next_idx
                if not is_slow and escalations and (rem <= 0 or esc_inflight < max_esc_inflight):
                    idx, item, prior = escalations.pop(0)
                    esc_inflight += 1
                    took_esc = True
                else:
                    if rem <= 0:
                        if is_slow or (slow_inflight == 0 and not escalations):
                            return
                        idx = -1
                    elif is_slow and tail_cutoff > 0 and rem <= tail_cutoff:
                        return
                    else:
                        idx, item = pending_items[next_idx]
                        next_idx += 1
                        if defer:
                            slow_inflight += 1
            if idx < 0:
                time.sleep(0.5)  # a slow slot may still hand a task to the 4090
                continue
            tid = str(item.get("id") or item.get("task_id") or f"task_{idx + 1}")
            try:
                res = _run_slot_task(item, tid, slot_model, defer=defer, prior=prior, slot_cluster=slot_cluster)
            except BaseException:
                with work_lock:
                    if defer:
                        slow_inflight -= 1
                    if took_esc:
                        esc_inflight -= 1
                raise
            if took_esc:
                with work_lock:
                    esc_inflight -= 1
            if defer:
                with work_lock:
                    if res.get("deferred_escalation"):
                        escalations.append((idx, item, res))
                    slow_inflight -= 1
                if res.get("deferred_escalation"):
                    continue
            if prior is not None:
                res = _merge_escalated(prior, res)
            _record(res)

    def _merge_escalated(first: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        merged = dict(res)
        for k in ("calls", "prompt_tokens", "completion_tokens", "infra_errors", "parse_fallbacks"):
            merged[k] = int(res.get(k) or 0) + int(first.get(k) or 0)
        merged["elapsed_s"] = round(float(res.get("elapsed_s") or 0) + float(first.get("elapsed_s") or 0), 2)
        merged["escalated_from"] = first.get("primary_model")
        return merged

    batch_lease_run_id: str | None = None
    batch_lease_keeper: LeaseKeeper | None = None

    def _run_slot_task(
        item: dict[str, Any],
        tid: str,
        slot_model: str,
        *,
        defer: bool,
        prior: dict[str, Any] | None,
        slot_cluster: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff_c = slot_cluster if slot_cluster is not None else cluster
        eff_override = slot_model if pcfg["engine"] in ("multiagent_pool", "cascade_pool") else None
        eff_max_ctx_override: int | None = None
        # Astra R18 #4b + Astra R19 #4a/#4b + Gemini R19 #1 + Opus R19 N1/N2:
        # In mixed-size batches or capped presets, promote individual outlier items exceeding the slot's
        # effective packable budget to an eligible higher-context model (respecting preset node boundaries,
        # zero mid-batch 4090 swaps, M5-before-3080 priority, and the 900K hard pack cap), or return item-level
        # unavailable instead of silently truncating!
        eff_model_for_cap = eff_override or slot_model
        if eff_model_for_cap:
            item_chars = _estimate_item_prompt_chars(item, default_workdir=default_workdir)
            slot_pack_cap = min(900000, int(_effective_model_ctx(eff_model_for_cap, None, cat=cat) * 2.2))
            if pcfg.get("max_context_chars") is not None:
                slot_pack_cap = min(slot_pack_cap, int(pcfg["max_context_chars"]))
            if item_chars > slot_pack_cap:
                r4_blk = _is_4090_blocked_for_auto(eff_c) if isinstance(eff_c, dict) else False
                preset_allows_4090 = _preset_uses_4090(preset_name)
                raw_pm = [
                    str(m.get("model")) if isinstance(m, dict) and m.get("model") else str(m)
                    for m in (pcfg.get("pool_models") or [])
                    if isinstance(m, str) or (isinstance(m, dict) and m.get("model"))
                ]
                preset_allows_m5 = bool(
                    requested_preset in ("auto", "daily")
                    or pcfg.get("uses_m5")
                    or any(is_m5_model(m) for m in raw_pm)
                )
                preset_allows_3080 = bool(
                    requested_preset in ("auto", "daily")
                    or any(is_3080_model(m) for m in raw_pm)
                    or is_3080_model(str(pcfg.get("model") or ""))
                )
                promo_order: list[str] = []
                if preset_allows_4090 and not r4_blk:
                    slot4 = pcfg.get("slot_4090")
                    if slot4:
                        promo_order.append(str(slot4))
                    r4_def = cat.default_model_for_node("rtx4090")
                    if r4_def and (not slot4 or cat.profile_of(r4_def) == cat.profile_of(str(slot4))):
                        if r4_def not in promo_order:
                            promo_order.append(r4_def)
                if preset_allows_m5:
                    m5_def = cat.default_model_for_node("m5_pro")
                    if m5_def:
                        promo_order.append(m5_def)
                if preset_allows_3080:
                    r3_def = cat.default_model_for_node("rtx3080")
                    if r3_def:
                        promo_order.append(r3_def)
                if served.discovered(cfg_now := load_config()):
                    promo_order = served.chat_models(cfg_now)
                promoted = next(
                    (
                        m_c
                        for m_c in promo_order
                        if m_c
                        and _is_model_available(m_c, eff_c)
                        and item_chars <= min(900000, int(_effective_model_ctx(m_c, None, cat=cat) * 2.2))
                    ),
                    None,
                )
                if promoted:
                    eff_override = promoted
                    eff_max_ctx_override = min(900000, max(60000, int(_effective_model_ctx(promoted, None, cat=cat) * 2.4)))
                else:
                    return {
                        "task_id": tid,
                        "passed": False,
                        "verified": bool(item.get("verify_cmd")),
                        "outcome": "unavailable",
                        "unavailable": True,
                        "cancelled": False,
                        "preset": preset_name,
                        "primary_model": eff_model_for_cap,
                        "elapsed_s": 0.0,
                        "calls": 0,
                        "files_written": [],
                        "error": f"Item context ({item_chars} chars) exceeds all eligible models",
                        "verify": {"ran": False, "passed": False, "returncode": -1, "output": "Item context exceeds all eligible models"},
                    }
        item_eff = resolve_effort_override(item.get("reasoning_effort"), batch_eff_override)
        res = solve_task(
            task=str(item["task"]),
            workdir=str(item.get("workdir") or default_workdir or os.getcwd()),
            preset=preset_name,
            output_files=item.get("output_files"),
            context_files=item.get("context_files"),
            verify_cmd=item.get("verify_cmd"),
            max_iters=int(item.get("max_iters", max_iters)),
            timeout_s=int(item.get("timeout_s", timeout_s)),
            apply_on_pass_only=bool(item.get("apply_on_pass_only", apply_on_pass_only)),
            task_id=tid,
            slot_model_override=eff_override,
            min_mac_free_pct=min_mac_free_pct,
            on_progress=on_progress,
            cluster_override=eff_c,
            cancel_event=cancel_event,
            tooling_domain=item.get("tooling_domain") or batch_tooling_domain,
            tool_mode=item.get("tool_mode") or batch_tool_mode,
            defer_escalation=defer and prior is None,
            skip_fast=prior is not None,
            prior_verify=(prior or {}).get("verify"),
            board_escalate_preset=item.get("board_escalate_preset") or batch_escalate_board,
            shared_shelf_dir=item.get("shared_shelf_dir") or batch_shared_shelf_dir,
            allow_mode_reroute=False,
            in_batch_worker=True,
            pre_captured_originals_digest=_item_baseline(tid, item),
            max_context_chars_override=eff_max_ctx_override,
            run_lease_id_override=batch_lease_run_id,
            shared_lease_keeper=batch_lease_keeper,
            reasoning_effort=item_eff,
        )
        _record_batch_writes(item, res)
        res["task_fingerprint"] = _task_fingerprint(item, default_workdir, reasoning_effort=item_eff)
        # Astra #6: Persist output SHA-256 hashes for BOTH declared output_files AND implicit files_written!
        item_wd = str(item.get("workdir") or default_workdir or os.getcwd())
        out_hashes: dict[str, str] = {}
        tracked_outs = list(dict.fromkeys(list(item.get("output_files") or []) + list(res.get("files_written") or [])))
        for rel in tracked_outs:
            rel_n = normalize_rel_path(str(rel))
            p_out = Path(item_wd) / rel_n
            if p_out.is_file():
                out_hashes[rel_n] = _file_sha256(p_out) or ""
        if out_hashes:
            res["output_hashes"] = out_hashes
        return res

    def _record(res: dict[str, Any]) -> None:
        nonlocal completed_count
        if checkpoint_file and not res.get("cancelled"):
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
            with ckpt_lock:
                with open(checkpoint_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")
                    f.flush()
        with progress_lock:
            results.append(res)
            completed_count += 1
            done_now = completed_count
        _emit_progress(
            on_progress,
            f"[batch] [{done_now}/{len(tasks)}] {res.get('task_id')} "
            f"{'CANCELLED' if res.get('cancelled') else ('PASSED' if res.get('passed') else 'FAILED')} "
            f"({res.get('primary_model')}, {res.get('elapsed_s', 0)}s)",
        )

    try:
        if pending_items:
            # Astra R19 #8: Acquire one batch-level LeaseKeeper for preserve_warm 4090 leads (e.g. nano-solo,
            # gvs5h-overnight) so batches wait cleanly for an active 4090 lease instead of firing HTTP 409s!
            pw_lead_4090 = next(
                (m for m in active_slots if cat.node_of(m) == "rtx4090" and cat.is_preserve_warm(m)),
                None,
            )
            if pw_lead_4090:
                batch_lease_run_id = f"batch-{uuid.uuid4().hex[:10]}"
                lk = LeaseKeeper(
                    "rtx4090",
                    cat.profile_of(pw_lead_4090),
                    run_id=batch_lease_run_id,
                    ttl_s=90.0,
                    renew_every_s=30.0,
                )
                try:
                    if lk.start(cancel_event=cancel_event, on_progress=on_progress):
                        batch_lease_keeper = lk
                except GatewayLeaseConflictError as exc:
                    for idx_c, item_c in pending_items:
                        tid_c = str(item_c.get("id") or item_c.get("task_id") or f"task_{idx_c + 1}")
                        _record(
                            {
                                "task_id": tid_c,
                                "passed": False,
                                "verified": bool(item_c.get("verify_cmd")),
                                "outcome": "lease_conflict",
                                "unavailable": False,
                                "cancelled": False,
                                "preset": preset_name,
                                "primary_model": pw_lead_4090,
                                "elapsed_s": 0.0,
                                "calls": 0,
                                "files_written": [],
                                "error": f"Lease conflict: {exc}",
                                "verify": {"ran": False, "passed": False, "returncode": 409, "output": str(exc)},
                            }
                        )
                    pending_items = []
        if pending_items:
            ex = ThreadPoolExecutor(max_workers=len(active_slots))
            try:
                futs = {ex.submit(_slot_worker, m) for m in active_slots}
                while futs:
                    if cancel_event is not None and cancel_event.is_set():
                        # Join running workers cleanly so no worker writes files after cancellation returns!
                        ex.shutdown(wait=True, cancel_futures=True)
                        break
                    done_futs, futs = wait(futs, timeout=0.2, return_when=FIRST_COMPLETED)
                    for f in done_futs:
                        f.result()
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
    finally:
        if batch_lease_keeper is not None:
            batch_lease_keeper.stop()
        try:
            cleanup_orphaned_sandbox_processes()
        except Exception:
            pass

    # Optional Wave-Boundary Cross-Family Escalation (Wave 1 -> Wave 2 Glimmer -> Wave 3 Nano capped!)
    wave_history: list[dict[str, Any]] = []
    if wave_escalate and not served.discovered(load_config()) and not (cancel_event and cancel_event.is_set()):
        abort_w, abort_reason = _should_abort_wave_escalation(results)
        if abort_w:
            wave_history.append({"wave": 2, "skipped": True, "reason": abort_reason})
        else:
            item_by_id = {str(it.get("id") or it.get("task_id") or f"task_{i + 1}"): it for i, it in enumerate(tasks)}
            res_by_id = {r["task_id"]: r for r in results}
            cur_failed_ids = [
                r["task_id"] for r in results
                if not r.get("passed") and not r.get("cancelled") and not r.get("concurrent_edit_conflict")
            ]
            w1_families = {cat.family_of(str(r.get("primary_model") or "")) for r in results if r.get("primary_model")}
            w1_families.discard("")

            def _merge_wave_result(prev: dict[str, Any] | None, nxt: dict[str, Any]) -> dict[str, Any]:
                if prev is None:
                    return nxt
                merged = dict(nxt)
                for k in ("calls", "prompt_tokens", "completion_tokens", "infra_errors", "parse_fallbacks"):
                    merged[k] = int(nxt.get(k) or 0) + int(prev.get(k) or 0)
                merged["elapsed_s"] = round(float(nxt.get("elapsed_s") or 0.0) + float(prev.get("elapsed_s") or 0.0), 2)
                return merged

            # Wave 2: Mid-tier cross-family (Glimmer 8 vs 22 — check physical target_profile so active Glimmer Swarm/1M is never evicted!)
            glimmer_fam = cat.family_of(cat.model_for_4090_tier("glimmer"))
            if cur_failed_ids and glimmer_fam not in w1_families:
                w2_items = [
                    dict(item_by_id[tid], id=tid, _pre_captured_originals_digest=_item_baseline(tid, item_by_id[tid]))
                    for tid in cur_failed_ids
                    if tid in item_by_id and item_by_id[tid].get("verify_cmd")
                ]
                if w2_items:
                    # Astra #5 / Gemini non-blocking: Strip :start-end line ranges when sizing context_files!
                    def _item_prompt_chars(it: dict[str, Any]) -> int:
                        total_c = len(str(it.get("task") or ""))
                        wd_i = str(it.get("workdir") or default_workdir or os.getcwd())
                        for cf in (it.get("context_files") or []):
                            raw_cf = str(cf or "").strip()
                            m_rng = re.match(r"^(.*):(\d+)-(\d+)$", raw_cf)
                            cf_path = m_rng.group(1) if m_rng else raw_cf
                            p_cf = Path(wd_i, cf_path)
                            try:
                                if m_rng:
                                    s_ln = max(1, int(m_rng.group(2)))
                                    e_ln = max(s_ln, int(m_rng.group(3)))
                                    lines = p_cf.read_text(encoding="utf-8", errors="replace").splitlines()
                                    total_c += sum(len(ln) + 1 for ln in lines[s_ln - 1 : e_ln])
                                else:
                                    total_c += p_cf.stat().st_size
                            except OSError:
                                pass
                        return total_c
                    max_w2_chars = max(_item_prompt_chars(it) for it in w2_items)
                    w2_preset = "cascade-glimmer-22" if (len(w2_items) >= 12 and max_w2_chars <= 56000) else "cascade-glimmer-8"
                    w2_prof = cat.profile_of(get_preset(w2_preset)[1].get("slot_4090")) or None
                    if not _is_4090_busy_or_protected(cluster, cat, target_family=glimmer_fam, target_profile=w2_prof):
                        _emit_progress(on_progress, f"[batch] Wave 2 cross-family escalation ({len(w2_items)} failed items -> {w2_preset})")
                        w2_out = solve_batch(
                            tasks=w2_items,
                            preset=w2_preset,
                            default_workdir=default_workdir,
                            max_iters=max_iters,
                            timeout_s=timeout_s,
                            apply_on_pass_only=apply_on_pass_only,
                            checkpoint_file=checkpoint_file,
                            min_mac_free_pct=min_mac_free_pct,
                            on_progress=on_progress,
                            cluster_override=cluster,
                            cancel_event=cancel_event,
                            wave_escalate=False,
                            reasoning_effort=batch_eff_override,
                            _shared_batch_written=(batch_written, batch_written_lock),
                        )
                        for r2 in w2_out.get("results") or []:
                            tid2 = r2["task_id"]
                            res_by_id[tid2] = _merge_wave_result(res_by_id.get(tid2), r2)
                        wave_history.append({"wave": 2, "preset": w2_preset, "attempted": len(w2_items), "passed": w2_out.get("passed", 0)})
                        results = list(res_by_id.values())
                        cur_failed_ids = [
                            r["task_id"] for r in results
                            if not r.get("passed") and not r.get("cancelled") and not r.get("concurrent_edit_conflict")
                        ]

            # Wave 3: Frontier 1-slot Nano tail rescue (check physical target_profile so active Nano 1M/Vision is never evicted!)
            nano_apex_m = cat.model_for_4090_tier("apex")
            nano_fam = cat.family_of(nano_apex_m)
            nano_prof = cat.profile_of(nano_apex_m) or None
            if (
                cur_failed_ids
                and nano_fam not in w1_families
                and max_wave3_tasks > 0
                and not _is_4090_busy_or_protected(cluster, cat, target_family=nano_fam, target_profile=nano_prof)
            ):
                w3_items = [
                    dict(item_by_id[tid], id=tid, _pre_captured_originals_digest=_item_baseline(tid, item_by_id[tid]))
                    for tid in cur_failed_ids[:max_wave3_tasks]
                    if tid in item_by_id and item_by_id[tid].get("verify_cmd")
                ]
                if w3_items:
                    _emit_progress(on_progress, f"[batch] Wave 3 frontier rescue ({len(w3_items)}/{len(cur_failed_ids)} failed items -> nano-solo)")
                    w3_out = solve_batch(
                        tasks=w3_items,
                        preset="nano-solo",
                        default_workdir=default_workdir,
                        max_parallel=1,
                        max_iters=max_iters,
                        timeout_s=timeout_s,
                        apply_on_pass_only=apply_on_pass_only,
                        checkpoint_file=checkpoint_file,
                        min_mac_free_pct=min_mac_free_pct,
                        on_progress=on_progress,
                        cluster_override=cluster,
                        cancel_event=cancel_event,
                        wave_escalate=False,
                        reasoning_effort=batch_eff_override,
                        _shared_batch_written=(batch_written, batch_written_lock),
                    )
                    for r3 in w3_out.get("results") or []:
                        tid3 = r3["task_id"]
                        res_by_id[tid3] = _merge_wave_result(res_by_id.get(tid3), r3)
                    wave_history.append({"wave": 3, "preset": "nano-solo", "attempted": len(w3_items), "passed": w3_out.get("passed", 0)})
                    results = list(res_by_id.values())

    # Preserve input order
    order = {str(item.get("id") or item.get("task_id") or f"task_{i + 1}"): i for i, item in enumerate(tasks)}
    results.sort(key=lambda r: order.get(r.get("task_id", ""), 999999))

    elapsed_s = round(time.monotonic() - t0, 2)
    passed_count = sum(1 for r in results if r.get("passed"))
    total_ctok = sum(int(r.get("completion_tokens") or 0) for r in results)
    agg_tps = round(total_ctok / elapsed_s, 1) if elapsed_s > 0 else 0.0
    _emit_progress(
        on_progress,
        f"[batch] complete: {passed_count}/{len(results)} passed in {elapsed_s}s ({agg_tps} tok/s)",
    )

    if m5_live_state["resumed"]:
        mac_info = dict(m5_live_state["mac_info"], m5_resumed_mid_batch=True)

    return {
        "preset": preset_name,
        "slot_4090": pcfg.get("slot_4090"),
        "tooling_domain": batch_tooling_domain,
        "board_policy": batch_board_policy or None,
        "shared_shelf_dir": batch_shared_shelf_dir,
        "concurrency": concurrency,
        "total": len(tasks),
        "completed": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "resumed_from_checkpoint": skipped,
        "elapsed_s": elapsed_s,
        "total_completion_tokens": total_ctok,
        "aggregate_tok_s": agg_tps,
        "failed_ids": [r["task_id"] for r in results if not r.get("passed")],
        "wave_history": wave_history or None,
        "mac_guard": mac_info or None,
        "results": results,
    }
