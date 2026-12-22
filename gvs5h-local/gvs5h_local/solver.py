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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Callable

from .board import SwarmBoard, evaluate_smolswarm_trajectory, write_trajectories_jsonl
from .gateway import (
    check_mac_resources,
    est_prompt_tokens,
    fetch_monitor_state,
    gateway_chat,
    gateway_decision,
    parse_cluster_availability,
)
from .presets import (
    build_heterogeneous_routes,
    build_multiagent_routes,
    build_role_route,
    get_preset,
    load_config,
)
from .router import (
    classify_work_ps5,
    is_3080_model,
    is_4090_model,
    is_m5_model,
    resolve_batch_preset,
    resolve_task_preset,
    resolve_worker_tool_mode,
)
from .tooling import build_tooling_guidance
from .proc_guard import cleanup_orphaned_sandbox_processes, run_guarded_command
from .worker_agent import WorkerSandbox, run_tool_worker


def _worker_tool_mode(ws: "LedgerWorkspace | None" = None, *, model: str | None = None) -> str:
    """Return active worker tool mode: 'off', 'standard', or 'python'."""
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
        res = run_tool_worker(
            sbx=sbx,
            model=model,
            system_prompt=tool_sys,
            user_prompt=eff_user_prompt,
            tool_mode=tool_mode,
            reasoning_effort=route.get("reasoning_effort"),
            reasoning_budget_tokens=route.get("reasoning_budget_tokens"),
            max_tokens=int(route.get("max_tokens") or 16384),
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
        )
        ws.record_call({
            "t": round(time.time(), 3),
            "role": role,
            "model": model,
            "seat": seat,
            "session_id": session_id,
            "tool_mode": res.get("tool_mode", tool_mode),
            "reasoning_effort": route.get("reasoning_effort"),
            "reasoning_budget_tokens": route.get("reasoning_budget_tokens"),
            "finish_reason": res.get("finish_reason"),
            "prompt_tokens": res.get("prompt_tokens"),
            "peak_prompt_tokens": res.get("peak_prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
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

        # Authoritative verification inside the isolated sandbox
        if output_files:
            missing = [normalize_rel_path(p) for p in output_files if normalize_rel_path(p) not in files]
            if missing:
                ver: dict[str, Any] = {
                    "ran": True,
                    "passed": False,
                    "returncode": 2,
                    "elapsed_s": 0.0,
                    "output": f"Worker omitted required output_files: {', '.join(missing)}",
                }
            elif verify_cmd:
                sbx._had_subprocesses = True
                ver = run_verify_cmd(str(sbx.root), verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel)
            else:
                ver = {"ran": False, "passed": bool(files), "returncode": 0, "elapsed_s": 0.0, "output": ""}
        elif verify_cmd:
            sbx._had_subprocesses = True
            ver = run_verify_cmd(str(sbx.root), verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel)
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
LIVE_SOLVER_MODELS = frozenset({
    "mistral5-nano",
    "mistral5-nano-1m",
    "mistral5-nano-vision",
    "muse-glimmer-1.5",
    "muse-glimmer-1.5-1m",
    "deepseek-v4.1-flash",
})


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
) -> dict[str, Any]:
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cancel_event is not None and cancel_event.is_set():
        return {"ran": False, "passed": False, "returncode": -1, "elapsed_s": 0.0, "output": "VERIFY CANCELLED"}
    eff_timeout = max(1, int(timeout_s or 120))
    sbx_root = workdir if "gvs5h_sbx_" in str(workdir) else None
    try:
        res = run_guarded_command(
            verify_cmd,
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
    headers = {"x-session-id": session_id, "x-llm-flow-id": flow_id}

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
    resp = gateway_chat(model, messages, **call_kwargs)
    ws.record_call({
        "t": round(time.time(), 3),
        "role": role,
        "model": model,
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


def _restore_originals(workdir: str, originals: dict[str, str | None]) -> None:
    for rel, content in originals.items():
        p = validate_target_path(workdir, rel)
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


def _ledger_prompt(ws: LedgerWorkspace, full_problem: str, current_files: dict[str, str], last_verify: dict[str, Any] | None) -> str:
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
        for rel, body in current_files.items():
            snip = (
                body
                if len(body) <= 24000
                else body[:24000] + "\n...[truncated in ledger — full file is seeded on disk in your sandbox; read/edit it directly]..."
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

    def _do() -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {"ran": False, "passed": False, "returncode": -1, "elapsed_s": 0.0, "output": "CANCELLED"}
        _write_files_to_workdir(workdir, files)
        return run_verify_cmd(workdir, verify_cmd, timeout_s=timeout_s, cancel_event=cancel_event)

    if lock is not None:
        with lock:
            return _do()
    return _do()


TOKEN_LIMIT_PREFIX = "Model hit output token limit:"


def _hit_token_limit(verify: dict[str, Any] | None) -> bool:
    if (verify or {}).get("hit_token_limit"):
        return True
    out = str((verify or {}).get("output") or "")
    return out.startswith(TOKEN_LIMIT_PREFIX) or out.startswith("Cutoff:")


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
    length_retry_max_tokens: int | None = None,
    worker_max_rounds: int | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None]:
    """``length_retry_max_tokens`` raises the output cap for later attempts after one hits the token limit."""
    role_routes = {"single": route, "default": route, "cutoff_summary": cutoff_route}

    def _raise_cap() -> None:
        nonlocal route, role_routes
        if length_retry_max_tokens and int(route.get("max_tokens") or 0) < length_retry_max_tokens:
            route = dict(route, max_tokens=int(length_retry_max_tokens))
            role_routes = {"single": route, "default": route, "cutoff_summary": cutoff_route}
            _emit_progress(on_progress, f"[{ws.task_id}] raising single max_tokens to {length_retry_max_tokens} after cutoff")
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
                f"[{ws.task_id}] single attempt {it} hit token limit -> cutoff summary via {cutoff_route['model']}",
            )
            summary = _cutoff_summarize(ws, role_routes, "single attempt", reply)
            ws.append("notes.md", f"\n## single:{it} (cutoff)\n{summary}\n")
            last_verify = {
                "ran": True, "passed": False, "returncode": 1,
                "output": f"{TOKEN_LIMIT_PREFIX} {summary}", "hit_token_limit": True,
            }
            _raise_cap()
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
            if meta.get("finish_reason") == "length":
                # A truncated reply can still parse as a partial file; flag it so the next try gets room.
                last_verify = dict(last_verify, hit_token_limit=True)
                _raise_cap()
        else:
            sec = parse_sections(reply)
            final_text = sec.get("ANSWER") or strip_think(reply)
            if not verify_cmd:
                return bool(final_text.strip()), {}, final_text, None
            last_verify = run_verify_cmd(workdir, verify_cmd, timeout_s=timeout_s)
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
    if is_4090_model(model):
        return bool((cluster.get("rtx4090") or {}).get("available", True))
    if is_3080_model(model):
        return bool((cluster.get("rtx3080") or {}).get("available", True))
    if is_m5_model(model):
        return bool((cluster.get("m5_pro") or {}).get("available", True))
    return True


def _pick_live_model(
    preferred: str,
    cluster: dict[str, Any] | None,
    candidates: list[str] | None = None,
) -> str:
    if _is_model_available(preferred, cluster):
        return preferred
    for m in list(candidates or []) + ["qwen4-m5-pro", "qwen4-3080", "qwen4-35b-a3b"]:
        if m and _is_model_available(m, cluster):
            return m
    return preferred


def _filter_pool_for_prompt(
    models: list[str],
    prompt_text: str,
    mac_info: dict[str, Any],
    fallback_model: str,
    cluster: dict[str, Any] | None = None,
) -> list[str]:
    out: list[str] = []
    skip_m5 = bool(mac_info.get("m5_skipped_fallback_to_4090"))
    # Keep slots safely under per-slot context limit (leaving room for reasoning + output):
    # - 256K slots (qwen4-3080-256k): ~480K chars
    # - 64K slots (qwen4-3080, qwen4-m5-pro-swarm): ~115K chars
    # - 32K slots (qwen4-3080-swarm, qwen4-35b-a3b-swarm-32k, qwen4-m5-pro-micro): ~56K chars
    # - 16K slots (qwen4-3080-micro, qwen4-35b-a3b-micro): ~26K chars
    plen = len(prompt_text)
    skip_256k = plen > 480000
    skip_64k = plen > 115000
    skip_32k = plen > 56000
    skip_16k = plen > 26000
    for m in models:
        if is_m5_model(m) and skip_m5:
            continue
        if cluster is not None and not _is_model_available(m, cluster):
            continue
        if m in ("qwen4-3080-256k", "mistral5-3080") and skip_256k:
            continue
        if m in ("qwen4-3080", "qwen4-m5-pro-swarm", "muse-glimmer-1.5-swarm") and skip_64k:
            continue
        if m in ("qwen4-3080-swarm", "qwen4-35b-a3b-swarm-32k", "qwen4-m5-pro-micro") and skip_32k:
            continue
        if m in ("qwen4-3080-micro", "qwen4-35b-a3b-micro") and skip_16k:
            continue
        out.append(m)
    out, _ = _cap_m5_lanes(out, mac_info)
    return out or [_pick_live_model(fallback_model, cluster)]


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
    max_tokens: int,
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
        route = build_role_route(model_name, branch_efforts[branch_idx - 1], "single", max_tokens)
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
            else (run_verify_cmd(workdir, verify_cmd, timeout_s=timeout_s, cancel_event=race_cancel) if verify_cmd else {"ran": False, "passed": True, "output": ""})
        )
        return {
            "branch": branch_idx,
            "model": model_name,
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
                    _emit_progress(
                        on_progress,
                        f"[{ws.task_id}] fast-race PASSED on {r['model']} (branch {r['branch']}/{n_branches}, "
                        f"{r['verify'].get('elapsed_s', 0)}s)",
                    )
                    if r["files"]:
                        ws.save_candidate(r["files"])
                        if verify_lock is not None:
                            with verify_lock:
                                _write_files_to_workdir(workdir, r["files"])
                        else:
                            _write_files_to_workdir(workdir, r["files"])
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
    max_tokens: int = 32768,
    cutoff_route: dict[str, Any],
    max_iters: int = 5,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
    worker_max_rounds: int | None = None,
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
            route = build_role_route(model_name, effort, "single", max_tokens)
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
                else run_verify_cmd(workdir, verify_cmd, timeout_s=timeout_s, cancel_event=race_cancel)
            )
            return {
                "branch": branch_idx,
                "model": model_name,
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
                        _emit_progress(
                            on_progress,
                            f"[{ws.task_id}] race round {it} PASSED on {r['model']} (branch {r['branch']}/{n_branches}, "
                            f"{r['verify'].get('elapsed_s', 0)}s)",
                        )
                        if r["files"]:
                            best_files = r["files"]
                            ws.save_candidate(best_files)
                            if verify_lock is not None:
                                with verify_lock:
                                    _write_files_to_workdir(workdir, best_files)
                            else:
                                _write_files_to_workdir(workdir, best_files)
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
            # Symlink top-level read-only context from workdir (excluding files overwritten by candidate)
            cand_top = {Path(normalize_rel_path(k)).parts[0] for k in files}
            if wd_path.exists():
                for child in wd_path.iterdir():
                    if child.name == ".git" or child.name in cand_top:
                        continue
                    try:
                        os.symlink(child, td_path / child.name)
                    except OSError:
                        pass
            _write_files_to_workdir(td, files)
            env = dict(os.environ)
            env["PYTHONPATH"] = td + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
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
                        matrix[ref][seat] = ("fail", f"oom killed ({res['peak_mem_mb']:.0f}MB > {res['memory_limit_mb']}MB)")
                    elif res["timed_out"]:
                        matrix[ref][seat] = ("fail", f"timeout after {timeout_s}s")
                    else:
                        combined = ((res["stdout"] or "") + "\n" + (res["stderr"] or "")).strip()
                        if res["returncode"] == 0 and not _PEER_SOFT_FAIL_RE.search(combined):
                            matrix[ref][seat] = ("pass", "")
                        else:
                            # Exclude peer tests that crash with missing third-party modules or syntax errors.
                            if "SyntaxError:" in combined or "IndentationError:" in combined:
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
    max_tokens: int = 40960,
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
                route = build_role_route(model_name, seat_eff, "worker", max_tokens)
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

                # Round 2 fix gate: if valid peer tests caught bugs in EVERY passing candidate, run Round 2 to fix them.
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
                passed_any = True
                winner_seat = final_chosen["seat"]
                best_files = dict(final_chosen["files"])
                final_text = final_chosen["answer"] or final_chosen["notes"] or "Passed verification."
                last_verify = final_chosen["verify"]
                if best_files:
                    ws.save_candidate(best_files)
                    if verify_lock is not None:
                        with verify_lock:
                            _write_files_to_workdir(workdir, best_files)
                    else:
                        _write_files_to_workdir(workdir, best_files)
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

    # If Round 2 had 0 passes after a Round 1 pass triggered peer-test fixing, keep Round 1's best passing candidate.
    if not passed_any and best_overall is not None:
        passed_any = True
        winner_seat = best_overall["seat"]
        best_files = dict(best_overall["files"])
        final_text = best_overall["answer"] or best_overall["notes"] or "Passed verification."
        last_verify = best_overall["verify"]
        if best_files:
            ws.save_candidate(best_files)
            if verify_lock is not None:
                with verify_lock:
                    _write_files_to_workdir(workdir, best_files)
            else:
                _write_files_to_workdir(workdir, best_files)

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
        "Choose how many parallel small-context adversarial test writers (3080 + M5) to run alongside a frontier 95B "
        "Mistral 5 Nano lead implementer: 'compact_2' for simple/narrow tasks, 'wide_4' for complex multi-rule specs, "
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
        "Small-context peer test scripts ran against the frontier 95B Mistral 5 Nano lead's candidate solution. "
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
    test_board_max_tokens: int = 12288,
    test_board_grace_s: float = 20.0,
    test_board_decision_model: str | None = "jev-decision",
    auditor_model: str | None = None,
    auditor_effort: str = "high",
    auditor_max_tokens: int = 32768,
    auditor_max_rounds: int = 0,
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
    worker_max_rounds: int | None = None,
) -> tuple[bool, dict[str, str], str, dict[str, Any] | None]:
    # 1. Primary plan
    if ws.is_cancelled():
        return False, dict(initial_files or {}), "", initial_verify
    plan_model = _resolve_route("primary_plan", role_routes).get("model", "unknown")
    _emit_progress(on_progress, f"[{ws.task_id}] planning via {plan_model}")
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
    mgr_suffix = "mgr" if pin_slot_sessions else ""
    plan_reply = _ws_chat(
        ws,
        "primary_plan",
        [{"role": "system", "content": plan_sys}, {"role": "user", "content": full_problem}],
        role_routes,
        temperature=0.3,
        session_suffix=mgr_suffix,
    )
    psec = parse_sections(plan_reply)
    if "PLAN" not in psec or "TASKS" not in psec:
        ws.note_fallback("primary_plan")
    ws.write("plan.md", (psec.get("PLAN") or strip_think(plan_reply))[:MAX_PLAN_CHARS])
    tasks = parse_tasks(psec.get("TASKS", ""))
    if not tasks:
        tasks = [{"id": 1, "desc": "Implement and verify the complete solution", "status": "pending", "result": ""}]
    ws.write("tasks.json", json.dumps(tasks, indent=2))

    # 2. Ideation (prose only, anti-anchoring)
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
    final_text = ""
    last_verify: dict[str, Any] | None = initial_verify
    base_worker_route = _resolve_route("worker", role_routes)
    base_worker_model = str(base_worker_route.get("model") or "unknown")
    base_worker_max_tokens = int(base_worker_route.get("max_tokens") or 32768)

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
            helper_effort = "medium"
            eff_routes = dict(role_routes)
            eff_routes["worker"] = build_role_route(branch_model, helper_effort, "worker", base_worker_max_tokens)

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
            w_user = _ledger_prompt(ws, full_problem, best_files, last_verify) + f"\n\nASSIGNED TASK:\n{next_instr}"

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
            cutoff_m = _resolve_route("cutoff_summary", eff_routes).get("model", "qwen4-3080")
            _emit_progress(
                on_progress,
                f"[{ws.task_id}] round {iter_idx} branch {branch_idx} ({eff_model}) hit token limit -> cutoff summary via {cutoff_m}",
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
            else (run_verify_cmd(workdir, verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel) if verify_cmd else {"ran": False, "passed": True, "output": ""})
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

    # 2b. Optional parallel non-gating adversarial test board (runs alongside Round 1 lead coder)
    bg_test_board: SwarmBoard | None = None
    bg_test_cancel: threading.Event | None = None
    bg_test_stop_link: Callable[[], None] | None = None
    bg_test_pool: ThreadPoolExecutor | None = None
    bg_test_futs: set[Any] = set()
    bg_test_evaluated = False
    auditor_ran = False
    if test_board_pool and output_files:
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
            is_apex_peer = str(tmodel).startswith(("mistral5-nano", "deepseek-v4.1-flash"))
            if is_apex_peer:
                slice_name = "deep_invariants"
                slice_guide = (
                    "You are the frontier deep-invariant adversarial spec auditor. Focus on subtle algorithmic "
                    "invariants, multi-step state-machine / timing permutations, proof minimality, "
                    "negative rejection checks, and worst-case performance traps strictly required by the spec. "
                    "Do NOT implement a full reference module; write and publish `deep_invariants_tests.py` "
                    "via `share_file` directly so the lead coder receives it on time."
                )
                t_route = build_role_route(tmodel, "high", "worker", max(24576, int(test_board_max_tokens)))
                spec_cap = 24000
                t_max_rounds = 0
                t_timeout = min(90, timeout_s)
            else:
                slice_name, slice_guide = _TEST_BOARD_SLICES[idx % len(_TEST_BOARD_SLICES)]
                t_route = build_role_route(tmodel, test_board_effort, "worker", test_board_max_tokens)
                spec_cap = 5000
                t_max_rounds = 0
                t_timeout = min(45, timeout_s)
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
                    max_rounds=t_max_rounds,
                    cancel_event=bg_test_cancel,
                    on_progress=on_progress,
                    board=bg_test_board,
                    seat=seat,
                    max_wakes=0,
                )
            except Exception as exc:
                _emit_progress(on_progress, f"[{ws.task_id}] test_board {seat} error (non-blocking): {str(exc)[:140]}")

        bg_test_pool = ThreadPoolExecutor(max_workers=len(tb_models))
        bg_test_futs = {
            bg_test_pool.submit(_run_bg_tester, i, tb_seats[i], tb_models[i])
            for i in range(len(tb_models))
        }

    # 3. Manager <-> fresh worker loop
    eff_worker_pool = list(worker_pool) if (worker_pool and len(worker_pool) > 1 and verify_cmd) else None
    wrk_label = _summarize_pool(eff_worker_pool) if eff_worker_pool else base_worker_model
    last_passed_candidate: tuple[dict[str, str], str, dict[str, Any]] | None = None
    prev_next_instr: str | None = None
    for it in range(1, max(1, max_iters) + 1):
        if ws.is_cancelled():
            return False, best_files, final_text, last_verify

        mgr_route = _resolve_route("primary_manage", role_routes)
        mgr_model = mgr_route.get("model", "unknown")
        branch_count = len(eff_worker_pool) if eff_worker_pool else max(1, int(parallel_workers))
        _emit_progress(
            on_progress,
            f"[{ws.task_id}] round {it}/{max(1, max_iters)}: manager ({mgr_model}) -> {branch_count} worker(s) ({wrk_label})",
        )
        review_rule = (
            " Passing a smoke/sample verify command is necessary but NOT sufficient: once a candidate passes smoke, "
            "audit CURRENT CANDIDATE FILE line-by-line against EVERY requirement and subtle edge case in PROBLEM & CONTEXT. "
            "Only set status='done' after a fresh worker has written and run thorough edge-case tests and all spec traps "
            "are verified; otherwise set status='continue' and dispatch a fresh worker to audit/test/fix specific edge cases."
            if manager_decides_done
            else ""
        )
        use_json = bool(mgr_route.get("response_format"))
        if use_json:
            mgr_sys = (
                "You are the PRIMARY manager coordinating fresh-context workers. "
                "Review the ledger and latest verification output. "
                "Return JSON matching the schema: status='done' ONLY if the solution is complete and passed verification (or no verify_cmd exists and output is complete), "
                "otherwise status='continue' with a sharp, concrete 'next' instruction for the next fresh worker."
                + review_rule
            )
        else:
            mgr_sys = (
                "You are the PRIMARY manager coordinating fresh-context workers. "
                "Review the ledger and latest verification output." + review_rule + " Respond with EXACTLY:\n"
                "### STATUS\ndone | continue\n"
                "### NEXT\n<concrete next instruction for a fresh worker>\n"
                "### TASKS\n<updated bullet list with [done] or [todo]>"
                + _format_rule("STATUS", "NEXT", "TASKS")
            )
        mgr_reply = _ws_chat(
            ws,
            "primary_manage",
            [
                {"role": "system", "content": mgr_sys},
                {"role": "user", "content": _ledger_prompt(ws, full_problem, best_files, last_verify)},
            ],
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

        if mgr_status == "done" and (
            (last_verify and last_verify.get("passed"))
            or (not verify_cmd and (best_files or final_text.strip()))
        ):
            if bg_test_cancel is not None:
                bg_test_cancel.set()
            if bg_test_stop_link is not None:
                bg_test_stop_link()
            if bg_test_pool is not None:
                bg_test_pool.shutdown(wait=False, cancel_futures=True)
            if bg_test_board is not None:
                bg_test_board.close("solved")
            if last_passed_candidate is not None and not (last_verify and last_verify.get("passed")):
                return True, last_passed_candidate[0], last_passed_candidate[1], last_passed_candidate[2]
            return True, best_files, final_text or ws.read("notes.md")[-2000:], last_verify

        if manager_decides_done and prev_next_instr is not None and next_instr.strip().lower() == prev_next_instr:
            _emit_progress(on_progress, f"[{ws.task_id}] manager repeated identical task at round {it}; stopping")
            break
        prev_next_instr = next_instr.strip().lower()

        # Dispatch 1 or N parallel fresh-perspective workers (optionally across heterogeneous worker_pool)
        n_branches = len(eff_worker_pool) if eff_worker_pool else max(1, int(parallel_workers))
        results: list[dict[str, Any]] = []
        winner: dict[str, Any] | None = None
        if n_branches == 1:
            r0 = _run_one_worker(it, 1, next_instr, fresh_blind=False, branch_model=eff_worker_pool[0] if eff_worker_pool else None)
            if ws.is_cancelled():
                return False, best_files, final_text, last_verify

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
                        branch_model=eff_worker_pool[b - 1] if eff_worker_pool else None,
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
                            winner = r
                            round_cancel.set()
                            pool.shutdown(wait=False, cancel_futures=True)
                            pending = set()
                            break
            finally:
                round_cancel.set()
                stop_link()
                pool.shutdown(wait=False, cancel_futures=True)
            if ws.is_cancelled() or not results:
                return False, best_files, final_text, last_verify

            results.sort(key=lambda r: r["branch"])

        # Check if any branch passed verification immediately!
        if winner is not None:
            if winner["verify"].get("ran"):
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] round {it} branch {winner['branch']} ({winner.get('model', base_worker_model)}) "
                    f"verify PASSED ({winner['verify'].get('elapsed_s', 0)}s)",
                )
            if winner["files"]:
                best_files = winner["files"]
                ws.save_candidate(best_files)
                if verify_lock is not None:
                    with verify_lock:
                        _write_files_to_workdir(workdir, best_files)
                else:
                    _write_files_to_workdir(workdir, best_files)
            if winner["notes"]:
                ws.append("notes.md", f"\n## iter {it} (branch {winner['branch']} PASSED)\n{winner['notes']}\n")
            final_text = winner["answer"] or winner["notes"] or "Passed verification."
            last_verify = winner["verify"]
            last_passed_candidate = (dict(best_files), final_text, last_verify)
            if not manager_decides_done:
                if bg_test_cancel is not None:
                    bg_test_cancel.set()
                if bg_test_stop_link is not None:
                    bg_test_stop_link()
                if bg_test_pool is not None:
                    bg_test_pool.shutdown(wait=False, cancel_futures=True)
                if bg_test_board is not None:
                    bg_test_board.close("solved")
                return True, best_files, final_text, winner["verify"]

            # Harvest parallel test board scripts once after first passing candidate, run against lead, and triage with PS5!
            if bg_test_board is not None and not bg_test_evaluated:
                bg_test_evaluated = True
                if bg_test_futs:
                    _done, _still = wait(bg_test_futs, timeout=max(1.0, float(test_board_grace_s)))
                if bg_test_cancel is not None:
                    bg_test_cancel.set()
                if bg_test_stop_link is not None:
                    bg_test_stop_link()
                if bg_test_pool is not None:
                    bg_test_pool.shutdown(wait=False, cancel_futures=True)
                lead_probe = [{"seat": "lead", "branch": 1, "model": winner.get("model", base_worker_model), "files": best_files}]
                xt = _evaluate_peer_cross_tests(workdir, bg_test_board, lead_probe, output_files)
                pc = lead_probe[0].get("peer_cross") or {}
                p_ok = int(pc.get("passed") or 0)
                p_tot = int(pc.get("total") or 0)
                fails = list(pc.get("fail_snippets") or [])
                bg_test_board.close("harvested")
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] parallel test board harvested: {p_ok}/{p_tot} peer test files passed against lead",
                )
                if p_tot > 0:
                    verdict = _triage_test_board_with_decision(
                        ws, p_ok, p_tot, fails, gate_model=test_board_decision_model or ""
                    )
                    report_lines = [
                        f"\n## parallel test board report ({p_ok}/{p_tot} passed, ps5_triage={verdict})"
                    ]
                    for ref, _ in _discover_peer_test_scripts(bg_test_board, output_files):
                        src = bg_test_board.get_shared_file_content(ref) or ""
                        if ref in (pc.get("failed_refs") or []):
                            # Save failing peer test into artifact ledger AND stage read-only into Round 2+ sandboxes
                            fname = ref.replace("/", "_")
                            audit_p = ws.dir / "peer_audit" / fname
                            audit_p.parent.mkdir(parents=True, exist_ok=True)
                            audit_p.write_text(src, encoding="utf-8")
                            sbx_rel = f"_peer_audit/{fname}"
                            peer_audit_sandbox_files[sbx_rel] = src
                            report_lines.append(f"- FAILED `{ref}` (available inside your sandbox at `{sbx_rel}`)")
                    for sn in fails[:8]:
                        report_lines.append(f"  detail: {sn}")
                    report_lines.append(
                        "NOTE FOR FRONTIER MANAGER: Inspect these peer-reported failures against the exact spec. "
                        "Fix real bugs; ignore any buggy/over-strict peer test assertion."
                    )
                    ws.append("notes.md", "\n".join(report_lines) + "\n")
                    if verdict == "accept_done" and p_ok == p_tot:
                        _emit_progress(
                            on_progress,
                            f"[{ws.task_id}] all {p_tot} parallel peer test scripts passed -> handing to manager for quick done check",
                        )

            # Optional white-box adversarial code audit (e.g. Mistral 5 Nano audits Round 1) once after Round 1 passes smoke
            if auditor_model and not auditor_ran and it < max(1, max_iters) and best_files and not ws.is_cancelled():
                auditor_ran = True
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] launching white-box adversarial code audit via {auditor_model} (effort={auditor_effort})",
                )
                aud_route = build_role_route(auditor_model, auditor_effort, "worker", int(auditor_max_tokens))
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
                    "Do NOT edit or rewrite the target implementation file(s). Your job is twofold:\n"
                    "1. Audit the Round 1 implementation line-by-line against EVERY invariant, edge case, "
                    "timing/ordering rule, algorithmic complexity requirement, and negative rejection case in the spec.\n"
                    "2. Audit any failing peer test files under `_peer_audit/`: verify each failure against the EXACT spec. "
                    "If a 35B peer test asserts behavior that contradicts the spec or is overly strict, explicitly list it as "
                    "`INVALID_PEER_TEST: <path> — <exact reason>` so Round 2 does NOT break working code for a buggy peer test.\n"
                    "3. For EVERY genuine spec violation you find (either confirmed from peer tests or newly discovered by your "
                    "white-box code audit), write ONE self-contained Python reproducer file `_auditor_repro.py` (using `write_file`) "
                    "that imports the target module from current directory and FAILS (raises AssertionError / exits non-zero) on the "
                    "current Round 1 implementation. Run `python3 _auditor_repro.py` via `run_python` to prove it actually fails.\n"
                    "4. If the Round 1 implementation has ZERO genuine spec bugs, write `VERDICT: ALL_CLEAR` and do not write `_auditor_repro.py`."
                )
                aud_prompt = (
                    f"PROBLEM & SPEC:\n{full_problem}\n\n"
                    f"TARGET FILES STAGED IN SANDBOX (read-only audit, do NOT edit them):\n"
                    + "\n".join(f"- {k}" for k in sorted(best_files.keys()))
                    + f"\n\n{peer_list_note}\n\n"
                    f"LATEST LEDGER NOTES:\n{ws.read('notes.md')[-4000:]}\n\n"
                    "Inspect the implementation carefully, triage any `_peer_audit/` failures, and if you find any real spec bugs, "
                    "write & verify `_auditor_repro.py` and summarize each proven bug with exact line numbers and root cause."
                )
                try:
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
                        max_rounds=int(auditor_max_rounds),
                        cancel_event=ws.cancel_event,
                        on_progress=on_progress,
                        force_tool_mode="python",
                        readonly_seed_files=aud_ro_files,
                    )
                    aud_summary = (aud_res.get("answer") or aud_res.get("notes") or "").strip()
                    repro_src = (aud_res.get("files") or {}).get("_auditor_repro.py")
                    repro_verified_fail = False
                    repro_out = ""
                    if repro_src and repro_src.strip():
                        with tempfile.TemporaryDirectory(prefix=f"gvs5h_aud_{ws.task_id}_") as aud_td:
                            _write_files_to_workdir(aud_td, best_files)
                            (Path(aud_td) / "_auditor_repro.py").write_text(repro_src, encoding="utf-8")
                            rv = run_verify_cmd(
                                aud_td,
                                f"PYTHONPATH=. {sys.executable} _auditor_repro.py",
                                timeout_s=min(60, timeout_s),
                                cancel_event=ws.cancel_event,
                            )
                            repro_verified_fail = not rv.get("passed", False)
                            repro_out = (rv.get("output") or "")[:2000]
                        if repro_verified_fail:
                            aud_p = ws.dir / "peer_audit" / "auditor_repro.py"
                            aud_p.parent.mkdir(parents=True, exist_ok=True)
                            aud_p.write_text(repro_src, encoding="utf-8")
                            peer_audit_sandbox_files["_peer_audit/auditor_repro.py"] = repro_src
                            _emit_progress(
                                on_progress,
                                f"[{ws.task_id}] frontier white-box auditor PROVED bug(s) -> staged _peer_audit/auditor_repro.py",
                            )
                        else:
                            _emit_progress(
                                on_progress,
                                f"[{ws.task_id}] frontier white-box auditor repro passed (no failing reproducer)",
                            )
                    else:
                        _emit_progress(
                            on_progress,
                            f"[{ws.task_id}] frontier white-box auditor finished (no reproducer file)",
                        )
                    aud_lines = [
                        f"\n## Frontier White-Box Adversarial Audit ({'PROVEN BUGS' if repro_verified_fail else 'REVIEW NOTES'})"
                    ]
                    if repro_verified_fail:
                        aud_lines.append(
                            "- VERIFIED FAILING REPRODUCER staged in your sandbox at `_peer_audit/auditor_repro.py` "
                            "(run `PYTHONPATH=. python3 _peer_audit/auditor_repro.py` and fix every real spec violation)."
                        )
                        if repro_out:
                            aud_lines.append(f"  repro failure:\n{repro_out}")
                    if aud_summary:
                        aud_lines.append(aud_summary[:3500])
                    ws.append("notes.md", "\n".join(aud_lines) + "\n")
                except Exception as exc:
                    _emit_progress(on_progress, f"[{ws.task_id}] frontier white-box auditor error (non-blocking): {str(exc)[:140]}")

            if it < max(1, max_iters):
                _emit_progress(
                    on_progress,
                    f"[{ws.task_id}] round {it} passed verify; handing back to GVS5H manager for audit/done decision",
                )
                continue
            return True, best_files, final_text, winner["verify"]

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

    # Ensure any background parallel test board is torn down cleanly before returning/finalizing
    if bg_test_cancel is not None:
        bg_test_cancel.set()
    if bg_test_stop_link is not None:
        bg_test_stop_link()
    if bg_test_pool is not None:
        bg_test_pool.shutdown(wait=False, cancel_futures=True)
    if bg_test_board is not None:
        bg_test_board.close("finished")

    # If manager_decides_done ran out of rounds after a passing candidate, return the latest passing candidate cleanly.
    if last_passed_candidate is not None:
        p_files, p_text, p_ver = last_passed_candidate
        if p_files:
            ws.save_candidate(p_files)
            if verify_lock is not None:
                with verify_lock:
                    _write_files_to_workdir(workdir, p_files)
            else:
                _write_files_to_workdir(workdir, p_files)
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
            return True, best_files, tr["answer"] or tr["notes"] or "Passed in finalize.", last_verify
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
                return True, cand, parse_sections(fin_reply).get("NOTES") or "Passed in finalize.", last_verify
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

_M5_REPROBE_INTERVAL_S = 30.0


def _cluster_availability(min_mac_free_pct: int | None = None) -> dict[str, Any]:
    mac_ok, mac_info = check_mac_resources(min_mac_free_pct)
    mon = fetch_monitor_state(timeout=3)
    return parse_cluster_availability(mon, mac_ok, mac_info)


def _effective_pool(
    preset_cfg: dict[str, Any],
    min_mac_free_pct: int | None = None,
    cluster: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    pool = list(preset_cfg.get("pool_models") or [])
    eff_cluster = cluster
    mac_info: dict[str, Any] = {}
    if eff_cluster is not None:
        m5 = eff_cluster.get("m5_pro") or {}
        mac_info = {k: v for k, v in m5.items() if k not in ("available", "state")}
        if preset_cfg.get("uses_m5") and not m5.get("available", True):
            non_m5 = [m for m in pool if not is_m5_model(m)]
            if non_m5:
                pool = non_m5
                mac_info["m5_skipped_fallback_to_4090"] = True
        if not (eff_cluster.get("rtx4090") or {}).get("available", True):
            non_4090 = [m for m in pool if not is_4090_model(m)]
            if non_4090:
                pool = non_4090
            mac_info["skipped_4090"] = (eff_cluster.get("rtx4090") or {}).get("state", "unavailable")
        if not (eff_cluster.get("rtx3080") or {}).get("available", True):
            non_3080 = [m for m in pool if not is_3080_model(m)]
            if non_3080:
                pool = non_3080
            mac_info["skipped_3080"] = (eff_cluster.get("rtx3080") or {}).get("state", "unavailable")
    elif preset_cfg.get("uses_m5"):
        ok, mac_info = check_mac_resources(min_mac_free_pct)
        if not ok:
            non_m5 = [m for m in pool if not is_m5_model(m)]
            if non_m5:
                pool = non_m5
                mac_info["m5_skipped_fallback_to_4090"] = True

    pool, capped = _cap_m5_lanes(pool, mac_info)
    if capped is not None:
        mac_info["m5_capped_lanes"] = capped
    return pool, mac_info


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
) -> dict[str, Any]:
    """Solve one task using a named GVS5H local preset (or 'auto' / 'daily' smart router).

    cascade_pool batches use defer_escalation on 3080/M5 slots: when the fast attempt fails, the
    result comes back with deferred_escalation=True instead of running the 4090 escalation in the
    slow slot's thread, and solve_batch hands the task to a 4090 slot with skip_fast=True.
    """
    if os.environ.get("GVS5H_IN_WORKER_SANDBOX") == "1":
        raise RuntimeError(
            "Refusing recursive solve_task inside an active GVS5H worker sandbox. "
            "Edit files directly with write_file/edit_file and run verify_cmd instead."
        )
    t_start = time.monotonic()
    cluster = cluster_override if cluster_override is not None else _cluster_availability(min_mac_free_pct)
    requested_preset = (preset or "auto").strip()
    route_info: dict[str, Any] | None = None
    if requested_preset in ("auto", "daily"):
        resolved_preset, route_info = resolve_task_preset(
            requested_preset,
            task_text=task,
            has_verify_cmd=bool(verify_cmd),
            prompt_chars=len(task or ""),
            cluster=cluster,
            sticky_4090_tier=sticky_4090_tier,
        )
        if route_info and route_info.get("summary"):
            _emit_progress(on_progress, route_info["summary"])
        preset_name, pcfg = get_preset(resolved_preset)
    else:
        preset_name, pcfg = get_preset(requested_preset)
    workdir = os.path.abspath(os.path.expanduser(workdir))
    if not os.path.isdir(workdir):
        raise ValueError(f"workdir does not exist: {workdir}")

    norm_outputs = [normalize_rel_path(p) for p in (output_files or []) if p.strip()]
    for rel in norm_outputs:
        validate_target_path(workdir, rel)

    eff_tooling_domain = tooling_domain or (route_info.get("tooling_domain") if route_info else None) or "none"
    eff_tool_mode = tool_mode or (route_info.get("tool_mode") if route_info else None)
    if (
        not tool_mode
        and eff_tool_mode == "standard"
        and (
            len(norm_outputs) >= 2
            or pcfg.get("slot_4090") in (
                "mistral5-nano",
                "mistral5-nano-1m",
                "mistral5-nano-vision",
                "muse-glimmer-1.5",
                "muse-glimmer-1.5-1m",
                "deepseek-v4.1-flash",
            )
        )
    ):
        eff_tool_mode = "python"
    eff_work_type = (route_info.get("work_type") if route_info else None) or ("bulk_batch" if slot_model_override else None)
    tooling_guidance = build_tooling_guidance(eff_tooling_domain, workdir=workdir)

    tid = task_id or hashlib.sha1(f"{time.time()}-{task[:200]}".encode("utf-8")).hexdigest()[:10]
    tid_safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", tid)[:48]
    run_stamp = time.strftime("%Y%m%d-%H%M%S")
    artifact_dir = _artifact_root() / f"{run_stamp}_{tid_safe}"
    ws = LedgerWorkspace(
        artifact_dir,
        tid_safe,
        cancel_event=cancel_event,
        tooling_guidance=tooling_guidance,
        tool_mode=eff_tool_mode,
        work_type=eff_work_type,
        tooling_domain=eff_tooling_domain,
    )

    max_ctx_chars = int(pcfg.get("max_context_chars", 60000))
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
    engine = pcfg["engine"]
    max_tokens = int(pcfg.get("max_tokens", 32768))

    pool_models, mac_info = _effective_pool(pcfg, min_mac_free_pct, cluster=cluster)
    raw_primary = (
        slot_model_override
        or pcfg.get("model")
        or pcfg.get("heavy_model")
        or pcfg.get("plan_model")
        or (pool_models[0] if pool_models else "qwen4-35b-a3b-swarm")
    )
    primary_model = _pick_live_model(raw_primary, cluster, pool_models)
    raw_cutoff = pcfg.get("cutoff_model", "qwen4-3080")
    cutoff_model = _pick_live_model(raw_cutoff, cluster, ["qwen4-m5-pro", primary_model])
    cutoff_route = {"model": cutoff_model, "reasoning_effort": "none", "max_tokens": 1024}

    needs_lock = (
        int(pcfg.get("parallel_workers", 1)) > 1
        or len(pcfg.get("fast_pool") or []) > 1
        or len(pcfg.get("worker_pool") or []) > 1
        or engine == "swarm_board"
        or not norm_outputs
    )
    verify_lock = _get_verify_lock(workdir) if needs_lock else None

    passed = False
    deferred = False
    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = None
    gate_tier: str | None = None
    board_summary: dict[str, Any] | None = None
    out_live_state: dict[str, Any] | None = None

    _emit_progress(
        on_progress,
        f"[{tid_safe}] starting preset={preset_name} engine={engine} primary={primary_model}",
    )

    try:
        use_live_solver = (
            live_solver_state is not None
            and primary_model in LIVE_SOLVER_MODELS
            and engine in ("single_retry", "multiagent", "multiagent_pool")
            and _worker_tools_enabled(ws, model=primary_model)
        )
        if use_live_solver:
            live_effort = str(pcfg.get("wrk_effort") or "xhigh")
            w_max_rounds = int(pcfg["worker_max_rounds"]) if pcfg.get("worker_max_rounds") is not None else None
            live_route = build_role_route(primary_model, live_effort, "worker", max_tokens)
            passed, best_files, final_text, last_verify, out_live_state = _run_live_solver_turn(
                ws,
                full_problem,
                workdir,
                norm_outputs,
                verify_cmd,
                live_route,
                live_state=live_solver_state,
                max_iters=max(1, min(3, int(pcfg.get("multi_max_iters") or max_iters))),
                timeout_s=timeout_s,
                on_progress=on_progress,
                worker_max_rounds=w_max_rounds,
            )
        else:
            gate_model = pcfg.get("gate_model", "jev-decision")
            if gate_model:
                _emit_progress(on_progress, f"[{tid_safe}] triaging via {gate_model}")
                gate_tier = _triage_complexity(ws, full_problem, gate_model)
                _emit_progress(on_progress, f"[{tid_safe}] triage ({gate_model}) -> tier={gate_tier}")

        if use_live_solver:
            pass
        elif engine == "single_retry":
            base_effort = pcfg.get("wrk_effort", "high")
            w_max_rounds = int(pcfg["worker_max_rounds"]) if pcfg.get("worker_max_rounds") is not None else None
            if gate_tier == "fast_single" and base_effort == "high" and max_iters > 1 and verify_cmd:
                fast_route = build_role_route(primary_model, "medium", "single", max_tokens)
                passed, best_files, final_text, last_verify = _run_single_retry(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, fast_route, cutoff_route,
                    max_iters=1, timeout_s=timeout_s, verify_lock=verify_lock,
                    on_progress=on_progress, worker_max_rounds=w_max_rounds,
                )
            if not passed:
                route = build_role_route(primary_model, base_effort, "single", max_tokens)
                passed, best_files, final_text, last_verify = _run_single_retry(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, route, cutoff_route,
                    max_iters=max_iters, timeout_s=timeout_s, verify_lock=verify_lock,
                    on_progress=on_progress, worker_max_rounds=w_max_rounds,
                )
            if not passed and verify_cmd and pcfg.get("fallback_preset") and not ws.is_cancelled():
                fb = str(pcfg["fallback_preset"])
                if preset_name == "nano-solo" and fb == "gvs5h-nano-swarm32k" and len(full_problem) > 120000:
                    fb = "gvs5h-nano-board"
                _emit_progress(on_progress, f"[{tid_safe}] single_retry verify failed -> auto-escalating {preset_name} to {fb}")
                return solve_task(
                    task=task,
                    workdir=workdir,
                    preset=fb,
                    output_files=output_files,
                    context_files=context_files,
                    verify_cmd=verify_cmd,
                    max_iters=max_iters,
                    timeout_s=timeout_s,
                    apply_on_pass_only=apply_on_pass_only,
                    task_id=tid_safe,
                    slot_model_override=slot_model_override,
                    min_mac_free_pct=min_mac_free_pct,
                    on_progress=on_progress,
                )
        elif engine in ("multiagent", "multiagent_pool"):
            if gate_tier == "fast_single" and verify_cmd:
                fast_route = build_role_route(primary_model, pcfg.get("wrk_effort", "medium"), "single", max_tokens)
                _emit_progress(on_progress, f"[{tid_safe}] fast-first attempt on {primary_model} (gated by {gate_model})")
                passed, best_files, final_text, last_verify = _run_single_retry(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, fast_route, cutoff_route,
                    max_iters=1, timeout_s=timeout_s, verify_lock=verify_lock,
                    on_progress=on_progress,
                )
                if passed:
                    _emit_progress(on_progress, f"[{tid_safe}] fast-first PASSED on {primary_model}")
            if not passed:
                routes = build_multiagent_routes(
                    primary_model,
                    mgr_effort=pcfg.get("mgr_effort", "low"),
                    wrk_effort=pcfg.get("wrk_effort", "medium"),
                    max_tokens=max_tokens,
                    use_json_mgr=bool(pcfg.get("use_json_mgr", True)),
                    cutoff_model=cutoff_model,
                )
                tb_by_size = pcfg.get("test_board_pool_by_size")
                if isinstance(tb_by_size, dict):
                    p_len = len(full_problem)
                    if p_len <= 56000 and tb_by_size.get("compact_32k"):
                        tb_raw = list(tb_by_size["compact_32k"])
                    elif p_len <= 180000 and tb_by_size.get("mid_64k"):
                        tb_raw = list(tb_by_size["mid_64k"])
                    elif tb_by_size.get("large_256k"):
                        tb_raw = list(tb_by_size["large_256k"])
                    else:
                        tb_raw = list(pcfg.get("test_board_pool") or [])
                else:
                    tb_raw = list(pcfg.get("test_board_pool") or [])
                tb_live = (
                    _filter_pool_for_prompt(tb_raw, full_problem, mac_info, primary_model, cluster=cluster)
                    if tb_raw
                    else None
                )
                passed, best_files, final_text, last_verify = _run_multiagent(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, routes,
                    max_iters=int(pcfg.get("multi_max_iters") or max_iters),
                    parallel_workers=int(pcfg.get("parallel_workers", 1)),
                    initial_files=best_files or None,
                    initial_verify=last_verify,
                    manager_decides_done=bool(pcfg.get("manager_decides_done", False)),
                    test_board_pool=tb_live or None,
                    test_board_effort=str(pcfg.get("test_board_effort", "medium")),
                    test_board_max_tokens=int(pcfg.get("test_board_max_tokens", 12288)),
                    test_board_grace_s=float(pcfg.get("test_board_grace_s", 20.0)),
                    test_board_decision_model=pcfg.get("test_board_decision_model", "jev-decision"),
                    auditor_model=pcfg.get("auditor_model"),
                    auditor_effort=str(pcfg.get("auditor_effort", "high")),
                    auditor_max_tokens=int(pcfg.get("auditor_max_tokens", 32768)),
                    auditor_max_rounds=int(pcfg.get("auditor_max_rounds", 0)),
                    timeout_s=timeout_s,
                    verify_lock=verify_lock,
                    on_progress=on_progress,
                    worker_max_rounds=(int(pcfg["worker_max_rounds"]) if pcfg.get("worker_max_rounds") is not None else None),
                )
        elif engine == "heterogeneous":
            plan_m = _pick_live_model(pcfg["plan_model"], cluster, pool_models)
            wrk_m = _pick_live_model(pcfg["worker_model"], cluster, [plan_m] + pool_models)
            if wrk_m == "qwen4-m5-pro" and mac_info.get("m5_skipped_fallback_to_4090"):
                wrk_m = plan_m
            if gate_tier == "fast_single" and verify_cmd:
                fast_route = build_role_route(wrk_m, pcfg.get("worker_effort", "medium"), "single", max_tokens)
                _emit_progress(on_progress, f"[{tid_safe}] fast-first attempt on {wrk_m} (gated by {gate_model})")
                passed, best_files, final_text, last_verify = _run_single_retry(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, fast_route, cutoff_route,
                    max_iters=1, timeout_s=timeout_s, verify_lock=verify_lock,
                    on_progress=on_progress,
                )
                if passed:
                    _emit_progress(on_progress, f"[{tid_safe}] fast-first PASSED on {wrk_m}")
            if not passed:
                routes = build_heterogeneous_routes(
                    plan_m, wrk_m,
                    plan_effort=pcfg.get("plan_effort", "high"),
                    worker_effort=pcfg.get("worker_effort", "medium"),
                    mgr_effort=pcfg.get("mgr_effort"),
                    max_tokens=max_tokens,
                    use_json_mgr=bool(pcfg.get("use_json_mgr", True)),
                    cutoff_model=cutoff_model,
                )
                passed, best_files, final_text, last_verify = _run_multiagent(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, routes,
                    max_iters=max_iters,
                    parallel_workers=1,
                    initial_files=best_files or None,
                    initial_verify=last_verify,
                    timeout_s=timeout_s,
                    verify_lock=verify_lock,
                    on_progress=on_progress,
                )
        elif engine == "swarm_board":
            raw_board_pool = list(pcfg.get("pool_models") or [primary_model] * max(2, int(pcfg.get("parallel_workers", 4))))
            eff_board_pool = _filter_pool_for_prompt(
                raw_board_pool, full_problem, mac_info, primary_model, cluster=cluster
            )
            passed, best_files, final_text, last_verify, board_summary = _run_swarm_board(
                ws,
                full_problem,
                workdir,
                norm_outputs,
                verify_cmd,
                eff_board_pool,
                effort=pcfg.get("wrk_effort", "xhigh"),
                lead_effort=pcfg.get("lead_effort"),
                max_tokens=max_tokens,
                max_iters=max(1, min(max_iters, int(pcfg.get("board_max_iters", 2)))),
                max_tool_rounds=int(pcfg.get("max_tool_rounds", 0)),
                max_wakes=int(pcfg.get("max_wakes", 1)),
                max_posts_per_seat=int(pcfg.get("max_posts_per_seat", 8)),
                max_msg_len=int(pcfg.get("max_msg_len", 1200)),
                collect_all=bool(pcfg.get("collect_all", False)),
                collect_tail_grace_s=float(pcfg.get("collect_tail_grace_s", 60.0)),
                require_peer_check=bool(pcfg.get("require_peer_check", False)),
                peer_check_grace_s=float(pcfg.get("peer_check_grace_s", 35.0)),
                coach_model=pcfg.get("coach_model", "jev-decision"),
                decision_model=pcfg.get("decision_model", "jev-decision"),
                lead_only_winners=bool(pcfg.get("lead_only_winners", False)),
                timeout_s=timeout_s,
                verify_lock=verify_lock,
                on_progress=on_progress,
            )
        elif engine == "parallel_race":
            if not verify_cmd and pcfg.get("fallback_preset"):
                fb = str(pcfg["fallback_preset"])
                _emit_progress(on_progress, f"[{tid_safe}] no verify_cmd -> delegating {preset_name} to {fb}")
                return solve_task(
                    task=task,
                    workdir=workdir,
                    preset=fb,
                    output_files=output_files,
                    context_files=context_files,
                    verify_cmd=verify_cmd,
                    max_iters=max_iters,
                    timeout_s=timeout_s,
                    apply_on_pass_only=apply_on_pass_only,
                    task_id=tid_safe,
                    slot_model_override=slot_model_override,
                    min_mac_free_pct=min_mac_free_pct,
                    on_progress=on_progress,
                )
            eff_race_pool = _filter_pool_for_prompt(
                list(pcfg.get("pool_models") or [primary_model]), full_problem, mac_info, primary_model, cluster=cluster
            )
            eff_fast_pool = (
                _filter_pool_for_prompt(list(pcfg.get("fast_pool") or []), full_problem, mac_info, primary_model, cluster=cluster)
                if pcfg.get("fast_pool")
                else None
            )
            passed, best_files, final_text, last_verify = _run_parallel_race(
                ws,
                full_problem,
                workdir,
                norm_outputs,
                verify_cmd or "",
                eff_race_pool,
                fast_pool=eff_fast_pool,
                gate_tier=gate_tier,
                effort=pcfg.get("wrk_effort", "medium"),
                max_tokens=max_tokens,
                cutoff_route=cutoff_route,
                max_iters=max_iters,
                timeout_s=timeout_s,
                verify_lock=verify_lock,
                on_progress=on_progress,
            )
        elif engine in ("cascade", "cascade_pool"):
            raw_fast = slot_model_override or pcfg.get("fast_model") or primary_model
            if is_m5_model(raw_fast) and mac_info.get("m5_skipped_fallback_to_4090"):
                raw_fast = pcfg.get("heavy_model") or pcfg.get("slot_4090") or "qwen4-35b-a3b-swarm"
            fast_model = _pick_live_model(raw_fast, cluster, pool_models)
            raw_heavy = (
                pcfg.get("heavy_model")
                or (
                    pcfg.get("slot_4090")
                    if (
                        slot_model_override
                        and (is_3080_model(slot_model_override) or is_m5_model(slot_model_override))
                        and pcfg.get("slot_4090")
                    )
                    else None
                )
                or slot_model_override
                or primary_model
            )
            heavy_model = _pick_live_model(raw_heavy, cluster, pool_models)
            heavy_raced = False
            if skip_fast and prior_verify:
                last_verify = prior_verify

            if (gate_tier == "fast_single" or verify_cmd) and not skip_fast:
                raw_fast_pool = list(pcfg.get("fast_pool") or []) if not slot_model_override else []
                eff_fast_pool = (
                    _filter_pool_for_prompt(raw_fast_pool, full_problem, mac_info, fast_model, cluster=cluster)
                    if (len(raw_fast_pool) > 1 and verify_cmd)
                    else []
                )
                race_efforts: list[str] | None = None
                if (
                    pcfg.get("heavy_in_fast_race")
                    and verify_cmd
                    and not slot_model_override
                    and heavy_model != fast_model
                    and heavy_model not in eff_fast_pool
                ):
                    # Run the heavy single-shot as branch 1 of the race instead of after it, so the big GPU
                    # works while the fast pool does; the first passing verify wins either way.
                    base_pool = eff_fast_pool or [fast_model]
                    eff_fast_pool = [heavy_model] + base_pool
                    race_efforts = [pcfg.get("wrk_effort", "high")] + [pcfg.get("fast_effort", "medium")] * len(base_pool)
                    heavy_raced = True
                if len(eff_fast_pool) > 1:
                    passed, best_files, final_text, last_verify = _run_fast_race(
                        ws,
                        full_problem,
                        workdir,
                        norm_outputs,
                        verify_cmd,
                        eff_fast_pool,
                        pcfg.get("fast_effort", "medium"),
                        max_tokens,
                        cutoff_route,
                        timeout_s=timeout_s,
                        verify_lock=verify_lock,
                        on_progress=on_progress,
                        efforts=race_efforts,
                    )
                else:
                    _emit_progress(
                        on_progress,
                        f"[{tid_safe}] fast-first attempt on {fast_model} (effort={pcfg.get('fast_effort', 'medium')})",
                    )
                    fast_route = build_role_route(fast_model, pcfg.get("fast_effort", "medium"), "single", max_tokens)
                    passed, best_files, final_text, last_verify = _run_single_retry(
                        ws, full_problem, workdir, norm_outputs, verify_cmd, fast_route, cutoff_route,
                        max_iters=1, timeout_s=timeout_s, verify_lock=verify_lock,
                        on_progress=on_progress,
                    )
                    if passed:
                        _emit_progress(on_progress, f"[{tid_safe}] fast-first PASSED on {fast_model}")

            if not passed and not ws.is_cancelled() and defer_escalation:
                deferred = True
                _emit_progress(on_progress, f"[{tid_safe}] fast attempt failed on {fast_model}; handing to a 4090 slot")

            if not passed and not ws.is_cancelled() and not deferred and pcfg.get("heavy_single_first") and verify_cmd and not heavy_raced:
                heavy_effort = pcfg.get("wrk_effort", "high")
                heavy_iters = max(1, int(pcfg.get("heavy_single_iters", 1)))
                _emit_progress(
                    on_progress,
                    f"[{tid_safe}] heavy single-shot on {heavy_model} (effort={heavy_effort}, iters={heavy_iters}, skipping manager overhead)",
                )
                heavy_single_route = build_role_route(heavy_model, heavy_effort, "single", max_tokens)
                length_retry = int(pcfg.get("length_retry_max_tokens") or 0) or None
                if length_retry and _hit_token_limit(last_verify):
                    heavy_single_route = dict(heavy_single_route, max_tokens=max(length_retry, int(heavy_single_route["max_tokens"])))
                heavy_prompt = full_problem
                if last_verify and last_verify.get("ran") and not last_verify.get("passed"):
                    heavy_prompt = (
                        f"{full_problem}\n\nPRIOR FAST-RACE VERIFY FAILURE (avoid this mistake):\n"
                        f"{(last_verify.get('output') or '')[:2000]}"
                    )
                passed, h_files, h_text, h_verify = _run_single_retry(
                    ws, heavy_prompt, workdir, norm_outputs, verify_cmd, heavy_single_route, cutoff_route,
                    max_iters=heavy_iters, timeout_s=timeout_s, verify_lock=verify_lock,
                    on_progress=on_progress, length_retry_max_tokens=length_retry,
                )
                if h_files:
                    best_files = h_files
                if h_text:
                    final_text = h_text
                if h_verify is not None:
                    last_verify = h_verify
                if passed:
                    _emit_progress(on_progress, f"[{tid_safe}] heavy single-shot PASSED on {heavy_model}")

            if not passed and not ws.is_cancelled() and not deferred and not pcfg.get("skip_multiagent"):
                raw_worker_pool = list(pcfg.get("worker_pool") or []) if not slot_model_override else []
                eff_worker_pool = (
                    _filter_pool_for_prompt(raw_worker_pool, full_problem, mac_info, heavy_model, cluster=cluster)
                    if (len(raw_worker_pool) > 1 and verify_cmd)
                    else None
                )
                _emit_progress(
                    on_progress,
                    f"[{tid_safe}] escalating to multiagent on {heavy_model} "
                    f"(mgr={pcfg.get('mgr_effort', 'low')}, wrk={pcfg.get('wrk_effort', 'medium')}"
                    + (f", pool={_summarize_pool(eff_worker_pool)}" if eff_worker_pool else "")
                    + ")",
                )
                heavy_routes = build_multiagent_routes(
                    heavy_model,
                    mgr_effort=pcfg.get("mgr_effort", "low"),
                    wrk_effort=pcfg.get("wrk_effort", "medium"),
                    max_tokens=max_tokens,
                    use_json_mgr=bool(pcfg.get("use_json_mgr", True)),
                    cutoff_model=cutoff_model,
                )
                passed, best_files, final_text, last_verify = _run_multiagent(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, heavy_routes,
                    max_iters=max_iters,
                    parallel_workers=len(eff_worker_pool) if eff_worker_pool else 1,
                    worker_pool=eff_worker_pool,
                    pin_slot_sessions=bool(pcfg.get("pin_slot_sessions", False)),
                    initial_files=best_files or None,
                    initial_verify=last_verify,
                    timeout_s=timeout_s,
                    verify_lock=verify_lock,
                    on_progress=on_progress,
                )

            eff_board_esc = board_escalate_preset or pcfg.get("board_escalate_preset")
            if (
                not passed
                and not ws.is_cancelled()
                and not deferred
                and eff_board_esc
                and verify_cmd
            ):
                try:
                    _, esc_cfg = get_preset(str(eff_board_esc))
                    esc_pool, _ = _effective_pool(esc_cfg, min_mac_free_pct, cluster=cluster)
                    esc_pool = _filter_pool_for_prompt(
                        esc_pool, full_problem, mac_info, heavy_model, cluster=cluster
                    )
                    if len(esc_pool) >= 2:
                        _emit_progress(
                            on_progress,
                            f"[{tid_safe}] hard-tail board rescue via {eff_board_esc} ({len(esc_pool)} peers)",
                        )
                        b_ok, b_files, b_text, b_verify, b_summary = _run_swarm_board(
                            ws,
                            full_problem,
                            workdir,
                            norm_outputs,
                            verify_cmd,
                            esc_pool,
                            effort=str(esc_cfg.get("wrk_effort", "high")),
                            lead_effort=esc_cfg.get("lead_effort"),
                            max_tokens=int(esc_cfg.get("max_tokens", max_tokens)),
                            max_iters=1,
                            max_tool_rounds=int(esc_cfg.get("max_tool_rounds", 0)),
                            max_wakes=int(esc_cfg.get("max_wakes", 1)),
                            max_posts_per_seat=int(esc_cfg.get("max_posts_per_seat", 4)),
                            max_msg_len=int(esc_cfg.get("max_msg_len", 600)),
                            require_peer_check=bool(esc_cfg.get("require_peer_check", True)),
                            peer_check_grace_s=float(esc_cfg.get("peer_check_grace_s", 30.0)),
                            coach_model=esc_cfg.get("coach_model", "jev-decision"),
                            decision_model=esc_cfg.get("decision_model", "jev-decision"),
                            timeout_s=timeout_s,
                            verify_lock=verify_lock,
                            on_progress=on_progress,
                        )
                        board_summary = dict(b_summary, hard_tail_rescue_preset=str(eff_board_esc))
                        if b_ok:
                            passed = True
                            if b_files:
                                best_files = b_files
                            if b_text:
                                final_text = b_text
                            if b_verify is not None:
                                last_verify = b_verify
                except Exception:
                    pass
        else:
            raise ValueError(f"Unsupported engine '{engine}' in preset '{preset_name}'")
    finally:
        if passed and best_files:
            _write_files_to_workdir(workdir, best_files)
        elif norm_outputs and (ws.is_cancelled() or (apply_on_pass_only and verify_cmd)):
            _restore_originals(workdir, originals)
        elif best_files and not (ws.is_cancelled() or (apply_on_pass_only and verify_cmd)):
            _write_files_to_workdir(workdir, best_files)

    elapsed_s = round(time.monotonic() - t_start, 2)
    status_lbl = "CANCELLED" if ws.is_cancelled() else ("PASSED" if passed else "FAILED")
    _emit_progress(
        on_progress,
        f"[{tid_safe}] done: {status_lbl} (calls={len(ws.calls)}, elapsed={elapsed_s}s)",
    )
    total_ctok = sum(int(c.get("completion_tokens") or 0) for c in ws.calls)
    total_ptok = sum(int(c.get("prompt_tokens") or 0) for c in ws.calls)
    infra_errors = sum(1 for c in ws.calls if c.get("infra_exhausted"))

    wrote_files = (
        sorted(best_files.keys())
        if best_files and (passed or not (ws.is_cancelled() or (apply_on_pass_only and verify_cmd)))
        else []
    )
    result: dict[str, Any] = {
        "task_id": tid_safe,
        "passed": passed,
        "cancelled": ws.is_cancelled(),
        "preset": preset_name,
        "slot_4090": pcfg.get("slot_4090"),
        "primary_model": primary_model,
        "gate_tier": gate_tier,
        "elapsed_s": elapsed_s,
        "calls": len(ws.calls),
        "prompt_tokens": total_ptok,
        "completion_tokens": total_ctok,
        "infra_errors": infra_errors,
        "parse_fallbacks": len(ws.parse_fallbacks),
        "files_written": wrote_files,
        "verify": last_verify,
        "notes_tail": ws.read("notes.md")[-2000:].strip(),
        "final_text": final_text[:4000] if not norm_outputs else "",
        "artifact_dir": str(artifact_dir),
        "mac_guard": mac_info or None,
    }
    if deferred:
        result["deferred_escalation"] = True
    if board_summary is not None:
        result["board"] = board_summary
    if out_live_state is not None:
        result["live_solver_state"] = out_live_state
    ws.write("result.json", json.dumps(result, indent=2))
    return result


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
) -> dict[str, Any]:
    """Run multiple independent tasks concurrently across the preset's GPU slot pool (zero mid-batch 4090 swaps)."""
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

    batch_tooling_domain = str((route_info or {}).get("tooling_domain") or "none")
    batch_tool_mode = (route_info or {}).get("tool_mode")
    batch_board_policy = (route_info or {}).get("board_policy") or {}
    batch_escalate_board = batch_board_policy.get("escalate_board_preset")
    batch_shared_shelf_dir: str | None = None
    if batch_board_policy.get("shared_shelf_batch"):
        shelf_path = _artifact_root() / f"batch_shelf_{time.strftime('%Y%m%d-%H%M%S')}"
        shelf_path.mkdir(parents=True, exist_ok=True)
        batch_shared_shelf_dir = str(shelf_path)
    if (batch_tooling_domain == "none" or not batch_tool_mode) and tasks:
        sample_blob = "\n---\n".join(str(it.get("task") or "")[:600] for it in tasks[:3] if it.get("task"))
        if sample_blob.strip():
            cls_batch = classify_work_ps5(
                sample_blob,
                task_count=len(tasks),
                has_verify_cmd=any(bool(it.get("verify_cmd")) for it in tasks),
                decision_fn=gateway_decision,
            )
            if batch_tooling_domain == "none":
                batch_tooling_domain = str(cls_batch.get("tooling_domain") or "none")
            if not batch_tool_mode:
                batch_tool_mode = cls_batch.get("tool_mode")
    pool_models, mac_info = _effective_pool(pcfg, min_mac_free_pct, cluster=cluster)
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
        m = _pick_live_model(
            pcfg.get("model") or pcfg.get("heavy_model") or pcfg.get("plan_model") or "qwen4-35b-a3b-swarm",
            cluster,
        )
        pool_models = [m] * int(pcfg.get("max_parallel", 1))

    concurrency = min(
        int(max_parallel or pcfg.get("max_parallel", len(pool_models))),
        max(1, len(pool_models)),
        max(1, len(tasks)),
    )
    _emit_progress(
        on_progress,
        f"[batch] starting {len(tasks)} task(s) preset={preset_name} concurrency={concurrency}",
    )

    # Load resumable checkpoint if given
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

    active_slots = pool_models[:concurrency]
    fast_4090_slots = sum(1 for m in active_slots if is_4090_model(m))
    slow_slots = len(active_slots) - fast_4090_slots
    raw_tail = pcfg.get("slow_tail_cutoff")
    if raw_tail is not None:
        tail_cutoff = max(0, int(raw_tail)) if (fast_4090_slots > 0 and slow_slots > 0) else 0
    else:
        tail_cutoff = fast_4090_slots if (fast_4090_slots > 0 and slow_slots > 0) else 0

    results: list[dict[str, Any]] = []
    skipped = 0
    completed_count = 0
    progress_lock = threading.Lock()
    pending_items: list[tuple[int, dict[str, Any]]] = []

    for idx, item in enumerate(tasks):
        tid = str(item.get("id") or item.get("task_id") or f"task_{idx + 1}")
        if tid in done_by_id:
            rec = dict(done_by_id[tid], resumed_from_checkpoint=True)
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
                    time.sleep(min(1.0, max(0.02, _M5_REPROBE_INTERVAL_S / 4.0)))
                    continue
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

    def _run_slot_task(
        item: dict[str, Any],
        tid: str,
        slot_model: str,
        *,
        defer: bool,
        prior: dict[str, Any] | None,
        slot_cluster: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return solve_task(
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
                slot_model_override=slot_model if pcfg["engine"] in ("multiagent_pool", "cascade_pool") else None,
                min_mac_free_pct=min_mac_free_pct,
                on_progress=on_progress,
                cluster_override=slot_cluster if slot_cluster is not None else cluster,
                cancel_event=cancel_event,
                tooling_domain=item.get("tooling_domain") or batch_tooling_domain,
                tool_mode=item.get("tool_mode") or batch_tool_mode,
                defer_escalation=defer and prior is None,
                skip_fast=prior is not None,
                prior_verify=(prior or {}).get("verify"),
                board_escalate_preset=item.get("board_escalate_preset") or batch_escalate_board,
                shared_shelf_dir=item.get("shared_shelf_dir") or batch_shared_shelf_dir,
            )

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
            ex = ThreadPoolExecutor(max_workers=len(active_slots))
            try:
                futs = {ex.submit(_slot_worker, m) for m in active_slots}
                while futs:
                    if cancel_event is not None and cancel_event.is_set():
                        ex.shutdown(wait=False, cancel_futures=True)
                        break
                    done_futs, futs = wait(futs, timeout=0.2, return_when=FIRST_COMPLETED)
                    for f in done_futs:
                        f.result()
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
    finally:
        try:
            cleanup_orphaned_sandbox_processes()
        except Exception:
            pass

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
        "total": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "resumed_from_checkpoint": skipped,
        "elapsed_s": elapsed_s,
        "total_completion_tokens": total_ctok,
        "aggregate_tok_s": agg_tps,
        "failed_ids": [r["task_id"] for r in results if not r.get("passed")],
        "mac_guard": mac_info or None,
        "results": results,
    }
