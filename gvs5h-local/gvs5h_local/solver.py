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
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Callable

from .gateway import (
    check_mac_resources,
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

    tool_mode = _worker_tool_mode(ws, model=model)
    sbx = WorkerSandbox(workdir, output_files=output_files, tag=f"{ws.task_id}_{session_suffix}")
    try:
        if tool_mode == "python":
            target_clause = (
                "Target files to create or update via `ws.write` / `ws.edit`:\n"
                + "\n".join(f"- {p}" for p in output_files)
                if output_files
                else "Use `ws.write` / `ws.edit` to create or update the required files cleanly in your sandbox."
            )
            verify_clause = (
                f"\nVerification command (run this with `ws.sh(...)` inside `run_python` before finishing):\n{verify_cmd}"
                if verify_cmd
                else ""
            )
            tool_sys = (
                f"{system_intro}\n\n"
                "You have ONE agentic tool inside an isolated copy-on-write sandbox of the workspace: `run_python`.\n"
                "A pre-imported `ws` helper is already in scope (no import needed): "
                "`ws.files(subdir='.', glob='')`, `ws.grep(pattern, subdir='.', glob='')`, "
                "`ws.read(path, start=1, end=None)`, `ws.read_bytes(path)`, "
                "`ws.write(path, content)`, `ws.edit(path, old, new)`, and `ws.sh(cmd, timeout=60)`.\n"
                "Batch multiple file reads, searches, calculations, edits, and verification commands into as few "
                "`run_python` calls as possible (ideally 1 to 2). Filter and summarize inside Python and `print()` only "
                "concise facts so context stays small. Always write/edit via `ws.write`/`ws.edit` (not raw `open(..., 'w')`), "
                "fix any errors you observe, and finish with a short factual summary."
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
            tool_sys = (
                f"{system_intro}\n\n"
                "You have full agentic tools inside an isolated copy-on-write sandbox of the workspace: "
                "`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, and `run_command`.\n"
                "Inspect any files you need, write/edit code directly with `write_file`/`edit_file`, run compilers/tests/Python "
                "scripts with `run_command`, fix any errors you observe, and finish with a short factual summary."
                + ws.tooling_suffix()
                + "\n\n"
                + target_clause
                + verify_clause
            )

        session_id = f"gvs5h-{ws.task_id}-{session_suffix}" if session_suffix else f"gvs5h-{ws.task_id}"
        flow_id = f"gvs5h-{ws.task_id}:{role}"
        res = run_tool_worker(
            sbx=sbx,
            model=model,
            system_prompt=tool_sys,
            user_prompt=user_prompt,
            tool_mode=tool_mode,
            reasoning_effort=route.get("reasoning_effort"),
            reasoning_budget_tokens=route.get("reasoning_budget_tokens"),
            max_tokens=int(route.get("max_tokens") or 16384),
            temperature=temperature,
            session_id=session_id,
            flow_id=flow_id,
            cancel_event=eff_cancel,
            on_step=(
                (lambda step: _emit_progress(on_progress, f"[{ws.task_id}] ({model}) {step}"))
                if on_progress is not None
                else None
            ),
        )
        ws.record_call({
            "t": round(time.time(), 3),
            "role": role,
            "model": model,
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
            "infra_exhausted": False,
        })

        if res.get("cancelled") or (eff_cancel is not None and eff_cancel.is_set()):
            return {
                "files": {},
                "answer": "",
                "notes": "",
                "status": "cancelled",
                "cancelled": True,
                "verify": {"ran": False, "passed": False, "returncode": -1, "output": "CANCELLED"},
            }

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
                ver = run_verify_cmd(str(sbx.root), verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel)
            else:
                ver = {"ran": False, "passed": bool(files), "returncode": 0, "elapsed_s": 0.0, "output": ""}
        elif verify_cmd:
            ver = run_verify_cmd(str(sbx.root), verify_cmd, timeout_s=timeout_s, cancel_event=eff_cancel)
        else:
            ver = {"ran": False, "passed": bool(files or reply_text.strip()), "returncode": 0, "elapsed_s": 0.0, "output": ""}

        clean_summary = strip_think(reply_text)[:3000]
        return {
            "files": files,
            "answer": clean_summary,
            "notes": clean_summary[:2000],
            "status": "solved" if ver.get("passed") else "progress",
            "cancelled": False,
            "tool_calls_ran": res.get("tool_calls_ran", 0),
            "verify": ver,
        }
    finally:
        sbx.cleanup()

MAX_TASKS = 12
MAX_PLAN_CHARS = 4000
MAX_NOTES_CHARS = 12000
DEFAULT_ARTIFACT_ROOT = Path(
    os.path.expanduser(os.environ.get("GVS5H_STATE_DIR", "~/.local/state/gvs5h-local/runs"))
)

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
) -> dict[str, Any]:
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cancel_event is not None and cancel_event.is_set():
        return {"ran": False, "passed": False, "returncode": -1, "elapsed_s": 0.0, "output": "CANCELLED"}
    try:
        proc = subprocess.Popen(
            verify_cmd,
            cwd=workdir,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        timed_out = False
        cancelled = False
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                break
            if time.monotonic() - t0 > timeout_s:
                timed_out = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                break
            time.sleep(0.1)
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            stdout, stderr = proc.communicate(timeout=2)
        elapsed = round(time.monotonic() - t0, 3)
        if cancelled:
            return {
                "ran": True,
                "passed": False,
                "returncode": -1,
                "elapsed_s": elapsed,
                "output": "VERIFY CANCELLED",
            }
        if timed_out:
            return {
                "ran": True,
                "passed": False,
                "returncode": -1,
                "elapsed_s": elapsed,
                "output": f"VERIFY TIMED OUT after {timeout_s}s\n" + truncate_verify_output((stdout or "") + "\n" + (stderr or ""), 3500),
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
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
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
    flow_id = f"gvs5h-{ws.task_id}:{role}"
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
            snip = body if len(body) <= 8000 else body[:8000] + "\n...[truncated]..."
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
                cancel_event=ws.cancel_event,
                on_progress=on_progress,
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
    # - 64K slots (qwen4-3080, qwen4-m5-pro-swarm): ~115K chars
    # - 32K slots (qwen4-3080-swarm, qwen4-35b-a3b-swarm-32k, qwen4-m5-pro-micro): ~56K chars
    # - 16K slots (qwen4-3080-micro, qwen4-35b-a3b-micro): ~26K chars
    plen = len(prompt_text)
    skip_64k = plen > 115000
    skip_32k = plen > 56000
    skip_16k = plen > 26000
    for m in models:
        if is_m5_model(m) and skip_m5:
            continue
        if cluster is not None and not _is_model_available(m, cluster):
            continue
        if m in ("qwen4-3080", "qwen4-m5-pro-swarm") and skip_64k:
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
                    r = f.result()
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
    timeout_s: int = 120,
    verify_lock: threading.Lock | None = None,
    on_progress: Callable[[str], None] | None = None,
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
                cancel_event=eff_cancel,
                on_progress=on_progress,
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

    # 3. Manager <-> fresh worker loop
    eff_worker_pool = list(worker_pool) if (worker_pool and len(worker_pool) > 1 and verify_cmd) else None
    wrk_label = _summarize_pool(eff_worker_pool) if eff_worker_pool else base_worker_model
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
        use_json = bool(mgr_route.get("response_format"))
        if use_json:
            mgr_sys = (
                "You are the PRIMARY manager coordinating fresh-context workers. "
                "Review the ledger and latest verification output. "
                "Return JSON matching the schema: status='done' ONLY if the solution is complete and passed verification (or no verify_cmd exists and output is complete), "
                "otherwise status='continue' with a sharp, concrete 'next' instruction for the next fresh worker."
            )
        else:
            mgr_sys = (
                "You are the PRIMARY manager coordinating fresh-context workers. "
                "Review the ledger and latest verification output. Respond with EXACTLY:\n"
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
            return True, best_files, final_text or ws.read("notes.md")[-2000:], last_verify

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
                        r = f.result()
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
            cancel_event=ws.cancel_event,
            on_progress=on_progress,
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
) -> dict[str, Any]:
    """Solve one task using a named GVS5H local preset (or 'auto' / 'daily' smart router).

    cascade_pool batches use defer_escalation on 3080/M5 slots: when the fast attempt fails, the
    result comes back with deferred_escalation=True instead of running the 4090 escalation in the
    slow slot's thread, and solve_batch hands the task to a 4090 slot with skip_fast=True.
    """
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
    eff_work_type = (route_info.get("work_type") if route_info else None) or ("bulk_batch" if slot_model_override else None)
    tooling_guidance = build_tooling_guidance(eff_tooling_domain, workdir=workdir)

    tid = task_id or hashlib.sha1(f"{time.time()}-{task[:200]}".encode("utf-8")).hexdigest()[:10]
    tid_safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", tid)[:48]
    run_stamp = time.strftime("%Y%m%d-%H%M%S")
    artifact_dir = DEFAULT_ARTIFACT_ROOT / f"{run_stamp}_{tid_safe}"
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
        or not norm_outputs
    )
    verify_lock = _get_verify_lock(workdir) if needs_lock else None

    passed = False
    deferred = False
    best_files: dict[str, str] = {}
    final_text = ""
    last_verify: dict[str, Any] | None = None
    gate_tier: str | None = None

    _emit_progress(
        on_progress,
        f"[{tid_safe}] starting preset={preset_name} engine={engine} primary={primary_model}",
    )

    try:
        gate_model = pcfg.get("gate_model", "jev-decision")
        if gate_model:
            _emit_progress(on_progress, f"[{tid_safe}] triaging via {gate_model}")
            gate_tier = _triage_complexity(ws, full_problem, gate_model)
            _emit_progress(on_progress, f"[{tid_safe}] triage ({gate_model}) -> tier={gate_tier}")

        if engine == "single_retry":
            base_effort = pcfg.get("wrk_effort", "high")
            if gate_tier == "fast_single" and base_effort == "high" and max_iters > 1 and verify_cmd:
                fast_route = build_role_route(primary_model, "medium", "single", max_tokens)
                passed, best_files, final_text, last_verify = _run_single_retry(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, fast_route, cutoff_route,
                    max_iters=1, timeout_s=timeout_s, verify_lock=verify_lock,
                    on_progress=on_progress,
                )
            if not passed:
                route = build_role_route(primary_model, base_effort, "single", max_tokens)
                passed, best_files, final_text, last_verify = _run_single_retry(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, route, cutoff_route,
                    max_iters=max_iters, timeout_s=timeout_s, verify_lock=verify_lock,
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
                passed, best_files, final_text, last_verify = _run_multiagent(
                    ws, full_problem, workdir, norm_outputs, verify_cmd, routes,
                    max_iters=max_iters,
                    parallel_workers=int(pcfg.get("parallel_workers", 1)),
                    initial_files=best_files or None,
                    initial_verify=last_verify,
                    timeout_s=timeout_s,
                    verify_lock=verify_lock,
                    on_progress=on_progress,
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
