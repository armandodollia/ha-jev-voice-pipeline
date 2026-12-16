"""loopwatch: stop unattended agent loops with cheap counters plus the local decision model.

Per agent session (a delegated child has its own session) it counts tool calls since the last sign of progress
(a file edit, or for tasks that don't edit files, a call on something not seen before), identical repeated calls,
and assistant text written since the last progress. When a counter trips it asks the Jev decision model
(POST /v1/decision on the home gateway, ~0.5 s) two fixed-choice questions about a short activity digest:
  looping (yes/no) and next move (let_it_work / tell_it_to_edit_now / stop_it).
A confident "looping" adds a nudge to the tool result the model is about to read; after MAX_NUDGES, or at the hard
caps that need no model, every further tool call in that session is blocked with a message telling the model to
give its final answer. The decision endpoint failing never blocks anything except the hard caps.

Every check is logged as a JSON line to LOG_FILE so thresholds can be tuned on real runs.
Settings: environment variables LOOPWATCH_<NAME> override the defaults below.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)


def _env(name, default):
    raw = os.environ.get(f"LOOPWATCH_{name}")
    if raw is None:
        return default
    return type(default)(raw)


# The home gateway's decision endpoint (gateway.py /v1/decision) and its bearer key; LOOPWATCH_* overrides both.
_URL = "http://127.0.0.1:8090/v1/decision"
_KEY = os.path.expanduser("~/home-llm/gateway/secrets/gateway-key.txt")
_LOG = os.path.join(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")), "logs", "loopwatch.log")
DECISION_URL = _env("DECISION_URL", _URL)
KEY_FILE = _env("KEY_FILE", _KEY)
LOG_FILE = _env("LOG_FILE", _LOG)
CHECK_AFTER = _env("CHECK_AFTER", 12)          # calls without progress before the first check
RECHECK_EVERY = _env("RECHECK_EVERY", 8)       # further calls without progress between checks
REPEAT_TRIGGER = _env("REPEAT_TRIGGER", 3)     # identical calls (same tool, args and output) in the window that trigger a check
REPEAT_WINDOW = _env("REPEAT_WINDOW", 10)      # last N calls searched for identical calls
NARRATION_TRIGGER = _env("NARRATION_TRIGGER", 12000)   # assistant chars since progress that trigger a check
P_LOOPING = _env("P_LOOPING", 0.8)             # decision probability needed to act
MAX_NUDGES = _env("MAX_NUDGES", 2)             # nudges before a confident "looping" stops the session
HARD_STOP_NO_PROGRESS = _env("HARD_STOP_NO_PROGRESS", 60)   # calls without progress: stop without asking
HARD_STOP_REPEATS = _env("HARD_STOP_REPEATS", 6)            # identical calls in the window: stop without asking
TIMEOUT_S = _env("TIMEOUT_S", 10.0)

EDIT_TOOLS = {"write_file", "patch"}
TERMINAL_WRITE = re.compile(
    r"(sed\s+-i|>>?\s*[\w./\\-]+\.\w+|\btee\b|\bmv\b|\bcp\b|git\s+(apply|commit|checkout\s+--)|"
    r"open\([^)]*['\"][wa]b?['\"]|write_text\(|apply_patch|perl\s+-pi)")
CODE_WRITE = re.compile(r"(write_file\(|patch\(|open\([^)]*['\"][wa]b?['\"]|write_text\(|write_bytes\()")

_lock = threading.Lock()
_sessions: dict[str, "State"] = {}
_goals: dict[str, str] = {}


class State:
    def __init__(self, key: str):
        self.key = key
        self.task = ""
        self.needs_edits: bool | None = None
        self.calls = 0
        self.edits = 0
        self.since_progress = 0
        self.next_check = CHECK_AFTER
        self.seen_targets: set[str] = set()
        self.sigs: list[str] = []
        self.repeat = 0
        self.chars_since_progress = 0
        self.last_text = ""
        self.recent: list[str] = []
        self.nudges = 0
        self.pending_note = ""
        self.stopped = ""


def _key(kwargs) -> str:
    return str(kwargs.get("session_id") or kwargs.get("task_id") or "default")


def _state(kwargs) -> State:
    k = _key(kwargs)
    with _lock:
        st = _sessions.get(k)
        if st is None:
            st = _sessions[k] = State(k)
            if k in _goals:
                st.task = _goals.pop(k)
            _log({"event": "session", "session": k, "child": bool(st.task)})
        return st


def _log(event: dict) -> None:
    try:
        event["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _target(tool: str, args: dict) -> str:
    for k in ("path", "file_path", "url", "query", "pattern", "command", "code", "goal"):
        v = args.get(k)
        if isinstance(v, str) and v:
            return v.replace("\n", " ")[:120]
    return json.dumps(args, sort_keys=True, default=str)[:120]


def _is_edit(tool: str, args: dict, ok: bool) -> bool:
    if not ok:
        return False
    if tool in EDIT_TOOLS:
        return True
    if tool == "terminal":
        return bool(TERMINAL_WRITE.search(str(args.get("command") or "")))
    if tool == "execute_code":
        return bool(CODE_WRITE.search(str(args.get("code") or "")))
    return False


def _decide(instructions: str, schema: dict, context: str) -> dict | None:
    try:
        headers = {"Content-Type": "application/json"}
        if KEY_FILE and Path(KEY_FILE).is_file():   # no key file: an unauthenticated decision endpoint
            headers["Authorization"] = f"Bearer {Path(KEY_FILE).read_text(encoding='utf-8').strip()}"
        body = {"model": "home", "instructions": instructions, "schema": schema, "contexts": [context]}
        req = urllib.request.Request(DECISION_URL, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            res = json.load(r)
        return (res.get("results") or [res])[0].get("fields")
    except Exception as e:
        logger.debug("loopwatch decision failed: %s", e)
        return None


def _needs_edits(st: State) -> bool | None:
    if st.needs_edits is None and st.task:
        f = _decide("Read the task an AI agent was given.",
                    {"edits": {"type": "boolean", "description": "To finish this task, must the agent create or change files?"}},
                    f"Task: {st.task[:1500]}")
        if f and f["edits"]["probability"] >= 0.7:
            st.needs_edits = bool(f["edits"]["value"])
    return st.needs_edits


def _digest(st: State, why: str) -> str:
    progress = (f"File edits so far: {st.edits}." if st.needs_edits is not False
                else "This task does not need file edits; progress means looking at new things.")
    return (f"Task: {st.task[:600] or '(unknown)'}\n"
            f"Tool calls so far: {st.calls}. {progress} Calls since the last progress: {st.since_progress}. "
            f"Most repeated identical call (same output): {st.repeat} of the last {REPEAT_WINDOW} calls. Assistant text since the last progress: "
            f"{st.chars_since_progress} characters. Check reason: {why}.\n"
            "Last calls:\n" + "\n".join(f"- {c}" for c in st.recent[-8:]) +
            (f"\nLast assistant text: '{st.last_text[-400:]}'" if st.last_text else ""))


SCHEMA = {
    "looping": {"type": "boolean", "description": (
        "Is the agent stuck: re-reading the same files, re-running the same command with the same result, "
        "or writing long plans instead of doing the work?")},
    "next": {"type": "enum", "choices": ["let_it_work", "tell_it_to_edit_now", "stop_it"],
             "description": "Best supervisor move"},
}


def _stop(st: State, reason: str) -> None:
    st.stopped = reason
    st.pending_note = (f"\n\n[loopwatch] This run was stopped: {reason}. Do not call any more tools. "
                       "Reply now with a short final answer: what you changed, what is still broken, and why you got stuck.")
    _log({"event": "stop", "session": st.key, "reason": reason, "calls": st.calls, "edits": st.edits})


def _check(st: State, why: str) -> None:
    _needs_edits(st)
    f = _decide("You supervise an AI agent working unattended. Judge from the activity summary whether it is doing "
                "useful work.", SCHEMA, _digest(st, why))
    _log({"event": "check", "session": st.key, "why": why, "calls": st.calls, "edits": st.edits,
          "since_progress": st.since_progress, "repeat": st.repeat, "chars": st.chars_since_progress,
          "needs_edits": st.needs_edits, "fields": {k: [v["value"], round(v["probability"], 3)] for k, v in (f or {}).items()}})
    if not f:
        return
    looping = f["looping"]["value"] is True and f["looping"]["probability"] >= P_LOOPING
    let_work = f["next"]["value"] == "let_it_work" and f["next"]["probability"] >= P_LOOPING
    if not looping or let_work:
        return
    if st.nudges >= MAX_NUDGES or (f["next"]["value"] == "stop_it" and f["next"]["probability"] >= P_LOOPING
                                   and st.nudges >= 1):
        _stop(st, f"no progress after {st.since_progress} tool calls and {st.nudges} warnings ({why})")
        return
    st.nudges += 1
    edit_hint = ("Make the file change now with patch or write_file" if st.needs_edits is not False
                 else "Use what you have already found")
    st.pending_note = (f"\n\n[loopwatch] Warning {st.nudges} of {MAX_NUDGES}: {why}. {edit_hint}, "
                       "or say in one sentence what blocks you. Do not re-read files or re-run commands you already ran.")


# ---------------------------------------------------------------------------- hooks

def _on_pre_llm_call(**kwargs):
    st = _state(kwargs)
    msg = kwargs.get("user_message")
    if isinstance(msg, str) and msg.strip() and not st.task:
        st.task = msg.strip()
    return None


def _on_subagent_start(**kwargs):
    k = kwargs.get("child_session_id")
    goal = kwargs.get("child_goal")
    if k and isinstance(goal, str):
        with _lock:
            if k in _sessions:
                _sessions[k].task = _sessions[k].task or goal
            else:
                _goals[str(k)] = goal
    return None


def _on_pre_tool_call(tool_name="", args=None, **kwargs):
    st = _state(kwargs)
    if st.stopped:
        return {"action": "block", "message": (
            f"[loopwatch] Stopped: {st.stopped}. No more tool calls in this run. "
            "Reply now with a short final answer: what you changed, what is still broken, and why you got stuck.")}
    return None


def _on_post_api_request(**kwargs):
    st = _state(kwargs)
    msg = kwargs.get("assistant_message")
    text = ""
    if isinstance(msg, dict):
        text = msg.get("content") or ""
    if isinstance(text, list):
        text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
    chars = kwargs.get("assistant_content_chars")
    st.chars_since_progress += int(chars if isinstance(chars, int) else len(text or ""))
    if text:
        st.last_text = str(text)[-600:]
    return None


def _on_transform_tool_result(tool_name="", args=None, result="", **kwargs):
    args = args if isinstance(args, dict) else {}
    st = _state(kwargs)
    if st.stopped:
        note, st.pending_note = st.pending_note, ""
        return (result or "") + note if note else None
    status = str(kwargs.get("status") or "ok").lower()
    ok = status in ("ok", "success", "completed", "") and not kwargs.get("error_type")
    st.calls += 1
    target = _target(tool_name, args)
    sig = hashlib.sha1(f"{tool_name}|{json.dumps(args, sort_keys=True, default=str)}|{str(result)[:4000]}".encode()).hexdigest()
    st.sigs = (st.sigs + [sig])[-REPEAT_WINDOW:]
    st.repeat = st.sigs.count(sig)
    short = str(result or "").replace("\n", " ")[:110]
    st.recent.append(f"{tool_name} {target[:80]} -> {'ok' if ok else status}: {short}")
    st.recent = st.recent[-12:]

    progress = False
    if _is_edit(tool_name, args, ok):
        st.edits += 1
        progress = True
    elif st.needs_edits is False and f"{tool_name}|{target}" not in st.seen_targets:
        progress = True
    st.seen_targets.add(f"{tool_name}|{target}")
    if progress:
        st.since_progress = 0
        st.chars_since_progress = 0
        st.next_check = CHECK_AFTER
    else:
        st.since_progress += 1

    if st.since_progress >= HARD_STOP_NO_PROGRESS:
        _stop(st, f"{st.since_progress} tool calls without progress")
    elif st.repeat >= HARD_STOP_REPEATS:
        _stop(st, f"the same {tool_name} call with the same output {st.repeat} times in the last {REPEAT_WINDOW} calls")
    else:
        why = ""
        if st.repeat == REPEAT_TRIGGER:
            why = f"the same {tool_name} call with the same output {st.repeat} times in the last {REPEAT_WINDOW} calls"
        elif st.since_progress >= st.next_check:
            why = f"no progress in {st.since_progress} tool calls"
            st.next_check = st.since_progress + RECHECK_EVERY
        elif st.chars_since_progress >= NARRATION_TRIGGER and st.since_progress >= 3:
            why = f"{st.chars_since_progress} characters of text without progress"
        if why:
            _check(st, why)
            if "characters of text" in why:
                st.chars_since_progress = 0

    note, st.pending_note = st.pending_note, ""
    return (result or "") + note if note else None


def register(ctx) -> None:
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    ctx.register_hook("subagent_start", _on_subagent_start)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_api_request", _on_post_api_request)
    ctx.register_hook("transform_tool_result", _on_transform_tool_result)
