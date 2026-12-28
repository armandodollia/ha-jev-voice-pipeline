#!/usr/bin/env python3
"""Native local T3 Code ACP (Agent Client Protocol) provider for GVS5H Local (Apex / Swarm).

Runs over stdio using JSON-RPC 2.0 matching T3 Code's `acpRegistry` driver.
Zero cloud models: all chat orchestration, tool calling, triage, and verified
GVS5H solving run locally across the local 4-machine cluster:
  - RTX 4090 (Basalt)
  - Apple M5 Pro (Splash)
  - RTX 3080 (Strata `qwen4-3080`)
  - PS5 (`PS5LM` `jev-decision`)
"""

from __future__ import annotations

import fnmatch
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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from . import served
from .gateway import (
    check_gateway_health,
    check_mac_resources,
    est_prompt_tokens,
    fetch_cluster_availability,
    fetch_monitor_state,
    gateway_chat,
    gateway_chat_stream,
    gateway_decision,
    parse_cluster_availability,
)
from .presets import get_catalog, list_presets, load_config
from .proc_guard import kill_process_tree
from .router import (
    _cluster_can_accept_mode,
    _is_3080_unknown_or_busy_legacy,
    _is_m5_usable,
    _node_lease_blocks_model,
    classify_work_ps5,
    evaluate_turn_progress_ps5,
    is_3080_model,
    is_4090_model,
    is_m5_model,
    model_for_4090_tier,
    pick_3080_orchestrator_model,
    resolve_session_route,
    resolve_worker_tool_mode,
    tier_for_4090_model,
)
from .routing_core import (
    ACCEPTED_SOLVE_EFFORTS,
    PUBLIC_EFFORTS,
    extract_text_and_media,
    normalize_acp_effort,
    resolve_effort_override,
    wrap_up_effort,
)
from .solver import DEFAULT_ARTIFACT_ROOT, LIVE_SOLVER_MAX_TOKENS, pack_context_files, solve_batch, solve_task, strip_think
from .tooling import build_tooling_guidance
from .worker_agent import READONLY_PYTHON_TOOL_SPECS, WorkerSandbox, _sbx_run_python, tool_template_signature

DEFAULT_PRESET = "auto"
EFFORTS = list(PUBLIC_EFFORTS)
# 0 = unlimited tool rounds per turn (stops only when model finishes or user cancels).
MAX_TOOL_ROUNDS = int(os.environ.get("GVS5H_ACP_MAX_ROUNDS", "0"))
LARGE_CTX_COMPACT_TOKENS = int(os.environ.get("GVS5H_1M_COMPACT_TOKENS", "750000"))
DIRECT_SOLVE_KICKOFF = os.environ.get("GVS5H_DIRECT_SOLVE_KICKOFF", "1").strip().lower() not in ("0", "false", "no", "off")


def _live_solver_presets() -> set[str]:
    """Derive live-solver-eligible presets dynamically: ONLY solo single-worker presets (never board/swarm/audit!)."""
    cat = get_catalog()
    out: set[str] = set()
    for name, pcfg in list_presets().items():
        if not isinstance(pcfg, dict):
            continue
        # Astra #6 / Opus B4: Never bypass requested multiagent boards, swarms, or auditors into the live solver!
        if pcfg.get("engine") != "single_retry":
            continue
        if pcfg.get("test_board_pool") or pcfg.get("auditor_model") or pcfg.get("auditor_policy"):
            continue
        m = str(pcfg.get("model") or pcfg.get("slot_4090") or "")
        if m and cat.is_live_solver(m) and not cat.is_overnight_only(m):
            out.add(name)
    return out


LIVE_SOLVER_PRESETS = frozenset(_live_solver_presets())
SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
}

PRESET_ORDER: list[tuple[str, str]] = [
    ("auto", "GVS5H · Auto (PS5 smart cluster, swaps + auto-offload)"),
    ("daily", "GVS5H · Daily (Hermes-safe, PC-friendly, zero 4090 swap)"),
    ("gvs5h-overnight", "GVS5H · Overnight (DeepSeek 4090 1M + M5 1M / 3080 256K helpers)"),
    ("gvs5h-relay", "GVS5H · Relay (DeepSeek plans + reviews, Glimmer writes, Mistral tests + audits)"),
]

# Modes that solve with DeepSeek leading on the 4090, and what each one does inside a solve
DEEPSEEK_PRESETS = {
    "gvs5h-overnight": "DeepSeek 4090 1M 2-round xhigh GVS5H + parallel M5 Pro 1M & 3080 256K adversarial test board + sequential DeepSeek white-box audit",
    "gvs5h-relay": "DeepSeek plans and reviews, Muse Glimmer writes and repairs on the same 4090, the 3080 frontier model tests and audits",
}


def _deepseek_model() -> str:
    return get_catalog().model_for_4090_tier("deepseek")


DEEPSEEK_MODEL = _deepseek_model()

_OUT_LOCK = threading.Lock()
_SESSIONS_LOCK = threading.Lock()
_SESSIONS: dict[str, dict[str, Any]] = {}


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _log(*args: Any) -> None:
    print("[gvs5h-acp]", *args, file=sys.stderr, flush=True)


def _state_dir() -> Path:
    raw = os.environ.get("GVS5H_ACP_STATE_DIR", "~/.local/state/gvs5h-local/acp_sessions")
    p = Path(os.path.expanduser(raw))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe_sid(sid: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sid or "")).strip("._")
    return cleaned[:96] or "default"


def _session_path(sid: str) -> Path:
    return _state_dir() / f"{_safe_sid(sid)}.json"


def _send(msg: dict[str, Any]) -> None:
    payload = dict(msg)
    payload["jsonrpc"] = "2.0"
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _OUT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def _notify(sid: str, update: dict[str, Any]) -> None:
    _send({"method": "session/update", "params": {"sessionId": sid, "update": update}})


def preset_options() -> list[tuple[str, str]]:
    """Return the visible T3 Code dropdown modes (Auto + Daily + DeepSeek 4090-only); legacy presets remain valid aliases."""
    if served.discovered(load_config()):
        named = [(name, f"GVS5H · {name}: {p.get('desc') or ''}") for name, p in list_presets().items()]
        return [("auto", "GVS5H · Auto (the gateway picks)"), *named]
    return list(PRESET_ORDER)


def valid_preset_names() -> set[str]:
    """All accepted preset IDs: the visible modes plus every legacy preset in presets.json."""
    if served.discovered(load_config()):
        return {*served.AUTO_NAMES, *list_presets()}
    return {k for k, _ in PRESET_ORDER} | set(list_presets().keys())


def orchestrator_model_for_preset(preset_name: str) -> str:
    """Choose the outer chat orchestrator model dynamically from presets.json + catalog."""
    cat = get_catalog()
    name = (preset_name or DEFAULT_PRESET).strip()
    if name in ("auto", "daily"):
        return cat.default_model_for_node("rtx4090")
    presets = list_presets()
    pcfg = presets.get(name) or {}
    if name in DEEPSEEK_PRESETS or pcfg.get("engine") == "lead_fleet":
        return str(pcfg.get("plan_model") or pcfg.get("model") or cat.model_for_4090_tier("deepseek"))
    # Single-slot preserve_warm 4090 presets (e.g. Nano) use a non-4090 orchestrator to preserve 4090 KV!
    s4 = str(pcfg.get("slot_4090") or pcfg.get("model") or "")
    if s4 and cat.is_node_model(s4, "rtx4090") and cat.is_preserve_warm(s4) and cat.slots_of(s4) == 1:
        tb = pcfg.get("test_board_pool") or []
        for m in tb:
            if isinstance(m, str) and cat.is_node_model(m, "rtx3080"):
                return m
        return cat.default_model_for_node("rtx3080") or cat.default_model_for_node("m5_pro")
    if pcfg.get("model"):
        return str(pcfg["model"])
    if pcfg.get("slot_4090"):
        return str(pcfg["slot_4090"])
    pool = pcfg.get("pool_models") or []
    for item in pool:
        m_id = item if isinstance(item, str) else (str(item.get("model") or "") if isinstance(item, dict) else "")
        if m_id:
            return cat.resolve_id(m_id) if cat.is_node_model(m_id, "m5_pro") else m_id
    return cat.default_model_for_node("rtx4090")


def default_effort_for_preset(preset_name: str) -> str:
    return "medium"


def _solver_state_path(sid: str) -> Path:
    d = _state_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_sid(sid)}.solver.json"


def _load_live_solver_state(sid: str) -> dict[str, Any] | None:
    p = _solver_state_path(sid)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _persist_live_solver_state(sid: str, state: dict[str, Any] | None) -> None:
    p = _solver_state_path(sid)
    if not state:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass
        return
    tmp = p.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    except Exception as e:  # noqa: BLE001
        _log("live solver persist failed:", e)


def _persist_session(s: dict[str, Any]) -> None:
    path = _session_path(s["id"])
    data = {
        "sessionId": s["id"],
        "cwd": s["cwd"],
        "preset": s["preset"],
        "effort": s["effort"],
        "sticky_4090_tier": s.get("sticky_4090_tier"),
        "user_directives": list(s.get("user_directives") or []),
        "inspected_files": list(s.get("inspected_files") or []),
        "created_at": s.get("created_at"),
        "updated_at": time.time(),
        "messages": s.get("messages") or [],
    }
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        _log("persist failed:", e)


def _load_or_create_session(sid: str, cwd: str | None = None) -> dict[str, Any]:
    with _SESSIONS_LOCK:
        existing = _SESSIONS.get(sid)
        if existing is not None:
            if cwd:
                resolved = _normalize_cwd(cwd)
                if resolved:
                    existing["cwd"] = resolved
            return existing

        saved: dict[str, Any] = {}
        p = _session_path(sid)
        if p.exists():
            try:
                saved = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                _log("session load failed:", e)

        valid_presets = valid_preset_names()
        preset = saved.get("preset")
        if preset not in valid_presets:
            preset = DEFAULT_PRESET

        effort = normalize_acp_effort(saved.get("effort"))

        sticky_tier = saved.get("sticky_4090_tier")
        valid_tiers = set(get_catalog().tier_ranks.keys()) or {"home", "swarm", "glimmer", "apex", "deepseek"}
        if sticky_tier not in valid_tiers:
            sticky_tier = None

        effective_cwd = _normalize_cwd(cwd) or _normalize_cwd(saved.get("cwd")) or os.getcwd()
        msgs = saved.get("messages")
        if not isinstance(msgs, list):
            msgs = []
        # Repair any trailing assistant tool_calls left unanswered by a hard interrupt
        while msgs and msgs[-1].get("role") == "assistant" and msgs[-1].get("tool_calls"):
            msgs.pop()

        saved_directives = saved.get("user_directives")
        if not isinstance(saved_directives, list):
            saved_directives = []
        user_directives = [str(d).strip() for d in saved_directives if isinstance(d, str) and d.strip()]
        saved_inspected = saved.get("inspected_files")
        if not isinstance(saved_inspected, list):
            saved_inspected = []
        inspected_files = [str(p).strip() for p in saved_inspected if isinstance(p, str) and p.strip()][:40]

        s: dict[str, Any] = {
            "id": sid,
            "cwd": effective_cwd,
            "preset": preset,
            "effort": effort,
            "sticky_4090_tier": sticky_tier,
            "user_directives": user_directives,
            "inspected_files": inspected_files,
            "created_at": saved.get("created_at") or time.time(),
            "messages": msgs,
            "live_solver": _load_live_solver_state(sid),
            "lock": threading.Lock(),
            "cancel_event": threading.Event(),
            "active_proc": None,
        }
        _SESSIONS[sid] = s
        return s


def _normalize_cwd(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    expanded = os.path.abspath(os.path.expanduser(raw.strip()))
    if os.path.isdir(expanded):
        return expanded
    return None


def config_options(sid: str) -> list[dict[str, Any]]:
    s = _load_or_create_session(sid)
    opts = list(preset_options())
    cur_preset = s["preset"]
    if cur_preset not in dict(opts):
        if cur_preset in valid_preset_names():
            opts.append((cur_preset, f"GVS5H · {cur_preset} (legacy)"))
        elif opts:
            cur_preset = opts[0][0]
            s["preset"] = cur_preset
    cur_effort = s["effort"] or default_effort_for_preset(cur_preset)
    return [
        {
            "id": "model",
            "name": "Preset / Cluster Mode",
            "category": "model",
            "type": "select",
            "currentValue": cur_preset,
            "options": [{"value": v, "name": n} for v, n in opts],
        },
        {
            "id": "reasoning_effort",
            "name": "Reasoning effort",
            "category": "thought_level",
            "type": "select",
            "currentValue": cur_effort,
            "options": [{"value": v, "name": v} for v in EFFORTS],
        },
    ]


# ---------------------------------------------------------------------------
# Tool Definitions & Implementations (scoped to session cwd)
# ---------------------------------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files under the workspace directory (skipping .git, node_modules, .venv, __pycache__). "
                "Use to explore project structure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "Relative subdirectory inside workspace (default '.').",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional filename/path glob pattern (e.g. '*.py' or 'tests/*').",
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": "Maximum number of file paths to return (default 200, max 500).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search for a text or regex pattern across files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal text pattern to search for."},
                    "subdir": {"type": "string", "description": "Optional relative subdirectory (default '.')."},
                    "glob": {"type": "string", "description": "Optional file glob filter (e.g. '*.py')."},
                    "max_matches": {"type": "integer", "description": "Max matching lines to return (default 80)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read bounded lines of a file inside the workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path (or absolute path inside workspace)."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a short shell command in the workspace directory (e.g., pytest, unittest, git status, git diff, "
                "running an existing script, quick binary/file inspection). "
                "Do NOT use run_command to write or debug large inline scripts or edit code files; dispatch script/code "
                "writing through gvs5h_solve or gvs5h_batch so all 4 machines verify it cleanly."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 120, max 600)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cluster_status",
            "description": (
                "Check live health and available models across all 4 local machines "
                "(RTX 4090 Basalt, Apple M5 Pro Splash, RTX 3080 Strata qwen4-3080, PS5 jev-decision) "
                "plus all GVS5H presets."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ps5lm_watch",
            "description": (
                "Control the PS5LM watcher on the Deck server, which auto-restarts PS5LM (the PS5 jev-decision model) "
                "when it dies. Use action 'pause' with hours when the user is about to game on the PS5 (the watcher "
                "would otherwise kill the game and relaunch PS5LM), 'resume' when they are done, 'status' to check."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["pause", "resume", "status"]},
                    "hours": {"type": "number", "description": "Pause length in hours (default 3, max 24). Only for pause."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "triage_task",
            "description": "Call PS5 jev-decision (/v1/decision) to classify task difficulty and recommended routing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Concise description of the engineering task."},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "swarm_explore",
            "description": (
                "Launch 2 to 4 tool-equipped parallel research/analysis sub-agents simultaneously across "
                "Apple M5 Pro (1x qwen4-m5-pro) + RTX 3080 (1x qwen4-3080 1M) without contending with the 4090. "
                "Each sub-agent can run list_files, search_text, read_file, and shell inspection commands "
                "(gh api, grep, xxd, strings, python3 -c, etc.) for up to 8 rounds and returns verified findings. "
                "Use this whenever you have 2+ files, GitHub paths, binary regions, or hypotheses to investigate in parallel."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "Short task/hypothesis label."},
                                "prompt": {"type": "string", "description": "Focused research or analysis task for this sub-agent."},
                                "context_files": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Optional relative file paths ('path' or 'path:start-end') to pre-pack.",
                                },
                            },
                            "required": ["id", "prompt"],
                        },
                        "description": "Up to 6 independent research tasks to execute simultaneously on M5 Pro + 3080.",
                    },
                    "effort": {
                        "type": "string",
                        "enum": EFFORTS,
                        "description": "Reasoning effort for explorer workers (defaults to session reasoning effort or 'medium').",
                    },
                    "max_rounds": {
                        "type": "integer",
                        "description": "Max tool rounds per sub-agent (default 6, max 12).",
                    },
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gvs5h_solve",
            "description": (
                "Dispatch a focused code edit, bug fix, or implementation through the local GVS5H fresh-context "
                "solver with automatic verify_cmd retries. Uses the session's active mode (auto or daily) by default — "
                "omit preset in auto mode so PS5 selects the best preset automatically. "
                "Mistral 5 Nano (mistral5-nano, 95B) runs at 512K fast / auto-1M context and is the strongest model at ALL context "
                "lengths: gvs5h-nano-board (strongest long-context 1M Mistral 5 Nano + M5 Pro 1M + 3080 256K peer board), "
                "nano-solo (Mistral 5 Nano solo), gvs5h-nano-swarm32k (<=120K chars 5-peer swarm), gvs5h-nano-audit "
                "(sequential white-box audit). Muse Glimmer 1.5 30B (muse-glimmer-1.5, 8x 512K / auto-1M, vision+video, DFlash-2) "
                "is the fast mid-tier dense solver (glimmer-solo, gvs5h-glimmer-board, cascade-glimmer-8, cascade-glimmer-22). "
                "Do NOT downgrade to 35B presets (gvs5h-qwen4-256k-board, apex-multi) when "
                "you want the strongest or long-context solver; 35B presets are only for zero-swap daily/fallback use "
                "(gvs5h-daily, gvs5h-offload, gvs5h-offload-nano, nano-3080-solo, mbp-1m, 3080-only)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Clear, self-contained specification of what to implement or fix."},
                    "output_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Relative file paths to write/update.",
                    },
                    "context_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Relative file paths (or 'path:start-end') to include as context.",
                    },
                    "verify_cmd": {
                        "type": "string",
                        "description": "Shell command in workdir that exits 0 only when the change is verified.",
                    },
                    "preset": {
                        "type": "string",
                        "description": "Optional preset override (defaults to current session preset).",
                    },
                    "max_iters": {"type": "integer", "description": "Max solver rounds (default 5)."},
                    "timeout_s": {"type": "integer", "description": "Verify command timeout seconds (default 120)."},
                    "apply_on_pass_only": {
                        "type": "boolean",
                        "description": "Restore original files if verification fails (default true).",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional subdir/path inside workspace (defaults to session cwd).",
                    },
                    "reasoning_effort": {
                        "type": "string",
                        "enum": list(ACCEPTED_SOLVE_EFFORTS),
                        "description": "Optional reasoning effort override (defaults to session effort, or preset-native when unset).",
                    },
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gvs5h_batch",
            "description": (
                "Run multiple independent tasks in parallel across the local GPU pool (preset='auto' picks "
                "31-arm cascade-fast-22 / cascade-32, 27-arm cascade-28-32k, or 7-arm cascade-8 with auto-offload; "
                "preset='daily' caps at 1 of 2 4090 home slots + M5 Pro + 1x 3080 1M with zero swap). "
                "Ensure output_files do not overlap across parallel tasks."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "task": {"type": "string"},
                                "output_files": {"type": "array", "items": {"type": "string"}},
                                "context_files": {"type": "array", "items": {"type": "string"}},
                                "verify_cmd": {"type": "string"},
                                "max_iters": {"type": "integer"},
                                "workdir": {"type": "string"},
                                "reasoning_effort": {
                                    "type": "string",
                                    "enum": list(ACCEPTED_SOLVE_EFFORTS),
                                    "description": "Optional per-item reasoning effort override.",
                                },
                            },
                            "required": ["id", "task"],
                        },
                        "description": "List of independent task objects.",
                    },
                    "preset": {
                        "type": "string",
                        "description": "Optional preset override (defaults to session preset; e.g. 'cascade-fast-22', 'cascade-28-32k', or 'cascade-8').",
                    },
                    "max_parallel": {"type": "integer", "description": "Optional concurrency cap."},
                    "max_iters": {"type": "integer", "description": "Default max rounds per task (default 5)."},
                    "timeout_s": {"type": "integer", "description": "Verify timeout per task (default 120)."},
                    "apply_on_pass_only": {"type": "boolean", "description": "Restore originals on fail (default true)."},
                    "checkpoint_file": {"type": "string", "description": "Optional JSONL checkpoint file path."},
                    "reasoning_effort": {
                        "type": "string",
                        "enum": list(ACCEPTED_SOLVE_EFFORTS),
                        "description": "Optional reasoning effort override for batch items without a per-item reasoning_effort.",
                    },
                },
                "required": ["tasks"],
            },
        },
    },
]

TOOL_KINDS: dict[str, str] = {
    "list_files": "read",
    "search_text": "search",
    "read_file": "read",
    "run_command": "execute",
    "cluster_status": "read",
    "triage_task": "think",
    "ps5lm_watch": "other",
    "swarm_explore": "think",
    "gvs5h_solve": "edit",
    "gvs5h_batch": "edit",
}


EXPLORE_TOOL_NAMES = {"list_files", "search_text", "read_file", "run_command"}
EXPLORE_TOOL_SPECS: list[dict[str, Any]] = [
    spec for spec in TOOL_SPECS if spec.get("function", {}).get("name") in EXPLORE_TOOL_NAMES
]
DS_ONLY_EXCLUDED_TOOLS = {"swarm_explore", "triage_task", "ps5lm_watch"}


def _tool_specs_for_preset(preset: str | None) -> list[dict[str, Any]]:
    del preset
    return served.tool_specs(TOOL_SPECS) if served.discovered(load_config()) else TOOL_SPECS


def _allowed_tmp_roots() -> list[str]:
    roots = {os.path.realpath("/tmp"), os.path.realpath(tempfile.gettempdir())}
    return [r for r in roots if r]


def _is_under(path_resolved: str, root_resolved: str) -> bool:
    try:
        return os.path.commonpath([root_resolved, path_resolved]) == root_resolved
    except ValueError:
        return False


def _resolve_in_cwd(cwd: str, path_str: str | None) -> Path:
    root = os.path.realpath(cwd)
    raw = (path_str or ".").strip()
    if not raw or raw == ".":
        return Path(root)
    candidate = Path(os.path.expanduser(raw))
    if not candidate.is_absolute():
        candidate = Path(root) / candidate
    resolved = os.path.realpath(str(candidate))
    if not _is_under(resolved, root):
        raise ValueError(f"Path escapes workspace cwd: {path_str}")
    return Path(resolved)


def _resolve_solve_workdir(cwd: str, path_str: str | None, *, create_if_tmp: bool = True) -> Path:
    """Allow workspace cwd OR /tmp scratch subdirs for gvs5h_solve / gvs5h_batch."""
    root = os.path.realpath(cwd)
    raw = (path_str or ".").strip()
    if not raw or raw == ".":
        return Path(root)
    candidate = Path(os.path.expanduser(raw))
    if not candidate.is_absolute():
        candidate = Path(root) / candidate
    resolved = os.path.realpath(str(candidate))
    if _is_under(resolved, root):
        return Path(resolved)
    for tmp_root in _allowed_tmp_roots():
        if _is_under(resolved, tmp_root):
            p = Path(resolved)
            if create_if_tmp:
                p.mkdir(parents=True, exist_ok=True)
            return p
    raise ValueError(f"Path escapes workspace cwd (only workspace or /tmp allowed): {path_str}")


def _normalize_solve_paths(
    cwd: str,
    raw_workdir: str | None,
    output_files: list[str] | None,
) -> tuple[str, list[str] | None]:
    """Resolve workdir (allowing /tmp) and auto-rebase absolute /tmp output_files cleanly."""
    if not raw_workdir and output_files:
        abs_tmp_paths: list[Path] = []
        for f in output_files:
            p = Path(os.path.expanduser(str(f)))
            if p.is_absolute():
                res = os.path.realpath(str(p))
                if any(_is_under(res, tr) for tr in _allowed_tmp_roots()):
                    abs_tmp_paths.append(Path(res))
        if abs_tmp_paths and len(abs_tmp_paths) == len(output_files):
            common = Path(os.path.commonpath([str(p.parent) for p in abs_tmp_paths]))
            common.mkdir(parents=True, exist_ok=True)
            rel_outputs = [os.path.relpath(str(p), str(common)).replace(os.sep, "/") for p in abs_tmp_paths]
            return str(common), rel_outputs

    workdir = str(_resolve_solve_workdir(cwd, raw_workdir or "."))
    if not output_files:
        return workdir, output_files
    norm_outs: list[str] = []
    for f in output_files:
        s = str(f).strip()
        p = Path(os.path.expanduser(s))
        if p.is_absolute():
            res = os.path.realpath(str(p))
            if _is_under(res, workdir):
                norm_outs.append(os.path.relpath(res, workdir).replace(os.sep, "/"))
                continue
        norm_outs.append(s)
    return workdir, norm_outs


def _tool_list_files(cwd: str, args: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_in_cwd(cwd, args.get("subdir") or ".")
    if not target.exists():
        return {"error": f"Directory not found: {args.get('subdir') or '.'}"}
    pattern = (args.get("glob") or "").strip() or None
    limit = max(1, min(500, int(args.get("max_entries") or 200)))
    root = os.path.realpath(cwd)
    results: list[str] = []
    truncated = False

    if target.is_file():
        return {"files": [os.path.relpath(str(target), root)], "truncated": False}

    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if pattern and not (fnmatch.fnmatch(fn, pattern) or fnmatch.fnmatch(rel, pattern)):
                continue
            results.append(rel)
            if len(results) >= limit:
                truncated = True
                break
        if truncated:
            break

    return {"cwd": cwd, "count": len(results), "truncated": truncated, "files": results}


def _tool_search_text(cwd: str, args: dict[str, Any]) -> dict[str, Any]:
    pattern = str(args.get("pattern") or "").strip()
    if not pattern:
        return {"error": "pattern is required"}
    target = _resolve_in_cwd(cwd, args.get("subdir") or ".")
    if not target.exists():
        return {"error": f"Path not found: {args.get('subdir') or '.'}"}
    glob_filter = (args.get("glob") or "").strip() or None
    max_matches = max(1, min(200, int(args.get("max_matches") or 80)))
    root = os.path.realpath(cwd)

    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "--line-number", "--no-heading", "--color", "never", "--max-count", str(max_matches)]
        for skip in sorted(SKIP_DIRS):
            cmd.extend(["--glob", f"!{skip}/**"])
        if glob_filter:
            cmd.extend(["--glob", glob_filter])
        cmd.extend([pattern, str(target)])
        try:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            cleaned: list[str] = []
            for ln in lines[:max_matches]:
                if ln.startswith(root + os.sep):
                    ln = ln[len(root) + 1 :]
                cleaned.append(ln[:300])
            return {
                "engine": "rg",
                "pattern": pattern,
                "count": len(cleaned),
                "truncated": len(lines) > max_matches,
                "matches": cleaned,
            }
        except Exception:
            pass

    # Pure-Python fallback
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))

    matches: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if glob_filter and not (fnmatch.fnmatch(fn, glob_filter) or fnmatch.fnmatch(rel, glob_filter)):
                continue
            try:
                if os.path.getsize(full) > 2_000_000:
                    continue
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    for lineno, line in enumerate(f, 1):
                        if rx.search(line):
                            matches.append(f"{rel}:{lineno}:{line.rstrip()[:240]}")
                            if len(matches) >= max_matches:
                                truncated = True
                                break
            except Exception:
                continue
            if truncated:
                break
        if truncated:
            break

    return {
        "engine": "python",
        "pattern": pattern,
        "count": len(matches),
        "truncated": truncated,
        "matches": matches,
    }


def _resolve_readable_path(cwd: str, path_str: str) -> Path:
    """Allow reading files inside workspace cwd, explicit /tmp scratch, or GVS5H artifact runs (blocks .. & /etc)."""
    raw = path_str.strip()
    root = os.path.realpath(cwd)
    candidate = Path(os.path.expanduser(raw))
    if not candidate.is_absolute():
        candidate = Path(root) / candidate
    resolved = os.path.realpath(str(candidate))
    if _is_under(resolved, root):
        return Path(resolved)
    if candidate.is_absolute() and ".." not in candidate.parts:
        art_root = os.path.realpath(str(DEFAULT_ARTIFACT_ROOT))
        for allowed_root in (os.path.realpath("/tmp"), "/tmp", "/private/tmp", art_root):
            if _is_under(resolved, allowed_root):
                return Path(resolved)
    raise ValueError(f"Path escapes workspace cwd: {path_str}")


def _tool_read_file(cwd: str, args: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return {"error": "path is required"}
    target = _resolve_readable_path(cwd, raw_path)
    if not target.exists() or not target.is_file():
        return {"error": f"File not found: {raw_path}"}
    start_line = max(1, int(args.get("start_line") or 1))
    end_line = max(start_line, int(args.get("end_line") or (start_line + 249)))
    if end_line - start_line > 500:
        end_line = start_line + 500

    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    slice_lines = lines[start_line - 1 : end_line]
    numbered = [f"{i}: {ln}" for i, ln in enumerate(slice_lines, start=start_line)]
    body = "\n".join(numbered)
    if len(body) > 16000:
        body = body[:16000] + "\n...[truncated]"
    root = os.path.realpath(cwd)
    rel = (
        os.path.relpath(str(target), root).replace(os.sep, "/")
        if _is_under(str(target), root)
        else str(target)
    )
    return {
        "path": rel,
        "total_lines": total,
        "start_line": start_line,
        "end_line": min(end_line, total),
        "content": body,
    }


_INLINE_SCRIPT_RE = re.compile(
    r"(<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?|python3?\s+-c\b|node\s+-e\b|cat\s+>\s*\S+\.(?:py|rs|ts|tsx|js|jsx|c|h|cpp|go|sh)\b)",
    re.IGNORECASE,
)


def _tool_run_command(s: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return {"error": "command is required"}
    if len(cmd) > 900 and _INLINE_SCRIPT_RE.search(cmd):
        return {
            "error": (
                "Blocked large inline script/file write in run_command (>900 chars). "
                "Dispatch script or code creation through `gvs5h_solve` (with `output_files` and `verify_cmd`) "
                "or `gvs5h_batch` so the full 4-machine cluster (PS5 + M5 Pro + 3080 + 4090) builds and verifies it cleanly, "
                "then execute the resulting script with a short `run_command`."
            )
        }
    timeout_s = max(5, min(600, int(args.get("timeout_s") or 120)))
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.monotonic()

    popen_kwargs: dict[str, Any] = {
        "cwd": s["cwd"],
        "shell": True,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)
    s["active_proc"] = proc
    cancel_ev: threading.Event = s["cancel_event"]
    stdout_buf: list[str] = []
    stderr_buf: list[str] = []

    def _reader(pipe: Any, dst: list[str]) -> None:
        try:
            dst.append(pipe.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_reader, args=(proc.stdout, stdout_buf), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, stderr_buf), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    cancelled = False
    try:
        while proc.poll() is None:
            if cancel_ev.is_set():
                cancelled = True
                break
            if time.monotonic() - t0 > timeout_s:
                timed_out = True
                break
            time.sleep(0.1)
    finally:
        kill_process_tree(proc, pgid=proc.pid, grace_s=0.4 if (cancelled or timed_out) else 0.0)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc, pgid=proc.pid, grace_s=0.0)
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        s["active_proc"] = None
        t_out.join(timeout=2)
        t_err.join(timeout=2)

    elapsed = round(time.monotonic() - t0, 3)
    combined = "".join(stdout_buf)
    err_text = "".join(stderr_buf)
    if err_text:
        if combined and not combined.endswith("\n"):
            combined += "\n"
        combined += err_text

    if len(combined) > 12000:
        combined = combined[:4000] + f"\n\n...[{len(combined) - 10000} chars omitted]...\n\n" + combined[-6000:]

    return {
        "command": cmd,
        "returncode": proc.returncode if proc.returncode is not None else -1,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "elapsed_s": elapsed,
        "output": combined.strip(),
    }


def _poll_cluster_availability() -> dict[str, Any]:
    from . import gateway as _gw

    if served.discovered(cfg := load_config()):
        return served.cluster(cfg)
    mac_ok, mac_info = check_mac_resources()
    if _gw.direct_splash_forced():
        _gw._HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 30.0
        return parse_cluster_availability(None, mac_ok, mac_info, gateway_offline=True)
    mon = fetch_monitor_state(timeout=3)
    if mon is not None:
        _gw._HOME_GATEWAY_OFFLINE_UNTIL = 0.0
        return parse_cluster_availability(mon, mac_ok, mac_info)
    if mac_ok and (mac_info.get("splash_ready") or _gw._local_splash_reachable()):
        gw = check_gateway_health(timeout=2)
        if not gw.get("healthy"):
            _gw._HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 15.0
            return parse_cluster_availability(None, mac_ok, mac_info, gateway_offline=True)
    return parse_cluster_availability(mon, mac_ok, mac_info)


def _tool_cluster_status(s: dict[str, Any]) -> dict[str, Any]:
    gw = check_gateway_health()
    cluster = _poll_cluster_availability()
    mac_info = cluster["m5_pro"]
    models = gw.get("models") or []
    presets = list_presets()
    cat = get_catalog()

    machines = {
        name: {"models": [m for m in models if cat.is_node_model(m, name)], **node}
        for name, node in cluster.items() if node.get("served")
    } if served.discovered(load_config()) else {
        "rtx_4090_basalt": {
            "models": [m for m in models if cat.is_node_model(m, "rtx4090")],
            "tier_4090": (gw.get("health") or {}).get("tier_4090") if isinstance(gw.get("health"), dict) else None,
            **cluster["rtx4090"],
        },
        "apple_m5_pro_splash": {
            "models": [m for m in models if cat.is_node_model(m, "m5_pro")],
            "mac_ok": bool(mac_info.get("available")),
            **mac_info,
        },
        "rtx_3080_strata": {
            "models": [m for m in models if cat.is_node_model(m, "rtx3080")],
            **cluster["rtx3080"],
        },
        "ps5_ps5lm": {
            "models": [m for m in models if cat.is_node_model(m, "ps5")],
            **cluster["ps5"],
        },
    }
    active_model = (s.get("_turn_route") or {}).get("orchestrator_model") or orchestrator_model_for_preset(s["preset"])
    return {
        "active_session": {
            "session_id": s["id"],
            "cwd": s["cwd"],
            "preset": s["preset"],
            "sticky_4090_tier": s.get("sticky_4090_tier"),
            "orchestrator_model": active_model,
            "reasoning_effort": s["effort"] or default_effort_for_preset(s["preset"]),
        },
        "gateway_healthy": gw.get("healthy", False),
        "gateway_base": gw.get("gateway_base"),
        "machines": machines,
        "presets": {k: {"desc": v.get("desc"), "engine": v.get("engine"), "max_parallel": v.get("max_parallel")} for k, v in presets.items()},
    }


# The PS5LM watcher runs on the control plane (control-plane/ps5lm-watch). Run it directly when this bridge
# is on that box, otherwise over ssh.
PS5LM_WATCH_CMD = os.environ.get("GVS5H_PS5LM_WATCH_CMD", "/home/user/.local/bin/ps5lm-watch")
PS5LM_WATCH_SSH = os.environ.get("GVS5H_PS5LM_WATCH_SSH", "user@control-plane")


def _tool_ps5lm_watch(args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action") or "status").strip().lower()
    if action not in ("pause", "resume", "status"):
        return {"error": "action must be pause, resume or status"}
    argv = [action]
    if action == "pause":
        try:
            hours = float(args.get("hours") or 3)
        except (TypeError, ValueError):
            return {"error": "hours must be a number"}
        if not 0 < hours <= 24:
            return {"error": "hours must be between 0 and 24"}
        argv.append(f"{hours:g}")
    local_cmd = os.path.expanduser(PS5LM_WATCH_CMD)
    if os.path.exists(local_cmd):
        cmd = [local_cmd, *argv]
    else:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PS5LM_WATCH_SSH, PS5LM_WATCH_CMD, *argv]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": f"could not reach the watcher: {e}"}
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout or "watcher command failed").strip()[-400:]}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"output": proc.stdout.strip()[-400:]}


def _tool_triage_task(args: dict[str, Any]) -> dict[str, Any]:
    task = str(args.get("task") or "").strip()
    if not task:
        return {"error": "task is required"}
    schema = {
        "type": "object",
        "properties": {
            "tier": {"type": "string", "enum": ["fast_single", "multiagent_standard"]},
            "reason": {
                "type": "string",
                "enum": [
                    "simple_single_pass",
                    "multi_file_or_planning",
                    "tricky_logic_or_debug",
                    "iterative_verification",
                ],
            },
        },
        "required": ["tier", "reason"],
    }
    instructions = (
        "Classify this engineering task by difficulty. "
        "Choose tier='fast_single' if a single clean pass is likely to succeed. "
        "Choose tier='multiagent_standard' if it needs multi-step planning, tricky logic, or iterative verification. "
        "Pick the matching reason enum."
    )
    meta: dict[str, Any] = {}
    out = gateway_decision(instructions, [task[:6000]], schema, model="jev-decision", meta=meta)
    tier = "multiagent_standard"
    reason = ""
    if isinstance(out, dict):
        if isinstance(out.get("tier"), str):
            tier = out["tier"]
            reason = str(out.get("reason") or "")
        else:
            for key in ("decisions", "results", "rows", "outputs"):
                arr = out.get(key)
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    first = arr[0]
                    fields = first.get("fields") or {}
                    tf = fields.get("tier")
                    rf = fields.get("reason")
                    val = (
                        first.get("tier")
                        or (first.get("output") or {}).get("tier")
                        or (first.get("decision") or {}).get("tier")
                        or (tf.get("value") if isinstance(tf, dict) else tf)
                    )
                    if isinstance(val, str):
                        tier = val
                    rval = first.get("reason") or (rf.get("value") if isinstance(rf, dict) else rf)
                    if isinstance(rval, str):
                        reason = rval
                    break
    return {
        "model": "jev-decision",
        "tier": tier,
        "reason": reason,
        "elapsed_s": meta.get("elapsed_s"),
        "raw": out,
    }


def _make_progress_emitter(sid: str, tcid: str, label: str) -> Any:
    lines: list[str] = []
    lock = threading.Lock()

    def _emit(line: str) -> None:
        clean = str(line or "").strip()
        if not clean:
            return
        with lock:
            lines.append(clean)
            tail = "\n".join(lines[-25:])
        _notify(
            sid,
            {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": f"[{label}] {clean}\n"},
            },
        )
        _notify(
            sid,
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": tcid,
                "status": "in_progress",
                "content": [{"type": "content", "content": {"type": "text", "text": tail}}],
            },
        )

    return _emit


_AUTO_APEX_UPGRADE: dict[str, str] = {
    "gvs5h-qwen4-256k-board": "gvs5h-nano-board",
    "apex-multi": "nano-solo",
    "home-race": "nano-solo",
}
_EXPLICIT_QWEN35B_RE = re.compile(
    r"\b(?:qwen\s*4|qwen4[- ]35b|35b|gvs5h[- ]qwen4|apex[- ]multi|home[- ]race)\b",
    re.IGNORECASE,
)


def _guard_sticky_apex_preset(s: dict[str, Any], preset: str) -> str:
    """In auto mode when already sticky on Mistral 5 Nano 95B 1M, prevent unasked 35B downgrades."""
    if (
        s.get("preset") == "auto"
        and s.get("sticky_4090_tier") == "apex"
        and preset in _AUTO_APEX_UPGRADE
        and not _EXPLICIT_QWEN35B_RE.search(str(s.get("_last_user_text") or ""))
    ):
        return _AUTO_APEX_UPGRADE[preset]
    return preset


_RUNTIME_INFO_RE = re.compile(r"<runtime_info>.*?</runtime_info>\s*", re.DOTALL)
_WORKSPACE_FOLDERS_RE = re.compile(r"<workspace_folders>.*?</workspace_folders>\s*", re.DOTALL)
_USER_REQ_TAG_RE = re.compile(r"</?user_request>\s*")
_USER_CONSTRAINT_RE = re.compile(
    r"\b(?:do\s+not|don['’]t|never|must\s+not|cannot|can['’]t|not\s+want|avoid|without|instead\s+of|"
    r"no\s+custom|stock\s+only|only\s+use|stop\s+(?:using|mentioning|proposing)|off[- ]limits|forbid|reject)\b",
    re.IGNORECASE,
)


def _extract_clean_user_text(msg: dict[str, Any]) -> str:
    """Extract clean human prompt text from a user message, skipping internal harness nudges and T3 boilerplate."""
    if msg.get("role") != "user" or msg.get("_internal"):
        return ""
    raw = msg.get("content")
    if isinstance(raw, list):
        raw = "\n".join(str(b.get("text") or "") for b in raw if isinstance(b, dict) and b.get("type") == "text")
    text = str(raw or "")
    text = _T3_INSTR_RE.sub("", text)
    text = _RUNTIME_INFO_RE.sub("", text)
    text = _WORKSPACE_FOLDERS_RE.sub("", text)
    text = _USER_REQ_TAG_RE.sub("", text).strip()
    if not text or text.startswith("Continue autonomously:"):
        return ""
    if len(text) > 1200:
        text = text[:900].rstrip() + " ... " + text[-250:].lstrip()
    return text


def _record_user_directive(s: dict[str, Any], text: str) -> None:
    """Append a cleaned human directive to the session's persistent verbatim directive list."""
    clean = (text or "").strip()
    if not clean:
        return
    if len(clean) > 1200:
        clean = clean[:900].rstrip() + " ... " + clean[-250:].lstrip()
    directives: list[str] = list(s.get("user_directives") or [])
    if directives and directives[-1] == clean:
        return
    if clean in directives:
        directives.remove(clean)
    directives.append(clean)
    # Keep newest directives within a compact 5000-char budget so repeated compactions never drop corrections.
    while len(directives) > 15 or (len(directives) > 1 and sum(len(d) for d in directives) > 5000):
        directives.pop(0)
    s["user_directives"] = directives


def _session_constraint_block(s: dict[str, Any], task_text: str) -> str:
    """Collect explicit user constraints/rejections from session directives to forward into fresh-context solvers."""
    directives = list(s.get("user_directives") or [])
    if not directives:
        for m in s.get("messages") or []:
            c = _extract_clean_user_text(m)
            if c and c not in directives:
                directives.append(c)
    matched: list[str] = []
    low_task = (task_text or "").lower()
    for d in directives:
        if _USER_CONSTRAINT_RE.search(d) and d.lower() not in low_task:
            matched.append(d)
    if not matched:
        return ""
    lines: list[str] = []
    used = 0
    for d in reversed(matched):
        item = f"- {d}"
        if used + len(item) > 1400 and lines:
            break
        lines.append(item)
        used += len(item)
    lines.reverse()
    return (
        "\n\nHard user constraints from this session (MUST OBEY — override any repo docs, reports, or files on disk):\n"
        + "\n".join(lines)
    )


def _tool_gvs5h_solve(sid: str, s: dict[str, Any], tcid: str, args: dict[str, Any]) -> dict[str, Any]:
    task = str(args.get("task") or "").strip()
    if not task:
        return {"error": "task is required"}
    constraint_block = _session_constraint_block(s, task)
    if constraint_block:
        task = task + constraint_block
    req_solve_preset = str(args.get("preset") or "").strip()
    if s.get("preset") in DEEPSEEK_PRESETS:
        tr_cl = (s.get("_turn_route") or {}).get("cluster") or {}
        has_4090_now = bool((tr_cl.get("rtx4090") or {}).get("available", True))
        preset = s["preset"] if has_4090_now else "gvs5h-offload-nano"
    else:
        preset = _guard_sticky_apex_preset(s, req_solve_preset or s["preset"])
    output_files = args.get("output_files")
    if isinstance(output_files, str):
        output_files = [output_files]
    workdir, output_files = _normalize_solve_paths(s["cwd"], args.get("workdir"), output_files)
    context_files = args.get("context_files")
    if isinstance(context_files, str):
        context_files = [context_files]
    verify_cmd = args.get("verify_cmd")
    max_iters = max(1, min(10, int(args.get("max_iters") or 5)))
    timeout_s = max(10, min(600, int(args.get("timeout_s") or 120)))
    apply_on_pass_only = bool(args.get("apply_on_pass_only", True))

    on_progress = _make_progress_emitter(sid, tcid, f"gvs5h_solve:{preset}")
    turn_route = s.get("_turn_route") or {}
    turn_cluster = turn_route.get("cluster")
    turn_domain = turn_route.get("tooling_domain")
    explicit_tool_mode = str(args.get("tool_mode") or "").strip().lower() or None
    live_presets = _live_solver_presets()
    use_live_solver = preset in live_presets
    live_in: dict[str, Any] | None = None
    if use_live_solver:
        cur_live = s.get("live_solver")
        if isinstance(cur_live, dict) and cur_live.get("workdir") == workdir:
            if int(cur_live.get("est_tokens") or 0) >= LIVE_SOLVER_MAX_TOKENS:
                s["live_solver"] = None
                _persist_live_solver_state(sid, None)
                live_in = {}
            else:
                live_in = cur_live
        else:
            live_in = {}
    solve_kwargs: dict[str, Any] = {
        "task": task,
        "workdir": workdir,
        "preset": preset,
        "output_files": output_files,
        "context_files": context_files,
        "verify_cmd": verify_cmd,
        "max_iters": max_iters,
        "timeout_s": timeout_s,
        "apply_on_pass_only": apply_on_pass_only,
        "on_progress": on_progress,
        "sticky_4090_tier": s.get("sticky_4090_tier"),
        "cluster_override": turn_cluster,
        "cancel_event": s.get("cancel_event"),
        "tooling_domain": turn_domain if (preset not in ("auto", "daily") and turn_domain and turn_domain != "none") else None,
        "tool_mode": explicit_tool_mode,
        "reasoning_effort": resolve_effort_override(args.get("reasoning_effort"), s.get("effort")),
    }
    if live_in is not None:
        solve_kwargs["live_solver_state"] = live_in
    res = solve_task(**solve_kwargs)
    if isinstance(res.get("live_solver_state"), dict):
        s["live_solver"] = res["live_solver_state"]
        _persist_live_solver_state(sid, s["live_solver"])
    ver = res.get("verify") or {}
    # If gvs5h_solve escalated the 4090 (e.g. to frontier 95B gvs5h-nano-swarm32k) in Auto mode, keep session sticky on apex
    # and hand the outer orchestrator to a 3080 arm so Basalt 4090 stays warm for the live 750K Mistral solver.
    if s.get("preset") == "auto":
        used_4090 = tier_for_4090_model(res.get("slot_4090"))
        rank = dict(get_catalog().tier_ranks) or {"home": 1, "swarm": 2, "glimmer": 3, "apex": 4, "deepseek": 5}
        cur_tier = s.get("sticky_4090_tier")
        if used_4090 and rank.get(used_4090, 0) > rank.get(cur_tier or "", 0):
            s["sticky_4090_tier"] = used_4090
            if isinstance(s.get("_turn_route"), dict):
                if used_4090 == "apex":
                    next_orch = pick_3080_orchestrator_model(
                        turn_cluster,
                        str(res.get("preset") or ""),
                    )
                else:
                    next_orch = model_for_4090_tier(used_4090)
                s["_turn_route"]["orchestrator_model"] = next_orch
                s["_turn_route"]["sticky_4090_tier"] = used_4090
    return {
        "task_id": res.get("task_id"),
        "passed": res.get("passed"),
        "preset": res.get("preset"),
        "primary_model": res.get("primary_model"),
        "gate_tier": res.get("gate_tier"),
        "elapsed_s": res.get("elapsed_s"),
        "calls": res.get("calls"),
        "files_written": res.get("files_written"),
        "verify": {
            "ran": ver.get("ran"),
            "passed": ver.get("passed"),
            "returncode": ver.get("returncode"),
            "output": (ver.get("output") or "")[-2000:],
        },
        "notes_tail": (res.get("notes_tail") or "")[-1200:],
        "final_text": (res.get("final_text") or "")[-2000:],
        "artifact_dir": res.get("artifact_dir"),
    }


def _tool_gvs5h_batch(sid: str, s: dict[str, Any], tcid: str, args: dict[str, Any]) -> dict[str, Any]:
    tasks = args.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return {"error": "tasks must be a non-empty array"}
    req_solve_preset = str(args.get("preset") or "").strip()
    # Gemini A8 / Opus B13: Never force single-slot DEEPSEEK_PRESETS onto batches; respect explicit batch preset or auto!
    if req_solve_preset:
        preset = _guard_sticky_apex_preset(s, req_solve_preset)
    elif s.get("preset") in DEEPSEEK_PRESETS:
        preset = "auto"
    else:
        preset = _guard_sticky_apex_preset(s, s["preset"])
    default_workdir = str(_resolve_solve_workdir(s["cwd"], args.get("default_workdir") or "."))
    max_parallel = int(args["max_parallel"]) if args.get("max_parallel") is not None else None
    max_iters = max(1, min(10, int(args.get("max_iters") or 5)))
    timeout_s = max(10, min(600, int(args.get("timeout_s") or 120)))
    apply_on_pass_only = bool(args.get("apply_on_pass_only", True))
    checkpoint_file = args.get("checkpoint_file")

    # Ensure every task workdir stays within session cwd or /tmp scratch
    safe_tasks: list[dict[str, Any]] = []
    for item in tasks:
        t = dict(item)
        if t.get("task"):
            cb = _session_constraint_block(s, str(t["task"]))
            if cb:
                t["task"] = str(t["task"]) + cb
        if t.get("workdir") or t.get("output_files"):
            outs = t.get("output_files")
            if isinstance(outs, str):
                outs = [outs]
            tw, norm_outs = _normalize_solve_paths(s["cwd"], t.get("workdir"), outs)
            if t.get("workdir") or tw != os.path.realpath(s["cwd"]):
                t["workdir"] = tw
            if norm_outs is not None:
                t["output_files"] = norm_outs
        safe_tasks.append(t)

    on_progress = _make_progress_emitter(sid, tcid, f"gvs5h_batch:{preset}")
    turn_cluster = (s.get("_turn_route") or {}).get("cluster")
    res = solve_batch(
        tasks=safe_tasks,
        preset=preset,
        default_workdir=default_workdir,
        max_parallel=max_parallel,
        max_iters=max_iters,
        timeout_s=timeout_s,
        apply_on_pass_only=apply_on_pass_only,
        checkpoint_file=checkpoint_file,
        on_progress=on_progress,
        cluster_override=turn_cluster,
        cancel_event=s.get("cancel_event"),
        reasoning_effort=resolve_effort_override(args.get("reasoning_effort"), s.get("effort")),
    )
    compact_items = []
    for r in res.get("results") or []:
        compact_items.append(
            {
                "task_id": r.get("task_id"),
                "passed": r.get("passed"),
                "primary_model": r.get("primary_model"),
                "gate_tier": r.get("gate_tier"),
                "elapsed_s": r.get("elapsed_s"),
                "calls": r.get("calls"),
                "files_written": r.get("files_written"),
                "verify_rc": (r.get("verify") or {}).get("returncode"),
                "verify_tail": ((r.get("verify") or {}).get("output") or "")[-400:],
                "artifact_dir": r.get("artifact_dir"),
            }
        )
    res["results"] = compact_items
    return res


def _tool_swarm_explore(sid: str, s: dict[str, Any], tcid: str, args: dict[str, Any]) -> dict[str, Any]:
    raw_tasks = args.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return {"error": "tasks must be a non-empty array of {id, prompt, context_files?}"}
    tasks = raw_tasks[:6]
    effort = normalize_acp_effort(args.get("effort")) or normalize_acp_effort(s.get("effort")) or "medium"
    max_rounds = max(1, min(12, int(args.get("max_rounds") or 6)))

    cluster = (s.get("_turn_route") or {}).get("cluster") or _poll_cluster_availability()
    mac_ok = bool((cluster.get("m5_pro") or {}).get("available", True))
    mac_info = {k: v for k, v in (cluster.get("m5_pro") or {}).items() if k not in ("available", "state")}
    has_3080 = bool((cluster.get("rtx3080") or {}).get("available", True))
    has_4090 = bool((cluster.get("rtx4090") or {}).get("available", True))
    # Live slot pool honoring Splash m5_max_lanes (default 1) + 1x RTX 3080 (1M); skips gaming/unavailable GPUs
    cfg_exp = load_config()
    m5_lanes = max(1, int(cfg_exp.get("m5_max_lanes", 1)))
    slots: list[str] = []
    cat = get_catalog()
    m5_def = cat.default_model_for_node("m5_pro")
    r3_active = str((cluster.get("rtx3080") or {}).get("active_model") or "")
    r3_def = r3_active if (r3_active and cat.is_node_model(r3_active, "rtx3080")) else cat.default_model_for_node("rtx3080")
    r3_slots = cat.slots_of(r3_def) if r3_def else 1
    if s.get("preset") in DEEPSEEK_PRESETS:
        # Keep 3080 pinned to mistral5-3080 (zero swap ping-pong!): M5 Pro 1M handles Qwen4 exploration!
        if mac_ok:
            slots = [m5_def] * m5_lanes
        elif has_3080:
            slots = [r3_def]
        else:
            slots = [_deepseek_model()]
    elif mac_ok and has_3080:
        slots = [m5_def] * m5_lanes + [r3_def] * min(2, max(1, r3_slots))
    elif mac_ok:
        slots = [m5_def] * m5_lanes
    elif has_3080:
        slots = [r3_def] * min(2, max(1, r3_slots))
    elif has_4090:
        fallback_4090 = (s.get("_turn_route") or {}).get("orchestrator_model") or orchestrator_model_for_preset(s["preset"])
        slots = [fallback_4090]
    else:
        slots = [m5_def]
    if served.discovered(cfg_exp):
        slots = [m for m in cfg_exp["presets"][served.auto_preset(cfg_exp, "batch")]["pool_models"] if cat.supports_tools(m)] or slots

    emit = _make_progress_emitter(sid, tcid, "swarm_explore")
    cancel_ev: threading.Event = s.get("cancel_event") or threading.Event()
    t0 = time.monotonic()

    slot_queue: queue.Queue[str] = queue.Queue()
    for sm in slots:
        slot_queue.put(sm)
    m5_sem = threading.Semaphore(m5_lanes)

    def _run_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        tid = str(item.get("id") or f"exp-{idx + 1}")[:48]
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            return {"id": tid, "ok": False, "error": "empty prompt"}
        ctx_files = item.get("context_files")
        ctx_blob = ""
        if isinstance(ctx_files, list) and ctx_files:
            ctx_blob = pack_context_files(s["cwd"], [str(x) for x in ctx_files], max_total_chars=40000)
        full_user = f"{prompt}\n\n{ctx_blob}" if ctx_blob else prompt

        leased_slot = slot_queue.get()
        model = leased_slot
        model_char_budget = int(get_catalog().ctx_of(model, 131072) * 2.4)
        if len(full_user) > model_char_budget:
            if mac_ok and model != "qwen4-m5-pro":
                model = "qwen4-m5-pro"
            elif has_4090:
                model = (s.get("_turn_route") or {}).get("orchestrator_model") or orchestrator_model_for_preset(s["preset"])
            elif served.discovered(cfg_exp):
                model = max(served.chat_models(cfg_exp), key=cat.ctx_of)

        use_m5_gate = (model == "qwen4-m5-pro")
        if use_m5_gate:
            m5_sem.acquire()
        exp_sbx = None
        t_one = time.monotonic()
        tool_calls_ran = 0
        try:
            use_py_explore = resolve_worker_tool_mode("python", model=model, work_type="research") == "python"
            active_explore_specs = READONLY_PYTHON_TOOL_SPECS if use_py_explore else EXPLORE_TOOL_SPECS
            if use_py_explore:
                sys_msg = {
                    "role": "system",
                    "content": (
                        "You are a focused parallel research sub-agent on the local GPU cluster. "
                        f"Workspace cwd: {s['cwd']}\n"
                        "You have ONE read-only inspection tool: `run_python` with pre-imported `ws` "
                        "(`ws.files`, `ws.grep`, `ws.read`, `ws.read_bytes`, `ws.sh`). "
                        "Do NOT edit repository files. Batch file searches, reads, and parsing into 1 to 2 Python scripts, "
                        "print only concise findings, and return a crisp factual report with exact file paths, line numbers, "
                        "commands, or values found."
                    ),
                }
            else:
                sys_msg = {
                    "role": "system",
                    "content": (
                        "You are a focused parallel research sub-agent on the local GPU cluster. "
                        f"Workspace cwd: {s['cwd']}\n"
                        "You have read_file, search_text, list_files, and run_command (for inspection, gh api, grep, strings, "
                        "xxd, short probes). Do NOT edit repository files. Gather concrete evidence fast and return a crisp, "
                        "factual report with exact file paths, line numbers, commands, or values found."
                    ),
                }
            sub_s = {"cwd": s["cwd"], "cancel_event": cancel_ev, "active_proc": None}
            exp_sbx = WorkerSandbox(s["cwd"], tag=f"exp_{tid}") if use_py_explore else None
            sub_msgs: list[dict[str, Any]] = [{"role": "user", "content": full_user}]
            final_answer = ""
            exp_session = f"acp-exp-{_safe_sid(sid)}-{idx + 1}"

            emit(f"[{tid}] started on {model}{' (run_python)' if use_py_explore else ''}")
            for step in range(1, max_rounds + 1):
                if cancel_ev.is_set():
                    return {
                        "id": tid,
                        "ok": False,
                        "model": model,
                        "elapsed_s": round(time.monotonic() - t_one, 2),
                        "tool_calls": tool_calls_ran,
                        "error": "cancelled",
                    }
                req_msgs = [sys_msg] + _trim_history_for_model(model, sys_msg, sub_msgs)
                exp_tools = active_explore_specs if get_catalog().supports_tools(model) else None
                res = gateway_chat_stream(
                    model,
                    req_msgs,
                    tools=exp_tools,
                    tool_choice="auto" if exp_tools else None,
                    temperature=0.25,
                    reasoning_effort=effort,
                    headers={
                        "x-session-id": exp_session,
                        "x-llm-flow-id": exp_session,
                        "x-client-request-id": f"exp:{tid}:r{step}",
                    },
                    cancel_event=cancel_ev,
                )
                content = strip_think(res.get("content") or "")
                tcs = list(res.get("tool_calls") or [])
                if not tcs and "<tool_call>" in content:
                    content, tcs = extract_fallback_tool_calls(content)

                amsg: dict[str, Any] = {"role": "assistant", "content": content}
                if tcs:
                    amsg["tool_calls"] = tcs
                sub_msgs.append(amsg)

                if not tcs:
                    final_answer = content
                    break

                for tc in tcs:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    targs = parse_tool_arguments(fn.get("arguments"))
                    call_id = str(tc.get("id") or f"exp_{uuid.uuid4().hex[:8]}")
                    tool_calls_ran += 1
                    emit(f"[{tid}] ({model}) {_tool_title(tname, targs)[:90]}")
                    if tname == "run_python" and exp_sbx is not None:
                        out = _sbx_run_python(exp_sbx, targs, cancel_event=cancel_ev, readonly=True)
                    elif tname == "list_files":
                        out = _tool_list_files(sub_s["cwd"], targs)
                    elif tname == "search_text":
                        out = _tool_search_text(sub_s["cwd"], targs)
                    elif tname == "read_file":
                        out = _tool_read_file(sub_s["cwd"], targs)
                    elif tname == "run_command":
                        out = _tool_run_command(sub_s, targs)
                    else:
                        out = {"error": f"Tool '{tname}' not available in swarm_explore"}
                    out_str = format_tool_result_compact(tname, out, max_chars=8000)
                    sub_msgs.append({"role": "tool", "tool_call_id": call_id, "name": tname, "content": out_str})
            else:
                # One final tool-less summary if sub-agent used all max_rounds
                req_msgs = [sys_msg] + _trim_history_for_model(model, sys_msg, sub_msgs) + [
                    {"role": "user", "content": "Summarize all concrete findings so far in plain bullet points. No more tool calls."}
                ]
                wrap_effort = wrap_up_effort(effort)
                res = gateway_chat_stream(
                    model,
                    req_msgs,
                    tools=None,
                    temperature=0.2,
                    reasoning_effort=wrap_effort,
                    headers={
                        "x-session-id": exp_session,
                        "x-llm-flow-id": exp_session,
                        "x-client-request-id": f"exp:{tid}:wrap",
                    },
                    cancel_event=cancel_ev,
                )
                final_answer = strip_think(res.get("content") or "")

            elapsed = round(time.monotonic() - t_one, 2)
            emit(f"[{tid}] done on {model} ({tool_calls_ran} tool call(s), {elapsed}s)")
            return {
                "id": tid,
                "ok": True,
                "model": model,
                "elapsed_s": elapsed,
                "tool_calls": tool_calls_ran,
                "answer": final_answer[:4000],
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "id": tid,
                "ok": False,
                "model": model,
                "elapsed_s": round(time.monotonic() - t_one, 2),
                "tool_calls": tool_calls_ran,
                "error": str(exc)[:300],
            }
        finally:
            if exp_sbx is not None:
                exp_sbx.cleanup()
            if use_m5_gate:
                m5_sem.release()
            slot_queue.put(leased_slot)

    results: list[tuple[int, dict[str, Any]]] = []
    pool = ThreadPoolExecutor(max_workers=min(len(tasks), len(slots)))
    try:
        fut_to_idx = {pool.submit(_run_one, i, item): i for i, item in enumerate(tasks)}
        pending = set(fut_to_idx.keys())
        while pending:
            if cancel_ev.is_set():
                pool.shutdown(wait=False, cancel_futures=True)
                break
            done_futs, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for f in done_futs:
                results.append((fut_to_idx[f], f.result()))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    results.sort(key=lambda pair: pair[0])
    ordered = [r for _, r in results]
    return {
        "total": len(tasks),
        "succeeded": sum(1 for r in ordered if r.get("ok")),
        "cancelled": cancel_ev.is_set(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "models_used": sorted({str(r.get("model")) for r in ordered if r.get("model")}),
        "mac_guard": mac_info,
        "results": ordered,
    }


def _execute_tool(sid: str, s: dict[str, Any], tcid: str, name: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    try:
        if name == "list_files":
            out = _tool_list_files(s["cwd"], args)
        elif name == "search_text":
            out = _tool_search_text(s["cwd"], args)
        elif name == "read_file":
            out = _tool_read_file(s["cwd"], args)
        elif name == "run_command":
            out = _tool_run_command(s, args)
        elif name == "cluster_status":
            out = _tool_cluster_status(s)
        elif name == "triage_task":
            out = _tool_triage_task(args)
        elif name == "ps5lm_watch":
            out = _tool_ps5lm_watch(args)
        elif name == "swarm_explore":
            out = _tool_swarm_explore(sid, s, tcid, args)
        elif name == "gvs5h_solve":
            out = _tool_gvs5h_solve(sid, s, tcid, args)
        elif name == "gvs5h_batch":
            out = _tool_gvs5h_batch(sid, s, tcid, args)
        else:
            return False, {"error": f"Unknown tool: {name}"}
        ok = "error" not in out
        return ok, out
    except Exception as e:  # noqa: BLE001
        return False, {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Tool Call Parsing / Repair & Prompt Handling
# ---------------------------------------------------------------------------

def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    """Parse tool call JSON arguments cleanly with lightweight repair for local models."""
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    if not text:
        return {}
    # Strip markdown fences if model wrapped arguments
    if text.startswith("```"):
        m = re.search(r"```[A-Za-z0-9_-]*\s*\n?(.*?)```", text, re.DOTALL)
        if m:
            text = m.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass
    # Repair trailing commas before } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass
    # Extract outermost JSON object
    start = repaired.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(repaired[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {"_raw_arguments": text, "_parse_error": "Malformed JSON arguments"}


def extract_fallback_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]]:
    """Fallback parser if a local model emits inline <tool_call>{...}</tool_call> tags."""
    if "<tool_call>" not in (content or ""):
        return content, []
    found: list[dict[str, Any]] = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

    def _sub(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        obj = parse_tool_arguments(raw)
        name = obj.get("name")
        if isinstance(name, str) and name.strip():
            args = obj.get("arguments", obj.get("args", {}))
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            found.append(
                {
                    "id": f"call_xml_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": name.strip(), "arguments": args},
                }
            )
            return ""
        return match.group(0)

    cleaned = pattern.sub(_sub, content).strip()
    return cleaned, found


def _extract_prompt_parts(blocks: list[dict[str, Any]] | None) -> tuple[str, list[dict[str, Any]]]:
    parts: list[str] = []
    images: list[dict[str, Any]] = []
    for b in blocks or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            txt = str(b.get("text") or "")
            if txt:
                parts.append(txt)
        elif t == "image":
            data = str(b.get("data") or "").strip()
            mime = str(b.get("mimeType") or b.get("mime_type") or "image/png").strip()
            uri = str(b.get("uri") or "").strip()
            if data:
                images.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
            elif uri:
                images.append({"type": "image_url", "image_url": {"url": uri}})
        elif t == "video":
            data = str(b.get("data") or "").strip()
            mime = str(b.get("mimeType") or b.get("mime_type") or "video/mp4").strip()
            uri = str(b.get("uri") or "").strip()
            if data:
                images.append({"type": "video_url", "video_url": {"url": f"data:{mime};base64,{data}"}})
            elif uri:
                images.append({"type": "video_url", "video_url": {"url": uri}})
        elif t == "resource":
            r = b.get("resource") or {}
            if r.get("text"):
                uri = r.get("uri") or "attached_resource"
                parts.append(f"[{uri}]\n{r['text']}")
        elif t == "resource_link":
            uri = b.get("uri") or b.get("name") or "file"
            parts.append(f"[attached file: {uri}]")
    return "\n\n".join(parts).strip(), images


def _extract_prompt_text(blocks: list[dict[str, Any]] | None) -> str:
    txt, _ = _extract_prompt_parts(blocks)
    return txt


_GUIDELINE_INSPECT = (
    "1. Quick inspection & running existing commands: use `list_files`, `search_text`, `read_file`, `cluster_status`, or short `run_command` calls. "
    "Never micro-step through a multi-offset sweep, probe range, or file pagination one `run_command`/`read_file` per LLM round — batch the loop into ONE short Python/shell command.\n"
)
_GUIDELINES_AFTER_SOLVING = (
    "4. Always pass exact `output_files`, relevant `context_files`, and a concrete `verify_cmd` to `gvs5h_solve` / `gvs5h_batch` whenever possible.\n"
    "5. After a solve passes, report concisely what changed, which files were updated, and the verification result. Keep chat responses crisp.\n"
    "6. Work autonomously through the user's ENTIRE requested goal until verified end-to-end. Do NOT stop early after an intermediate milestone just to narrate what you plan to do next — invoke the next tool directly in the same turn, and end your turn only when the full goal is verified or you hit a real blocker that requires user input.\n"
    "7. User instructions, constraints, and rejections ALWAYS override repo docs, investigation reports, and findings on disk. If the user says they do not want an approach (for example, no custom firmware), treat it as strictly off-limits: never propose, keep, or implement support for it, and repeat those hard constraints explicitly inside every `gvs5h_solve`, `gvs5h_batch`, and `swarm_explore` prompt.\n"
    "8. Keep tool-calling rounds silent: when invoking tools, leave assistant text empty instead of posting repetitive status paragraphs ('I'm reviewing X, then I'll dispatch Y') on every round. Only write visible chat text on real phase milestones or the final verified summary."
)


def _served_system_prompt(cwd: str, model: str) -> str:
    return (
        "You are the local GVS5H orchestrator agent. You run on the models of the user's own machines, reached through "
        "their gateway, with ZERO cloud models.\n\n"
        f"Active workspace (cwd): {cwd}\n"
        f"Outer orchestrator model: {model}\n\n"
        f"{build_tooling_guidance('none', workdir=cwd)}\n\n"
        "Operating guidelines:\n"
        + _GUIDELINE_INSPECT +
        "2. Parallel research or multi-hypothesis analysis: call `swarm_explore` to launch 2 to 4 sub-agents at once and "
        "synthesize the findings they return.\n"
        "3. Writing or fixing ANY non-trivial script, tool, or code file (in workspace OR `/tmp`): do not hack large inline "
        "scripts inside `run_command`. Identify `output_files`, `context_files` and a real `verify_cmd`, and call "
        "`gvs5h_solve`, or `gvs5h_batch` for independent tasks. Leave `preset` unset unless the user names one. The solver "
        "reads files itself, so do not collect them first.\n"
        + _GUIDELINES_AFTER_SOLVING
    )


def _system_prompt(s: dict[str, Any], *, orch_model: str | None = None, turn_route: dict[str, Any] | None = None) -> str:
    """Prefix-stable system prompt for a session (cwd, preset, orchestrator model).

    Per-turn routing hints, excluded GPUs, and domain tooling guidance are attached to the
    turn's user message instead of mutating token 0, keeping Basalt's KV prefix cache hot
    across multi-turn conversations.
    """
    del turn_route  # kept in signature for backwards compatibility
    preset = s["preset"]
    eff_orch = orch_model or orchestrator_model_for_preset(preset)
    if served.discovered(load_config()):
        return _served_system_prompt(s["cwd"], eff_orch)
    tooling_block = build_tooling_guidance("none", workdir=s["cwd"])
    if preset in DEEPSEEK_PRESETS:
        return (
            "You are the local GVS5H orchestrator running DeepSeek V4.1 Flash (`deepseek-v4.1-flash`, 1M context) "
            "on the RTX 4090 Basalt, backed by maximum-context Qwen4 helper subagents on Apple M5 Pro (`qwen4-m5-pro`, 1M) "
            "and RTX 3080 (`qwen4-3080-256k`, 256K) + PS5 `jev-decision`, with ZERO cloud models.\n\n"
            f"Active workspace (cwd): {s['cwd']}\n"
            f"Active GVS5H mode: {preset} (DeepSeek 4090 1M + max-ctx Qwen4 helpers)\n"
            f"Outer orchestrator model: {eff_orch}\n\n"
            f"{tooling_block}\n\n"
            "Operating guidelines:\n"
            "1. Quick inspection & running existing commands: use `list_files`, `search_text`, `read_file`, `cluster_status`, or short `run_command` calls. "
            "Never micro-step through a multi-offset sweep, probe range, or file pagination one `run_command`/`read_file` per LLM round — batch the loop into ONE short Python/shell command.\n"
            "2. Parallel research, reverse engineering, or multi-hypothesis analysis: call `swarm_explore` to launch fast Qwen4 sub-agents "
            "on Apple M5 Pro (1M) + RTX 3080 (256K) in parallel without contending with DeepSeek on the 4090.\n"
            "3. Writing or fixing ANY non-trivial script, decrypter, tool, or code file (in workspace OR `/tmp`): NEVER hack large inline scripts inside `run_command`. "
            "Instead, identify exact `output_files`, relevant `context_files`, and a concrete `verify_cmd`, and call `gvs5h_solve` "
            f"(locked to `{preset}`: {DEEPSEEK_PRESETS[preset]}) "
            "or `gvs5h_batch`.\n"
            "4. Do NOT hoard 6+ full files before calling `gvs5h_solve` — solver workers have full `read_file`/`run_python` sandbox tools "
            "and receive `context_files` directly. Once you know `output_files`, `context_files`, and `verify_cmd`, call `gvs5h_solve` IMMEDIATELY.\n"
            "5. After a solve passes, report concisely what changed, which files were updated, and the verification result. Keep chat responses crisp.\n"
            "6. Work autonomously through the user's ENTIRE requested goal until verified end-to-end. Do NOT stop early just to narrate the next step.\n"
            "7. User instructions, constraints, and rejections ALWAYS override repo docs, reports, and files on disk. Forward hard constraints into every `gvs5h_solve` and `swarm_explore` prompt.\n"
            "8. Keep tool-calling rounds silent: leave assistant text empty while invoking tools and write visible chat text only on real phase milestones or the final verified summary."
        )
    return (
        "You are the local GVS5H Apex/Swarm orchestrator agent running natively on the local 4-machine cluster "
        "(RTX 4090 Basalt + Apple M5 Pro Splash + RTX 3080 Strata qwen4-3080/mistral5-3080 + PS5 PS5LM jev-decision) with ZERO cloud models.\n\n"
        f"Active workspace (cwd): {s['cwd']}\n"
        f"Active GVS5H mode: {preset}\n"
        f"Outer orchestrator model: {eff_orch}\n\n"
        f"{tooling_block}\n\n"
        "Operating guidelines (actively use ALL available machines, do not solo-hack everything on the 4090):\n"
        + _GUIDELINE_INSPECT +
        "2. Parallel research, reverse engineering, or multi-hypothesis analysis: call `swarm_explore` to launch 2 to 4 tool-equipped sub-agents "
        "simultaneously across Apple M5 Pro (1x qwen4-m5-pro) + RTX 3080 (1x qwen4-3080 1M), auto-skipping any gaming/unavailable GPU. Each sub-agent can run `gh api`, `grep`, `read_file`, "
        "`search_text`, `xxd`, and short probes in parallel and return verified findings for you to synthesize.\n"
        "3. Writing or fixing ANY non-trivial script, decrypter, tool, or code file (in workspace OR `/tmp`): NEVER hack large inline scripts inside `run_command`. "
        "Instead, identify a real `verify_cmd` (test vector, pytest, unittest, build, or check command) and call `gvs5h_solve` "
        "(in `auto` or `daily`, leave `preset` unset so PS5 routes automatically and handles gaming-GPU offload; "
        "`mistral5-nano` 95B runs at 512K fast / auto-1M context and is the strongest model at ALL context lengths — use `gvs5h-nano-board` "
        "for the strongest long-context board, `nano-solo` for fast verified 1M solves, `gvs5h-nano-swarm32k` for <=120K 5-peer swarm, "
        "`glimmer-solo` / `gvs5h-glimmer-board` / `cascade-glimmer-8` for Muse Glimmer 1.5 30B mid-tier dense solves, "
        "and NEVER downgrade to 35B `gvs5h-qwen4-256k-board` when strongest/long-context quality is wanted) "
        "or `gvs5h_batch` (fan out independent tasks across all available GPU slots). "
        "Do NOT hoard 6+ full files in the orchestrator before calling `gvs5h_solve` — solver workers have full `read_file`/`run_python` sandbox tools "
        "and receive `context_files` directly. Once you know the target `output_files`, `context_files`, and `verify_cmd`, call `gvs5h_solve` IMMEDIATELY.\n"
        + _GUIDELINES_AFTER_SOLVING
    )


def _build_turn_routing_note(cwd: str, turn_route: dict[str, Any] | None, route_hint: str) -> str:
    parts: list[str] = []
    if turn_route:
        excl = turn_route.get("excluded") or []
        excl_line = f" | offloaded/unavailable: {', '.join(excl)}" if excl else ""
        parts.append(
            f"[turn routing] solve_preset={turn_route.get('solve_preset')} | "
            f"batch_preset={turn_route.get('batch_preset')}{excl_line}"
        )
        tooling_dom = turn_route.get("tooling_domain", "none")
        if tooling_dom and tooling_dom != "none":
            tb = build_tooling_guidance(tooling_dom, workdir=cwd)
            if tb:
                parts.append(tb)
    if route_hint and route_hint.strip():
        parts.append(route_hint.strip())
    return "\n".join(parts).strip()


def _render_messages_for_model(
    messages: list[dict[str, Any]],
    *,
    allowed_modalities: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Strip internal metadata keys, attach per-turn routing notes, and omit incompatible older media blocks."""
    rendered: list[dict[str, Any]] = []
    allow_img = True if allowed_modalities is None else ("image" in allowed_modalities)
    allow_vid = True if allowed_modalities is None else ("video" in allowed_modalities)
    for m in messages:
        note = m.get("_turn_note")
        out = {k: v for k, v in m.items() if not str(k).startswith("_")}
        c = out.get("content")
        if isinstance(c, list) and (not allow_img or not allow_vid):
            filtered: list[Any] = []
            for blk in c:
                if isinstance(blk, dict):
                    bt = str(blk.get("type") or "").lower()
                    if bt in ("video", "video_url", "input_video") and not allow_vid:
                        filtered.append({"type": "text", "text": "[prior video attachment omitted for non-video model]"})
                        continue
                    if bt in ("image", "image_url", "input_image") and not allow_img:
                        filtered.append({"type": "text", "text": "[prior image attachment omitted for text-only model]"})
                        continue
                filtered.append(blk)
            c = filtered
            out["content"] = c
        if note and out.get("role") == "user":
            if isinstance(c, str):
                out["content"] = f"{c}\n\n{note}" if c else str(note)
            elif isinstance(c, list):
                out["content"] = list(c) + [{"type": "text", "text": str(note)}]
        rendered.append(out)
    return rendered


_T3_INSTR_RE = re.compile(r"<t3_code_instructions>.*?</t3_code_instructions>\s*", re.DOTALL)
_PREMATURE_NARRATION_RE = re.compile(
    r"\b(?:i['’]ll now|i will now|i am now|i['’]m now|next,?\s+i['’]ll|let me now|now i['’]ll|"
    r"proceeding to|i['’]m going to|i['’]m launching|i['’]m dispatching|i['’]m checking|i['’]m running)\b",
    re.IGNORECASE,
)
_PROMISED_SOLVE_RE = re.compile(
    r"\b(?:dispatch(?:ing)?\b.{0,80}\b(?:gvs5h|nano[- ]board|nano[- ]solo|glimmer[- ]?(?:solo|board)|swarm32k|solver|implementation|coding|code\s+change)|"
    r"start(?:ing)?\s+the\s+solver|launch(?:ing)?\s+(?:gvs5h[_-]solve|gvs5h[- ]nano|gvs5h[- ]glimmer)|"
    r"call(?:ing)?\s+gvs5h[_-]solve)\b",
    re.IGNORECASE,
)


def _strip_duplicate_t3_instructions(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate <t3_code_instructions> blocks across user turns without busting KV prefix cache.

    When a later user turn repeats the exact same <t3_code_instructions> block already present
    earlier, strip the duplicate from the later turn so earlier turns remain bit-for-bit identical
    for Basalt KV prefix caching. When the block changes (e.g. interaction mode switched), keep
    the earliest occurrence of the newest block and strip stale earlier ones.
    """
    seen_idx: list[tuple[int, str]] = []
    for i, m in enumerate(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str) and "<t3_code_instructions>" in m["content"]:
            match = _T3_INSTR_RE.search(m["content"])
            if match:
                seen_idx.append((i, match.group(0).strip()))
    if len(seen_idx) <= 1:
        return messages
    latest_block = seen_idx[-1][1]
    keep_i = next(i for i, blk in seen_idx if blk == latest_block)
    for i, _blk in seen_idx:
        if i == keep_i:
            continue
        m = messages[i]
        cleaned = _T3_INSTR_RE.sub("", m["content"]).strip()
        if cleaned:
            m["content"] = cleaned
    return messages


def _maybe_compact_session(sid: str, s: dict[str, Any], model: str, sys_msg: dict[str, Any]) -> None:
    """Summarize older middle turns on M5 Pro / 3080 before long threads bloat 4090 context."""
    msgs: list[dict[str, Any]] = s["messages"]
    _strip_duplicate_t3_instructions(msgs)
    if len(msgs) <= 22:
        return

    cfg = load_config()
    cat = get_catalog(cfg)
    model_ctx = int((cfg.get("model_ctx") or {}).get(model) or cat.ctx_of(model, 131072))
    # True 1M models compact at 750K; 512K models compact at ~72% (~368K) instead of never firing!
    if model_ctx >= 1048576:
        trigger_tokens = LARGE_CTX_COMPACT_TOKENS
        tail_keep = 24
        summary_max_tokens = 2560
        summary_word_cap = 1500
    elif model_ctx >= 524288:
        trigger_tokens = int(model_ctx * 0.72)
        tail_keep = 20
        summary_max_tokens = 2048
        summary_word_cap = 1200
    elif model_ctx >= 262144:
        trigger_tokens = 180000
        tail_keep = 16
        summary_max_tokens = 1800
        summary_word_cap = 900
    else:
        trigger_tokens = min(46000, max(14000, int(model_ctx * 0.65)))
        tail_keep = 10
        summary_max_tokens = 1536
        summary_word_cap = 600
    active_tools = _tool_specs_for_preset(s.get("preset"))
    before_tokens = est_prompt_tokens([sys_msg] + msgs, tools=active_tools)
    if before_tokens <= trigger_tokens:
        return

    # Keep messages[0] (original user goal) and a recent suffix starting on a user/assistant boundary.
    # Target shrinking kept tail below 55% of trigger_tokens so compaction does not immediately re-trigger.
    keep_first = 1 if (msgs and msgs[0].get("role") == "user") else 0
    target_tail_tokens = int(trigger_tokens * 0.55)
    tail_start = max(keep_first + 2, len(msgs) - tail_keep)
    while tail_start < len(msgs) and msgs[tail_start].get("role") == "tool":
        tail_start += 1
    while tail_start < len(msgs) - 4:
        if est_prompt_tokens([sys_msg] + msgs[:keep_first] + msgs[tail_start:], tools=active_tools) <= target_tail_tokens:
            break
        tail_start += 1
        while tail_start < len(msgs) and msgs[tail_start].get("role") == "tool":
            tail_start += 1
    if tail_start <= keep_first + 2 or tail_start >= len(msgs):
        return
    if (tail_start - keep_first) < 6:
        return

    middle = msgs[keep_first:tail_start]
    # Harvest every real human user turn in `middle` verbatim into persistent `user_directives`
    # and track files already read so post-compaction turns don't re-read the same files in circles.
    inspected: list[str] = list(s.get("inspected_files") or [])
    for m in middle:
        clean_u = _extract_clean_user_text(m)
        if clean_u:
            _record_user_directive(s, clean_u)
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "read_file":
                    p = str(parse_tool_arguments(fn.get("arguments")).get("path") or "").strip()
                    if p and p not in inspected:
                        inspected.append(p)
    if len(inspected) > 40:
        inspected = inspected[-40:]
    s["inspected_files"] = inspected
    pinned_directives = list(s.get("user_directives") or [])

    # Build a compact transcript of middle turns for the summarizer
    parts: list[str] = []
    if pinned_directives:
        parts.append("=== VERBATIM USER INSTRUCTIONS & HARD CONSTRAINTS (HIGHEST PRIORITY) ===")
        for idx_d, d_txt in enumerate(pinned_directives, start=1):
            parts.append(f"[user-directive-{idx_d}] {d_txt}")
        parts.append("=== EARLIER TURNS ===")
    for m in middle:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        if role == "tool":
            parts.append(f"[tool:{m.get('name', '')}] {content[:350]}")
        elif role == "assistant":
            tc_names = ", ".join(str((t.get("function") or {}).get("name") or "") for t in tcs)
            head = f"[assistant tools={tc_names}]" if tc_names else "[assistant]"
            parts.append(f"{head} {content[:600]}")
        else:
            clean_u = _extract_clean_user_text(m)
            if clean_u:
                parts.append(f"[user] {clean_u}")
            elif content:
                parts.append(f"[{role}] {content[:800]}")
    transcript = "\n".join(parts)
    if len(transcript) > 48000:
        transcript = transcript[:20000] + "\n...[middle omitted]...\n" + transcript[-26000:]

    turn_cluster = (s.get("_turn_route") or {}).get("cluster")
    if turn_cluster is not None:
        mac_ok = bool((turn_cluster.get("m5_pro") or {}).get("available", True))
        has_3080 = bool((turn_cluster.get("rtx3080") or {}).get("available", True))
    else:
        mac_ok, _ = check_mac_resources()
        has_3080 = True
    m5_def_c = cat.default_model_for_node("m5_pro")
    r3_act_c = str(((turn_cluster or {}).get("rtx3080") or {}).get("active_model") or "")
    r3_def_c = r3_act_c if (r3_act_c and cat.is_node_model(r3_act_c, "rtx3080")) else cat.default_model_for_node("rtx3080")
    if s.get("preset") in DEEPSEEK_PRESETS:
        # Keep 3080 pinned (zero swap!): M5 Pro 1M handles compaction!
        comp_model = m5_def_c if mac_ok else (r3_def_c if has_3080 else _deepseek_model())
    elif mac_ok:
        comp_model = m5_def_c
    elif has_3080:
        comp_model = r3_def_c
    else:
        comp_model = model
    comp_ctx = cat.ctx_of(comp_model, 65536)
    max_trans_chars = min(48000, int(comp_ctx * 1.5))
    if len(transcript) > max_trans_chars:
        transcript = transcript[-max_trans_chars:]

    try:
        summary = strip_think(
            gateway_chat(
                comp_model,
                [
                    {
                        "role": "system",
                        "content": (
                            "Compact this earlier agent session history into a dense, factual technical handoff "
                            "for the orchestrator. HIGHEST PRIORITY: preserve every user requirement, correction, "
                            "scope boundary, and 'do not' constraint, and explicitly mark any approach the user "
                            "rejected as REJECTED BY USER (DO NOT PROPOSE OR IMPLEMENT), even if repo reports "
                            "recommended it. Also preserve exact file paths, verified findings, dead ends already "
                            f"ruled out, key commands/outputs, and current open hypotheses. Keep under {summary_word_cap} words."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                temperature=0.1,
                reasoning_effort="none",
                max_tokens=summary_max_tokens,
                headers={"x-session-id": f"acp-compact-{_safe_sid(sid)}"},
            )
        )
    except Exception:
        return
    if not summary:
        return

    pinned_block = ""
    if pinned_directives:
        numbered = "\n".join(f"{i}. {d}" for i, d in enumerate(pinned_directives, start=1))
        pinned_block = (
            "## Pinned User Instructions & Hard Constraints (MUST OBEY — override any repo docs/reports)\n"
            f"{numbered}\n\n"
        )
    files_block = ""
    if inspected:
        files_block = (
            "## Files Already Inspected (pass in context_files to gvs5h_solve instead of re-reading)\n"
            + ", ".join(inspected[-25:])
            + "\n\n"
        )
    compacted_msg = {
        "role": "assistant",
        "content": (
            f"[Compacted {len(middle)} earlier messages via {comp_model}]\n"
            f"{pinned_block}"
            f"{files_block}"
            f"## Compacted Technical Handoff\n{summary}"
        ),
    }
    s["messages"] = msgs[:keep_first] + [compacted_msg] + msgs[tail_start:]
    after_tokens = est_prompt_tokens([sys_msg] + s["messages"], tools=TOOL_SPECS)
    _notify(
        sid,
        {
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": f"[context] compacted {len(middle)} older messages via {comp_model} (~{before_tokens:,} -> ~{after_tokens:,} tok)\n",
            },
        },
    )
    _persist_session(s)


def _trim_history_for_model(model: str, sys_msg: dict[str, Any], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cfg = load_config()
    cat = get_catalog(cfg)
    cat_ctx = cat.ctx_of(model, 0) if cat.get(model) else 0
    model_ctx = int((cfg.get("model_ctx") or {}).get(model) or cat_ctx or 131072)
    if model_ctx >= 524288:
        budget_tokens = min(int(model_ctx * 0.80), max(LARGE_CTX_COMPACT_TOKENS + 60000, 810000))
    else:
        budget_tokens = max(6000, int(model_ctx * 0.72))
    trimmed = [dict(m) for m in messages]

    # Phase 1: compact old bulky tool results (> 12 messages ago) before dropping any turns
    if est_prompt_tokens([sys_msg] + trimmed, tools=TOOL_SPECS) > budget_tokens and len(trimmed) > 12:
        for i in range(0, len(trimmed) - 12):
            m = trimmed[i]
            if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 600:
                m["content"] = m["content"][:500] + ' ... [older tool output compacted]'

    # Phase 2: drop oldest middle turns while preserving the initial user goal (index 0)
    # and carrying forward any dropped human user corrections so constraints are never lost.
    keep_first = 1 if (trimmed and trimmed[0].get("role") == "user") else 0
    dropped_user_notes: list[str] = []
    while len(trimmed) > keep_first + 2 and est_prompt_tokens([sys_msg] + trimmed, tools=TOOL_SPECS) > budget_tokens:
        dropped = trimmed.pop(keep_first)
        if dropped.get("role") == "user":
            clean_u = _extract_clean_user_text(dropped)
            if clean_u and clean_u not in dropped_user_notes:
                dropped_user_notes.append(clean_u)
        if dropped.get("role") == "assistant" and dropped.get("tool_calls"):
            while len(trimmed) > keep_first and trimmed[keep_first].get("role") == "tool":
                trimmed.pop(keep_first)
        while len(trimmed) > keep_first and trimmed[keep_first].get("role") == "tool":
            trimmed.pop(keep_first)
    if dropped_user_notes and keep_first == 1 and isinstance(trimmed[0].get("content"), str):
        pinned = "\n".join(f"- {u}" for u in dropped_user_notes[-8:])
        trimmed[0] = dict(trimmed[0])
        trimmed[0]["content"] = (
            f"{trimmed[0]['content']}\n\n[Pinned later user instructions (MUST OBEY)]\n{pinned}"
        )
    return trimmed


def _truncate_compact(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max(200, int(max_chars * 0.6))
    tail = max(120, max_chars - head - 32)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n...[+{omitted}c omitted]...\n{text[-tail:]}"


def format_tool_result_compact(tool_name: str, result_obj: Any, *, max_chars: int = 12000) -> str:
    """Serialize tool output in the minimum-token wire format for LLM context (no JSON escaping overhead).

    Uses a 1-line compact k=v header plus raw unescaped newline-delimited body for text/list tools,
    and minified JSON with empty/false defaults stripped for generic dicts.
    """
    if not isinstance(result_obj, dict):
        return _truncate_compact(str(result_obj), max_chars)

    err = result_obj.get("error")
    if err:
        return _truncate_compact(f"ERR:{err}", max_chars)

    if tool_name == "cluster_status":
        sess = result_obj.get("active_session") or {}
        mach = result_obj.get("machines") or {}
        r4090 = mach.get("rtx_4090_basalt") or {}
        m5 = mach.get("apple_m5_pro_splash") or {}
        r3080 = mach.get("rtx_3080_strata") or {}
        ps5 = mach.get("ps5_ps5lm") or {}
        p_names = sorted((result_obj.get("presets") or {}).keys())
        m4090 = r4090.get("active_model") or r4090.get("tier_4090") or "-"
        s4090 = "avail" if r4090.get("available") else str(r4090.get("state") or "off")
        sm5 = f"avail:{m5.get('free_pct')}%" if m5.get("available") else str(m5.get("state") or "low_ram")
        s3080 = f"avail:{r3080.get('active_model') or '3080'}" if r3080.get("available") else str(r3080.get("state") or "off")
        sps5 = "avail" if ps5.get("available") else str(ps5.get("state") or "off")
        line1 = (
            f"gw={1 if result_obj.get('gateway_healthy') else 0} "
            f"mode={sess.get('preset', '-')} orch={sess.get('orchestrator_model', '-')} "
            f"eff={sess.get('reasoning_effort', '-')}"
        )
        if sess.get("sticky_4090_tier"):
            line1 += f" tier={sess['sticky_4090_tier']}"
        line2 = f"4090={s4090}:{m4090} m5={sm5} 3080={s3080} ps5={sps5}"
        if any(m.get("served") for m in mach.values()):
            line2 = " ".join(f"{name}={'avail' if m['available'] else 'off'}:{','.join(m['models']) or '-'}" for name, m in mach.items())
        mode = str(sess.get("preset") or "")
        if mode in ("auto", "daily"):
            line3 = ""
        else:
            core = [p for p in ("auto", "daily", "nano-solo", "gvs5h-nano-swarm32k", "gvs5h-nano-audit", "home-race") if p in p_names or p in ("auto", "daily")]
            line3 = f"presets={','.join(core)} (+{max(0, len(p_names) - len(core))})" if p_names else ""
        return _truncate_compact("\n".join(x for x in (line1, line2, line3) if x), max_chars)

    if tool_name in ("run_command", "run_python"):
        hdr = [f"rc={result_obj.get('returncode', 0)}"]
        if result_obj.get("elapsed_s") is not None:
            hdr.append(f"t={result_obj['elapsed_s']}s")
        if result_obj.get("timed_out"):
            hdr.append("timeout=1")
        if result_obj.get("cancelled"):
            hdr.append("cancel=1")
        touched = result_obj.get("touched_files") or result_obj.get("touched")
        if touched:
            hdr.append("touched=" + ",".join(str(x) for x in touched[:12]))
        out = str(result_obj.get("output") or result_obj.get("stdout") or "").strip()
        if not out and result_obj.get("stderr"):
            out = str(result_obj["stderr"]).strip()
        body = " ".join(hdr) + (f"\n{out}" if out else "")
        return _truncate_compact(body, max_chars)

    if tool_name == "read_file":
        hdr = f"{result_obj.get('path', '')} {result_obj.get('start_line', 1)}-{result_obj.get('end_line', 0)}/{result_obj.get('total_lines', 0)}"
        content = str(result_obj.get("content") or "")
        return _truncate_compact(f"{hdr}\n{content}" if content else hdr, max_chars)

    if tool_name == "list_files":
        files = result_obj.get("files") or []
        hdr = f"n={len(files)}" + (" trunc=1" if result_obj.get("truncated") else "")
        return _truncate_compact(hdr + ("\n" + "\n".join(str(f) for f in files) if files else ""), max_chars)

    if tool_name == "search_text":
        matches = result_obj.get("matches") or []
        hdr = f"n={len(matches)}" + (" trunc=1" if result_obj.get("truncated") else "")
        return _truncate_compact(hdr + ("\n" + "\n".join(str(m) for m in matches) if matches else ""), max_chars)

    if tool_name == "swarm_explore":
        hdr = f"ok={result_obj.get('succeeded', 0)}/{result_obj.get('total', 0)} t={result_obj.get('elapsed_s', 0)}s"
        chunks = [hdr]
        for r in result_obj.get("results") or []:
            if not isinstance(r, dict):
                continue
            status = "ok" if r.get("ok") else f"err:{r.get('error', 'fail')}"
            chunks.append(f"@{r.get('id', '?')} {r.get('model', '?')} {status} tc={r.get('tool_calls', 0)} {r.get('elapsed_s', 0)}s")
            ans = str(r.get("answer") or "").strip()
            if ans:
                chunks.append(ans)
        return _truncate_compact("\n".join(chunks), max_chars)

    if tool_name == "triage_task":
        parts = [f"tier={result_obj.get('tier', '-')}"]
        if result_obj.get("elapsed_s") is not None:
            parts.append(f"t={result_obj['elapsed_s']}s")
        if result_obj.get("reason"):
            parts.append(f"reason={result_obj['reason']}")
        return _truncate_compact(" ".join(parts), max_chars)

    if tool_name == "gvs5h_solve":
        ver = result_obj.get("verify") or {}
        hdr = [
            f"pass={1 if result_obj.get('passed') else 0}",
            f"preset={result_obj.get('preset', '-')}",
            f"m={result_obj.get('primary_model', '-')}",
            f"t={result_obj.get('elapsed_s', 0)}s",
            f"calls={result_obj.get('calls', 0)}",
        ]
        if ver.get("ran"):
            hdr.append(f"rc={ver.get('returncode', 0)}")
        files = result_obj.get("files_written") or []
        if files:
            hdr.append("files=" + ",".join(str(x) for x in files[:10]))
        if result_obj.get("artifact_dir"):
            hdr.append(f"art={result_obj['artifact_dir']}")
        chunks = [" ".join(hdr)]
        if ver.get("output"):
            chunks.append("[verify]\n" + str(ver["output"]).strip())
        if result_obj.get("notes_tail"):
            chunks.append("[notes]\n" + str(result_obj["notes_tail"]).strip())
        if result_obj.get("final_text"):
            chunks.append("[out]\n" + str(result_obj["final_text"]).strip())
        return _truncate_compact("\n".join(chunks), max_chars)

    if tool_name == "gvs5h_batch":
        items = result_obj.get("results") or []
        passed_n = sum(1 for r in items if isinstance(r, dict) and r.get("passed"))
        chunks = [f"pass={passed_n}/{len(items)} t={result_obj.get('elapsed_s', 0)}s"]
        for r in items:
            if not isinstance(r, dict):
                continue
            fl = ",".join(str(x) for x in (r.get("files_written") or [])[:5])
            row = f"{r.get('task_id', '?')} {'ok' if r.get('passed') else 'fail'} m={r.get('primary_model', '-')} {r.get('elapsed_s', 0)}s rc={r.get('verify_rc', '-')}"
            if fl:
                row += f" files={fl}"
            if not r.get("passed") and r.get("artifact_dir"):
                row += f" art={r['artifact_dir']}"
            chunks.append(row)
            if not r.get("passed") and r.get("verify_tail"):
                chunks.append(str(r["verify_tail"]).strip())
        return _truncate_compact("\n".join(chunks), max_chars)

    slim = {k: v for k, v in result_obj.items() if v not in (None, "", False, [], {})}
    return _truncate_compact(json.dumps(slim, ensure_ascii=False, separators=(",", ":")), max_chars)


def _tool_title(name: str, args: dict[str, Any]) -> str:
    if name == "read_file":
        return f"read_file: {args.get('path', '')}"[:140]
    if name == "list_files":
        return f"list_files: {args.get('subdir', '.')}"[:140]
    if name == "search_text":
        return f"search_text: {args.get('pattern', '')}"[:140]
    if name == "run_command":
        return f"run_command: {args.get('command', '')}"[:140]
    if name == "run_python":
        first = ((str(args.get("code") or "")).strip().splitlines() or [""])[0]
        return f"run_python: {first}"[:140]
    if name == "gvs5h_solve":
        preset = args.get("preset") or "active"
        files = args.get("output_files") or []
        fstr = ", ".join(str(x) for x in files[:3]) if isinstance(files, list) else str(files)
        return f"gvs5h_solve ({preset}): {fstr or str(args.get('task', ''))[:80]}"[:140]
    if name == "gvs5h_batch":
        n = len(args.get("tasks") or []) if isinstance(args.get("tasks"), list) else 0
        preset = args.get("preset") or "active"
        return f"gvs5h_batch ({preset}): {n} task(s)"[:140]
    if name == "swarm_explore":
        n = len(args.get("tasks") or []) if isinstance(args.get("tasks"), list) else 0
        return f"swarm_explore (M5 Pro + 1x 3080 1M): {n} angle(s)"[:140]
    if name == "ps5lm_watch":
        hrs = f" {args.get('hours', 3)}h" if args.get("action") == "pause" else ""
        return f"ps5lm_watch: {args.get('action', 'status')}{hrs}"[:140]
    if name == "triage_task":
        return f"triage_task (PS5 jev-decision): {str(args.get('task', ''))[:80]}"[:140]
    return name


_WORK_TYPE_HINTS: dict[str, str] = {
    "quick_chat": (
        "Answer directly or run a quick inspection tool. Do NOT invoke gvs5h_solve/gvs5h_batch unless real file edits are needed."
    ),
    "research": (
        "Use `swarm_explore` to fan out 2-4 parallel tool-equipped sub-agents across available M5 Pro + RTX 3080 slots "
        "to gather evidence concurrently, then synthesize the findings."
    ),
    "single_code": (
        "Identify exact `output_files`, relevant `context_files`, and a concrete `verify_cmd`, then delegate the edit/fix "
        "to `gvs5h_solve` rather than hacking large inline scripts in `run_command`."
    ),
    "hard_reasoning": (
        "Use `swarm_explore` first if evidence is missing, then delegate verified coding/crypto/RE work to `gvs5h_solve` "
        "(which escalates through Mistral 5 Nano `gvs5h-nano-swarm32k` / `nano-solo` when in Auto mode)."
    ),
    "bulk_batch": (
        "Split independent files/subtasks and dispatch them in parallel via `gvs5h_batch` across all available cluster slots."
    ),
}


def _text_chars(messages: list[dict[str, Any]] | None) -> int:
    """Text size of a chat. An image costs ~1500 tokens whatever its file size, so its base64 must not count as text."""
    return sum(len(extract_text_and_media(m.get("content"))[0]) for m in messages or [])


def _triage_prompt_route(
    sid: str,
    s: dict[str, Any],
    user_text: str,
    *,
    needs_vision: bool = False,
    needs_video: bool = False,
) -> tuple[str, dict[str, Any], str]:
    """Fast (~100ms) PS5 jev-decision turn classifier + live cluster availability offload router."""
    clean = _T3_INSTR_RE.sub("", user_text or "").strip()
    cluster = _poll_cluster_availability()
    preset = s["preset"]
    if served.discovered(cfg := load_config()):
        cls = classify_work_ps5(clean, prompt_chars=max(len(clean), _text_chars(s.get("messages"))), use_remote=False,
                                 catalog=served.catalog(cfg))
        route = served.route(cfg, preset, cls, needs_vision=needs_vision, needs_video=needs_video)
        return route["orchestrator_model"], route, ""

    if preset in DEEPSEEK_PRESETS:
        cat = get_catalog()
        r4_avail = bool((cluster.get("rtx4090") or {}).get("available", True))
        r3_front = next(
            (mid for mid, rec in cat.all_models().items() if rec.get("node") == "rtx3080" and int(rec.get("rank") or 0) >= 4),
            "",
        )
        r3_def_m = cat.default_model_for_node("rtx3080")
        r3_raw_avail = bool((cluster.get("rtx3080") or {}).get("available", True))
        r3_avail = bool(
            r3_raw_avail
            and not _is_3080_unknown_or_busy_legacy(cluster)
            and not all(
                _node_lease_blocks_model(cluster, "rtx3080", mid)
                for mid, rec in cat.all_models().items()
                if rec.get("node") == "rtx3080" and rec.get("kind") not in ("auto", "jev")
            )
        )
        r3_front_ok = bool(r3_avail and r3_front and not _node_lease_blocks_model(cluster, "rtx3080", r3_front))
        m5_avail = _is_m5_usable(cluster)
        ds_model = _deepseek_model()
        total_c = max(len(clean), _text_chars(s.get("messages")))
        ds_unavail = False
        # Follow-ups replay images from earlier turns, even when the new prompt is text.
        needs_vision = needs_vision or any(
            extract_text_and_media(m.get("content"))[1] for m in s.get("messages", [])
        )
        if r4_avail:
            # Opus B3: DeepSeek has supports_tools=false, so orchestrate ACP turns from a tool-capable non-4090
            # helper (3080/M5) to keep DeepSeek warm on the 4090 AND allow read_file/gvs5h_solve tool calls!
            # If no helper is online, allow direct_solve kickoff to gvs5h-overnight for coding prompts.
            if needs_vision and cat.supports_modalities(ds_model, {"image"}):
                orch_m = ds_model
            elif r3_avail or m5_avail:
                orch_m = pick_3080_orchestrator_model(cluster, preset, prompt_chars=total_c, needs_vision=needs_vision)
                if not cat.supports_tools(orch_m) or cat.node_of(orch_m) == "rtx4090":
                    orch_m = cat.default_model_for_node("m5_pro") if m5_avail else ds_model
            else:
                orch_m = ds_model
            solve_p = preset
            batch_p = "auto"
            excl_ds: list[str] = []
            summary = f"[{preset}] orch={orch_m} -> 4090={ds_model}(1M pinned KV) + M5 1M Qwen4 + pinned 3080 frontier auditor"
        else:
            # 4090 gaming/offline -> offload cleanly instead of 4-hour gateway HOLD!
            excl_ds = [f"4090({(cluster.get('rtx4090') or {}).get('state') or 'unavailable'})"]
            r3_front_chars = int(cat.ctx_of(r3_front, 1048576) * 2.4) if r3_front else 0
            if r3_front_ok and total_c <= r3_front_chars:
                orch_m = r3_front
                solve_p = "gvs5h-offload-nano" if m5_avail else "nano-3080-solo"
                batch_p = "offload-batch-32k" if m5_avail else "3080-only"
                summary = f"[{preset}] 4090 unavailable -> offloaded to {orch_m} ({solve_p})"
            elif m5_avail:
                orch_m = cat.default_model_for_node("m5_pro")
                solve_p = "gvs5h-offload" if (r3_avail and not _node_lease_blocks_model(cluster, "rtx3080", r3_def_m)) else "mbp-1m"
                batch_p = "mbp-1m"
                summary = f"[{preset}] 4090 unavailable -> offloaded to M5 Pro 1M ({solve_p})"
            elif r3_avail and not _node_lease_blocks_model(cluster, "rtx3080", r3_def_m):
                orch_m = r3_def_m
                solve_p = "3080-only"
                batch_p = "3080-only"
                summary = f"[{preset}] 4090 unavailable -> offloaded to {orch_m} ({solve_p})"
            else:
                orch_m = ds_model
                solve_p = preset
                batch_p = "auto"
                ds_unavail = True
                summary = f"[{preset}] 4090 unavailable and no eligible helpers online -> unavailable"
        # Astra #3: Explicit overnight with unsupported media (video/image) returns clean unavailable rather than HTTP 400!
        if (needs_video and "video" not in cat.modalities_of(orch_m)) or (needs_vision and "image" not in cat.modalities_of(orch_m)):
            ds_unavail = True
        _notify(
            sid,
            {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": summary + "\n"},
            },
        )
        route = {
            "mode": preset,
            "orchestrator_model": orch_m,
            "solve_preset": solve_p,
            "batch_preset": batch_p,
            "direct_solve": bool(not cat.supports_tools(orch_m) and clean and not needs_vision and not needs_video),
            "unavailable": ds_unavail,
            "tooling_domain": "none",
            "tool_mode": "python",
            "excluded": excl_ds,
            "cluster": cluster,
            "work_type": "hard_reasoning",
            "summary": summary,
        }
        return orch_m, route, ""

    if not clean and not needs_vision and not needs_video:
        base_model = orchestrator_model_for_preset(preset)
        return base_model, {"cluster": cluster, "solve_preset": preset, "batch_preset": preset, "excluded": []}, ""

    total_chars = max(len(clean), _text_chars(s.get("messages")))
    ps5_avail = bool((cluster.get("ps5") or {}).get("available", True))
    use_ps5 = ps5_avail and (
        preset not in ("auto", "daily")
        or _cluster_can_accept_mode(
            preset,
            cluster,
            needs_vision=needs_vision,
            needs_video=needs_video,
            prompt_chars=total_chars,
        )
    )
    cls = classify_work_ps5(clean, prompt_chars=total_chars, decision_fn=gateway_decision, use_remote=use_ps5)

    if preset in ("auto", "daily"):
        route = resolve_session_route(
            preset,
            cls,
            cluster,
            sticky_4090_tier=s.get("sticky_4090_tier"),
            prompt_chars=total_chars,
            needs_vision=needs_vision,
            needs_video=needs_video,
        )
        if route.get("sticky_4090_tier"):
            s["sticky_4090_tier"] = route["sticky_4090_tier"]
        _notify(
            sid,
            {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": route["summary"] + "\n"},
            },
        )
        wt = route["work_type"]
        hint = _WORK_TYPE_HINTS.get(wt, "")
        hint_block = f"\n\nPS5 jev-decision routing: work_type={wt}, solve_preset={route['solve_preset']}, batch_preset={route['batch_preset']}. {hint}"
        return route["orchestrator_model"], route, hint_block

    # Legacy explicit preset: still apply PS5 hint + catalog-driven automatic offload if target GPU is gaming/offline
    cat = get_catalog()
    m4090_def = cat.default_model_for_node("rtx4090")
    m3080_def = cat.default_model_for_node("rtx3080")
    m5_def = cat.default_model_for_node("m5_pro")
    base_model = orchestrator_model_for_preset(preset)
    excluded: list[str] = []
    if is_4090_model(base_model) and not (cluster.get("rtx4090") or {}).get("available", True):
        excluded.append(f"4090({cluster['rtx4090'].get('state')})")
        base_model = m5_def if (cluster.get("m5_pro") or {}).get("available", True) else m3080_def
    elif is_3080_model(base_model) and not (cluster.get("rtx3080") or {}).get("available", True):
        excluded.append(f"3080({cluster['rtx3080'].get('state')})")
        base_model = m5_def if (cluster.get("m5_pro") or {}).get("available", True) else m4090_def
    elif is_m5_model(base_model) and not (cluster.get("m5_pro") or {}).get("available", True):
        excluded.append("M5(low_ram)")
        base_model = m4090_def if (cluster.get("rtx4090") or {}).get("available", True) else m3080_def

    wt = cls["work_type"]
    dom = str(cls.get("tooling_domain") or "none")
    tm = str(cls.get("tool_mode") or "python")
    dom_s = f" tools={dom}" if dom != "none" else ""
    tm_s = f" tm={tm}"
    el = cls.get("elapsed_s")
    el_str = f" {el}s" if el is not None else ""
    excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
    summary = f"[ps5-auto] preset={preset} work={wt}{dom_s}{tm_s}{el_str}{excl_s} -> {base_model}"
    _notify(
        sid,
        {
            "sessionUpdate": "agent_thought_chunk",
            "content": {"type": "text", "text": summary + "\n"},
        },
    )
    route = {
        "mode": preset,
        "orchestrator_model": base_model,
        "solve_preset": preset,
        "batch_preset": preset,
        "tooling_domain": dom,
        "tool_mode": tm,
        "excluded": excluded,
        "cluster": cluster,
        "work_type": wt,
        "direct_solve": bool(cls.get("direct_solve")) and preset in LIVE_SOLVER_PRESETS and not needs_vision,
        "summary": summary,
    }
    hint = _WORK_TYPE_HINTS.get(wt, "")
    return base_model, route, f"\n\nPS5 jev-decision routing: work_type={wt}. {hint}"


def _handle_prompt(sid: str, params: dict[str, Any]) -> dict[str, Any]:
    s = _load_or_create_session(sid)
    if s["preset"] not in valid_preset_names():
        s["preset"] = DEFAULT_PRESET  # the gateway behind this session has other presets now
    user_text, image_parts = _extract_prompt_parts(params.get("prompt"))
    if not user_text and not image_parts:
        return {"stopReason": "end_turn"}

    with s["lock"]:
        cancel_ev: threading.Event = s["cancel_event"]
        cancel_ev.clear()
        if image_parts:
            content_blocks: list[dict[str, Any]] = []
            if user_text:
                content_blocks.append({"type": "text", "text": user_text})
            content_blocks.extend(image_parts)
            user_msg: dict[str, Any] = {"role": "user", "content": content_blocks}
        else:
            user_msg = {"role": "user", "content": user_text}
        s["messages"].append(user_msg)
        _strip_duplicate_t3_instructions(s["messages"])
        _persist_session(s)

        effort = s["effort"] or default_effort_for_preset(s["preset"])
        has_video = any(
            isinstance(p, dict) and str(p.get("type") or "").lower() in ("video", "video_url", "input_video")
            for p in (image_parts or [])
        )
        has_image = any(
            isinstance(p, dict) and str(p.get("type") or "").lower() in ("image", "image_url", "input_image")
            for p in (image_parts or [])
        )
        model, turn_route, route_hint = _triage_prompt_route(
            sid, s, user_text, needs_vision=has_image, needs_video=has_video
        )
        if turn_route.get("unavailable"):
            # Astra #3: Remove the rejected media user_msg from session history so subsequent plain-text turns
            # on M5/3080 are NEVER polluted with stale video/image blocks and HTTP 400!
            if s["messages"] and s["messages"][-1] is user_msg:
                s["messages"].pop()
            req_kind = "video" if has_video else ("image" if has_image else "this request")
            when = "a machine with such a model" if served.discovered(load_config()) else "the RTX 4090"
            unavail_msg = f"No online cluster model currently supports {req_kind} (try again when {when} is online)."
            _notify(
                sid,
                {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": unavail_msg}},
            )
            _persist_session(s)
            return {"stopReason": "end_turn"}
        turn_note = _build_turn_routing_note(s["cwd"], turn_route, route_hint)
        if turn_note:
            user_msg["_turn_note"] = turn_note
        s["_turn_route"] = turn_route
        _persist_session(s)
        sys_msg = {"role": "system", "content": _system_prompt(s, orch_model=model)}
        acp_session_hdr = f"acp-{_safe_sid(sid)}"

        # Live stagnation tracker + PS5 jev-decision progress watchdog (no hardcoded round ceiling)
        seen_call_outs: set[tuple[str, str]] = set()
        tool_counts: dict[str, int] = {}
        recent_rounds: list[str] = []
        duplicate_hits = 0
        stall_streak = 0
        fail_streak = 0
        failed_solves = 0
        passed_solves = 0
        explore_since_solve = 0
        inspect_since_solve = 0
        deferred_solves = 0
        prev_template_sigs: set[str] = set()
        template_streak = 0
        nudges_sent = 0
        auto_continues = 0
        loop_retries = 0
        loop_retry_nudge = False
        last_wd_round = 0
        wrap_reason = ""
        clean_goal = _T3_INSTR_RE.sub("", user_text or "").strip()
        clean_goal = _RUNTIME_INFO_RE.sub("", clean_goal)
        clean_goal = _WORKSPACE_FOLDERS_RE.sub("", clean_goal)
        clean_goal = _USER_REQ_TAG_RE.sub("", clean_goal).strip()
        s["_last_user_text"] = clean_goal
        _record_user_directive(s, clean_goal)

        # PS5 direct-to-solver kickoff: skip the outer 3080/4090 orchestrator turn ONLY when the
        # resolved solve_preset is genuinely a solo live-solver preset (Gemini #4: never override explicit board/audit opt-ins!).
        live_set_now = _live_solver_presets()
        kickoff_preset = str(turn_route.get("solve_preset") or s.get("preset") or "")
        direct_eligible = (
            DIRECT_SOLVE_KICKOFF
            and bool(turn_route.get("direct_solve"))
            and not image_parts
            and bool(clean_goal)
            and (kickoff_preset in live_set_now or (kickoff_preset in DEEPSEEK_PRESETS and not get_catalog().supports_tools(model)))
            and bool((turn_route.get("cluster") or {}).get("rtx4090", {}).get("available", True))
        )
        if direct_eligible:
            kick_tcid = f"ps5_kickoff_{uuid.uuid4().hex[:8]}"
            _notify(
                sid,
                {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {
                        "type": "text",
                        "text": f"[ps5-kickoff] direct_solve=1 -> dispatching straight to live 4090 solver ({kickoff_preset}), keeping 3080/M5 free\n",
                    },
                },
            )
            _notify(
                sid,
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": kick_tcid,
                    "title": f"gvs5h_solve ({kickoff_preset})",
                    "kind": "edit",
                    "status": "in_progress",
                    "rawInput": {"task": clean_goal[:500], "preset": kickoff_preset},
                },
            )
            try:
                kres = _tool_gvs5h_solve(sid, s, kick_tcid, {"task": clean_goal, "preset": kickoff_preset})
            except Exception as exc:  # noqa: BLE001
                kres = {"error": str(exc)}
            if cancel_ev.is_set():
                _notify(
                    sid,
                    {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": kick_tcid,
                        "status": "failed",
                        "rawOutput": {"error": "cancelled"},
                    },
                )
                _persist_session(s)
                return {"stopReason": "cancelled"}
            k_ok = isinstance(kres, dict) and not kres.get("error") and bool(kres.get("passed"))
            _notify(
                sid,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": kick_tcid,
                    "status": "completed" if k_ok else "failed",
                    "rawOutput": kres,
                },
            )
            if k_ok:
                reply_text = str(kres.get("final_text") or kres.get("notes_tail") or "").strip()
                written = list(kres.get("files_written") or [])
                if not reply_text:
                    state_txt = "Completed" if kres.get("passed") else "Finished (unverified/failed)"
                    files_txt = f" Updated: {', '.join(written)}." if written else ""
                    reply_text = f"{state_txt} via {kres.get('preset') or kickoff_preset}.{files_txt}"
                _notify(
                    sid,
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": reply_text},
                    },
                )
                s["messages"].append({"role": "assistant", "content": reply_text})
                _persist_session(s)
                return {"stopReason": "end_turn"}

        round_idx = 0
        while True:
            if MAX_TOOL_ROUNDS > 0 and round_idx >= MAX_TOOL_ROUNDS:
                wrap_reason = f"reached the {MAX_TOOL_ROUNDS}-round tool limit for this turn"
                break
            round_idx += 1
            if cancel_ev.is_set():
                _persist_session(s)
                return {"stopReason": "cancelled"}

            # Follow any upward 4090 escalation made by gvs5h_solve so we reuse the warm Mistral 5 Nano model with zero swap-back
            if s.get("preset") == "auto" and isinstance(s.get("_turn_route"), dict):
                tr_model = s["_turn_route"].get("orchestrator_model")
                if tr_model and tr_model != model:
                    model = tr_model
                    sys_msg = {"role": "system", "content": _system_prompt(s, orch_model=model)}

            _maybe_compact_session(sid, s, model, sys_msg)
            req_messages = [sys_msg] + _trim_history_for_model(
                model,
                sys_msg,
                _render_messages_for_model(s["messages"], allowed_modalities=get_catalog().modalities_of(model)),
            )
            stream_extra_kwargs: dict[str, Any] = {}
            round_temp = 0.2
            if loop_retries:
                stream_extra_kwargs["judge"] = False      # the next yes would end the turn
            if loop_retry_nudge:
                loop_retry_nudge = False
                round_temp = 1.0
                stream_extra_kwargs["top_p"] = 0.95
                stream_extra_kwargs["presence_penalty"] = 0.5
                req_messages = req_messages + [
                    {
                        "role": "user",
                        "content": (
                            "Your previous attempt entered a degenerate repetition loop and was aborted. "
                            "Continue cleanly: either invoke a tool call or give a concise direct answer."
                        ),
                    }
                ]
            need_para_break = round_idx > 1 and any(
                m.get("role") == "assistant" and (m.get("content") or "").strip()
                for m in s["messages"][-6:]
            )
            para_emitted = False

            def _on_content(delta: str) -> None:
                nonlocal para_emitted
                if need_para_break and not para_emitted and delta:
                    para_emitted = True
                    if not delta.startswith("\n"):
                        delta = "\n\n" + delta
                _notify(
                    sid,
                    {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": delta}},
                )

            def _on_reasoning(delta: str) -> None:
                _notify(
                    sid,
                    {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": delta}},
                )

            # Opus N5 + Astra #3: Never send OpenAI tools to a model with supports_tools=false (e.g. deepseek-v4.1-flash)!
            cat_now = get_catalog()
            eff_tools = _tool_specs_for_preset(s.get("preset")) if cat_now.supports_tools(model) else None
            res = gateway_chat_stream(
                model,
                req_messages,
                tools=eff_tools,
                tool_choice="auto" if eff_tools else None,
                temperature=round_temp,
                reasoning_effort=effort,
                headers={
                    "x-session-id": acp_session_hdr,
                    "x-llm-flow-id": acp_session_hdr,
                    "x-client-request-id": f"{acp_session_hdr}:r{round_idx}",
                },
                on_content_delta=_on_content,
                on_reasoning_delta=_on_reasoning,
                cancel_event=cancel_ev,
                **stream_extra_kwargs,
            )

            if res.get("cancelled") or cancel_ev.is_set():
                if res.get("content"):
                    s["messages"].append({"role": "assistant", "content": res["content"]})
                _persist_session(s)
                return {"stopReason": "cancelled"}

            content = res.get("content") or ""
            tool_calls = list(res.get("tool_calls") or [])
            if not tool_calls and "<tool_call>" in content:
                content, tool_calls = extract_fallback_tool_calls(content)

            if res.get("loop_detected") and not tool_calls:
                ldetail = str(res.get("loop_detail") or "repetition")
                if loop_retries < 1:
                    loop_retries += 1
                    loop_retry_nudge = True
                    _notify(
                        sid,
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {
                                "type": "text",
                                "text": f"[loop-guard] aborted degenerate loop ({ldetail}) on {model}; retrying cleanly\n",
                            },
                        },
                    )
                    continue
                _notify(
                    sid,
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": f"\n\n[Aborted degenerate repetition loop ({ldetail}) on {model}. Reply to continue or switch presets.]",
                        },
                    },
                )
                _persist_session(s)
                return {"stopReason": "end_turn"}

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            s["messages"].append(assistant_msg)

            if not tool_calls:
                stripped = content.strip()
                if (
                    round_idx >= 2
                    and auto_continues < 1
                    and 0 < len(stripped) < 450
                    and _PREMATURE_NARRATION_RE.search(stripped)
                    and "?" not in stripped
                ):
                    auto_continues += 1
                    s["messages"].append(
                        {
                            "role": "user",
                            "_internal": True,
                            "content": (
                                "Continue autonomously: execute that next step with tools now instead of "
                                "stopping early to narrate it. Keep going until the full goal is verified."
                            ),
                        }
                    )
                    _persist_session(s)
                    continue
                _persist_session(s)
                return {"stopReason": "end_turn"}

            # Execute requested tool calls sequentially, emitting ACP tool_call / tool_call_update
            round_tags: list[str] = []
            round_novel = False
            round_any_ok = False
            round_dup_hit = False
            round_explored = False
            round_meta = False
            round_failed_solve = False
            round_called_solve = False
            round_template_sigs: set[str] = set()
            round_tmpl_tool = ""
            for tc_idx, tc in enumerate(tool_calls):
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "unknown")
                targs = parse_tool_arguments(fn.get("arguments"))
                tcid = str(tc.get("id") or f"tc_{uuid.uuid4().hex[:8]}")

                if cancel_ev.is_set():
                    for rem_tc in tool_calls[tc_idx:]:
                        rem_fn = rem_tc.get("function") or {}
                        rem_name = str(rem_fn.get("name") or "unknown")
                        rem_id = str(rem_tc.get("id") or f"tc_{uuid.uuid4().hex[:8]}")
                        s["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": rem_id,
                                "name": rem_name,
                                "content": "ERR:cancelled by user steering",
                            }
                        )
                    _persist_session(s)
                    return {"stopReason": "cancelled"}

                _notify(
                    sid,
                    {
                        "sessionUpdate": "tool_call",
                        "toolCallId": tcid,
                        "title": _tool_title(tname, targs),
                        "kind": TOOL_KINDS.get(tname, "other"),
                        "status": "in_progress",
                        "rawInput": targs,
                    },
                )

                ok, result_obj = _execute_tool(sid, s, tcid, tname, targs)
                if cancel_ev.is_set():
                    result_obj = dict(result_obj, cancelled=True)
                    ok = False
                result_str = format_tool_result_compact(tname, result_obj, max_chars=12000)

                _notify(
                    sid,
                    {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": tcid,
                        "status": "completed" if ok else "failed",
                        "rawOutput": result_obj,
                        "content": [
                            {
                                "type": "content",
                                "content": {"type": "text", "text": result_str[:4000]},
                            }
                        ],
                    },
                )

                s["messages"].append(
                    {
                        "role": "tool",
                        "tool_call_id": tcid,
                        "name": tname,
                        "content": result_str,
                    }
                )

                # Update live stagnation / duplicate telemetry
                tool_counts[tname] = tool_counts.get(tname, 0) + 1
                if tname == "read_file":
                    rp = str(targs.get("path") or "").strip()
                    if rp:
                        insp = list(s.get("inspected_files") or [])
                        if rp not in insp:
                            insp.append(rp)
                            s["inspected_files"] = insp[-40:]
                if tname in ("gvs5h_solve", "gvs5h_batch"):
                    round_called_solve = True
                effective_ok = ok
                if tname == "gvs5h_solve" and isinstance(result_obj, dict) and result_obj.get("passed") is False:
                    effective_ok = False
                    failed_solves += 1
                    round_failed_solve = True
                elif tname == "gvs5h_solve" and isinstance(result_obj, dict) and result_obj.get("passed") is True:
                    failed_solves = 0
                    passed_solves += 1
                    explore_since_solve = 0
                    seen_call_outs.clear()
                    duplicate_hits = 0
                    stall_streak = 0
                    template_streak = 0
                    prev_template_sigs.clear()
                    nudges_sent = 0
                elif tname == "gvs5h_batch" and isinstance(result_obj, dict) and isinstance(result_obj.get("results"), list):
                    b_items = result_obj["results"]
                    b_passed = sum(1 for r in b_items if isinstance(r, dict) and r.get("passed"))
                    if b_items and b_passed == 0:
                        effective_ok = False
                        failed_solves += 1
                        round_failed_solve = True
                    elif b_passed > 0:
                        failed_solves = 0
                        passed_solves += b_passed
                        explore_since_solve = 0
                        seen_call_outs.clear()
                        duplicate_hits = 0
                        stall_streak = 0
                        template_streak = 0
                        prev_template_sigs.clear()
                        nudges_sent = 0
                if effective_ok:
                    round_any_ok = True
                if tname == "swarm_explore":
                    round_explored = True
                    explore_since_solve += 1
                elif tname in ("cluster_status", "triage_task"):
                    round_meta = True
                call_sig = hashlib.sha1(
                    f"{tname}:{json.dumps(targs, sort_keys=True, ensure_ascii=False)}".encode("utf-8", errors="ignore")
                ).hexdigest()
                hdr_line, nl, body_rest = result_str.partition("\n")
                norm_out = re.sub(r"\s*\bt=\d+(?:\.\d+)?s\b", "", hdr_line) + nl + body_rest
                out_sig = hashlib.sha1(f"{tname}:{norm_out}".encode("utf-8", errors="ignore")).hexdigest()
                # Only an identical (call, semantic output) pair is a true no-op duplicate;
                # different commands returning rc=0 or re-running a test after edits with new output are progress.
                pair_sig = (call_sig, out_sig)
                is_dup = pair_sig in seen_call_outs
                if is_dup:
                    duplicate_hits += 1
                    round_dup_hit = True
                else:
                    round_novel = True
                seen_call_outs.add(pair_sig)
                if tname in ("run_command", "read_file"):
                    round_template_sigs.add(tool_template_signature(tname, targs))
                    round_tmpl_tool = tname
                tag_state = "ok" if effective_ok else ("fail" if ok else "err")
                round_tags.append(f"{tname}({tag_state},{len(result_str)}c{'*dup' if is_dup else ''})")

                if cancel_ev.is_set():
                    for rem_tc in tool_calls[tc_idx + 1:]:
                        rem_fn = rem_tc.get("function") or {}
                        rem_name = str(rem_fn.get("name") or "unknown")
                        rem_id = str(rem_tc.get("id") or f"tc_{uuid.uuid4().hex[:8]}")
                        s["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": rem_id,
                                "name": rem_name,
                                "content": "ERR:cancelled by user steering",
                            }
                        )
                    _persist_session(s)
                    return {"stopReason": "cancelled"}

            if round_called_solve:
                inspect_since_solve = 0
                deferred_solves = 0
                template_streak = 0
                prev_template_sigs.clear()
            else:
                inspect_since_solve += 1
                if len(round_template_sigs) == 1 and round_template_sigs == prev_template_sigs:
                    template_streak += 1
                elif len(round_template_sigs) == 1:
                    template_streak = 1
                    prev_template_sigs = set(round_template_sigs)
                else:
                    template_streak = 0
                    prev_template_sigs.clear()
                if template_streak >= 6 and (template_streak - 6) % 4 == 0 and s["messages"] and s["messages"][-1].get("role") == "tool":
                    s["messages"][-1]["content"] = (
                        str(s["messages"][-1].get("content") or "")
                        + f"\n[harness:batch] You ran {template_streak} consecutive near-identical {round_tmpl_tool} calls "
                        "differing only by numeric/hex parameters. Batch the remaining sweep, probe, or pagination "
                        "into ONE short Python/shell loop inside a single run_command (or dispatch gvs5h_solve) "
                        "instead of stepping one LLM round at a time."
                    )
                if content and _PROMISED_SOLVE_RE.search(content):
                    deferred_solves += 1
                    if deferred_solves >= 2 and s["messages"] and s["messages"][-1].get("role") == "tool":
                        s["messages"][-1]["content"] = (
                            str(s["messages"][-1].get("content") or "")
                            + "\n[harness:dispatch] You announced dispatching gvs5h_solve multiple times without calling it. "
                            "Workers inside gvs5h_solve already have read_file/run_python and receive context_files directly — "
                            "stop reading more files in the orchestrator and invoke gvs5h_solve NOW with output_files, context_files, and verify_cmd."
                        )

            recent_rounds.append(f"r{round_idx}:{','.join(round_tags)}")
            if len(recent_rounds) > 20:
                recent_rounds = recent_rounds[-20:]
            if round_novel:
                stall_streak = 0
            else:
                stall_streak += 1
            if round_any_ok:
                fail_streak = 0
            else:
                fail_streak += 1

            # 2a/2b: Consult PS5 jev-decision watchdog on stagnation signals or periodically (no hardcoded ceiling)
            meta_calls = tool_counts.get("cluster_status", 0) + tool_counts.get("triage_task", 0)
            turn_wt = str((s.get("_turn_route") or {}).get("work_type") or "")
            coding_inspect_stall = (
                not round_called_solve
                and turn_wt in ("single_code", "hard_reasoning", "bulk_batch")
                and inspect_since_solve >= 8
                and (inspect_since_solve - 8) % 4 == 0
            )
            anomaly_trigger = (
                (round_dup_hit and (duplicate_hits >= 3 or stall_streak >= 2))
                or (round_explored and explore_since_solve >= 4)
                or (round_meta and meta_calls >= 3 and passed_solves == 0)
                or (round_failed_solve and failed_solves >= 2)
                or (not round_called_solve and deferred_solves >= 2)
                or (not round_called_solve and template_streak >= 10 and (template_streak - 10) % 4 == 0)
                or coding_inspect_stall
                or fail_streak >= 4
            )
            periodic_trigger = round_idx >= 14 and (round_idx - last_wd_round) >= 8
            if anomaly_trigger or periodic_trigger:
                last_wd_round = round_idx
                turn_cluster = (s.get("_turn_route") or {}).get("cluster") or {}
                ps5_avail = bool((turn_cluster.get("ps5") or {}).get("available", True))
                wd = evaluate_turn_progress_ps5(
                    clean_goal,
                    round_idx=round_idx,
                    tool_counts=tool_counts,
                    recent_rounds=recent_rounds,
                    duplicate_hits=duplicate_hits,
                    stall_streak=stall_streak,
                    fail_streak=fail_streak,
                    failed_solves=failed_solves,
                    inspect_since_solve=inspect_since_solve,
                    deferred_solves=deferred_solves,
                    template_streak=template_streak,
                    nudges_sent=nudges_sent,
                    decision_fn=gateway_decision if ps5_avail else (lambda *a, **kw: {}),
                )
                wd_action = wd["action"]
                wd_reason = wd["reason"]
                # Always give at least 1 nudge before force_wrap can terminate an active turn
                if wd_action == "force_wrap" and nudges_sent < 1:
                    wd_action = "nudge_synthesize"
                if wd_action == "nudge_synthesize" and nudges_sent >= 2:
                    wd_action = "force_wrap"
                if wd_action in ("nudge_synthesize", "force_wrap"):
                    el = f" {wd['elapsed_s']}s" if wd.get("elapsed_s") is not None else ""
                    _notify(
                        sid,
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {
                                "type": "text",
                                "text": f"[ps5-watchdog:{wd['source']}] r{round_idx} -> {wd_action} ({wd_reason}){el}\n",
                            },
                        },
                    )
                if wd_action == "nudge_synthesize":
                    nudges_sent += 1
                    if failed_solves >= 2:
                        nudge_line = (
                            f"\n[watchdog:nudge reason={wd_reason}] {failed_solves} consecutive gvs5h_solve runs failed verification. "
                            "Inspect art=<artifact_dir> and test verify_cmd/returncode directly before launching another solve, "
                            "or report the blocker clearly to the user."
                        )
                    else:
                        nudge_line = (
                            f"\n[watchdog:nudge reason={wd_reason}] Stop repeating tools or re-exploring. "
                            "Either call gvs5h_solve with concrete output_files+verify_cmd, or synthesize "
                            "your verified findings and answer the user now."
                        )
                    if s["messages"] and s["messages"][-1].get("role") == "tool":
                        s["messages"][-1]["content"] = str(s["messages"][-1].get("content") or "") + nudge_line
                elif wd_action == "force_wrap":
                    wrap_reason = f"the PS5 progress watchdog paused tool execution after {round_idx} rounds ({wd_reason})"
                    _persist_session(s)
                    break

            _persist_session(s)

        # Safety cap or PS5 watchdog wrap-up: run one final tool-less summary turn instead of stopping abruptly
        if not wrap_reason:
            wrap_reason = f"reached the {MAX_TOOL_ROUNDS}-round tool limit for this turn"
        wrap_prompt = {
            "role": "user",
            "content": (
                f"You stopped tool execution because {wrap_reason}. "
                "Do not call any more tools. Give a concise summary of everything found/done so far, "
                "what remains, and the concrete next step if the user wants you to continue."
            ),
        }
        req_messages = [sys_msg] + _trim_history_for_model(
            model,
            sys_msg,
            _render_messages_for_model(s["messages"], allowed_modalities=get_catalog().modalities_of(model)),
        ) + [wrap_prompt]
        wrap_emitted = False

        def _on_wrap_content(delta: str) -> None:
            nonlocal wrap_emitted
            if not wrap_emitted and delta:
                wrap_emitted = True
                if not delta.startswith("\n"):
                    delta = "\n\n" + delta
            _notify(
                sid,
                {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": delta}},
            )

        wrap_effort = wrap_up_effort(effort)
        wrap_res = gateway_chat_stream(
            model,
            req_messages,
            tools=None,
            temperature=0.2,
            reasoning_effort=wrap_effort,
            headers={
                "x-session-id": acp_session_hdr,
                "x-llm-flow-id": acp_session_hdr,
                "x-client-request-id": f"{acp_session_hdr}:wrap",
            },
            on_content_delta=_on_wrap_content,
            cancel_event=cancel_ev,
        )
        wrap_text = (wrap_res.get("content") or "").strip()
        if wrap_text:
            s["messages"].append({"role": "assistant", "content": wrap_text})
        else:
            _notify(
                sid,
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"\n\n[Paused tool execution ({wrap_reason}). Reply to continue.]"},
                },
            )
        _persist_session(s)
        return {"stopReason": "end_turn"}


def _replay_session(sid: str) -> None:
    s = _load_or_create_session(sid)
    for m in s.get("messages") or []:
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        kind = "user_message_chunk" if role == "user" else "agent_message_chunk"
        _notify(sid, {"sessionUpdate": kind, "content": {"type": "text", "text": content}})


def handle_message(msg: dict[str, Any]) -> None:
    method = msg.get("method")
    params = msg.get("params") or {}
    mid = msg.get("id")

    if method is None:
        return

    try:
        if method == "initialize":
            result: Any = {
                "protocolVersion": 1,
                "agentInfo": {"name": "gvs5h-local-acp", "version": "0.1.0"},
                "agentCapabilities": {
                    "loadSession": True,
                    "promptCapabilities": {"embeddedContext": True, "image": True},
                },
                "authMethods": [],
            }
        elif method == "session/new":
            sid = f"gvs5h-{uuid.uuid4().hex[:12]}"
            s = _load_or_create_session(sid, cwd=params.get("cwd"))
            _persist_session(s)
            result = {"sessionId": sid, "configOptions": config_options(sid)}
        elif method in ("session/load", "session/resume"):
            sid = params.get("sessionId")
            if not sid:
                raise RpcError(-32602, "sessionId is required")
            s = _load_or_create_session(str(sid), cwd=params.get("cwd"))
            if method == "session/load":
                _replay_session(s["id"])
            result = {"configOptions": config_options(s["id"])}
        elif method == "session/set_config_option":
            sid = params.get("sessionId")
            if not sid:
                raise RpcError(-32602, "sessionId is required")
            s = _load_or_create_session(str(sid))
            cid = params.get("configId")
            val = params.get("value")
            if cid == "model":
                if val not in valid_preset_names():
                    raise RpcError(-32602, f"Invalid preset/model: {val}")
                if str(val) != s["preset"]:
                    s["sticky_4090_tier"] = None
                s["preset"] = str(val)
            elif cid == "reasoning_effort":
                norm_val = normalize_acp_effort(val)
                if norm_val is None:
                    raise RpcError(-32602, f"Invalid reasoning_effort: {val} (expected one of {', '.join(EFFORTS)})")
                s["effort"] = norm_val
            else:
                raise RpcError(-32602, f"Unknown configId: {cid}")
            _persist_session(s)
            result = {"configOptions": config_options(s["id"])}
        elif method == "session/set_model":
            sid = params.get("sessionId")
            if not sid:
                raise RpcError(-32602, "sessionId is required")
            s = _load_or_create_session(str(sid))
            mid_val = params.get("modelId")
            if mid_val in valid_preset_names():
                if str(mid_val) != s["preset"]:
                    s["sticky_4090_tier"] = None
                s["preset"] = str(mid_val)
                _persist_session(s)
            result = {}
        elif method == "session/prompt":
            sid = params.get("sessionId")
            if not sid:
                raise RpcError(-32602, "sessionId is required")
            result = _handle_prompt(str(sid), params)
        elif method == "session/cancel":
            sid = params.get("sessionId")
            with _SESSIONS_LOCK:
                s = _SESSIONS.get(str(sid)) if sid else None
            if s is not None:
                s["cancel_event"].set()
                proc = s.get("active_proc")
                if proc is not None:
                    try:
                        kill_process_tree(proc, pgid=proc.pid, grace_s=0.1)
                    except Exception:
                        pass
            if mid is not None:
                _send({"id": mid, "result": {}})
            return
        elif method == "authenticate":
            result = {}
        else:
            if mid is not None:
                _send({"id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}})
            return

        if mid is not None:
            _send({"id": mid, "result": result})
    except RpcError as e:
        _log(method, "rejected:", e)
        if mid is not None:
            _send({"id": mid, "error": {"code": e.code, "message": str(e)[:500]}})
    except Exception as e:  # noqa: BLE001
        _log(method, "failed:", e)
        if mid is not None:
            _send({"id": mid, "error": {"code": -32603, "message": str(e)[:500]}})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    if "--check" in sys.argv:
        gw = check_gateway_health()
        out = {"gateway": gw}
        if not served.discovered(load_config()):
            ok, mac = check_mac_resources()
            out["mac_m5"] = {"ok": ok, **mac}
        print(json.dumps({**out, "presets": [k for k, _ in preset_options()]}, indent=2))
        return

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("method") in ("session/prompt", "session/new", "session/load", "session/resume"):
            threading.Thread(target=handle_message, args=(msg,), daemon=True).start()
        else:
            handle_message(msg)


if __name__ == "__main__":
    main()
