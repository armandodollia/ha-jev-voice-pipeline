"""PS5 jev-decision smart cluster router for Auto and Daily modes with automatic GPU offload."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .gateway import fetch_cluster_availability, gateway_decision
from .presets import load_config
from .tooling import TOOLING_DOMAINS

WORK_TYPES = ("quick_chat", "research", "single_code", "hard_reasoning", "bulk_batch")
TOOL_MODES = ("none", "python", "standard")
BOARD_MODES = ("off", "peer_board", "file_shelf_only")
WATCHDOG_ACTIONS = ("continue", "nudge_synthesize", "force_wrap")
WATCHDOG_REASONS = ("making_progress", "repeating_tools", "over_exploring", "stuck_errors", "ready_to_answer")

_TIER_RANK = {"home": 1, "swarm": 2, "glimmer": 3, "apex": 4}

_FORCE_APEX_RE = re.compile(
    r"\b(?:use\s+(?:95b|nano|mistral|apex|frontier|125b)|95b|125b|mistral\s*5|mistral5[- ]nano|nano[- ]solo|gvs5h[- ]nano)\b",
    re.IGNORECASE,
)
_FORCE_AUDIT_RE = re.compile(
    r"\b(?:nano[- ]audit|gvs5h[- ]nano[- ]audit|white[- ]?box\s+audit|adversarial\s+audit)\b",
    re.IGNORECASE,
)
_FORCE_BATCH_RE = re.compile(
    r"\b(?:cascade[- ]?(?:fast[- ]?22|32|28[- ]?32k|8|glimmer[- ]?(?:8|22))|(?:22|27|31)[- ]?slot|bulk\s+batch|batch\s+of\s+\d+|gvs5h[_-]batch)\b",
    re.IGNORECASE,
)
_SWARM_EXPLORE_RE = re.compile(r"\bswarm[_ ]explore\b", re.IGNORECASE)
_NON_DIRECT_KICKOFF_RE = re.compile(
    r"\b(cluster_status|triage_task|gvs5h_batch|t3_thread_|ps5lm_watch)\b",
    re.IGNORECASE,
)
_FORCE_BOARD_RE = re.compile(
    r"\b(?:use\s+(?:the\s+)?board|swarm[- ]?board|peer[- ]?board|daily[- ]board|micro[- ]board|nano[- ]board|peer\s+cross[- ]?test|cross[- ]?check\s+with\s+peers)\b",
    re.IGNORECASE,
)
_DISABLE_BOARD_RE = re.compile(
    r"\b(?:no\s+board|disable\s+board|without\s+(?:a\s+)?board|skip\s+board|board\s*=\s*off)\b",
    re.IGNORECASE,
)
_SHARED_DISCOVERY_RE = re.compile(
    r"\b(?:shared\s+(?:shelf|discover|notes|struct)|sibling\s+functions|firmware\s+(?:map|mapping|re)|rea\s+firmware|multi[- ]file\s+refactor)\b",
    re.IGNORECASE,
)

# Apex = Mistral 5 Nano 95B-A7B Uncensored MXFP4 (mistral5-nano, 512K fast / auto-1M, xhigh/max, 1-slot on 4090):
# verified 76/76 (100%) solo on Suite 4 Hardcore and 80/80 (100%) with 5-peer 32K test swarm on Suite 6 Frontier Extreme.
# Glimmer = Meta Muse Glimmer 1.5 30B Heretic NVFP4 (muse-glimmer-1.5, 8x 512K / auto-1M, DFlash-2 spec=16, vision+video):
# mid-tier dense 30B solver between 35B Qwen4 and 95B Mistral 5 Nano (3.1x fewer thinking tokens than Qwen4, 384 t/s struct).
APEX_MODEL = "mistral5-nano"
NANO_MODEL = "mistral5-nano"
NANO_1M_MODEL = "mistral5-nano-1m"
NANO_VISION_MODEL = "mistral5-nano-vision"
GLIMMER_MODEL = "muse-glimmer-1.5"
GLIMMER_1M_MODEL = "muse-glimmer-1.5-1m"
GLIMMER_SWARM_MODEL = "muse-glimmer-1.5-swarm"
DEEPSEEK_MODEL = "deepseek-v4.1-flash"
_FORCE_NANO_RE = re.compile(r"\b(?:use\s+(?:95b|nano|mistral|apex|frontier)|95b|mistral\s*5|mistral5[- ]nano|nano[- ]solo|gvs5h[- ]nano)\b", re.IGNORECASE)
_FORCE_GLIMMER_RE = re.compile(
    r"\b(?:use\s+(?:muse|glimmer)|muse[- ]?glimmer|glimmer[- ]?1\.5|glimmer[- ]?solo|gvs5h[- ]glimmer|cascade[- ]glimmer)\b",
    re.IGNORECASE,
)

# Per-slot input char thresholds leaving comfortable headroom for thinking + output tokens:
# - 16K micro tier (GVS5H_WORKER_TOOLS=0): <= 20K chars (22x 4090 + 1x M5 + 8x 3080 micro; Basalt max-running=22)
# - 32K swarm tier: <= 56K chars (22x 4090 + 1x M5 + 4x 3080 32K)
MICRO_16K_PROMPT_CHARS = 20000
SWARM_32K_PROMPT_CHARS = 56000


AUTO_BATCH_DEFAULTS: dict[str, Any] = {
    "compact_chars": MICRO_16K_PROMPT_CHARS,
    "mid_chars": SWARM_32K_PROMPT_CHARS,
    "compact_verified": "cascade-fast-22",
    "compact": "cascade-32",
    "mid": "cascade-28-32k",
    "large": "cascade-8",
}


def auto_batch_table() -> dict[str, Any]:
    """Auto batch routing table: presets.json "auto_batch" over AUTO_BATCH_DEFAULTS.

    A preset name the loaded presets don't define falls back to the default name.
    """
    table = dict(AUTO_BATCH_DEFAULTS)
    try:
        cfg = load_config()
    except Exception:
        return table
    raw = cfg.get("auto_batch")
    presets = cfg.get("presets") or {}
    if isinstance(raw, dict):
        for k, default in AUTO_BATCH_DEFAULTS.items():
            v = raw.get(k)
            if v is None:
                continue
            if isinstance(default, int):
                try:
                    table[k] = int(v)
                except (TypeError, ValueError):
                    pass
            elif isinstance(v, str) and v.strip() and (not presets or v.strip() in presets):
                table[k] = v.strip()
    return table


def _worker_tools_off_env() -> bool:
    return os.environ.get("GVS5H_WORKER_TOOLS", "auto").strip().lower() in ("0", "false", "no", "off", "none")


def resolve_worker_tool_mode(
    requested_mode: str | None = None,
    *,
    model: str | None = None,
    env_override: str | None = None,
    work_type: str | None = None,
    tooling_domain: str | None = None,
) -> str:
    """Resolve concrete worker execution mode: 'off', 'standard', or 'python'.

    Policy backed by live 3-node Qwen4 benchmarks (T1-T6 + S1-S3 22-service fanout) + PS5 15/15 test:
    - Explicit GVS5H_WORKER_TOOLS override ('0'/'off'/'none', '1'/'standard', 'python') always wins.
    - Default ('auto'): honors PS5/per-task `tool_mode` ('none' -> 'off', 'standard', 'python').
    - All 3 short-think Qwen4 nodes (RTX 4090 CodeAgent-v3, RTX 3080 CodeAgent-v3, and Apple M5 Pro
      Splash running ShortThink-CodeAgent-GSQ-RCO-GGUF with Splash effort/budget fixes) plus Mistral 5 Nano
      use 'python' (run_python + ws) when auto-selected: -30% to -46% prompt tokens and -18%
      completion tokens on workspace coding, and 5.9x-100x fewer prompt tokens on high-fanout work.
    """
    raw_env = (os.environ.get("GVS5H_WORKER_TOOLS", "auto") if env_override is None else env_override).strip().lower()
    if raw_env in ("0", "false", "no", "off", "none"):
        return "off"
    if raw_env in ("1", "true", "yes", "on", "standard"):
        return "standard"
    if raw_env in ("python", "codeact", "py"):
        return "python"

    # Auto mode (default)
    req = (requested_mode or "").strip().lower()
    if req in ("0", "off", "none"):
        return "off"
    if req == "standard":
        return "standard"
    return "python"


def is_4090_model(model: str | None) -> bool:
    m = (model or "").strip()
    return m in (
        "qwen4-35b-a3b",
        "qwen4-35b-a3b-uncensored",
        "qwen4-35b-a3b-swarm",
        "qwen4-35b-a3b-swarm-uncensored",
        "qwen4-35b-a3b-swarm-32k",
        "qwen4-35b-a3b-micro",
        "mistral5-nano",
        "mistral5-nano-1m",
        "mistral5-nano-vision",
        "muse-glimmer-1.5",
        "muse-glimmer-1.5-1m",
        "muse-glimmer-1.5-swarm",
        "deepseek-v4.1-flash",
    )


def is_3080_model(model: str | None) -> bool:
    m = (model or "").strip()
    return m in (
        "qwen4-3080",
        "qwen4-3080-256k",
        "qwen4-3080-swarm",
        "qwen4-3080-micro",
        "mistral5-3080",
        "gemma-3080",
    )


def is_m5_model(model: str | None) -> bool:
    return (model or "").strip() in (
        "qwen4-m5-pro",
        "qwen4-m5-pro-1m",
        "qwen4-m5-pro-512k",
        "qwen4-m5-pro-swarm",
        "qwen4-m5-pro-micro",
    )


def tier_for_4090_model(model: str | None) -> str | None:
    m = (model or "").strip()
    if m == "deepseek-v4.1-flash":
        return "deepseek"
    if m in ("mistral5-nano", "mistral5-nano-1m", "mistral5-nano-vision"):
        return "apex"
    if m in ("muse-glimmer-1.5", "muse-glimmer-1.5-1m", "muse-glimmer-1.5-swarm"):
        return "glimmer"
    if m in (
        "qwen4-35b-a3b-swarm",
        "qwen4-35b-a3b-swarm-uncensored",
        "qwen4-35b-a3b-swarm-32k",
        "qwen4-35b-a3b-micro",
    ):
        return "swarm"
    if m in ("qwen4-35b-a3b", "qwen4-35b-a3b-uncensored"):
        return "home"
    return None


def model_for_4090_tier(tier: str | None) -> str:
    if tier == "deepseek":
        return DEEPSEEK_MODEL
    if tier == "apex":
        return APEX_MODEL
    if tier == "glimmer":
        return GLIMMER_MODEL
    if tier == "swarm":
        return "qwen4-35b-a3b-swarm"
    return "qwen4-35b-a3b"


def pick_3080_orchestrator_model(
    cluster: dict[str, Any] | None,
    solve_preset: str = "",
    *,
    prompt_chars: int = 0,
    needs_vision: bool = False,
) -> str:
    """Choose a 3080 Qwen4 arm to orchestrate heavy 4090 Mistral sessions with zero 4090 KV eviction.

    Matches the preset's 3080 profile when possible so the 3080 avoids unnecessary profile swaps,
    and falls back cleanly to M5 Pro -> Mistral 5 Nano if the 3080 is gaming or offline.
    """
    c = cluster or {}
    r4 = c.get("rtx4090") or {}
    r3 = c.get("rtx3080") or {}
    m5 = c.get("m5_pro") or {}
    if needs_vision:
        if r4.get("available", True):
            return NANO_VISION_MODEL
        if m5.get("available", True):
            return "qwen4-m5-pro-1m"
        return "qwen4-3080"
    if r3.get("available", True):
        sp = (solve_preset or "").strip()
        if sp == "gvs5h-nano-board" or prompt_chars > 120000:
            return "qwen4-3080-256k"
        if sp in ("gvs5h-nano-swarm32k", "gvs5h-nano-audit") and prompt_chars <= 48000:
            return "qwen4-3080-swarm"
        active = str(r3.get("active_model") or "")
        if active in ("qwen4-3080", "qwen4-3080-256k"):
            return active
        if active == "qwen4-3080-swarm" and prompt_chars <= 48000:
            return active
        return "qwen4-3080"
    if m5.get("available", True):
        return "qwen4-m5-pro"
    return NANO_MODEL


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "y"):
            return True
        if low in ("false", "0", "no", "n"):
            return False
    return default


def _extract_decision_fields(out: Any) -> dict[str, Any]:
    """Extract fields from either direct dict or PS5LM /v1/decision decisions[0].fields format."""
    if not isinstance(out, dict):
        return {}
    if isinstance(out.get("work_type"), str) or isinstance(out.get("action"), str):
        return dict(out)
    for key in ("decisions", "results", "rows", "outputs"):
        arr = out.get(key)
        if isinstance(arr, list) and arr and isinstance(arr[0], dict):
            first = arr[0]
            extracted: dict[str, Any] = {}
            fields = first.get("fields")
            if isinstance(fields, dict):
                for fk, fv in fields.items():
                    extracted[fk] = fv.get("value") if isinstance(fv, dict) else fv
            for nested_key in ("output", "decision"):
                nested = first.get(nested_key)
                if isinstance(nested, dict):
                    for nk, nv in nested.items():
                        extracted.setdefault(nk, nv)
            for k in (
                "work_type",
                "needs_apex",
                "needs_125b",
                "needs_manager",
                "tooling_domain",
                "tool_mode",
                "board_mode",
                "action",
                "reason",
            ):
                if k in first and k not in extracted:
                    extracted[k] = first[k]
            if extracted:
                return extracted
    return {}


def evaluate_turn_progress_ps5(
    goal_text: str,
    *,
    round_idx: int,
    tool_counts: dict[str, int],
    recent_rounds: list[str],
    duplicate_hits: int = 0,
    stall_streak: int = 0,
    fail_streak: int = 0,
    failed_solves: int = 0,
    inspect_since_solve: int = 0,
    deferred_solves: int = 0,
    template_streak: int = 0,
    nudges_sent: int = 0,
    gate_model: str = "jev-decision",
    decision_fn: Any = None,
) -> dict[str, Any]:
    """Ask PS5 jev-decision (~100ms) whether an ongoing ACP tool loop is progressing or spinning.

    Replaces hardcoded round ceilings: genuinely progressing multi-step runs return 'continue',
    while spinning/repeating/over-exploring runs return 'nudge_synthesize' or 'force_wrap'.
    """
    explore_calls = int(tool_counts.get("swarm_explore", 0))
    solve_calls = int(tool_counts.get("gvs5h_solve", 0)) + int(tool_counts.get("gvs5h_batch", 0))
    meta_calls = int(tool_counts.get("cluster_status", 0)) + int(tool_counts.get("triage_task", 0))

    # Deterministic fallback when PS5 is offline/gaming or returns unparseable output
    spinning = (
        stall_streak >= 2
        or duplicate_hits >= 2
        or fail_streak >= 3
        or failed_solves >= 2
        or deferred_solves >= 2
        or template_streak >= 10
        or (inspect_since_solve >= 10 and solve_calls == 0)
        or (explore_calls >= 3 and solve_calls == 0)
        or (meta_calls >= 3 and solve_calls == 0)
    )
    if spinning:
        fb_reason = (
            "stuck_errors"
            if (failed_solves >= 2 or fail_streak >= 3)
            else ("repeating_tools" if (stall_streak >= 2 or duplicate_hits >= 2 or template_streak >= 10) else "over_exploring")
        )
        fb_action = "force_wrap" if nudges_sent >= 1 else "nudge_synthesize"
    else:
        fb_action = "continue"
        fb_reason = "making_progress"

    counts_kv = ",".join(f"{k}:{v}" for k, v in sorted(tool_counts.items()) if v)
    recent_blk = "\n".join(recent_rounds[-12:])
    telemetry = (
        f"goal={(goal_text or '').strip()[:240]}\n"
        f"r={round_idx} dup={duplicate_hits} stall={stall_streak} tmpl={template_streak} fail={fail_streak} fail_solves={failed_solves} "
        f"exp={explore_calls} ins={inspect_since_solve} def_solve={deferred_solves} solve={solve_calls} meta={meta_calls} nudges={nudges_sent}\n"
        f"counts={counts_kv}\n"
        f"recent:\n{recent_blk}"
    )

    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(WATCHDOG_ACTIONS)},
            "reason": {"type": "string", "enum": list(WATCHDOG_REASONS)},
        },
        "required": ["action", "reason"],
    }
    instructions = (
        "Monitor an AI coding agent's live tool loop and decide if it is making real forward progress or genuinely stuck in circles. "
        "Prefer action='continue' whenever recent rounds run distinct steps, verify edits after a solve, or advance a multi-step build/investigation toward the user's goal. "
        "Choose action='nudge_synthesize' when nudges=0 and the agent is genuinely repeating identical no-op calls (dup>=3 or stall>=2), micro-stepping near-identical parameterized commands one LLM round at a time instead of batching a loop (tmpl>=10), over-exploring (exp>=4 or ins>=10 with solve=0), repeatedly announcing a gvs5h_solve dispatch without calling it (def_solve>=2), repeatedly polling status/triage, stuck on failing commands (fail>=4), or failed 2+ consecutive gvs5h_solve runs (fail_solves>=2). "
        "Choose action='force_wrap' ONLY when nudges>=1 AND the agent is STILL repeating identical no-op calls, failing consecutive solves, or stuck in an unbroken loop after being nudged."
    )

    meta: dict[str, Any] = {}
    extracted: dict[str, Any] = {}
    source = "ps5"
    call_decision = decision_fn or gateway_decision
    try:
        out = call_decision(instructions, [telemetry[:2000]], schema, model=gate_model, meta=meta)
        extracted = _extract_decision_fields(out)
    except Exception:
        source = "fallback"

    action = str(extracted.get("action") or "").strip().lower()
    reason = str(extracted.get("reason") or "").strip().lower()
    if action not in WATCHDOG_ACTIONS:
        action = fb_action
        source = "fallback"
    if reason not in WATCHDOG_REASONS:
        reason = fb_reason

    return {
        "action": action,
        "reason": reason,
        "elapsed_s": meta.get("elapsed_s"),
        "source": source,
    }


def classify_work_ps5(
    prompt_text: str,
    *,
    task_count: int = 1,
    has_verify_cmd: bool = False,
    prompt_chars: int = 0,
    gate_model: str = "jev-decision",
    decision_fn: Any = None,
) -> dict[str, Any]:
    """Classify a prompt/task via PS5 jev-decision (~100ms) into work_type + flags."""
    clean = (prompt_text or "").strip()
    eff_chars = prompt_chars or len(clean)
    fallback_type = "bulk_batch" if task_count >= 3 else ("single_code" if has_verify_cmd else "quick_chat")
    fallback_tool_mode = "none" if fallback_type == "quick_chat" else "python"
    fallback = {
        "work_type": fallback_type,
        "needs_apex": False,
        "needs_manager": (not has_verify_cmd) or (eff_chars > 64000),
        "direct_solve": fallback_type in ("single_code", "hard_reasoning"),
        "tooling_domain": "none",
        "tool_mode": fallback_tool_mode,
        "board_mode": "off",
        "elapsed_s": None,
        "source": "fallback",
    }

    if not clean:
        return fallback

    schema = {
        "type": "object",
        "properties": {
            "work_type": {
                "type": "string",
                "enum": list(WORK_TYPES),
            },
            "needs_apex": {"type": "boolean"},
            "needs_manager": {"type": "boolean"},
            "direct_solve": {"type": "boolean"},
            "tooling_domain": {
                "type": "string",
                "enum": list(TOOLING_DOMAINS),
            },
            "tool_mode": {
                "type": "string",
                "enum": list(TOOL_MODES),
            },
            "board_mode": {
                "type": "string",
                "enum": list(BOARD_MODES),
            },
        },
        "required": ["work_type", "needs_apex", "needs_manager", "direct_solve", "tooling_domain", "tool_mode", "board_mode"],
    }
    instructions = (
        "Classify this user engineering request for a 4-machine local AI cluster: "
        "work_type='quick_chat' for short Q&A, status checks, or one quick command; "
        "'research' for open-ended codebase/repo/web exploration, swarm_explore, checking leads in parallel, log analysis, or planning; "
        "'single_code' for writing/editing/fixing one focused script, feature, or bug; "
        "'hard_reasoning' for deep cryptography, reverse engineering, complex algorithms, tricky multi-file debugging, or architecture design; "
        "'bulk_batch' ONLY for generating, editing, or testing 3+ independent code files or repetitive items via batch tool. "
        "Set needs_apex=true when the frontier 95B Mistral 5 Nano model (1M context window, strongest model at ALL context lengths) is needed (hard reasoning, tough crypto/RE, subtle multi-file bugs, deep algorithms, large/long-context coding or synthesis, or explicit user request for strongest/best/nano/mistral). "
        "Set needs_manager=true when iterative multi-step planning/coordination is needed rather than a direct parallel race. "
        "Set direct_solve=true when this is an actionable coding, debugging, implementation, or reverse-engineering task that can go straight to the live 4090 frontier solver without an outer orchestrator chat turn; set direct_solve=false for pure Q&A, status checks, open-ended research/swarm_explore, or multi-item batch orchestration. "
        "Set tooling_domain to the primary native-library domain so workers reuse OS/installed tools instead of hand-rolling primitives: "
        "'crypto_hash' (AES/SHA/HMAC/TLS/encryption/decryption), 'binary_re' (firmware/ELF/disassembly/hex/flash dumps), "
        "'data_parse' (JSON/CSV/SQL/XML/plist/YAML), 'media_image' (video/audio/images/RAW/LUT), "
        "'web_api' (HTTP/GitHub API/scraping), 'system_build' (compilers/CMake/packaging), or 'none'. "
        "Set tool_mode to the best worker execution mode: "
        "'none' when the prompt is self-contained (Q&A, inline data/disassembly transform, writing a snippet with no workspace files to read or run); "
        "'python' when the task needs reading/searching 3+ files, parallel 3+ endpoint/API fan-out or graph walks, parsing binaries/logs/CSVs, multi-file edits, or compiling/running verification commands (batching work into 1-2 Python scripts saves context and rounds); "
        "'standard' for trivial single-file text edits (fixing a typo, bumping a single constant, adding one line to .gitignore) OR tiny 1-2 file/service lookups. "
        "Set board_mode for peer message-board + shared file shelf coordination: "
        "'peer_board' for hard spec/algorithm/debugging tasks, weak-verify code review/test-gen/bug-triage where peer edge-case cross-testing helps, or explicit board request; "
        "'file_shelf_only' for sibling shared-discovery batches (firmware RE functions, multi-file refactors sharing structs/helpers) or tight 16K slots; "
        "'off' for quick_chat, simple single-file edits, or independent high-throughput verified batch items."
    )

    meta: dict[str, Any] = {}
    extracted: dict[str, Any] = {}
    source = "ps5"
    call_decision = decision_fn or gateway_decision
    try:
        out = call_decision(instructions, [clean[:3000]], schema, model=gate_model, meta=meta)
        extracted = _extract_decision_fields(out)
    except Exception:
        source = "fallback"

    wt = str(extracted.get("work_type") or "").strip().lower()
    if wt not in WORK_TYPES:
        wt = fallback_type
        source = "fallback"

    raw_apex = extracted.get("needs_apex") if "needs_apex" in extracted else extracted.get("needs_125b")
    needs_apex = _coerce_bool(raw_apex, wt == "hard_reasoning")
    needs_manager = _coerce_bool(extracted.get("needs_manager"), fallback["needs_manager"])
    direct_solve = _coerce_bool(extracted.get("direct_solve"), wt in ("single_code", "hard_reasoning"))
    tooling_domain = str(extracted.get("tooling_domain") or "none").strip().lower()
    if tooling_domain not in TOOLING_DOMAINS:
        tooling_domain = "none"
    tool_mode = str(extracted.get("tool_mode") or "").strip().lower()
    if tool_mode not in TOOL_MODES:
        tool_mode = "none" if wt == "quick_chat" else "python"
    board_mode = str(extracted.get("board_mode") or "").strip().lower()
    if board_mode not in BOARD_MODES:
        board_mode = "off"

    # Explicit user steering overrides
    if _FORCE_APEX_RE.search(clean) or _FORCE_AUDIT_RE.search(clean):
        needs_apex = True
        if wt in ("quick_chat", "single_code"):
            wt = "hard_reasoning"
    if task_count >= 3 or _FORCE_BATCH_RE.search(clean):
        wt = "bulk_batch"
    elif wt == "bulk_batch" and task_count == 1 and _SWARM_EXPLORE_RE.search(clean):
        wt = "research"

    # Keep 'standard' (6-tool single-step loop) strictly for trivial single-file edits/tiny lookups;
    # hard reasoning, apex 95B tasks, and non-trivial verified builds batch far faster in 'python' mode.
    if tool_mode == "standard" and (wt == "hard_reasoning" or needs_apex or (has_verify_cmd and eff_chars >= 400)):
        tool_mode = "python"

    board_explicit: str | None = None
    if _DISABLE_BOARD_RE.search(clean):
        board_mode = "off"
        board_explicit = "off"
    elif _FORCE_BOARD_RE.search(clean):
        board_mode = "peer_board"
        board_explicit = "peer_board"
    elif _SHARED_DISCOVERY_RE.search(clean) and (wt == "bulk_batch" or task_count >= 2):
        board_mode = "file_shelf_only"

    if wt not in ("single_code", "hard_reasoning") or task_count >= 3 or _SWARM_EXPLORE_RE.search(clean) or _FORCE_BATCH_RE.search(clean) or _NON_DIRECT_KICKOFF_RE.search(clean):
        direct_solve = False

    return {
        "work_type": wt,
        "needs_apex": needs_apex,
        "needs_manager": needs_manager,
        "direct_solve": direct_solve,
        "tooling_domain": tooling_domain,
        "tool_mode": tool_mode,
        "board_mode": board_mode,
        "board_explicit": board_explicit,
        "wants_nano": bool(_FORCE_NANO_RE.search(clean) or _FORCE_AUDIT_RE.search(clean)),
        "wants_glimmer": bool(_FORCE_GLIMMER_RE.search(clean)),
        "wants_audit": bool(_FORCE_AUDIT_RE.search(clean)),
        "elapsed_s": meta.get("elapsed_s"),
        "source": source,
    }


def resolve_board_policy(
    mode: str,
    classification: dict[str, Any],
    cluster: dict[str, Any],
    *,
    chosen_tier: str | None = None,
    has_verify_cmd: bool = False,
    prompt_chars: int = 0,
    task_count: int = 1,
    tools_off: bool = False,
) -> dict[str, Any]:
    """Decide whether to enable/disable the peer board and configure swarm settings for Auto and Daily.

    Encodes measured cluster rules:
    1. Independent verified bulk batches: keep main board OFF for throughput, enable hard-tail board escalation.
    2. Shared-discovery batches (binary_re / file_shelf_only): enable read-only shared shelf without chat rounds.
    3. Tight 16K slots (3080-micro or <=20K tools_off micro): cap board to 2-seat micro-board-16k (2 short posts).
    4. Weak-verify / complex / explicit board requests: use gvs5h-qwen4-256k-board (Auto 35B), gvs5h-daily / daily-board
       (Daily, Hermes-safe 1x 4090 cap), swarm-board-32k (32K warm swarm), gvs5h-nano-swarm32k / gvs5h-nano-board (95B Mistral 5 Nano),
       or gvs5h-nano-audit (explicit sequential white-box audit).
    5. Everyday verified single_code and quick_chat: keep board OFF on fast race/single paths.
    """
    norm_mode = "daily" if (mode or "").strip().lower() == "daily" else "auto"
    wt = str(classification.get("work_type") or "single_code")
    dom = str(classification.get("tooling_domain") or "none")
    req_bm = str(classification.get("board_mode") or "off").strip().lower()
    explicit = classification.get("board_explicit")
    wants_nano = bool(classification.get("wants_nano"))
    wants_glimmer = bool(classification.get("wants_glimmer"))

    has_4090 = bool((cluster.get("rtx4090") or {}).get("available", True))
    has_3080 = bool((cluster.get("rtx3080") or {}).get("available", True))
    has_m5 = bool((cluster.get("m5_pro") or {}).get("available", True))
    live_nodes = int(has_4090) + int(has_3080) + int(has_m5)
    tight_16k = (
        (not has_4090 and not has_m5 and has_3080 and tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS)
        or (tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS and chosen_tier == "micro")
    )

    if explicit == "off":
        return {
            "board_enabled": False,
            "board_mode": "off",
            "board_preset": None,
            "escalate_board_preset": None,
            "shared_shelf_batch": False,
            "max_posts_per_seat": None,
            "reason": "explicit_board_off",
        }

    # Helper to pick the right hard-tail rescue preset for the active mode/context tier
    def _rescue_preset() -> str | None:
        if norm_mode == "daily":
            if has_4090:
                return "gvs5h-daily-256k" if prompt_chars > 180000 else "gvs5h-daily"
            if has_m5 and has_3080:
                return "gvs5h-offload"
            return "micro-board-16k" if has_3080 else None
        if not has_4090:
            if has_m5 and has_3080:
                return "gvs5h-offload"
            if has_3080:
                return "micro-board-16k" if (tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS) else None
            return None
        if chosen_tier == "apex" or wants_nano:
            return "gvs5h-nano-swarm32k" if (prompt_chars <= 120000 and has_3080) else "gvs5h-nano-board"
        if chosen_tier == "glimmer" or wants_glimmer:
            return "gvs5h-glimmer-board"
        if prompt_chars <= MICRO_16K_PROMPT_CHARS and tools_off:
            return "micro-board-16k"
        if prompt_chars <= SWARM_32K_PROMPT_CHARS:
            return "swarm-board-32k"
        return "gvs5h-qwen4-256k-board"

    # Rule 1 & 2: Bulk batches (never put 4-seat chat board in front of all items)
    if wt == "bulk_batch" or task_count >= 3:
        shared_shelf = (req_bm == "file_shelf_only") or (dom == "binary_re")
        rescue = _rescue_preset()
        if shared_shelf:
            return {
                "board_enabled": False,
                "board_mode": "file_shelf_only",
                "board_preset": None,
                "escalate_board_preset": rescue,
                "shared_shelf_batch": True,
                "max_posts_per_seat": 0,
                "reason": "shared_discovery_file_shelf",
            }
        return {
            "board_enabled": False,
            "board_mode": "escalate_only" if rescue else "off",
            "board_preset": None,
            "escalate_board_preset": rescue,
            "shared_shelf_batch": False,
            "max_posts_per_seat": None,
            "reason": "batch_hard_tail_escalate_only" if rescue else "batch_independent_throughput",
        }

    # Rule 5: quick_chat never uses a peer board unless explicitly forced
    if wt == "quick_chat" and explicit != "peer_board":
        return {
            "board_enabled": False,
            "board_mode": "off",
            "board_preset": None,
            "escalate_board_preset": None,
            "shared_shelf_batch": False,
            "max_posts_per_seat": None,
            "reason": "quick_chat_fast_path",
        }

    # Determine whether single-task board should activate
    want_board = (explicit == "peer_board") or (req_bm == "peer_board")
    if not want_board:
        return {
            "board_enabled": False,
            "board_mode": "file_shelf_only" if req_bm == "file_shelf_only" else "off",
            "board_preset": None,
            "escalate_board_preset": _rescue_preset() if has_verify_cmd else None,
            "shared_shelf_batch": req_bm == "file_shelf_only",
            "max_posts_per_seat": 2 if tight_16k else None,
            "reason": "single_fast_path",
        }

    # Single-task board requested/triggered: need >=2 peers available (4090 has 2+ slots; 3080 has 2+ slots)
    if not has_4090 and not has_3080:
        # Only M5 Pro (1 lane) is available — cannot run multi-peer board
        return {
            "board_enabled": False,
            "board_mode": "off",
            "board_preset": None,
            "escalate_board_preset": None,
            "shared_shelf_batch": False,
            "max_posts_per_seat": None,
            "reason": "single_lane_m5_only",
        }

    # Rule 3: Tight 16K cap (2 seats, max 2 short posts)
    if tight_16k:
        return {
            "board_enabled": True,
            "board_mode": "peer_board",
            "board_preset": "micro-board-16k",
            "escalate_board_preset": None,
            "shared_shelf_batch": False,
            "max_posts_per_seat": 2,
            "reason": "tight_16k_micro_cap",
        }

    # Rule 4: Mode- and tier-appropriate board / parallel-test-board preset
    if norm_mode == "daily" or not has_4090:
        if has_4090:
            preset_name = "daily-board" if explicit == "peer_board" else ("gvs5h-daily-256k" if prompt_chars > 180000 else "gvs5h-daily")
            reason = "daily_explicit_board" if explicit == "peer_board" else "daily_gvs5h_test_board"
        elif has_m5 and has_3080:
            preset_name = "daily-board" if explicit == "peer_board" else "gvs5h-offload"
            reason = "offload_explicit_board" if explicit == "peer_board" else "offload_gvs5h_test_board"
        else:
            preset_name = "micro-board-16k"
            reason = "offload_3080_2seat_board"
        return {
            "board_enabled": True,
            "board_mode": "peer_board",
            "board_preset": preset_name,
            "escalate_board_preset": None,
            "shared_shelf_batch": False,
            "max_posts_per_seat": 2 if preset_name == "micro-board-16k" else 8,
            "reason": reason,
        }

    # Auto mode with 4090 available
    wants_audit = bool(classification.get("wants_audit"))
    if wants_audit:
        preset_name = "gvs5h-nano-audit"
        reason = "explicit_nano_whitebox_audit"
    elif chosen_tier == "apex" or wants_nano:
        if prompt_chars <= 120000 and has_3080:
            preset_name = "gvs5h-nano-swarm32k"
            reason = "nano_95b_gvs5h_5peer_32k_swarm"
        else:
            preset_name = "gvs5h-nano-board"
            reason = "nano_95b_gvs5h_256k_board"
    elif chosen_tier == "glimmer" or wants_glimmer:
        preset_name = "gvs5h-glimmer-board"
        reason = "muse_glimmer_30b_cross_family_board"
    elif chosen_tier == "swarm" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
        preset_name = "swarm-board-32k"
        reason = "swarm_32k_context_split_board"
    else:
        preset_name = "gvs5h-qwen4-256k-board"
        reason = "all_qwen4_gvs5h_256k_board"

    return {
        "board_enabled": True,
        "board_mode": "peer_board",
        "board_preset": preset_name,
        "escalate_board_preset": None,
        "shared_shelf_batch": False,
        "max_posts_per_seat": 4 if preset_name == "swarm-board-32k" else 8,
        "reason": reason,
    }


def _excluded_nodes(cluster: dict[str, Any]) -> list[str]:
    excluded: list[str] = []
    r4 = cluster.get("rtx4090") or {}
    r3 = cluster.get("rtx3080") or {}
    m5 = cluster.get("m5_pro") or {}
    if not r4.get("available", True):
        excluded.append(f"4090({r4.get('state') or 'unavailable'})")
    if not r3.get("available", True):
        excluded.append(f"3080({r3.get('state') or 'unavailable'})")
    if not m5.get("available", True):
        reason = f"low_ram:{m5.get('free_pct')}%" if m5.get("state") == "low_ram" else (m5.get("state") or "unavailable")
        excluded.append(f"M5({reason})")
    return excluded


def _offload_route(
    mode: str,
    classification: dict[str, Any],
    cluster: dict[str, Any],
    *,
    prompt_chars: int = 0,
    excluded: list[str],
    worker_tools_off: bool = False,
    needs_vision: bool = False,
    has_verify_cmd: bool = False,
    task_count: int = 1,
) -> dict[str, Any]:
    """Route when RTX 4090 is gaming/vram_blocked/offline (automatic offload)."""
    has_3080 = bool((cluster.get("rtx3080") or {}).get("available", True))
    has_m5 = bool((cluster.get("m5_pro") or {}).get("available", True))
    wt = classification.get("work_type", "single_code")
    needs_apex = bool(classification.get("needs_apex") or classification.get("needs_125b"))
    wants_nano = bool(classification.get("wants_nano"))
    use_3080_frontier = (
        mode == "auto"
        and has_3080
        and not needs_vision
        and wt != "bulk_batch"
        and prompt_chars <= 480000
        and (wants_nano or wt == "hard_reasoning" or needs_apex)
    )

    board_policy = resolve_board_policy(
        mode,
        classification,
        cluster,
        chosen_tier=None,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=prompt_chars,
        task_count=task_count,
        tools_off=worker_tools_off,
    )

    if has_m5 and (needs_vision or prompt_chars > 480000):
        orch = "qwen4-m5-pro-1m"
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "1x M5 Pro full-ctx"
    elif has_m5 and has_3080:
        orch = "qwen4-m5-pro"
        if use_3080_frontier:
            solve_preset = "nano-3080-solo" if (has_verify_cmd and not classification.get("needs_manager")) else "gvs5h-offload-nano"
        elif board_policy["board_enabled"] and board_policy["board_preset"]:
            solve_preset = board_policy["board_preset"]
        elif has_verify_cmd and not classification.get("needs_manager") and prompt_chars <= 115000:
            solve_preset = "daily-race"
        else:
            solve_preset = "gvs5h-offload"
        if mode == "auto" and wt == "bulk_batch" and worker_tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS:
            batch_preset = "offload-batch-16k"
            pool_desc = "1x M5 Pro + 8x 3080 16K"
        elif mode == "auto" and wt == "bulk_batch" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
            batch_preset = "offload-batch-32k"
            pool_desc = "1x M5 Pro + 4x 3080 32K"
        elif use_3080_frontier:
            batch_preset = "daily"
            pool_desc = "3080 Mistral 5 Nano 95B + 1x M5 Pro 1M"
        else:
            batch_preset = "daily"
            pool_desc = "1x M5 Pro + 3080 offload"
    elif has_m5:
        orch = "qwen4-m5-pro-1m"
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "1x M5 Pro 1M"
    elif has_3080:
        if use_3080_frontier:
            orch = "mistral5-3080"
            solve_preset = "nano-3080-solo"
            batch_preset = "3080-only"
            pool_desc = "3080 Mistral 5 Nano 95B (256K)"
        elif board_policy["board_enabled"] and board_policy["board_preset"]:
            orch = "qwen4-3080-micro" if board_policy["board_preset"] == "micro-board-16k" else "qwen4-3080"
            solve_preset = board_policy["board_preset"]
            batch_preset = "3080-micro" if worker_tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS else "3080-only"
            pool_desc = "2x 3080-micro 16K board" if solve_preset == "micro-board-16k" else "2x 3080 64K"
        elif mode == "auto" and wt == "bulk_batch" and worker_tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS:
            orch = "qwen4-3080-micro"
            solve_preset = "3080-micro"
            batch_preset = "3080-micro"
            pool_desc = "8x 3080-micro 16K"
        elif mode == "auto" and wt == "bulk_batch" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
            orch = "qwen4-3080-swarm"
            solve_preset = "3080-swarm"
            batch_preset = "3080-swarm"
            pool_desc = "4x 3080-swarm 32K"
        else:
            orch = "qwen4-3080"
            solve_preset = "3080-only"
            batch_preset = "3080-only"
            pool_desc = "2x 3080 64K"
    else:
        # Everything reported down; fail safe to M5 Pro 1M so caller gets a clear error rather than crashing
        orch = "qwen4-m5-pro-1m"
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "M5 Pro 1M (fallback)"

    el = classification.get("elapsed_s")
    el_s = f" {el}s" if el is not None else ""
    dom = str(classification.get("tooling_domain") or "none")
    dom_s = f" tools={dom}" if dom != "none" else ""
    tm = str(classification.get("tool_mode") or "python")
    tm_s = f" tm={tm}"
    bm = board_policy["board_mode"]
    bm_s = f" board={bm}" if bm != "off" else ""
    excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
    tag = "ps5-daily" if mode == "daily" else "ps5-auto"
    summary = f"[{tag}] work={wt}{dom_s}{tm_s}{bm_s}{el_s}{excl_s} -> {orch} / {solve_preset} ({pool_desc})"
    return {
        "mode": mode,
        "orchestrator_model": orch,
        "solve_preset": solve_preset,
        "batch_preset": batch_preset,
        "sticky_4090_tier": None,
        "work_type": wt,
        "needs_apex": bool(classification.get("needs_apex") or classification.get("needs_125b")),
        "needs_manager": bool(classification.get("needs_manager")),
        "tooling_domain": dom,
        "tool_mode": tm,
        "board_policy": board_policy,
        "excluded": excluded,
        "cluster": cluster,
        "summary": summary,
    }


def resolve_session_route(
    mode: str,
    classification: dict[str, Any],
    cluster: dict[str, Any],
    *,
    sticky_4090_tier: str | None = None,
    has_verify_cmd: bool = False,
    prompt_chars: int = 0,
    typical_prompt_chars: int | None = None,
    task_count: int = 1,
    worker_tools_off: bool | None = None,
    needs_vision: bool = False,
) -> dict[str, Any]:
    """Resolve concrete orchestrator model, solve_preset, and batch_preset for Auto or Daily."""
    norm_mode = "daily" if (mode or "").strip().lower() == "daily" else "auto"
    cls_tool_mode = str(classification.get("tool_mode") or "").strip().lower()
    raw_env = os.environ.get("GVS5H_WORKER_TOOLS", "auto").strip().lower()
    if worker_tools_off is not None:
        tools_off = bool(worker_tools_off)
    elif raw_env in ("0", "false", "no", "off", "none"):
        tools_off = True
    elif raw_env in ("1", "true", "yes", "on", "standard", "python", "codeact", "py"):
        tools_off = False
    else:
        # Auto mode: PS5 tool_mode='none' automatically unlocks 20-arm 16K batches
        tools_off = cls_tool_mode == "none"
    r4 = cluster.get("rtx4090") or {}
    r3 = cluster.get("rtx3080") or {}
    m5 = cluster.get("m5_pro") or {}
    has_4090 = bool(r4.get("available", True))
    has_3080 = bool(r3.get("available", True))
    has_m5 = bool(m5.get("available", True))
    excluded = _excluded_nodes(cluster)

    if not has_4090:
        return _offload_route(
            norm_mode,
            classification,
            cluster,
            prompt_chars=prompt_chars,
            excluded=excluded,
            worker_tools_off=tools_off,
            needs_vision=needs_vision,
            has_verify_cmd=has_verify_cmd,
            task_count=task_count,
        )

    wt = str(classification.get("work_type") or "single_code")
    needs_apex = bool(classification.get("needs_apex") or classification.get("needs_125b"))
    wants_glimmer = bool(classification.get("wants_glimmer"))
    needs_manager = bool(classification.get("needs_manager"))
    warm_4090_model = r4.get("active_model")
    warm_4090_tier = tier_for_4090_model(warm_4090_model)

    # --- DAILY MODE: zero 4090 swap, always home, max 1 of 2 home slots (Hermes-safe) ---
    if norm_mode == "daily":
        orch = "qwen4-35b-a3b"
        board_policy = resolve_board_policy(
            "daily",
            classification,
            cluster,
            chosen_tier="home",
            has_verify_cmd=has_verify_cmd,
            prompt_chars=prompt_chars,
            task_count=task_count,
            tools_off=tools_off,
        )
        if board_policy["board_enabled"] and board_policy["board_preset"]:
            solve_preset = board_policy["board_preset"]
        elif has_verify_cmd and not needs_manager and prompt_chars <= 115000:
            solve_preset = "daily-race"
        elif prompt_chars > 180000:
            solve_preset = "gvs5h-daily-256k"
        else:
            solve_preset = "gvs5h-daily"
        batch_preset = "daily"
        active_workers = ["1x 4090 home"]
        if has_m5:
            active_workers.append("1x M5")
        if has_3080:
            active_workers.append("2x 3080 64K")
        el = classification.get("elapsed_s")
        el_s = f" {el}s" if el is not None else ""
        dom = str(classification.get("tooling_domain") or "none")
        dom_s = f" tools={dom}" if dom != "none" else ""
        tm = str(classification.get("tool_mode") or "python")
        tm_s = f" tm={tm}"
        bm = board_policy["board_mode"]
        bm_s = f" board={bm}" if bm != "off" else ""
        excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
        summary = (
            f"[ps5-daily] work={wt} mgr={int(needs_manager)}{dom_s}{tm_s}{bm_s}{el_s}{excl_s} "
            f"-> {orch} / {solve_preset} ({' + '.join(active_workers)})"
        )
        return {
            "mode": "daily",
            "orchestrator_model": orch,
            "solve_preset": solve_preset,
            "batch_preset": batch_preset,
            "sticky_4090_tier": "home",
            "work_type": wt,
            "needs_apex": False,
            "needs_manager": needs_manager,
            "tooling_domain": dom,
            "tool_mode": tm,
            "board_policy": board_policy,
            "excluded": excluded,
            "cluster": cluster,
            "summary": summary,
        }

    # --- AUTO MODE: smart cluster, swaps allowed, sticky upward-only 4090 tier ---
    # Pick target 4090 tier without thrashing back and forth mid-chat.
    chosen_tier: str
    if wt == "hard_reasoning" or needs_apex:
        chosen_tier = "apex"
    elif wants_glimmer:
        chosen_tier = "apex" if sticky_4090_tier == "apex" else "glimmer"
    elif task_count >= 3:
        # Escalate 4090 to swarm only for actual multi-item batches (unless already sticky on glimmer/apex)
        chosen_tier = sticky_4090_tier if sticky_4090_tier in ("glimmer", "apex") else "swarm"
    elif wt in ("single_code", "bulk_batch"):
        if warm_4090_tier in _TIER_RANK and _TIER_RANK[warm_4090_tier] >= _TIER_RANK.get(sticky_4090_tier or "", 0):
            chosen_tier = warm_4090_tier
        elif sticky_4090_tier in _TIER_RANK:
            chosen_tier = sticky_4090_tier
        else:
            chosen_tier = "home"
    else:
        # quick_chat / research: reuse whatever 4090 model is already warm (if >= sticky tier) or sticky tier,
        # else default to lightest home (0.3 GiB RAM, 1M ctx).
        if warm_4090_tier in _TIER_RANK and _TIER_RANK[warm_4090_tier] >= _TIER_RANK.get(sticky_4090_tier or "", 0):
            chosen_tier = warm_4090_tier
        elif sticky_4090_tier in _TIER_RANK:
            chosen_tier = sticky_4090_tier
        else:
            chosen_tier = "home"

    # Never downgrade sticky 4090 tier within the same chat session
    if sticky_4090_tier in _TIER_RANK and _TIER_RANK[chosen_tier] < _TIER_RANK[sticky_4090_tier]:
        chosen_tier = sticky_4090_tier

    orch = model_for_4090_tier(chosen_tier)
    wants_audit = bool(classification.get("wants_audit"))
    if wants_audit:
        orch = NANO_MODEL

    board_policy = resolve_board_policy(
        "auto",
        classification,
        cluster,
        chosen_tier=chosen_tier,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=prompt_chars,
        task_count=task_count,
        tools_off=tools_off,
    )

    # Pick concrete solve_preset + batch_preset from benchmark-proven Auto matrix
    if wants_audit:
        solve_preset = "gvs5h-nano-audit"
        orch = pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
    elif board_policy["board_enabled"] and board_policy["board_preset"]:
        solve_preset = board_policy["board_preset"]
        if solve_preset in ("gvs5h-nano-swarm32k", "gvs5h-nano-board", "nano-solo", "gvs5h-nano-audit"):
            orch = pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
        elif solve_preset == "swarm-board-32k":
            orch = "qwen4-35b-a3b-swarm-32k"
    elif chosen_tier == "apex":
        if has_verify_cmd and not needs_manager and prompt_chars <= 700000:
            solve_preset = "nano-solo"
        elif prompt_chars <= 120000 and has_3080:
            solve_preset = "gvs5h-nano-swarm32k"
        else:
            solve_preset = "gvs5h-nano-board"
        orch = pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
    elif chosen_tier == "glimmer":
        if has_verify_cmd and not needs_manager and prompt_chars <= 700000:
            solve_preset = "glimmer-solo"
        else:
            solve_preset = "gvs5h-glimmer-board"
        orch = GLIMMER_MODEL
    elif chosen_tier == "swarm" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
        solve_preset = "swarm-board-32k"
        orch = "qwen4-35b-a3b-swarm-32k"
    else:
        if has_verify_cmd and not needs_manager and prompt_chars <= 115000:
            solve_preset = "home-race"
        elif has_verify_cmd and needs_manager and prompt_chars <= 180000:
            solve_preset = "apex-multi"
        else:
            solve_preset = "gvs5h-qwen4-256k-board"

    ab = auto_batch_table()
    if wants_glimmer or chosen_tier == "glimmer":
        if tools_off and prompt_chars <= SWARM_32K_PROMPT_CHARS and task_count >= 12:
            batch_preset = "cascade-glimmer-22"
        else:
            batch_preset = "cascade-glimmer-8"
    elif tools_off and prompt_chars <= ab["compact_chars"]:
        batch_preset = ab["compact_verified"] if has_verify_cmd else ab["compact"]
    elif prompt_chars <= ab["mid_chars"]:
        batch_preset = ab["mid"]
    else:
        batch_preset = ab["large"]

    pool_note = {
        "nano-solo": "4090 Mistral 5 Nano 95B 512K/auto-1M xhigh/max solo (auto-escalates -> swarm32k)",
        "gvs5h-nano-swarm32k": "4090 Mistral 5 Nano 95B 512K/auto-1M GVS5H + PS5 5-peer 32K test swarm",
        "gvs5h-nano-board": "4090 Mistral 5 Nano 95B 512K/auto-1M GVS5H + >=256K test board",
        "gvs5h-nano-audit": "4090 Mistral 5 Nano 95B 512K/auto-1M Coder + 5-peer 32K fuzzers + sequential Nano white-box auditor",
        "glimmer-solo": "4090 Muse Glimmer 1.5 30B 8x512K/auto-1M DFlash-2 solo (auto-escalates -> glimmer-board)",
        "gvs5h-glimmer-board": "4090 Muse Glimmer 1.5 30B 512K/auto-1M GVS5H + cross-family 3-peer test board",
        "apex-multi": "4090 Qwen4 1M fast GVS5H",
        "gvs5h-qwen4-256k-board": "4090 Qwen4 1M GVS5H + >=256K 3-peer test board",
        "swarm-board-32k": "2x 4090 32K + 3080 32K board",
        "micro-board-16k": "2x 3080 16K micro board",
        "home-race": "2x 4090 home + M5 + 3080 race",
    }.get(solve_preset, solve_preset)
    if wt == "bulk_batch":
        pool_note = f"batch={batch_preset}"

    el = classification.get("elapsed_s")
    el_s = f" {el}s" if el is not None else ""
    dom = str(classification.get("tooling_domain") or "none")
    dom_s = f" tools={dom}" if dom != "none" else ""
    tm = str(classification.get("tool_mode") or "python")
    tm_s = f" tm={tm}"
    bm = board_policy["board_mode"]
    bm_s = f" board={bm}" if bm != "off" else ""
    warm_s = f" warm={warm_4090_tier}" if warm_4090_tier else (" warm=idle" if r4.get("wakeable") else "")
    excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
    direct_solve = bool(classification.get("direct_solve")) and chosen_tier == "apex" and not needs_vision
    kick_s = " kickoff=direct" if direct_solve else ""
    summary = (
        f"[ps5-auto] work={wt} apex={int(needs_apex)} mgr={int(needs_manager)}{dom_s}{tm_s}{bm_s}{kick_s}{el_s}{warm_s}{excl_s} "
        f"-> {orch} / {solve_preset} ({pool_note})"
    )
    return {
        "mode": "auto",
        "orchestrator_model": orch,
        "solve_preset": solve_preset,
        "batch_preset": batch_preset,
        "sticky_4090_tier": chosen_tier,
        "work_type": wt,
        "needs_apex": needs_apex,
        "needs_manager": needs_manager,
        "direct_solve": direct_solve,
        "tooling_domain": dom,
        "tool_mode": tm,
        "board_policy": board_policy,
        "excluded": excluded,
        "cluster": cluster,
        "summary": summary,
    }


def resolve_task_preset(
    preset: str | None,
    *,
    task_text: str = "",
    has_verify_cmd: bool = False,
    prompt_chars: int = 0,
    cluster: dict[str, Any] | None = None,
    sticky_4090_tier: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve 'auto' or 'daily' to a concrete solver preset; return (preset, route_info)."""
    norm = (preset or "auto").strip()
    if norm not in ("auto", "daily"):
        return norm, None
    served = _served_auto_preset("task")
    if served:
        return served, None
    eff_cluster = cluster if cluster is not None else fetch_cluster_availability()
    cls = classify_work_ps5(
        task_text,
        task_count=1,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=prompt_chars or len(task_text or ""),
    )
    route = resolve_session_route(
        norm,
        cls,
        eff_cluster,
        sticky_4090_tier=sticky_4090_tier,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=prompt_chars or len(task_text or ""),
        task_count=1,
    )
    return route["solve_preset"], route


def _served_auto_preset(kind: str) -> str | None:
    """The preset the gateway picked for auto/daily, or None to use the hardware routing below.

    Gateways that discover their models (gvs5h-router) serve "auto_presets": {"task": ..., "batch": ...}.
    """
    cfg = load_config()
    name = (cfg.get("auto_presets") or {}).get(kind)
    return name if name in (cfg.get("presets") or {}) else None


def _estimate_item_prompt_chars(item: dict[str, Any], default_workdir: str | None = None) -> int:
    total = len(str(item.get("task") or ""))
    ctx_files = item.get("context_files") or []
    if not ctx_files:
        return total
    base_dir = Path(str(item.get("workdir") or default_workdir or os.getcwd()))
    for rel in ctx_files:
        try:
            p = Path(str(rel))
            if not p.is_absolute():
                p = base_dir / p
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def resolve_batch_preset(
    preset: str | None,
    *,
    tasks: list[dict[str, Any]] | None = None,
    cluster: dict[str, Any] | None = None,
    default_workdir: str | None = None,
    worker_tools_off: bool | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve 'auto' or 'daily' for solve_batch to a concrete pool preset."""
    norm = (preset or "auto").strip()
    if norm not in ("auto", "daily"):
        return norm, None
    served = _served_auto_preset("batch")
    if served:
        return served, None
    eff_cluster = cluster if cluster is not None else fetch_cluster_availability()
    items = list(tasks or [])
    item_chars: list[int] = []
    sample_parts: list[str] = []
    for it in items:
        est = _estimate_item_prompt_chars(it, default_workdir=default_workdir)
        item_chars.append(est)
        txt = str(it.get("task") or "")
        if len(sample_parts) < 3:
            sample_parts.append(txt[:500])
    max_chars = max(item_chars) if item_chars else 0
    typical_chars = sorted(item_chars)[len(item_chars) // 2] if item_chars else 0
    all_verified = bool(items) and all(bool(it.get("verify_cmd")) for it in items)
    cls = {
        "work_type": "bulk_batch" if len(items) >= 2 else "single_code",
        "needs_apex": False,
        "needs_manager": False,
        "tooling_domain": "none",
        "tool_mode": "python",
        "elapsed_s": None,
        "source": "batch",
    }
    if sample_parts:
        sample_blob = "\n---\n".join(sample_parts) if len(items) >= 2 else sample_parts[0]
        cls_ps5 = classify_work_ps5(
            sample_blob,
            task_count=max(1, len(items)),
            has_verify_cmd=all_verified,
            prompt_chars=max_chars,
        )
        cls.update(cls_ps5)
        if len(items) >= 2:
            cls["work_type"] = "bulk_batch"
    route = resolve_session_route(
        norm,
        cls,
        eff_cluster,
        has_verify_cmd=all_verified,
        prompt_chars=max_chars,
        typical_prompt_chars=typical_chars,
        task_count=max(1, len(items)),
        worker_tools_off=worker_tools_off,
    )
    return route["batch_preset"], route
