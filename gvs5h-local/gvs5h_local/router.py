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

_TIER_RANK = {"home": 1, "swarm": 2, "apex": 3}

_FORCE_125B_RE = re.compile(
    r"\b(?:use\s+125b|125b|swift\s*1\.5|qwen3\.8[- ]flash[- ]next|apex[- ]cascade|apex[- ]single|apex[- ]multi)\b",
    re.IGNORECASE,
)
_FORCE_BATCH_RE = re.compile(
    r"\b(?:swarm[- ]?(?:12|16|20)|cascade[- ]?(?:12|16|20)|(?:12|16|20)[- ]?slot|bulk\s+batch|batch\s+of\s+\d+|gvs5h[_-]batch)\b",
    re.IGNORECASE,
)
_SWARM_EXPLORE_RE = re.compile(r"\bswarm[_ ]explore\b", re.IGNORECASE)

# Apex = CodeAgent-v3 (BF16 attn) at full context on the 4090: it beat Swift 1.5 125B on the 2026-12-15
# coding/tool benchmarks at ~10x the speed. Swift stays available only when the user asks for it by name.
APEX_MODEL = "qwen4-35b-a3b"
SWIFT_MODEL = "qwen3.8-flash-next"
_FORCE_SWIFT_RE = re.compile(r"\b(?:use\s+125b|125b|swift\s*1\.5|qwen3\.8[- ]flash[- ]next)\b", re.IGNORECASE)

# Per-slot input char thresholds leaving comfortable headroom for thinking + output tokens:
# - 16K micro tier (GVS5H_WORKER_TOOLS=0): <= 20K chars (22x 4090 + 2x M5 micro + 8x 3080 micro; Basalt max-running=22)
# - 32K swarm tier: <= 56K chars (22x 4090 + 2x M5 64K + 4x 3080 32K)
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
    - All 3 short-think Qwen4 nodes (RTX 4090 ThinkingCap, RTX 3080 ThinkingCap, and Apple M5 Pro
      Splash running ShortThink-CodeAgent-GSQ-RCO-GGUF with Splash effort/budget fixes) plus 125B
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
        "qwen3.8-flash-next",
        "qwen3.8-flash-next-uncensored",
        "swift-1.5-125b-strata",
    )


def is_3080_model(model: str | None) -> bool:
    m = (model or "").strip()
    return m in ("qwen4-3080", "qwen4-3080-swarm", "qwen4-3080-micro", "gemma-3080")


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
    if m in ("qwen3.8-flash-next", "qwen3.8-flash-next-uncensored", "swift-1.5-125b-strata"):
        return "apex"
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
    if tier == "apex":
        return APEX_MODEL
    if tier == "swarm":
        return "qwen4-35b-a3b-swarm"
    return "qwen4-35b-a3b"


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
    if isinstance(out.get("work_type"), str):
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
            for k in ("work_type", "needs_125b", "needs_manager", "tooling_domain", "tool_mode"):
                if k in first and k not in extracted:
                    extracted[k] = first[k]
            if extracted:
                return extracted
    return {}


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
        "needs_125b": False,
        "needs_manager": (not has_verify_cmd) or (eff_chars > 64000),
        "tooling_domain": "none",
        "tool_mode": fallback_tool_mode,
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
            "needs_125b": {"type": "boolean"},
            "needs_manager": {"type": "boolean"},
            "tooling_domain": {
                "type": "string",
                "enum": list(TOOLING_DOMAINS),
            },
            "tool_mode": {
                "type": "string",
                "enum": list(TOOL_MODES),
            },
        },
        "required": ["work_type", "needs_125b", "needs_manager", "tooling_domain", "tool_mode"],
    }
    instructions = (
        "Classify this user engineering request for a 4-machine local AI cluster: "
        "work_type='quick_chat' for short Q&A, status checks, or one quick command; "
        "'research' for open-ended codebase/repo/web exploration, swarm_explore, checking leads in parallel, log analysis, or planning; "
        "'single_code' for writing/editing/fixing one focused script, feature, or bug; "
        "'hard_reasoning' for deep cryptography, reverse engineering, complex algorithms, tricky multi-file debugging, or architecture design; "
        "'bulk_batch' ONLY for generating, editing, or testing 3+ independent code files or repetitive items via batch tool. "
        "Set needs_125b=true ONLY when the stronger 125B model is genuinely needed (hard reasoning, tough crypto/RE, subtle bugs, or explicit user request). "
        "Set needs_manager=true when iterative multi-step planning/coordination is needed rather than a direct parallel race. "
        "Set tooling_domain to the primary native-library domain so workers reuse OS/installed tools instead of hand-rolling primitives: "
        "'crypto_hash' (AES/SHA/HMAC/TLS/encryption/decryption), 'binary_re' (firmware/ELF/disassembly/hex/flash dumps), "
        "'data_parse' (JSON/CSV/SQL/XML/plist/YAML), 'media_image' (video/audio/images/RAW/LUT), "
        "'web_api' (HTTP/GitHub API/scraping), 'system_build' (compilers/CMake/packaging), or 'none'. "
        "Set tool_mode to the best worker execution mode: "
        "'none' when the prompt is self-contained (Q&A, inline data/disassembly transform, writing a snippet with no workspace files to read or run); "
        "'python' when the task needs reading/searching 3+ files, parallel 3+ endpoint/API fan-out or graph walks, parsing binaries/logs/CSVs, multi-file edits, or compiling/running verification commands (batching work into 1-2 Python scripts saves context and rounds); "
        "'standard' for trivial single-file text edits (fixing a typo, bumping a single constant, adding one line to .gitignore) OR tiny 1-2 file/service lookups."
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

    needs_125b = _coerce_bool(extracted.get("needs_125b"), wt == "hard_reasoning")
    needs_manager = _coerce_bool(extracted.get("needs_manager"), fallback["needs_manager"])
    tooling_domain = str(extracted.get("tooling_domain") or "none").strip().lower()
    if tooling_domain not in TOOLING_DOMAINS:
        tooling_domain = "none"
    tool_mode = str(extracted.get("tool_mode") or "").strip().lower()
    if tool_mode not in TOOL_MODES:
        tool_mode = "none" if wt == "quick_chat" else "python"

    # Explicit user steering overrides
    if _FORCE_125B_RE.search(clean):
        needs_125b = True
        if wt in ("quick_chat", "single_code"):
            wt = "hard_reasoning"
    if task_count >= 3 or _FORCE_BATCH_RE.search(clean):
        wt = "bulk_batch"
    elif wt == "bulk_batch" and task_count == 1 and _SWARM_EXPLORE_RE.search(clean):
        wt = "research"

    return {
        "work_type": wt,
        "needs_125b": needs_125b,
        "needs_manager": needs_manager,
        "tooling_domain": tooling_domain,
        "tool_mode": tool_mode,
        "wants_swift": bool(_FORCE_SWIFT_RE.search(clean)),
        "elapsed_s": meta.get("elapsed_s"),
        "source": source,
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
) -> dict[str, Any]:
    """Route when RTX 4090 is gaming/vram_blocked/offline (automatic offload)."""
    has_3080 = bool((cluster.get("rtx3080") or {}).get("available", True))
    has_m5 = bool((cluster.get("m5_pro") or {}).get("available", True))
    wt = classification.get("work_type", "single_code")

    if has_m5 and (needs_vision or prompt_chars > 240000):
        orch = "qwen4-m5-pro-1m"
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "1x M5 Pro full-ctx + vision"
    elif has_m5 and has_3080:
        orch = "qwen4-m5-pro"
        solve_preset = "daily-race" if not classification.get("needs_manager") and prompt_chars <= 115000 else "daily-split"
        if mode == "auto" and wt == "bulk_batch" and worker_tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS:
            batch_preset = "cascade-20"
            pool_desc = "4x M5 Pro 32K + 8x 3080 16K"
        elif mode == "auto" and wt == "bulk_batch" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
            batch_preset = "cascade-16"
            pool_desc = "4x M5 Pro 32K + 4x 3080 32K"
        else:
            batch_preset = "daily"
            pool_desc = "2x M5 Pro + 2x 3080 64K"
    elif has_m5:
        if mode == "auto" and wt == "bulk_batch" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
            orch = "qwen4-m5-pro-swarm"
            solve_preset = "mbp-swarm"
            batch_preset = "mbp-swarm"
            pool_desc = "4x M5 Pro 32K"
        else:
            orch = "qwen4-m5-pro"
            solve_preset = "mbp-only"
            batch_preset = "mbp-only"
            pool_desc = "2x M5 Pro"
    elif has_3080:
        if mode == "auto" and wt == "bulk_batch" and worker_tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS:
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
        # Everything reported down; fail safe to M5 Pro so caller gets a clear error rather than crashing
        orch = "qwen4-m5-pro"
        solve_preset = "mbp-only"
        batch_preset = "mbp-only"
        pool_desc = "M5 Pro (fallback)"

    el = classification.get("elapsed_s")
    el_s = f" {el}s" if el is not None else ""
    dom = str(classification.get("tooling_domain") or "none")
    dom_s = f" tools={dom}" if dom != "none" else ""
    tm = str(classification.get("tool_mode") or "python")
    tm_s = f" tm={tm}"
    excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
    tag = "ps5-daily" if mode == "daily" else "ps5-auto"
    summary = f"[{tag}] work={wt}{dom_s}{tm_s}{el_s}{excl_s} -> {orch} / {solve_preset} ({pool_desc})"
    return {
        "mode": mode,
        "orchestrator_model": orch,
        "solve_preset": solve_preset,
        "batch_preset": batch_preset,
        "sticky_4090_tier": None,
        "work_type": wt,
        "needs_125b": bool(classification.get("needs_125b")),
        "needs_manager": bool(classification.get("needs_manager")),
        "tooling_domain": dom,
        "tool_mode": tm,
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
        )

    wt = str(classification.get("work_type") or "single_code")
    needs_125b = bool(classification.get("needs_125b"))
    needs_manager = bool(classification.get("needs_manager"))
    warm_4090_model = r4.get("active_model")
    warm_4090_tier = tier_for_4090_model(warm_4090_model)

    # --- DAILY MODE: zero 4090 swap, always home, max 1 of 2 home slots (Hermes-safe) ---
    if norm_mode == "daily":
        orch = "qwen4-35b-a3b"
        if has_verify_cmd and not needs_manager and prompt_chars <= 115000:
            solve_preset = "daily-race"
        else:
            solve_preset = "daily-split"
        batch_preset = "daily"
        active_workers = ["1x 4090 home"]
        if has_m5:
            active_workers.append("2x M5")
        if has_3080:
            active_workers.append("2x 3080 64K")
        el = classification.get("elapsed_s")
        el_s = f" {el}s" if el is not None else ""
        dom = str(classification.get("tooling_domain") or "none")
        dom_s = f" tools={dom}" if dom != "none" else ""
        tm = str(classification.get("tool_mode") or "python")
        tm_s = f" tm={tm}"
        excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
        summary = (
            f"[ps5-daily] work={wt} mgr={int(needs_manager)}{dom_s}{tm_s}{el_s}{excl_s} "
            f"-> {orch} / {solve_preset} ({' + '.join(active_workers)})"
        )
        return {
            "mode": "daily",
            "orchestrator_model": orch,
            "solve_preset": solve_preset,
            "batch_preset": batch_preset,
            "sticky_4090_tier": "home",
            "work_type": wt,
            "needs_125b": False,
            "needs_manager": needs_manager,
            "tooling_domain": dom,
            "tool_mode": tm,
            "excluded": excluded,
            "cluster": cluster,
            "summary": summary,
        }

    # --- AUTO MODE: smart cluster, swaps allowed, sticky upward-only 4090 tier ---
    # Pick target 4090 tier without thrashing back and forth mid-chat.
    chosen_tier: str
    if wt == "hard_reasoning" or needs_125b:
        chosen_tier = "apex"
    elif task_count >= 3:
        # Escalate 4090 to swarm only for actual multi-item batches (unless already sticky on apex)
        chosen_tier = "apex" if sticky_4090_tier == "apex" else "swarm"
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
    wants_swift = chosen_tier == "apex" and bool(classification.get("wants_swift"))
    if wants_swift:
        orch = SWIFT_MODEL

    # Pick concrete solve_preset + batch_preset
    if chosen_tier == "apex":
        solve_preset = "apex-swift" if wants_swift else "apex-cascade"
    elif chosen_tier == "swarm":
        solve_preset = "swarm-parallel"
    else:
        if has_verify_cmd and not needs_manager and prompt_chars <= 64000:
            solve_preset = "home-race"
        elif has_verify_cmd and not needs_manager and prompt_chars <= 115000:
            solve_preset = "home-race"
        else:
            solve_preset = "home-split"

    # Batch preset in Auto mode (aligned to Basalt 0.7.3 max-running=22 + Splash m5_max_lanes=2 + 3080 stock):
    # - Verified compact single-shot batches (GVS5H_WORKER_TOOLS=0, has_verify_cmd, <= 20K chars):
    #     cascade-fast-22 (32 arms: 22x 4090 32K + 2x M5 micro + 8x 3080 micro, minimal, gate=null, heavy_single_first)
    # - Unverified <= 16K compact batches (GVS5H_WORKER_TOOLS=0, <= 20K chars):
    #     cascade-32 (32 arms: 22x 4090 32K + 2x M5 micro + 8x 3080 micro, medium, gate=jev-decision)
    # - <= 32K batches (<= 56K chars or tools on):
    #     cascade-28-32k (28 arms: 22x 4090 32K + 2x M5 64K + 4x 3080 32K)
    # - > 32K batches (up to 256K): cascade-8 (8 arms: 6x 4090 256K + 2x M5 256K)
    # Note: solver._effective_pool automatically strips unavailable 3080/M5 slots and caps M5 via Splash governor.
    # The table lives in presets.json ("auto_batch"), which clients fetch from the control plane,
    # so slot counts and preset names change in one place. These are the defaults.
    ab = auto_batch_table()
    if tools_off and prompt_chars <= ab["compact_chars"]:
        batch_preset = ab["compact_verified"] if has_verify_cmd else ab["compact"]
    elif prompt_chars <= ab["mid_chars"]:
        batch_preset = ab["mid"]
    else:
        batch_preset = ab["large"]

    pool_note = {
        "apex-cascade": "4090 v3 1M + M5 + 3080",
        "apex-swift": "4090 Swift 125B + M5 + 3080",
        "swarm-parallel": "4090 6x swarm + 3080",
        "home-race": "2x 4090 home + M5 + 3080 race",
        "home-split": "4090 512K split + M5 + 3080",
    }.get(solve_preset, solve_preset)
    if wt == "bulk_batch":
        pool_note = f"batch={batch_preset}"

    el = classification.get("elapsed_s")
    el_s = f" {el}s" if el is not None else ""
    dom = str(classification.get("tooling_domain") or "none")
    dom_s = f" tools={dom}" if dom != "none" else ""
    tm = str(classification.get("tool_mode") or "python")
    tm_s = f" tm={tm}"
    warm_s = f" warm={warm_4090_tier}" if warm_4090_tier else (" warm=idle" if r4.get("wakeable") else "")
    excl_s = f" skip=[{', '.join(excluded)}]" if excluded else ""
    summary = (
        f"[ps5-auto] work={wt} 125b={int(needs_125b)} mgr={int(needs_manager)}{dom_s}{tm_s}{el_s}{warm_s}{excl_s} "
        f"-> {orch} / {solve_preset} ({pool_note})"
    )
    return {
        "mode": "auto",
        "orchestrator_model": orch,
        "solve_preset": solve_preset,
        "batch_preset": batch_preset,
        "sticky_4090_tier": chosen_tier,
        "work_type": wt,
        "needs_125b": needs_125b,
        "needs_manager": needs_manager,
        "tooling_domain": dom,
        "tool_mode": tm,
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
        "needs_125b": False,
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
