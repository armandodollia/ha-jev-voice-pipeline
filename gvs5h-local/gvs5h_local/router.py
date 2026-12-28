"""PS5 jev-decision smart cluster router for Auto and Daily modes with automatic GPU offload."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from . import served
from .gateway import fetch_cluster_availability, gateway_decision
from .presets import get_catalog, get_preset, load_config
from .routing_core import (
    ModelCatalog,
    RouteRequest,
    detect_explicit_model_request,
    inspect_request_media_and_tokens,
    map_effort_for_model,
    normalize_effort_override,
    select_route,
)
from .telemetry import get_telemetry_store
from .tooling import TOOLING_DOMAINS

WORK_TYPES = ("quick_chat", "research", "single_code", "hard_reasoning", "bulk_batch")
TOOL_MODES = ("none", "python", "standard")
BOARD_MODES = ("off", "peer_board", "file_shelf_only")
WATCHDOG_ACTIONS = ("continue", "nudge_synthesize", "force_wrap")
WATCHDOG_REASONS = ("making_progress", "repeating_tools", "over_exploring", "stuck_errors", "ready_to_answer")

_FORCE_AUDIT_RE = re.compile(
    r"\b(?:nano[- ]audit|gvs5h[- ]nano[- ]audit|white[- ]?box\s+audit|adversarial\s+audit)\b",
    re.IGNORECASE,
)
_FORCE_BATCH_RE = re.compile(
    r"\b(?:cascade[- ]?(?:fast[- ]?22|32|28[- ]?32k|8|glimmer[- ]?(?:8|22))|(?:22|27|31|32|41)[- ]?slot|bulk\s+batch|batch\s+of\s+\d+|gvs5h[_-]batch)\b",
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


def _tier_rank_map() -> dict[str, int]:
    cat = get_catalog()
    ranks = dict(cat.tier_ranks)
    if not ranks:
        ranks = {"home": 1, "swarm": 2, "glimmer": 3, "apex": 4, "deepseek": 5}
    return ranks


def _model_for_tier(tier_name: str) -> str:
    return get_catalog().model_for_4090_tier(tier_name)


def _default_node_model(node: str) -> str:
    return get_catalog().default_model_for_node(node)


# Per-slot input char thresholds leaving comfortable headroom for thinking + output tokens:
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
    return get_catalog().is_node_model(model, "rtx4090")


def is_3080_model(model: str | None) -> bool:
    return get_catalog().is_node_model(model, "rtx3080")


def is_m5_model(model: str | None) -> bool:
    return get_catalog().is_node_model(model, "m5_pro")


def tier_for_4090_model(model: str | None) -> str | None:
    return get_catalog().tier_4090_of(model)


def model_for_4090_tier(tier: str | None) -> str:
    return get_catalog().model_for_4090_tier(tier)


def _has_positive_clause_match(text: str, pattern: re.Pattern[str]) -> bool:
    """Return True iff `pattern` matches in a clause that contains no negation word."""
    if not text or not text.strip():
        return False
    from .routing_core import _CLAUSE_NEGATION_RE, _CLAUSE_SPLIT_RE

    norm = text.replace("\u2019", "'").replace("\u2018", "'")
    for m in pattern.finditer(norm):
        c_start = 0
        for sep in _CLAUSE_SPLIT_RE.finditer(norm[: m.start()]):
            c_start = sep.end()
        if _CLAUSE_NEGATION_RE.search(norm[c_start : m.start()]):
            continue
        return True
    return False


def _node_lease_blocks_model(cluster: dict[str, Any] | None, node: str, model_id: str) -> bool:
    """True when `node` holds an active external lease incompatible with dispatching `model_id`."""
    from .routing_core import _active_lease_for_node

    c = cluster or {}
    cat = get_catalog()
    lease_n = _active_lease_for_node(c.get("leases") if isinstance(c, dict) else None, node, c)
    if not lease_n or not (lease_n.get("profile") or lease_n.get("leased")):
        return False
    prof = cat.profile_of(model_id)
    if lease_n.get("profile") != prof:
        return True
    if cat.slots_of(model_id) == 1:
        return True
    return False


def _is_m5_usable(cluster: dict[str, Any] | None) -> bool:
    """True when Apple M5 Pro is available and not blocked by an active external lease."""
    c = cluster or {}
    m5 = c.get("m5_pro") or {}
    if not m5.get("available", True):
        return False
    m5_def = get_catalog().default_model_for_node("m5_pro")
    return not _node_lease_blocks_model(c, "m5_pro", m5_def)


def _is_3080_unknown_or_busy_legacy(cluster: dict[str, Any] | None) -> bool:
    """True when RTX 3080 holds an active legacy/uncatalogued profile or an idle foreign live model (Hard Rule B10)."""
    from .routing_core import _is_unknown_live_model

    c = cluster or {}
    r3 = c.get("rtx3080") or {}
    if not r3.get("available", True):
        return False
    cat = get_catalog()
    r3_m = r3.get("active_model")
    r3_act_s = int(r3.get("slots_active") or 0)
    r3_rec = cat.get(r3_m) if r3_m else None
    r3_cat_ok = bool(r3_rec and not r3_rec.get("unknown_live") and cat.node_of(r3_m) == "rtx3080")
    if r3_act_s > 0 and (not r3_cat_ok if (r3_m or r3.get("profile")) else False):
        return True
    if r3_m and _is_unknown_live_model(cat, str(r3_m), "rtx3080"):
        return True
    return False


def _r3_shared_lease_model(cluster: dict[str, Any] | None) -> str | None:
    """If RTX 3080 has an active multi-slot shared lease (e.g. swarm/micro), return that catalog model ID."""
    from .routing_core import _active_lease_for_node

    c = cluster or {}
    lease_n = _active_lease_for_node(c.get("leases") if isinstance(c, dict) else None, "rtx3080", c)
    if not lease_n or not lease_n.get("profile"):
        return None
    cat = get_catalog()
    mid = cat.normalize_backend_model("rtx3080", None, profile=str(lease_n["profile"]))
    if mid and cat.slots_of(mid) > 1 and not _node_lease_blocks_model(c, "rtx3080", mid):
        return mid
    return None


def _pick_3080_batch_preset(
    cluster: dict[str, Any],
    batch_chars: int,
    *,
    tools_off: bool,
    m5_ok: bool,
) -> tuple[str | None, str | None, str]:
    """Choose a lease-compatible 3080 (or M5+3080) batch preset, or (None, None, reason) if none fits."""
    cat = get_catalog()
    offload_64k = "offload-batch-64k" if "offload-batch-64k" in (load_config().get("presets") or {}) else "3080-only"
    r3_def = cat.default_model_for_node("rtx3080")
    r3_shared = _r3_shared_lease_model(cluster)
    if r3_shared:
        sh_prof = cat.profile_of(r3_shared)
        est_t = max(1, batch_chars // 3) + 6144
        if est_t <= cat.ctx_of(r3_shared) and batch_chars <= int(cat.ctx_of(r3_shared) * 2.2):
            if sh_prof == "micro":
                return (
                    ("offload-batch-16k" if m5_ok else "3080-micro"),
                    r3_shared,
                    ("1x M5 Pro + 8x 3080 16K (shared lease)" if m5_ok else "8x 3080-micro 16K (shared lease)"),
                )
            if sh_prof == "swarm":
                return (
                    ("offload-batch-32k" if m5_ok else "3080-swarm"),
                    r3_shared,
                    ("1x M5 Pro + 4x 3080 32K (shared lease)" if m5_ok else "4x 3080-swarm 32K (shared lease)"),
                )
        if m5_ok:
            return "mbp-1m", cat.default_model_for_node("m5_pro"), "1x M5 Pro 1M (3080 lease too small)"
        return None, None, "unavailable (3080 leased)"
    if m5_ok:
        if tools_off and batch_chars <= MICRO_16K_PROMPT_CHARS:
            return "offload-batch-16k", cat.default_model_for_node("m5_pro"), "1x M5 Pro + 8x 3080 16K"
        if batch_chars <= SWARM_32K_PROMPT_CHARS:
            return "offload-batch-32k", cat.default_model_for_node("m5_pro"), "1x M5 Pro + 4x 3080 32K"
        return offload_64k, cat.default_model_for_node("m5_pro"), "1x M5 Pro + 3080 offload"
    if tools_off and batch_chars <= MICRO_16K_PROMPT_CHARS:
        return "3080-micro", (cat.normalize_backend_model("rtx3080", None, profile="micro") or r3_def), "8x 3080-micro 16K"
    if batch_chars <= SWARM_32K_PROMPT_CHARS:
        return "3080-swarm", (cat.normalize_backend_model("rtx3080", None, profile="swarm") or r3_def), "4x 3080-swarm 32K"
    return "3080-only", r3_def, "1x 3080 1M"


def _is_4090_model_blocked(cluster: dict[str, Any] | None) -> bool:
    """True when RTX 4090 is offline, holding an overnight/unknown model, or saturated on a 1-slot model (ignores leases)."""
    c = cluster or {}
    r4 = c.get("rtx4090") or {}
    if not r4.get("available", True):
        return True
    act = r4.get("active_model")
    if act:
        cat = get_catalog()
        rec = cat.get(act)
        if rec is None or rec.get("unknown_live") or cat.is_overnight_only(act):
            return True
        if cat.slots_of(act) == 1 and int(r4.get("slots_active") or 0) > 0:
            return True
    return False


def _is_4090_blocked_for_auto(cluster: dict[str, Any] | None) -> bool:
    """True when RTX 4090 is offline, leased, holding an overnight/unknown model, or busy on a 1-slot model."""
    from .routing_core import _active_lease_for_node

    c = cluster or {}
    r4 = c.get("rtx4090") or {}
    if _is_4090_model_blocked(c):
        return True
    if r4.get("leased") or _active_lease_for_node(c.get("leases") if isinstance(c, dict) else None, "rtx4090", c):
        return True
    return False


def _preset_uses_4090(name: str) -> bool:
    """True when any model the preset dispatches lives on the RTX 4090 (fallback/escalation names don't count)."""
    def walk(v: Any) -> bool:
        if isinstance(v, str):
            return is_4090_model(v)
        if isinstance(v, dict):
            return any(walk(x) for k, x in v.items() if not re.search(r"desc|fallback|escalat", str(k)))
        return isinstance(v, (list, tuple)) and any(walk(x) for x in v)

    return walk((load_config().get("presets") or {}).get(name) or {})


def _preset_4090_profile(name: str) -> str | None:
    """Return the RTX 4090 profile required by preset `name`, or None if it does not dispatch to the 4090."""
    cat = get_catalog()
    found: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, str):
            if is_4090_model(v):
                prof = cat.profile_of(v)
                if prof:
                    found.append(prof)
        elif isinstance(v, dict):
            for k, x in v.items():
                if not re.search(r"desc|fallback|escalat", str(k)):
                    walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk((load_config().get("presets") or {}).get(name) or {})
    return found[0] if found else None


def _node_active_profile_blocks_model(cluster: dict[str, Any] | None, node: str, model_id: str) -> bool:
    """True when `node` has active in-flight slots on a different physical profile than `model_id`."""
    nst = (cluster or {}).get(node) or {}
    if int(nst.get("slots_active") or 0) <= 0:
        return False
    cat = get_catalog()
    act_m = nst.get("active_model")
    if act_m and (cat.get(str(act_m)) is None or (cat.get(str(act_m)) or {}).get("unknown_live")):
        return True
    act_prof = str(nst.get("profile") or "").strip().lower()
    if not act_prof and act_m:
        act_prof = str(cat.profile_of(str(act_m)) or "").strip().lower()
    want_prof = str(cat.profile_of(model_id) or "").strip().lower()
    return bool(act_prof and want_prof and act_prof != want_prof)


def _has_eligible_vision_node(
    cluster: dict[str, Any] | None,
    prompt_chars: int = 0,
    *,
    exclude_4090: bool = False,
) -> bool:
    """True when at least one online, unleased, unblocked node can serve an image request."""
    cat = get_catalog()
    est_toks = max(1, prompt_chars // 3) + 1500
    r4_blocked = exclude_4090 or _is_4090_model_blocked(cluster)
    for mid, rec in cat.all_models().items():
        if rec.get("kind") in ("auto", "jev") or rec.get("tier") == "decision":
            continue
        if cat.is_overnight_only(mid) or "image" not in cat.modalities_of(mid):
            continue
        node = str(rec.get("node") or "")
        nst = (cluster or {}).get(node) or {}
        if not nst.get("available"):
            continue
        if _node_lease_blocks_model(cluster, node, mid) or (node == "rtx4090" and r4_blocked):
            continue
        if node == "rtx3080" and _is_3080_unknown_or_busy_legacy(cluster):
            continue
        if _node_active_profile_blocks_model(cluster, node, mid):
            continue
        if node == "m5_pro" and not nst.get("vision", False):
            continue
        if (est_toks + 2048) > cat.ctx_of(mid):
            continue
        return True
    return False


def _pick_vision_model(
    cluster: dict[str, Any],
    prompt_chars: int = 0,
    *,
    prefer_frontier: bool = False,
    exclude_4090: bool = False,
) -> str:
    cat = get_catalog()
    est_toks = max(1, prompt_chars // 3) + 1500
    r4_blocked = exclude_4090 or _is_4090_model_blocked(cluster)
    cands: list[tuple[int, int, int, str]] = []
    for mid, rec in cat.all_models().items():
        if rec.get("kind") in ("auto", "jev") or rec.get("tier") == "decision":
            continue
        if cat.is_overnight_only(mid) or "image" not in cat.modalities_of(mid):
            continue
        node = str(rec.get("node") or "")
        nst = (cluster or {}).get(node) or {}
        if not nst.get("available"):
            continue
        if _node_lease_blocks_model(cluster, node, mid) or (node == "rtx4090" and r4_blocked):
            continue
        if node == "rtx3080" and _is_3080_unknown_or_busy_legacy(cluster):
            continue
        if _node_active_profile_blocks_model(cluster, node, mid):
            continue
        if node == "m5_pro" and not nst.get("vision", False):
            continue
        if (est_toks + 2048) > cat.ctx_of(mid):
            continue
        rank = int(rec.get("rank") or 1)
        if prefer_frontier:
            cands.append((-rank, 0, 0, mid))
        else:
            # Daily / non-frontier vision: avoid heavy preserve_warm swaps (e.g. mistral5-3080) when light vision fits!
            node_pri = 0 if node == "rtx4090" else (1 if node == "rtx3080" else 2)
            heavy_pri = 1 if (rec.get("preserve_warm") or rank >= 4) else 0
            cands.append((node_pri, heavy_pri, rank, mid))
    if cands:
        cands.sort()
        return cands[0][3]
    # Fallback: an unblocked online vision node, else one to wait on, else whatever is online (never an offline node)
    node_order = ("rtx3080", "m5_pro") if exclude_4090 else ("rtx4090", "rtx3080", "m5_pro")
    online = [n for n in node_order if ((cluster or {}).get(n) or {}).get("available")]
    capable = [n for n in online if n != "m5_pro" or ((cluster or {}).get(n) or {}).get("vision", False)]
    for n in capable:
        dm = cat.default_model_for_node(n)
        if (
            not _node_lease_blocks_model(cluster, n, dm)
            and not _node_active_profile_blocks_model(cluster, n, dm)
            and not (n == "rtx3080" and _is_3080_unknown_or_busy_legacy(cluster))
            and not (n == "rtx4090" and r4_blocked)
        ):
            return dm
    for n in capable + online:
        nst = (cluster or {}).get(n) or {}
        if int(nst.get("slots_active") or 0) > 0 and nst.get("active_model"):
            return str(nst["active_model"])
        return cat.default_model_for_node(n)
    return cat.default_model_for_node("rtx3080" if exclude_4090 else "rtx4090")


def pick_3080_orchestrator_model(
    cluster: dict[str, Any] | None,
    solve_preset: str = "",
    *,
    prompt_chars: int = 0,
    needs_vision: bool = False,
) -> str:
    """Choose a non-4090 arm to orchestrate heavy 4090 sessions with zero 4090 KV eviction."""
    cat = get_catalog()
    c = cluster or {}
    r3 = c.get("rtx3080") or {}
    if needs_vision:
        # Keep the 4090 free only when a helper can really serve the image (online, right profile, enough context)
        helper_ok = _has_eligible_vision_node(c, prompt_chars=prompt_chars, exclude_4090=True)
        return _pick_vision_model(c, prompt_chars=prompt_chars, prefer_frontier=True, exclude_4090=helper_ok)
    cand = ""
    r3_blocked = _is_3080_unknown_or_busy_legacy(c)
    if r3.get("available", True) and not r3_blocked:
        sp = (solve_preset or "").strip()
        est_toks = max(1, prompt_chars // 3)
        # Match preset's 3080 test-board profile first so orchestrator and test board share one 3080 profile (zero swap!)
        if sp in ("gvs5h-nano-swarm32k", "gvs5h-nano-audit") and prompt_chars <= 48000:
            want_prof = "swarm"
        elif sp == "gvs5h-nano-board" and (est_toks + 4096) <= cat.ctx_of(cat.normalize_backend_model("rtx3080", None, profile="256k")):
            want_prof = "256k"
        else:
            active = str(r3.get("active_model") or "")
            if active and cat.is_node_model(active, "rtx3080") and (est_toks + 4096) <= cat.ctx_of(active):
                cand = active
            want_prof = cat.profile_of(cat.default_model_for_node("rtx3080")) or "1m"
        if not cand:
            cand = cat.normalize_backend_model("rtx3080", None, profile=want_prof) or cat.default_model_for_node("rtx3080")
        if cand and not _node_lease_blocks_model(c, "rtx3080", cand) and not _node_active_profile_blocks_model(c, "rtx3080", cand):
            return cand
    if _is_m5_usable(c):
        return cat.default_model_for_node("m5_pro")
    if cand and not r3_blocked and not _node_lease_blocks_model(c, "rtx3080", cand) and _is_4090_blocked_for_auto(c):
        return cand  # Wait for the busy 3080 instead of evicting a busy, leased or overnight 4090 model
    return cat.model_for_4090_tier("apex")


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
                "direct_solve",
                "tooling_domain",
                "tool_mode",
                "board_mode",
                "action",
                "reason",
                "ui_visual",
                "hard_coding",
                "is_trivial",
                "multi_file",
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
    use_remote: bool = True,
    catalog: ModelCatalog | None = None,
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
        "Set needs_apex=true ONLY when a frontier reasoning model is genuinely needed (hard reasoning, tough crypto/RE, subtle multi-file bugs, deep algorithms, large/long-context synthesis, or complex RFC/compiler/consensus specs). "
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
        "'peer_board' ONLY when the user explicitly requests a peer board / test swarm, or for weak-verify non-frontier code review/bug-triage; "
        "'file_shelf_only' for sibling shared-discovery batches (firmware RE functions, multi-file refactors sharing structs/helpers) or tight 16K slots; "
        "'off' for quick_chat, standard/frontier single coding tasks (solo defaults auto-escalate on verify fail), or independent high-throughput verified batch items."
    )

    meta: dict[str, Any] = {}
    extracted: dict[str, Any] = {}
    source = "ps5"
    if use_remote:
        call_decision = decision_fn or gateway_decision
        try:
            out = call_decision(instructions, [clean[:3000]], schema, model=gate_model, meta=meta)
            extracted = _extract_decision_fields(out)
        except Exception:
            source = "fallback"
    else:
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

    # Model-agnostic explicit directive detection (rejects negations & meta-questions!)
    cat = catalog or get_catalog()
    explicit_model, explicit_kw = detect_explicit_model_request(clean, cat)
    explicit_tier = cat.tier_4090_of(explicit_model) if explicit_model else None
    explicit_rank = cat.rank_of(explicit_model) if explicit_model else 0

    wants_audit_pos = _has_positive_clause_match(clean, _FORCE_AUDIT_RE)
    if wants_audit_pos or (explicit_model and explicit_rank >= 4):
        needs_apex = True
        if wt in ("quick_chat", "single_code"):
            wt = "hard_reasoning"
    if task_count >= 3 or _has_positive_clause_match(clean, _FORCE_BATCH_RE):
        wt = "bulk_batch"
    elif wt == "bulk_batch" and task_count == 1 and _SWARM_EXPLORE_RE.search(clean):
        wt = "research"

    # Keep 'standard' (6-tool single-step loop) strictly for trivial single-file edits/tiny lookups;
    # hard reasoning, frontier tasks, and non-trivial verified builds batch far faster in 'python' mode.
    if tool_mode == "standard" and (wt == "hard_reasoning" or needs_apex or (has_verify_cmd and eff_chars >= 400)):
        tool_mode = "python"

    board_explicit: str | None = None
    if _DISABLE_BOARD_RE.search(clean):
        board_mode = "off"
        board_explicit = "off"
    elif _has_positive_clause_match(clean, _FORCE_BOARD_RE):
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
        "explicit_model": explicit_model,
        "explicit_keyword": explicit_kw,
        "wants_nano": bool(wants_audit_pos or explicit_tier == "apex"),
        "wants_glimmer": bool(explicit_tier == "glimmer"),
        "wants_deepseek": bool(explicit_tier == "deepseek"),
        "wants_audit": bool(wants_audit_pos),
        "ui_visual": _coerce_bool(extracted.get("ui_visual"), False),
        "elapsed_s": meta.get("elapsed_s"),
        "source": source if source == "ps5" else "unknown",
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

    _cat_bp = get_catalog()
    _r4_def_m = _cat_bp.default_model_for_node("rtx4090")
    r4_info = (cluster.get("rtx4090") or {}) if isinstance(cluster, dict) else {}
    has_4090_raw = bool(r4_info.get("available", True))
    r4_unavailable_for_rescue = (
        (_is_4090_model_blocked(cluster) or _node_lease_blocks_model(cluster, "rtx4090", _r4_def_m))
        if norm_mode == "daily"
        else _is_4090_blocked_for_auto(cluster)
    )
    has_4090 = has_4090_raw
    r3_bp = (cluster.get("rtx3080") or {}) if isinstance(cluster, dict) else {}
    has_3080_raw = bool(r3_bp.get("available", True))
    r3_bp_leased_all = bool(
        has_3080_raw
        and all(
            _node_lease_blocks_model(cluster, "rtx3080", mid)
            for mid, rec in _cat_bp.all_models().items()
            if rec.get("node") == "rtx3080" and rec.get("kind") not in ("auto", "jev")
        )
    )
    has_3080 = bool(has_3080_raw and not _is_3080_unknown_or_busy_legacy(cluster) and not r3_bp_leased_all)
    r3_micro_m = _cat_bp.normalize_backend_model("rtx3080", None, profile="micro") or "qwen4-3080-micro"
    r3_swarm_m = _cat_bp.normalize_backend_model("rtx3080", None, profile="swarm") or "qwen4-3080-swarm"
    r3_def_m_bp = _cat_bp.default_model_for_node("rtx3080")
    r3_micro_ok = bool(has_3080 and not _node_lease_blocks_model(cluster, "rtx3080", r3_micro_m))
    r3_swarm_ok = bool(has_3080 and not _node_lease_blocks_model(cluster, "rtx3080", r3_swarm_m))
    r3_offload_ok = bool(has_3080 and not _node_lease_blocks_model(cluster, "rtx3080", r3_def_m_bp))
    has_m5 = _is_m5_usable(cluster)
    live_nodes = int(has_4090) + int(has_3080) + int(has_m5)
    tight_16k = (
        (not has_4090 and not has_m5 and r3_micro_ok and tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS)
        or (r3_micro_ok and tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS and chosen_tier == "micro")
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

    # Helper to pick the right hard-tail rescue preset for the active mode/context tier (respecting physical 4090 profile!)
    _r4_def_p = _cat_bp.profile_of(_r4_def_m)
    _r4_act_m = r4_info.get("active_model")
    _r4_act_p = (
        _cat_bp.profile_of(_r4_act_m) or str(r4_info.get("profile") or "").strip().lower() or None
    ) if (int(r4_info.get("slots_active") or 0) > 0 and (_r4_act_m or r4_info.get("profile"))) else None

    def _rescue_preset() -> str | None:
        if norm_mode == "daily":
            if has_4090 and not r4_unavailable_for_rescue and not (_r4_act_p and _r4_def_p and _r4_act_p != _r4_def_p):
                return "gvs5h-daily-256k" if prompt_chars > 180000 else "gvs5h-daily"
            if has_m5 and r3_offload_ok:
                return "gvs5h-offload"
            return "micro-board-16k" if (r3_micro_ok and tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS) else None
        if not has_4090 or r4_unavailable_for_rescue:
            if has_m5 and r3_offload_ok:
                return "gvs5h-offload"
            if r3_micro_ok:
                return "micro-board-16k" if (tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS) else None
            return None
        if chosen_tier == "apex" or wants_nano:
            cand_r = "gvs5h-nano-swarm32k" if (prompt_chars <= 120000 and r3_swarm_ok) else "gvs5h-nano-board"
        elif chosen_tier == "glimmer" or wants_glimmer:
            cand_r = "gvs5h-glimmer-board"
        elif prompt_chars <= MICRO_16K_PROMPT_CHARS and tools_off and r3_micro_ok:
            cand_r = "micro-board-16k"
        elif prompt_chars <= SWARM_32K_PROMPT_CHARS:
            cand_r = "swarm-board-32k"
        else:
            cand_r = "gvs5h-qwen4-256k-board"
        if _r4_act_p and _preset_4090_profile(cand_r) not in (None, _r4_act_p):
            if has_m5 and r3_offload_ok:
                return "gvs5h-offload"
            return "micro-board-16k" if (r3_micro_ok and tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS) else None
        return cand_r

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

    # Determine whether single-task board should activate.
    # Opus N3: In auto mode, upfront peer boards are strictly explicit opt-in (board_explicit == "peer_board")
    # or explicit audit opt-in (wants_audit) — NEVER triggered by a PS5 peer_board guess!
    wants_audit = bool(classification.get("wants_audit"))
    if norm_mode == "auto":
        want_board = (explicit == "peer_board") or wants_audit
    else:
        want_board = (explicit == "peer_board") or (req_bm == "peer_board")
    if not want_board:
        esc_preset = _rescue_preset() if has_verify_cmd else None
        return {
            "board_enabled": False,
            "board_mode": "escalate_only" if (esc_preset and chosen_tier in ("apex", "glimmer")) else ("file_shelf_only" if req_bm == "file_shelf_only" else "off"),
            "board_preset": None,
            "escalate_board_preset": esc_preset,
            "shared_shelf_batch": req_bm == "file_shelf_only",
            "max_posts_per_seat": 2 if tight_16k else None,
            "reason": "frontier_solo_default_board_opt_in" if chosen_tier in ("apex", "glimmer") else "single_fast_path",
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
    # Guard explicit boards when 4090 is leased/busy/holding overnight/unknown model so we NEVER emit a 4090 preset!
    cat = get_catalog()
    r4 = (cluster or {}).get("rtx4090") or {}
    r4_def_m = cat.default_model_for_node("rtx4090")
    r4_def_prof = cat.profile_of(r4_def_m)
    r4_act_m = r4.get("active_model")
    r4_act_prof = (
        cat.profile_of(r4_act_m) or str(r4.get("profile") or "").strip().lower() or None
    ) if (int(r4.get("slots_active") or 0) > 0 and (r4_act_m or r4.get("profile"))) else None
    if norm_mode == "daily":
        r4_blocked_b = bool(
            _is_4090_model_blocked(cluster)
            or _node_lease_blocks_model(cluster, "rtx4090", r4_def_m)
            or (r4_act_prof and r4_def_prof and r4_act_prof != r4_def_prof)
        )
    else:
        r4_blocked_b = _is_4090_blocked_for_auto(cluster)
    if norm_mode == "daily" or r4_blocked_b:
        if has_4090 and not r4_blocked_b:
            preset_name = "daily-board" if explicit == "peer_board" else ("gvs5h-daily-256k" if prompt_chars > 180000 else "gvs5h-daily")
            reason = "daily_explicit_board" if explicit == "peer_board" else "daily_gvs5h_test_board"
        elif has_m5 and r3_offload_ok:
            preset_name = "gvs5h-offload"
            reason = "offload_explicit_board" if explicit == "peer_board" else "offload_gvs5h_test_board"
        elif r3_micro_ok and prompt_chars <= MICRO_16K_PROMPT_CHARS:
            preset_name = "micro-board-16k"
            reason = "offload_3080_2seat_board"
        elif has_3080:
            # 3080-only with prompt >16K or 3080 leased to non-micro profile: never emit conflicting micro-board-16k!
            return {
                "board_enabled": False,
                "board_mode": "off",
                "board_preset": None,
                "escalate_board_preset": None,
                "shared_shelf_batch": False,
                "max_posts_per_seat": 0,
                "reason": "offload_3080_prompt_exceeds_16k_board",
            }
        elif has_m5:
            preset_name = "mbp-1m"
            reason = "offload_m5_only"
        else:
            # 4090-only cluster with 4090 blocked: never emit an offline mbp-1m board!
            return {
                "board_enabled": False,
                "board_mode": "off",
                "board_preset": None,
                "escalate_board_preset": None,
                "shared_shelf_batch": False,
                "max_posts_per_seat": 0,
                "reason": "offload_no_helper_nodes",
            }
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
        if prompt_chars <= 120000 and r3_swarm_ok:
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

    # Gemini #1: Never emit an explicit Auto 4090 board whose physical profile conflicts with an actively serving 4090 profile!
    if r4_act_prof and _preset_4090_profile(preset_name) not in (None, r4_act_prof):
        if has_m5 and r3_offload_ok:
            preset_name = "gvs5h-offload"
            reason = "offload_active_4090_profile_conflict"
        elif r3_micro_ok and prompt_chars <= MICRO_16K_PROMPT_CHARS:
            preset_name = "micro-board-16k"
            reason = "offload_3080_active_4090_conflict"
        elif has_m5:
            preset_name = "mbp-1m"
            reason = "offload_m5_active_4090_conflict"
        else:
            return {
                "board_enabled": False,
                "board_mode": "off",
                "board_preset": None,
                "escalate_board_preset": None,
                "shared_shelf_batch": False,
                "max_posts_per_seat": 0,
                "reason": "active_4090_profile_conflict_no_helpers",
            }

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
    typical_prompt_chars: int | None = None,
    excluded: list[str],
    worker_tools_off: bool = False,
    needs_vision: bool = False,
    needs_video: bool = False,
    has_verify_cmd: bool = False,
    task_count: int = 1,
) -> dict[str, Any]:
    """Route when RTX 4090 is gaming/vram_blocked/offline (automatic offload)."""
    cat = get_catalog()
    offload_64k = "offload-batch-64k" if "offload-batch-64k" in (load_config().get("presets") or {}) else "3080-only"
    batch_chars = typical_prompt_chars if (typical_prompt_chars is not None and typical_prompt_chars > 0) else prompt_chars
    has_3080 = bool((cluster.get("rtx3080") or {}).get("available", True))
    has_m5 = _is_m5_usable(cluster)
    m5_has_vision = bool((cluster.get("m5_pro") or {}).get("vision", False)) or ("image" in cat.modalities_of(cat.default_model_for_node("m5_pro")))
    r3_st = cluster.get("rtx3080") or {}
    r3_act_slots = int(r3_st.get("slots_active") or 0)
    r3_act_m = r3_st.get("active_model")
    r3_act_rec = cat.get(r3_act_m) if r3_act_m else None
    r3_act_catalogued = bool(r3_act_rec and not r3_act_rec.get("unknown_live") and cat.node_of(r3_act_m) == "rtx3080")
    r3_act_prof = str(r3_st.get("profile") or (cat.profile_of(r3_act_m) if r3_act_catalogued else "") or "").strip().lower()
    r3_act_ctx = int(r3_st.get("n_ctx") or (cat.ctx_of(r3_act_m) if r3_act_catalogued else 0))
    r3_busy_legacy = bool(has_3080 and _is_3080_unknown_or_busy_legacy(cluster))
    r3_def = cat.default_model_for_node("rtx3080")
    r3_leased_all = bool(
        has_3080
        and all(
            _node_lease_blocks_model(cluster, "rtx3080", mid)
            for mid, rec in cat.all_models().items()
            if rec.get("node") == "rtx3080" and rec.get("kind") not in ("auto", "jev")
        )
    )
    r3_usable_with_m5 = bool(has_3080 and not r3_busy_legacy and not r3_leased_all and not _node_lease_blocks_model(cluster, "rtx3080", r3_def))
    wt = classification.get("work_type", "single_code")
    needs_apex = bool(classification.get("needs_apex") or classification.get("needs_125b"))
    wants_nano = bool(classification.get("wants_nano"))
    r3_frontier = next(
        (mid for mid, rec in cat.all_models().items() if rec.get("node") == "rtx3080" and int(rec.get("rank") or 0) >= 4),
        r3_def,
    )
    r3_frontier_vis = "image" in cat.modalities_of(r3_frontier)
    r3_frontier_chars = int(cat.ctx_of(r3_frontier, 1048576) * 2.4)
    use_3080_frontier = (
        mode == "auto"
        and has_3080
        and not r3_busy_legacy
        and not _node_lease_blocks_model(cluster, "rtx3080", r3_frontier)
        and not (has_m5 and _node_active_profile_blocks_model(cluster, "rtx3080", r3_frontier))
        and (not needs_vision or r3_frontier_vis)
        and (wt != "bulk_batch" or (wants_nano and r3_act_m == r3_frontier))
        and prompt_chars <= r3_frontier_chars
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

    m5_def = cat.default_model_for_node("m5_pro")
    r3_def_chars = int(cat.ctx_of(r3_def, 1048576) * 2.4)
    r3_unavail = False
    vision_unavail = False
    all_off = False
    if needs_video:
        # Neither 3080 nor M5 supports video — mark unavailable rather than misrouting video to text/image-only nodes
        orch = m5_def
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "unavailable (video requires 4090)"
    elif needs_vision:
        if not _has_eligible_vision_node(cluster, prompt_chars=prompt_chars, exclude_4090=True):
            vision_unavail = True
            orch = m5_def if has_m5 else r3_def
            solve_preset = "mbp-1m" if has_m5 else "3080-only"
            batch_preset = solve_preset
            pool_desc = "unavailable (no eligible vision node)"
        else:
            orch = _pick_vision_model(cluster, prompt_chars=prompt_chars, prefer_frontier=use_3080_frontier, exclude_4090=True)
            if use_3080_frontier and cat.node_of(orch) == "rtx3080" and cat.rank_of(orch) >= 4:
                solve_preset = "nano-3080-solo"
                batch_preset = offload_64k
                pool_desc = f"3080 frontier vision ({orch})"
            elif cat.node_of(orch) == "rtx3080":
                solve_preset = "3080-only"
                batch_preset = "3080-only"
                pool_desc = f"3080 vision ({orch})"
            else:
                solve_preset = "mbp-1m"
                batch_preset = "mbp-1m"
                pool_desc = f"M5 Pro ({orch})"
    elif has_m5 and prompt_chars > max(r3_def_chars, r3_frontier_chars):
        orch = m5_def
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "1x M5 Pro full-ctx"
    elif has_m5 and r3_usable_with_m5:
        orch = m5_def
        if use_3080_frontier:
            solve_preset = "nano-3080-solo" if (has_verify_cmd and not classification.get("needs_manager")) else "gvs5h-offload-nano"
        elif board_policy["board_enabled"] and board_policy["board_preset"] and not _preset_uses_4090(board_policy["board_preset"]):
            solve_preset = board_policy["board_preset"]
        else:
            solve_preset = "gvs5h-offload"
        if mode == "auto" and wt == "bulk_batch" and worker_tools_off and batch_chars <= MICRO_16K_PROMPT_CHARS:
            batch_preset = "offload-batch-16k"
            pool_desc = "1x M5 Pro + 8x 3080 16K"
        elif mode == "auto" and wt == "bulk_batch" and batch_chars <= SWARM_32K_PROMPT_CHARS:
            batch_preset = "offload-batch-32k"
            pool_desc = "1x M5 Pro + 4x 3080 32K"
        elif use_3080_frontier:
            batch_preset = offload_64k
            pool_desc = "3080 frontier + 1x M5 Pro 1M"
        else:
            batch_preset = offload_64k
            pool_desc = "1x M5 Pro + 3080 offload"
    elif has_m5:
        orch = m5_def
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "1x M5 Pro 1M"
    elif has_3080:
        # Reserve room for system prompt, tool specs, output tokens, AND the solver's 2.4x pack_context_files budget!
        # Astra R20 #4: For bulk batches (both Auto and Daily), size shared/warm 3080 reuse against median `batch_chars`
        # so one oversized outlier doesn't drop fitting siblings (solve_batch declines/promotes the outlier individually).
        eff_r3_chars = batch_chars if (wt == "bulk_batch" or task_count >= 3) else prompt_chars
        est_toks_o = max(1, eff_r3_chars // 3) + 6144
        r3_shared_m = _r3_shared_lease_model(cluster)
        r3_reuse_cand = (
            str(r3_act_m)
            if (r3_act_slots > 0 and r3_act_catalogued and r3_act_m)
            else (r3_shared_m if (r3_shared_m and not r3_busy_legacy) else "")
        )
        r3_reuse_fits = bool(
            r3_reuse_cand
            and est_toks_o <= cat.ctx_of(r3_reuse_cand)
            and eff_r3_chars <= int(cat.ctx_of(r3_reuse_cand) * 2.2)
            and not _node_lease_blocks_model(cluster, "rtx3080", r3_reuse_cand)
        )
        r3_warm_reusable = bool(
            r3_reuse_fits
            and (not use_3080_frontier or r3_reuse_cand == r3_frontier)
            and not (board_policy["board_enabled"] and board_policy["board_preset"])
            and not (mode == "auto" and wt == "bulk_batch" and not r3_shared_m)
        )
        if use_3080_frontier:
            orch = r3_frontier
            solve_preset = "nano-3080-solo"
            batch_preset = "nano-3080-solo" if (task_count <= 4 or r3_act_m == r3_frontier) else "3080-only"
            pool_desc = f"3080 frontier ({r3_frontier})"
        elif r3_warm_reusable:
            orch = r3_reuse_cand
            w_prof = cat.profile_of(orch)
            if w_prof == "swarm":
                solve_preset = batch_preset = "3080-swarm"
                pool_desc = "4x 3080-swarm 32K (warm)"
            elif w_prof == "micro":
                solve_preset = batch_preset = "3080-micro"
                pool_desc = "8x 3080-micro 16K (warm)"
            elif w_prof == "mistral5":
                solve_preset = batch_preset = "nano-3080-solo"
                pool_desc = f"3080 frontier ({orch}, warm)"
            else:
                solve_preset = batch_preset = "3080-only"
                pool_desc = f"1x 3080 {w_prof or '1m'} (warm)"
        elif board_policy["board_enabled"] and board_policy["board_preset"]:
            r3_micro = cat.normalize_backend_model("rtx3080", None, profile="micro") or r3_def
            orch = r3_micro if board_policy["board_preset"] == "micro-board-16k" else r3_def
            solve_preset = board_policy["board_preset"]
            batch_preset = "3080-micro" if worker_tools_off and prompt_chars <= MICRO_16K_PROMPT_CHARS else "3080-only"
            pool_desc = "2x 3080-micro 16K board" if solve_preset == "micro-board-16k" else "1x 3080 1M"
        elif mode == "auto" and wt == "bulk_batch":
            bp_sel, orch_sel, desc_sel = _pick_3080_batch_preset(cluster, batch_chars, tools_off=worker_tools_off, m5_ok=False)
            if bp_sel and orch_sel:
                orch = orch_sel
                solve_preset = batch_preset = bp_sel
                pool_desc = desc_sel
            else:
                orch = r3_def
                solve_preset = batch_preset = "3080-only"
                r3_unavail = True
                pool_desc = desc_sel
        else:
            orch = r3_def
            solve_preset = "3080-only"
            batch_preset = "3080-only"
            pool_desc = "1x 3080 1M"
        # Refuse ONLY when 3080 is actively serving an uncatalogued/legacy profile (cannot swap back) OR held by a conflicting lease!
        # A busy catalogued profile with no conflicting lease queues, drains, and swaps cleanly in Strata3080Coordinator.
        if r3_busy_legacy:
            r3_unavail = True
            pool_desc = f"unavailable (3080 busy on {r3_act_prof or r3_act_m or 'legacy'})"
        if not r3_unavail and _node_lease_blocks_model(cluster, "rtx3080", orch):
            r3_unavail = True
            pool_desc = "unavailable (3080 leased)"
    else:
        all_off = True
        orch = m5_def
        solve_preset = "mbp-1m"
        batch_preset = "mbp-1m"
        pool_desc = "unavailable (no compute nodes online)"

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
        "unavailable": bool(needs_video or vision_unavail or r3_unavail or all_off),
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
    needs_video: bool = False,
    requested_effort: str | None = None,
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
            typical_prompt_chars=typical_prompt_chars,
            excluded=excluded,
            worker_tools_off=tools_off,
            needs_vision=needs_vision,
            needs_video=needs_video,
            has_verify_cmd=has_verify_cmd,
            task_count=task_count,
        )

    wt = str(classification.get("work_type") or "single_code")
    needs_apex = bool(classification.get("needs_apex") or classification.get("needs_125b"))
    wants_glimmer = bool(classification.get("wants_glimmer"))
    needs_manager = bool(classification.get("needs_manager"))
    warm_4090_model = r4.get("active_model")
    warm_4090_tier = tier_for_4090_model(warm_4090_model)

    # --- DAILY MODE: zero heavy 4090 swap, always home, Hermes-safe (offload when 4090 is leased/protected/busy!) ---
    from .routing_core import _active_lease_for_node, _is_unknown_live_model

    cat = get_catalog()
    tier_rank = _tier_rank_map()
    r4_active_slots = int(r4.get("slots_active") or 0)
    r4_lease_info = _active_lease_for_node(cluster.get("leases") if isinstance(cluster, dict) else None, "rtx4090", cluster)
    r4_shared_lease_prof = None
    if r4_lease_info and r4_lease_info.get("profile"):
        _lp_m = cat.normalize_backend_model("rtx4090", None, profile=str(r4_lease_info["profile"]))
        if _lp_m and cat.slots_of(_lp_m) > 1 and not _node_lease_blocks_model(cluster, "rtx4090", _lp_m):
            r4_shared_lease_prof = str(r4_lease_info["profile"]).strip().lower()
    warm_4090_prof = (
        (cat.profile_of(warm_4090_model) or str(r4.get("profile") or "").strip().lower() or None)
        if (r4_active_slots > 0 and (warm_4090_model or r4.get("profile")))
        else r4_shared_lease_prof
    )
    if norm_mode == "daily":
        r4_default_m = cat.default_model_for_node("rtx4090")
        r4_default_prof = cat.profile_of(r4_default_m)
        # Opus NB #1: A shared multi-slot `home` lease does NOT block Daily's own `home` profile!
        r4_lease_blocks_home = _node_lease_blocks_model(cluster, "rtx4090", r4_default_m)
        r4_model_blocks_home = bool(
            warm_4090_model
            and (
                cat.is_overnight_only(warm_4090_model)
                or cat.get(warm_4090_model) is None
                or (cat.get(warm_4090_model) or {}).get("unknown_live", False)
                or (cat.slots_of(warm_4090_model) == 1 and r4_active_slots > 0)
            )
        )
        r4_daily_blocked = bool(
            r4_lease_blocks_home
            or r4_model_blocks_home
            or (warm_4090_prof and r4_default_prof and warm_4090_prof != r4_default_prof)
        )
        # Offload when 4090 is blocked and a helper node is online, OR when vision/video cannot run on any eligible node!
        if (
            (r4_daily_blocked and (has_3080 or has_m5))
            or (needs_vision and not _has_eligible_vision_node(cluster, prompt_chars=prompt_chars))
            or (needs_video and r4_daily_blocked)
        ):
            return _offload_route(
                "daily",
                classification,
                cluster,
                prompt_chars=prompt_chars,
                typical_prompt_chars=typical_prompt_chars,
                excluded=excluded,
                worker_tools_off=tools_off,
                needs_vision=needs_vision,
                needs_video=needs_video,
                has_verify_cmd=has_verify_cmd,
                task_count=task_count,
            )
        daily_unavail = bool(r4_daily_blocked)
        orch = cat.default_model_for_node("rtx4090")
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
        batch_preset = "daily-batch" if "daily-batch" in (load_config().get("presets") or {}) else "daily"
        active_workers = ["1x 4090 home"]
        if has_m5:
            active_workers.append("1x M5")
        if has_3080:
            active_workers.append("1x 3080 1M")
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
            "unavailable": daily_unavail,
            "cluster": cluster,
            "summary": summary,
        }

    # --- AUTO MODE: single unified select_route() decision + upward-only sticky session tier ---
    wants_deepseek = bool(classification.get("wants_deepseek"))
    wants_audit = bool(classification.get("wants_audit"))
    explicit_model = classification.get("explicit_model")
    ui_visual = bool(classification.get("ui_visual"))
    board_explicit_off = classification.get("board_explicit") == "off"

    # Compute the SINGLE authoritative route decision via shared routing_core.select_route()
    eff_diff = (
        "extreme"
        if wants_deepseek
        else ("frontier" if (wt == "hard_reasoning" or needs_apex or wants_audit) else ("trivial" if wt == "quick_chat" else "standard"))
    )
    est_msgs = [{"role": "user", "content": "x" * max(1, min(prompt_chars, 3000000))}]
    fp = inspect_request_media_and_tokens(est_msgs)
    if needs_vision:
        fp.modalities.add("image")
        fp.media_tokens += 1500
        fp.total_prompt_tokens += 1500
        fp.total_footprint_tokens += 1500
    if needs_video:
        fp.modalities.add("video")
        fp.media_tokens += 8000
        fp.total_prompt_tokens += 8000
        fp.total_footprint_tokens += 8000
    tel_snap = get_telemetry_store().snapshot_all() if os.environ.get("GVS5H_ROUTER", "").lower() != "legacy" else {}
    sticky_session_model = model_for_4090_tier(sticky_4090_tier) if sticky_4090_tier in tier_rank else None
    unified_dec = select_route(
        RouteRequest(
            user_text="",
            footprint=fp,
            allow_apex=True,
            allow_extreme=wants_deepseek,
            difficulty=eff_diff,
            ui_visual=ui_visual,
            is_batch=(wt == "bulk_batch" or task_count >= 3),
            explicit_model=explicit_model,
            session_model=sticky_session_model,
            requested_effort=requested_effort,
        ),
        cat,
        cluster,
        leases=cluster.get("leases") if isinstance(cluster, dict) else None,
        telemetry=tel_snap,
    )

    # Usable helper checks (respecting M5 leases, 3080 leases, busy legacy, and idle foreign 3080 models!)
    m5_ok = _is_m5_usable(cluster)
    r3_ok = bool(
        has_3080
        and not _is_3080_unknown_or_busy_legacy(cluster)
        and not all(
            _node_lease_blocks_model(cluster, "rtx3080", mid)
            for mid, rec in cat.all_models().items()
            if rec.get("node") == "rtx3080" and rec.get("kind") not in ("auto", "jev")
        )
    )

    # Opus R16 + Astra R17 #4 + Astra R19 #4c + Gemini R17 #3A:
    # Redirect to _offload_route (which queues/drains/swaps cleanly via Strata3080Coordinator) when:
    # 1) unified_dec is unavailable while helpers can queue,
    # 2) unified_dec would evict a protected/overnight/unknown 4090 model while helpers can queue, or
    # 3) unified_dec chose an undersized warm 3080 profile (< eff_chars / 2.2) for a text solve while 3080 1M is unleased.
    is_batch_req = bool(wt == "bulk_batch" or task_count >= 3)
    batch_chars = typical_prompt_chars if (typical_prompt_chars is not None and typical_prompt_chars > 0) else prompt_chars
    eff_pack_chars = batch_chars if is_batch_req else prompt_chars
    dec_base = unified_dec.base_model or unified_dec.model
    dec_node = cat.node_of(dec_base) if dec_base else ""
    r4_evicts_protected = bool(
        not unified_dec.unavailable
        and dec_node == "rtx4090"
        and warm_4090_model
        and (cat.is_overnight_only(warm_4090_model) or _is_unknown_live_model(cat, warm_4090_model, "rtx4090"))
        and not wants_deepseek
        and not explicit_model
    )
    r3_undersized_for_pack = bool(
        not unified_dec.unavailable
        and dec_node == "rtx3080"
        and not needs_vision
        and not needs_video
        and eff_pack_chars > int(cat.ctx_of(dec_base) * 2.2)
    )
    r3_lease_blocks_grow = bool(
        r3_undersized_for_pack
        and _node_lease_blocks_model(cluster, "rtx3080", cat.default_model_for_node("rtx3080"))
    )
    if (
        (unified_dec.unavailable or r4_evicts_protected or r3_undersized_for_pack)
        and not wants_deepseek
        and not explicit_model
        and (r3_ok or m5_ok)
    ):
        queued = _offload_route(
            norm_mode,
            classification,
            cluster,
            prompt_chars=prompt_chars,
            typical_prompt_chars=typical_prompt_chars,
            excluded=excluded,
            worker_tools_off=tools_off,
            needs_vision=needs_vision,
            needs_video=needs_video,
            has_verify_cmd=has_verify_cmd,
            task_count=task_count,
        )
        if not queued["unavailable"]:
            return queued
        if r3_lease_blocks_grow and _is_4090_blocked_for_auto(cluster):
            return queued

    # Derive chosen_tier and orchestrator DIRECTLY from unified_dec (no duplicate 90-line router!)
    if wants_deepseek and (dec_base == model_for_4090_tier("deepseek") or not unified_dec.unavailable):
        chosen_tier = "deepseek"
    elif dec_node == "rtx4090":
        chosen_tier = cat.tier_4090_of(dec_base) or "home"
        if (
            chosen_tier == "home"
            and warm_4090_tier == "swarm"
            and prompt_chars <= SWARM_32K_PROMPT_CHARS
            and not needs_apex
            and not wants_glimmer
        ):
            chosen_tier = "swarm"
        if task_count >= 3 and chosen_tier == "home" and tier_rank.get(sticky_4090_tier or "", 0) < tier_rank.get("glimmer", 3):
            chosen_tier = "swarm"
    else:
        # unified_dec intentionally kept 4090 intact (offload to 3080/M5 due to active slot, lease, unknown model, or overnight_only)
        chosen_tier = sticky_4090_tier if sticky_4090_tier in tier_rank else (
            "apex" if (eff_diff == "frontier" and cat.rank_of(dec_base) >= 4) else "home"
        )

    # Never downgrade sticky 4090 tier within the same chat session ONLY if 4090 is idle/not busy with another model
    # AND the sticky tier's model actually supports all requested modalities (e.g., never override video to text-only Nano!).
    r4_busy_other = bool(
        r4_active_slots > 0
        and warm_4090_tier
        and sticky_4090_tier
        and warm_4090_tier != sticky_4090_tier
    )
    sticky_target_m = model_for_4090_tier(sticky_4090_tier) if sticky_4090_tier in tier_rank else ""
    sticky_mods_ok = bool(sticky_target_m and set(fp.modalities) <= cat.modalities_of(sticky_target_m))
    if (
        dec_node == "rtx4090"
        and not r4_busy_other
        and sticky_mods_ok
        and sticky_4090_tier in tier_rank
        and tier_rank.get(chosen_tier, 0) < tier_rank[sticky_4090_tier]
    ):
        if sticky_4090_tier != "deepseek" or wants_deepseek:
            chosen_tier = sticky_4090_tier

    orch = unified_dec.model if (not unified_dec.unavailable and unified_dec.model) else model_for_4090_tier(chosen_tier)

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

    # Pick concrete solve_preset + batch_preset consistent with unified_dec
    if unified_dec.unavailable:
        solve_preset = "mbp-1m" if m5_ok else ("3080-only" if r3_ok else "nano-solo")
        orch = unified_dec.model or (cat.default_model_for_node("m5_pro") if m5_ok else model_for_4090_tier("home"))
    elif dec_node != "rtx4090" and not wants_deepseek:
        # Respect unified_dec's offload decision (e.g. 4090 busy/leased/holding protected model/glimmer active),
        # while honoring explicit 4090-free board opt-in (NEVER returning a 4090 preset on offload)!
        offload_board = board_policy["board_preset"] if board_policy["board_enabled"] else None
        if offload_board and _preset_uses_4090(offload_board):
            offload_board = "gvs5h-offload" if (m5_ok and r3_ok and not wants_audit) else None
        if offload_board:
            solve_preset = offload_board
        elif cat.rank_of(dec_base) >= 4 and dec_node == "rtx3080":
            solve_preset = "nano-3080-solo" if (board_explicit_off or has_verify_cmd or not m5_ok) else "gvs5h-offload-nano"
        elif dec_node == "m5_pro":
            solve_preset = "mbp-1m" if (board_explicit_off or has_verify_cmd or not r3_ok) else "gvs5h-offload"
        else:
            d3_prof = cat.profile_of(dec_base)
            if d3_prof == "swarm":
                solve_preset = "3080-swarm"
            elif d3_prof == "micro":
                solve_preset = "3080-micro"
            else:
                solve_preset = "3080-only" if (prompt_chars <= 56000 or not m5_ok) else "gvs5h-offload"
        orch = unified_dec.model
    elif chosen_tier == "deepseek":
        solve_preset = "gvs5h-overnight"
        # Opus B3: DeepSeek has supports_tools=false; use a tool-capable non-4090 orchestrator (3080/M5)
        # when available so ACP can read files and invoke gvs5h_solve(preset="gvs5h-overnight") without evicting DeepSeek!
        if (r3_ok or m5_ok) and not needs_video:
            orch = pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
            if not cat.supports_tools(orch) or cat.node_of(orch) == "rtx4090":
                orch = cat.default_model_for_node("m5_pro") if m5_ok else model_for_4090_tier("deepseek")
        else:
            orch = model_for_4090_tier("deepseek")
    elif wants_audit:
        solve_preset = "gvs5h-nano-audit"
        orch = unified_dec.model if needs_video else pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
    elif board_policy["board_enabled"] and board_policy["board_preset"]:
        solve_preset = board_policy["board_preset"]
        if solve_preset in ("gvs5h-nano-swarm32k", "gvs5h-nano-board", "nano-solo", "gvs5h-nano-audit"):
            orch = unified_dec.model if needs_video else pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
        elif solve_preset == "swarm-board-32k":
            orch = cat.normalize_backend_model("rtx4090", "qwen4-35b-a3b-swarm-32k") or model_for_4090_tier("swarm")
    elif chosen_tier == "apex":
        # Empirical Suite 4 gate: nano-solo (76/76 in 55.3m) beats upfront gvs5h-nano-swarm32k (57/76 in 132.5m).
        # Default frontier auto to nano-solo (with automatic fallback_preset escalation on verify failure);
        # upfront boards (gvs5h-nano-swarm32k / gvs5h-nano-board) activate via explicit opt-in above.
        solve_preset = "nano-solo"
        orch = (
            unified_dec.model
            if (needs_video or (needs_vision and unified_dec.model and "image" in cat.modalities_of(unified_dec.model)))
            else pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
        )
    elif chosen_tier == "glimmer":
        # Default mid-tier auto to glimmer-solo (with fallback_preset escalation to gvs5h-glimmer-board on verify fail).
        solve_preset = "glimmer-solo"
        orch = unified_dec.model if dec_node == "rtx4090" else model_for_4090_tier("glimmer")
    elif chosen_tier == "swarm" and prompt_chars <= SWARM_32K_PROMPT_CHARS:
        # Opus B3: Auto never defaults to swarm-board-32k (upfront boards are opt-in via board_policy above).
        solve_preset = "home-race" if (has_verify_cmd or board_explicit_off) else "apex-multi"
        orch = model_for_4090_tier("swarm")
    else:
        if board_explicit_off:
            solve_preset = "home-race" if (has_verify_cmd and prompt_chars <= 115000) else "apex-multi"
        elif has_verify_cmd and not needs_manager and prompt_chars <= 115000:
            solve_preset = "home-race"
        elif has_verify_cmd and needs_manager and prompt_chars <= 180000:
            solve_preset = "apex-multi"
        else:
            solve_preset = "gvs5h-qwen4-256k-board"
    # Unified post-selection active-4090-profile guard (Gemini #1 + Astra #3):
    # NEVER emit a 4090 solve_preset whose physical profile conflicts with an actively serving 4090 profile!
    route_unavailable = bool(unified_dec.unavailable)
    if not route_unavailable and warm_4090_prof and _preset_4090_profile(solve_preset) not in (None, warm_4090_prof):
        want_b = bool(board_policy["board_enabled"])
        same_prof_cands: list[str] = []
        if warm_4090_prof == "muse-glimmer-1.5":
            same_prof_cands = ["gvs5h-glimmer-board", "glimmer-solo"] if want_b else ["glimmer-solo"]
        elif warm_4090_prof == "home":
            same_prof_cands = ["gvs5h-qwen4-256k-board", "home-race", "apex-multi"] if want_b else (
                ["home-race", "apex-multi"] if has_verify_cmd else ["apex-multi", "home-race"]
            )
        elif warm_4090_prof == "mistral5-nano":
            same_prof_cands = (
                ["gvs5h-nano-audit" if wants_audit else "gvs5h-nano-swarm32k", "gvs5h-nano-board", "nano-solo"]
                if want_b
                else ["nano-solo"]
            )
        elif warm_4090_prof == "home-batch":
            same_prof_cands = ["cascade-batch-32"]
        elif warm_4090_prof == "muse-glimmer-1.5-swarm":
            same_prof_cands = ["cascade-glimmer-22"]
        matched_p = next((p for p in same_prof_cands if _preset_4090_profile(p) == warm_4090_prof), None)
        if matched_p:
            solve_preset = matched_p
            if unified_dec.model and cat.node_of(unified_dec.model) == "rtx4090" and cat.profile_of(unified_dec.model) == warm_4090_prof:
                orch = unified_dec.model
            elif warm_4090_model and cat.profile_of(warm_4090_model) == warm_4090_prof:
                orch = warm_4090_model
        elif m5_ok and r3_ok:
            solve_preset = "gvs5h-offload"
            orch = pick_3080_orchestrator_model(cluster, solve_preset, prompt_chars=prompt_chars, needs_vision=needs_vision)
        elif m5_ok:
            solve_preset = "mbp-1m"
            orch = cat.default_model_for_node("m5_pro")
        elif r3_ok:
            solve_preset = "3080-only"
            orch = _r3_shared_lease_model(cluster) or cat.default_model_for_node("rtx3080")
            if cat.profile_of(orch) == "swarm":
                solve_preset = "3080-swarm"
            elif cat.profile_of(orch) == "micro":
                solve_preset = "3080-micro"
            # Opus R17 B3 / R18 N3 + Astra R19 #4c: Leased 16K/32K slots cannot grow; refuse oversized single solves
            # (for batches, batch_preset uses median sizing and solve_batch rejects/promotes individual oversized items!)
            r3_ctx = cat.ctx_of(orch)
            if not is_batch_req and not needs_vision and (prompt_chars // 3 + 6144 > r3_ctx or prompt_chars > int(r3_ctx * 2.2)):
                route_unavailable = True
        else:
            route_unavailable = True

    # Final modality guard: never let orch lack a requested modality when unified_dec found a compatible model!
    if not route_unavailable and unified_dec.model and not (set(fp.modalities) <= cat.modalities_of(orch)):
        if set(fp.modalities) <= cat.modalities_of(unified_dec.model):
            orch = unified_dec.model

    ab = auto_batch_table()
    # Opus N6 + Astra #3 + Gemini #1: Offload batches ONLY when 4090 is offline, leased, holding protected/overnight DeepSeek,
    # or actively busy on a 1-slot frontier/extreme model — NEVER offload when 4090 merely holds IDLE Nano/Glimmer!
    # Unused batch_preset fallback MUST NEVER poison single-turn route_unavailable (Astra #6 + Gemini #1A)!
    r4_offload_batch = bool(
        (not has_4090 or (_is_4090_blocked_for_auto(cluster) and (r3_ok or m5_ok)))
        and not wants_deepseek
    )
    if r4_offload_batch:
        if r3_ok:
            bp_sel, orch_sel, _ = _pick_3080_batch_preset(cluster, batch_chars, tools_off=tools_off, m5_ok=m5_ok)
            if bp_sel:
                batch_preset = bp_sel
                if is_batch_req and orch_sel and cat.node_of(orch) == "rtx4090":
                    orch = orch_sel
            else:
                batch_preset = "mbp-1m"
                if is_batch_req:
                    route_unavailable = True
        elif m5_ok:
            batch_preset = "mbp-1m"
            if is_batch_req and cat.node_of(orch) == "rtx4090":
                orch = cat.default_model_for_node("m5_pro")
        else:
            batch_preset = "mbp-1m"
            if is_batch_req:
                route_unavailable = True
    elif wants_glimmer or chosen_tier == "glimmer":
        if tools_off and batch_chars <= SWARM_32K_PROMPT_CHARS and task_count >= 12:
            batch_preset = "cascade-glimmer-22"
        else:
            batch_preset = "cascade-glimmer-8"
    elif chosen_tier == "apex" and wt == "bulk_batch" and task_count <= 4:
        batch_preset = "nano-solo"
    elif tools_off and batch_chars <= ab["compact_chars"]:
        batch_preset = ab["compact_verified"] if has_verify_cmd else ab["compact"]
    elif batch_chars <= ab["mid_chars"]:
        batch_preset = ab["mid"]
    else:
        batch_preset = ab["large"]

    # Active-4090-profile guard on batch_preset as well (never emit a 4090-swapping batch preset over active slots or shared leases!)
    if warm_4090_prof and _preset_4090_profile(batch_preset) not in (None, warm_4090_prof):
        _batch_by_prof = {
            "home-batch": "cascade-batch-32",
            "muse-glimmer-1.5-swarm": "cascade-glimmer-22",
            "muse-glimmer-1.5": "cascade-glimmer-8",
            "mistral5-nano": "nano-solo",
            "home": ab["mid"],
        }
        cand_bp = _batch_by_prof.get(warm_4090_prof)
        cand_4090_m = cat.normalize_backend_model("rtx4090", None, profile=warm_4090_prof)
        cand_bp_fits = bool(
            cand_bp
            and _preset_4090_profile(cand_bp) == warm_4090_prof
            and (not cand_4090_m or batch_chars <= int(cat.ctx_of(cand_4090_m) * 2.2))
        )
        if cand_bp_fits:
            batch_preset = cand_bp
        elif r3_ok:
            bp_sel, orch_sel, _ = _pick_3080_batch_preset(cluster, batch_chars, tools_off=tools_off, m5_ok=m5_ok)
            if bp_sel:
                batch_preset = bp_sel
                if is_batch_req and orch_sel and cat.node_of(orch) == "rtx4090":
                    orch = orch_sel
            else:
                batch_preset = "mbp-1m"
                if is_batch_req:
                    route_unavailable = True
        elif m5_ok:
            batch_preset = "mbp-1m"
        elif is_batch_req:
            route_unavailable = True

    p_cfg = (load_config().get("presets") or {}).get(solve_preset) or {}
    pool_note = str(p_cfg.get("desc") or p_cfg.get("description") or solve_preset)[:120]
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
    # Gemini #4 + Astra #3: Never let direct_solve override explicit board/audit opt-ins or video/vision turns;
    # when Auto selects DeepSeek and no tool-capable helper is online (orch has supports_tools=false), enable direct_solve
    # for coding/reasoning prompts so ACP kicks straight into gvs5h_solve(preset="gvs5h-overnight")!
    ds_solo_kickoff = bool(
        chosen_tier == "deepseek"
        and not cat.supports_tools(orch)
        and wt in ("single_code", "hard_reasoning")
    )
    direct_solve = (
        (bool(classification.get("direct_solve")) or ds_solo_kickoff)
        and chosen_tier in ("apex", "deepseek")
        and not needs_vision
        and not needs_video
        and not route_unavailable
        and not board_policy.get("board_enabled")
        and not wants_audit
    )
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
        "unified_decision": {
            "model": unified_dec.model,
            "node": unified_dec.node,
            "profile": unified_dec.profile,
            "effort": unified_dec.effort,
            "reason": unified_dec.reason,
            "unavailable": route_unavailable,
            "ranked_candidates": unified_dec.ranked_candidates,
        },
        "unavailable": route_unavailable,
        "excluded": excluded,
        "cluster": cluster,
        "summary": summary,
    }


def _apply_requested_effort_to_route(
    route: dict[str, Any],
    cat: ModelCatalog,
    requested_effort: str | None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Expose explicit dry-run effort mapped for the selected solver model across every route variant."""
    if requested_effort is None:
        return route
    out = dict(route)
    out["requested_effort"] = requested_effort
    presets_map = (cfg or {}).get("presets") or {}
    pcfg = presets_map.get(str(out.get("solve_preset") or "")) or {}
    target_model = str(
        pcfg.get("plan_model")
        or pcfg.get("heavy_model")
        or pcfg.get("model")
        or out.get("orchestrator_model")
        or ""
    )
    if target_model:
        eff = map_effort_for_model(cat, target_model, requested_effort)
        if eff in ("xhigh", "max") and (cat.get(target_model) or {}).get("clamp_xhigh_to_high", False):
            eff = "high"
        out["effort_model"] = target_model
        out["effort"] = eff
    else:
        out["effort"] = requested_effort
    return out


def explain_route(
    prompt_text: str,
    *,
    mode: str = "auto",
    has_verify_cmd: bool = False,
    needs_vision: bool = False,
    cluster: dict[str, Any] | None = None,
    sticky_4090_tier: str | None = None,
    requested_effort: str | None = None,
) -> dict[str, Any]:
    """Read-only dry-run explanation of how Auto/Daily would route a prompt."""
    req_eff = normalize_effort_override(requested_effort)
    cfg = load_config()
    if served.discovered(cfg):
        if mode not in served.AUTO_NAMES:
            mode, _ = get_preset(mode, cfg)
        cat_served = served.catalog(cfg)
        cls = classify_work_ps5(prompt_text, has_verify_cmd=has_verify_cmd, use_remote=False, catalog=cat_served)
        route = served.route(cfg, mode, cls, needs_vision=needs_vision)
        return {"classification": cls, "route": _apply_requested_effort_to_route(route, cat_served, req_eff, cfg)}
    eff_cluster = cluster if cluster is not None else fetch_cluster_availability()
    ps5_avail = bool((eff_cluster.get("ps5") or {}).get("available", True))
    use_ps5 = ps5_avail and _cluster_can_accept_mode(
        mode,
        eff_cluster,
        needs_vision=needs_vision,
        prompt_chars=len(prompt_text or ""),
    )
    cls = classify_work_ps5(
        prompt_text,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=len(prompt_text or ""),
        use_remote=use_ps5,
    )
    route = resolve_session_route(
        mode,
        cls,
        eff_cluster,
        sticky_4090_tier=sticky_4090_tier,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=len(prompt_text or ""),
        needs_vision=needs_vision,
        requested_effort=req_eff,
    )
    return {"classification": cls, "route": _apply_requested_effort_to_route(route, get_catalog(cfg), req_eff, cfg)}


def _cluster_can_accept_mode(
    mode: str,
    cluster: dict[str, Any] | None,
    *,
    needs_vision: bool = False,
    needs_video: bool = False,
    prompt_chars: int = 0,
) -> bool:
    """Fast local pre-check before calling remote PS5 /v1/decision on an obviously unavailable cluster (Astra #3)."""
    c = cluster or {}
    cat = get_catalog()
    has_4090 = bool((c.get("rtx4090") or {}).get("available", True))
    has_3080 = bool((c.get("rtx3080") or {}).get("available", True))
    has_m5 = bool((c.get("m5_pro") or {}).get("available", True))
    if not (has_4090 or has_3080 or has_m5):
        return False
    r4 = c.get("rtx4090") or {}
    r4_act_s = int(r4.get("slots_active") or 0)
    warm_m = r4.get("active_model")
    warm_prof = (cat.profile_of(warm_m) or str(r4.get("profile") or "").strip().lower() or None) if (r4_act_s > 0 and (warm_m or r4.get("profile"))) else None
    r4_def_m = cat.default_model_for_node("rtx4090")
    r4_def_p = cat.profile_of(r4_def_m)
    r4_daily_blocked = bool(
        not has_4090
        or _is_4090_model_blocked(c)
        or (warm_prof and r4_def_p and warm_prof != r4_def_p)
        or _node_lease_blocks_model(c, "rtx4090", r4_def_m)
    )
    if needs_video:
        if not has_4090 or (mode == "daily" and r4_daily_blocked):
            return False
        if not any(
            rec.get("node") == "rtx4090"
            and "video" in cat.modalities_of(mid)
            and not _node_lease_blocks_model(c, "rtx4090", mid)
            and not _node_active_profile_blocks_model(c, "rtx4090", mid)
            and not _is_4090_model_blocked(c)
            for mid, rec in cat.all_models().items()
            if rec.get("kind") not in ("auto", "jev")
        ):
            return False
        return True
    if needs_vision:
        excl_4090 = mode == "daily" and r4_daily_blocked
        if not _has_eligible_vision_node(c, prompt_chars=prompt_chars, exclude_4090=excl_4090):
            return False
        return True
    if _is_m5_usable(c):
        return True
    if has_3080 and not _is_3080_unknown_or_busy_legacy(c):
        est_text_toks = (max(1, prompt_chars // 3) + 2048) if prompt_chars > 0 else 0
        r3_fits_any = any(
            not _node_lease_blocks_model(c, "rtx3080", mid)
            and (est_text_toks == 0 or est_text_toks <= cat.ctx_of(mid))
            for mid, rec in cat.all_models().items()
            if rec.get("node") == "rtx3080" and rec.get("kind") not in ("auto", "jev")
        )
        if r3_fits_any:
            return True
    if not has_4090:
        return False
    if mode == "daily":
        return not r4_daily_blocked
    if warm_m and (cat.get(warm_m) is None or (cat.get(warm_m) or {}).get("unknown_live")):
        return False
    if warm_prof and warm_prof not in ("home", "home-batch", "muse-glimmer-1.5", "muse-glimmer-1.5-swarm", "mistral5-nano"):
        return False
    r4_cands = [
        mid
        for mid, rec in cat.all_models().items()
        if rec.get("node") == "rtx4090"
        and rec.get("kind") not in ("auto", "jev")
        and (not warm_prof or rec.get("profile") == warm_prof)
    ]
    if r4_cands and all(_node_lease_blocks_model(c, "rtx4090", mid) for mid in r4_cands):
        return False
    return True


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
    if picked := served.auto_preset(load_config(), "task"):
        return picked, None
    eff_cluster = cluster if cluster is not None else fetch_cluster_availability()
    ps5_avail = bool((eff_cluster.get("ps5") or {}).get("available", True))
    eff_prompt_chars = prompt_chars or len(task_text or "")
    use_ps5 = ps5_avail and _cluster_can_accept_mode(norm, eff_cluster, prompt_chars=eff_prompt_chars)
    cls = classify_work_ps5(
        task_text,
        task_count=1,
        has_verify_cmd=has_verify_cmd,
        prompt_chars=prompt_chars or len(task_text or ""),
        use_remote=use_ps5,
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
            raw = str(rel).strip()
            line_span: tuple[int, int] | None = None
            m_span = re.match(r"^(.*):(\d+)-(\d+)$", raw)
            if m_span:
                raw = m_span.group(1)
                line_span = (max(1, int(m_span.group(2))), max(1, int(m_span.group(3))))
            p = Path(raw)
            if not p.is_absolute():
                p = base_dir / p
            if p.is_file():
                if line_span is not None:
                    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                    s_i, e_i = line_span
                    total += sum(len(ln) + 1 for ln in lines[s_i - 1 : e_i])
                else:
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
    if picked := served.auto_preset(load_config(), "batch"):
        return picked, None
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
        ps5_avail = bool((eff_cluster.get("ps5") or {}).get("available", True))
        use_ps5 = ps5_avail and _cluster_can_accept_mode(norm, eff_cluster, prompt_chars=max_chars)
        cls_ps5 = classify_work_ps5(
            sample_blob,
            task_count=max(1, len(items)),
            has_verify_cmd=all_verified,
            prompt_chars=max_chars,
            use_remote=use_ps5,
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
