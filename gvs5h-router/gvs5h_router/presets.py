"""What the gvs5h-local solver reads from the router: a catalog and presets built from the live models."""

from __future__ import annotations

from typing import Any

from .registry import Endpoint, Registry
from .selection import AUTO, AUTO_FAST, Need, NoModel, quality, rank

MAX_BATCH_ARMS_PER_MODEL = 16
MAX_PEERS = 3


def _ordered(registry: Registry, mode: str, tools: bool = False) -> list[Endpoint]:
    try:
        return rank(list(registry.endpoints.values()), Need(tools=tools), mode)[0]
    except NoModel:
        return []


def _one_per_engine(endpoints: list[Endpoint]) -> list[Endpoint]:
    """At most one model per engine, so a preset never makes an engine swap back and forth."""
    seen: dict[str, Endpoint] = {}
    for ep in endpoints:
        seen.setdefault(ep.url, ep)
    return list(seen.values())


def build_presets(registry: Registry) -> dict[str, Any]:
    """Own machines only. `registry.endpoints` never holds a friend's model, so none can join a solver run."""
    ranked = _ordered(registry, AUTO)
    lead_first = _ordered(registry, AUTO, tools=True) or ranked
    chat = [e for e in registry.endpoints.values() if e.model.kind == "chat"]
    out: dict[str, Any] = {
        "generated_by": "gvs5h-router",
        "default_preset": "auto",
        "model_ctx": {e.id: e.context for e in chat},
        "model_hard_max_tokens": {e.id: max(256, e.context // 2) for e in chat},
        "presets": {},
    }
    if not lead_first:
        return out
    lead = lead_first[0]
    fast = next((e for e in _ordered(registry, AUTO_FAST) if e.model.loaded is not False), lead)
    base = {"model": lead.id, "gate_model": None, "cutoff_model": fast.id, "uses_m5": False, "parallel_workers": 1,
            "max_parallel": 1, "max_tokens": max(256, min(32768, lead.context // 2)),
            "max_context_chars": max(2000, min(240000, int(lead.context * 1.2)))}
    arms_from = [lead, *(e for e in _one_per_engine(ranked) if e.url != lead.url and e.model.loaded is not False)]
    peers = [e for e in arms_from if e is not lead][:MAX_PEERS]
    arms = [e.id for e in arms_from for _ in range(min(e.slots, MAX_BATCH_ARMS_PER_MODEL))]
    presets = out["presets"]
    presets["solo"] = {**base, "engine": "single_retry", "wrk_effort": "high",
                       "desc": f"One model with retries until the check passes ({lead.id})"}
    presets["batch"] = {**base, "engine": "cascade_pool", "pool_models": arms, "max_parallel": len(arms),
                        "fast_effort": "medium", "wrk_effort": "medium", "mgr_effort": "medium",
                        "heavy_single_first": True, "use_json_mgr": False,
                        "desc": f"Many small tasks at once on {len(arms)} slot(s) across {len(arms_from)} engine(s)"}
    if peers:
        presets["team"] = {**base, "engine": "multiagent", "mgr_effort": "high", "wrk_effort": "high",
                           "use_json_mgr": False, "manager_decides_done": True, "multi_max_iters": 2,
                           "test_board_pool": [p.id for p in peers], "test_board_effort": "medium",
                           "test_board_max_tokens": max(256, min(12288, min(p.context for p in peers) // 2)),
                           "test_board_decision_model": None,
                           "desc": f"{lead.id} leads, {len(peers)} other model(s) write tests against its work"}
    out["auto_presets"] = {"task": "solo", "batch": "batch"}
    return out


def build_catalog(registry: Registry) -> dict[str, Any]:
    """Same layout as the capability catalog used by gvs5h-local (catalog_version 2)."""
    models: dict[str, Any] = {}
    for e in registry.endpoints.values():
        models[e.id] = {
            "kind": "external", "node": e.node, "engine": e.engine, "resource_group": f"{e.node}:{e.engine}",
            "backend_model": e.model.backend_id, "profile": e.id, "family": e.model.family or e.name,
            "tier": f"tier{e.tier}" if e.tier else "unrated", "rank": quality(e), "ctx": e.context,
            "ctx_reported": e.model.context is not None, "hard_max_tokens": max(256, e.context // 2),
            "slots": e.slots, "modalities": e.model.modalities, "supports_tools": bool(e.model.tools),
            "auto_selectable": e.model.kind == "chat", "allow_auto_reuse": True, "loaded": e.model.loaded,
            "roles": [e.model.kind], "aliases": e.aliases, "name": f"{e.name} on {e.node} ({e.engine})",
        }
    return {
        "catalog_version": 2,
        "nodes": {n.name: {"label": n.name, "online": n.online, "os": n.facts.get("os"),
                           "ram_gib": n.facts.get("memory_gb")} for n in registry.nodes.values() if not n.friend},
        "tier_ranks": {f"tier{i}": i for i in range(1, 6)},
        "models": models,
    }
