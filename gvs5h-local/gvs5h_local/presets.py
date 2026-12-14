"""Preset loading and per-role routing table builders."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRESETS_PATH = PACKAGE_ROOT / "presets.json"

PRIMARY_MANAGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "primary_manage_decision",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["done", "continue"]},
                "next": {"type": "string"},
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["done", "todo"]},
                            "desc": {"type": "string"},
                        },
                        "required": ["status", "desc"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["status", "next", "tasks"],
            "additionalProperties": False,
        },
    },
}


def presets_path() -> Path:
    env_path = os.environ.get("GVS5H_PRESETS_FILE", "").strip()
    if env_path:
        return Path(os.path.expanduser(env_path)).resolve()
    return DEFAULT_PRESETS_PATH


def load_config() -> dict[str, Any]:
    path = presets_path()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_presets() -> dict[str, dict[str, Any]]:
    cfg = load_config()
    return dict(cfg.get("presets") or {})


def get_preset(name: str | None = None) -> tuple[str, dict[str, Any]]:
    cfg = load_config()
    presets = cfg.get("presets") or {}
    chosen = (name or "").strip() or cfg.get("default_preset", "swarm-12")
    if chosen == "auto":
        chosen = cfg.get("default_preset", "swarm-12")
    if chosen not in presets:
        valid = ", ".join(sorted(presets.keys()))
        raise ValueError(f"Unknown preset '{chosen}'. Valid presets: {valid}")
    return chosen, dict(presets[chosen])


def build_role_route(
    model: str,
    effort: str,
    role: str,
    max_tokens_cap: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    role_budgets = (cfg.get("role_budgets") or {}).get(role) or {}
    budget_pair = role_budgets.get(effort)
    if budget_pair and len(budget_pair) == 2:
        rb, mt = int(budget_pair[0]), int(budget_pair[1])
    else:
        rb, mt = None, int(max_tokens_cap or 16384)

    max_tok = min(int(max_tokens_cap), mt) if max_tokens_cap else mt
    route: dict[str, Any] = {
        "model": model,
        "reasoning_effort": effort,
        "max_tokens": max_tok,
    }
    if rb is not None:
        route["reasoning_budget_tokens"] = min(rb, max(512, max_tok - 1024))
    if extra:
        route.update(extra)
    return route


def build_multiagent_routes(
    model: str,
    *,
    mgr_effort: str = "low",
    wrk_effort: str = "medium",
    max_tokens: int = 32768,
    use_json_mgr: bool = True,
    cutoff_model: str = "qwen4-3080",
) -> dict[str, dict[str, Any]]:
    pm_extra = {"response_format": PRIMARY_MANAGE_JSON_SCHEMA} if use_json_mgr else None
    wrk = build_role_route(model, wrk_effort, "worker", max_tokens)
    return {
        "default": wrk,
        "primary_plan": build_role_route(model, mgr_effort, "primary_plan", max_tokens),
        "primary_manage": build_role_route(model, mgr_effort, "primary_manage", max_tokens, extra=pm_extra),
        "ideation": build_role_route(model, wrk_effort, "ideation", max_tokens),
        "worker": wrk,
        "finalize": build_role_route(model, wrk_effort, "finalize", max_tokens),
        "cutoff_summary": {
            "model": cutoff_model,
            "reasoning_effort": "none",
            "max_tokens": 1024,
        },
    }


def build_heterogeneous_routes(
    plan_model: str,
    worker_model: str,
    *,
    plan_effort: str = "high",
    worker_effort: str = "medium",
    max_tokens: int = 32768,
    use_json_mgr: bool = True,
    cutoff_model: str = "qwen4-3080",
) -> dict[str, dict[str, Any]]:
    pm_extra = {"response_format": PRIMARY_MANAGE_JSON_SCHEMA} if use_json_mgr else None
    wrk = build_role_route(worker_model, worker_effort, "worker", max_tokens)
    return {
        "default": wrk,
        "primary_plan": build_role_route(plan_model, plan_effort, "primary_plan", max_tokens),
        "ideation": build_role_route(plan_model, plan_effort, "ideation", max_tokens),
        "finalize": build_role_route(plan_model, plan_effort, "finalize", max_tokens),
        "primary_manage": build_role_route(worker_model, worker_effort, "primary_manage", max_tokens, extra=pm_extra),
        "worker": wrk,
        "cutoff_summary": {
            "model": cutoff_model,
            "reasoning_effort": "none",
            "max_tokens": 1024,
        },
    }
