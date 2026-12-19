"""Preset loading and per-role routing table builders."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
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


# Keys that stay per machine even when the presets come from the control plane.
LOCAL_ONLY_KEYS = ("default_gateway_base", "default_gateway_key_file", "default_preset")

_REMOTE_LOCK = threading.Lock()
_REMOTE: dict[str, Any] = {"cfg": None, "ts": 0.0, "fail_ts": 0.0}


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _remote_ttl() -> float:
    try:
        return max(0.0, float(os.environ.get("GVS5H_PRESETS_TTL", "60")))
    except ValueError:
        return 60.0


def _cache_path() -> Path:
    return Path(os.path.expanduser(os.environ.get("GVS5H_PRESETS_CACHE", "~/.cache/gvs5h-local/presets.json")))


def remote_presets_url(local: dict[str, Any] | None = None) -> str:
    """URL of the shared presets on the control-plane gateway, or '' to use the local file only.

    GVS5H_PRESETS_URL overrides it ('off' disables). Offline mode (GVS5H_OFFLINE / GVS5H_DIRECT_SPLASH)
    disables it. Otherwise it is <gateway base>/gvs5h/presets, unless the local file sets
    "remote_presets": false or still has the placeholder gateway.
    """
    env = os.environ.get("GVS5H_PRESETS_URL", "").strip()
    if env.lower() in ("0", "off", "none", "local", "false"):
        return ""
    if any(os.environ.get(k, "").strip().lower() in ("1", "true", "yes", "on") for k in ("GVS5H_OFFLINE", "GVS5H_DIRECT_SPLASH")):
        return ""
    if env:
        return env
    cfg = local if local is not None else _read_json(presets_path())
    if cfg.get("remote_presets") is False:
        return ""
    base = os.environ.get(
        "GVS5H_GATEWAY_BASE",
        os.environ.get("ESCALATION_GATEWAY_BASE", cfg.get("default_gateway_base", "")),
    ).strip().rstrip("/")
    if not base or "your-tailnet" in base:
        return ""
    return f"{base}/gvs5h/presets"


def _gateway_key(local: dict[str, Any]) -> str:
    key = os.environ.get("GVS5H_GATEWAY_KEY", os.environ.get("ESCALATION_GATEWAY_KEY", "")).strip()
    if key:
        return key
    key_file = os.path.expanduser(
        os.environ.get(
            "GVS5H_GATEWAY_KEY_FILE",
            os.environ.get(
                "ESCALATION_GATEWAY_KEY_FILE",
                local.get("default_gateway_key_file", "~/.config/opencode/home-gateway.key"),
            ),
        )
    )
    try:
        with open(key_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def _fetch_remote(url: str, local: dict[str, Any]) -> dict[str, Any] | None:
    headers = {"Accept": "application/json"}
    key = _gateway_key(local)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        timeout = float(os.environ.get("GVS5H_PRESETS_TIMEOUT", "3"))
    except ValueError:
        timeout = 3.0
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            cfg = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("presets"), dict) or not cfg["presets"]:
        return None
    return cfg


def _merge_local(remote: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
    merged = dict(remote)
    for k in LOCAL_ONLY_KEYS:
        if k in local:
            merged[k] = local[k]
    merged["_presets_source"] = "remote"
    return merged


def load_config() -> dict[str, Any]:
    """Presets config: GVS5H_PRESETS_FILE if set, else the control plane's shared copy, else local.

    The shared copy is cached in memory for GVS5H_PRESETS_TTL seconds (default 60) and on disk. When
    the gateway can't be reached, the last copy fetched (memory, then disk) is used, then the local
    presets.json, and the fetch is retried after 5 minutes.
    """
    local = _read_json(presets_path())
    if os.environ.get("GVS5H_PRESETS_FILE", "").strip():
        return local
    url = remote_presets_url(local)
    if not url:
        return local
    now = time.monotonic()
    ttl = _remote_ttl()
    with _REMOTE_LOCK:
        cached = _REMOTE["cfg"]
        if cached is not None and now - _REMOTE["ts"] < ttl:
            return _merge_local(cached, local)
        if not _REMOTE["fail_ts"] or now - _REMOTE["fail_ts"] >= max(ttl, 300.0):
            remote = _fetch_remote(url, local)
            if remote is not None:
                _REMOTE.update(cfg=remote, ts=now, fail_ts=0.0)
                try:
                    cp = _cache_path()
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cp.with_suffix(".tmp")
                    tmp.write_text(json.dumps(remote), encoding="utf-8")
                    os.replace(tmp, cp)
                except OSError:
                    pass
                return _merge_local(remote, local)
            _REMOTE["fail_ts"] = now
        if cached is not None:
            return _merge_local(cached, local)
    try:
        disk = _read_json(_cache_path())
        if isinstance(disk.get("presets"), dict) and disk["presets"]:
            with _REMOTE_LOCK:
                if _REMOTE["cfg"] is None:
                    _REMOTE.update(cfg=disk, ts=0.0)
            return _merge_local(disk, local)
    except (OSError, ValueError):
        pass
    return local


def list_presets() -> dict[str, dict[str, Any]]:
    cfg = load_config()
    return dict(cfg.get("presets") or {})


def get_preset(name: str | None = None) -> tuple[str, dict[str, Any]]:
    cfg = load_config()
    presets = cfg.get("presets") or {}
    chosen = (name or "").strip() or cfg.get("default_preset", "auto")
    if chosen == "auto":
        default_p = cfg.get("default_preset", "gvs5h-qwen4-256k-board")
        chosen = default_p if default_p in presets else "gvs5h-qwen4-256k-board"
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
    mgr_effort: str | None = None,
    max_tokens: int = 32768,
    use_json_mgr: bool = True,
    cutoff_model: str = "qwen4-3080",
) -> dict[str, dict[str, Any]]:
    """Plan, ideation and finalize run on plan_model, manage and workers on worker_model.

    mgr_effort, when set, applies to both manager roles (primary_plan and primary_manage).
    """
    pm_extra = {"response_format": PRIMARY_MANAGE_JSON_SCHEMA} if use_json_mgr else None
    wrk = build_role_route(worker_model, worker_effort, "worker", max_tokens)
    return {
        "default": wrk,
        "primary_plan": build_role_route(plan_model, mgr_effort or plan_effort, "primary_plan", max_tokens),
        "ideation": build_role_route(plan_model, plan_effort, "ideation", max_tokens),
        "finalize": build_role_route(plan_model, plan_effort, "finalize", max_tokens),
        "primary_manage": build_role_route(
            worker_model, mgr_effort or worker_effort, "primary_manage", max_tokens, extra=pm_extra
        ),
        "worker": wrk,
        "cutoff_summary": {
            "model": cutoff_model,
            "reasoning_effort": "none",
            "max_tokens": 1024,
        },
    }
