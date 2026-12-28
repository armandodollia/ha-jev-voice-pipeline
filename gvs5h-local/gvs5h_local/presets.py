"""Preset loading and per-role routing table builders."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from . import served
from .routing_core import ModelCatalog, load_catalog_dict, map_effort_for_model

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRESETS_PATH = PACKAGE_ROOT / "presets.json"
BUNDLED_PRESETS_PATH = Path(__file__).resolve().parent / "data" / "presets.json"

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
    if DEFAULT_PRESETS_PATH.is_file():
        return DEFAULT_PRESETS_PATH
    if BUNDLED_PRESETS_PATH.is_file():
        return BUNDLED_PRESETS_PATH
    return DEFAULT_PRESETS_PATH


_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[str, Any] = {"key": None, "catalog": None}


def _fetch_remote_catalog(local: dict[str, Any]) -> dict[str, Any] | None:
    """Fallback fetch for /v1/gvs5h/catalog if /v1/gvs5h/presets did not embed 'catalog'."""
    url = remote_presets_url(local)
    if not url or not url.endswith("/gvs5h/presets"):
        return None
    cat_url = url[: -len("/presets")] + "/catalog"
    headers = {"Accept": "application/json"}
    key = _gateway_key(local)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        timeout = min(2.0, float(os.environ.get("GVS5H_PRESETS_TIMEOUT", "3")))
    except ValueError:
        timeout = 2.0
    try:
        with urllib.request.urlopen(urllib.request.Request(cat_url, headers=headers), timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            return data
    except Exception:
        pass
    return None


def get_catalog(cfg: dict[str, Any] | None = None) -> ModelCatalog:
    """Return the active ModelCatalog, overlaying any catalog/models block from presets config."""
    loaded = cfg
    if loaded is None:
        try:
            loaded = load_config()
        except Exception:
            loaded = {}
    if served.discovered(loaded or {}):
        return served.catalog(loaded)
    base_dict = load_catalog_dict()
    overlay_models = (loaded or {}).get("models")
    overlay_cat = (loaded or {}).get("catalog")
    if not isinstance(overlay_cat, dict) and cfg is None and (loaded or {}).get("_presets_source") == "remote":
        with _CATALOG_LOCK:
            now = time.monotonic()
            if _CATALOG_CACHE.get("remote_cat") is not None and (now - float(_CATALOG_CACHE.get("remote_ts") or 0.0)) < _remote_ttl():
                overlay_cat = _CATALOG_CACHE["remote_cat"]
            else:
                fetched_cat = _fetch_remote_catalog(loaded or {})
                _CATALOG_CACHE["remote_cat"] = fetched_cat
                _CATALOG_CACHE["remote_ts"] = now
                overlay_cat = fetched_cat
    if isinstance(overlay_cat, dict) and isinstance(overlay_cat.get("models"), dict):
        merged = dict(base_dict)
        merged["models"] = dict(base_dict.get("models") or {})
        merged["models"].update(overlay_cat["models"])
        if isinstance(overlay_cat.get("nodes"), dict):
            merged["nodes"] = dict(base_dict.get("nodes") or {})
            merged["nodes"].update(overlay_cat["nodes"])
        if isinstance(overlay_cat.get("tier_ranks"), dict):
            merged["tier_ranks"] = dict(base_dict.get("tier_ranks") or {})
            merged["tier_ranks"].update(overlay_cat["tier_ranks"])
        return ModelCatalog(merged)
    if isinstance(overlay_models, dict) and overlay_models:
        merged = dict(base_dict)
        merged["models"] = dict(base_dict.get("models") or {})
        merged["models"].update(overlay_models)
        return ModelCatalog(merged)
    return ModelCatalog(base_dict)


# Keys that stay per machine even when the presets come from the control plane.
LOCAL_ONLY_KEYS = ("default_gateway_base", "default_gateway_key_file", "default_preset")

_REMOTE_LOCK = threading.Lock()
_REMOTE: dict[str, Any] = {"cfg": None, "ts": 0.0, "fail_ts": 0.0, "url": ""}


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


def _is_usable(cfg: Any) -> bool:
    """Whether a gateway's copy says what to use. One that found its own models may have none at the moment."""
    return isinstance(cfg, dict) and isinstance(cfg.get("presets"), dict) and bool(cfg["presets"] or served.discovered(cfg))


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
    if not _is_usable(cfg):
        return None
    schema_v = cfg.get("schema_version")
    if schema_v is not None:
        try:
            if int(schema_v) > 3:
                return None
        except (TypeError, ValueError):
            return None
    cfg["_fetched_from_url"] = url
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
    presets.json, and the fetch is retried after 5 minutes. A gateway that has no models yet is asked every time, or
    5 seconds after it could not be reached.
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
        if _REMOTE.get("url") and _REMOTE["url"] != url:
            _REMOTE.update(cfg=None, ts=0.0, fail_ts=0.0, url=url)
        cached = _REMOTE["cfg"]
        no_models = cached is not None and not cached["presets"]
        if cached is not None and not no_models and now - _REMOTE["ts"] < ttl:
            return _merge_local(cached, local)
        if not _REMOTE["fail_ts"] or now - _REMOTE["fail_ts"] >= (5.0 if no_models else max(ttl, 300.0)):
            remote = _fetch_remote(url, local)
            if remote is not None:
                _REMOTE.update(cfg=remote, ts=now, fail_ts=0.0, url=url)
                try:
                    cp = _cache_path()
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cp.with_name(f".{cp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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
        disk_url = str(disk.get("_fetched_from_url") or "")
        if _is_usable(disk) and (not disk_url or disk_url == url):
            with _REMOTE_LOCK:
                if _REMOTE["cfg"] is None:
                    _REMOTE.update(cfg=disk, ts=0.0, url=url)
            return _merge_local(disk, local)
    except (OSError, ValueError):
        pass
    return local


def list_presets() -> dict[str, dict[str, Any]]:
    cfg = load_config()
    return dict(cfg.get("presets") or {})


def get_preset(name: str | None = None, cfg: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    cfg = cfg or load_config()
    presets = cfg.get("presets") or {}
    chosen = (name or "").strip() or cfg.get("default_preset", "auto")
    if served.discovered(cfg) and (chosen in served.AUTO_NAMES or not presets):
        chosen = served.auto_preset(cfg, "task")
    if chosen == "auto":
        default_p = cfg.get("default_preset", "gvs5h-nano-board")
        chosen = default_p if default_p in presets else "gvs5h-nano-board"
    if chosen not in presets:
        valid = ", ".join(sorted(presets.keys()))
        raise ValueError(f"Unknown preset '{chosen}'. Valid presets: {valid}")
    return chosen, dict(presets[chosen])


def build_role_route(
    model: str,
    effort: str,
    role: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Only thinking is bounded, so that a long think still ends in an answer. The answer itself has no limit."""
    cfg = load_config()
    cat = get_catalog(cfg)
    route: dict[str, Any] = {"model": model, "reasoning_effort": effort}
    role_budgets = (cfg.get("thinking_budgets") or {}).get(role) or {}
    mapped_eff = map_effort_for_model(cat, model, effort)
    if mapped_eff in ("none", "off"):
        budget = None
    else:
        budget = role_budgets.get(effort)
        if budget is None and effort == "max":
            budget = role_budgets.get("xhigh")
        if budget is None:
            budget = role_budgets.get(mapped_eff)
        if budget is None:
            budget = role_budgets.get("low")
    if budget:
        context = (cfg.get("model_ctx") or {}).get(model) or cat.ctx_of(model, 131072)
        route["reasoning_budget_tokens"] = min(int(budget), int(context) // 2)
    if extra:
        route.update(extra)
    return route


def _default_cutoff_model() -> str:
    cat = get_catalog()
    m5 = cat.default_model_for_node("m5_pro")
    if m5:
        return m5
    return cat.default_model_for_node("rtx3080") or cat.default_model_for_node("rtx4090")


def build_multiagent_routes(
    model: str,
    *,
    mgr_effort: str = "low",
    wrk_effort: str = "medium",
    use_json_mgr: bool = True,
    cutoff_model: str | None = None,
) -> dict[str, dict[str, Any]]:
    eff_cutoff = cutoff_model or _default_cutoff_model()
    pm_extra = {"response_format": PRIMARY_MANAGE_JSON_SCHEMA} if use_json_mgr else None
    wrk = build_role_route(model, wrk_effort, "worker")
    return {
        "default": wrk,
        "primary_plan": build_role_route(model, mgr_effort, "primary_plan"),
        "lead_oracle": build_role_route(model, mgr_effort, "primary_plan"),
        "primary_manage": build_role_route(model, mgr_effort, "primary_manage", extra=pm_extra),
        "ideation": build_role_route(model, wrk_effort, "ideation"),
        "worker": wrk,
        "finalize": build_role_route(model, wrk_effort, "finalize"),
        "cutoff_summary": {
            "model": eff_cutoff,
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
    manage_model: str | None = None,
    ideation_model: str | None = None,
    finalize_model: str | None = None,
    use_json_mgr: bool = True,
    cutoff_model: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Plan, manage, and finalize run on plan_model (the lead) unless overridden, workers on worker_model.

    manage_model defaults to plan_model so the lead grades worker output and directs repairs;
    cutoff_model defaults to a no-swap helper model derived from the capability catalog.
    """
    eff_mgr_model = manage_model or plan_model
    eff_ideate_model = ideation_model or plan_model
    eff_cutoff = cutoff_model or _default_cutoff_model()
    pm_extra = {"response_format": PRIMARY_MANAGE_JSON_SCHEMA} if use_json_mgr else None
    wrk = build_role_route(worker_model, worker_effort, "worker")
    return {
        "default": wrk,
        "primary_plan": build_role_route(plan_model, mgr_effort or plan_effort, "primary_plan"),
        "lead_oracle": build_role_route(plan_model, mgr_effort or plan_effort, "primary_plan"),
        "ideation": build_role_route(eff_ideate_model, plan_effort, "ideation"),
        "finalize": build_role_route(finalize_model or plan_model, plan_effort, "finalize"),
        "primary_manage": build_role_route(
            eff_mgr_model, mgr_effort or plan_effort, "primary_manage", extra=pm_extra
        ),
        "worker": wrk,
        "cutoff_summary": {
            "model": eff_cutoff,
            "reasoning_effort": "none",
            "max_tokens": 1024,
        },
    }
