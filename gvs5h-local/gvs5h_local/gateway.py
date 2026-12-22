"""Home-gateway SSE streaming client, /v1/decision helper, and Mac resource guard."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .presets import load_config


class _RequestCancelled(Exception):
    """Internal sentinel raised when cancel_event interrupts an active gateway call."""


def _force_close_response(resp: Any) -> None:
    """Shut down the underlying socket and close an HTTPResponse so blocked reads abort immediately."""
    if resp is None:
        return
    try:
        raw = getattr(getattr(resp, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
    except Exception:
        pass
    try:
        resp.close()
    except Exception:
        pass


def _open_cancellable(
    req: urllib.request.Request,
    timeout: float,
    cancel_event: threading.Event | None,
) -> Any:
    """Open urllib request while remaining interruptible (<150ms) during connect, swap, or prefill."""
    if cancel_event is None:
        return urllib.request.urlopen(req, timeout=timeout)
    if cancel_event.is_set():
        raise _RequestCancelled()

    box: dict[str, Any] = {}
    opened = threading.Event()
    aborted = threading.Event()

    def _opener() -> None:
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
            if aborted.is_set():
                _force_close_response(r)
                return
            box["resp"] = r
        except BaseException as exc:  # noqa: BLE001
            box["err"] = exc
        finally:
            opened.set()

    threading.Thread(target=_opener, daemon=True).start()
    while not opened.wait(0.15):
        if cancel_event.is_set():
            aborted.set()
            raise _RequestCancelled()
    if cancel_event.is_set():
        aborted.set()
        _force_close_response(box.get("resp"))
        raise _RequestCancelled()
    if "err" in box:
        raise box["err"]
    return box["resp"]


def _attach_cancel_closer(resp: Any, cancel_event: threading.Event | None) -> threading.Event | None:
    """Watch cancel_event in background and force-close resp socket within 150ms if fired mid-stream."""
    if cancel_event is None or resp is None:
        return None
    done = threading.Event()

    def _watch() -> None:
        while not done.is_set():
            if cancel_event.wait(0.15):
                if not done.is_set():
                    _force_close_response(resp)
                return

    threading.Thread(target=_watch, daemon=True).start()
    return done


def _sleep_cancellable(seconds: float, cancel_event: threading.Event | None) -> bool:
    """Sleep up to seconds; return True immediately if cancel_event is set."""
    if cancel_event is None:
        time.sleep(seconds)
        return False
    return cancel_event.wait(seconds)

_KEY_CACHE: str | None = None
_KEY_LOCK = threading.Lock()


def gateway_base_url() -> str:
    cfg = load_config()
    return os.environ.get(
        "GVS5H_GATEWAY_BASE",
        os.environ.get("ESCALATION_GATEWAY_BASE", cfg.get("default_gateway_base", "")),
    ).rstrip("/")


def gateway_api_key() -> str:
    global _KEY_CACHE
    env_key = os.environ.get("GVS5H_GATEWAY_KEY", os.environ.get("ESCALATION_GATEWAY_KEY", "")).strip()
    if env_key:
        return env_key
    with _KEY_LOCK:
        if _KEY_CACHE is not None:
            return _KEY_CACHE
        cfg = load_config()
        key_file = os.path.expanduser(
            os.environ.get(
                "GVS5H_GATEWAY_KEY_FILE",
                os.environ.get(
                    "ESCALATION_GATEWAY_KEY_FILE",
                    cfg.get("default_gateway_key_file", "~/.config/opencode/home-gateway.key"),
                ),
            )
        )
        if not os.path.exists(key_file):
            raise RuntimeError(f"Home gateway key file not found: {key_file}")
        with open(key_file, "r", encoding="utf-8") as f:
            _KEY_CACHE = f.read().strip()
        if not _KEY_CACHE:
            raise RuntimeError(f"Home gateway key file is empty: {key_file}")
        return _KEY_CACHE


def est_prompt_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    chars = 0
    for m in messages:
        chars += len(str(m.get("content") or "")) + 24
        if m.get("tool_calls"):
            try:
                chars += len(json.dumps(m["tool_calls"]))
            except Exception:
                chars += len(str(m["tool_calls"]))
    if tools:
        try:
            chars += len(json.dumps(tools))
        except Exception:
            chars += len(str(tools))
    return int(chars / 3.2) + 64


def safe_max_tokens(
    model_name: str,
    messages: list[dict[str, Any]],
    role_cap: int | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> int:
    cfg = load_config()
    model_ctx = int((cfg.get("model_ctx") or {}).get(model_name, 131072))
    est_prompt = est_prompt_tokens(messages, tools=tools)
    avail = model_ctx - est_prompt - 1024
    if avail < 256:
        avail = max(128, model_ctx - est_prompt - 256)
    cap = int(role_cap) if (role_cap is not None and role_cap > 0) else 16384
    hard_cap = (cfg.get("model_hard_max_tokens") or {}).get(model_name)
    if hard_cap is not None:
        cap = min(cap, int(hard_cap))
    return max(128, min(cap, avail))


_SPLASH_HYSTERESIS_LOCK = threading.Lock()
_SPLASH_GROWTH_SINCE: float | None = None
_SPLASH_BLOCK_SEEN: bool = False  # hysteresis only applies after a blocked reading in this process
_SPLASH_HYSTERESIS_S: float = 60.0
_SPLASH_START_CLAIM_BYTES: int = 135 * 1024 * 1024  # 135 MiB per new request state claim


def reset_splash_hysteresis() -> None:
    """Reset the Splash memory-governor growth hysteresis timer (primarily for tests)."""
    global _SPLASH_GROWTH_SINCE, _SPLASH_BLOCK_SEEN
    with _SPLASH_HYSTERESIS_LOCK:
        _SPLASH_GROWTH_SINCE = None
        _SPLASH_BLOCK_SEEN = False


def compute_splash_safe_lanes(
    status_payload: dict[str, Any] | None,
    *,
    now_s: float | None = None,
    hysteresis_s: float = _SPLASH_HYSTERESIS_S,
    max_lanes: int | None = None,
) -> tuple[int | None, dict[str, Any]]:
    """Compute safe M5 Splash concurrency from /status memory_governor with 60s scale-up hysteresis.

    Splash 1.8.1 refuses additional lanes under macOS memory pressure (each new request needs a
    ~135 MiB state buffer), and `growth_allowed` can flap every 30-90s. In addition, SSD expert
    streaming thrashes above 1-2 lanes when only ~38% of experts fit in RAM, so `max_lanes`
    (from `m5_max_lanes` config, defaulting to 1 until a clean width sweep raises it) caps the
    ceiling regardless of Splash's `maximum_batch_width`.
    """
    global _SPLASH_GROWTH_SINCE, _SPLASH_BLOCK_SEEN
    if not isinstance(status_payload, dict):
        return None, {}
    gov = status_payload.get("memory_governor")
    adm = status_payload.get("admission")
    budget = (status_payload.get("memory_plan") or {}).get("budget")
    state = status_payload.get("state")
    if not isinstance(gov, dict) and not isinstance(budget, dict):
        return None, {}
    gov = gov if isinstance(gov, dict) else {}
    adm = adm if isinstance(adm, dict) else {}
    budget = budget if isinstance(budget, dict) else {}
    state = state if isinstance(state, dict) else {}

    growth_allowed = bool(gov.get("growth_allowed", False))
    waiting_memory = int(adm.get("waiting_memory") or 0)
    system_pressure = str(gov.get("system_pressure") or "normal").strip().lower()
    host_headroom = max(0, int(gov.get("host_headroom_bytes") or 0))
    lane_state = max(0, int(budget.get("lane_state_bytes") or _SPLASH_START_CLAIM_BYTES))
    max_width = max(1, int(budget.get("maximum_batch_width") or 4))
    cfg_cap = max(1, int(max_lanes if max_lanes is not None else load_config().get("m5_max_lanes", 1)))
    eff_max_width = min(max_width, cfg_cap)
    active_lanes = max(0, int(state.get("active_lanes") or 0))

    now = time.monotonic() if now_s is None else float(now_s)
    can_grow = growth_allowed and waiting_memory == 0 and system_pressure == "normal"

    with _SPLASH_HYSTERESIS_LOCK:
        if not can_grow:
            _SPLASH_GROWTH_SINCE = None
            _SPLASH_BLOCK_SEEN = True
            safe_lanes = 1
            held_s = 0.0
        else:
            if _SPLASH_GROWTH_SINCE is None:
                # A fresh process (e.g. a new batch sizing its pool once) has no flapping history, so a
                # healthy first reading counts as already held; the 60 s wait starts after a blocked one.
                _SPLASH_GROWTH_SINCE = now if _SPLASH_BLOCK_SEEN else now - hysteresis_s
            held_s = max(0.0, now - _SPLASH_GROWTH_SINCE)
            if held_s < hysteresis_s:
                safe_lanes = 1
            else:
                per_lane = max(1, lane_state + _SPLASH_START_CLAIM_BYTES)
                safe_lanes = max(1, min(eff_max_width, active_lanes + (host_headroom // per_lane)))

    return safe_lanes, {
        "splash_growth_allowed": growth_allowed,
        "splash_waiting_memory": waiting_memory,
        "splash_system_pressure": system_pressure,
        "splash_host_headroom_bytes": host_headroom,
        "splash_active_lanes": active_lanes,
        "splash_growth_held_s": round(held_s, 1),
        "splash_safe_lanes": safe_lanes,
        "splash_max_batch_width": max_width,
        "m5_max_lanes_cap": cfg_cap,
    }


def check_mac_resources(min_free_pct: int | None = None) -> tuple[bool, dict[str, Any]]:
    """Return (ok, info) checking macOS memory_pressure and Splash /status governor before routing to M5 Pro."""
    cfg = load_config()
    threshold = int(min_free_pct if min_free_pct is not None else cfg.get("min_mac_free_pct", 15))
    info: dict[str, Any] = {"free_pct": None, "min_free_pct": threshold, "splash_ready": None}
    if sys.platform != "darwin":
        return True, info
    try:
        out = subprocess.check_output(["memory_pressure"], text=True, timeout=8)
        m = re.search(r"System-wide memory free percentage:\s*(\d+)%", out)
        if m:
            info["free_pct"] = int(m.group(1))
    except Exception as e:
        info["memory_error"] = str(e)

    # Lightweight local Splash probe if key exists (also reads memory_governor for safe lane cap)
    skey = local_splash_api_key()
    if skey:
        try:
            req = urllib.request.Request(
                f"{local_splash_base_url()}/status",
                headers={"Authorization": f"Bearer {skey}"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                info["splash_ready"] = (resp.status == 200)
                if resp.status == 200:
                    try:
                        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                        _, splash_meta = compute_splash_safe_lanes(payload)
                        info.update(splash_meta)
                    except Exception:
                        pass
        except Exception as e:
            info["splash_ready"] = False
            info["splash_error"] = str(e)[:120]

    splash_ok = info["splash_ready"] is not False
    if info["splash_ready"] is True and min_free_pct is None:
        # macOS memory_pressure "free %" counts reclaimable file cache as used and can dip
        # below 15% while Splash is healthy; trust Splash's own /status governor and keep
        # free_pct advisory unless the caller explicitly passed min_free_pct.
        pressure = str(info.get("splash_system_pressure") or "").lower()
        waiting_mem = int(info.get("splash_waiting_memory") or 0)
        info["free_pct_advisory"] = True
        governor_ok = (pressure != "critical") and (waiting_mem <= 0)
        return (splash_ok and governor_ok), info

    free_ok = info["free_pct"] is None or info["free_pct"] >= threshold
    return (free_ok and splash_ok), info


def check_gateway_health(timeout: int = 8) -> dict[str, Any]:
    """Check /health and /v1/models on the home gateway."""
    base = gateway_base_url()
    root = base[:-3] if base.endswith("/v1") else base
    result: dict[str, Any] = {"gateway_base": base, "healthy": False, "models": []}
    try:
        key = gateway_api_key()
    except Exception as e:
        result["error"] = str(e)
        return result

    try:
        req = urllib.request.Request(f"{root}/health", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            result["healthy"] = (resp.status == 200)
            try:
                result["health"] = json.loads(raw)
            except Exception:
                result["health_raw"] = raw[:300]
    except Exception as e:
        result["health_error"] = str(e)[:200]

    try:
        req = urllib.request.Request(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            result["models"] = [m.get("id") for m in (data.get("data") or []) if m.get("id")]
            if result["models"]:
                result["healthy"] = True
    except Exception as e:
        result["models_error"] = str(e)[:200]

    return result


_BASALT_MODEL_MAP: dict[str, str] = {
    "home": "qwen4-35b-a3b",
    "home-uncensored": "qwen4-35b-a3b-uncensored",
    "qwen4-swarm": "qwen4-35b-a3b-swarm",
    "qwen4-swarm-uncensored": "qwen4-35b-a3b-swarm-uncensored",
    "qwen4-swarm-32k": "qwen4-35b-a3b-swarm-32k",
    "qwen4-micro": "qwen4-35b-a3b-micro",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen4-35b-a3b-swarm": "qwen4-35b-a3b-swarm",
    "qwen4-35b-a3b-swarm-32k": "qwen4-35b-a3b-swarm-32k",
    "qwen4-35b-a3b-micro": "qwen4-35b-a3b-micro",
    "mistral5-nano": "mistral5-nano",
    "mistral5-nano-1m": "mistral5-nano-1m",
    "mistral5-nano-vision": "mistral5-nano-vision",
    "muse-glimmer-1.5": "muse-glimmer-1.5",
    "muse-glimmer-1.5-1m": "muse-glimmer-1.5-1m",
    "muse-glimmer-1.5-swarm": "muse-glimmer-1.5-swarm",
    "deepseek-v4.1-flash": "deepseek-v4.1-flash",
}


def _normalize_4090_model(raw: Any) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s.lower() in ("none", "null", "unloaded", "idle"):
        return None
    return _BASALT_MODEL_MAP.get(s, s)


def _normalize_3080_model(node: dict[str, Any]) -> str | None:
    raw = node.get("active_model") or node.get("loaded_model") or node.get("model")
    if isinstance(raw, str) and raw.strip() and raw.strip().lower() not in ("none", "null", "unloaded"):
        s = raw.strip()
        if s in (
            "qwen4-3080",
            "qwen4-3080-256k",
            "qwen4-3080-swarm",
            "qwen4-3080-micro",
            "mistral5-3080",
            "gemma-3080",
        ):
            return s
        low = s.lower()
        if "nemochonk" in low or "mistral5" in low or "mistral-5" in low:
            return "mistral5-3080"
    prof = str(node.get("profile") or "").strip().lower()
    if prof == "mistral5":
        return "mistral5-3080"
    if prof == "256k":
        return "qwen4-3080-256k"
    if prof == "micro":
        return "qwen4-3080-micro"
    if prof == "swarm":
        return "qwen4-3080-swarm"
    if prof in ("64k", "default"):
        return "qwen4-3080"
    n_ctx = node.get("n_ctx")
    if isinstance(n_ctx, int) and n_ctx >= 131072:
        return "qwen4-3080-256k"
    slots_total = node.get("slots_total")
    if isinstance(slots_total, int) and slots_total >= 8:
        return "qwen4-3080-micro"
    if isinstance(slots_total, int) and slots_total >= 4:
        return "qwen4-3080-swarm"
    return "qwen4-3080" if node.get("loaded") else None


def fetch_monitor_state(timeout: int = 4) -> dict[str, Any] | None:
    """Fetch GET /monitor/state from the home gateway (fast LAN/Tailscale poll)."""
    base = gateway_base_url()
    if not base:
        return None
    root = base[:-3] if base.endswith("/v1") else base
    try:
        key = gateway_api_key()
    except Exception:
        return None
    try:
        req = urllib.request.Request(
            f"{root}/monitor/state",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def parse_cluster_availability(
    monitor_state: dict[str, Any] | None,
    mac_ok: bool,
    mac_info: dict[str, Any],
    *,
    gateway_offline: bool = False,
) -> dict[str, Any]:
    """Normalize live cluster node availability from /monitor/state + Mac memory_pressure."""
    nodes = (monitor_state.get("nodes") or {}) if isinstance(monitor_state, dict) else {}
    tier_4090 = str((monitor_state or {}).get("tier_4090") or "").strip().lower()

    # --- RTX 4090 (Basalt) ---
    n4090 = nodes.get("rtx4090") if isinstance(nodes.get("rtx4090"), dict) else {}
    if gateway_offline:
        r4090 = {
            "available": False,
            "gaming": False,
            "state": "offline",
            "wakeable": False,
            "active_model": None,
        }
    elif not monitor_state:
        r4090 = {
            "available": True,
            "gaming": False,
            "state": "available",
            "wakeable": False,
            "active_model": None,
        }
    else:
        st4 = str(n4090.get("state") or "").strip().lower()
        gaming4 = bool(n4090.get("gaming")) or st4 == "gaming" or tier_4090 == "gaming"
        if not st4:
            if gaming4:
                st4 = "gaming"
            elif n4090.get("online") is False or tier_4090 in ("offline", "down"):
                st4 = "offline"
            elif n4090.get("loaded") is False:
                st4 = "idle_unloaded"
            else:
                st4 = "available"
        wakeable4 = bool(n4090.get("wakeable")) or st4 == "idle_unloaded"
        if isinstance(n4090.get("available"), bool):
            avail4 = bool(n4090["available"]) and not gaming4
        else:
            avail4 = st4 in ("available", "idle_unloaded") and not gaming4
        raw_m4 = (
            n4090.get("active_model")
            or n4090.get("loaded_model")
            or n4090.get("model")
        )
        active4 = _normalize_4090_model(raw_m4) if st4 == "available" else None
        r4090 = {
            "available": avail4,
            "gaming": gaming4,
            "state": st4,
            "wakeable": wakeable4,
            "active_model": active4,
        }

    # --- RTX 3080 (Strata) ---
    n3080 = nodes.get("rtx3080") if isinstance(nodes.get("rtx3080"), dict) else {}
    if gateway_offline:
        r3080 = {
            "available": False,
            "gaming": False,
            "state": "offline",
            "wakeable": False,
            "active_model": None,
        }
    elif not monitor_state:
        r3080 = {
            "available": True,
            "gaming": False,
            "state": "available",
            "wakeable": False,
            "active_model": None,
        }
    else:
        st3 = str(n3080.get("state") or "").strip().lower()
        gaming3 = bool(n3080.get("gaming")) or st3 == "gaming"
        if not st3:
            if gaming3:
                st3 = "gaming"
            elif n3080.get("online") is False:
                st3 = "offline"
            elif n3080.get("loaded") is False:
                st3 = "idle_unloaded"
            else:
                st3 = "available"
        wakeable3 = bool(n3080.get("wakeable")) or st3 == "idle_unloaded"
        if isinstance(n3080.get("available"), bool):
            avail3 = bool(n3080["available"]) and not gaming3
        else:
            avail3 = st3 in ("available", "idle_unloaded") and not gaming3
        active3 = _normalize_3080_model(n3080) if st3 == "available" else None
        r3080 = {
            "available": avail3,
            "gaming": gaming3,
            "state": st3,
            "wakeable": wakeable3,
            "active_model": active3,
        }

    # --- Apple M5 Pro (Splash) ---
    m5_low_ram = (
        str(mac_info.get("splash_system_pressure") or "").lower() == "critical"
        or int(mac_info.get("splash_waiting_memory") or 0) > 0
        or (mac_info.get("free_pct") is not None and mac_info.get("free_pct") < mac_info.get("min_free_pct", 15))
    )
    m5_state = "available" if mac_ok else ("low_ram" if m5_low_ram else "offline")
    m5 = {
        "available": bool(mac_ok),
        "state": m5_state,
        **dict(mac_info or {}),
    }

    # --- PS5 (PS5LM jev-decision) ---
    nps5 = nodes.get("ps5") if isinstance(nodes.get("ps5"), dict) else {}
    if gateway_offline:
        ps5_avail = False
    else:
        ps5_avail = True if not nps5 else (nps5.get("online") is not False and str(nps5.get("state") or "").lower() != "offline")
    ps5 = {
        "available": bool(ps5_avail),
        "state": "available" if ps5_avail else "offline",
    }

    return {
        "rtx4090": r4090,
        "rtx3080": r3080,
        "m5_pro": m5,
        "ps5": ps5,
        "monitor_ok": monitor_state is not None,
        "direct_local_splash": bool(gateway_offline and mac_ok),
    }


_HOME_GATEWAY_OFFLINE_UNTIL: float = 0.0
_LOCAL_SPLASH_SWITCH_LOCK = threading.Lock()
_M5_SPLASH_MODELS = frozenset(
    {"qwen4-m5-pro", "qwen4-m5-pro-1m", "qwen4-m5-pro-512k", "qwen4-m5-pro-swarm", "qwen4-m5-pro-micro"}
)
# Splash on the M5 has two profiles: 1m (default, 1 lane x 1M) and 512x2 (2 lanes x 512K, manual only).
# Every M5 model name uses 1m: a second lane waits on a memory claim and adds no throughput.
_M5_PROFILE_FOR_MODEL: dict[str, str] = {
    "qwen4-m5-pro": "1m",
    "qwen4-m5-pro-1m": "1m",
    "qwen4-m5-pro-512k": "1m",
    "qwen4-m5-pro-swarm": "1m",
    "qwen4-m5-pro-micro": "1m",
}


def direct_splash_forced() -> bool:
    for var in ("GVS5H_DIRECT_SPLASH", "GVS5H_OFFLINE"):
        if os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def local_splash_base_url() -> str:
    return os.environ.get("GVS5H_LOCAL_SPLASH_URL", "http://127.0.0.1:8095").rstrip("/")


def local_splash_control_url() -> str:
    return os.environ.get("GVS5H_LOCAL_SPLASH_CONTROL_URL", "http://127.0.0.1:8096").rstrip("/")


def local_splash_api_key() -> str | None:
    env_key = os.environ.get("SPLASH_API_KEY", "").strip()
    if env_key:
        return env_key
    key_path = os.path.expanduser(os.environ.get("GVS5H_LOCAL_SPLASH_KEY_FILE", "~/.config/splash/api.key"))
    if not os.path.exists(key_path):
        return None
    try:
        with open(key_path, "r", encoding="utf-8") as f:
            k = f.read().strip()
        return k or None
    except OSError:
        return None


def _local_splash_reachable() -> bool:
    for probe in (f"{local_splash_base_url()}/health", f"{local_splash_control_url()}/health"):
        try:
            with urllib.request.urlopen(probe, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def _ensure_local_splash_profile(model: str, timeout: int = 80) -> None:
    target = _M5_PROFILE_FOR_MODEL.get((model or "").strip(), "1m")
    skey = local_splash_api_key()
    if not skey:
        return
    ctrl = local_splash_control_url()
    with _LOCAL_SPLASH_SWITCH_LOCK:
        try:
            req = urllib.request.Request(
                f"{ctrl}/profile",
                headers={"Authorization": f"Bearer {skey}"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("profile") == target:
                        return
        except Exception:
            pass
        try:
            req = urllib.request.Request(
                f"{ctrl}/switch",
                data=json.dumps({"profile": target}).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {skey}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
        except Exception:
            pass


def _use_direct_local_splash() -> bool:
    if direct_splash_forced():
        return local_splash_api_key() is not None
    if time.monotonic() < _HOME_GATEWAY_OFFLINE_UNTIL:
        return local_splash_api_key() is not None
    return False


def _resolve_chat_endpoint(model: str) -> tuple[str, str, str, bool]:
    """Return (url, api_key, backend_model, is_direct_local_splash)."""
    if _use_direct_local_splash():
        skey = local_splash_api_key()
        if skey:
            _ensure_local_splash_profile(model)
            return f"{local_splash_base_url()}/v1/chat/completions", skey, "qwen4-m5-pro", True
    return f"{gateway_base_url()}/chat/completions", gateway_api_key(), model, False


def fetch_cluster_availability(
    min_mac_free_pct: int | None = None,
    timeout: int = 4,
) -> dict[str, Any]:
    """Poll /monitor/state + local Mac memory_pressure; auto-detect offline direct-local Splash."""
    global _HOME_GATEWAY_OFFLINE_UNTIL
    mac_ok, mac_info = check_mac_resources(min_mac_free_pct)
    if direct_splash_forced():
        _HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 30.0
        return parse_cluster_availability(None, mac_ok, mac_info, gateway_offline=True)
    mon = fetch_monitor_state(timeout=timeout)
    if mon is not None:
        _HOME_GATEWAY_OFFLINE_UNTIL = 0.0
        return parse_cluster_availability(mon, mac_ok, mac_info)
    # Home monitor unreachable: check whether home gateway itself is down while local Splash is up.
    if mac_ok and (mac_info.get("splash_ready") or _local_splash_reachable()):
        gw = check_gateway_health(timeout=min(2, max(1, timeout)))
        if not gw.get("healthy"):
            _HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 15.0
            return parse_cluster_availability(None, mac_ok, mac_info, gateway_offline=True)
    return parse_cluster_availability(mon, mac_ok, mac_info)


def _apply_reasoning_params(
    body: dict[str, Any],
    model: str,
    reasoning_effort: str | None,
    reasoning_budget_tokens: int | None,
) -> None:
    """Attach reasoning_effort and thinking-budget fields, adapting for Splash 1.8.1 on M5 Pro.

    Splash 1.8.1 aliases Qwen4 'medium' -> 'high' and 'minimal' -> 'low' (the chat template rejects
    minimal, so 'minimal' silently enables full low thinking). For M5 Splash:
    - 'minimal' / 'none' / 'off' -> 'none' (true zero-think) and omit thinking budgets.
    - 'medium' -> 'low' with 'thinking_token_budget' (Splash ignores 'reasoning_budget_tokens').
    """
    is_m5 = (model or "").strip() in _M5_SPLASH_MODELS
    m5_zero_think = False
    if reasoning_effort:
        eff = reasoning_effort.strip()
        eff_low = eff.lower()
        if is_m5 and eff_low in ("minimal", "none", "off"):
            eff = "none"
            m5_zero_think = True
        elif is_m5 and eff_low == "medium":
            eff = "low"
        body["reasoning_effort"] = eff
    if not m5_zero_think and reasoning_budget_tokens is not None and int(reasoning_budget_tokens) > 0:
        rb = int(reasoning_budget_tokens)
        body["reasoning_budget_tokens"] = rb
        if is_m5:
            body["thinking_token_budget"] = rb


_SAFE_REPEAT_CHARS = frozenset(" \t\r\n-=*#_~|.+/\\0x,:")


def detect_repetition_loop(buf: str) -> tuple[int, int] | None:
    """Detect a degenerate periodic repetition at the end of `buf`.

    Returns ``(period, run_chars)`` when tripped, else ``None``.
    - Non-decorative units:
      - period 1..4: >= 16 consecutive reps and >= 48 chars (e.g. ``\\n\\n<`` x 16)
      - period 5..64: >= 10 consecutive reps and >= max(120, 10 * period) chars
    - Pure decorative/whitespace/hex units (e.g. ``---``, ``00 ``, indentation):
      require >= 600 chars so markdown dividers, indentation, and hex dumps never false-trigger.
    """
    if len(buf) < 48:
        return None
    tail = buf[-1024:]
    tn = len(tail)
    max_p = min(64, tn // 10)
    for p in range(1, max_p + 1):
        unit = tail[tn - p :]
        if tail[tn - 2 * p : tn - p] != unit:
            continue
        decorative = all(ch in _SAFE_REPEAT_CHARS for ch in unit)
        min_reps = 16 if p <= 4 else 10
        min_chars = 600 if decorative else (48 if p <= 4 else max(120, 10 * p))
        need_reps = max(min_reps, (min_chars + p - 1) // p)
        if tn < need_reps * p:
            continue
        reps = 2
        pos = tn - 2 * p
        while pos >= p and tail[pos - p : pos] == unit:
            reps += 1
            pos -= p
        if reps >= need_reps:
            return p, reps * p
    return None


def trim_repetition_tail(text: str, period: int) -> str:
    """Strip the degenerate repeating `period`-char suffix from `text`."""
    if not text or period <= 0 or len(text) < period * 2:
        return text
    unit = text[-period:]
    end = len(text)
    while end >= period and text[end - period : end] == unit:
        end -= period
    return text[:end].rstrip()


def _apply_model_sampling_defaults(
    body: dict[str, Any],
    model: str,
    *,
    temperature: float,
    top_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
) -> None:
    """Apply model-appropriate sampling defaults (DeepSeek V4.1 Flash needs temp=1.0/top_p=0.95; Strata NemoChonk refuses penalties)."""
    eff_temp = float(temperature)
    mlow = (model or "").strip().lower()
    is_deepseek_v4 = mlow.startswith("deepseek-v4")
    is_nemochonk_strata = mlow == "mistral5-3080" or "nemochonk" in mlow
    if is_deepseek_v4:
        # DeepSeek-V4.1-Flash (especially 1.5-bit UD-IQ1_M at long ctx) locks into `<` loops at greedy temp=0.2.
        if 0.0 < eff_temp <= 0.35:
            eff_temp = 1.0
        if top_p is None:
            top_p = 0.95
        if presence_penalty is None:
            presence_penalty = 0.15
    body["temperature"] = eff_temp
    if top_p is not None:
        body["top_p"] = float(top_p)
    if not is_nemochonk_strata:
        if presence_penalty is not None:
            body["presence_penalty"] = float(presence_penalty)
        if repetition_penalty is not None:
            body["repetition_penalty"] = float(repetition_penalty)


def gateway_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.2,
    top_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    reasoning_effort: str | None = None,
    reasoning_budget_tokens: int | None = None,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    cancel_event: threading.Event | None = None,
    chunk_timeout: int = 300,
    wall_timeout: int = 1800,
    attempts: int = 3,
    meta: dict[str, Any] | None = None,
) -> str:
    """SSE streaming call to the home gateway with safe max_tokens and immediate socket close on abort."""
    if cancel_event is not None and cancel_event.is_set():
        if meta is not None:
            meta["cancelled"] = True
            meta["finish_reason"] = "cancelled"
        return ""
    cur_max = safe_max_tokens(model, messages, role_cap=max_tokens)

    last_text = ""
    attempts_limit = max(1, min(3, int(attempts)))
    use_response_format = response_format
    req_messages = list(messages)

    for attempt in range(attempts_limit):
        if cancel_event is not None and cancel_event.is_set():
            if meta is not None:
                meta["cancelled"] = True
                meta["finish_reason"] = "cancelled"
            return ""
        url, api_key, req_model, is_direct = _resolve_chat_endpoint(model)
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "gvs5h-local/0.1",
        }
        if headers:
            for k, v in headers.items():
                if v is not None:
                    req_headers[str(k)] = str(v)
        body: dict[str, Any] = {
            "model": req_model,
            "messages": req_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": cur_max,
        }
        _apply_model_sampling_defaults(
            body,
            "qwen4-m5-pro" if is_direct else model,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )
        _apply_reasoning_params(body, "qwen4-m5-pro" if is_direct else model, reasoning_effort, reasoning_budget_tokens)
        if is_direct:
            body.pop("reasoning_budget_tokens", None)
        if use_response_format is not None:
            body["response_format"] = use_response_format

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=req_headers,
        )
        t_start = time.monotonic()
        t_first: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_tail = ""
        reasoning_tail = ""
        loop_hit: tuple[str, int, int] | None = None
        finish_reason: str | None = None
        saw_tool_calls = False
        usage: dict[str, Any] = {}
        resp = None
        cancel_done: threading.Event | None = None

        try:
            resp = _open_cancellable(req, chunk_timeout, cancel_event)
            cancel_done = _attach_cancel_closer(resp, cancel_event)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise _RequestCancelled()
                if time.monotonic() - t_start > wall_timeout:
                    raise TimeoutError(f"gateway wall timeout >{wall_timeout}s")
                raw_line = resp.readline()
                if not raw_line:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _RequestCancelled()
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    delta = ch.get("delta") or {}
                    dc = delta.get("content")
                    dr = delta.get("reasoning_content")
                    if dr is None:
                        dr = delta.get("reasoning")
                    if dc:
                        if t_first is None:
                            t_first = time.monotonic()
                        content_parts.append(dc)
                        content_tail = (content_tail + dc)[-2048:]
                        hit = detect_repetition_loop(content_tail)
                        if hit is not None:
                            loop_hit = ("content", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                    if dr:
                        if t_first is None:
                            t_first = time.monotonic()
                        reasoning_parts.append(dr)
                        reasoning_tail = (reasoning_tail + dr)[-2048:]
                        hit = detect_repetition_loop(reasoning_tail)
                        if hit is not None:
                            loop_hit = ("reasoning", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                    if delta.get("tool_calls"):
                        saw_tool_calls = True
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            if meta is not None:
                meta.setdefault("discarded", []).append({
                    "attempt": attempt + 1,
                    "why": f"HTTPError {e.code}",
                    "body": err_body,
                })
            low = err_body.lower()
            if e.code == 400 and use_response_format is not None and any(
                s in low for s in ("response_format", "json_schema", "grammar", "unsupported")
            ):
                use_response_format = None
                continue
            if e.code == 400 and any(
                s in low for s in ("context", "maximum context", "too long", "exceeds", "n_ctx")
            ) and cur_max > 256:
                cur_max = max(128, cur_max // 2)
                continue
            if e.code in (400, 401, 402, 403, 404):
                break
            if _sleep_cancellable(min(15.0, 2.0 * (attempt + 1)), cancel_event):
                if meta is not None:
                    meta["cancelled"] = True
                    meta["finish_reason"] = "cancelled"
                return ""
            continue
        except _RequestCancelled:
            if meta is not None:
                meta["cancelled"] = True
                meta["finish_reason"] = "cancelled"
            return ""
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                if meta is not None:
                    meta["cancelled"] = True
                    meta["finish_reason"] = "cancelled"
                return ""
            if meta is not None:
                meta.setdefault("discarded", []).append({
                    "attempt": attempt + 1,
                    "why": f"{type(e).__name__}: {str(e)[:200]}",
                })
            if (
                not is_direct
                and isinstance(e, (urllib.error.URLError, TimeoutError, OSError))
                and local_splash_api_key() is not None
                and _local_splash_reachable()
                and attempt + 1 < attempts_limit
            ):
                global _HOME_GATEWAY_OFFLINE_UNTIL
                _HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 15.0
                continue
            if attempt + 1 < attempts_limit:
                if _sleep_cancellable(2.0 * (attempt + 1), cancel_event):
                    if meta is not None:
                        meta["cancelled"] = True
                        meta["finish_reason"] = "cancelled"
                    return ""
            continue
        finally:
            if cancel_done is not None:
                cancel_done.set()
            _force_close_response(resp)

        elapsed_s = time.monotonic() - t_start
        ttft_s = (t_first - t_start) if t_first is not None else elapsed_s
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        if loop_hit is not None:
            lkind, lperiod, lchars = loop_hit
            if lkind == "content":
                content = trim_repetition_tail(content, lperiod)
            else:
                reasoning = trim_repetition_tail(reasoning, lperiod)
            if meta is not None:
                meta["loop_detected"] = True
                meta["loop_detail"] = f"{lkind} period={lperiod} run={lchars}c"
                meta.setdefault("discarded", []).append({
                    "attempt": attempt + 1,
                    "why": f"repetition_loop:{lkind}:p{lperiod}",
                })
            if attempt + 1 < attempts_limit and not content.strip():
                presence_penalty = max(float(presence_penalty or 0.0), 0.5)
                temperature = max(float(temperature), 0.9)
                continue

        # If a non-tool call (planner/manager/ideation/cutoff) hallucinated a tool_call with empty content,
        # retry with a direct text-only reminder instead of returning tiny <think> text as the answer.
        if (finish_reason == "tool_calls" or saw_tool_calls) and not content.strip():
            if meta is not None:
                meta.setdefault("discarded", []).append({
                    "attempt": attempt + 1,
                    "why": "hallucinated_tool_calls_without_tools",
                })
            if attempt + 1 < attempts_limit:
                req_messages = list(messages) + [
                    {
                        "role": "user",
                        "content": "No tools are attached to this planning/summary step. Respond directly in plain text/JSON with NO tool calls.",
                    }
                ]
                continue
        if not content.strip() and reasoning.strip():
            content = reasoning

        ptok = usage.get("prompt_tokens")
        ctok = usage.get("completion_tokens")
        decode_dur = max(0.0, elapsed_s - ttft_s)
        decode_tps = None
        if ctok and decode_dur > 0.05:
            decode_tps = ctok / decode_dur
        elif ctok and elapsed_s > 0.05:
            decode_tps = ctok / elapsed_s

        if meta is not None:
            meta.update({
                "finish_reason": finish_reason,
                "completion_tokens": ctok,
                "prompt_tokens": ptok,
                "reasoning_chars": len(reasoning),
                "model": model,
                "ttft_s": round(ttft_s, 3),
                "elapsed_s": round(elapsed_s, 3),
                "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
                "attempts": attempt + 1,
                "max_tokens_sent": cur_max,
                "reasoning_effort": reasoning_effort,
                "reasoning_budget_tokens": reasoning_budget_tokens,
            })

        if content.strip():
            return content

        last_text = content or last_text
        if attempt + 1 < attempts_limit:
            time.sleep(2.0 * (attempt + 1))

    if meta is not None and not last_text.strip():
        meta["infra_exhausted"] = True
    return last_text


def gateway_chat_stream(
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    temperature: float = 0.2,
    top_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    reasoning_effort: str | None = None,
    reasoning_budget_tokens: int | None = None,
    max_tokens: int | None = None,
    headers: dict[str, str] | None = None,
    on_content_delta: Callable[[str], None] | None = None,
    on_reasoning_delta: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    chunk_timeout: int = 300,
    wall_timeout: int = 1800,
    attempts: int = 2,
) -> dict[str, Any]:
    """SSE streaming call to the home gateway supporting OpenAI tools, reasoning_content, and live callbacks."""
    cur_max = safe_max_tokens(model, messages, role_cap=max_tokens, tools=tools)

    attempts_limit = max(1, min(3, int(attempts)))
    last_err: Exception | None = None

    for attempt in range(attempts_limit):
        if cancel_event is not None and cancel_event.is_set():
            return {
                "content": "",
                "reasoning": "",
                "tool_calls": [],
                "finish_reason": "cancelled",
                "cancelled": True,
                "usage": {},
                "model": model,
                "elapsed_s": 0.0,
                "ttft_s": 0.0,
            }

        url, api_key, req_model, is_direct = _resolve_chat_endpoint(model)
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "gvs5h-local-acp/0.1",
        }
        if headers:
            for k, v in headers.items():
                if v is not None:
                    req_headers[str(k)] = str(v)

        body: dict[str, Any] = {
            "model": req_model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": cur_max,
        }
        _apply_model_sampling_defaults(
            body,
            "qwen4-m5-pro" if is_direct else model,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice if tool_choice is not None else "auto"
        _apply_reasoning_params(body, "qwen4-m5-pro" if is_direct else model, reasoning_effort, reasoning_budget_tokens)
        if is_direct:
            body.pop("reasoning_budget_tokens", None)

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=req_headers,
        )
        t_start = time.monotonic()
        t_first: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_tail = ""
        reasoning_tail = ""
        loop_hit: tuple[str, int, int] | None = None
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        emitted_any = False
        cancelled = False
        resp = None
        cancel_done_s: threading.Event | None = None

        def _merge_tool_calls(tc_list: list[dict[str, Any]]) -> None:
            for pos, tc in enumerate(tc_list):
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index")
                if not isinstance(idx, int):
                    idx = pos
                slot = tool_calls_by_idx.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                if tc.get("type"):
                    slot["type"] = str(tc["type"])
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments") is not None:
                        arg_piece = fn["arguments"]
                        if isinstance(arg_piece, (dict, list)):
                            slot["function"]["arguments"] += json.dumps(arg_piece)
                        else:
                            slot["function"]["arguments"] += str(arg_piece)

        try:
            resp = _open_cancellable(req, chunk_timeout, cancel_event)
            cancel_done_s = _attach_cancel_closer(resp, cancel_event)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "application/json" in ctype and "text/event-stream" not in ctype:
                raw_json = resp.read().decode("utf-8", errors="replace")
                ev = json.loads(raw_json)
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    ch = choices[0]
                    finish_reason = ch.get("finish_reason")
                    msg = ch.get("message") or {}
                    mc = msg.get("content") or ""
                    mr = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    if mr:
                        t_first = time.monotonic()
                        reasoning_parts.append(mr)
                        if on_reasoning_delta is not None:
                            emitted_any = True
                            on_reasoning_delta(mr)
                    if mc:
                        if t_first is None:
                            t_first = time.monotonic()
                        content_parts.append(mc)
                        if on_content_delta is not None:
                            emitted_any = True
                            on_content_delta(mc)
                    if isinstance(msg.get("tool_calls"), list):
                        _merge_tool_calls(msg["tool_calls"])
            else:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    if time.monotonic() - t_start > wall_timeout:
                        raise TimeoutError(f"gateway wall timeout >{wall_timeout}s")
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(ev.get("usage"), dict) and ev["usage"]:
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    delta = ch.get("delta") or ch.get("message") or {}
                    dc = delta.get("content")
                    dr = delta.get("reasoning_content")
                    if dr is None:
                        dr = delta.get("reasoning")
                    if dr:
                        if t_first is None:
                            t_first = time.monotonic()
                        reasoning_parts.append(dr)
                        reasoning_tail = (reasoning_tail + dr)[-2048:]
                        hit = detect_repetition_loop(reasoning_tail)
                        if hit is not None:
                            loop_hit = ("reasoning", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                        if on_reasoning_delta is not None:
                            emitted_any = True
                            on_reasoning_delta(dr)
                    if dc:
                        if t_first is None:
                            t_first = time.monotonic()
                        content_parts.append(dc)
                        content_tail = (content_tail + dc)[-2048:]
                        hit = detect_repetition_loop(content_tail)
                        if hit is not None:
                            loop_hit = ("content", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                        if on_content_delta is not None:
                            emitted_any = True
                            on_content_delta(dc)
                    if isinstance(delta.get("tool_calls"), list):
                        if t_first is None:
                            t_first = time.monotonic()
                        _merge_tool_calls(delta["tool_calls"])
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"Gateway HTTP {e.code} ({model}): {err_body}")
            low = err_body.lower()
            if (
                not emitted_any
                and e.code == 400
                and any(s in low for s in ("context", "maximum context", "too long", "exceeds", "n_ctx"))
                and cur_max > 256
            ):
                cur_max = max(128, cur_max // 2)
                continue
            if emitted_any or e.code in (400, 401, 402, 403, 404) or attempt + 1 >= attempts_limit:
                raise last_err from e
            if _sleep_cancellable(min(10.0, 2.0 * (attempt + 1)), cancel_event):
                cancelled = True
                break
            continue
        except _RequestCancelled:
            cancelled = True
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
            else:
                last_err = e
                if (
                    not emitted_any
                    and not is_direct
                    and isinstance(e, (urllib.error.URLError, TimeoutError, OSError))
                    and local_splash_api_key() is not None
                    and _local_splash_reachable()
                    and attempt + 1 < attempts_limit
                ):
                    global _HOME_GATEWAY_OFFLINE_UNTIL
                    _HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 15.0
                    continue
                if emitted_any or attempt + 1 >= attempts_limit:
                    raise
                if _sleep_cancellable(2.0 * (attempt + 1), cancel_event):
                    cancelled = True
                    break
                continue
        finally:
            if cancel_done_s is not None:
                cancel_done_s.set()
            _force_close_response(resp)

        elapsed_s = time.monotonic() - t_start
        ttft_s = (t_first - t_start) if t_first is not None else elapsed_s
        assembled_calls: list[dict[str, Any]] = []
        for idx in sorted(tool_calls_by_idx.keys()):
            tc = tool_calls_by_idx[idx]
            if not tc["id"]:
                tc["id"] = f"call_{int(time.time() * 1000)}_{idx}"
            assembled_calls.append(tc)

        final_content = "".join(content_parts)
        final_reasoning = "".join(reasoning_parts)
        loop_detected = False
        loop_detail = ""
        if loop_hit is not None:
            loop_detected = True
            lkind, lperiod, lchars = loop_hit
            loop_detail = f"{lkind} period={lperiod} run={lchars}c"
            if lkind == "content":
                final_content = trim_repetition_tail(final_content, lperiod)
            else:
                final_reasoning = trim_repetition_tail(final_reasoning, lperiod)

        return {
            "content": final_content,
            "reasoning": final_reasoning,
            "tool_calls": assembled_calls,
            "finish_reason": "cancelled" if cancelled else finish_reason,
            "cancelled": cancelled,
            "loop_detected": loop_detected,
            "loop_detail": loop_detail,
            "usage": usage,
            "model": model,
            "elapsed_s": round(elapsed_s, 3),
            "ttft_s": round(ttft_s, 3),
        }

    raise RuntimeError(f"gateway_chat_stream({model}) failed: {last_err}")


def gateway_decision(
    instructions: str,
    contexts: list[str],
    schema: dict[str, Any],
    *,
    model: str = "jev-decision",
    timeout: int = 20,
    headers: dict[str, str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call POST /v1/decision on the home gateway for fast structured gating (PS5 jev-decision, 4090 fallback)."""
    if _use_direct_local_splash():
        raise RuntimeError("home gateway offline (direct local Splash mode)")
    api_key = gateway_api_key()
    url = f"{gateway_base_url()}/decision"
    req_headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "gvs5h-local/0.1",
    }
    if headers:
        for k, v in headers.items():
            if v is not None:
                req_headers[str(k)] = str(v)

    body = {
        "model": model,
        "instructions": instructions,
        "contexts": list(contexts),
        "schema": schema,
    }
    t_start = time.monotonic()
    last_err: Exception | None = None
    for attempt in range(2):
        resp = None
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=req_headers,
            )
            resp = urllib.request.urlopen(req, timeout=timeout)
            out = json.loads(resp.read().decode("utf-8"))
            elapsed_s = time.monotonic() - t_start
            if meta is not None:
                meta.update({
                    "model": model,
                    "elapsed_s": round(elapsed_s, 3),
                    "ttft_s": round(elapsed_s, 3),
                    "finish_reason": "stop",
                    "attempts": attempt + 1,
                })
            return out
        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(0.5)
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
    if meta is not None:
        meta["infra_exhausted"] = True
        meta["error"] = str(last_err)
    raise RuntimeError(f"gateway_decision({model}) failed: {last_err}")
