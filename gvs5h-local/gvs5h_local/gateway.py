"""Home-gateway SSE streaming client, /v1/decision helper, and Mac resource guard."""

from __future__ import annotations

import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Callable

from .presets import get_catalog, load_config
from .routing_core import (
    CONTEXT_SAFETY_MARGIN,
    inspect_request_media_and_tokens,
    map_effort_for_model,
    normalize_cluster_state,
)
from .telemetry import get_telemetry_store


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
    """Estimate prompt + media tokens cleanly without inflating base64 image/video payloads."""
    fp = inspect_request_media_and_tokens(messages, tools=tools)
    return fp.total_prompt_tokens


def safe_max_tokens(
    model_name: str,
    messages: list[dict[str, Any]],
    role_cap: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    *,
    strict: bool = False,
) -> int:
    cfg = load_config()
    cat = get_catalog(cfg)
    cat_ctx = cat.ctx_of(model_name, 0) if cat.get(model_name) else 0
    model_ctx = int((cfg.get("model_ctx") or {}).get(model_name) or cat_ctx or 131072)
    est_prompt = est_prompt_tokens(messages, tools=tools)
    if strict and est_prompt >= model_ctx - 256:
        return 0
    avail = model_ctx - est_prompt - CONTEXT_SAFETY_MARGIN
    if avail < 256:
        avail = max(0 if strict else 128, model_ctx - est_prompt - 256)
    cap = int(role_cap) if (role_cap is not None and role_cap > 0) else 16384
    hard_cap = (cfg.get("model_hard_max_tokens") or {}).get(model_name)
    if hard_cap is None and cat.get(model_name):
        hard_cap = cat.hard_max_tokens_of(model_name)
    if hard_cap is not None:
        cap = min(cap, int(hard_cap))
    return max(0 if strict else 128, min(cap, avail))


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


def _normalize_4090_model(raw: Any) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    return get_catalog().normalize_backend_model("rtx4090", raw, exact_only=True)


def _normalize_3080_model(node: dict[str, Any]) -> str | None:
    raw = node.get("active_model") or node.get("loaded_model") or node.get("model_id") or node.get("model")
    prof = str(node.get("profile") or "").strip().lower() or None
    n_ctx = int(node.get("n_ctx") or 0)
    slots = int(node.get("slots_total") or 0)
    return get_catalog().normalize_backend_model("rtx3080", raw, profile=prof, n_ctx=n_ctx, slots=slots)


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
    return normalize_cluster_state(
        monitor_state,
        mac_ok=mac_ok,
        mac_info=mac_info,
        gateway_offline=gateway_offline,
        catalog=get_catalog(),
        is_macos_client=(sys.platform == "darwin"),
    )


_HOME_GATEWAY_OFFLINE_UNTIL: float = 0.0
_LOCAL_SPLASH_SWITCH_LOCK = threading.Lock()


class GatewayLeaseConflictError(RuntimeError):
    """Raised when the control-plane gateway rejects a lease request with HTTP 409 conflict."""


def acquire_gateway_lease(
    node: str,
    profile: str,
    *,
    run_id: str = "",
    ttl_s: float = 300.0,
    timeout: float = 3.0,
    raise_on_conflict: bool = False,
) -> str | None:
    """Acquire an expiring physical profile lease on the control-plane gateway."""
    if _use_direct_local_splash():
        return None
    base = gateway_base_url()
    if not base:
        return None
    root = base[:-3] if base.endswith("/v1") else base
    try:
        key = gateway_api_key()
        body = json.dumps({"node": node, "profile": profile, "run_id": run_id, "ttl_s": float(ttl_s)}).encode("utf-8")
        req = urllib.request.Request(
            f"{root}/v1/gvs5h/lease",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return str(data.get("lease_id") or "") or None
    except urllib.error.HTTPError as e:
        if e.code == 409 and raise_on_conflict:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise GatewayLeaseConflictError(f"Lease conflict on {node}/{profile}: {detail or 'HTTP 409'}") from e
    except Exception:
        pass
    return None


def release_gateway_lease(lease_id: str | None, *, timeout: float = 2.0) -> None:
    """Release an active physical profile lease on the control-plane gateway."""
    if not lease_id or _use_direct_local_splash():
        return
    base = gateway_base_url()
    if not base:
        return
    root = base[:-3] if base.endswith("/v1") else base
    try:
        key = gateway_api_key()
        req = urllib.request.Request(
            f"{root}/v1/gvs5h/lease/{lease_id}",
            headers={"Authorization": f"Bearer {key}"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
    except Exception:
        pass


class LeaseKeeper:
    """Short-TTL gateway lease with background heartbeat renewal and guaranteed release.

    Uses a bounded 90s TTL renewed every 30s so even a SIGKILL'd worker frees the GPU promptly,
    and normal exits/cancellations/exceptions release immediately.
    """

    def __init__(
        self,
        node: str,
        profile: str,
        *,
        run_id: str = "",
        ttl_s: float = 90.0,
        renew_every_s: float = 30.0,
    ) -> None:
        self.node = node
        self.profile = profile
        self.run_id = run_id
        self.ttl_s = max(30.0, float(ttl_s))
        self.renew_every_s = max(5.0, min(float(renew_every_s), self.ttl_s / 2.0))
        self.lease_id: str | None = None
        self.acquired: bool = False
        self.lease_lost: bool = False
        self.lease_conflict: bool = False
        self._last_ok_mono: float | None = None
        self._renew_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(
        self,
        *,
        max_wait_s: float | None = None,
        retry_delay_s: float = 0.25,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> str | None:
        self.lease_conflict = False
        if max_wait_s is None:
            try:
                max_wait_s = float(os.environ.get("GVS5H_LEASE_WAIT_S", "95.0"))
            except ValueError:
                max_wait_s = 95.0
        max_wait_s = max(0.0, float(max_wait_s))
        t0 = time.monotonic()
        notified = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.lease_id = None
                self.acquired = False
                return None
            try:
                self.lease_id = acquire_gateway_lease(
                    self.node, self.profile, run_id=self.run_id, ttl_s=self.ttl_s, raise_on_conflict=True
                )
                break
            except GatewayLeaseConflictError:
                elapsed = time.monotonic() - t0
                rem = max_wait_s - elapsed
                if rem <= 0.01:
                    self.lease_id = None
                    self.acquired = False
                    self.lease_conflict = True
                    raise
                if not notified and elapsed >= 1.0 and on_progress is not None:
                    notified = True
                    try:
                        on_progress(f"[lease] waiting for {self.node}/{self.profile} ({rem:.0f}s budget remaining)")
                    except Exception:
                        pass
                step = min(max(0.05, float(retry_delay_s)), rem)
                if cancel_event is not None:
                    if cancel_event.wait(step):
                        self.lease_id = None
                        self.acquired = False
                        return None
                else:
                    time.sleep(step)
        self.acquired = bool(self.lease_id)
        self.lease_lost = False
        self._last_ok_mono = time.monotonic()
        if self.lease_id:
            def _beat() -> None:
                wait_interval = self.renew_every_s
                while not self._stop.wait(wait_interval):
                    renewed_to_release: str | None = None
                    with self._renew_lock:
                        if self._stop.is_set():
                            break
                        try:
                            renewed = acquire_gateway_lease(
                                self.node, self.profile, run_id=self.run_id, ttl_s=self.ttl_s, raise_on_conflict=True
                            )
                        except GatewayLeaseConflictError:
                            self.lease_conflict = True
                            self.lease_lost = True
                            renewed = None
                        if self.lease_lost:
                            pass
                        elif renewed:
                            # Astra #4: If the lease already expired before renewal succeeded (or gateway issued a brand-new
                            # lease ID after TTL expiry), mark lease_lost FIRST (before any blocking release HTTP call)
                            # so concurrent stop()/publish checks never race ahead of release, then release the new ID!
                            if renewed != self.lease_id or (time.monotonic() - (self._last_ok_mono or 0.0)) >= self.ttl_s:
                                self.lease_lost = True
                                if renewed != self.lease_id:
                                    renewed_to_release = renewed
                            else:
                                self._last_ok_mono = time.monotonic()
                                wait_interval = self.renew_every_s
                        else:
                            # Opus B2: A single transient heartbeat timeout must NOT discard a verified run!
                            # Keep retrying until the lease's TTL has actually expired without renewal.
                            if (time.monotonic() - (self._last_ok_mono or 0.0)) >= self.ttl_s:
                                self.lease_lost = True
                            else:
                                wait_interval = min(5.0, max(1.0, self.renew_every_s / 3.0))
                    if renewed_to_release:
                        release_gateway_lease(renewed_to_release)
                    if self.lease_lost:
                        break
            self._thread = threading.Thread(target=_beat, daemon=True)
            self._thread.start()
        return self.lease_id

    def settle_and_check(self, timeout: float = 7.0) -> tuple[bool, bool]:
        """Wait for any in-flight renewal heartbeat to settle and check TTL expiry without stopping the keeper."""
        acquired = self._renew_lock.acquire(timeout=max(0.1, float(timeout)))
        if not acquired:
            self.lease_lost = True
            return True, bool(getattr(self, "lease_conflict", False))
        try:
            if self.lease_id and not self.lease_lost:
                last_ok = getattr(self, "_last_ok_mono", None)
                if last_ok is not None and (time.monotonic() - last_ok) >= self.ttl_s:
                    self.lease_lost = True
            return bool(self.lease_lost), bool(getattr(self, "lease_conflict", False))
        finally:
            self._renew_lock.release()

    def stop(self) -> None:
        self._stop.set()
        still_alive = False
        if self._thread is not None:
            # Outlast one renewal call (3s connect + 3s read) so a slow success isn't misread as a lost lease
            self._thread.join(timeout=7.0)
            still_alive = self._thread.is_alive()
            self._thread = None
        if self.lease_id:
            # Astra #6 + Opus non-blocking: If TTL expired while sleeping between failed renewals,
            # or if an in-flight renewal exceeded the join timeout, mark the lease lost before release!
            if still_alive or (time.monotonic() - self._last_ok_mono) >= self.ttl_s:
                self.lease_lost = True
            release_gateway_lease(self.lease_id)
            self.lease_id = None

    def __enter__(self) -> "LeaseKeeper":
        self.start()
        return self

    def __exit__(self, *args: Any) -> bool:
        self.stop()
        return False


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
    cat = get_catalog()
    target = cat.profile_of(model) if cat.is_node_model(model, "m5_pro") else "1m"
    target = target or "1m"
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
            m5_default = get_catalog().default_model_for_node("m5_pro")
            return f"{local_splash_base_url()}/v1/chat/completions", skey, m5_default, True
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
    """Attach reasoning_effort and thinking-budget fields purely from catalog capabilities."""
    cat = get_catalog()
    rec = cat.get(model) or {}
    t_param = str(rec.get("thinking_budget_param") or "")
    zero_think = False
    if reasoning_effort:
        eff_raw = reasoning_effort.strip().lower()
        eff = map_effort_for_model(cat, model, eff_raw)
        if eff in ("none", "off"):
            zero_think = True
        body["reasoning_effort"] = eff
    if not zero_think and reasoning_budget_tokens is not None and int(reasoning_budget_tokens) > 0:
        rb = int(reasoning_budget_tokens)
        body["reasoning_budget_tokens"] = rb
        if t_param:
            body[t_param] = rb


_SAFE_REPEAT_CHARS = frozenset(" \t\r\n-=*#_~|.+/\\0x,:")


def detect_repetition_loop(buf: str, *, long_period: bool = False) -> tuple[int, int] | None:
    """Detect a degenerate periodic repetition at the end of `buf`.

    Returns ``(period, run_chars)`` when tripped, else ``None``.
    - Non-decorative units:
      - period 1..4: >= 16 consecutive reps and >= 48 chars (e.g. ``\\n\\n<`` x 16)
      - period 5..64: >= 10 consecutive reps and >= max(120, 10 * period) chars
    - Pure decorative/whitespace/hex units (e.g. ``---``, ``00 ``, indentation):
      require >= 600 chars so markdown dividers, indentation, and hex dumps never false-trigger.
    - `long_period` (reasoning only; answers may legitimately repeat 65+ char rows like padding/CSV):
      period 65..2000: >= 4 consecutive verbatim reps and >= 2000 chars.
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
    # Long-period paragraph/thinking loop (reasoning only): >= 4 consecutive verbatim reps AND >= 2000 chars
    if long_period and len(buf) >= 2000:
        long_tail = buf[-12000:]
        anchor = long_tail[-64:]
        if len(anchor.strip()) >= 32 and not all(ch in _SAFE_REPEAT_CHARS for ch in anchor):
            idxs: list[int] = []
            start = 0
            while True:
                pos = long_tail.find(anchor, start)
                if pos == -1:
                    break
                idxs.append(pos)
                start = pos + 1
            if len(idxs) >= 4:
                period = idxs[-1] - idxs[-2]
                if 65 <= period <= 2000:
                    unit = long_tail[-period:]
                    reps = 1
                    while len(long_tail) >= (reps + 1) * period and long_tail[-(reps + 1) * period : -reps * period] == unit:
                        reps += 1
                    if reps >= 4 and reps * period >= 2000:
                        return period, reps * period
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


# --- thinking that goes in circles in other words, judged by the decision model ---
# The question and the limits are those of the gateway's scripts/loop_guard.py, which leaves solver runs to this check.
LOOP_JUDGE_WINDOW = 6000
LOOP_JUDGE_DENSE = 0.28
LOOP_JUDGE_LONG = 50000
LOOP_JUDGE_EVERY = 25000
LOOP_JUDGE_AGAIN = 3000
LOOP_JUDGE_SURE = 0.85
LOOP_JUDGE_CIRCLES = "going in circles"
LOOP_JUDGE_TIMEOUT_S = 3.0
LOOP_JUDGE_INSTRUCTIONS = "The context is the last part of what a language model wrote while it works on a task."
LOOP_JUDGE_SCHEMA: dict[str, Any] = {
    "new_info": {
        "type": "boolean",
        "description": "Does the second half contain new facts, steps or results that the first half does not?",
    },
    "state": {
        "type": "enum",
        "description": "What is the model doing in this text?",
        "choices": [
            LOOP_JUDGE_CIRCLES,
            "making progress",
            "repeating the same text",
            "writing code, data or edits",
        ],
    },
}
GATEWAY_TRIES_AGAIN = ": the model was repeating itself"  # the comment the gateway sends before its second try
_LOOP_JUDGE_BUSY = threading.Lock()


def loop_judge_question(text: str) -> dict[str, Any]:
    """Build the POST /v1/decision payload asking whether thinking is going in circles."""
    return {
        "model": "jev-decision",
        "instructions": LOOP_JUDGE_INSTRUCTIONS,
        "schema": LOOP_JUDGE_SCHEMA,
        "contexts": [text],
    }


def loop_judge_is_stuck(reply: Any) -> bool:
    """Return True iff the decision reply reports new_info=false and state='going in circles' at >=0.85."""
    try:
        fields = reply["results"][0]["fields"]
        new_f = fields["new_info"]
        state_f = fields["state"]
        if new_f["value"] is not False or state_f["value"] != LOOP_JUDGE_CIRCLES:
            return False
        p_new = new_f["probability"]
        p_state = state_f["probability"]
        if isinstance(p_new, bool) or isinstance(p_state, bool):
            return False
        return float(min(p_new, p_state)) >= LOOP_JUDGE_SURE
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def loop_judge_enabled() -> bool:
    """Off unless `"loop_judge": true` in the presets (shared by every machine) or GVS5H_LOOP_JUDGE=1 turns it on.

    One question keeps the PS5 busy for about 1.2 s, and voice commands wait for it.
    """
    env = os.environ.get("GVS5H_LOOP_JUDGE", "").strip().lower()
    on = env in ("1", "true", "yes", "on") if env else load_config().get("loop_judge") is True
    return on and not _use_direct_local_splash()


def judge_thinking_via_gateway(text: str, *, timeout: float = LOOP_JUDGE_TIMEOUT_S) -> bool:
    """Ask the gateway's /v1/decision whether `text` goes in circles. An error or no answer in time counts as no.

    The question is never cut off when the reply moves on, because PS5LM can crash on that. One question at a time per
    process: a batch would otherwise queue dozens on the PS5, so while one is open the others count as no.
    """
    if not _LOOP_JUDGE_BUSY.acquire(blocking=False):
        return False
    try:
        req = urllib.request.Request(
            f"{gateway_base_url()}/decision",
            data=json.dumps(loop_judge_question(text)).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {gateway_api_key()}",
                "User-Agent": "gvs5h-local/0.1",
                "X-Gateway-Forwarded": "1",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200 and loop_judge_is_stuck(json.loads(resp.read()))
    except Exception:
        return False
    finally:
        _LOOP_JUDGE_BUSY.release()


class _ThinkingLoopWatch:
    """Shows the thinking of one reply to the judge now and then, in a thread next to the stream.

    The stream never waits for it. Two yeses in a row, LOOP_JUDGE_AGAIN characters apart, count as stuck. A yes that
    arrives once the answer has started or the reply has ended is ignored.
    """

    def __init__(self, judge: Callable[[str], bool] | None) -> None:
        self.judge = judge
        self.yeses = 0
        self.next_at = LOOP_JUDGE_WINDOW
        self.thought_chars = 0
        self._tail = ""
        self._answers: queue.SimpleQueue[bool] = queue.SimpleQueue()
        self._asked = False

    def stop(self) -> None:
        self.judge = None

    def feed_reasoning(self, chunk: str) -> bool:
        """Take in more thinking. Returns True once the model is stuck."""
        if self.judge is None:
            return False
        self._tail = (self._tail + chunk)[-LOOP_JUDGE_WINDOW:]
        self.thought_chars += len(chunk)
        if self._asked:
            try:
                yes = self._answers.get_nowait()
            except queue.Empty:
                return False
            self._asked = False
            self.yeses = self.yeses + 1 if yes else 0
            self.next_at = self.thought_chars + (LOOP_JUDGE_AGAIN if yes else LOOP_JUDGE_EVERY)
        elif self.thought_chars >= self.next_at:
            raw = self._tail.encode("utf-8", errors="replace")
            dense = len(zlib.compress(raw)) < LOOP_JUDGE_DENSE * len(raw)
            if self.yeses or self.thought_chars >= LOOP_JUDGE_LONG or dense:
                self._asked = True
                threading.Thread(target=self._ask, args=(self.judge, self._tail), daemon=True).start()
            else:
                self.next_at = self.thought_chars + LOOP_JUDGE_WINDOW // 3
        return self.yeses >= 2

    def _ask(self, judge: Callable[[str], bool], text: str) -> None:
        try:
            yes = bool(judge(text))
        except Exception:
            yes = False
        self._answers.put(yes)


def _make_thinking_watch(
    loop_judge: Callable[[str], bool] | bool | None,
    *,
    is_direct: bool,
    loop_retried: bool,
) -> _ThinkingLoopWatch:
    """The watch for one attempt. A second try is never judged, so a wrong yes costs one more try at most."""
    if callable(loop_judge) and not loop_retried:
        return _ThinkingLoopWatch(loop_judge)
    if loop_judge is False or loop_retried or is_direct or not (loop_judge or loop_judge_enabled()):
        return _ThinkingLoopWatch(None)
    return _ThinkingLoopWatch(judge_thinking_via_gateway)


def _apply_model_sampling_defaults(
    body: dict[str, Any],
    model: str,
    *,
    temperature: float,
    top_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
) -> None:
    """Apply catalog-declared sampling defaults and refused parameter stripping."""
    cat = get_catalog()
    sdef = cat.sampling_defaults_of(model)
    eff_temp = float(temperature)
    min_temp = sdef.get("min_temp")
    if min_temp is not None and 0.0 < eff_temp <= 0.35:
        eff_temp = max(eff_temp, float(min_temp))
    if top_p is None and sdef.get("top_p") is not None:
        top_p = float(sdef["top_p"])
    if presence_penalty is None and sdef.get("presence_penalty") is not None:
        presence_penalty = float(sdef["presence_penalty"])
    body["temperature"] = eff_temp
    if top_p is not None:
        body["top_p"] = float(top_p)
    if cat.supports_penalties(model):
        if presence_penalty is not None:
            body["presence_penalty"] = float(presence_penalty)
        if repetition_penalty is not None:
            body["repetition_penalty"] = float(repetition_penalty)
    for refused in cat.refused_params_of(model):
        body.pop(refused, None)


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
    run_id: str | None = None,
    no_substitute: bool = False,
    cancel_event: threading.Event | None = None,
    chunk_timeout: int = 300,
    wall_timeout: int = 1800,
    attempts: int = 3,
    meta: dict[str, Any] | None = None,
    loop_judge: Callable[[str], bool] | bool | None = None,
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
    loop_retried = False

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
        if run_id and "X-GVS5H-Run-Id" not in req_headers:
            req_headers["X-GVS5H-Run-Id"] = str(run_id)
        if no_substitute and "X-GVS5H-No-Substitute" not in req_headers:
            req_headers["X-GVS5H-No-Substitute"] = "1"
        body: dict[str, Any] = {
            "model": req_model,
            "messages": req_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": cur_max,
        }
        _apply_model_sampling_defaults(
            body,
            req_model if is_direct else model,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )
        _apply_reasoning_params(body, req_model if is_direct else model, reasoning_effort, reasoning_budget_tokens)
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
        watch = _make_thinking_watch(
            loop_judge,
            is_direct=is_direct,
            loop_retried=loop_retried,
        )

        served_model_hdr = ""
        served_profile_hdr = ""
        try:
            resp = _open_cancellable(req, chunk_timeout, cancel_event)
            cancel_done = _attach_cancel_closer(resp, cancel_event)
            if resp is not None and getattr(resp, "headers", None) is not None:
                served_model_hdr = str(resp.headers.get("X-GVS5H-Served-Model") or "").strip()
                served_profile_hdr = str(resp.headers.get("X-GVS5H-Served-Profile") or "").strip()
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
                if not line:
                    continue
                if line.startswith(":"):
                    if line.startswith(GATEWAY_TRIES_AGAIN):
                        reasoning_tail = ""
                        watch.stop()
                    continue
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    watch.stop()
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
                        watch.stop()
                    delta = ch.get("delta") or {}
                    dc = delta.get("content")
                    dr = delta.get("reasoning_content")
                    if dr is None:
                        dr = delta.get("reasoning")
                    if dc or delta.get("tool_calls"):
                        watch.stop()
                    if dc:
                        if t_first is None:
                            t_first = time.monotonic()
                        content_parts.append(dc)
                        content_tail = (content_tail + dc)[-12000:]
                        hit = detect_repetition_loop(content_tail)
                        if hit is not None:
                            loop_hit = ("content", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                    if dr:
                        if t_first is None:
                            t_first = time.monotonic()
                        reasoning_parts.append(dr)
                        reasoning_tail = (reasoning_tail + dr)[-12000:]
                        hit = detect_repetition_loop(reasoning_tail, long_period=True)
                        if hit is not None:
                            loop_hit = ("reasoning", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                        if watch.feed_reasoning(dr):
                            loop_hit = ("reasoning_judge", 0, watch.thought_chars)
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
            if e.code >= 500:
                try:
                    get_telemetry_store().record_upstream_error(model)
                except Exception:
                    pass
            if e.code in (400, 401, 402, 403, 404, 409):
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
                and not check_gateway_health(timeout=2).get("healthy")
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
            watch.stop()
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
            elif lperiod > 0:
                reasoning = trim_repetition_tail(reasoning, lperiod)
            if meta is not None:
                meta["loop_detected"] = True
                if lkind == "reasoning_judge":
                    meta["loop_detail"] = f"reasoning_judge circles=2x thought={lchars}c"
                    why_tag = "repetition_loop:reasoning_judge"
                else:
                    meta["loop_detail"] = f"{lkind} period={lperiod} run={lchars}c"
                    why_tag = f"repetition_loop:{lkind}:p{lperiod}"
                meta.setdefault("discarded", []).append({
                    "attempt": attempt + 1,
                    "why": why_tag,
                })
            if attempt + 1 < attempts_limit and not content.strip():
                presence_penalty = max(float(presence_penalty or 0.0), 0.5)
                temperature = max(float(temperature), 0.9)
                loop_retried = True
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

        actual_served = served_model_hdr or (req_model if is_direct else model)
        cat_now = get_catalog()
        req_canon = cat_now.resolve_id(model) or model
        srv_canon = cat_now.resolve_id(actual_served) or actual_served
        served_mismatch = bool(actual_served and srv_canon != req_canon)
        if meta is not None:
            meta.update({
                "finish_reason": finish_reason,
                "completion_tokens": ctok,
                "prompt_tokens": ptok,
                "reasoning_chars": len(reasoning),
                "model": actual_served,
                "requested_model": model,
                "served_model": actual_served,
                "served_profile": served_profile_hdr or cat_now.profile_of(actual_served),
                "served_model_mismatch": served_mismatch,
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
        try:
            get_telemetry_store().record_upstream_error(model)
        except Exception:
            pass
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
    run_id: str | None = None,
    no_substitute: bool = False,
    on_content_delta: Callable[[str], None] | None = None,
    on_reasoning_delta: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    chunk_timeout: int = 300,
    wall_timeout: int = 1800,
    attempts: int = 2,
    loop_judge: Callable[[str], bool] | bool | None = None,
) -> dict[str, Any]:
    """SSE streaming call to the home gateway supporting OpenAI tools, reasoning_content, and live callbacks."""
    cur_max = safe_max_tokens(model, messages, role_cap=max_tokens, tools=tools)

    attempts_limit = max(1, min(3, int(attempts)))
    last_err: Exception | None = None
    loop_retried = False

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
        if run_id and "X-GVS5H-Run-Id" not in req_headers:
            req_headers["X-GVS5H-Run-Id"] = str(run_id)
        if no_substitute and "X-GVS5H-No-Substitute" not in req_headers:
            req_headers["X-GVS5H-No-Substitute"] = "1"

        body: dict[str, Any] = {
            "model": req_model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": cur_max,
        }
        _apply_model_sampling_defaults(
            body,
            req_model if is_direct else model,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice if tool_choice is not None else "auto"
        _apply_reasoning_params(body, req_model if is_direct else model, reasoning_effort, reasoning_budget_tokens)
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
        watch_s = _make_thinking_watch(
            loop_judge,
            is_direct=is_direct,
            loop_retried=loop_retried,
        )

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

        served_model_hdr_s = ""
        served_profile_hdr_s = ""
        try:
            resp = _open_cancellable(req, chunk_timeout, cancel_event)
            cancel_done_s = _attach_cancel_closer(resp, cancel_event)
            if resp is not None and getattr(resp, "headers", None) is not None:
                served_model_hdr_s = str(resp.headers.get("X-GVS5H-Served-Model") or "").strip()
                served_profile_hdr_s = str(resp.headers.get("X-GVS5H-Served-Profile") or "").strip()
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
                    if not line:
                        continue
                    if line.startswith(":"):
                        if line.startswith(GATEWAY_TRIES_AGAIN):
                            reasoning_tail = ""
                            watch_s.stop()
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        watch_s.stop()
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
                        watch_s.stop()
                    delta = ch.get("delta") or ch.get("message") or {}
                    dc = delta.get("content")
                    dr = delta.get("reasoning_content")
                    if dr is None:
                        dr = delta.get("reasoning")
                    if dc or bool(delta.get("tool_calls")):
                        watch_s.stop()
                    if dr:
                        if t_first is None:
                            t_first = time.monotonic()
                        reasoning_parts.append(dr)
                        reasoning_tail = (reasoning_tail + dr)[-12000:]
                        hit = detect_repetition_loop(reasoning_tail, long_period=True)
                        if hit is not None:
                            loop_hit = ("reasoning", hit[0], hit[1])
                            finish_reason = "repetition_loop"
                            break
                        if watch_s.feed_reasoning(dr):
                            loop_hit = ("reasoning_judge", 0, watch_s.thought_chars)
                            finish_reason = "repetition_loop"
                            break
                        if on_reasoning_delta is not None:
                            emitted_any = True
                            on_reasoning_delta(dr)
                    if dc:
                        if t_first is None:
                            t_first = time.monotonic()
                        content_parts.append(dc)
                        content_tail = (content_tail + dc)[-12000:]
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
            if e.code >= 500:
                try:
                    get_telemetry_store().record_upstream_error(model)
                except Exception:
                    pass
            if emitted_any or e.code in (400, 401, 402, 403, 404, 409) or attempt + 1 >= attempts_limit:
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
                    and not check_gateway_health(timeout=2).get("healthy")
                ):
                    global _HOME_GATEWAY_OFFLINE_UNTIL
                    _HOME_GATEWAY_OFFLINE_UNTIL = time.monotonic() + 15.0
                    continue
                if emitted_any or attempt + 1 >= attempts_limit:
                    try:
                        get_telemetry_store().record_upstream_error(model)
                    except Exception:
                        pass
                    raise
                if _sleep_cancellable(2.0 * (attempt + 1), cancel_event):
                    cancelled = True
                    break
                continue
        finally:
            watch_s.stop()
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
            if lkind == "reasoning_judge":
                loop_detail = f"reasoning_judge circles=2x thought={lchars}c"
            else:
                loop_detail = f"{lkind} period={lperiod} run={lchars}c"
            if lkind == "content":
                final_content = trim_repetition_tail(final_content, lperiod)
            elif lperiod > 0:
                final_reasoning = trim_repetition_tail(final_reasoning, lperiod)
            if (
                lkind == "reasoning_judge"
                and not emitted_any
                and not final_content.strip()
                and not assembled_calls
                and not loop_retried
                and attempt + 1 < attempts_limit
            ):
                presence_penalty = max(float(presence_penalty or 0.0), 0.5)
                temperature = max(float(temperature), 0.9)
                loop_retried = True
                continue

        actual_served_s = served_model_hdr_s or (req_model if is_direct else model)
        cat_s = get_catalog()
        req_c_s = cat_s.resolve_id(model) or model
        srv_c_s = cat_s.resolve_id(actual_served_s) or actual_served_s
        ctok_s = int(usage.get("completion_tokens") or 0)
        dec_dur_s = max(0.0, elapsed_s - ttft_s)
        dec_tps_s = None
        if ctok_s > 0 and dec_dur_s > 0.05:
            dec_tps_s = round(ctok_s / dec_dur_s, 2)
        elif ctok_s > 0 and elapsed_s > 0.05:
            dec_tps_s = round(ctok_s / elapsed_s, 2)
        return {
            "content": final_content,
            "reasoning": final_reasoning,
            "tool_calls": assembled_calls,
            "finish_reason": "cancelled" if cancelled else finish_reason,
            "cancelled": cancelled,
            "loop_detected": loop_detected,
            "loop_detail": loop_detail,
            "usage": usage,
            "model": actual_served_s,
            "requested_model": model,
            "served_model": actual_served_s,
            "served_profile": served_profile_hdr_s or cat_s.profile_of(actual_served_s),
            "served_model_mismatch": bool(actual_served_s and srv_c_s != req_c_s),
            "elapsed_s": round(elapsed_s, 3),
            "ttft_s": round(ttft_s, 3),
            "decode_tps": dec_tps_s,
        }

    raise RuntimeError(f"gateway_chat_stream({model}) failed: {last_err}")


def gateway_decision(
    instructions: str,
    contexts: list[str],
    schema: dict[str, Any],
    *,
    model: str = "jev-decision",
    timeout: int = 5,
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
        "X-Gateway-Forwarded": "1",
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
