#!/usr/bin/env python3
"""Lightweight authenticated profile switcher for Splash M5 Pro (port 8096)."""
from __future__ import annotations

import hmac
import http.server
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

KEY_PATH = Path.home() / ".config" / "splash" / "api.key"
PROFILE_PATH = Path.home() / ".config" / "splash" / "profile"
SWITCH_SCRIPT = Path.home() / ".local" / "bin" / "switch-splash-m5.sh"
SPLASH_BASE = "http://127.0.0.1:8095"
BIND_HOST = os.environ.get("SPLASH_CONTROL_HOST", "0.0.0.0")
BIND_PORT = int(os.environ.get("SPLASH_CONTROL_PORT", "8096"))
SWITCH_LOCK = threading.Lock()


def _load_key() -> str:
    return KEY_PATH.read_text(encoding="utf-8").strip()


def _check_auth(header_val: str | None) -> bool:
    if not header_val or not header_val.startswith("Bearer "):
        return False
    token = header_val[7:].strip()
    try:
        expected = _load_key()
    except OSError:
        return False
    return bool(expected) and hmac.compare_digest(token, expected)


def _probe_splash() -> dict:
    key = _load_key()
    req = urllib.request.Request(
        f"{SPLASH_BASE}/status",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=3.0) as r:
        data = json.loads(r.read())
    budget = (data.get("memory_plan") or {}).get("budget") or {}
    caps = data.get("capabilities") or {}
    slots_total = int(
        budget.get("concurrent_requests")
        or data.get("max_concurrent_requests")
        or data.get("slots_total")
        or 0
    )
    max_ctx = int(
        data.get("maximum_context_tokens")
        or caps.get("max_context_tokens")
        or data.get("max_context")
        or 0
    )
    active = data.get("active_requests")
    slots_active = len(active) if isinstance(active, list) else int(data.get("slots_active") or 0)
    if slots_total == 1:
        profile = "1m"
    elif slots_total > 0:
        profile = "512x2"
    else:
        profile = PROFILE_PATH.read_text(encoding="utf-8").strip() if PROFILE_PATH.exists() else "1m"
    return {
        "ok": True,
        "profile": profile,
        "slots_total": slots_total,
        "slots_active": slots_active,
        "max_context": max_ctx,
    }


def _user_idle_s() -> float | None:
    """Seconds since the keyboard, mouse or trackpad was last touched. The gateway lets friends in only when idle."""
    try:
        out = subprocess.run(["/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "4"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r'"HIDIdleTime" = (\d+)', out)
    return round(int(found.group(1)) / 1e9, 1) if found else None


class ControlHandler(http.server.BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"ok": True})
            return
        if not _check_auth(self.headers.get("Authorization")):
            self._send(401, {"ok": False, "error": "unauthorized"})
            return
        if self.path == "/profile":
            try:
                self._send(200, {**_probe_splash(), "user_idle_s": _user_idle_s()})
            except Exception as exc:
                self._send(503, {"ok": False, "error": str(exc)})
            return
        self._send(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        if not _check_auth(self.headers.get("Authorization")):
            self._send(401, {"ok": False, "error": "unauthorized"})
            return
        if self.path != "/switch":
            self._send(404, {"ok": False, "error": "not_found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(length, 4096)) if length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception:
            self._send(400, {"ok": False, "error": "invalid_json"})
            return
        target = str(data.get("profile") or "").strip().lower()
        if target in ("full", "max", "1x"):
            target = "1m"
        elif target in ("2x512k", "512k", "256k", "swarm", "64k", "micro"):
            target = "512x2"
        if target not in ("512x2", "1m"):
            self._send(400, {"ok": False, "error": "invalid_profile", "allowed": ["512x2", "1m"]})
            return

        t0 = time.monotonic()
        with SWITCH_LOCK:
            try:
                proc = subprocess.run(
                    [str(SWITCH_SCRIPT), target],
                    capture_output=True,
                    text=True,
                    timeout=80,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                self._send(504, {"ok": False, "error": "switch_timeout"})
                return
            if proc.returncode != 0:
                self._send(
                    500,
                    {
                        "ok": False,
                        "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip(),
                    },
                )
                return
            try:
                info = _probe_splash()
            except Exception as exc:
                info = {"ok": True, "profile": target, "probe_error": str(exc)}
            info["elapsed_s"] = round(time.monotonic() - t0, 2)
            self._send(200, info)

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    srv = http.server.ThreadingHTTPServer((BIND_HOST, BIND_PORT), ControlHandler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
