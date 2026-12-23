"""Unit test bootstrap: isolate filesystem state and block live cluster HTTP calls."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import urllib.error
import urllib.request

_INSTALLED = False


def install() -> None:
    global _INSTALLED
    if _INSTALLED or os.environ.get("GVS5H_ALLOW_LIVE_TEST_NET") == "1":
        return
    _INSTALLED = True
    state_root = tempfile.mkdtemp(prefix="gvs5h-ut-state-")
    atexit.register(shutil.rmtree, state_root, True)
    os.environ.setdefault("GVS5H_PRESETS_URL", "off")
    os.environ.setdefault("GVS5H_STATE_DIR", os.path.join(state_root, "runs"))
    os.environ.setdefault("GVS5H_ACP_STATE_DIR", os.path.join(state_root, "acp_sessions"))
    os.environ.setdefault("GVS5H_TELEMETRY_DB", os.path.join(state_root, "telemetry.db"))
    os.environ.setdefault("GVS5H_GATEWAY_KEY", "unit-test-dummy-key")
    os.environ.setdefault("GVS5H_LEASE_WAIT_S", "0.15")

    def _blocked_urlopen(url, *args, **kwargs):  # pragma: no cover - defensive test guard
        target = url.full_url if hasattr(url, "full_url") else str(url)
        raise urllib.error.URLError(f"live network blocked in unit tests: {target}")

    urllib.request.urlopen = _blocked_urlopen


install()
