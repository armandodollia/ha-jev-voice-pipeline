"""A gateway that found its own models: what it serves, and a real HTTP server that behaves like it.

The shapes are those of gvs5h_router.presets.build_presets and build_catalog.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

LEAD, FAST = "coder-80b@studio", "small-9b@laptop"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def _model(mid: str, node: str, ctx: int, tier: int, slots: int) -> dict[str, Any]:
    return {
        "kind": "external", "node": node, "engine": "llama.cpp", "resource_group": f"{node}:llama.cpp",
        "backend_model": mid.split("@")[0], "profile": mid, "family": mid.split("-")[0], "tier": f"tier{tier}",
        "rank": tier * 10, "ctx": ctx, "ctx_reported": True, "hard_max_tokens": ctx // 2, "slots": slots,
        "modalities": ["text"], "supports_tools": True, "auto_selectable": True, "allow_auto_reuse": True,
        "loaded": True, "roles": ["chat"], "aliases": [mid.split("@")[0]], "name": mid,
    }


def _node(name: str) -> dict[str, Any]:
    return {"label": name, "online": True, "os": "linux", "ram_gib": 64}


def served_config() -> dict[str, Any]:
    base = {"model": LEAD, "gate_model": None, "cutoff_model": FAST, "uses_m5": False, "parallel_workers": 1,
            "max_parallel": 1, "max_tokens": 16384, "max_context_chars": 39321}
    return {
        "generated_by": "gvs5h-router",
        "default_preset": "auto",
        "model_ctx": {LEAD: 32768, FAST: 65536},
        "model_hard_max_tokens": {LEAD: 16384, FAST: 32768},
        "presets": {
            "solo": {**base, "engine": "single_retry", "wrk_effort": "high", "desc": "One model with retries"},
            "batch": {**base, "engine": "cascade_pool", "pool_models": [LEAD, FAST], "max_parallel": 2,
                      "fast_effort": "medium", "wrk_effort": "medium", "mgr_effort": "medium",
                      "heavy_single_first": True, "use_json_mgr": False, "desc": "Many small tasks at once"},
            "team": {**base, "engine": "multiagent", "mgr_effort": "high", "wrk_effort": "high",
                     "use_json_mgr": False, "manager_decides_done": True, "multi_max_iters": 2,
                     "test_board_pool": [FAST], "test_board_effort": "medium", "test_board_max_tokens": 12288,
                     "test_board_decision_model": None, "desc": "One leads, the other writes tests"},
        },
        "auto_presets": {"task": "solo", "batch": "batch"},
        "catalog": {
            "catalog_version": 2,
            "nodes": {"studio": _node("studio"), "laptop": _node("laptop")},
            "tier_ranks": {f"tier{i}": i for i in range(1, 6)},
            "models": {LEAD: _model(LEAD, "studio", 32768, 5, 1), FAST: _model(FAST, "laptop", 65536, 2, 1)},
        },
    }


def renamed(config: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """The same machines under other names."""
    text = json.dumps(config)
    for old, new in names.items():
        text = text.replace(old, new)
    return json.loads(text)


def empty_config() -> dict[str, Any]:
    """What the same gateway serves while no machine has a model running."""
    return {"generated_by": "gvs5h-router", "default_preset": "auto", "model_ctx": {}, "model_hard_max_tokens": {},
            "presets": {}, "catalog": {"catalog_version": 2, "nodes": {}, "tier_ranks": {}, "models": {}}}


class ServedGateway:
    """Answers every chat with a file that never passes the check, and keeps what it was asked for."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.answers: int | None = None  # after so many requests the connection breaks, as when the gateway is down
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []  # what the chat model asks for, once
        self.requests: list[dict[str, Any]] = []
        self.models: list[str] = []
        self.paths: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: Any, content_type: str = "application/json") -> None:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def parse_request(self) -> bool:
                down = outer.answers is not None and len(outer.paths) >= outer.answers
                self.close_connection = self.close_connection or down
                return not down and super().parse_request()

            def do_GET(self) -> None:
                outer.paths.append(self.path)
                if self.path == "/v1/gvs5h/presets":
                    self._send(200, outer.config)
                elif self.path == "/health":
                    self._send(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    self._send(200, {"data": [{"id": m} for m in outer.config["catalog"]["models"]]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                outer.paths.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path != "/v1/chat/completions":
                    self._send(404, {"error": {"message": "not found"}})
                    return
                outer.models.append(body["model"])
                outer.requests.append(body)
                message: dict[str, Any] = {"role": "assistant", "content": "FILE: out.py\n```python\nx = 1\n```\n"}
                if outer.tool_calls and any(t["function"]["name"] == "gvs5h_solve" for t in body.get("tools") or []):
                    message = {"role": "assistant", "tool_calls": [
                        {"index": i, "id": f"call_{i}", "type": "function",
                         "function": {"name": name, "arguments": json.dumps(args)}}
                        for i, (name, args) in enumerate(outer.tool_calls)]}
                    outer.tool_calls = []
                head = {"id": "c1", "model": body["model"], "created": 1}
                usage = {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
                if not body.get("stream"):
                    self._send(200, {**head, "object": "chat.completion", "usage": usage, "choices": [
                        {"index": 0, "finish_reason": "stop", "message": message}]})
                    return
                chunks = [{**head, "choices": [{"index": 0, "delta": message}]},
                          {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                          {**head, "choices": [], "usage": usage}]
                raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                self._send(200, raw.encode(), "text/event-stream")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


# Runs in its own process, so nothing is mocked but the network guard: any address other than the gateway is
# written down and refused.
_RUNNER = """
import json, os, sys, urllib.error, urllib.request
base, log = os.environ["SERVED_BASE"], os.environ["SERVED_ELSEWHERE"]
real = urllib.request.urlopen
def only_the_gateway(req, *a, **k):
    url = req.full_url if hasattr(req, "full_url") else str(req)
    if not url.startswith(base):
        with open(log, "a") as f:
            f.write(url + "\\n")
        raise urllib.error.URLError("not the gateway: " + url)
    return real(req, *a, **k)
urllib.request.urlopen = only_the_gateway
"""


def run_against(gateway: ServedGateway, code: str, *, home: str | None = None, timeout: int = 120):
    """Run solver code in a fresh process and home. Returns (process, addresses it tried besides the gateway)."""
    with tempfile.TemporaryDirectory(prefix="gvs5h-served-") as tmp:
        home = home or tmp
        elsewhere = Path(tmp) / "elsewhere"
        elsewhere.touch()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GVS5H_", "ESCALATION_", "SPLASH_"))}
        env.update(HOME=home, PYTHONPATH=str(PACKAGE_ROOT), PYTHONDONTWRITEBYTECODE="1",
                   GVS5H_GATEWAY_BASE=f"{gateway.base}/v1", GVS5H_GATEWAY_KEY="k", SPLASH_API_KEY="local",
                   GVS5H_STATE_DIR=f"{tmp}/runs", GVS5H_ACP_STATE_DIR=f"{tmp}/acp",
                   GVS5H_TELEMETRY_DB=f"{tmp}/telemetry.db", GVS5H_PRESETS_CACHE=f"{home}/presets-cache.json",
                   SERVED_BASE=gateway.base, SERVED_ELSEWHERE=str(elsewhere))
        proc = subprocess.run([sys.executable, "-c", _RUNNER + code], env=env, cwd=home, text=True,
                              capture_output=True, timeout=timeout)
        return proc, sorted(set(elsewhere.read_text().split()))
