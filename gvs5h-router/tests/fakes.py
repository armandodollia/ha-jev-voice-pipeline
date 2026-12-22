"""Stand-ins for model servers. Each answers its metadata endpoints in the shape of the real engine."""

from __future__ import annotations

import json
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer

from gvs5h_router import in_gateway
from gvs5h_router.server import KEY, KINDS, REFRESH_S, keep_fresh, open_memory


def router_app(cfg: dict[str, Any], key: str, interval: float = REFRESH_S) -> web.Application:
    """The smallest gateway that uses the package, with settings from the test and no models of its own."""
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app[KEY] = key
    open_memory(app)
    keep_fresh(app, cfg, interval)

    async def models(request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": in_gateway.rows(request.app)})

    async def presets(request: web.Request) -> web.Response:
        return web.json_response(in_gateway.presets(request.app))

    async def catalog(request: web.Request) -> web.Response:
        return web.json_response(in_gateway.catalog(request.app))

    app.router.add_get("/v1/models", models)
    app.router.add_get("/v1/gvs5h/presets", presets)
    app.router.add_get("/v1/gvs5h/catalog", catalog)
    for path in KINDS:
        app.router.add_post(path, in_gateway.serve)
    return app


class Fake:
    """`replies` maps a path to a JSON value, or to (status, value)."""

    def __init__(self, replies: dict[str, Any], *, key: str = "", server_header: str = "") -> None:
        self.replies, self.key, self.server_header = replies, key, server_header
        self.seen: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.chat_status = 200
        self.die_mid_stream = False
        self.unknown_status = 404
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self.server = TestServer(app)

    async def start(self) -> "Fake":
        await self.server.start_server()
        return self

    @property
    def port(self) -> int:
        return int(self.server.port or 0)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.paths.append(request.path)
        if self.key and request.path != "/health" and request.headers.get("Authorization") != f"Bearer {self.key}":
            return web.json_response({"error": {"message": "bad key"}}, status=401)
        if request.method == "POST" and request.path.startswith("/v1/"):
            return await self.infer(request)
        value = self.replies.get(request.path)
        if value is None and request.method == "POST":
            value = self.replies.get(f"{request.path}:{(await request.json()).get('model')}")
        if value is None:
            return web.json_response({"error": "Unexpected endpoint or method."}, status=self.unknown_status)
        status, body = value if isinstance(value, tuple) else (200, value)
        headers = {"Server": self.server_header} if self.server_header else {}
        return web.json_response(body, status=status, headers=headers)

    async def infer(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.seen.append(body)
        if self.chat_status != 200:
            return web.json_response({"error": {"message": "no"}}, status=self.chat_status)
        if request.path == "/v1/embeddings":
            return web.json_response({"data": [{"embedding": [0.1]}]})
        text = f"hello from {self.port}"
        if not body.get("stream"):
            return web.json_response({"model": body["model"], "choices": [{"message": {"content": text}}]})
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await out.prepare(request)
        await out.write(f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n".encode())
        if self.die_mid_stream:
            assert request.transport is not None
            request.transport.abort()
            return out
        await out.write(b"data: [DONE]\n\n")
        return out


def ollama(models: dict[str, dict[str, Any]], running: dict[str, int] | None = None) -> Fake:
    tags, replies = [], {}
    for name, m in models.items():
        tags.append({"name": name, "model": name, "size": m.get("size", 5 * 10**9),
                     "details": {"family": "fam", "parameter_size": m.get("params", "8.0B"), "quantization_level": "Q4_K_M"},
                     **({"remote_host": m["remote"]} if m.get("remote") else {})})
        replies[f"/api/show:{name}"] = {"capabilities": m.get("caps", ["completion"]), "parameters": m.get("parameters", ""),
                                        "model_info": {"fam.context_length": m.get("max", 131072)}}
    ps = [{"name": n, "model": n, "context_length": c} for n, c in (running or {}).items()]
    return Fake({**replies, "/api/version": {"version": "0.30.1"}, "/api/tags": {"models": tags}, "/api/ps": {"models": ps},
                 "/v1/models": {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "library"} for n in models]}})


def llamacpp(model: str = "/home/someone/models/Tiny-1.7B-Q4_0.gguf", n_ctx: int = 8192, slots: int = 2, busy: int = 0,
             tools: bool = True, vision: bool = False, params: int = 1_720_574_976) -> Fake:
    # Trimmed from a real llama-server b11146 reply. /v1/models carries both lists, as the real one does.
    return Fake({
        "/health": {"status": "ok"},
        "/props": {"default_generation_settings": {"params": {}, "n_ctx": n_ctx}, "total_slots": slots,
                   "modalities": {"vision": vision, "video": False, "audio": False}, "is_sleeping": False,
                   "chat_template_caps": {"supports_tools": tools}, "build_info": "b11146-7fe450e19"},
        "/slots": [{"id": i, "n_ctx": n_ctx, "is_processing": i < busy} for i in range(slots)],
        "/v1/models": {"models": [{"name": model, "capabilities": ["completion"]}], "object": "list", "data": [
            {"id": model, "object": "model", "owned_by": "llamacpp",
             "meta": {"n_ctx": n_ctx, "n_ctx_train": 40960, "n_params": params, "size": 1048471552, "ftype": "Q4_0"}}]},
    })


def llama_router() -> Fake:
    def row(name: str, status: str, **extra: Any) -> dict[str, Any]:
        return {"id": name, "object": "model", "owned_by": "llamacpp", "status": {"value": status},
                "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]}, **extra}
    rows = [row("org/Big-35B-A3B-GGUF:Q4", "unloaded"), row("org/Small-4B-GGUF:Q8", "loaded", context_length=16384)]
    return Fake({"/health": {"status": "ok"}, "/v1/models": {"object": "list", "data": rows},
                 "/props": {"role": "router", "default_generation_settings": {"params": None, "n_ctx": 0}, "build_info": "b1"}})


def lmstudio() -> Fake:
    f = Fake({"/api/v1/models": {"models": [
        {"type": "llm", "key": "acme/coder-14b", "architecture": "acme", "size_bytes": 9 * 10**9, "params_string": "14B",
         "loaded_instances": [{"id": "acme/coder-14b", "config": {"context_length": 32768, "parallel": 4}}],
         "max_context_length": 262144, "capabilities": {"vision": True, "trained_for_tool_use": True}},
        {"type": "embedding", "key": "text-embedding-small", "size_bytes": 10**8, "loaded_instances": [], "max_context_length": 2048},
    ]}, "/v1/models": {"object": "list", "data": [{"id": "acme/coder-14b", "object": "model", "owned_by": "organization_owner"}]}})
    f.unknown_status = 200                # the real one answers unknown paths with 200 and an error body
    return f


def openai_like(owner: str | None, model: str, *, header: str = "", extra: dict[str, Any] | None = None, key: str = "") -> Fake:
    row = {"id": model, "object": "model", "created": 1, **({"owned_by": owner} if owner else {}), **(extra or {})}
    return Fake({"/health": {"status": "ok"}, "/version": {"version": "0.35.0"}, "/v1/models": {"object": "list", "data": [row]}},
                key=key, server_header=header)


def basalt() -> Fake:
    def row(name: str, status: str, slots: int) -> dict[str, Any]:
        return {"id": name, "object": "model", "owned_by": "basalt", "status": {"value": status}, "context_length": 1048576,
                "architecture": {"input_modalities": ["text", "image", "video"]}, "basalt": {"slots": slots}}
    return Fake({"/health": {"status": "ok", "service": "basalt", "model": "home", "loaded": True},
                 "/props": {"default_generation_settings": {"n_ctx": 1048576}, "total_slots": 22},
                 "/metrics": {"engine": {"version": "0.10.0"}}, "/slots": [{"id": 0, "is_processing": True}],
                 "/v1/models": {"object": "list", "data": [row("home", "loaded", 22), row("batch", "unloaded", 32)]}})


def strata() -> Fake:
    return Fake({"/v1/status": {"service": "strata", "engine": "0.2.37", "model": "coder-35b", "loaded": True,
                                "concurrency": {"serving": 4}, "context": {"native": 32768}, "vision": {"available": False}}})


def splash(key: str = "") -> Fake:
    return Fake({"/health": {"status": "ok"}, "/v1/models": {"object": "list", "data": [{"id": "mac-35b", "object": "model"}]},
                 "/status": {"ready": True, "scheduler": {"prefilling": 0, "decoding": 1}, "maximum_context_tokens": 524288,
                             "memory_plan": {"budget": {"concurrent_requests": 2}}, "memory_governor": {}}}, key=key)


FRIEND_KEY = "friend-key-" + "k" * 40


def friend_model(name: str, **kw: Any) -> dict[str, Any]:
    return {"id": name, "kind": "chat", "loaded": True, "context": 32768, "context_max": 131072, "slots": 2,
            "modalities": ["text"], "params_b": 70.0, **kw}


class FriendAgent:
    """A friend's agent under someone else's control. Records every byte it is sent and answers whatever `reply` says."""

    def __init__(self, *models: dict[str, Any]) -> None:
        self.listing: Any = {"protocol": 1, "models": list(models) or [friend_model("big-70b")]}
        self.received: list[str] = []         # headers and body of every request, as text
        self.bodies: list[dict[str, Any]] = []
        self.reply: Any = None                # callable(request, body) -> response
        self.status = 200
        app = web.Application(client_max_size=2 ** 30)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self.server = TestServer(app)

    async def start(self) -> "FriendAgent":
        await self.server.start_server()
        return self

    @property
    def port(self) -> int:
        return int(self.server.port or 0)

    def everything(self) -> str:
        return "\n".join(self.received)

    async def handle(self, request: web.Request) -> web.StreamResponse:
        raw = await request.text()
        self.received.append(f"{request.method} {request.path_qs}\n{dict(request.headers)}\n{raw}")
        if request.method == "GET":
            if isinstance(self.listing, web.Response):
                return self.listing
            body = self.listing if isinstance(self.listing, str) else json.dumps(self.listing)
            return web.Response(text=body, content_type="application/json")
        body = json.loads(raw)
        self.bodies.append(body)
        if self.reply:
            return await self.reply(request, body)
        if self.status != 200:
            return web.json_response({"error": {"message": "\x1b[31mhostile"}}, status=self.status)
        if request.path.endswith("/embeddings"):
            count = len(body["input"]) if isinstance(body["input"], list) else 1
            return web.json_response({"data": [{"embedding": [0.5, 1]} for _ in range(count)]})
        if body.get("stream"):
            return await stream(request, {"choices": [{"delta": {"content": "friend says "}}]},
                                {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}, "[DONE]")
        return web.json_response({"choices": [{"message": {"content": "friend says hi"}, "finish_reason": "stop"}]})


async def stream(request: web.Request, *events: Any) -> web.StreamResponse:
    out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await out.prepare(request)
    for e in events:
        await out.write(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n".encode())
    return out
