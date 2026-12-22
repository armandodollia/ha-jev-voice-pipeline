"""HTTP side: the router (one endpoint for all machines) and the agent (one machine's engines)."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from contextlib import suppress
from typing import Any

import aiohttp
from aiohttp import web

from . import __version__, discovery, engines
from .config import ConfigError
from .presets import build_catalog, build_presets
from .registry import Endpoint, Registry
from .selection import AUTO, AUTO_FAST, MARGIN, NoModel, need_of, rank, spread

log = logging.getLogger("gvs5h_router")

REFRESH_S = 30.0
MAX_ATTEMPTS = 3
COOL_DOWN_S = 60.0
MAX_BODY = 128 * 1024 * 1024
KINDS = {"/v1/chat/completions": "chat", "/v1/completions": "chat", "/v1/embeddings": "embedding"}
# The backend could not take the request. The same request may work on another machine.
RETRY_STATUS = {401, 403, 404, 408, 429, 500, 502, 503, 504}
UPSTREAM_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=10, sock_read=900)

REGISTRY = web.AppKey("registry", Registry)
KEY = web.AppKey("key", str)
SERVICE = web.AppKey("service", str)


def error(status: int, message: str, kind: str = "unavailable", headers: dict[str, str] | None = None) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status, headers=headers)


@web.middleware
async def auth(request: web.Request, handler: Any) -> web.StreamResponse:
    if request.path == "/health":
        return await handler(request)
    given = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given.encode(), request.app[KEY].encode()):
        return error(401, "missing or wrong API key", "authentication_error")
    return await handler(request)


async def health(request: web.Request) -> web.Response:
    # Open to anyone who can reach the port, so it says nothing about models or machines.
    return web.json_response({"status": "ok", "service": request.app[SERVICE], "protocol": engines.PROTOCOL})


def _make_app(service: str, key: str) -> web.Application:
    if not key:
        raise ConfigError("no cluster key yet: run `gvs5h-router init` first")
    app = web.Application(middlewares=[auth], client_max_size=MAX_BODY)
    app[SERVICE], app[KEY] = service, key
    app.router.add_get("/health", health)
    return app


def _keep_fresh(app: web.Application, cfg: dict[str, Any], interval: float) -> None:
    async def run(app: web.Application) -> Any:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
            registry = app[REGISTRY] = Registry(cfg, app[KEY], session)
            await registry.refresh()
            _log_changes(set(), registry)

            async def loop() -> None:
                while True:
                    await asyncio.sleep(interval)
                    before = set(registry.endpoints)
                    try:
                        await registry.refresh()
                    except Exception:
                        log.exception("refresh failed")
                    _log_changes(before, registry)

            task = asyncio.create_task(loop())
            yield
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app.cleanup_ctx.append(run)


def _log_changes(before: set[str], registry: Registry) -> None:
    now = set(registry.endpoints)
    for ep_id in sorted(now - before):
        log.info("model available: %s", ep_id)
    for ep_id in sorted(before - now):
        log.info("model gone: %s", ep_id)


async def _relay(request: web.Request, up: aiohttp.ClientResponse, headers: dict[str, str]) -> web.StreamResponse:
    """Pass a backend reply through, streaming it as it arrives."""
    kind = up.headers.get("Content-Type", "application/json")
    if "text/event-stream" not in kind:
        return web.Response(body=await up.read(), status=up.status, headers={**headers, "Content-Type": kind})
    out = web.StreamResponse(status=up.status, headers={**headers, "Content-Type": kind, "Cache-Control": "no-cache"})
    await out.prepare(request)
    try:
        async for chunk in up.content.iter_any():
            await out.write(chunk)
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        # Part of the answer is already out, so another machine cannot take over.
        log.warning("backend stopped mid-reply: %r", e)
        message = json.dumps({"error": {"message": "the model server stopped mid-reply", "type": "upstream_error"}})
        await out.write(f"\n\ndata: {message}\n\n".encode())
    await out.write_eof()
    return out


# --- router ---------------------------------------------------------------------------------------


def _choose(registry: Registry, body: dict[str, Any], kind: str) -> tuple[list[Endpoint], str]:
    """Endpoints to try, best first. A full `model@machine` id is never replaced by something else."""
    requested = str(body.get("model") or AUTO).strip()
    mode = requested.lower().rsplit("/", 1)[-1]
    if mode in (AUTO, AUTO_FAST):
        ranked, warning = rank(list(registry.endpoints.values()), need_of(body, kind), mode)
        return ranked[:MAX_ATTEMPTS], warning
    found = registry.resolve(requested)
    if not found:
        raise NoModel(f"unknown model '{requested}'. GET /v1/models lists what is available")
    return spread(found)[:MAX_ATTEMPTS], ""


def _backend_body(body: dict[str, Any], ep: Endpoint, prompt_tokens: int) -> dict[str, Any]:
    out = {k: v for k, v in body.items() if k not in ep.drop_params}
    out["model"] = ep.model.backend_id
    if ep.model.context:                  # vLLM and others reject prompt + max_tokens > context
        room = max(256, ep.model.context - int(prompt_tokens * 1.1) - MARGIN)
        for k in ("max_tokens", "max_completion_tokens"):
            if isinstance(out.get(k), int) and out[k] > room:
                out[k] = room
    return out


async def infer(request: web.Request) -> web.StreamResponse:
    registry = request.app[REGISTRY]
    kind = KINDS[request.path]
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return error(400, "the body must be a JSON object", "invalid_request_error")
    try:
        choices, warning = _choose(registry, body, kind)
    except NoModel as e:
        return error(404 if "unknown model" in str(e) else 503, str(e), "model_unavailable")
    prompt_tokens = need_of(body, kind).prompt_tokens
    problem = ""
    for i, ep in enumerate(choices):
        headers = {"X-GVS5H-Served-Model": ep.id, "X-GVS5H-Served-Node": ep.node}
        if warning:
            headers["X-GVS5H-Warning"] = warning
        auth_header = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        ep.inflight += 1
        started = time.monotonic()
        try:
            async with registry.session.post(ep.url + request.path, json=_backend_body(body, ep, prompt_tokens),
                                             headers=auth_header, timeout=UPSTREAM_TIMEOUT) as up:
                last = i == len(choices) - 1
                if up.status in RETRY_STATUS and (not last or up.status in (401, 403)):
                    problem = f"{ep.id} answered {up.status}"
                    ep.cool_until = time.monotonic() + COOL_DOWN_S
                    log.warning("%s, trying the next one", problem)
                    continue
                result = await _relay(request, up, headers)
                if up.status < 400:
                    ep.cool_until = 0.0
                log.info("%s %s -> %s %d %.1fs", request.method, body.get("model"), ep.id, up.status,
                         time.monotonic() - started)
                return result
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if request.transport is None or request.transport.is_closing():
                raise                     # our client left, the backend is fine
            problem = f"{ep.id} is not reachable ({type(e).__name__})"
            ep.cool_until = time.monotonic() + COOL_DOWN_S
            log.warning("%s", problem)
        finally:
            # A refresh may have replaced the endpoint object while this request ran.
            for current in {id(x): x for x in (ep, registry.endpoints.get(ep.id)) if x}.values():
                current.inflight = max(0, current.inflight - 1)
    return error(502, problem or "no model server could take the request", "upstream_error")


async def list_models(request: web.Request) -> web.Response:
    registry = request.app[REGISTRY]
    now = int(time.time())
    rows = [{"id": m, "object": "model", "created": now, "owned_by": "gvs5h-router"} for m in (AUTO, AUTO_FAST)]
    shown = {AUTO, AUTO_FAST}
    for ep in sorted(registry.endpoints.values(), key=lambda e: e.id):
        row = {"object": "model", "created": now, "owned_by": ep.engine, "context_length": ep.context,
               "architecture": {"input_modalities": ep.model.modalities}, "loaded": ep.model.loaded, "kind": ep.model.kind}
        rows.append({"id": ep.id, **row})
        shown.add(ep.id)
    for name in sorted({n for ep in registry.endpoints.values() for n in (ep.name, *ep.aliases)} - shown):
        copies = registry.resolve(name)
        rows.append({"id": name, "object": "model", "created": now, "owned_by": "gvs5h-router",
                     "context_length": min(e.context for e in copies), "machines": [e.node for e in copies]})
    return web.json_response({"object": "list", "data": rows})


async def nodes(request: web.Request) -> web.Response:
    return web.json_response({"nodes": [
        {"name": n.name, "online": n.online, "error": n.error, **n.facts,
         "engines": [{"engine": e.engine, "version": e.version, "state": e.state, "note": e.note,
                      "models": len(e.models)} for e in n.engines]}
        for n in request.app[REGISTRY].nodes.values()]})


async def explain(request: web.Request) -> web.Response:
    """Which model a request would get, without running it."""
    body = await request.json()
    try:
        choices, warning = _choose(request.app[REGISTRY], body, "chat")
    except NoModel as e:
        return web.json_response({"model": None, "unavailable": True, "reason": str(e)})
    return web.json_response({"model": choices[0].id, "node": choices[0].node, "unavailable": False,
                              "fallbacks": [e.id for e in choices[1:]], "warnings": [warning] if warning else []})


async def presets(request: web.Request) -> web.Response:
    registry = request.app[REGISTRY]
    return web.json_response({**build_presets(registry), "catalog": build_catalog(registry)})


async def catalog(request: web.Request) -> web.Response:
    return web.json_response(build_catalog(request.app[REGISTRY]))


def router_app(cfg: dict[str, Any], key: str, interval: float = REFRESH_S) -> web.Application:
    app = _make_app(engines.ROUTER_SERVICE, key)
    _keep_fresh(app, cfg, interval)
    app.router.add_get("/v1/models", list_models)
    app.router.add_get("/v1/gvs5h/nodes", nodes)
    app.router.add_get("/v1/gvs5h/presets", presets)
    app.router.add_get("/v1/gvs5h/catalog", catalog)
    app.router.add_post("/v1/gvs5h/route", explain)
    for path in KINDS:
        app.router.add_post(path, infer)
    return app


# --- agent ----------------------------------------------------------------------------------------


def _agent_engines(registry: Registry) -> dict[str, engines.EngineInfo]:
    return {str(discovery.engine_port(e.url)): e for n in registry.nodes.values() for e in n.engines}


async def inventory(request: web.Request) -> web.Response:
    found = _agent_engines(request.app[REGISTRY])
    return web.json_response({"protocol": engines.PROTOCOL, "agent_version": __version__,
                              "node": discovery.local_facts(),
                              "engines": [{**e.to_dict(), "id": eid, "url": ""} for eid, e in found.items()]})


async def agent_infer(request: web.Request) -> web.StreamResponse:
    registry = request.app[REGISTRY]
    eng = _agent_engines(registry).get(request.match_info["engine"])
    path = "/" + request.match_info["path"]
    if eng is None or path not in KINDS:   # only engines we found, only inference: never a general proxy
        return error(404, "no such engine or path", "not_found")
    key = next((e.api_key for e in registry.endpoints.values() if e.url == eng.url and e.api_key), "")
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    try:
        async with registry.session.post(eng.url + path, data=await request.read(), headers=headers,
                                         timeout=UPSTREAM_TIMEOUT) as up:
            return await _relay(request, up, {})
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        if request.transport is None or request.transport.is_closing():
            raise
        return error(502, f"the local engine is not reachable ({type(e).__name__})", "upstream_error")


def agent_app(cfg: dict[str, Any], key: str, interval: float = REFRESH_S) -> web.Application:
    app = _make_app(engines.AGENT_SERVICE, key)
    _keep_fresh(app, {**cfg, "nodes": {}, "scan_local": True}, interval)
    app.router.add_get("/agent/v1/inventory", inventory)
    app.router.add_post("/engine/{engine}/{path:.+}", agent_infer)
    return app


async def serve(app: web.Application, hosts: list[str], port: int) -> None:
    # Without handler_cancellation a client that hangs up would leave the model generating.
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await runner.setup()
    try:
        for host in hosts:
            await web.TCPSite(runner, host, port).start()
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
