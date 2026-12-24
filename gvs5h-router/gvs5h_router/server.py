"""HTTP side: what a gateway needs to use other machines, and the agent that serves one machine's engines."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections.abc import Callable
from contextlib import aclosing, nullcontext, suppress
from typing import Any

import aiohttp
from aiohttp import web

from . import __version__, config, discovery, engines
from .config import ConfigError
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
# What the gateway can set on a request before it calls `infer`:
TAP = "gvs5h_tap"                     # callable that sees the reply as it is sent, for statistics
PICKED = "gvs5h_picked"               # callable(endpoint) that hears which one is tried
GUARD = "gvs5h_guard"                 # callable(body, send): reads the replies to chat requests, see scripts/loop_guard.py


def error(status: int, message: str, kind: str = "unavailable", headers: dict[str, str] | None = None) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status, headers=headers)


def _given_key(request: web.Request) -> str:
    return request.headers.get("Authorization", "").removeprefix("Bearer ").strip()


def _is_cluster_key(request: web.Request) -> bool:
    return hmac.compare_digest(_given_key(request).encode("utf-8", "surrogateescape"), request.app[KEY].encode())


@web.middleware
async def agent_auth(request: web.Request, handler: Any) -> web.StreamResponse:
    if request.path == "/health":
        return await handler(request)
    if not _is_cluster_key(request):
        return error(401, "missing or wrong API key", "authentication_error")
    return await handler(request)


async def health(_: web.Request) -> web.Response:
    # Open to anyone who can reach the port, so it says nothing about models or machines.
    return web.json_response({"status": "ok", "service": engines.AGENT_SERVICE, "protocol": engines.PROTOCOL})


def keep_fresh(app: web.Application, cfg: dict[str, Any], interval: float, *,
               load: Callable[[], dict[str, Any]] | None = None, skip: frozenset[tuple[str, int]] = frozenset()) -> None:
    """Poll the machines while the app runs. With `load` the settings are read again before each poll, and the app
    starts without waiting for the first one."""
    async def run(app: web.Application) -> Any:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
            registry = app[REGISTRY] = Registry(cfg, app[KEY], session, skip)
            if load is None:
                await registry.refresh()
                _log_changes(set(), registry)

            async def loop() -> None:
                if load is None:
                    await asyncio.sleep(interval)
                while True:
                    before = _model_ids(registry)
                    try:
                        if load is not None:
                            registry.key = config.load_key()
                            registry.configure(await asyncio.to_thread(load))
                    except ConfigError as e:
                        log.error("the settings were not read again: %s", e)
                    except Exception:
                        log.exception("the settings were not read again")
                    try:
                        await registry.refresh()
                    except Exception:
                        log.exception("refresh failed")
                    _log_changes(before, registry)
                    await asyncio.sleep(interval)

            task = asyncio.create_task(loop())
            yield
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app.cleanup_ctx.append(run)


def _model_ids(registry: Registry) -> set[str]:
    return set(registry.endpoints)


def _log_changes(before: set[str], registry: Registry) -> None:
    now = _model_ids(registry)
    for ep_id in sorted(now - before):
        log.info("model available: %s", ep_id)
    for ep_id in sorted(before - now):
        log.info("model gone: %s", ep_id)


def _tap(request: web.Request, data: bytes) -> None:
    tap = request.get(TAP)
    if tap:
        tap(data)


async def _relay(request: web.Request, up: aiohttp.ClientResponse, headers: dict[str, str], guard: Any = None) -> web.StreamResponse:
    """Pass a backend reply through, streaming it as it arrives."""
    if guard and not guard.streams:
        status, kind, data = await guard.read(up)
        return web.Response(body=data, status=status, headers={**headers, "Content-Type": kind})
    kind = up.headers.get("Content-Type", "application/json")
    if "text/event-stream" not in kind:
        return web.Response(body=await up.read(), status=up.status, headers={**headers, "Content-Type": kind})
    out = web.StreamResponse(status=up.status, headers={**headers, "Content-Type": kind, "Cache-Control": "no-cache"})
    await out.prepare(request)
    try:
        async with (aclosing(guard.chunks(up)) if guard else nullcontext(up.content.iter_any())) as chunks:
            async for chunk in chunks:
                await out.write(chunk)
                _tap(request, chunk)
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        # Part of the answer is already out, so another machine cannot take over.
        log.warning("backend stopped mid-reply: %r", e)
        await out.write(_stopped_event())
    await out.write_eof()
    return out


def _stopped_event() -> bytes:
    message = json.dumps({"error": {"message": "the model server stopped mid-reply", "type": "upstream_error"}})
    return f"\n\ndata: {message}\n\n".encode()


# --- for the gateway ------------------------------------------------------------------------------


def _requested(body: dict[str, Any]) -> tuple[str, str]:
    """The model a request names, and "auto" or "auto-fast" when it leaves the choice to us."""
    requested = str(body.get("model") or AUTO).strip()
    mode = requested.lower().rsplit("/", 1)[-1]
    return requested, mode if mode in (AUTO, AUTO_FAST) else ""


def choose(registry: Registry, body: dict[str, Any], kind: str) -> tuple[list[Endpoint], str]:
    """Endpoints to try, best first. A full `model@machine` id is never replaced by something else."""
    requested, mode = _requested(body)
    if mode:
        ranked, warning = rank(list(registry.endpoints.values()), need_of(body, kind), mode)
        return ranked[:MAX_ATTEMPTS], warning
    found = registry.resolve(requested)
    if not found:
        raise NoModel(f"unknown model '{requested}'. GET /v1/models lists what is available")
    return spread(found)[:MAX_ATTEMPTS], ""


# mlx_lm.server ends a reply after 512 tokens unless the request names a limit. The other engines go on to the end of the context.
MLX_NO_LIMIT = 1_000_000


def _backend_body(body: dict[str, Any], ep: Endpoint, prompt_tokens: int) -> dict[str, Any]:
    out = {k: v for k, v in body.items() if k not in ep.drop_params}
    out["model"] = ep.model.backend_id
    if ep.engine == "mlx" and "messages" in out and not (out.get("max_tokens") or out.get("max_completion_tokens")):
        out["max_tokens"] = MLX_NO_LIMIT
    if ep.model.context:                  # vLLM and others reject prompt + max_tokens > context
        room = max(256, ep.model.context - int(prompt_tokens * 1.1) - MARGIN)
        for k in ("max_tokens", "max_completion_tokens"):
            if isinstance(out.get(k), int) and out[k] > room:
                out[k] = room
    return out


async def _json_body(request: web.Request) -> dict[str, Any] | None:
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


async def infer(request: web.Request) -> web.StreamResponse:
    registry = request.app[REGISTRY]
    kind = KINDS[request.path]
    body = await _json_body(request)
    if body is None:
        return error(400, "the body must be a JSON object", "invalid_request_error")
    try:
        choices, warning = choose(registry, body, kind)
    except NoModel as e:
        return error(404 if "unknown model" in str(e) else 503, str(e), "model_unavailable")
    prompt_tokens = need_of(body, kind).prompt_tokens
    problem, tried = "", []
    requested, mode = _requested(body)
    named = {e.key for e in registry.resolve(requested)}      # a name can come to mean another model meanwhile

    def others() -> tuple[list[Endpoint], str]:
        """What is left to try as things are now: machines go away, and get busy, while another one is asked."""
        try:
            found, note = choose(registry, body, kind) if len(tried) < MAX_ATTEMPTS else ([], "")
        except NoModel:
            return [], ""
        return [e for e in found if e.key not in tried and (mode or e.key in named)], note

    def is_last() -> bool:
        ep.state.inflight -= 1                # its engine is not busy with this request any more
        try:
            return not others()[0]
        finally:
            ep.state.inflight += 1

    def should_move_on(status: int) -> bool:
        """A refused key is one between us and that machine, so the client must not take it for its own."""
        return status in RETRY_STATUS and (status in (401, 403) or not is_last())

    while choices:
        ep = choices[0]
        tried.append(ep.key)
        if PICKED in request:
            request[PICKED](ep)
        headers = {"X-GVS5H-Served-Model": ep.id, "X-GVS5H-Served-Node": ep.node, **({"X-GVS5H-Warning": warning} if warning else {})}
        ep.state.inflight += 1
        started = time.monotonic()
        try:
            send, outgoing_body = _sender(registry, ep, request.path), _backend_body(body, ep, prompt_tokens)
            guard = request[GUARD](outgoing_body, send) if GUARD in request and request.path == "/v1/chat/completions" else None
            async with send(guard.body if guard else outgoing_body) as up:
                # A plain reply that is read as a stream only shows its status at the end, and nothing is sent on before.
                result = await _relay(request, up, headers, guard) if guard and guard.rebuilds else up
                if not should_move_on(result.status):
                    if result is up:
                        result = await _relay(request, up, headers, guard)
                    if result.status < 400:
                        ep.state.cool_until = 0.0
                    log.info("%s %s -> %s %d %.1fs", request.method, body.get("model"), ep.id, result.status,
                             time.monotonic() - started)
                    return result
                problem = f"{ep.id} answered {result.status}"
                ep.state.cool_until = time.monotonic() + COOL_DOWN_S
                log.warning("%s, trying the next one", problem)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if request.transport is None or request.transport.is_closing():
                raise                     # our client left, the backend is fine
            problem = f"{ep.id} is not reachable ({type(e).__name__})"
            ep.state.cool_until = time.monotonic() + COOL_DOWN_S
            log.warning("%s", problem)
        finally:
            ep.state.inflight -= 1
        choices, warning = others()
    return error(502, problem or "no model server could take the request", "upstream_error")


def _sender(registry: Registry, ep: Endpoint, path: str) -> Callable[[dict[str, Any]], Any]:
    auth_header = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}

    def send(body: dict[str, Any]) -> Any:
        if not registry.still_has(ep):        # the loop guard asks a second time, and that may be much later
            raise aiohttp.ClientConnectionError(f"{ep.id} is gone")
        return registry.session.post(
            ep.url + path, json={k: v for k, v in body.items() if k not in ep.drop_params}, headers=auth_header,
            timeout=UPSTREAM_TIMEOUT, allow_redirects=False)
    return send


# --- agent ----------------------------------------------------------------------------------------


def _agent_engines(registry: Registry) -> dict[str, engines.EngineInfo]:
    found = {e.url: e for n in registry.nodes.values() for e in n.engines}
    return {name: found[url] for name, url in discovery.agent_names(list(found)).items()}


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
    headers = {"Content-Type": "application/json", **_engine_auth(registry, eng.url)}
    try:
        async with registry.session.post(eng.url + path, data=await request.read(), headers=headers,
                                         timeout=UPSTREAM_TIMEOUT, allow_redirects=False) as up:
            return await _relay(request, up, {})
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        if request.transport is None or request.transport.is_closing():
            raise
        return error(502, f"the local engine is not reachable ({type(e).__name__})", "upstream_error")


def _engine_auth(registry: Registry, url: str) -> dict[str, str]:
    key = next((e.api_key for e in registry.endpoints.values() if e.url == url and e.api_key), "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def agent_app(cfg: dict[str, Any], key: str, interval: float = REFRESH_S) -> web.Application:
    if not key:
        raise ConfigError("no cluster key yet: run `gvs5h-router init` first")
    app = web.Application(middlewares=[agent_auth], client_max_size=MAX_BODY)
    app[KEY] = key
    app.router.add_get("/health", health)
    keep_fresh(app, {**cfg, "nodes": {}, "scan_local": True}, interval)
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
