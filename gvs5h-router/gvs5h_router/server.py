"""HTTP side: the router (one endpoint for all machines) and the agent (one machine's engines)."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections.abc import Callable
from contextlib import aclosing, suppress
from typing import Any

import aiohttp
from aiohttp import web

from . import __version__, config, discovery, engines, pairing, untrusted
from .config import ConfigError
from .presets import build_catalog, build_presets
from .registry import Endpoint, Registry, friend_session
from .selection import AUTO, AUTO_FAST, MARGIN, Need, NoModel, need_of, rank, spread
from .toolcalls import Calls, names as tool_names
from .trust import Label, PrivateRequest, Sessions, Transcripts, label_for
from .untrusted import BadReply, NotSendable

log = logging.getLogger("gvs5h_router")

REFRESH_S = 30.0
MAX_ATTEMPTS = 3
COOL_DOWN_S = 60.0
MAX_BODY = 128 * 1024 * 1024
KINDS = {"/v1/chat/completions": "chat", "/v1/completions": "chat", "/v1/embeddings": "embedding"}
# The backend could not take the request. The same request may work on another machine.
RETRY_STATUS = {401, 403, 404, 408, 429, 500, 502, 503, 504}
UPSTREAM_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=10, sock_read=900)
# A friend's machine could send a byte a minute forever, so the whole reply has a limit too.
FRIEND_TIMEOUT = aiohttp.ClientTimeout(total=1800, connect=10, sock_read=300)
FRIEND_KINDS = {"/v1/chat/completions": "chat", "/v1/embeddings": "embedding"}
PAIRING_CHECK_S = 1.0

REGISTRY = web.AppKey("registry", Registry)
KEY = web.AppKey("key", str)
SERVICE = web.AppKey("service", str)
SESSIONS = web.AppKey("sessions", Sessions)
TRANSCRIPTS = web.AppKey("transcripts", Transcripts)
FRIENDS_BUSY = web.AppKey("friends_busy", set)
CLIENT = "gvs5h_client"               # not "client": the gateway in scripts/ keeps a label under that name
TAP = "gvs5h_tap"                     # optional callable that sees the reply as it is sent, for statistics
PAIRING = "pairing"
STREAMING = "streaming"


def error(status: int, message: str, kind: str = "unavailable", headers: dict[str, str] | None = None) -> web.Response:
    return web.json_response({"error": {"message": message, "type": kind}}, status=status, headers=headers)


def _given_key(request: web.Request) -> str:
    return request.headers.get("Authorization", "").removeprefix("Bearer ").strip()


def _is_cluster_key(request: web.Request) -> bool:
    return hmac.compare_digest(_given_key(request).encode("utf-8", "surrogateescape"), request.app[KEY].encode())


@web.middleware
async def router_auth(request: web.Request, handler: Any) -> web.StreamResponse:
    if request.path == "/health" or _is_cluster_key(request):
        return await handler(request)
    client = config.find_client(_given_key(request))
    if client is None:
        return error(401, "missing or wrong API key", "authentication_error")
    request[CLIENT] = client
    return await handler(request)


@web.middleware
async def agent_auth(request: web.Request, handler: Any) -> web.StreamResponse:
    """Two doors that never mix: the cluster key opens everything except /friend, a friend's key only /friend."""
    if request.path in ("/health", "/friend/v1/pair"):
        return await handler(request)
    if request.path.startswith("/friend/"):
        record = pairing.find_pairing(_given_key(request))
        if record is None:
            return error(401, "missing or wrong API key", "authentication_error")
        request[PAIRING] = record
        return await handler(request)
    if not _is_cluster_key(request):
        return error(401, "missing or wrong API key", "authentication_error")
    return await handler(request)


async def health(request: web.Request) -> web.Response:
    # Open to anyone who can reach the port, so it says nothing about models or machines.
    return web.json_response({"status": "ok", "service": request.app[SERVICE], "protocol": engines.PROTOCOL})


def _make_app(service: str, key: str, auth: Any) -> web.Application:
    if not key:
        raise ConfigError("no cluster key yet: run `gvs5h-router init` first")
    app = web.Application(middlewares=[auth], client_max_size=MAX_BODY)
    app[SERVICE], app[KEY] = service, key
    app.router.add_get("/health", health)
    return app


def keep_fresh(app: web.Application, cfg: dict[str, Any], interval: float, *,
               load: Callable[[], dict[str, Any]] | None = None, skip: frozenset[tuple[str, int]] = frozenset()) -> None:
    """Poll the machines while the app runs. With `load` the settings are read again before each poll, and the app
    starts without waiting for the first one."""
    async def run(app: web.Application) -> Any:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session, friend_session() as to_friends:
            registry = app[REGISTRY] = Registry(cfg, app[KEY], session, to_friends, skip)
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
    return {e.id for e in (*registry.endpoints.values(), *registry.friends.values())}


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


async def _relay_rebuilt(request: web.Request, up: aiohttp.ClientResponse, kind: str, body: dict[str, Any], model: str,
                         headers: dict[str, str], completed: Callable[[dict[str, Any]], None] = lambda reply: None) -> web.StreamResponse:
    """Write our own reply from the text, tool calls or vectors in `up`. No header or unknown field is copied.

    Tool calls are only passed on, for the app at the other end to run or refuse. Raises BadReply only while our
    client has not received anything yet. `completed` gets the message of a whole reply.
    """
    if kind == "embedding":
        wanted = len(body["input"]) if isinstance(body["input"], list) else 1
        data = await untrusted.read_json(up.content, untrusted.MAX_JSON)
        return web.json_response(untrusted.clean_embeddings(data, model, wanted), headers=headers)
    calls = Calls(tool_names(body))
    if not body.get("stream"):
        reply = untrusted.clean_chat(await untrusted.read_json(up.content, untrusted.MAX_JSON), model, calls)
        completed(reply["choices"][0]["message"])
        return web.json_response(reply, headers=headers)
    async with aclosing(untrusted.clean_stream(up.content, model, calls)) as chunks:
        first = await anext(chunks, None)
        if first is None:
            raise BadReply("sent an empty reply")
        out = web.StreamResponse(headers={**headers, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await out.prepare(request)
        request[STREAMING] = True
        text: list[str] = []

        async def send(chunk: dict[str, Any]) -> None:
            text.extend(c["delta"].get("content", "") for c in chunk["choices"])
            event = f"data: {json.dumps(chunk)}\n\n".encode()
            await out.write(event)
            _tap(request, event)

        try:
            await send(first)
            async for chunk in chunks:
                await send(chunk)
            completed({"content": "".join(text), "tool_calls": calls.calls})
            await out.write(b"data: [DONE]\n\n")
        except (aiohttp.ClientError, asyncio.TimeoutError, BadReply) as e:
            log.warning("%s stopped mid-reply (%s)", model, type(e).__name__)
            await out.write(_stopped_event())
    await out.write_eof()
    return out


# --- router ---------------------------------------------------------------------------------------


def _choose(registry: Registry, body: dict[str, Any], kind: str, label: Label,
            outgoing: dict[str, Any] | None) -> tuple[list[Endpoint], str]:
    """Endpoints to try, best first. A full `model@machine` id is never replaced by something else.

    A friend's machine is only an option when the label allows it and `outgoing` says there is something to send.
    """
    requested = str(body.get("model") or AUTO).strip()
    mode = requested.lower().rsplit("/", 1)[-1]
    friends = list(registry.friends.values())
    open_to = [e for e in friends if outgoing is not None and label.allows(e)]
    if mode in (AUTO, AUTO_FAST):
        need = need_of(body, kind)
        try:
            ranked, warning = rank([*registry.endpoints.values(), *open_to], need, mode)
        except NoModel as e:
            if not open_to and _could_serve(friends, need, mode):
                why = label.reason or "it does not have the earlier turns of this chat"
                raise PrivateRequest(f"{e}. A friend's machine could take this request, but {why}") from e
            raise
        return ranked[:MAX_ATTEMPTS], warning
    found = registry.resolve(requested)
    if found:
        return spread(found)[:MAX_ATTEMPTS], ""
    node = registry.friend_named(requested)
    if node is None:
        owners = sorted(e.id for e in friends if e.name.lower() == mode)
        hint = f". A friend shares it: ask for '{owners[0]}' to send it there" if owners else ""
        raise NoModel(f"unknown model '{requested}'. GET /v1/models lists what is available{hint}")
    if not label.shareable:
        raise PrivateRequest(f"'{requested}' is on a friend's machine, but {label.reason}")
    ep = registry.resolve_friend(requested)
    if ep is None:
        raise NoModel(f"'{requested}' is not available: {node.error or node.name + ' is offline or no longer shares it'}")
    if ep not in open_to:
        raise PrivateRequest(f"'{requested}' is on a friend's machine that does not have the earlier turns of this chat. "
                             "Start a new chat to share")
    return [ep], ""


def _could_serve(friends: list[Endpoint], need: Need, mode: str) -> bool:
    try:
        return bool(rank(friends, need, mode)[0])
    except NoModel:
        return False


def _backend_body(body: dict[str, Any], ep: Endpoint, prompt_tokens: int) -> dict[str, Any]:
    out = {k: v for k, v in body.items() if k not in ep.drop_params}
    out["model"] = ep.model.backend_id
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


def _label(request: web.Request, body: dict[str, Any], kind: str, *,
           record: bool = True) -> tuple[Label, dict[str, Any] | None, str]:
    """The label, what a friend would be sent, and why nothing can be sent when that is None."""
    registry = request.app[REGISTRY]
    outgoing, problem = None, ""
    try:
        outgoing = untrusted.sendable(body, kind)
    except NotSendable as e:
        problem = str(e)
    label = label_for(
        request.headers, body, kind, outgoing=outgoing, record=record,
        client_shares=request.get(CLIENT, {}).get("share_with_friends") is True,
        names_friend=isinstance(body.get("model"), str) and registry.friend_named(body["model"]) is not None,
        sessions=request.app[SESSIONS], transcripts=request.app[TRANSCRIPTS],
        pairings=[n.pairing for n in registry.nodes.values() if n.friend])
    return label, outgoing, problem


def _key_for_friend(registry: Registry, ep: Endpoint, label: Label | None) -> str:
    """The last check before a request leaves for a friend. It does not rely on how the endpoint was chosen."""
    node = registry.nodes.get(ep.node)
    if not isinstance(label, Label) or not label.allows(ep) or node is None or not node.friend or node.pairing != ep.pairing:
        log.error("stopped a private request on its way to %s", ep.id)
        raise PrivateRequest(f"the only machine left for this request is a friend's ({ep.node}), and the request is private")
    key = pairing.load_key(ep.pairing)
    if not key:
        raise BadReply("is no longer paired with this router")
    return key


async def _ask_friend(request: web.Request, ep: Endpoint, kind: str, label: Label, outgoing: dict[str, Any],
                      headers: dict[str, str]) -> web.StreamResponse:
    """Send a shareable request to a friend and write our own reply from theirs. BadReply when it is of no use."""
    registry = request.app[REGISTRY]
    key = _key_for_friend(registry, ep, label)
    body = _backend_body(outgoing, ep, need_of(outgoing, kind).prompt_tokens)

    def remember(reply: dict[str, Any]) -> None:
        if kind == "chat":
            request.app[TRANSCRIPTS].add(ep.pairing, outgoing["messages"], reply)

    async with registry.to_friends.post(ep.url + request.path, json=body, headers={"Authorization": f"Bearer {key}"},
                                        timeout=FRIEND_TIMEOUT, allow_redirects=False) as up:
        if up.status != 200:
            raise BadReply({401: "no longer accepts our key, so the pairing was removed there", 429: "is busy",
                            503: "is not available"}.get(up.status, f"answered {up.status}"))
        return await _relay_rebuilt(request, up, kind, body, ep.id, headers, remember)


async def infer(request: web.Request) -> web.StreamResponse:
    registry = request.app[REGISTRY]
    kind = KINDS[request.path]
    body = await _json_body(request)
    if body is None:
        return error(400, "the body must be a JSON object", "invalid_request_error")
    # Completion prompts are raw text, so nobody can tell whether they hold earlier turns: own machines only.
    friend_kind = FRIEND_KINDS.get(request.path, "completion")
    label, outgoing, unsendable = _label(request, body, friend_kind)
    try:
        choices, warning = _choose(registry, body, kind, label, outgoing)
    except PrivateRequest as e:
        not_accepted = unsendable and (label.shareable or friend_kind == "completion")
        return error(403, unsendable if not_accepted else str(e), "private_request")
    except NoModel as e:
        return error(404 if "unknown model" in str(e) else 503, str(e), "model_unavailable")
    prompt_tokens = need_of(body, kind).prompt_tokens
    problem = ""
    for i, ep in enumerate(choices):
        headers = {"X-GVS5H-Served-Model": ep.id, "X-GVS5H-Served-Node": ep.node}
        if ep.friend:
            headers["X-GVS5H-Served-Owner"] = "friend"
        if ep.friend and isinstance(body.get("tools"), list) and len(body["tools"]) > len((outgoing or {}).get("tools", [])):
            headers["X-GVS5H-Warning"] = "only tools that your app runs itself are sent to a friend's machine"
        elif warning:
            headers["X-GVS5H-Warning"] = warning
        ep.inflight += 1
        started = time.monotonic()
        try:
            if ep.friend:
                result = await _ask_friend(request, ep, friend_kind, label, outgoing or {}, headers)
                ep.cool_until = 0.0
                log.info("%s -> %s %.1fs", request.method, ep.id, time.monotonic() - started)
                return result
            auth_header = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
            async with registry.session.post(ep.url + request.path, json=_backend_body(body, ep, prompt_tokens),
                                             headers=auth_header, timeout=UPSTREAM_TIMEOUT, allow_redirects=False) as up:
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
        except PrivateRequest as e:
            return error(403, str(e), "private_request")
        except BadReply as e:
            problem = f"{ep.id} {e}"
            ep.cool_until = time.monotonic() + COOL_DOWN_S
            log.warning("%s", problem)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if request.transport is None or request.transport.is_closing():
                raise                     # our client left, the backend is fine
            problem = f"{ep.id} is not reachable ({type(e).__name__})"
            ep.cool_until = time.monotonic() + COOL_DOWN_S
            log.warning("%s", problem)
        finally:
            # A refresh may have replaced the endpoint object while this request ran.
            for current in {id(x): x for x in (ep, registry.current(ep)) if x}.values():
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
    for ep in sorted(registry.friends.values(), key=lambda e: e.id):
        rows.append({"id": ep.id, "object": "model", "created": now, "owned_by": "friend", "context_length": ep.context,
                     "architecture": {"input_modalities": ep.model.modalities}, "loaded": ep.model.loaded,
                     "kind": ep.model.kind, "machine": ep.node})
    for name in sorted({n for ep in registry.endpoints.values() for n in (ep.name, *ep.aliases)} - shown):
        copies = registry.resolve(name)
        rows.append({"id": name, "object": "model", "created": now, "owned_by": "gvs5h-router",
                     "context_length": min(e.context for e in copies), "machines": [e.node for e in copies]})
    return web.json_response({"object": "list", "data": rows})


async def nodes(request: web.Request) -> web.Response:
    return web.json_response({"nodes": [
        {"name": n.name, "owner": "friend" if n.friend else "own", "online": n.online, "error": n.error, **n.facts,
         "engines": [{"engine": e.engine, "version": e.version, "state": e.state, "note": e.note,
                      "models": len(e.models)} for e in n.engines]}
        for n in request.app[REGISTRY].nodes.values()]})


async def explain(request: web.Request) -> web.Response:
    """Which model a request would get, without running it."""
    body = await _json_body(request)
    if body is None:
        return error(400, "the body must be a JSON object", "invalid_request_error")
    label, outgoing, unsendable = _label(request, body, "chat", record=False)
    try:
        choices, warning = _choose(request.app[REGISTRY], body, "chat", label, outgoing)
    except (NoModel, PrivateRequest) as e:
        return web.json_response({"model": None, "unavailable": True, "reason": unsendable if unsendable and label.shareable else str(e)})
    return web.json_response({"model": choices[0].id, "node": choices[0].node, "unavailable": False,
                              "fallbacks": [e.id for e in choices[1:]], "warnings": [warning] if warning else []})


async def presets(request: web.Request) -> web.Response:
    registry = request.app[REGISTRY]
    return web.json_response({**build_presets(registry), "catalog": build_catalog(registry)})


async def catalog(request: web.Request) -> web.Response:
    return web.json_response(build_catalog(request.app[REGISTRY]))


def open_memory(app: web.Application) -> None:
    """What decides later whether a chat may go to a friend: its private turns, and what each friend already has."""
    sessions = app[SESSIONS] = Sessions(config.config_dir() / "sessions.db")
    app[TRANSCRIPTS] = Transcripts()

    async def close(_: web.Application) -> None:
        sessions.close()

    app.on_cleanup.append(close)


def router_app(cfg: dict[str, Any], key: str, interval: float = REFRESH_S) -> web.Application:
    app = _make_app(engines.ROUTER_SERVICE, key, router_auth)
    open_memory(app)
    keep_fresh(app, cfg, interval)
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


# --- agent, for friends ---------------------------------------------------------------------------


def _shared(registry: Registry, record: dict[str, Any]) -> dict[str, Endpoint]:
    """What one friend may use right now: the models picked for them that are running or can be loaded."""
    live = {(e.url, e.model.backend_id): e for e in registry.endpoints.values()}
    found = {m["id"]: live.get((m["url"], m["backend_id"])) for m in pairing.shared_models(record)}
    return {name: ep for name, ep in found.items() if ep is not None}


async def friend_pair(request: web.Request) -> web.Response:
    """Swap a join code for a key. Open to anyone who reaches the port, so it says nothing about why it refuses."""
    try:
        data = await untrusted.read_json(request.content, 4096)
    except BadReply:
        data = {}
    key = pairing.redeem(data.get("id"), data.get("secret"))
    if key is None:
        return error(403, "this join code is wrong, expired or already used", "authentication_error")
    log.info("paired with the owner of join code %s", data["id"])
    return web.json_response({"protocol": untrusted.FRIEND_PROTOCOL, "key": key})


async def friend_leave(request: web.Request) -> web.Response:
    pairing.end(request[PAIRING]["id"])
    log.info("pairing %s was ended by the other side", request[PAIRING]["id"])
    return web.json_response({"removed": True})


async def friend_models(request: web.Request) -> web.Response:
    limits = pairing.limits()
    shared = {} if limits.paused else _shared(request.app[REGISTRY], request[PAIRING])
    return web.json_response({"protocol": untrusted.FRIEND_PROTOCOL, "paused": limits.paused, "models": [
        untrusted.describe(name, ep.model, min(ep.slots, limits.max_requests)) for name, ep in shared.items()]})


async def friend_infer(request: web.Request) -> web.StreamResponse:
    """Run one request from a friend on a model that was picked for them, within the owner's limits."""
    record, busy = request[PAIRING], request.app[FRIENDS_BUSY]
    path = request.path.removeprefix("/friend")
    body = await _json_body(request)
    if body is None:
        return error(400, "the body must be a JSON object", "invalid_request_error")
    limits = pairing.limits()
    if limits.paused:
        return error(503, "sharing is paused")
    name = body.get("model")
    ep = _shared(request.app[REGISTRY], record).get(name) if isinstance(name, str) else None
    if ep is None or ep.model.kind != FRIEND_KINDS[path]:
        return error(404, "no such model", "not_found")
    try:
        body = untrusted.sendable(body, FRIEND_KINDS[path])
    except NotSendable as e:
        return error(400, str(e), "invalid_request_error")
    if len(busy) >= limits.max_requests:
        return error(429, "all requests shared with friends are in use", "rate_limit_error")
    started = time.monotonic()
    work = asyncio.create_task(_run_for_friend(request, ep, path, name, body))
    busy.add(work)
    try:
        while not (await asyncio.wait({work}, timeout=PAIRING_CHECK_S))[0]:
            if not pairing.is_active(record["id"]):
                log.info("pairing %s was removed, its running request is stopped", record["id"])
                if request.get(STREAMING) and request.transport:
                    request.transport.abort()     # a stream that has begun can only be cut off
                raise web.HTTPUnauthorized()
        result = work.result()
        log.info("friend %s: %s %d %.1fs", record["id"], name, result.status, time.monotonic() - started)
        return result
    finally:
        work.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await work
        busy.discard(work)


async def _run_for_friend(request: web.Request, ep: Endpoint, path: str, name: str, body: dict[str, Any]) -> web.StreamResponse:
    registry = request.app[REGISTRY]
    try:
        async with registry.session.post(ep.url + path, json={**body, "model": ep.model.backend_id}, timeout=UPSTREAM_TIMEOUT,
                                         headers=_engine_auth(registry, ep.url), allow_redirects=False) as up:
            if up.status != 200:          # the engine's own words can hold local paths
                return error(up.status if up.status in (400, 429, 503) else 502, f"the model server answered {up.status}",
                             "upstream_error")
            return await _relay_rebuilt(request, up, FRIEND_KINDS[path], body, name, {})
    except BadReply as e:
        return error(502, f"the model server {e}", "upstream_error")
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        if request.transport is None or request.transport.is_closing():
            raise
        return error(502, f"the model server is not reachable ({type(e).__name__})", "upstream_error")


def agent_app(cfg: dict[str, Any], key: str, interval: float = REFRESH_S) -> web.Application:
    app = _make_app(engines.AGENT_SERVICE, key, agent_auth)
    app[FRIENDS_BUSY] = set()
    keep_fresh(app, {**cfg, "nodes": {}, "scan_local": True}, interval)
    app.router.add_get("/agent/v1/inventory", inventory)
    app.router.add_post("/engine/{engine}/{path:.+}", agent_infer)
    app.router.add_post("/friend/v1/pair", friend_pair)
    app.router.add_delete("/friend/v1/pairing", friend_leave)
    app.router.add_get("/friend/v1/models", friend_models)
    for path in FRIEND_KINDS:
        app.router.add_post("/friend" + path, friend_infer)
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
