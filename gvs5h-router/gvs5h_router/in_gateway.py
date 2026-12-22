"""Adds more machines, your own and friends', to a gateway that already serves models of its own.

The gateway keeps its own models, keys and routing. It calls `attach` once, `find` for a model name it does not
know, `serve` for the ones found here, `rows` for its model list, and `note_own_turn` for every request it answers
itself, so a chat with a private turn is never sent to a friend later.

Machines are added with `gvs5h-router nodes add`. A running gateway picks them up without a restart.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

from aiohttp import web

from . import config, discovery, tailscale
from .registry import Endpoint, Node
from .server import KEY, REFRESH_S, REGISTRY, SESSIONS, TAP, TRANSCRIPTS, infer as serve, keep_fresh, open_memory
from .trust import label_for

log = logging.getLogger("gvs5h_router")

__all__ = ["TAP", "attach", "find", "machine", "note_own_turn", "rows", "serve"]


def _load() -> dict[str, Any]:
    # The gateway's own machine runs many other services, and its models are the gateway's business.
    cfg = config.load()
    foreign = tailscale.foreign(cfg["nodes"])       # they would be sent the cluster key
    if foreign:
        log.error("not used, because they belong to somebody else: %s. Remove them and pair instead", ", ".join(foreign))
    return {**cfg, "scan_local": False, "nodes": {n: e for n, e in cfg["nodes"].items() if n not in foreign}}


def attach(app: web.Application, served: Iterable[str] = (), interval: float = REFRESH_S) -> None:
    """Call before the app starts. `served` holds the URLs of model servers the gateway already handles itself:
    they are not listed a second time, because that would go around the gateway's own rules for them."""
    app[KEY] = config.load_key()
    open_memory(app)
    skip = frozenset((parts.hostname or "", discovery.engine_port(url)) for url in served if (parts := urlsplit(url)).hostname)
    keep_fresh(app, {"scan_local": False}, interval, load=_load, skip=skip)


def find(app: web.Application, model: Any) -> Endpoint | Node | None:
    """What a model name means on the added machines. A friend is returned also when their machine is offline."""
    registry = app.get(REGISTRY)
    if registry is None or not isinstance(model, str):
        return None
    return next(iter(registry.resolve(model)), None) or registry.resolve_friend(model) or registry.friend_named(model)


def machine(found: Endpoint | Node) -> str:
    return found.node if isinstance(found, Endpoint) else found.name


def rows(app: web.Application) -> list[dict[str, Any]]:
    """The added models for GET /v1/models, by full `model@machine` id."""
    registry = app.get(REGISTRY)
    if registry is None:
        return []
    now = int(time.time())
    return [{"id": ep.id, "object": "model", "created": now, "owned_by": "friend" if ep.friend else "home",
             "name": f"{ep.name} ({ep.node})", "context_length": ep.context}
            for group in (registry.endpoints, registry.friends) for ep in sorted(group.values(), key=lambda e: e.id)
            if ep.model.kind == "chat"]


def note_own_turn(request: web.Request, body: dict[str, Any]) -> None:
    """Remember a turn the gateway serves itself. It is private unless the client marked it as shareable."""
    if SESSIONS in request.app:
        label_for(request.headers, body, "chat", client_shares=False, names_friend=False, outgoing=None,
                  sessions=request.app[SESSIONS], transcripts=request.app[TRANSCRIPTS], pairings=())
