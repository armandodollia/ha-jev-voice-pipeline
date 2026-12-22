"""Adds more machines, your own and friends', to the gateway (scripts/gateway.py).

The gateway keeps its own models, keys and routing. It calls `attach` once, `find` for a model name it does not
know, `serve` for the ones found here, `rows` for its model list, and `note_own_turn` for every request it answers
itself, so a chat with a private turn is never sent to a friend later. A gateway without models of its own also passes
`scan_local` to `attach`, and takes its solver presets and catalog from here.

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
from .presets import build_catalog, build_presets
from .registry import Endpoint, Node
from .selection import AUTO, AUTO_FAST
from .server import (ENTER, GUARD, KEY, REFRESH_S, REGISTRY, SESSIONS, TAP, TRANSCRIPTS, infer as serve, keep_fresh,
                     open_memory)
from .trust import label_for

log = logging.getLogger("gvs5h_router")

__all__ = ["ENTER", "GUARD", "TAP", "attach", "catalog", "find", "machine", "note_own_turn", "picks", "presets", "rows", "serve"]


def _load(scan_local: bool = False) -> dict[str, Any]:
    cfg = config.load()
    foreign = tailscale.foreign(cfg["nodes"])       # they would be sent the cluster key
    if foreign:
        log.error("not used, because they belong to somebody else: %s. Remove them and pair instead", ", ".join(foreign))
    return {**cfg, "scan_local": scan_local and cfg["scan_local"], "nodes": {n: e for n, e in cfg["nodes"].items() if n not in foreign}}


def attach(app: web.Application, served: Iterable[str] = (), interval: float = REFRESH_S, scan_local: bool = False) -> None:
    """Call before the app starts. `served` holds the URLs of model servers the gateway already handles itself:
    they are not listed a second time, because that would go around the gateway's own rules for them. `scan_local` also
    looks for model servers on the gateway's machine."""
    app[KEY] = config.load_key()
    open_memory(app)
    skip = frozenset((parts.hostname or "", discovery.engine_port(url)) for url in served if (parts := urlsplit(url)).hostname)
    keep_fresh(app, {"scan_local": False}, interval, load=lambda: _load(scan_local), skip=skip)


def find(app: web.Application, model: Any) -> Endpoint | Node | None:
    """What a model name means on the added machines. A friend is returned also when their machine is offline."""
    registry = app.get(REGISTRY)
    if registry is None or not isinstance(model, str):
        return None
    return next(iter(registry.resolve(model)), None) or registry.resolve_friend(model) or registry.friend_named(model)


def machine(found: Endpoint | Node) -> str:
    return found.node if isinstance(found, Endpoint) else found.name


def picks(app: web.Application, model: Any) -> bool:
    """Whether `model` leaves the choice to us. Only true while there is something to choose from."""
    name = str(model or AUTO).strip().lower().rsplit("/", 1)[-1]
    return name in (AUTO, AUTO_FAST) and REGISTRY in app and bool(app[REGISTRY].endpoints or app[REGISTRY].friends)


def presets(app: web.Application) -> dict[str, Any]:
    """Presets for the solver, built from the live models. A friend's model is never in them."""
    return {**build_presets(app[REGISTRY]), "catalog": catalog(app)}


def catalog(app: web.Application) -> dict[str, Any]:
    return build_catalog(app[REGISTRY])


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
        label_for(request.headers, body, "chat", names_friend=False, outgoing=None,
                  sessions=request.app[SESSIONS], transcripts=request.app[TRANSCRIPTS], pairings=())
