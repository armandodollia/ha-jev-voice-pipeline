"""Adds more machines to the gateway (scripts/gateway.py).

The gateway keeps its own models, keys and routing. It calls `attach` once, `find` for a model name it does not
know, `serve` for the ones found here and `rows` for its model list. A gateway without models of its own also passes
`scan_local` to `attach`, and takes its solver presets and catalog from here.

Machines are added with `gvs5h-router nodes add`. A running gateway picks them up without a restart.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

from aiohttp import web

from . import config, discovery, tailscale
from .presets import build_catalog, build_presets
from .registry import Endpoint
from .selection import AUTO, AUTO_FAST, NoModel
from .server import GUARD, KEY, PICKED, REFRESH_S, REGISTRY, TAP, choose, infer as serve, keep_fresh

log = logging.getLogger("gvs5h_router")

__all__ = ["GUARD", "PICKED", "TAP", "attach", "catalog", "explain", "find", "picks", "presets", "ready", "rows", "serve"]


def _load(scan_local: bool = False) -> dict[str, Any]:
    cfg = config.load()
    foreign = tailscale.foreign(cfg["nodes"])       # they would be sent the cluster key
    if foreign:
        log.error("not used, because they belong to somebody else: %s. Remove them", ", ".join(foreign))
    return {**cfg, "scan_local": scan_local and cfg["scan_local"], "nodes": {n: e for n, e in cfg["nodes"].items() if n not in foreign}}


def attach(app: web.Application, served: Iterable[str] = (), interval: float = REFRESH_S, scan_local: bool = False) -> None:
    """Call before the app starts. `served` holds the URLs of model servers the gateway already handles itself:
    they are not listed a second time, because that would go around the gateway's own rules for them. `scan_local` also
    looks for model servers on the gateway's machine."""
    try:
        app[KEY] = config.load_key()
    except (OSError, ValueError) as e:
        app[KEY] = ""                                # read again before every poll
        log.error("the cluster key could not be read: %s", e)
    skip = frozenset((parts.hostname or "", discovery.engine_port(url)) for url in served if (parts := urlsplit(url)).hostname)
    keep_fresh(app, {"scan_local": False}, interval, load=lambda: _load(scan_local), skip=skip)


def find(app: web.Application, model: Any) -> Endpoint | None:
    """What a model name means on the added machines."""
    registry = app.get(REGISTRY)
    if registry is None or not isinstance(model, str):
        return None
    return next(iter(registry.resolve(model)), None)


def picks(app: web.Application, model: Any) -> bool:
    """Whether `model` leaves the choice to us. Only true while there is something to choose from."""
    name = str(model or AUTO).strip().lower().rsplit("/", 1)[-1]
    return name in (AUTO, AUTO_FAST) and REGISTRY in app and bool(app[REGISTRY].endpoints)


async def ready(app: web.Application, seconds: float = 2.0) -> None:
    """Waits until the machines were asked for the first time, so an app that just started does not say it has none. The
    solver gives up after 3 seconds."""
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(app[REGISTRY].looked.wait(), seconds)


def presets(app: web.Application) -> dict[str, Any]:
    """Presets for the solver, built from the live models."""
    return {**build_presets(app[REGISTRY]), "catalog": catalog(app)}


def catalog(app: web.Application) -> dict[str, Any]:
    return build_catalog(app[REGISTRY])


def explain(app: web.Application, body: dict[str, Any]) -> dict[str, Any]:
    """Which model a chat request would get, in the form of the gateway's own /v1/gvs5h/route."""
    try:
        ranked, warning = choose(app[REGISTRY], body, "chat")
    except NoModel as e:
        return {**_route(None, str(e)), "unavailable": True}
    return {**_route(ranked[0], "the best model that fits"), "warnings": [warning] if warning else [],
            "ranked_candidates": [{"model": e.id, "node": e.node, "profile": e.id, "loaded": e.model.loaded, "ctx": e.context} for e in ranked]}


def _route(ep: Endpoint | None, reason: str) -> dict[str, Any]:
    name = ep.id if ep else ""
    return {"model": name, "base_model": name, "reason": reason, "node": ep.node if ep else "", "profile": name, "effort": "",
            "hard_coding": False, "unavailable": False, "warnings": [], "ranked_candidates": []}


def rows(app: web.Application, kind: str | None = "chat") -> list[dict[str, Any]]:
    """The added models for GET /v1/models, by full `model@machine` id. All kinds with `kind=None`."""
    registry = app.get(REGISTRY)
    if registry is None:
        return []
    now = int(time.time())
    return [{"id": ep.id, "object": "model", "created": now, "owned_by": "home",
             "name": f"{ep.name} ({ep.node})", "context_length": ep.context}
            for ep in sorted(registry.endpoints.values(), key=lambda e: e.id)
            if kind in (None, ep.model.kind)]
