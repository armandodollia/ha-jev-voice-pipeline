"""Live list of machines, engines and models, kept up to date by polling."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from . import discovery, engines
from .config import AGENT_PORT, DEFAULT_PORTS, engine_key, local_node_name, slug
from .engines import EngineInfo, ModelInfo

log = logging.getLogger("gvs5h_router")

ASSUMED_CONTEXT = 4096                    # used for routing when an engine does not say
MISSES_BEFORE_OFFLINE = 2                 # one lost poll is not an outage
OVERRIDE_KEYS = {"tier", "context", "slots", "tools", "modalities", "hidden", "alias", "drop_params"}


@dataclass
class Endpoint:
    """One model on one engine on one machine."""

    id: str
    name: str
    node: str
    engine: str
    url: str
    model: ModelInfo
    api_key: str = ""
    tier: int | None = None
    aliases: list[str] = field(default_factory=list)
    drop_params: list[str] = field(default_factory=list)
    memory_gb: float | None = None
    inflight: int = 0
    cool_until: float = 0.0

    @property
    def context(self) -> int:
        """Usable context, or a small safe assumption. Never larger than what the model was trained for."""
        return self.model.context or min(ASSUMED_CONTEXT, self.model.context_max or ASSUMED_CONTEXT)

    @property
    def slots(self) -> int:
        return self.model.slots or 1

    @property
    def cooling(self) -> bool:
        return self.cool_until > time.monotonic()


@dataclass
class Node:
    name: str
    host: str
    config: dict[str, Any]
    local: bool = False
    online: bool = False
    misses: int = 0
    facts: dict[str, Any] = field(default_factory=dict)
    engines: list[EngineInfo] = field(default_factory=list)
    error: str = ""


def public_name(backend_id: str) -> str:
    """Short model name without the publisher or any local path."""
    name = re.split(r"[/\\]", backend_id.rstrip("/\\"))[-1]
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", name, flags=re.I) or "model"


class Registry:
    def __init__(self, cfg: dict[str, Any], key: str, session: aiohttp.ClientSession,
                 skip: frozenset[tuple[str, int]] = frozenset()) -> None:
        self.key, self.session = key, session
        self.skip = skip                          # (host, port) of model servers that something else takes care of
        self.cfg: dict[str, Any] = {}
        self.nodes: dict[str, Node] = {}
        self.endpoints: dict[str, Endpoint] = {}
        self._names: dict[str, list[Endpoint]] = {}
        self._memory = discovery.PortMemory()
        self.configure(cfg)

    def configure(self, cfg: dict[str, Any]) -> None:
        """Use these settings from here on. Machines that did not change keep what is known about them."""
        if cfg == self.cfg:
            return
        old, self.cfg, self.nodes = self.nodes, cfg, {}
        if cfg.get("scan_local", True):
            name = slug(str(cfg.get("name") or local_node_name()))
            self.nodes[name] = Node(name, "127.0.0.1", dict(cfg.get("local") or {}), local=True)
        for raw, entry in (cfg.get("nodes") or {}).items():
            if not isinstance(entry, dict) or not (entry.get("host") or entry.get("engines")):
                log.warning("node %s has no host, skipped", raw)
                continue
            node = Node(slug(raw), str(entry.get("host") or ""), entry)
            if node.name in self.nodes:
                log.warning("two machines are called %s, only the first is used", node.name)
                continue
            self.nodes[node.name] = node
        for name, node in self.nodes.items():
            before = old.get(name)
            if before and (before.host, before.config, before.local) == (node.host, node.config, node.local):
                self.nodes[name] = before
        self._rebuild()

    async def refresh(self) -> None:
        await asyncio.gather(*(self._refresh_node(n) for n in self.nodes.values()))
        self._rebuild()

    async def _refresh_node(self, node: Node) -> None:
        cfg = node.config
        ports = [int(p) for p in cfg.get("ports") or [*DEFAULT_PORTS, *(self.cfg.get("ports") or [])]]
        if node.local:
            ports = [p for p in ports if p != AGENT_PORT]
        found: list[EngineInfo] = []
        facts: dict[str, Any] = {}
        node.error = ""
        fixed = [e for e in cfg.get("engines") or [] if isinstance(e, dict) and e.get("url")]
        for entry, info in zip(fixed, await asyncio.gather(*(
                engines.identify(self.session, str(e["url"]), engine_key(e)) for e in fixed))):
            if info:
                found.append(info)
            else:
                log.debug("%s: nothing at %s", node.name, entry["url"])
        fixed_ports = {discovery.engine_port(str(e["url"])) for e in fixed}
        try:
            if node.local:
                facts = discovery.local_facts()
                found += await discovery.scan_ports(self.session, node.host, [p for p in ports if p not in fixed_ports],
                                                    memory=self._memory)
            elif node.host:
                facts, scanned = await discovery.scan_node(
                    self.session, node.host, [p for p in ports if p not in fixed_ports], self.key,
                    agent_port=int(cfg.get("agent_port") or AGENT_PORT), memory=self._memory)
                found += scanned
        except discovery.AgentError as e:
            node.error = str(e)
        if found or node.local or facts:
            node.online, node.misses = True, 0
            node.engines = [e for e in found if not self._skipped(e)]
            node.facts = {**facts, **({"memory_gb": cfg["memory_gb"]} if cfg.get("memory_gb") else {})}
        else:
            node.misses += 1
            if node.misses >= MISSES_BEFORE_OFFLINE or not node.engines or node.error:
                node.online, node.engines = False, []

    def _skipped(self, eng: EngineInfo) -> bool:
        return (urlsplit(eng.url).hostname, int(self._engine_label(eng))) in self.skip

    def _rebuild(self) -> None:
        old, new = self.endpoints, {}
        overrides = {str(k).lower(): v for k, v in (self.cfg.get("models") or {}).items() if isinstance(v, dict)}
        for node in self.nodes.values():
            keys = {str(e["url"]).rstrip("/"): engine_key(e) for e in node.config.get("engines") or []
                    if isinstance(e, dict) and e.get("url")}
            for eng in node.engines:
                for info in eng.models:
                    name = public_name(info.backend_id)
                    ep_id = f"{name}@{node.name}"
                    if ep_id in new:
                        ep_id = f"{ep_id}:{self._engine_label(eng)}"
                    if ep_id in new:
                        ep_id = f"{info.backend_id.replace('/', '--')}@{node.name}:{self._engine_label(eng)}"
                    o = {**overrides.get(name.lower(), {}), **overrides.get(ep_id.lower(), {})}
                    if o.get("hidden"):
                        continue
                    via_agent = "/engine/" in eng.url
                    ep = Endpoint(ep_id, name, node.name, eng.engine, eng.url, _with_overrides(info, o),
                                  api_key=self.key if via_agent else keys.get(eng.url, ""),
                                  tier=o.get("tier"), aliases=_as_list(o.get("alias")),
                                  drop_params=_as_list(o.get("drop_params")), memory_gb=node.facts.get("memory_gb"))
                    _carry_over(old.get(ep_id), ep)
                    new[ep_id] = ep
        names: dict[str, list[Endpoint]] = {}
        for ep in new.values():
            for n in dict.fromkeys(x.lower() for x in (ep.id, ep.name, ep.model.backend_id, *ep.aliases)):
                names.setdefault(n, []).append(ep)
        self.endpoints, self._names = new, names

    @staticmethod
    def _engine_label(eng: EngineInfo) -> str:
        return eng.url.rsplit("/", 1)[-1] if "/engine/" in eng.url else str(discovery.engine_port(eng.url))

    def resolve(self, requested: str) -> list[Endpoint]:
        """The user's own endpoints for a full id, a bare model name (any machine), or an alias."""
        want = requested.strip().lower()
        if want in self._names:
            return self._names[want]
        # Clients such as OpenCode send "provider/model".
        return self._names.get(want.split("/", 1)[1], []) if "/" in want else []

    def current(self, ep: Endpoint) -> Endpoint | None:
        """The endpoint that replaced `ep` in a refresh, if it is still there."""
        return self.endpoints.get(ep.id)


def _carry_over(old: Endpoint | None, new: Endpoint) -> None:
    """Requests in flight and cool-downs outlive a refresh."""
    if old:
        new.inflight, new.cool_until = old.inflight, old.cool_until


def _as_list(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else ([str(value)] if value else [])


def _with_overrides(info: ModelInfo, o: dict[str, Any]) -> ModelInfo:
    unknown = set(o) - OVERRIDE_KEYS
    if unknown:
        log.warning("unknown model setting(s) ignored: %s", ", ".join(sorted(unknown)))
    changed = {**info.__dict__}
    for key in ("context", "slots", "tools", "modalities"):
        if o.get(key) is not None:
            changed[key] = o[key]
    return ModelInfo(**changed)
