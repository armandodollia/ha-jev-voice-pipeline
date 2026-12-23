"""Live list of machines, engines and models, kept up to date by polling."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from . import discovery
from .config import AGENT_PORT, DEFAULT_PORTS, engine_key, local_node_name, slug
from .engines import EngineInfo, ModelInfo, settled

log = logging.getLogger("gvs5h_router")

ASSUMED_CONTEXT = 4096                    # used for routing when an engine does not say
OVERRIDE_KEYS = {"tier", "context", "slots", "tools", "modalities", "hidden", "alias", "drop_params"}


@dataclass
class State:
    """What the router itself knows about a model. It outlives every refresh."""

    inflight: int = 0
    cool_until: float = 0.0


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
    engine_busy: int = 0                      # requests its engine reports, for whichever model
    state: State = field(default_factory=State)

    @property
    def key(self) -> tuple[str, str]:
        """What it is, whatever it is called at the moment."""
        return self.url, self.model.backend_id

    @property
    def inflight(self) -> int:
        return self.state.inflight

    @property
    def busy(self) -> int:
        """Requests it may be working on, also when they didn't come from the router."""
        return max(self.inflight, 0 if self.model.loaded is False else self.engine_busy)

    @property
    def context(self) -> int:
        """Usable context, or a small safe assumption. Never larger than what the model was trained for."""
        return self.model.context or min(ASSUMED_CONTEXT, self.model.context_max or ASSUMED_CONTEXT)

    @property
    def slots(self) -> int:
        return self.model.slots or 1

    @property
    def cooling(self) -> bool:
        return self.state.cool_until > time.monotonic()


@dataclass
class Node:
    name: str
    host: str
    config: dict[str, Any]
    local: bool = False
    online: bool = False
    missed: set[str] = field(default_factory=set)      # urls of engines that are only listed because of the poll before
    busy: dict[tuple[str, str], int] = field(default_factory=dict)      # by url and engine, the last count of requests it gave
    facts: dict[str, Any] = field(default_factory=dict)
    engines: list[EngineInfo] = field(default_factory=list)
    error: str = ""


def public_name(backend_id: str) -> str:
    """Short model name without the publisher or any local path."""
    name = re.split(r"[/\\]", backend_id.rstrip("/\\"))[-1]
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", name, flags=re.I) or "model"


def _ids(node: str, models: list[tuple[str, str]]) -> list[str]:
    """An id for each (engine url, backend id) of a machine. It only depends on which models there are, not on the
    order they were found in, and never shows a local path."""
    def candidates(url: str, backend_id: str) -> tuple[str, ...]:
        name, label = public_name(backend_id), discovery.engine_label(url)
        full = backend_id.replace("/", "--") if re.fullmatch(r"[\w.-]+/[^/\\]+", backend_id) else name
        return (f"{name}@{node}", f"{name}@{node}:{label}", f"{full}@{node}:{label}",
                f"{name}-{discovery.mark(backend_id)}@{node}:{label}", f"{name}-{discovery.mark(f'{url} {backend_id}')}@{node}:{label}")

    options = [candidates(*m) for m in models]
    taken = [Counter(o[i].lower() for o in options) for i in range(len(options[0]) if options else 0)]
    return [next((c for c, count in zip(o, taken) if count[c.lower()] == 1), o[-1]) for o in options]


class Registry:
    def __init__(self, cfg: dict[str, Any], key: str, session: aiohttp.ClientSession,
                 skip: frozenset[tuple[str, int]] = frozenset()) -> None:
        self.key, self.session = key, session
        self.skip = skip                          # (host, port) of model servers that something else takes care of
        self.cfg: dict[str, Any] = {}
        self.nodes: dict[str, Node] = {}
        self.endpoints: dict[str, Endpoint] = {}
        self.looked = asyncio.Event()             # set once every machine was asked
        self._ids: dict[str, Endpoint] = {}
        self._names: dict[str, list[Endpoint]] = {}
        self._by_key: dict[tuple[str, str], Endpoint] = {}
        self._states: dict[tuple[str, str], State] = {}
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
            if not (entry.get("host") or entry.get("engines")):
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
        """Ask every machine. What one of them serves can be used as soon as it answers."""
        await asyncio.gather(*(self._refresh_node(n) for n in self.nodes.values()))
        self.looked.set()

    async def _refresh_node(self, node: Node) -> None:
        found: list[EngineInfo] = []
        facts: dict[str, Any] = {}
        node.error = ""
        before = {e.url: e for e in node.engines}
        self._memory.unsure -= before.keys()
        try:
            facts, found = await self._look_at(node)
        except discovery.AgentError as e:
            node.error = str(e)
        except Exception:                         # whatever one machine sends, the others go on
            log.exception("%s could not be read", node.name)
        awake = bool(found or node.local or facts)
        # One lost poll is not an outage, neither for a machine nor for one of its engines that is too busy to list its models.
        gone = before.keys() - {e.url for e in found if e.state != "unclear"} - node.missed
        kept = [] if node.error else [before[url] for url in before if url in gone and (url in self._memory.unsure or not awake)]
        node.missed = {e.url for e in kept}
        node.busy.update({(e.url, e.engine): e.busy for e in found if e.busy is not None})
        now = kept + [settled(e, before.get(e.url)) for e in found if e.url not in node.missed and not self._skipped(e)]
        node.engines = [replace(e, busy=node.busy.get((e.url, e.engine), 0)) for e in now]
        node.online = awake or bool(kept)
        if awake:
            node.facts = {**facts, **({"memory_gb": node.config["memory_gb"]} if node.config.get("memory_gb") else {})}
        self._rebuild()

    async def _look_at(self, node: Node) -> tuple[dict[str, Any], list[EngineInfo]]:
        cfg = node.config
        ports = [int(p) for p in cfg.get("ports") or [*DEFAULT_PORTS, *(self.cfg.get("ports") or [])]]
        if node.local:
            ports = [p for p in ports if p != AGENT_PORT]
        found: list[EngineInfo] = []
        facts: dict[str, Any] = {}
        fixed = [e for e in cfg.get("engines") or [] if e.get("url")]
        for entry, info in zip(fixed, await asyncio.gather(*(
                self._memory.look(self.session, str(e["url"]), engine_key(e)) for e in fixed))):
            if info:
                found.append(info)
            else:
                log.debug("%s: nothing at %s", node.name, entry["url"])
        fixed_ports = {discovery.engine_port(str(e["url"])) for e in fixed}
        rest = [p for p in ports if p not in fixed_ports]
        if node.local:
            facts = discovery.local_facts()
            found += await discovery.scan_ports(self.session, node.host, rest, memory=self._memory)
        elif node.host:
            facts, scanned = await discovery.scan_node(self.session, node.host, rest, self.key,
                                                       agent_port=int(cfg.get("agent_port") or AGENT_PORT), memory=self._memory)
            found += scanned
        return facts, found

    def _skipped(self, eng: EngineInfo) -> bool:
        return (urlsplit(eng.url).hostname, int(discovery.engine_label(eng.url).split("-")[0])) in self.skip

    def _rebuild(self) -> None:
        overrides = {str(k).lower(): v for k, v in (self.cfg.get("models") or {}).items()}
        endpoints: dict[str, Endpoint] = {}
        names: dict[str, list[Endpoint]] = {}
        for node in self.nodes.values():
            for short, ep in self._endpoints_of(node, overrides):
                endpoints[ep.id] = ep
                for n in dict.fromkeys(x.lower() for x in (short, ep.name, ep.model.backend_id, *ep.aliases) if x):
                    names.setdefault(n, []).append(ep)
        self.endpoints, self._names = endpoints, names
        self._ids = {ep_id.lower(): ep for ep_id, ep in endpoints.items()}
        self._by_key = {ep.key: ep for ep in endpoints.values()}
        self._states = {key: s for key, s in self._states.items() if key in self._by_key or s.inflight or s.cool_until > time.monotonic()}

    def _endpoints_of(self, node: Node, overrides: dict[str, dict[str, Any]]) -> Iterator[tuple[str, Endpoint]]:
        """Each model with the short `name@machine`, or "" when that would mean different models."""
        keys = {str(e["url"]).rstrip("/"): engine_key(e) for e in node.config.get("engines") or [] if e.get("url")}
        found = {(eng.url, m.backend_id): (eng, m) for eng in reversed(node.engines) for m in reversed(eng.models)}      # each once
        ids = _ids(node.name, list(found))
        same_name: dict[str, set[str]] = {}
        for _, info in found.values():
            same_name.setdefault(public_name(info.backend_id).lower(), set()).add(info.backend_id)
        for ep_id, (eng, info) in zip(ids, found.values()):
            name = public_name(info.backend_id)
            short = f"{name}@{node.name}"
            o = {k: v for n in (name, short, ep_id) for k, v in overrides.get(n.lower(), {}).items()}
            if o.get("hidden"):
                continue
            yield short if len(same_name[name.lower()]) == 1 else "", Endpoint(
                ep_id, name, node.name, eng.engine, eng.url, _with_overrides(info, o),
                api_key=self.key if "/engine/" in eng.url else keys.get(eng.url, ""),
                tier=o.get("tier"), aliases=_as_list(o.get("alias")), drop_params=_as_list(o.get("drop_params")),
                memory_gb=node.facts.get("memory_gb"), engine_busy=eng.busy,
                state=self._states.setdefault((eng.url, info.backend_id), State()))

    def still_has(self, ep: Endpoint) -> bool:
        return ep.key in self._by_key

    def resolve(self, requested: str) -> list[Endpoint]:
        """The user's own endpoints for a full id, a bare model name (any machine), or an alias."""
        want = requested.strip().lower()
        # Clients such as OpenCode send "provider/model".
        for name in (want, want.split("/", 1)[1]) if "/" in want else (want,):
            if name in self._ids:
                return [self._ids[name]]
            if name in self._names:
                return self._names[name]
        return []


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
