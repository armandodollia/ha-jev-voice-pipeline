"""Look for model servers on one machine: through its agent if it has one, and on the usual ports."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import platform
import sys
import time
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from . import engines
from .config import AGENT_PORT
from .engines import EngineInfo, Probe

NOT_AN_ENGINE_TTL_S = 600.0


class AgentError(RuntimeError):
    """The agent answered but cannot be used; the message says why."""


class PortMemory:
    """Remembers what answered on each port: other services, so they are not probed every refresh, and model servers,
    which are not gone when they are too busy to answer."""

    def __init__(self) -> None:
        self._until: dict[str, float] = {}
        self._engines: dict[str, EngineInfo] = {}
        self._silent: set[str] = set()

    def skip(self, url: str) -> bool:
        return self._until.get(url, 0.0) > time.monotonic()

    async def identify(self, session: aiohttp.ClientSession, url: str, api_key: str = "") -> EngineInfo | None:
        """The engine at `url`. One that takes too long is taken to be as it was, but not twice in a row."""
        try:
            found = await engines.identify(session, url, api_key)
        except TimeoutError:
            found = None if url in self._silent else self._engines.get(url)
            self._silent.add(url)
        else:
            self._silent.discard(url)
            if found:
                self._engines[url] = found
            else:
                self._engines.pop(url, None)
        if url not in self._engines:
            self._until[url] = time.monotonic() + NOT_AN_ENGINE_TTL_S
        return found


def base_url(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


async def port_open(host: str, port: int, timeout: float) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    return True


async def scan_ports(session: aiohttp.ClientSession, host: str, ports: list[int], *,
                     memory: PortMemory | None = None) -> list[EngineInfo]:
    connect_timeout = 0.5 if host in ("127.0.0.1", "localhost") else 2.0
    memory = memory or PortMemory()

    async def check(port: int) -> EngineInfo | None:
        url = base_url(host, port)
        if memory.skip(url):
            return None
        if not await port_open(host, port, connect_timeout):
            return None
        return await memory.identify(session, url)

    return [e for e in await asyncio.gather(*(check(p) for p in dict.fromkeys(ports))) if e]


async def read_agent(session: aiohttp.ClientSession, url: str, key: str) -> tuple[dict[str, Any], list[EngineInfo]] | None:
    """Node facts and engines from an agent, or None when there is no agent at `url`."""
    if await engines.agent_health(session, url) is None:
        return None
    reply = await Probe(session, url, key, timeout=15).get("/agent/v1/inventory")
    if reply.status in (401, 403):
        raise AgentError("the agent has a different cluster key")
    data = reply.obj()
    if data.get("protocol") != engines.PROTOCOL:
        raise AgentError(f"the agent speaks protocol {data.get('protocol')}, this router needs {engines.PROTOCOL}: update both")
    found = [EngineInfo.from_dict(e, f"{url}/engine/{e['id']}") for e in data.get("engines") or []
             if isinstance(e, dict) and e.get("id")]
    facts = data.get("node") or {}
    memory = facts.get("memory_gb")
    known = isinstance(memory, (int, float)) and not isinstance(memory, bool) and 0 < memory < math.inf
    return {**facts, "memory_gb": memory if known else None}, found


async def scan_node(session: aiohttp.ClientSession, host: str, ports: list[int], key: str, *,
                    agent_port: int = AGENT_PORT, memory: PortMemory | None = None) -> tuple[dict[str, Any], list[EngineInfo]]:
    """Everything one machine serves. Engines the agent already covers are not listed twice."""
    agent_url = base_url(host, agent_port)
    facts: dict[str, Any] = {}
    via_agent: list[EngineInfo] = []
    if await port_open(host, agent_port, 2.0):
        got = await read_agent(session, agent_url, key)
        if got:
            facts, via_agent = got
            facts["agent"] = True
    covered = {int(engine_label(e.url).split("-")[0]) for e in via_agent}
    direct = await scan_ports(session, host, [p for p in ports if p not in covered and p != agent_port], memory=memory)
    return facts, via_agent + direct


def engine_port(url: str) -> int:
    parts = urlsplit(url)
    return parts.port or (443 if parts.scheme == "https" else 80)


def engine_label(url: str) -> str:
    """How an engine is told apart from the others of its machine: by its port, or the name its agent has for it."""
    return url.rsplit("/", 1)[-1] if "/engine/" in url else str(engine_port(url))


def agent_names(urls: list[str]) -> dict[str, str]:
    """What an agent calls its engines: by port, plus a mark for those that share one under different paths."""
    ports = [engine_port(url) for url in urls]
    return {str(port) if ports.count(port) == 1 else f"{port}-{mark(url)}": url for port, url in zip(ports, urls)}


def mark(text: str) -> str:
    return hashlib.sha256(text.encode(errors="replace")).hexdigest()[:8]


def local_facts() -> dict[str, Any]:
    return {"os": {"darwin": "macos", "win32": "windows"}.get(sys.platform, "linux"),
            "arch": platform.machine(), "memory_gb": total_memory_gb()}


def total_memory_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in
                    ("total", "avail", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_ext")]

            st = MemoryStatus()
            st.length = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            total = st.total
        else:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None
    return round(total / 1024 ** 3, 1)
