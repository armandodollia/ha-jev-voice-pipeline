"""`gvs5h-router setup`: find the model server on this machine, write the settings, and get a first answer."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from . import config, gateway_files
from .config import ConfigError
from .gateway_files import GatewayError
from .registry import Endpoint, Node, Registry

PROMPT = "Say hello in one short sentence."
QUESTION = "Port or address of your model server, e.g. 9000 (Enter to stop): "


def server_url(typed: str) -> str:
    """The base URL behind a port, a host:port or a URL."""
    text = typed.strip().rstrip("/").removesuffix("/v1")
    url = text if "://" in text else f"http://127.0.0.1:{text}" if text.isdecimal() else f"http://{text}"
    try:
        parts = urlsplit(url)
        fits = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0 and (parts.port or "://" in text)
    except ValueError:                        # a port that is none
        fits = False
    if not fits:
        raise ConfigError(f"{typed.strip()!r} is not a port, a host:port or a URL")
    return url


def _with_server(cfg: dict[str, Any], url: str, key_file: str | None) -> dict[str, Any]:
    """The settings with this server in them once, and with its key file if one is given."""
    local = cfg.get("local") or {}
    engines = local.get("engines") or []
    before = next((e for e in engines if str(e.get("url")).rstrip("/") == url), {"url": url})
    entry = {**before, **({"api_key_file": str(Path(key_file).expanduser().absolute())} if key_file else {})}
    return {**cfg, "local": {**local, "engines": [*(e for e in engines if e is not before), entry]}}


async def _look(cfg: dict[str, Any]) -> tuple[Node, list[Endpoint]]:
    """This machine and its chat models. Other machines are not contacted."""
    async with aiohttp.ClientSession() as session:
        registry = Registry({**cfg, "scan_local": True, "nodes": {}}, "", session)
        await registry.refresh()
    return next(iter(registry.nodes.values())), [e for e in registry.endpoints.values() if e.model.kind == "chat"]


def _why_none(node: Node) -> str:
    """What was found instead of a chat model."""
    lines = []
    for eng in node.engines:
        if eng.state == "needs_key":
            lines.append(f"The server at {eng.url} wants a key, or not the one it was given. Put its key in a file and run:\n"
                         f"  gvs5h-router setup --server {eng.url} --server-key-file <that file>")
        else:
            lines.append(f"{eng.engine} at {eng.url} has no chat model to use" + (f": {eng.note}" if eng.note else "."))
    return "\n".join(lines) or "No model server answered."


async def _find(cfg: dict[str, Any], server: str | None, key_file: str | None,
                ask: Callable[[str], str] | None) -> tuple[dict[str, Any], list[Endpoint]]:
    """Settings that lead to a chat model, and the models. Asks for an address while there is none, if it can."""
    typed = server
    while True:
        try:
            tried = _with_server(cfg, server_url(typed), key_file) if typed else cfg
            node, models = await _look(tried)
            if models:
                return tried, models
            print(_why_none(node))
        except ConfigError as e:
            print(e)
        typed = ask(QUESTION).strip() if ask else ""
        if not typed:
            print("Run this again once a model server is ready. If it isn't found by itself, add --server <port or address>.")
            return cfg, []


async def run(scripts: Path, *, server: str | None = None, server_key_file: str | None = None, port: int | None = None,
              ask: Callable[[str], str] | None = None) -> int:
    print("Looking for model servers on this machine...")
    cfg, models = await _find(config.load(), server, server_key_file, ask)
    if not models:
        return 1
    print("Found " + ", ".join(sorted(e.id for e in models)))
    gw = gateway_files.prepare(scripts, port)
    config.ensure_key()
    config.save(cfg)
    print("Starting the gateway and asking for a first answer. This can take a while if the model has to load.")
    began = time.monotonic()
    try:
        async with gateway_files.running(gw):
            answer, model = await gateway_files.ask(gw, PROMPT)
    except GatewayError as e:
        print(f"The settings are written, but {e}")
        return 1
    print(f"{model} answered after {time.monotonic() - began:.0f} s: {answer or '(only thinking, no text)'}\n")
    print(f"It works. Start the gateway with:\n  {_quoted(sys.executable)} {_quoted(gw.program)}\n\n"
          f"Then use this in your apps:\n  Address: {gw.url}/v1\n  Key:     the text in {gw.key_file}\n  Model:   auto")
    return 0


def _quoted(path: str | Path) -> str:
    return f'"{path}"' if " " in str(path) else str(path)
