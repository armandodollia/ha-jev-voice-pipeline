"""`gvs5h-router setup`: find the model server on this machine, write the settings, and get a first answer."""

from __future__ import annotations

import os
import shlex
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from . import config, gateway_files
from .config import ConfigError
from .engines import EngineInfo
from .gateway_files import GatewayError
from .registry import Endpoint, Registry
from .selection import NoModel, need_of, rank

PROMPT = "Say hello in one short sentence."
QUESTION = "Port or address of your model server, e.g. 9000 (Enter to stop): "


@dataclass(frozen=True)
class Server:
    """A model server that the user named."""

    url: str
    key_file: str | None = None

    def added_to(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """The settings with this server in them once, and with its key file if one is given."""
        local = cfg.get("local") or {}
        engines = local.get("engines") or []
        before = next((e for e in engines if str(e.get("url")).rstrip("/") == self.url), {"url": self.url})
        entry = {**before, **({"api_key_file": str(Path(self.key_file).expanduser().absolute())} if self.key_file else {})}
        return {**cfg, "local": {**local, "engines": [*(e for e in engines if e is not before), entry]}}


def server_url(typed: str) -> str:
    """The base URL behind a port, a host:port or a URL. What was typed may hold a key, so no message repeats it."""
    text = typed.strip().rstrip("/").removesuffix("/v1")
    url = text if "://" in text else f"http://127.0.0.1:{text}" if text.isdecimal() else f"http://{text}"
    try:
        parts = urlsplit(url)
        fits = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0 and (parts.port or "://" in text)
    except ValueError:                        # a port that is none
        fits = False
    if fits and (parts.username or parts.password or parts.query or parts.fragment):
        raise ConfigError("The address must not hold a name, a password or anything after ? or #. Put a key in a file and use --server-key-file")
    if not fits:
        raise ConfigError("That is not a port, a host:port or a URL")
    return url


async def _look(cfg: dict[str, Any], server: Server | None) -> tuple[list[EngineInfo], list[Endpoint]]:
    """The model servers on this machine, or only the named one, and their chat models with the best first. Other machines
    are not contacted."""
    async with aiohttp.ClientSession() as session:
        registry = Registry({**cfg, "nodes": {}}, "", session)
        await registry.refresh()
    wanted = [e for node in registry.nodes.values() for e in node.engines if not server or e.url == server.url]
    urls = {e.url for e in wanted}
    try:
        return wanted, rank([m for m in registry.endpoints.values() if m.url in urls and m.model.kind == "chat"],
                            need_of(gateway_files.question(PROMPT)))[0]
    except NoModel:
        return wanted, []


def _without_secrets(url: str) -> str:
    """The address without what may be a key."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}{parts.path}"


def _why_none(engines: list[EngineInfo]) -> str:
    """What was found instead of a chat model."""
    lines = []
    for eng in engines:
        url = _without_secrets(eng.url)
        if eng.state == "needs_key":
            lines.append(f"The server at {url} wants a key, or not the one it was given. Put its key in a file and run:\n"
                         f"  gvs5h-router setup --server {url} --server-key-file <that file>")
        elif eng.state == "loading":
            lines.append(f"{eng.engine} at {url} is still loading its model. Try again in a moment.")
        else:
            lines.append(f"{eng.engine} at {url} has no chat model to use" + (f": {eng.note}" if eng.note else "."))
    return "\n".join(lines) or "No model server answered."


async def _find(cfg: dict[str, Any], typed: str | None, key_file: str | None,
                ask: Callable[[str], str] | None) -> tuple[Server | None, list[Endpoint]]:
    """The server that was named, if any, and the chat models. Asks for an address while there is none, if it can."""
    while True:
        try:
            server = Server(server_url(typed), key_file) if typed else None
            engines, models = await _look(server.added_to(cfg) if server else cfg, server)
            if models:
                return server, models
            print(_why_none(engines))
        except ConfigError as e:
            print(e)
        typed, key_file = ask(QUESTION).strip() if ask else "", None      # the key was for the address before
        if not typed:
            print("Run this again once a model server is ready. If it isn't found by itself, add --server <port or address>.")
            return None, []


async def run(scripts: Path, *, server: str | None = None, server_key_file: str | None = None, port: int | None = None,
              ask: Callable[[str], str] | None = None) -> int:
    cfg, plan = config.load(), gateway_files.Plan(scripts, port)
    if server_key_file:
        config.read_key(Path(server_key_file).expanduser())
    await plan.is_running()                             # before any question: raises when the gateway could not start
    if not cfg["scan_local"]:
        raise ConfigError(f'"scan_local" is false in {config.config_path()}, so the gateway does not look for models on this machine. '
                          "Set it to true and run this again")
    print("Looking for model servers on this machine...")
    named, models = await _find(cfg, server, server_key_file, ask)
    if not models:
        return 1
    print("Found " + ", ".join(sorted(m.id for m in models)))
    print("Asking for a first answer through the gateway. This can take a while if the model has to load.")
    settings, before = plan.settings, config.load()     # read again, because the question may have been open for a while
    cluster = named.added_to(before) if named else before
    began = time.monotonic()
    try:
        async with gateway_files.trial(plan, settings, cluster, models[0].id) as tried:
            answer = await gateway_files.ask(tried, models[0], PROMPT)
        print(f"{models[0].id} answered after {time.monotonic() - began:.0f} s: {answer}\n")
        # Nothing that can wait, such as a print to a paused terminal, comes between these checks and the writes.
        runs = await plan.is_running()
        if (plan.settings, config.load()) != (settings, before):
            raise GatewayError("the settings were edited in the meantime. Run this again to try the new ones")
    except GatewayError as e:
        print(f"Nothing was changed, because {e}")
        return 1
    plan.write()
    config.ensure_key()
    if named:
        config.save(cluster)
    gw = plan.gateway
    print("It works. " + ("The gateway is already running. It uses new settings for model servers within a minute."
                          if runs else f"Start the gateway with:\n  {_command(sys.executable, gw.program)}"))
    print(f"\nThen use this in your apps:\n  Address: {gw.url}/v1\n  Key:     the text in {gw.key_file}\n  Model:   auto")
    return 0


def _command(*parts: str | Path) -> str:
    """For the shell it is printed in. Git Bash on Windows (it sets MSYSTEM) drops backslashes."""
    if os.name == "nt" and "MSYSTEM" not in os.environ:
        words = [f'"{part}"' if " " in str(part) else str(part) for part in parts]
        return " ".join(words) + ("    (in PowerShell, put & in front)" if words[0].startswith('"') else "")
    return " ".join(shlex.quote(Path(part).as_posix()) for part in parts)
