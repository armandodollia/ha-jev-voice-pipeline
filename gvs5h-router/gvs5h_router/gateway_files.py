"""The gateway of this repo (scripts/gateway.py): its settings, its key, and a run of it to try them."""

from __future__ import annotations

import asyncio
import json
import secrets
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from . import discovery
from .config import ConfigError, write_private
from .selection import AUTO, AUTO_FAST

DEFAULT_PORT = 8090
START_S = 60.0
ANSWER_S = 600.0                              # the first request can load the model
EVERY_ADDRESS = {"0.0.0.0": "127.0.0.1", "::": "::1"}


class GatewayError(RuntimeError):
    """The gateway did not start or gave no answer; the message says why."""


@dataclass(frozen=True)
class Gateway:
    scripts: Path
    host: str
    port: int
    key: str = field(repr=False)

    @property
    def url(self) -> str:
        return discovery.base_url(self.host, self.port)

    @property
    def program(self) -> Path:
        return self.scripts / "gateway.py"

    @property
    def key_file(self) -> Path:
        return _key_file(self.scripts)


def _key_file(scripts: Path) -> Path:
    return scripts / "secrets" / "gateway-key.txt"


def find(folder: Path) -> Path:
    """The folder with gateway.py, from the repo or from the folder itself."""
    for scripts in (folder / "scripts", folder):
        if (scripts / "gateway.py").is_file():
            return scripts.resolve()
    raise ConfigError(f"no scripts/gateway.py in {folder.resolve()}. Run this in the cloned repo, or pass --gateway <its folder>")


def _settings(path: Path) -> dict[str, Any]:
    """The settings of a gateway that has no models of its own, or {} when there are none yet."""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(found, dict) or not found.get("only_added_machines"):
        raise ConfigError(f"{path} belongs to a gateway with models of its own, so it was left alone. "
                          "Use `gvs5h-router init` and `gvs5h-router nodes add` there")
    return found


def prepare(scripts: Path, port: int | None) -> Gateway:
    """Writes what is missing in the settings, and a key if there is none. What is already set stays, except for a new `port`."""
    path = scripts / "config.json"
    before = _settings(path)
    now = {"only_added_machines": True, "host": "127.0.0.1", **before, **({"port": port} if port else {})}
    if now != before:
        write_private(path, json.dumps(now, indent=2) + "\n")
    host = str(now["host"])
    return Gateway(scripts, EVERY_ADDRESS.get(host, host), int(now.get("port", DEFAULT_PORT)), _ensure_key(_key_file(scripts)))


def _ensure_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not key:
        key = secrets.token_urlsafe(32)
        write_private(path, key + "\n")
    return key


def _session(key: str, seconds: float) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=aiohttp.ClientTimeout(total=seconds))


async def _list(gw: Gateway, key: str) -> tuple[int, list[Any]]:
    """Status and rows of the model list, (0, []) when that is not what came back."""
    try:
        async with _session(key, 10) as session, session.get(f"{gw.url}/v1/models") as reply:
            return reply.status, (await reply.json())["data"] if reply.status == 200 else []
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError):
        return 0, []


async def _is_running(gw: Gateway) -> bool:
    """Whether this gateway listens on its port. It takes its own key and nothing else, a model server without a key takes both."""
    return (await _list(gw, ""))[0] == 401 and (await _list(gw, gw.key))[0] == 200


async def _start(gw: Gateway, output: Any) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(sys.executable, str(gw.program), cwd=gw.scripts,
                                                stdin=asyncio.subprocess.DEVNULL, stdout=output, stderr=output)


@asynccontextmanager
async def running(gw: Gateway) -> AsyncIterator[None]:
    """The gateway with at least one model. One that already runs is used and left running, otherwise it runs only in here."""
    if await discovery.port_open(gw.host, gw.port, 2.0):
        if not await _is_running(gw):
            raise GatewayError(f"port {gw.port} is used by another program. Pick a free one with --port")
        await _wait_for_models(gw)
        yield
        return
    with tempfile.TemporaryFile() as output:
        process = await _start(gw, output)
        try:
            await _wait_for_models(gw, process, output)
            yield
        finally:
            if process.returncode is None:
                process.terminate()
            await process.wait()


async def _has_models(gw: Gateway) -> bool:
    """Whether it found a model. The automatic choices are listed before that too."""
    return any(row.get("id") not in (AUTO, AUTO_FAST) for row in (await _list(gw, gw.key))[1])


async def _wait_for_models(gw: Gateway, process: asyncio.subprocess.Process | None = None, output: Any = None) -> None:
    deadline = time.monotonic() + START_S
    while not await _has_models(gw):
        if process and process.returncode is not None:
            output.seek(0)
            last = output.read().decode(errors="replace").strip().splitlines()[-1:]
            raise GatewayError(f"the gateway stopped: {last[0] if last else f'exit code {process.returncode}'}")
        if time.monotonic() > deadline:
            raise GatewayError(f"the gateway found no model within {START_S:.0f} seconds")
        await asyncio.sleep(0.3)


async def ask(gw: Gateway, prompt: str) -> tuple[str, str]:
    """An answer from the model `auto` picks, and which one that was."""
    body = {"model": "auto", "messages": [{"role": "user", "content": prompt}]}
    try:
        async with _session(gw.key, ANSWER_S) as session, session.post(f"{gw.url}/v1/chat/completions", json=body) as reply:
            text = await reply.text()
            if reply.status != 200:
                raise GatewayError(f"the test request failed with status {reply.status}: {text[:500]}")
            message = json.loads(text)["choices"][0]["message"]
            return str(message.get("content") or "").strip(), reply.headers.get("X-GVS5H-Served-Model", "")
    except asyncio.TimeoutError:
        raise GatewayError(f"no answer within {ANSWER_S / 60:.0f} minutes") from None
    except (aiohttp.ClientError, ValueError, LookupError, TypeError, AttributeError) as e:
        raise GatewayError(f"the test request failed: {type(e).__name__}: {e}") from e
