"""The gateway of this repo (scripts/gateway.py): its settings, its key, and a run of it to try them."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import signal
import socket
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from . import discovery
from .config import PORT, TEXT, ConfigError, check, make_private, read_key, write_private
from .registry import Endpoint
from .selection import AUTO

DEFAULT_HOST, DEFAULT_PORT = "0.0.0.0", 8090            # what gateway.py does without these settings
START_S = 60.0
ANSWER_S = 600.0                              # the first request can load the model
STOP_S = 5.0
EVERY_ADDRESS = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}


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
    if not isinstance(found, dict):
        raise ConfigError(f"{path} must hold a JSON object")
    if not found.get("only_added_machines"):
        raise ConfigError(f"{path} belongs to a gateway with models of its own, so it was left alone. "
                          "Use `gvs5h-router init` and `gvs5h-router nodes add` there")
    return found


@dataclass(frozen=True)
class Plan:
    """What the gateway's files will be. What is already set stays, except for a new port."""

    scripts: Path
    port: int | None

    @property
    def settings(self) -> dict[str, Any]:
        """From the file as it is now."""
        found = _settings(self.scripts / "config.json") or {"only_added_machines": True, "host": "127.0.0.1"}
        for given in (found, {**found, **({} if self.port is None else {"port": self.port})}):
            check(given.get("host", DEFAULT_HOST), TEXT, "host")
            check(given.get("port", DEFAULT_PORT), PORT, "port")
        return given

    @property
    def gateway(self) -> Gateway:
        """With the key it has now, "" if there is none."""
        settings, key_file = self.settings, _key_file(self.scripts)
        host = str(settings.get("host", DEFAULT_HOST))
        return Gateway(self.scripts, EVERY_ADDRESS.get(host, host), int(settings.get("port", DEFAULT_PORT)),
                       read_key(key_file) if key_file.is_file() and key_file.stat().st_size else "")

    async def is_running(self) -> bool:
        """Whether the gateway runs already. Raises when it does not and could not listen on its address either."""
        if await is_running(self.gateway):
            return True
        host, port = self.settings.get("host", DEFAULT_HOST), self.gateway.port
        try:
            server = await asyncio.get_running_loop().create_server(asyncio.Protocol, host, port)
        except (OSError, ValueError) as e:
            raise ConfigError(f"the gateway cannot listen on {host!r}, port {port}: {e}") from e
        server.close()
        await server.wait_closed()
        return False

    def write(self) -> None:
        settings, path, key_file = self.settings, self.scripts / "config.json", _key_file(self.scripts)
        if settings != _settings(path):
            write_private(path, _text(settings))
        if not self.gateway.key:
            write_private(key_file, secrets.token_urlsafe(32) + "\n")
        make_private(key_file)


def _text(settings: dict[str, Any]) -> str:
    return json.dumps(settings, indent=2) + "\n"


async def _reply(gw: Gateway, path: str, key: str = "") -> tuple[int, Any]:
    """Status and JSON of a GET, (0, None) when that is not what came back. Follows no redirect, that could take the key elsewhere."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session, \
                session.get(gw.url + path, headers=headers, allow_redirects=False) as reply:
            return reply.status, await reply.json()
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
        return 0, None


async def _models(gw: Gateway) -> set[str]:
    """The names in the gateway's model list."""
    _, listed = await _reply(gw, "/v1/models", gw.key)
    rows = listed.get("data") if isinstance(listed, dict) else None
    return {str(row.get("id")) for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict)}


async def is_running(gw: Gateway) -> bool:
    """Whether this gateway listens on its port already. Raises when another program does. That one never gets the key: only
    a gateway has this health page, and only then the key is tried."""
    if not await discovery.port_open(gw.host, gw.port, 2.0):
        return False
    status, health = await _reply(gw, "/health")
    if gw.key and status == 200 and isinstance(health, dict) and "tier_4090" in health and AUTO in await _models(gw):
        return True
    raise ConfigError(f"port {gw.port} is used by another program. Pick a free one with --port")


@contextmanager
def _ends_when_told() -> Iterator[None]:
    """SIGTERM ends us the way Ctrl-C does, so that nothing we started stays behind. Windows has no such signal."""
    task, loop = asyncio.current_task(), asyncio.get_running_loop()
    if sys.platform == "win32" or task is None:
        yield
        return
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        yield
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


async def _stop(process: asyncio.subprocess.Process) -> None:
    """Ends it, by force when it takes too long or when we are told to hurry."""
    with suppress(ProcessLookupError, PermissionError):      # it ended by itself in the meantime
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), STOP_S)
    except (asyncio.TimeoutError, asyncio.CancelledError) as e:
        with suppress(ProcessLookupError, PermissionError):
            process.kill()
        await process.wait()
        if isinstance(e, asyncio.CancelledError):
            raise


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@asynccontextmanager
async def trial(plan: Plan, settings: dict[str, Any], cluster: dict[str, Any], model: str) -> AsyncIterator[Gateway]:
    """The gateway with these settings once it lists `model`. It has a folder and a port of its own and only looks at this machine, so
    it changes nothing, contacts no other machine and leaves a gateway that already runs alone."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, _ends_when_told():
        home = Path(folder)
        gw = Gateway(plan.scripts, "127.0.0.1", _free_port(), secrets.token_urlsafe(32))
        write_private(home / "config.json", _text({**settings, "host": gw.host, "port": gw.port}))
        write_private(_key_file(home), gw.key + "\n")
        write_private(home / "cluster.json", _text({**cluster, "nodes": {}}))
        with (home / "output.txt").open("w+b") as output:
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(gw.program), env={**os.environ, "GATEWAY_HOME": folder, "GVS5H_ROUTER_HOME": folder},
                stdin=asyncio.subprocess.DEVNULL, stdout=output, stderr=output)
            try:
                await _wait_for(gw, model, process, home / "output.txt")
                yield gw
            finally:
                await _stop(process)


async def _wait_for(gw: Gateway, model: str, process: asyncio.subprocess.Process, output: Path) -> None:
    deadline = time.monotonic() + START_S
    while model not in await _models(gw):
        if process.returncode is not None:
            last = output.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            raise GatewayError(f"the gateway stopped: {last[0] if last else f'exit code {process.returncode}'}")
        if time.monotonic() > deadline:
            raise GatewayError(f"the gateway did not find {model} within {START_S:.0f} seconds")
        await asyncio.sleep(0.3)


def question(prompt: str, model: str = AUTO) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": prompt}]}


def _answer(text: str) -> str:
    """The text of the reply, or "" when it has none."""
    try:
        content = json.loads(text)["choices"][0]["message"]["content"]
    except (ValueError, LookupError, TypeError):
        return ""
    return content.strip() if isinstance(content, str) else ""


async def ask(gw: Gateway, model: Endpoint, prompt: str) -> str:
    """The answer of this model through the gateway."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=ANSWER_S)) as session, \
                session.post(f"{gw.url}/v1/chat/completions", json=question(prompt, model.id), allow_redirects=False,
                             headers={"Authorization": f"Bearer {gw.key}"}) as reply:
            status, text = reply.status, await reply.text()
    except asyncio.TimeoutError:
        raise GatewayError(f"no answer came within {ANSWER_S / 60:.0f} minutes") from None
    except (aiohttp.ClientError, ValueError) as e:
        raise GatewayError(f"the test request failed: {type(e).__name__}") from e
    if status != 200:
        for key in filter(None, (gw.key, model.api_key)):      # some servers repeat the key they were given
            text = text.replace(key, "(key)")
        raise GatewayError(f"the test request failed with status {status}: {text[:500]}")
    if not (answer := _answer(text)):
        raise GatewayError(f"{model.id} gave no text as an answer")
    return answer
