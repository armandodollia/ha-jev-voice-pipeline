"""Private per-user settings: which machines to use, overrides, and the cluster key.

Everything here lives in the user's config directory, never in the repo.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import sys
from pathlib import Path
from typing import Any

GATEWAY_PORT = 8790
AGENT_PORT = 8791

# Default ports of the engines we know. The port only says where to look: engines are recognised by
# their replies, because several of them share 8000 and 8080.
DEFAULT_PORTS = (11434, 1234, 8080, 8081, 8000, 8001, 30000, 8095, 5000, 5001, 1337, 12434, 23333)


class ConfigError(ValueError):
    """The config file cannot be used; the message says why."""


def config_dir() -> Path:
    env = os.environ.get("GVS5H_ROUTER_HOME", "").strip()
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "gvs5h-router"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "gvs5h-router"


def config_path() -> Path:
    return config_dir() / "cluster.json"


def key_path() -> Path:
    return config_dir() / "cluster.key"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-.") or "node"


def local_node_name() -> str:
    return slug(socket.gethostname().split(".")[0])


def load() -> dict[str, Any]:
    path = config_path()
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        cfg = {}
    except ValueError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path} must hold a JSON object")
    for key, kind in (("nodes", dict), ("models", dict), ("never", list), ("ports", list)):
        if key in cfg and not isinstance(cfg[key], kind):
            raise ConfigError(f'{path}: "{key}" must be a JSON {"object" if kind is dict else "list"}')
        cfg.setdefault(key, kind())
    cfg.setdefault("scan_local", True)
    return cfg


def write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def save(cfg: dict[str, Any]) -> None:
    write_private(config_path(), json.dumps(cfg, indent=2) + "\n")


def load_key() -> str:
    env = os.environ.get("GVS5H_ROUTER_KEY", "").strip()
    if env:
        return env
    try:
        return key_path().read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def ensure_key(value: str | None = None) -> str:
    """Store `value` as the cluster key, or keep the current one, or make a new one."""
    key = (value or "").strip() or load_key() or secrets.token_urlsafe(32)
    if key != load_key():
        write_private(key_path(), key + "\n")
    return key


def engine_key(entry: dict[str, Any]) -> str:
    """API key of one engine, from a file so the config itself holds no secrets."""
    path = str(entry.get("api_key_file") or "").strip()
    if not path:
        return ""
    try:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def digest(secret: str) -> str:
    """How secrets of others are stored. They are long and random, so a plain hash is enough."""
    return hashlib.sha256(secret.encode("utf-8", "surrogateescape")).hexdigest()


def read_object(path: Path) -> dict[str, Any] | None:
    """A JSON object from a private file, or None when it is missing or damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# --- client keys: let an app use the router without holding the cluster key -----------------------


def clients_path() -> Path:
    return config_dir() / "clients.json"


def load_clients() -> dict[str, dict[str, Any]]:
    return {n: c for n, c in (read_object(clients_path()) or {}).items() if isinstance(c, dict) and c.get("key_sha256")}


def save_clients(clients: dict[str, dict[str, Any]]) -> None:
    write_private(clients_path(), json.dumps(clients, indent=2) + "\n")


def find_client(key: str) -> dict[str, Any] | None:
    """The client this key belongs to. Read from disk each time, so a removed key stops working at once."""
    given = digest(key)
    return next((c for c in load_clients().values() if hmac.compare_digest(given, str(c["key_sha256"]))), None)
