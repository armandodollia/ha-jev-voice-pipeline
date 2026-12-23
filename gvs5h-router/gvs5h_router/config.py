"""Private per-user settings: which machines to use, overrides, and the cluster key.

Everything here lives in the user's config directory, never in the repo.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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


# --- which settings there are, and what each may hold. Unknown ones are left alone. ---


def _is_text(value: Any) -> bool:
    return isinstance(value, str)


def _is_flag(value: Any) -> bool:
    return isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and _is_number(value)


def _is_port(value: Any) -> bool:
    return _is_count(int(value) if isinstance(value, str) and value.isdecimal() else value) and int(value) < 65536


def _is_url(value: Any) -> bool:
    try:
        parts = urlsplit(value) if _is_text(value) else None
        return parts is not None and parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0
    except ValueError:
        return False


def _is_texts(value: Any) -> bool:
    return isinstance(value, list) and all(map(_is_text, value))


def _is_text_or_texts(value: Any) -> bool:
    return _is_text(value) or _is_texts(value)


TEXT, FLAG, NUMBER, COUNT = (_is_text, "text"), (_is_flag, "true or false"), (_is_number, "a number above 0"), (_is_count, "a whole number above 0")
PORT, URL, TEXTS = (_is_port, "a port number"), (_is_url, "a URL such as http://192.168.1.5:8080"), (_is_texts, "a list of text")
TEXT_OR_TEXTS = (_is_text_or_texts, "text or a list of text")
MACHINE = {"host": TEXT, "ports": [PORT], "agent_port": PORT, "memory_gb": NUMBER, "engines": [{"url": URL, "api_key_file": TEXT}]}
MODEL = {"tier": COUNT, "context": COUNT, "slots": COUNT, "tools": FLAG, "modalities": TEXTS, "hidden": FLAG, "alias": TEXT_OR_TEXTS,
         "drop_params": TEXT_OR_TEXTS}
ANY_NAME = "*"
SETTINGS = {"name": TEXT, "scan_local": FLAG, "ports": [PORT], "never": TEXTS, "local": MACHINE, "nodes": {ANY_NAME: MACHINE}, "models": {ANY_NAME: MODEL}}


def check(value: Any, rule: Any, where: str = "") -> None:
    """Raises ConfigError, so that everything that reads the settings can count on their kind."""
    if isinstance(rule, tuple):
        fits, what = rule
        if not fits(value):
            raise ConfigError(f'"{where}" must be {what}')
        return
    if not isinstance(value, type(rule)):
        raise ConfigError(f'"{where}" must be a JSON {"object" if isinstance(rule, dict) else "list"}')
    for key, item in value.items() if isinstance(value, dict) else enumerate(value):
        inner = rule[0] if isinstance(rule, list) else rule.get(ANY_NAME) or rule.get(key)
        if inner is not None and not (item is None and isinstance(value, dict) and isinstance(inner, tuple)):     # null means not set
            check(item, inner, f"{where}.{key}" if where else str(key))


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
    try:
        check(cfg, SETTINGS)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None
    for key, kind in (("nodes", dict), ("models", dict), ("never", list), ("ports", list)):
        cfg[key] = cfg[key] if cfg.get(key) is not None else kind()
    cfg["scan_local"] = cfg.get("scan_local") is not False
    return cfg


def write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def read_key(path: Path) -> str:
    """A key that the user has in a file."""
    try:
        key = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        raise ConfigError(f"{path} is not plain text. Save it as UTF-8") from None
    if not key:
        raise ConfigError(f"{path} is empty")
    return key


def make_private(path: Path) -> None:
    """For a key that was there before. Windows has no such permissions, there the folder of the user protects it."""
    if os.name == "posix" and path.is_file() and path.stat().st_mode & 0o077:
        path.chmod(0o600)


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
    make_private(key_path())
    return key


def engine_key(entry: dict[str, Any]) -> str:
    """API key of one engine, from a file so the config itself holds no secrets."""
    path = str(entry.get("api_key_file") or "").strip()
    if not path:
        return ""
    try:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""
