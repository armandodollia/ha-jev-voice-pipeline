"""Pairing between two people's machines: join codes, keys, and what the owner shares.

The friend's side keeps one file per open join code and one per pairing. The agent reads them on every
request, so deleting a file ends the pairing at once. The router's side keeps one key file per friend.
Neither side stores the other's secrets in cluster.json, and the cluster key is never part of this.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import json
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ConfigError, config_dir, digest, read_object, write_private

CODE_PREFIX = "gvs5h-join-"
CODE_TTL_S = 24 * 3600.0
DEFAULT_MAX_REQUESTS = 1

_ID_RE = re.compile(r"[0-9a-f]{8}")
_SECRET_RE = re.compile(r"[A-Za-z0-9_-]{32,128}", re.ASCII)
_HOST_RE = re.compile(r"(?=.{1,253}\Z)[a-z0-9]([a-z0-9-]{0,62})(\.[a-z0-9][a-z0-9-]{0,62})*", re.ASCII)


def valid_secret(value: Any) -> bool:
    return isinstance(value, str) and bool(_SECRET_RE.fullmatch(value))


# --- join code ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class JoinCode:
    host: str
    port: int
    id: str
    secret: str

    def encode(self) -> str:
        raw = json.dumps([self.host, self.port, self.id, self.secret], separators=(",", ":")).encode()
        return CODE_PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")

    @classmethod
    def decode(cls, text: str) -> "JoinCode":
        """Somebody else wrote this, so every part is checked before any of it is used."""
        body = "".join(text.split()).removeprefix(CODE_PREFIX)
        try:
            host, port, pid, secret = json.loads(base64.b64decode(body + "=" * (-len(body) % 4), altchars=b"-_", validate=True))
        except (ValueError, TypeError, RecursionError, binascii.Error) as e:
            raise ConfigError("this is not a complete join code") from e
        if not (isinstance(host, str) and _valid_host(host) and isinstance(port, int) and not isinstance(port, bool)
                and 0 < port < 65536 and isinstance(pid, str) and _ID_RE.fullmatch(pid) and valid_secret(secret)):
            raise ConfigError("this is not a valid join code")
        return cls(host, port, pid, secret)


def _valid_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return "%" not in host
    except ValueError:
        return bool(_HOST_RE.fullmatch(host))


# --- the friend's side: used by the agent and `gvs5h-router share` --------------------------------


def _codes() -> Path:
    return config_dir() / "sharing" / "codes"


def _pairings() -> Path:
    return config_dir() / "sharing" / "pairings"


def _settings_path() -> Path:
    return config_dir() / "sharing" / "settings.json"


def _all(folder: Path) -> list[dict[str, Any]]:
    found = [read_object(p) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []
    return [r for r in found if r and _ID_RE.fullmatch(str(r.get("id")))]


def _save(folder: Path, record: dict[str, Any]) -> None:
    write_private(folder / f"{record['id']}.json", json.dumps(record, indent=2) + "\n")


def create_code(host: str, port: int, name: str, models: list[dict[str, str]]) -> JoinCode:
    code = JoinCode(host, port, secrets.token_hex(4), secrets.token_urlsafe(32))
    _save(_codes(), {"id": code.id, "name": name, "secret_sha256": digest(code.secret),
                     "expires": time.time() + CODE_TTL_S, "models": models})
    return code


def _open_code(record: dict[str, Any] | None) -> bool:
    expires = (record or {}).get("expires")
    return isinstance(expires, (int, float)) and time.time() < expires <= time.time() + CODE_TTL_S


def redeem(pid: Any, secret: Any) -> str | None:
    """Swap a join code for a new key. None when it is wrong, expired or used: the caller does not say which."""
    if not (isinstance(pid, str) and _ID_RE.fullmatch(pid) and valid_secret(secret)):
        return None
    path = _codes() / f"{pid}.json"
    record = read_object(path)
    if not record or not hmac.compare_digest(digest(secret), str(record.get("secret_sha256"))) or not _open_code(record):
        return None
    try:
        path.unlink()                     # only one caller can delete it, so a code works once
    except FileNotFoundError:
        return None
    key = secrets.token_urlsafe(32)
    _save(_pairings(), {"id": pid, "name": record.get("name"), "key_sha256": digest(key), "created": time.time(),
                        "models": record.get("models")})
    return key


def find_pairing(key: str) -> dict[str, Any] | None:
    given = digest(key)
    return next((p for p in _all(_pairings()) if hmac.compare_digest(given, str(p.get("key_sha256")))), None)


def is_active(pid: str) -> bool:
    return (_pairings() / f"{pid}.json").is_file()


def pairings() -> list[dict[str, Any]]:
    return _all(_pairings())


def open_codes() -> list[dict[str, Any]]:
    for old in (r for r in _all(_codes()) if not _open_code(r)):
        (_codes() / f"{old['id']}.json").unlink(missing_ok=True)
    return _all(_codes())


def shared_models(record: dict[str, Any]) -> list[dict[str, str]]:
    """Models of one pairing: the name the other person sees, and the engine and model it stands for."""
    return [m for m in record.get("models") or [] if isinstance(m, dict) and all(
        isinstance(m.get(k), str) and m[k] for k in ("id", "url", "backend_id"))]


def update_models(target: str, models: list[dict[str, str]]) -> int:
    changed = 0
    for folder in (_codes(), _pairings()):
        for record in _matching(folder, target):
            _save(folder, {**record, "models": models})
            changed += 1
    return changed


def end(target: str) -> int:
    """Remove pairings and open codes by id or name. Their keys stop working with the next request."""
    ended = 0
    for folder in (_codes(), _pairings()):
        for record in _matching(folder, target):
            (folder / f"{record['id']}.json").unlink(missing_ok=True)
            ended += 1
    return ended


def _matching(folder: Path, target: str) -> list[dict[str, Any]]:
    want = target.strip().lower()
    return [r for r in _all(folder) if want in (r["id"], str(r.get("name") or "").lower())]


@dataclass(frozen=True)
class Limits:
    max_requests: int = DEFAULT_MAX_REQUESTS
    paused: bool = False


def limits() -> Limits:
    if not _settings_path().exists():
        return Limits()
    data = read_object(_settings_path())
    cap, paused = (data or {}).get("max_requests"), (data or {}).get("paused")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1 or not isinstance(paused, bool):
        return Limits(paused=True)        # damaged settings: share nothing rather than too much
    return Limits(cap, paused)


def set_limits(value: Limits) -> None:
    write_private(_settings_path(), json.dumps({"max_requests": value.max_requests, "paused": value.paused}) + "\n")


# --- the router's side ----------------------------------------------------------------------------


def _key_path(pairing: str) -> Path | None:
    # The id comes from cluster.json, which people edit by hand, and it becomes a file name.
    return config_dir() / "friend-keys" / f"{pairing}.key" if re.fullmatch(r"[0-9a-f]{16}", pairing) else None


def save_key(key: str) -> str:
    """Store a friend's key under a new id of our own. Ids chosen by a friend could overwrite another key."""
    pairing = secrets.token_hex(8)
    path = _key_path(pairing)
    assert path is not None
    write_private(path, key + "\n")
    return pairing


def load_key(pairing: str) -> str:
    """The key for one friend, or "" when there is none. Read for every request, so removal works at once."""
    path = _key_path(pairing)
    try:
        key = path.read_text(encoding="utf-8").strip() if path else ""
    except OSError:
        return ""
    return key if valid_secret(key) else ""


def forget_key(pairing: str) -> None:
    path = _key_path(pairing)
    if path:
        path.unlink(missing_ok=True)
