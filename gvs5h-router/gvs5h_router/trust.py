"""Decides whether a request may go to a friend's machine. When in doubt it is private.

`label_for` gives every request one label when it arrives. The label is checked when models are chosen and
again right before sending, and it does not change when another machine has to take over.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .registry import Endpoint
from .toolcalls import same_form

log = logging.getLogger("gvs5h_router")

SHARE_HEADER = "X-GVS5H-Share"
SHARE_VALUE = "friends"
# Clients name their chat in one of these. Same list as scripts/gateway.py in this repo.
SESSION_HEADERS = ("x-session-id", "x-basalt-session-id", "x-llm-flow-id", "x-claude-code-session-id",
                   "x-session-affinity", "x-grok-conv-id", "x-grok-session-id")
KEEP_SESSIONS_S = 180 * 86400.0
TOUCH_S = 86400.0
LOCKED_S = 0.25           # every request waits while the file is locked
MAX_CHATS = MAX_TRANSCRIPTS = 4096


class PrivateRequest(Exception):
    """The request is private and only a friend's machine could take it. The message is shown to the user."""


@dataclass(frozen=True)
class Label:
    """Private unless said otherwise. `only` narrows a shareable request to the friends who may get it."""

    shareable: bool = False
    reason: str = "it is not marked as shareable"
    only: frozenset[str] | None = None    # pairing ids, None = any friend

    def allows(self, ep: Endpoint) -> bool:
        if not ep.friend:
            return True
        return self.shareable is True and bool(ep.pairing) and (self.only is None or ep.pairing in self.only)


PRIVATE = Label()


class Sessions:
    """Remembers which chats had a private turn, across restarts. Holds hashes of session ids and no text.

    That a chat was shareable so far is only remembered while the router runs. A private turn that could not be saved can
    then never be forgotten in favour of an older "shareable". Ids that came on one request name one chat: a private turn
    under one of them counts for all.
    """

    def __init__(self, path: Path, limit: int = MAX_CHATS) -> None:
        self.path = path
        self.limit = limit
        self.failed = False               # once a turn could not be saved, nothing is shared until a restart
        self._shared: OrderedDict[str, set[str]] = OrderedDict()      # id -> all ids of that chat
        self._unsaved: set[str] = set()
        self._db: sqlite3.Connection | None = None

    def _open(self) -> sqlite3.Connection:
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=LOCKED_S, isolation_level=None)
            db.execute("CREATE TABLE IF NOT EXISTS private_sessions (id TEXT PRIMARY KEY, seen REAL NOT NULL)")
            db.execute("DELETE FROM private_sessions WHERE seen < ?", (time.time() - KEEP_SESSIONS_S,))
            self._db = db
        return self._db

    def close(self) -> None:
        try:
            self._save()
        except (sqlite3.Error, OSError) as e:
            log.error("%d private sessions could not be saved in %s: %s", len(self._unsaved), self.path, e)
        if self._db is not None:
            self._db.close()
            self._db = None

    def is_private(self, ids: Iterable[str]) -> bool | None:
        """True after a private turn, False when every turn was shareable, None when the chat is new to us."""
        hashes = [_hash(i) for i in ids]
        if any(self._seen(h) for h in hashes):
            return True
        return False if all(h in self._shared for h in hashes) else None

    def record(self, ids: Iterable[str], private: bool) -> None:
        """A chat never goes back from private to shareable."""
        chat = {_hash(i) for i in ids}
        for h in list(chat):
            chat |= self._shared.get(h, set())
        for h in chat:
            self._shared.pop(h, None)
        if private:
            self._unsaved |= chat
            if not self.failed:
                self._save()
            return
        self._shared.update(dict.fromkeys(chat, chat))
        while len(self._shared) > self.limit:
            for h in next(iter(self._shared.values())):
                self._shared.pop(h, None)

    def _save(self) -> None:
        for h in list(self._unsaved):
            if (self._seen(h) or 0) < time.time() - TOUCH_S:
                self._open().execute("INSERT OR REPLACE INTO private_sessions VALUES (?, ?)", (h, time.time()))
            self._unsaved.discard(h)

    def _seen(self, h: str) -> float | None:
        row = self._open().execute("SELECT seen FROM private_sessions WHERE id = ?", (h,)).fetchone()
        return row[0] if row else None


class Transcripts:
    """Hashes of whole chats that one friend already has: what we sent, plus the reply they gave.

    A client without a session id resends the chat on each turn. When everything up to the last reply is
    what this friend received and answered, sending it again tells them nothing new.
    """

    def __init__(self, limit: int = MAX_TRANSCRIPTS) -> None:
        self.limit = limit
        self._seen: OrderedDict[str, None] = OrderedDict()

    def add(self, pairing: str, messages: list[dict[str, Any]], reply: dict[str, Any]) -> None:
        answer = {"role": "assistant", "content": reply["content"].strip()}
        if reply.get("tool_calls"):
            answer["tool_calls"] = reply["tool_calls"]
        self._seen[self._key(pairing, [*messages, answer])] = None
        while len(self._seen) > self.limit:
            self._seen.popitem(last=False)

    def holders(self, messages: list[dict[str, Any]], pairings: Iterable[str]) -> frozenset[str]:
        """Friends who already have everything up to and including the last reply."""
        last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
        return frozenset(p for p in pairings if last >= 0 and self._key(p, messages[:last + 1]) in self._seen)

    @staticmethod
    def _key(pairing: str, messages: list[dict[str, Any]]) -> str:
        return _hash(json.dumps([pairing, [same_form(m) for m in messages]], sort_keys=True))


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def session_ids(headers: Mapping[str, str]) -> list[str]:
    """Every session id on the request. With several, one private chat among them makes the request private."""
    found = (v.strip() for name in SESSION_HEADERS for v in headers.getall(name, []))  # type: ignore[attr-defined]
    return list(dict.fromkeys(v for v in found if v))


def _marked(headers: Mapping[str, str], names_friend: bool) -> Label:
    values = headers.getall(SHARE_HEADER, [])  # type: ignore[attr-defined]
    if values:
        # A header we cannot read is a private request, even with a client key that shares by default.
        clear = all(v.strip().lower() == SHARE_VALUE for v in values)
        return Label(True, "") if clear else Label(False, f"its {SHARE_HEADER} header is not '{SHARE_VALUE}'")
    return Label(True, "") if names_friend else PRIVATE


def _may_hold_replies(body: dict[str, Any], kind: str) -> bool:
    """Whether the request carries earlier turns. Anything we cannot read counts as yes."""
    if kind == "embedding":
        return False
    messages = body.get("messages")
    return not isinstance(messages, list) or any(
        not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user") for m in messages)


def label_for(headers: Mapping[str, str], body: dict[str, Any], kind: str, *, names_friend: bool,
              outgoing: dict[str, Any] | None, sessions: Sessions, transcripts: Transcripts,
              pairings: Iterable[str]) -> Label:
    """The one label of a request. `outgoing` is what a friend would receive, or None when nothing may be sent."""
    ids = session_ids(headers)
    label = _marked(headers, names_friend)
    try:
        if sessions.failed:
            sessions.record(ids, True)
            return Label(False, "the router cannot use its session memory")
        known = sessions.is_private(ids) if ids else None
        if label.shareable and known:
            label = Label(False, "this session had a private turn, so all of it stays private. Start a new session to share")
        elif label.shareable and known is None and _may_hold_replies(body, kind):
            holders = transcripts.holders(outgoing["messages"], pairings) if outgoing and kind == "chat" else frozenset()
            label = Label(True, "", holders) if holders else Label(
                False, "it holds earlier replies, and the router cannot tell that all of them were shareable. "
                       "Start a new chat")
        if ids:
            sessions.record(ids, not label.shareable)
    except (sqlite3.Error, OSError) as e:
        sessions.failed = True
        sessions.record(ids, True)
        log.error("session memory %s cannot be used, so nothing is shared: %s", sessions.path, e)
        return Label(False, "the router cannot use its session memory")
    return label
