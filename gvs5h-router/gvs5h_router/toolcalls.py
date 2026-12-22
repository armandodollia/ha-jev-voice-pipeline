"""Tool calls between two people's machines. They are passed on as text and never run by the router or an agent.

A model can only ask for a tool. The app that sent the request decides whether to run it, on its own machine.
Everything here is rebuilt from known fields, and a reply can only ask for a tool that the app offered.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

MAX_CALLS = 64                            # in one reply

_NAME_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}", re.ASCII)
_CALL_ID_RE = re.compile(r"[A-Za-z0-9_.:|+/=-]{1,256}", re.ASCII)


def text(value: Any) -> str:
    """A string that can be encoded, or "" for anything else."""
    return value.encode("utf-8", "replace").decode() if isinstance(value, str) else ""


# --- requests -------------------------------------------------------------------------------------


def offered(tools: Any) -> list[dict[str, Any]]:
    """The functions an app offers to run itself. Tools that would run on the model's machine are left out."""
    out = []
    for tool in tools if isinstance(tools, list) else []:
        function = tool.get("function") if isinstance(tool, dict) and tool.get("type") == "function" else None
        if not isinstance(function, dict) or not _is_name(function.get("name")):
            continue
        kept: dict[str, Any] = {"name": function["name"]}
        for key, kind in (("description", str), ("parameters", dict), ("strict", bool)):
            if isinstance(function.get(key), kind):
                kept[key] = function[key]
        out.append({"type": "function", "function": kept})
    return out


def names(body: dict[str, Any]) -> frozenset[str]:
    return frozenset(t["function"]["name"] for t in body.get("tools") or [])


def choice(value: Any, known: frozenset[str]) -> Any:
    """A `tool_choice` that fits the tools that are sent, or None to leave it out."""
    if isinstance(value, str):
        return value if value in ("auto", "none", "required") else None
    function = value.get("function") if isinstance(value, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    return {"type": "function", "function": {"name": name}} if isinstance(name, str) and name in known else None


def earlier_calls(value: Any) -> list[dict[str, Any]] | None:
    """Tool calls in an earlier reply of the chat, or None when they are malformed."""
    if not isinstance(value, list):
        return None
    out = []
    for call in value:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not _is_name(function.get("name")) or not isinstance(call.get("id"), str) \
                or not isinstance(function.get("arguments"), str):
            return None
        out.append(_call(call["id"], function["name"], function["arguments"]))
    return out


def same_form(message: dict[str, Any]) -> dict[str, Any]:
    """The message with the spacing of tool arguments evened out, for comparing chats. Any other change still shows."""
    if not message.get("tool_calls"):
        return message
    return {**message, "tool_calls": [[c["id"], c["function"]["name"], _parsed(c["function"]["arguments"])]
                                      for c in message["tool_calls"]]}


def _parsed(arguments: str) -> Any:
    try:                                  # pairs and number text are kept, so repeated keys and digits count too
        return json.loads(arguments, object_pairs_hook=lambda pairs: {"object": pairs}, parse_float=lambda n: {"number": n})
    except (ValueError, RecursionError):
        return {"text": arguments}


# --- replies --------------------------------------------------------------------------------------


@dataclass
class _Open:
    """A call that is still arriving."""

    raw_id: Any = None
    waiting: str = ""                     # arguments that came before the name
    call: dict[str, Any] | None = None
    dropped: bool = False


class Calls:
    """Collects the tool calls of one reply, piece by piece. `calls` holds what the app may see so far."""

    def __init__(self, allowed: frozenset[str]) -> None:
        self.allowed = allowed
        self.calls: list[dict[str, Any]] = []
        self._open: dict[int, _Open] = {}

    def feed(self, pieces: Any) -> list[dict[str, Any]]:
        """Take the `tool_calls` of one event and return the ones to pass on."""
        out = []
        for position, piece in enumerate(pieces if isinstance(pieces, list) else []):
            function = piece.get("function") if isinstance(piece, dict) else None
            if not isinstance(function, dict):
                continue
            index = piece.get("index")
            index = index if isinstance(index, int) and not isinstance(index, bool) else position
            now = self._open.get(index)
            # Some servers give every call the same index, so a new id with a name also starts a new call.
            if now is None or (function.get("name") and piece.get("id") and now.raw_id and piece["id"] != now.raw_id):
                if len(self._open) >= MAX_CALLS and index not in self._open:
                    continue
                now = self._open[index] = _Open()
            now.raw_id = now.raw_id or piece.get("id")
            passed = self._advance(now, function.get("name"), _arguments(function.get("arguments")))
            if passed:
                out.append(passed)
        return out

    def _advance(self, now: _Open, name: Any, arguments: str) -> dict[str, Any] | None:
        if now.dropped:
            return None
        if now.call is None:
            now.waiting += arguments
            if not name:
                return None
            if not isinstance(name, str) or name not in self.allowed or len(self.calls) >= MAX_CALLS:
                now.dropped = True
                return None
            good = isinstance(now.raw_id, str) and _CALL_ID_RE.fullmatch(now.raw_id)
            now.call = _call(now.raw_id if good else f"call_{uuid.uuid4().hex}", name, now.waiting)
            self.calls.append(now.call)
            return {"index": len(self.calls) - 1, **now.call, "function": dict(now.call["function"])}
        if not arguments:
            return None
        now.call["function"]["arguments"] += arguments
        place = next(i for i, c in enumerate(self.calls) if c is now.call)
        return {"index": place, "function": {"arguments": arguments}}


def _call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {"id": text(call_id), "type": "function", "function": {"name": name, "arguments": text(arguments)}}


def _arguments(value: Any) -> str:
    return json.dumps(value) if isinstance(value, dict) else text(value)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(_NAME_RE.fullmatch(value))
