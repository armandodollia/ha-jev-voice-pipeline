"""What crosses the line between two people's machines. Everything is rebuilt from known fields.

Used on both sides. The router uses it for what it sends to a friend and what comes back. The friend's
agent uses it for what it accepts and what its engine answers, so local paths stay on that machine.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import aiohttp

from . import toolcalls
from .engines import EngineInfo, ModelInfo
from .toolcalls import Calls, text as _text

FRIEND_PROTOCOL = 1
MAX_JSON = 16 * 1024 * 1024               # one whole reply
MAX_STREAM = 64 * 1024 * 1024             # one streamed reply, all events together
MAX_EVENT = 1024 * 1024
MAX_LISTING = 256 * 1024
MAX_MODELS = 64
MAX_DIMENSIONS = 65536

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,99}", re.ASCII)
_DATA_IMAGE_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,", re.I)
_NUMBERS = ("max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "min_p", "seed",
            "presence_penalty", "frequency_penalty", "repeat_penalty")


class NotSendable(ValueError):
    """The request holds something that must not go to a friend's machine. The message says what."""


class BadReply(Exception):
    """The other machine's reply cannot be used. The message is ours, never theirs."""


def safe_id(text: Any) -> str:
    """`text` when it is a plain model id, else "". Ids end up in headers, logs and file listings."""
    return text if isinstance(text, str) and _ID_RE.fullmatch(text) else ""


def loads(raw: bytes | str) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise BadReply("sent something that is not JSON") from e


async def read_json(content: aiohttp.StreamReader, limit: int) -> dict[str, Any]:
    raw = bytearray()
    async for chunk in content.iter_chunked(65536):
        raw += chunk
        if len(raw) > limit:
            raise BadReply("sent a reply that is too large")
    data = loads(bytes(raw))
    if not isinstance(data, dict):
        raise BadReply("sent a malformed reply")
    return data


def _count(value: Any, highest: int) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= highest else None


# --- requests -------------------------------------------------------------------------------------


def sendable(body: dict[str, Any], kind: str) -> dict[str, Any]:
    """The part of a request that may go to a friend's machine. Raises NotSendable when it cannot go at all.

    Metadata, user ids and unknown settings are left out, and so are tools that the app does not run itself.
    """
    if kind == "embedding":
        texts = body.get("input")
        if not (isinstance(texts, str) or (isinstance(texts, list) and texts and all(isinstance(t, str) for t in texts))):
            raise NotSendable("only text can be embedded on a friend's machine")
        return {"model": body.get("model"), "input": texts}
    if kind != "chat":
        raise NotSendable("friends' machines only take chat and embedding requests")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise NotSendable("friends' machines only take chat and embedding requests")
    out: dict[str, Any] = {"model": body.get("model"), "messages": [_message(m) for m in messages]}
    for key in _NUMBERS:
        value = body.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < 2 ** 64:
            out[key] = value
    if body.get("stream") is True:
        out["stream"] = True
        options = body.get("stream_options")
        if isinstance(options, dict) and options.get("include_usage") is True:
            out["stream_options"] = {"include_usage": True}
    stop = body.get("stop")
    if isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(s, str) for s in stop)):
        out["stop"] = stop
    tools = toolcalls.offered(body.get("tools"))
    if tools:
        out["tools"] = tools
        choice = toolcalls.choice(body.get("tool_choice"), toolcalls.names(out))
        if choice:
            out["tool_choice"] = choice
        if isinstance(body.get("parallel_tool_calls"), bool):
            out["parallel_tool_calls"] = body["parallel_tool_calls"]
    if isinstance(body.get("reasoning_effort"), str):
        out["reasoning_effort"] = body["reasoning_effort"]
    if isinstance(body.get("response_format"), dict):
        out["response_format"] = body["response_format"]
    template = body.get("chat_template_kwargs")
    if isinstance(template, dict):
        switches = {k: template[k] for k in ("enable_thinking", "thinking") if isinstance(template.get(k), bool)}
        if switches:
            out["chat_template_kwargs"] = switches
    return out


def _message(message: Any) -> dict[str, Any]:
    malformed = NotSendable("a message in the request is malformed")
    if not isinstance(message, dict) or message.get("role") not in ("system", "developer", "user", "assistant", "tool") \
            or message.get("function_call"):
        raise malformed
    out = {"role": message["role"], "content": _content(message)}
    if message["role"] == "tool":
        if not isinstance(message.get("tool_call_id"), str):
            raise malformed
        out["tool_call_id"] = message["tool_call_id"]
    if message.get("tool_calls"):
        calls = toolcalls.earlier_calls(message["tool_calls"]) if message["role"] == "assistant" else None
        if calls is None:
            raise malformed
        out["tool_calls"] = calls
    return out


def _content(message: dict[str, Any]) -> str | list[dict[str, Any]]:
    content = message.get("content")
    if content is None:
        content = ""
    if isinstance(content, str):
        # Clients trim replies when they send them back. Trimming here too keeps both forms equal.
        return content.strip() if message["role"] == "assistant" else content
    if not isinstance(content, list):
        raise NotSendable("a message in the request is malformed")
    return [_part(p) for p in content]


def _part(part: Any) -> dict[str, Any]:
    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
        return {"type": "text", "text": part["text"]}
    if isinstance(part, dict) and part.get("type") == "image_url":
        url = part["image_url"].get("url") if isinstance(part.get("image_url"), dict) else None
        # A link would make the friend's machine fetch it, possibly from their home network.
        if isinstance(url, str) and _DATA_IMAGE_RE.match(url):
            return {"type": "image_url", "image_url": {"url": url}}
        raise NotSendable("images for a friend's machine have to be inside the request, not a link")
    raise NotSendable("only text and images can be sent to a friend's machine")


# --- model listing --------------------------------------------------------------------------------


def listing(url: str, data: dict[str, Any]) -> tuple[EngineInfo, int]:
    """Models a friend's agent says it shares, plus how many entries were unusable."""
    if data.get("protocol") != FRIEND_PROTOCOL:
        raise BadReply("speaks another version of the sharing protocol, so update gvs5h-router on both machines")
    rows = data.get("models")
    if not isinstance(rows, list):
        raise BadReply("sent a malformed model list")
    models: dict[str, ModelInfo] = {}
    for row in rows[:MAX_MODELS]:
        model = _model(row) if isinstance(row, dict) else None
        if model and model.backend_id.lower() not in models:
            models[model.backend_id.lower()] = model
    note = "paused by its owner" if data.get("paused") is True else ""
    return EngineInfo("friend", url, models=list(models.values()), note=note), len(rows) - len(models)


def _model(row: dict[str, Any]) -> ModelInfo | None:
    name = safe_id(row.get("id"))
    if not name or row.get("kind") not in ("chat", "embedding"):
        return None
    size = row.get("params_b")
    listed = row.get("modalities")
    return ModelInfo(
        backend_id=name, kind=row["kind"],
        loaded=row["loaded"] if isinstance(row.get("loaded"), bool) else None,
        context=_count(row.get("context"), 2 ** 24), context_max=_count(row.get("context_max"), 2 ** 24),
        slots=_count(row.get("slots"), 64),
        modalities=["text", "image"] if isinstance(listed, list) and "image" in listed else ["text"],
        tools=row["tools"] if isinstance(row.get("tools"), bool) else None,
        params_b=float(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and 0 < size < 10000 else None,
    )


def describe(name: str, model: ModelInfo, slots: int) -> dict[str, Any]:
    """The agent's side of `listing`: nothing about paths, engines or the machine itself."""
    return {"id": name, "kind": model.kind, "loaded": model.loaded, "context": model.context,
            "context_max": model.context_max, "slots": slots, "modalities": model.modalities,
            "tools": model.tools, "params_b": model.params_b}


# --- replies --------------------------------------------------------------------------------------


def _first_choice(data: dict[str, Any], key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    choices = data.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, dict):
        return None
    inner = choice.get(key)
    return choice, inner if isinstance(inner, dict) else {}


def _said(inner: dict[str, Any]) -> dict[str, str]:
    out = {"content": _text(inner.get("content"))}
    thinking = _text(inner.get("reasoning_content")) or _text(inner.get("reasoning"))
    return {**out, "reasoning_content": thinking} if thinking else out


def _finish(choice: dict[str, Any], calls: Calls) -> str | None:
    reason = choice.get("finish_reason")
    if reason is None or reason == "length":
        return reason
    return "tool_calls" if calls.calls else "stop"


def _usage(data: dict[str, Any]) -> dict[str, Any]:
    raw = data.get("usage")
    if not isinstance(raw, dict):
        return {}
    sent, made = _count(raw.get("prompt_tokens"), 2 ** 31) or 0, _count(raw.get("completion_tokens"), 2 ** 31) or 0
    return {"usage": {"prompt_tokens": sent, "completion_tokens": made, "total_tokens": sent + made}}


def clean_chat(data: dict[str, Any], model: str, calls: Calls) -> dict[str, Any]:
    """A chat reply holding text and calls to the app's own tools. Unknown fields are gone because nothing copies them."""
    found = _first_choice(data, "message")
    if not found or not isinstance(found[0].get("message"), dict):
        raise BadReply("sent a malformed reply")
    pieces = found[1].get("tool_calls")
    calls.feed([{**p, "index": i} for i, p in enumerate(pieces) if isinstance(p, dict)] if isinstance(pieces, list) else None)
    message = {"role": "assistant", **_said(found[1]), **({"tool_calls": calls.calls} if calls.calls else {})}
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": _finish(found[0], calls) or "stop"}], **_usage(data)}


def clean_embeddings(data: dict[str, Any], model: str, wanted: int) -> dict[str, Any]:
    rows = data.get("data")
    if not isinstance(rows, list) or len(rows) != wanted:
        raise BadReply("sent a malformed embedding")
    out = []
    for i, row in enumerate(rows):
        vector = row.get("embedding") if isinstance(row, dict) else None
        if not isinstance(vector, list) or not 0 < len(vector) <= MAX_DIMENSIONS \
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) < 1e30 for x in vector):
            raise BadReply("sent a malformed embedding")
        out.append({"object": "embedding", "index": i, "embedding": vector})
    return {"object": "list", "model": model, "data": out, **_usage(data)}


async def _events(content: aiohttp.StreamReader) -> AsyncIterator[str]:
    """Data lines of an event stream, with a limit on one line and on the whole stream."""
    line, total = bytearray(), 0
    async for chunk in content.iter_chunked(65536):
        total += len(chunk)
        if total > MAX_STREAM:
            raise BadReply("sent a reply that is too large")
        first, *rest = chunk.split(b"\n")
        line += first
        for following in rest:
            if line.startswith(b"data:"):
                yield line[5:].decode("utf-8", "replace").strip()
            line = bytearray(following)
        if len(line) > MAX_EVENT:
            raise BadReply("sent a reply that is too large")
    if line.startswith(b"data:"):
        yield line[5:].decode("utf-8", "replace").strip()


async def clean_stream(content: aiohttp.StreamReader, model: str, calls: Calls) -> AsyncIterator[dict[str, Any]]:
    """Chat chunks holding text and calls to the app's own tools. Ends normally when the reply is complete, and raises BadReply otherwise."""
    base = {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time()), "model": model}
    finished = False
    async for event in _events(content):
        if event == "[DONE]":
            return
        data = loads(event) if event else {}
        if not isinstance(data, dict) or data.get("error"):
            raise BadReply("stopped mid-reply")
        usage = _usage(data)
        found = _first_choice(data, "delta")
        if found and not finished:
            said: dict[str, Any] = {k: v for k, v in _said(found[1]).items() if v}
            passed = calls.feed(found[1].get("tool_calls"))
            if passed:
                said["tool_calls"] = passed
            reason = _finish(found[0], calls)
            finished = reason is not None
            if said or finished:
                yield {**base, "choices": [{"index": 0, "delta": said, "finish_reason": reason}]}
        if usage:
            yield {**base, "choices": [], **usage}
    if not finished:
        raise BadReply("stopped mid-reply")
