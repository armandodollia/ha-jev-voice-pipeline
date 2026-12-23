"""Pick a model for a request from whatever is available."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from .registry import Endpoint

AUTO = "auto"
AUTO_FAST = "auto-fast"

MIN_OUTPUT = 512
MARGIN = 64
CHARS_PER_TOKEN = 3.2
MEDIA_TOKENS = 1500


class NoModel(Exception):
    """Nothing can serve the request. The message is shown to the user."""


@dataclass
class Need:
    kind: str = "chat"
    prompt_tokens: int = 0
    output_tokens: int = MIN_OUTPUT
    modalities: frozenset[str] = frozenset()
    tools: bool = False


def need_of(body: dict[str, Any], kind: str = "chat") -> Need:
    chars, media, mods = 0, 0, set()

    def walk(content: Any) -> None:
        nonlocal chars, media
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                    media += 1
                    mods.add("image")
                elif isinstance(part, dict) and part.get("type") in ("video_url", "input_video", "video"):
                    media += 4
                    mods.add("video")
                elif isinstance(part, dict) and part.get("type") in ("input_audio", "audio_url"):
                    media += 1
                    mods.add("audio")
                elif isinstance(part, dict):
                    walk(part.get("text"))
                else:
                    walk(part)

    for m in body.get("messages") or []:
        if isinstance(m, dict):
            walk(m.get("content"))
            if m.get("tool_calls"):
                chars += len(json.dumps(m["tool_calls"]))
    walk(body.get("prompt"))
    walk(body.get("input"))
    if body.get("tools"):
        chars += len(json.dumps(body["tools"]))
    wanted = body.get("max_completion_tokens") or body.get("max_tokens")
    return Need(kind, math.ceil(chars / CHARS_PER_TOKEN) + media * MEDIA_TOKENS,
                wanted if isinstance(wanted, int) and wanted > 0 else (0 if kind == "embedding" else MIN_OUTPUT),
                frozenset(mods), bool(body.get("tools")))


def quality(ep: Endpoint) -> int:
    """1 to 5: the user's tier, or a rough step from the model's size."""
    if ep.tier:
        return max(1, min(5, int(ep.tier)))
    size = ep.model.params_b
    if size is None:
        return 2
    return 1 + sum(size >= limit for limit in (3, 10, 25, 60))


def _too_big(ep: Endpoint) -> bool:
    if ep.model.loaded or not ep.memory_gb or not ep.model.size_bytes:
        return False
    return ep.model.size_bytes / 1024 ** 3 > 0.75 * ep.memory_gb


def rank(endpoints: list[Endpoint], need: Need, mode: str = AUTO, now: bool = True) -> tuple[list[Endpoint], str]:
    """Best first, plus a warning when something had to be assumed. Raises NoModel when nothing fits. `now=False` leaves
    out what is only true at this moment, for choices that are made in advance."""
    pool = [e for e in endpoints if e.model.kind == need.kind]
    if not pool:
        raise NoModel(f"no {need.kind} model is available right now")
    able = [e for e in pool if need.modalities <= set(e.model.modalities)]
    if not able:
        raise NoModel(f"no available model accepts {', '.join(sorted(need.modalities))} input")
    warning = ""
    if need.tools:
        sure = [e for e in able if e.model.tools]
        if not sure:
            sure = [e for e in able if e.model.tools is None]
            warning = "tool support of this model is unknown"
        if not sure:
            raise NoModel("no available model supports tool calls")
        able = sure
    room = need.prompt_tokens + min(need.output_tokens, MIN_OUTPUT) + MARGIN
    fitting = [e for e in able if room <= e.context]
    if not fitting:
        fitting = [e for e in able if e.model.context is None and room <= (e.model.context_max or 0)]
        if not fitting:
            best = max(able, key=lambda e: e.context)
            raise NoModel(f"the request needs about {room} tokens, but the largest context available is "
                          f"{best.context} ({best.id})")
        warning = "the engine did not report its context size, so a long prompt may be cut"
    # Loading a model can push out the one in use, so never do it on an engine that is busy.
    usable = [e for e in fitting if not _too_big(e)]
    if not usable:
        raise NoModel(f"what fits this request may be too big for the memory of its machine. Ask for {fitting[0].id} by name to try it")
    if now:
        busy_urls = {e.url for e in endpoints if e.inflight or e.model.busy or e.engine_busy}
        free = [e for e in usable if e.model.loaded is not False or e.inflight or e.url not in busy_urls]
        if not free:
            raise NoModel(f"{usable[0].id} fits, but loading it could push out a model that is in use. Try again in a moment")
        usable = free

    def score(e: Endpoint) -> float:
        s = quality(e) * (10 if mode == AUTO else -10)
        s += {True: 12, None: 6, False: 0}[e.model.loaded]
        s += 3 if need.prompt_tokens + need.output_tokens + MARGIN <= e.context else 0
        s -= 8 * (max(e.inflight, e.model.busy) >= e.slots) + e.inflight / e.slots
        if e.model.loaded is False and not e.memory_gb and (e.model.size_bytes or 0) > 20 * 1024 ** 3:
            s -= 15                       # may not fit, and we cannot tell
        return s

    return sorted(usable, key=lambda e: (e.cooling, not e.tier, -score(e), e.id)), warning


def spread(endpoints: list[Endpoint]) -> list[Endpoint]:
    """Order copies of one model on several machines: healthy, loaded and least busy first."""
    return sorted(endpoints, key=lambda e: (e.cooling, e.model.loaded is False,
                                            max(e.inflight, e.model.busy) / e.slots, e.id))
