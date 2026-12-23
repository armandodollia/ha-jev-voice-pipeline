"""Engine adapters: recognise a local model server by its replies and list what it serves.

Each `_detect_*` function returns an EngineInfo, or None when the server is something else. Values the
engine does not report stay None. They are never filled with a guess here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import aiohttp

log = logging.getLogger("gvs5h_router")

AGENT_SERVICE = "gvs5h-agent"
PROTOCOL = 1
MAX_METADATA = 8 * 1024 * 1024

_PARAMS_RE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s?([bm])(?![a-z0-9])", re.I)
_EMBED_RE = re.compile(r"embed|(?:^|[/_-])(?:bge|e5|gte)-|rerank", re.I)


@dataclass
class ModelInfo:
    backend_id: str
    kind: str = "chat"                    # chat | embedding | decision
    loaded: bool | None = None
    context: int | None = None            # what one request can use right now
    context_max: int | None = None        # what the model was trained for
    slots: int | None = None
    busy: int = 0
    modalities: list[str] = field(default_factory=lambda: ["text"])
    tools: bool | None = None
    params_b: float | None = None
    size_bytes: int | None = None
    quant: str = ""
    family: str = ""
    unsaid: tuple[str, ...] = ()          # the fields above that may be wrong, because a part of the answer is missing

    @classmethod
    def from_dict(cls, m: dict[str, Any]) -> "ModelInfo":
        """What an agent says about a model. Values that make no sense count as not reported."""
        params = m.get("params_b")
        return cls(m["backend_id"], m["kind"] if m.get("kind") in ("chat", "embedding", "decision") else "chat", _bool(m.get("loaded")),
                   as_int(m.get("context")), as_int(m.get("context_max")), as_int(m.get("slots")), as_int(m.get("busy")) or 0,
                   _modalities(m.get("modalities")), _bool(m.get("tools")),
                   params if isinstance(params, (int, float)) and not isinstance(params, bool) else None,
                   as_int(m.get("size_bytes")), str(m.get("quant") or ""), str(m.get("family") or ""))


@dataclass
class EngineInfo:
    engine: str
    url: str
    version: str = ""
    state: str = "ready"                  # ready | loading | needs_key | unclear
    models: list[ModelInfo] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], url: str) -> "EngineInfo":
        models = [ModelInfo.from_dict(m) for m in _dicts(data.get("models")) if m.get("backend_id") and isinstance(m["backend_id"], str)]
        return cls(str(data.get("engine") or "openai"), url, str(data.get("version") or ""),
                   str(data.get("state") or "ready"), models, str(data.get("note") or ""))


@dataclass
class Reply:
    status: int = 0                       # 0 = no answer
    data: Any = None
    server: str = ""

    def obj(self) -> dict[str, Any]:
        return self.data if self.status == 200 and isinstance(self.data, dict) else {}


class Probe:
    """Reads metadata endpoints of one server. Each path is fetched at most once per probe."""

    def __init__(self, session: aiohttp.ClientSession, url: str, api_key: str = "", timeout: float = 5.0) -> None:
        self.session, self.url, self.api_key = session, url.rstrip("/"), api_key
        self.timeout, self.give_up_at = timeout, time.monotonic() + 3 * timeout      # for one request, and for all of them
        self.incomplete = self.slow = False   # whether an answer is missing, and whether that took too long
        self._cache: dict[str, asyncio.Task[Reply]] = {}

    async def get(self, path: str) -> Reply:
        if path not in self._cache:
            self._cache[path] = asyncio.create_task(self._request("GET", path))
        return await self._cache[path]

    async def post(self, path: str, body: dict[str, Any]) -> Reply:
        return await self._request("POST", path, body)

    async def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Reply:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        left = min(self.timeout, self.give_up_at - time.monotonic())
        try:
            if left <= 0:
                raise asyncio.TimeoutError
            async with self.session.request(method, self.url + path, json=body, headers=headers,
                                            timeout=aiohttp.ClientTimeout(total=left), allow_redirects=False) as r:
                raw = b""
                async for chunk in r.content.iter_chunked(65536):     # read() returns after the first piece
                    raw += chunk
                    if len(raw) > MAX_METADATA:
                        break
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = None
                reply = Reply(r.status, data, r.headers.get("Server", ""))
                self.incomplete = self.incomplete or _silent(reply)
                return reply
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:     # ValueError: a key with a line break
            self.incomplete, self.slow = True, self.slow or isinstance(e, asyncio.TimeoutError)
            return Reply()


def _silent(reply: Reply) -> bool:
    """Whether the server may answer this another time. With a 501 it says that it never will."""
    return reply.status in (0, 408, 429) or reply.status >= 500 and reply.status != 501


def _hidden(reply: Reply) -> bool:
    """Whether there may be something here that the server did not show."""
    return _silent(reply) or reply.status in (401, 403)


def _lacks(reply: Reply, *fields: str) -> tuple[str, ...]:
    """`fields`, if the reply that has them is missing."""
    return fields if _silent(reply) else ()


def as_int(value: Any) -> int | None:
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 else None


# Engines change what they send between versions, so nothing is taken to be of the expected kind.
def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in _list(value) if isinstance(v, dict)]


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _modalities(value: Any) -> list[str]:
    return list(dict.fromkeys(["text", *(v for v in _list(value) if v and isinstance(v, str))]))


def params_from(text: str) -> float | None:
    """Billions of parameters from '8.0B', '137M' or a model name such as 'Qwen4-35B-A3B'."""
    m = _PARAMS_RE.search(text.replace("_", "-"))
    if not m:
        return None
    n = float(m.group(1))
    return n / 1000 if m.group(2).lower() == "m" else n


def _kind(name: str, item: dict[str, Any] | None = None) -> str:
    out = _list(_dict((item or {}).get("architecture")).get("output_modalities"))
    if "decisions" in out and "text" not in out:
        return "decision"
    return "embedding" if _EMBED_RE.search(name) else "chat"


def _openai_items(reply: Reply) -> list[dict[str, Any]]:
    return [m for m in _dicts(reply.obj().get("data")) if m.get("id")]


def _owned_by(items: list[dict[str, Any]], owner: str) -> bool:
    return any(str(m.get("owned_by") or "").lower() == owner for m in items)


def _input_modalities(item: dict[str, Any]) -> list[str]:
    return _modalities(_dict(item.get("architecture")).get("input_modalities"))


def _state(listing: Reply) -> str:
    """An empty list says that there are no models. No list says nothing."""
    return "unclear" if _silent(listing) else "ready"


async def _detect_ollama(p: Probe) -> EngineInfo | None:
    version, tags = await asyncio.gather(p.get("/api/version"), p.get("/api/tags"))
    number, listed = version.obj().get("version"), tags.obj().get("models")
    # llama.cpp has such a list too, but without digests.
    if not isinstance(listed, list) or not (number or any(m.get("digest") for m in _dicts(listed)) or _silent(version) and not listed):
        return EngineInfo("ollama", p.url, state="unclear") if number and _silent(tags) else None
    ps = await p.get("/api/ps")
    running = {str(m.get("name")): m for m in _dicts(ps.obj().get("models"))}
    # Models with a remote_host run in Ollama's cloud: a prompt sent to them would leave the machine.
    local = [m for m in _dicts(listed) if m.get("name") and not m.get("remote_host")]
    shown = await asyncio.gather(*(p.post("/api/show", {"model": m["name"]}) for m in local))
    models = []
    for m, show in zip(local, shown):
        name = str(m["name"])
        info, details = show.obj(), _dict(m.get("details"))
        caps = info.get("capabilities")
        meta = _dict(info.get("model_info"))
        num_ctx = re.search(r"^num_ctx\s+(\d+)", str(info.get("parameters") or ""), re.M)
        live = running.get(name)
        chat = not isinstance(caps, list) or "completion" in caps
        context = as_int((live or {}).get("context_length"))
        models.append(ModelInfo(
            backend_id=name,
            kind=_kind(name) if not isinstance(caps, list) else ("chat" if chat else "embedding"),
            loaded=live is not None,
            context=context or (as_int(num_ctx.group(1)) if num_ctx else None),
            context_max=next((as_int(v) for k, v in meta.items() if k.endswith(".context_length")), None),
            modalities=["text", "image"] if isinstance(caps, list) and "vision" in caps else ["text"],
            tools=("tools" in caps) if isinstance(caps, list) else None,
            params_b=params_from(str(details.get("parameter_size") or "")) or params_from(name),
            size_bytes=as_int(m.get("size")),
            quant=str(details.get("quantization_level") or ""),
            family=str(details.get("family") or ""),
            unsaid=(*_lacks(ps, "loaded", "context"), *_lacks(show, "kind", "context_max", "modalities", "tools", *([] if context else ["context"]))),
        ))
    hidden = len(listed) - len(local)
    return EngineInfo("ollama", p.url, str(number or ""), models=models,
                      note=f"{hidden} cloud model(s) hidden" if hidden else "")


async def _detect_lmstudio(p: Probe) -> EngineInfo | None:
    # LM Studio answers unknown paths with 200 and an error body, so the shape has to match.
    current = await p.get("/api/v1/models")
    listed = current.obj().get("models")
    if isinstance(listed, list) and all(isinstance(m, dict) and m.get("key") for m in listed):
        models = []
        for m in listed:
            running = [_dict(i.get("config")) for i in _dicts(m.get("loaded_instances"))]
            caps = _dict(m.get("capabilities"))
            kind = {"embedding": "embedding", "decision": "decision"}.get(str(m.get("type")), "chat")
            models.append(ModelInfo(
                backend_id=str(m["key"]), kind=kind, loaded=bool(running),
                context=as_int(running[0].get("context_length")) if running else None,
                context_max=as_int(m.get("max_context_length")),
                slots=as_int(running[0].get("parallel")) if running else None,
                modalities=["text", "image"] if caps.get("vision") else ["text"],
                tools=_bool(caps.get("trained_for_tool_use")),
                params_b=params_from(str(m.get("params_string") or "")) or params_from(str(m["key"])),
                size_bytes=as_int(m.get("size_bytes")),
                quant=str(_dict(m.get("quantization")).get("name") or ""),
                family=str(m.get("architecture") or ""),
            ))
        return EngineInfo("lmstudio", p.url, models=models)
    old = _openai_items(await p.get("/api/v0/models"))          # releases before the v1 REST API
    if not old:
        return None
    return EngineInfo("lmstudio", p.url, models=[ModelInfo(
        backend_id=str(m["id"]),
        kind="embedding" if m.get("type") == "embeddings" else "chat",
        loaded=m.get("state") == "loaded",
        context=as_int(m.get("loaded_context_length")),
        context_max=as_int(m.get("max_context_length")),
        modalities=["text", "image"] if m.get("type") == "vlm" else ["text"],
        tools=True if "tool_use" in _list(m.get("capabilities")) else None,
        params_b=params_from(str(m["id"])), quant=str(m.get("quantization") or ""), family=str(m.get("arch") or ""),
        unsaid=_lacks(current, "slots", "tools"),
    ) for m in old])


def _busy(slots: Reply) -> int:
    return sum(1 for s in _dicts(slots.data) if s.get("is_processing")) if slots.status == 200 else 0


async def _detect_basalt(p: Probe) -> EngineInfo | None:
    health, listing = await asyncio.gather(p.get("/health"), p.get("/v1/models"))
    items = _openai_items(listing)
    if health.obj().get("service") != "basalt" and not _owned_by(items, "basalt"):
        return None
    current, is_loaded = health.obj().get("model"), bool(health.obj().get("loaded"))
    metrics, slots = await asyncio.gather(p.get("/metrics"), p.get("/slots"))
    models = []
    for m in items:
        own, status = _dict(m.get("basalt")), _dict(m.get("status")).get("value")
        loaded = status == "loaded" or (is_loaded and m["id"] == current)
        known = status or not _silent(health)
        models.append(ModelInfo(
            backend_id=str(m["id"]), kind=_kind(str(m["id"])), loaded=loaded,
            context=as_int(m.get("context_length")) or as_int(_dict(m.get("meta")).get("n_ctx")),
            slots=as_int(own.get("slots")), busy=_busy(slots) if loaded else 0,
            modalities=_input_modalities(m), params_b=params_from(str(m["id"])),
            unsaid=("loaded", "busy") if not known else _lacks(slots, "busy") if loaded else (),
        ))
    version = str(_dict(metrics.obj().get("engine")).get("version") or "")
    return EngineInfo("basalt", p.url, version, _state(listing), models)


async def _detect_strata(p: Probe) -> EngineInfo | None:
    st = (await p.get("/v1/status")).obj()
    if st.get("service") != "strata":
        return None
    conc, ctx = _dict(st.get("concurrency")), _dict(st.get("context"))
    vision = st.get("vision")
    sees = vision.get("available") if isinstance(vision, dict) else vision
    listing = Reply(200) if st.get("model") else await p.get("/v1/models")
    names = [str(st["model"])] if st.get("model") else [str(m["id"]) for m in _openai_items(listing)]
    return EngineInfo("strata", p.url, str(st.get("engine") or ""), _state(listing), [ModelInfo(
        backend_id=n, kind=_kind(n), loaded=bool(st.get("loaded")),
        context=as_int(ctx.get("native")) or as_int(st.get("cache_max_tokens")),
        slots=as_int(conc.get("serving")), modalities=["text", "image"] if sees else ["text"],
        params_b=params_from(n), family=str(st.get("arch") or ""),
    ) for n in names])


async def _detect_splash(p: Probe) -> EngineInfo | None:
    st = (await p.get("/status")).obj()
    if not isinstance(st.get("scheduler"), dict) or not ("memory_plan" in st or "memory_governor" in st):
        return None
    budget = _dict(_dict(st.get("memory_plan")).get("budget"))
    sched = st["scheduler"]
    listing = await p.get("/v1/models")
    names = [str(m["id"]) for m in _openai_items(listing)] or [
        str(_dict(st.get("instance")).get("model") or "splash")] * (not _silent(listing))      # without an answer there may be more
    return EngineInfo("splash", p.url, str(st.get("version") or ""), _state(listing), [ModelInfo(
        backend_id=n, kind=_kind(n), loaded=bool(st.get("ready")),
        context=as_int(st.get("maximum_context_tokens")) or as_int(_dict(st.get("capabilities")).get("max_context_tokens")),
        slots=as_int(budget.get("concurrent_requests")) or as_int(budget.get("maximum_batch_width")),
        busy=(as_int(sched.get("prefilling")) or 0) + (as_int(sched.get("decoding")) or 0),
        modalities=["text", "image"] if st.get("vision") is True else ["text"], params_b=params_from(n),
    ) for n in names])


async def _detect_llamacpp(p: Probe) -> EngineInfo | None:
    props, listing = await asyncio.gather(p.get("/props"), p.get("/v1/models"))
    cfg, items = props.obj(), _openai_items(listing)
    is_llama = "default_generation_settings" in cfg and "build_info" in cfg
    if not is_llama and not _owned_by(items, "llamacpp"):
        health = await p.get("/health")
        if health.status == 503 and "loading" in str(health.data).lower():
            return EngineInfo("llama.cpp", p.url, state="loading")
        return None
    version = str(cfg.get("build_info") or "")
    if cfg.get("role") == "router" or any("status" in m for m in items):
        return EngineInfo("llama.cpp", p.url, version, _state(listing), [_llama_router_model(m) for m in items])
    slots = await p.get("/slots")
    template = _dict(cfg.get("chat_template_caps"))
    inputs = [name for flag, name in (("vision", "image"), ("video", "video"), ("audio", "audio"))
              if _dict(cfg.get("modalities")).get(flag)]
    awake = not cfg.get("is_sleeping", False)
    parallel = as_int(cfg.get("total_slots")) or slots.status == 200 and len(_dicts(slots.data)) or None
    models = []
    for m in items:
        meta = _dict(m.get("meta"))
        weights = as_int(meta.get("n_params"))
        models.append(ModelInfo(
            backend_id=str(m["id"]),
            kind=_kind(str(m["id"]), m),
            loaded=awake,
            # n_ctx in /props is already the share of one slot, not the whole --ctx-size.
            context=as_int(_dict(cfg.get("default_generation_settings")).get("n_ctx")) or as_int(meta.get("n_ctx")),
            context_max=as_int(meta.get("n_ctx_train")),
            slots=parallel, busy=_busy(slots),
            modalities=["text", *inputs],
            tools=_bool(template.get("supports_tools")),
            params_b=round(weights / 1e9, 2) if weights else params_from(str(m["id"])),
            size_bytes=as_int(meta.get("size")), quant=str(meta.get("ftype") or ""),
            unsaid=(*_lacks(props, "loaded", "modalities", "tools", *([] if as_int(meta.get("n_ctx")) else ["context"]), *([] if parallel else ["slots"])),
                    *(_lacks(slots, "busy") if awake else ())),
        ))
    return EngineInfo("llama.cpp", p.url, version, _state(listing), models)


def _llama_router_model(m: dict[str, Any]) -> ModelInfo:
    meta = _dict(m.get("meta"))
    weights = as_int(meta.get("n_params"))
    return ModelInfo(
        backend_id=str(m["id"]),
        kind=_kind(str(m["id"]), m),
        loaded=_dict(m.get("status")).get("value") in ("loaded", "sleeping"),
        context=as_int(m.get("context_length")) or as_int(meta.get("n_ctx")),
        context_max=as_int(meta.get("n_ctx_train")),
        modalities=_input_modalities(m),
        params_b=round(weights / 1e9, 2) if weights else params_from(str(m["id"])),
        size_bytes=as_int(meta.get("size")), quant=str(meta.get("ftype") or ""),
    )


async def _detect_openai(p: Probe) -> EngineInfo | None:
    """vLLM, SGLang, mlx_lm.server and any other server with a /v1/models list."""
    reply = await p.get("/v1/models")
    items = _openai_items(reply)
    if not items and not isinstance(reply.obj().get("data"), list):
        return None
    if _owned_by(items, "library"):
        return EngineInfo("ollama", p.url, state="unclear", note="does not say which models run in its cloud")
    engine, version = "openai", ""
    if _owned_by(items, "vllm"):
        engine, version = "vllm", str((await p.get("/version")).obj().get("version") or "")
    elif _owned_by(items, "sglang"):
        engine = "sglang"
    elif "BaseHTTP" in reply.server and all(set(m) <= {"id", "object", "created"} for m in items):
        engine = "mlx"
    return EngineInfo(engine, p.url, version, models=[ModelInfo(
        backend_id=str(m["id"]), kind=_kind(str(m["id"])),
        # vLLM and SGLang load at start-up. mlx_lm.server lists its whole download cache instead.
        loaded=True if engine in ("vllm", "sglang") else None,
        context=as_int(m.get("max_model_len")) or as_int(m.get("context_length")) or as_int(m.get("context_window")),
        modalities=_input_modalities(m), params_b=params_from(str(m["id"])),
    ) for m in items], note="lists downloaded models, not only the running one" if engine == "mlx" else "")


# Most specific first. The generic check matches nearly everything, so it has to stay last.
DETECTORS = (_detect_basalt, _detect_ollama, _detect_strata, _detect_splash, _detect_llamacpp,
             _detect_lmstudio, _detect_openai)
# Without an answer from these, a server that does not say itself what it is may be any engine. As a generic one Ollama
# would have its cloud models listed as local ones.
TELLING = ("/api/version", "/api/tags", "/v1/status", "/status", "/props", "/api/v1/models", "/api/v0/models")
NAMELESS = ("openai", "mlx")


async def look(session: aiohttp.ClientSession, url: str, api_key: str = "", timeout: float = 5.0) -> tuple[EngineInfo | None, bool]:
    """What is running at `url`, or None when it is not a model server (or is one of our own services). And whether an answer
    is missing. Some engines answer little else while they generate."""
    p = Probe(session, url, api_key, timeout)
    found = await _identify(p)
    return found, p.incomplete or found is not None and found.state == "unclear"


def with_details(new: EngineInfo, old: EngineInfo) -> EngineInfo:
    """`new`, with what the engine left out this time taken from `old`."""
    if new.engine != old.engine:
        return new
    before = {m.backend_id: m for m in old.models}
    return replace(new, version=new.version or old.version, models=[
        _filled(m, before[m.backend_id]) if m.backend_id in before else m for m in new.models])


def _filled(new: ModelInfo, old: ModelInfo) -> ModelInfo:
    known = {k: v for k in new.unsaid if (v := getattr(old, k)) is not None}
    if new.context and known.get("context"):
        known["context"] = min(new.context, known["context"])      # what it is set to, and what it had when it was running
    return replace(new, **known)


async def _identify(p: Probe) -> EngineInfo | None:
    health, models = await asyncio.gather(p.get("/health"), p.get("/v1/models"))
    if not health.status and not models.status and p.slow:
        return None                           # it won't answer the rest either
    if health.obj().get("service") == AGENT_SERVICE:
        return None
    for detect in DETECTORS:
        try:
            found = await detect(p)
        except Exception:                     # one odd reply must not hide the other engines and machines
            log.exception("%s: %s failed", p.url, detect.__name__)
            continue
        if found is not None and found.engine in NAMELESS and any([_hidden(await p.get(path)) for path in TELLING]):
            return EngineInfo("unknown", p.url, state="unclear", note="did not say what it is")
        if found is not None:
            return found
    looks_like_openai = isinstance(models.data, dict) and "error" in models.data
    if models.status in (401, 403) and looks_like_openai:
        return EngineInfo("unknown", p.url, state="needs_key", note="needs an API key")
    return None


async def agent_health(session: aiohttp.ClientSession, url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    """The agent's public greeting, or None. No key is sent."""
    data = (await Probe(session, url, timeout=timeout).get("/health")).obj()
    return data if data.get("service") == AGENT_SERVICE else None
