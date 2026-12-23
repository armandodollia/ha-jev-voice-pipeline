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
    """A detector sets None where the server hides the answer. `settled` says what to go by then."""

    backend_id: str
    kind: str | None = "chat"             # chat | embedding | decision
    loaded: bool | None = None
    context: int | None = None            # what one request can use right now
    context_max: int | None = None        # what the model was trained for
    slots: int | None = None
    modalities: list[str] | None = field(default_factory=lambda: ["text"])
    tools: bool | None = None
    params_b: float | None = None
    size_bytes: int | None = None
    quant: str = ""
    family: str = ""
    context_set: int | None = None        # what it is configured to use when it is loaded, 0 when it isn't

    @classmethod
    def from_dict(cls, m: dict[str, Any]) -> "ModelInfo":
        """What an agent says about a model. Values that make no sense count as not reported."""
        params = m.get("params_b")
        return cls(m["backend_id"], m["kind"] if m.get("kind") in ("chat", "embedding", "decision") else "chat", _bool(m.get("loaded")),
                   as_int(m.get("context")), as_int(m.get("context_max")), as_int(m.get("slots")),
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
    partial: bool = False                 # whether the server hid something
    busy: int | None = 0                  # requests it is working on, with whichever model
    told: list[ModelInfo] = field(default_factory=list)      # what it last said about its models, nothing derived from it

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "told"}

    @classmethod
    def from_dict(cls, data: dict[str, Any], url: str) -> "EngineInfo":
        models = [ModelInfo.from_dict(m) for m in _dicts(data.get("models")) if m.get("backend_id") and isinstance(m["backend_id"], str)]
        return cls(str(data.get("engine") or "openai"), url, str(data.get("version") or ""),
                   str(data.get("state") or "ready"), models, str(data.get("note") or ""), busy=as_int(data.get("busy")) or 0)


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
        self.partial = self.incomplete = self.slow = False      # whether it hid something, may still tell it, and took too long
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
                self.partial, self.incomplete = self.partial or _hidden(reply), self.incomplete or _silent(reply)
                return reply
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:     # ValueError: a key with a line break
            self.partial, self.incomplete, self.slow = True, True, self.slow or isinstance(e, asyncio.TimeoutError)
            return Reply()


def _silent(reply: Reply) -> bool:
    """Whether the server may answer this another time. With a 501 it says that it never will."""
    return reply.status in (0, 408, 429) or reply.status >= 500 and reply.status != 501


def _hidden(reply: Reply) -> bool:
    """Whether there may be something here that the server did not show."""
    return _silent(reply) or reply.status in (401, 403)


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
    return "unclear" if _hidden(listing) else "ready"


async def _detect_ollama(p: Probe) -> EngineInfo | None:
    version, tags = await asyncio.gather(p.get("/api/version"), p.get("/api/tags"))
    number, listed = version.obj().get("version"), tags.obj().get("models")
    # llama.cpp has such a list too, but without digests.
    if not isinstance(listed, list) or not (number or any(m.get("digest") for m in _dicts(listed)) or _hidden(version) and not listed):
        return EngineInfo("ollama", p.url, state="unclear") if number and _hidden(tags) else None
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
        context_set = None if _hidden(show) else as_int(num_ctx and num_ctx.group(1)) or 0
        live = running.get(name)
        models.append(ModelInfo(
            backend_id=name,
            kind=("chat" if "completion" in caps else "embedding") if isinstance(caps, list) else None,
            loaded=None if _hidden(ps) else live is not None,
            context=as_int((live or {}).get("context_length")) or None,
            context_max=next((as_int(v) for k, v in meta.items() if k.endswith(".context_length")), None),
            modalities=(["text", "image"] if "vision" in caps else ["text"]) if isinstance(caps, list) else None,
            tools=("tools" in caps) if isinstance(caps, list) else None,
            params_b=params_from(str(details.get("parameter_size") or "")) or params_from(name),
            size_bytes=as_int(m.get("size")),
            quant=str(details.get("quantization_level") or ""),
            family=str(details.get("family") or ""),
            context_set=context_set,
        ))
    hidden = len(listed) - len(local)
    return EngineInfo("ollama", p.url, str(number or ""), models=models,
                      note=f"{hidden} cloud model(s) hidden" if hidden else "")


async def _detect_lmstudio(p: Probe) -> EngineInfo | None:
    # LM Studio answers unknown paths with 200 and an error body, so the shape has to match.
    listed = (await p.get("/api/v1/models")).obj().get("models")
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
    ) for m in old])


def _busy(slots: Reply) -> int | None:
    if _silent(slots):
        return None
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
        models.append(ModelInfo(
            backend_id=str(m["id"]), kind=_kind(str(m["id"])), loaded=loaded or (False if status or not _hidden(health) else None),
            context=as_int(m.get("context_length")) or as_int(_dict(m.get("meta")).get("n_ctx")),
            slots=as_int(own.get("slots")),
            modalities=_input_modalities(m), params_b=params_from(str(m["id"])),
        ))
    version = str(_dict(metrics.obj().get("engine")).get("version") or "")
    return EngineInfo("basalt", p.url, version, _state(listing), models, busy=_busy(slots))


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
        str(_dict(st.get("instance")).get("model") or "splash")] * (not _hidden(listing))      # without an answer there may be more
    return EngineInfo("splash", p.url, str(st.get("version") or ""), _state(listing), [ModelInfo(
        backend_id=n, kind=_kind(n), loaded=bool(st.get("ready")),
        context=as_int(st.get("maximum_context_tokens")) or as_int(_dict(st.get("capabilities")).get("max_context_tokens")),
        slots=as_int(budget.get("concurrent_requests")) or as_int(budget.get("maximum_batch_width")),
        modalities=["text", "image"] if st.get("vision") is True else ["text"], params_b=params_from(n),
    ) for n in names], busy=(as_int(sched.get("prefilling")) or 0) + (as_int(sched.get("decoding")) or 0))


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
    models = []
    for m in items:
        meta = _dict(m.get("meta"))
        weights = as_int(meta.get("n_params"))
        models.append(ModelInfo(
            backend_id=str(m["id"]),
            kind=_kind(str(m["id"]), m),
            loaded=None if _hidden(props) else not cfg.get("is_sleeping", False),
            # n_ctx in /props is already the share of one slot, not the whole --ctx-size.
            context=as_int(_dict(cfg.get("default_generation_settings")).get("n_ctx")) or as_int(meta.get("n_ctx")),
            context_max=as_int(meta.get("n_ctx_train")),
            slots=as_int(cfg.get("total_slots")) or slots.status == 200 and len(_dicts(slots.data)) or None,
            modalities=None if _hidden(props) else ["text", *inputs],
            tools=_bool(template.get("supports_tools")),
            params_b=round(weights / 1e9, 2) if weights else params_from(str(m["id"])),
            size_bytes=as_int(meta.get("size")), quant=str(meta.get("ftype") or ""),
        ))
    return EngineInfo("llama.cpp", p.url, version, _state(listing), models, busy=_busy(slots))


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


def _from_ollama(item: dict[str, Any]) -> bool:
    """Ollama's models have a tag, and belong to the namespace in their name, or to `library`."""
    path, tag = str(item["id"]).split("/"), str(item["id"]).partition(":")[2]
    return bool(tag) and item.get("owned_by") == (path[-2] if len(path) > 1 else "library")


async def _detect_openai(p: Probe) -> EngineInfo | None:
    """vLLM, SGLang, mlx_lm.server and any other server with a /v1/models list."""
    reply = await p.get("/v1/models")
    items = _openai_items(reply)
    if not items and not isinstance(reply.obj().get("data"), list):
        return None
    if any(map(_from_ollama, items)):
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
    return found and replace(found, partial=p.partial), p.incomplete or found is not None and found.state == "unclear"


# When the server hides whether a model is loaded. Ollama and Basalt know more models than they can load at a time.
USUALLY_LOADED = {"ollama": False, "basalt": False, "llama.cpp": True}


def settled(new: EngineInfo, old: EngineInfo | None) -> EngineInfo:
    """`new` with what the server hid taken from what it told before (`old`), or from what is usual when it never did."""
    same = old if old and old.engine == new.engine and new.partial else new
    before = {m.backend_id: m for m in same.told}
    told = [_remembered(m, before.get(m.backend_id, m)) for m in new.models]
    # Requests from before may still run when a model that could have been working on them can still be loaded.
    may_run = any(m.loaded is not False and m.backend_id in before and before[m.backend_id].loaded is not False for m in told)
    busy = (same.busy if may_run else 0) if new.busy is None else new.busy
    return replace(new, version=new.version or same.version, busy=busy or 0, told=told,
                   models=[_usable(m, USUALLY_LOADED.get(new.engine)) for m in told])


def _remembered(new: ModelInfo, old: ModelInfo) -> ModelInfo:
    m = ModelInfo(**{k: getattr(old, k) if v is None else v for k, v in vars(new).items()})
    if new.loaded is False:                   # the limits it had while it was loaded are gone
        m.context, m.slots = new.context, new.slots
    return m


def _usable(told: ModelInfo, usually_loaded: bool | None) -> ModelInfo:
    return replace(told, kind=told.kind or _kind(told.backend_id), modalities=told.modalities or ["text"],
                   loaded=usually_loaded if told.loaded is None else told.loaded,
                   # Ollama loads a model again when it runs with another context than the configured one.
                   context=min(told.context_set, told.context or told.context_set) if told.context_set else told.context)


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
