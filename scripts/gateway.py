"""Home model gateway (2026-11-18): one OpenAI-compatible endpoint for every home model and mode, so T3 Code
(through OpenCode), Hermes and other machines on the tailnet can pick them by name.

  qwen4-35b-a3b / home                Qwen4 35B-A3B (Basalt, 4090, 22x 1M elastic), the default.
  mistral5-nano                       Mistral 5 Nano Uncensored MXFP4 (Basalt, 4090, 512K fast / auto-1M, text, 1-slot).
  mistral5-nano-1m                    Mistral 5 Nano Uncensored MXFP4 1M (Basalt, 4090, 1M, text, 1-slot).
  mistral5-nano-vision                Mistral 5 Nano Vision (Basalt, 4090, 256K, on-demand Pixtral when image attached).
  muse-glimmer-1.5                    Muse Glimmer 1.5 30B Heretic NVFP4 (Basalt, 4090, 8x 512K / auto-1M, DFlash-2, vision+video).
  muse-glimmer-1.5-1m                 Muse Glimmer 1.5 30B Heretic NVFP4 1M (Basalt, 4090, 1x 1M, DFlash-2, vision+video).
  muse-glimmer-1.5-swarm              Muse Glimmer 1.5 30B Heretic NVFP4 Swarm (Basalt, 4090, 22x 64K, fp8, text).
  deepseek-v4.1-flash                 DeepSeek V4.1 Flash 1214 EXL3 (Basalt, 4090, 1M, dynamic vision, DSpark spec=6, overnight).
  mistral5-3080                       Concise NemoChonk Nano 95B Heretic Compact + CPU vision (Strata v0.2.37, 3080 64GB, 1x 1M).

Basalt down (2026-11-19: a game or stream runs, or the supervisor is between tiers): a request that fits the 3080
(prompt + tools within STRATA_3080_PROMPT_BUDGET, ~900K est. tokens) goes to qwen4-3080 (Strata) there; any other
request is HELD (never failed, and nothing is loaded on the 4090 for it) until the supervisor brings Basalt back, at
most HOLD_MAX_HOURS. While it waits, a streaming reply carries SSE comment lines and a plain reply leading spaces
every HOLD_KEEPALIVE_SEC, so the client's connection stays open; then the request runs on Basalt as if it had just
arrived. Overrides in gateway/config.json: {"hold_max_hours": 4, "hold_keepalive_sec": 15}.
  qwen4-3080                           CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS via Strata on the RTX 3080 worker
                                       (<worker-3080-ip>:8080): 1x 1M default, tools, CPU vision, reasoning, cyber cvec.
  gemma-3080                           Backwards-compatible alias routing to qwen4-3080.
  jev-decision                         Jev mode: the last user message becomes a /v1/decision call (router :8082,
                                       PS5 first / 4090 fallback). Choices come from a line like "options: a | b | c", a [a|b|c]
                                       bracket, "- a" bullet lines, or default to yes/no. A pasted JSON object with
                                       instructions/schema/contexts is sent as is. Replies with the answer and its
                                       probability.

Every request needs "Authorization: Bearer <key>" (secrets/gateway-key.txt). Listens on 0.0.0.0:8090;
tsdproxy or tailscale serve publishes it as https://llm-api.your-tailnet.ts.net (tailnet only).
Configure backend addresses via gateway/config.json or GATEWAY_* environment variables.
"""
import asyncio
import collections
import json
import os
import re
import subprocess
import sys
import time
import uuid
from contextlib import aclosing
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientConnectionResetError, ClientSession, ClientTimeout, ServerDisconnectedError, TCPConnector, web

ROOT = Path(__file__).resolve().parent
# Holds config.json, secrets/ with the gateway's own keys, and gateway.log. `gvs5h-router setup` tries settings in a folder of their own.
HOME = Path(os.environ.get("GATEWAY_HOME") or ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gvs5h_routing as _routing  # noqa: E402
from gvs5h_routing import (  # noqa: E402
    ModelCatalog,
    RouteRequest,
    detect_explicit_model_request,
    inspect_request_media_and_tokens,
    map_effort_for_model,
    normalize_cluster_state,
    resolve_context_promotion,
    select_route,
)

# Optional: models on machines added with `gvs5h-router nodes add`. The package sits next to
# this file on the control plane and in gvs5h-router/ in the repo. Without it the gateway serves only its own models.
if (ROOT.parent / "gvs5h-router" / "gvs5h_router").is_dir():
    sys.path.append(str(ROOT.parent / "gvs5h-router"))
try:
    from gvs5h_router import in_gateway as added_machines
except ImportError:
    added_machines = None

import chats  # noqa: E402
from chats import text_of  # noqa: E402
import failing_checks  # noqa: E402
from loop_guard import LoopGuard, is_stuck, let_finish, question  # noqa: E402

# One key per machine (2026-11-18): secrets\gateway-key.txt is "desktop" (PC, MacBook); every
# secrets\keys\<label>.txt adds a key named <label>. Delete a file to cut that machine off (read at each request).
KEY_DIR = HOME / "secrets" / "keys"


def load_keys():
    keys = {(HOME / "secrets" / "gateway-key.txt").read_text(encoding="utf-8").strip(): "desktop"}
    if KEY_DIR.is_dir():
        for f in KEY_DIR.glob("*.txt"):
            k = f.read_text(encoding="utf-8").strip()
            if k:
                keys[k] = f.stem
    return keys
STATUS_FILE = ROOT.parent / "state" / "desktop-status.json"
ROUTER_FILE = ROOT.parent / "state" / "router.json"
MONITOR_CACHE_TTL_SEC = 1.0
MONITOR_PROBE_TIMEOUT_SEC = 4.0
# A node whose probes fail right after a good poll is usually busy (full slots, profile swap), not down:
# keep its last good state this long before calling it offline. Basalt gets longer while the supervisor
# still has it as the active tier.
NODE_PROBE_GRACE_SEC = 30.0
BASALT_PROBE_GRACE_SEC = 120.0
SESSION_ID_HEADERS = (
    "x-session-id",
    "x-basalt-session-id",
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-affinity",
    "x-grok-conv-id",
    "x-grok-session-id",
)
try:
    _CONF = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
except Exception:
    _CONF = {}
# For other people's hardware: no models of its own, only the machines added with `gvs5h-router nodes add` and this one.
ONLY_ADDED = bool(_CONF.get("only_added_machines", False))
HOLD_MAX_HOURS = float(_CONF.get("hold_max_hours", 4))        # a held request gives up after this long
HOLD_KEEPALIVE_SEC = float(_CONF.get("hold_keepalive_sec", 15))
HOLD_POLL_SEC = 5
LOOP_GUARD = bool(_CONF.get("loop_guard", True))              # false: never stop a model that repeats itself
# Whether a decision model may say that a model's thinking goes in circles. Not set: only the small one below may.
LOOP_JUDGE = _CONF.get("loop_judge")
SMALL_MODELS = _CONF.get("small_models")                      # folder with the models of small_models/, None: don't use them
# Addresses that need a key for everything and only get models and chats, such as a machine that runs coding agents.
_restricted = (_CONF.get("restricted_clients") or {}).get("addresses", ())
RESTRICTED_ADDRESSES = frozenset([_restricted] if isinstance(_restricted, str) else _restricted)
RESTRICTED_ROUTES = frozenset({("GET", "/v1/models"), ("POST", "/v1/chat/completions")})
RESTRICTED_CHAT_FIELDS = frozenset("""
    model messages tools tool_choice parallel_tool_calls functions function_call stream stream_options n stop seed user metadata store
    temperature top_p top_k min_p typical_p presence_penalty frequency_penalty repeat_penalty repetition_penalty logit_bias logprobs
    top_logprobs max_tokens max_completion_tokens response_format reasoning reasoning_effort reasoning_budget_tokens enable_thinking
    thinking chat_template_kwargs prompt_cache_key prompt_cache_retention cache_prompt service_tier verbosity session_id
""".split())
RESTRICTED_MESSAGE_FIELDS = frozenset("""
    role content name tool_calls tool_call_id function_call refusal reasoning reasoning_content reasoning_text reasoning_details cache_control
""".split())
# Models that take tools when a client asks for them by name, though the catalog keeps them out of automatic and solver tool work
DIRECT_TOOL_MODELS = frozenset(_CONF.get("direct_tool_models") or ())
HERMES_CLIENTS = set(_CONF.get("hermes_clients", ["hermes-pc"]))
BASALT_ALT_COOLDOWN_SEC = float(_CONF.get("basalt_alt_cooldown_sec", 180))  # idle window before Hermes reclaims Basalt
M5_SPLASH_PROMPT_BUDGET = int(_CONF.get("m5_splash_prompt_budget", 900000))
LOG = HOME / "gateway.log"
DESKTOP_STATUS_URL = os.environ.get("GATEWAY_DESKTOP_STATUS_URL") or _CONF.get("desktop_status_url", "http://192.168.1.10:8089/status")
STT_HTTP = os.environ.get("GATEWAY_STT_HTTP_URL") or _CONF.get("stt_http_url", "http://127.0.0.1:10310")
STRATA = os.environ.get("GATEWAY_STRATA_URL") or _CONF.get("strata_url", "http://192.168.1.10:8081")
STRATA_3080 = os.environ.get("GATEWAY_STRATA_3080_URL") or _CONF.get("strata_3080_url", "http://192.168.1.20:8080")
STRATA_3080_GAME_WATCH = os.environ.get("GATEWAY_STRATA_3080_GAME_WATCH_URL") or _CONF.get("strata_3080_game_watch_url", "http://192.168.1.20:8089/status")
STRATA_3080_MIN_FREE_VRAM_MIB = int(_CONF.get("strata_3080_min_free_vram_mib", 8500))
GEMMA = STRATA_3080
DECISION = os.environ.get("GATEWAY_DECISION_URL") or _CONF.get("decision_url", "http://127.0.0.1:8082")
PS5 = os.environ.get("GATEWAY_PS5_URL") or _CONF.get("ps5_url", "http://192.168.1.30:8081")
PS5_DECISION_STATS = os.environ.get("GATEWAY_PS5_DECISION_STATS_URL") or _CONF.get("ps5_decision_stats_url", "http://127.0.0.1:18182/stats")

def _find_catalog_path() -> Path:
    candidates = [
        Path(os.environ["GVS5H_CATALOG_FILE"]) if os.environ.get("GVS5H_CATALOG_FILE") else None,
        ROOT / "cluster_catalog.json",
        ROOT.parent / "control-plane" / "cluster_catalog.json",
        ROOT.parent / "gvs5h-local" / "gvs5h_local" / "data" / "cluster_catalog.json",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    return ROOT.parent / "control-plane" / "cluster_catalog.json"


_CATALOG_PATH = _find_catalog_path()
_BASE_CATALOG: ModelCatalog = ModelCatalog({"models": {}}) if ONLY_ADDED else ModelCatalog.from_file(_CATALOG_PATH)


def _get_live_catalog(app=None) -> ModelCatalog:
    if hasattr(app, "get"):
        lc = app.get("live_catalog")
        if isinstance(lc, ModelCatalog):
            return lc
    return _BASE_CATALOG


def _build_gateway_models(cat: ModelCatalog) -> dict:
    """Derive gateway MODELS dispatch dict dynamically from the capability catalog."""
    out = {}
    for mid, rec in cat.all_models().items():
        kind = str(rec.get("kind") or "strata")
        entry = {
            "id": mid,
            "kind": kind,
            "ctx": int(rec.get("advertised_ctx") or rec.get("ctx") or 131072),
            "name": str(rec.get("name") or mid),
            "node": str(rec.get("node") or ""),
            "profile": str(rec.get("profile") or ""),
            "effort": rec.get("effort"),
            "minMaxTokens": rec.get("minMaxTokens"),
            "refused_params": list(rec.get("refused_params") or []),
            "clamp_xhigh_to_high": bool(rec.get("clamp_xhigh_to_high", False)),
            "preserve_warm": bool(rec.get("preserve_warm", False)),
            "allow_auto_reuse": bool(rec.get("allow_auto_reuse", False)),
            "slots": int(rec.get("slots") or 1),
        }
        if kind == "auto":
            entry["allow_apex"] = bool(rec.get("allow_apex", True))
        elif kind == "strata":
            entry["basalt_model"] = str(rec.get("backend_model") or "home")
        elif kind == "strata3080":
            entry["backend_model"] = str(rec.get("backend_model") or mid)
            entry["strata_profile"] = str(rec.get("profile") or "1m")
        elif kind == "external":
            entry["url"] = f"{M5_SPLASH}/v1/chat/completions"
            entry["backend_model"] = str(rec.get("backend_model") or mid)
            entry["backend_key_file"] = M5_SPLASH_KEY_FILE
            entry["splash_profile"] = str(rec.get("profile") or "1m")
        out[mid] = entry
        for alias in rec.get("aliases") or []:
            a = str(alias).strip()
            if a and a not in out:
                a_entry = dict(entry)
                a_entry["alias_of"] = mid
                out[a] = a_entry
    return out


def _build_strata_3080_profiles(cat: ModelCatalog) -> dict:
    out = {}
    for rec in cat.models_for_node("rtx3080"):
        mid = str(rec.get("id") or "")
        prof = str(rec.get("profile") or "").strip().lower()
        if not prof or prof in out:
            continue
        out[prof] = {
            "slots_total": int(rec.get("slots") or 1),
            "n_ctx": int(rec.get("ctx") or 65536),
            "model_id": mid,
            "backend_model": str(rec.get("backend_model") or mid),
        }
    return out


def _build_basalt_to_gateway(cat: ModelCatalog) -> dict:
    out = {}
    for rec in cat.models_for_node("rtx4090"):
        mid = str(rec.get("id") or "")
        bm = str(rec.get("backend_model") or "").strip()
        if bm and bm not in out:
            out[bm] = mid
        out.setdefault(mid, mid)
        for alias in rec.get("aliases") or []:
            a = str(alias).strip()
            if a and a not in out:
                out[a] = mid
    return out


# Compatibility constants derived from the catalog (zero hardcoded model sets in control flow!)
QWEN4_MODEL = _BASE_CATALOG.default_model_for_node("rtx4090") or "qwen4-35b-a3b"
QWEN4_BATCH_MODEL = _BASE_CATALOG.normalize_backend_model("rtx4090", "home-batch") or "qwen4-35b-a3b-batch"
QWEN4_SWARM_MODEL = _BASE_CATALOG.resolve_id("qwen4-35b-a3b-swarm")
QWEN4_MICRO_MODEL = _BASE_CATALOG.resolve_id("qwen4-35b-a3b-micro")
QWEN4_SWARM_32K_MODEL = _BASE_CATALOG.resolve_id("qwen4-35b-a3b-swarm-32k")
QWEN4_3080_MODEL = _BASE_CATALOG.default_model_for_node("rtx3080") or "qwen4-3080"
QWEN4_3080_SWARM_MODEL = _BASE_CATALOG.normalize_backend_model("rtx3080", None, profile="swarm") or "qwen4-3080-swarm"
QWEN4_3080_MICRO_MODEL = _BASE_CATALOG.normalize_backend_model("rtx3080", None, profile="micro") or "qwen4-3080-micro"
QWEN4_3080_256K_MODEL = _BASE_CATALOG.normalize_backend_model("rtx3080", None, profile="256k") or "qwen4-3080-256k"
MISTRAL5_3080_MODEL = _BASE_CATALOG.normalize_backend_model("rtx3080", None, profile="mistral5") or "mistral5-3080"
QWEN4_M5_MODEL = _BASE_CATALOG.default_model_for_node("m5_pro") or "qwen4-m5-pro"
QWEN4_M5_1M_MODEL = "qwen4-m5-pro-1m"
QWEN4_M5_512K_MODEL = "qwen4-m5-pro-512k"
QWEN4_M5_SWARM_MODEL = "qwen4-m5-pro-swarm"
QWEN4_M5_MICRO_MODEL = "qwen4-m5-pro-micro"
GVS5H_AUTO_MODEL = "gvs5h-auto"
GVS5H_DAILY_MODEL = "gvs5h-daily"
STRATA_3080_MODEL_DISPLAY = "CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS"
STRATA_3080_DISPLAY_BY_ID = {
    "": STRATA_3080_MODEL_DISPLAY,
    **{
        str(rec.get("backend_model") or rec.get("id") or ""): str(rec.get("name") or rec.get("id") or "").split(" (")[0]
        for rec in _BASE_CATALOG.models_for_node("rtx3080")
    },
}
STRATA_3080_PROMPT_BUDGET = int(_CONF.get("strata_3080_prompt_budget", 900000))
STRATA_3080_SSH_HOST = os.environ.get("GATEWAY_STRATA_3080_SSH_HOST") or _CONF.get("strata_3080_ssh_host", "user@192.168.1.20")
STRATA_3080_SSH_KEY = str(ROOT / "secrets" / "strata-3080-ssh.key")
STRATA_3080_SSH_KNOWN_HOSTS = str(ROOT.parent / "ssh" / "known_hosts_3080")
STRATA_3080_SWITCH_SCRIPT = r"C:\HomeLLM\scripts\switch-strata-3080.ps1"
STRATA_3080_SWAP_TIMEOUT_SEC = 180
STRATA_3080_MIN_DWELL_SEC = float(_CONF.get("strata_3080_min_dwell_sec", 45.0))
STRATA_3080_PROFILES = _build_strata_3080_profiles(_BASE_CATALOG)
MISTRAL5_NANO_MODEL = _BASE_CATALOG.model_for_4090_tier("apex")
MISTRAL5_NANO_1M_MODEL = str((_BASE_CATALOG.get(MISTRAL5_NANO_MODEL) or {}).get("promote_to") or "mistral5-nano-1m")
MISTRAL5_NANO_VISION_MODEL = str((_BASE_CATALOG.get(MISTRAL5_NANO_MODEL) or {}).get("vision_promote_to") or "mistral5-nano-vision")
MISTRAL5_NANO_1M_PROMOTE_TOKENS = int((_BASE_CATALOG.get(MISTRAL5_NANO_MODEL) or {}).get("promote_threshold_tokens") or 420000)
DEEPSEEK_V41_MODEL = _BASE_CATALOG.model_for_4090_tier("deepseek")
MUSE_GLIMMER_MODEL = _BASE_CATALOG.model_for_4090_tier("glimmer")
MUSE_GLIMMER_1M_MODEL = str((_BASE_CATALOG.get(MUSE_GLIMMER_MODEL) or {}).get("promote_to") or "muse-glimmer-1.5-1m")
MUSE_GLIMMER_SWARM_MODEL = "muse-glimmer-1.5-swarm"
MUSE_GLIMMER_1M_PROMOTE_TOKENS = int((_BASE_CATALOG.get(MUSE_GLIMMER_MODEL) or {}).get("promote_threshold_tokens") or 420000)
MUSE_GLIMMER_MODELS = frozenset(mid for mid, r in _BASE_CATALOG.all_models().items() if r.get("family") == _BASE_CATALOG.family_of(MUSE_GLIMMER_MODEL))
HEAVY_BASALT_MODELS = frozenset(
    str(r.get("id") or "") for r in _BASE_CATALOG.models_for_node("rtx4090")
    if r.get("preserve_warm") or r.get("overnight_only")
)
BASALT_SESSION_HEADERS = (
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-id",
    "x-session-affinity",
    "x-grok-conv-id",
    "x-grok-session-id",
)
M5_SPLASH = os.environ.get("GATEWAY_M5_SPLASH_URL") or _CONF.get("m5_splash_url", "http://100.64.0.10:8095")
M5_SPLASH_KEY_FILE = ROOT / "backend-keys" / "m5-splash.txt"


def _m5_splash_control_base():
    u = urlsplit(M5_SPLASH)
    host = u.hostname or "100.64.0.10"
    return f"{u.scheme or 'http'}://{host}:8096"


M5_SPLASH_CONTROL = _m5_splash_control_base()
M5_SPLASH_SWAP_TIMEOUT_SEC = 90
M5_SPLASH_PROFILES = {
    "1m": {"slots_total": 1, "max_context": 1048576, "model": QWEN4_M5_MODEL},
    "512x2": {"slots_total": 2, "max_context": 524288, "model": QWEN4_M5_MODEL},
}
MODELS = _build_gateway_models(_BASE_CATALOG)
# Home Assistant's decision prompt stays cached on the 3080 only while nothing else uses /v1/decision. After another
# caller's decision, re-send HA's exact payload (rebuilt from live HA by eval\build_payload.py) so the next voice
# command is a cache hit (~0.2 s instead of 0.6-0.9 s).
HA_PAYLOAD = ROOT.parent / "eval" / "payload_template.json"
HA_BUILDER = ROOT.parent / "eval" / "build_payload.py"
REWARM_DELAY = 1.5       # seconds after the last other decision (a batch of calls re-warms once)
REBUILD_EVERY = 900      # seconds between payload rebuilds (devices, aliases, groups change rarely)


def log(msg):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def tier():
    try:
        return json.loads(STATUS_FILE.read_text(encoding="utf-8-sig")).get("tier")
    except Exception:
        return None


def decision_machine():
    try:
        route = json.loads(ROUTER_FILE.read_text(encoding="utf-8-sig")).get("route") or {}
        d = route.get("decision")
        if d == "ps5":
            return "ps5"
        if d == "local":
            return "4090"
        if d:
            return str(d)
    except Exception:
        pass
    return "4090"


def err(status, message, etype="unavailable"):
    return web.json_response({"error": {"message": message, "type": etype, "code": status}}, status=status)


def est_tokens(messages):
    return inspect_request_media_and_tokens(messages).total_prompt_tokens


def est_request_tokens(body):
    return inspect_request_media_and_tokens(
        body.get("messages") or [],
        tools=body.get("tools"),
    ).total_prompt_tokens


def flatten_preview(text, limit=240):
    try:
        if not text:
            return ""
        return " ".join(str(text).split())[:limit]
    except Exception:
        return ""


def extract_session_id(request):
    try:
        hdrs = request.headers
        for h in SESSION_ID_HEADERS:
            v = hdrs.get(h, "")
            if v and str(v).strip():
                return str(v).strip()[:128]
        # Fallback for plain dict headers in tests/proxies where casing differs
        lower_map = {str(k).lower(): str(v).strip() for k, v in hdrs.items() if v}
        for h in SESSION_ID_HEADERS:
            if lower_map.get(h):
                return lower_map[h][:128]
    except Exception:
        pass
    return ""


def chat_ids(request, messages):
    """The ID that the client sends, else those from what the chat says, the latest first. Hermes, for example, sends none."""
    sent = extract_session_id(request)
    return [sent] if sent else chats.ids(messages, request.get("client"))


def prompt_preview_chat(body):
    try:
        msgs = body.get("messages") or []
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                t = text_of(m.get("content"))
                if t:
                    return flatten_preview(t)
        if msgs and isinstance(msgs[-1], dict):
            return flatten_preview(text_of(msgs[-1].get("content")))
    except Exception:
        pass
    return ""


def prompt_preview_decision(body):
    try:
        ctxs = body.get("contexts")
        if isinstance(ctxs, list) and ctxs:
            return flatten_preview(ctxs[-1])
        return flatten_preview(body.get("instructions") or "")
    except Exception:
        return ""


def start_telemetry(request, model, target, machine, stream, prompt_preview):
    app = request.app
    seq = app.get("req_seq", 0) + 1
    app["req_seq"] = seq
    now = time.time()
    req_id = f"{int(now * 1000)}-{seq}"
    tel = {
        "id": req_id,
        "client": str(request.get("client") or ""),
        "model": str(model),
        "target": str(target),
        "machine": str(machine),
        "stream": bool(stream),
        "state": "running",
        "started_at": now,
        "_t0": time.monotonic(),
        "session_id": extract_session_id(request),
        "prompt_preview": prompt_preview,
        "response_preview": "",
        "status_code": None,
        "error": None,
        "ttft_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "_upstream_tok_s": None,
    }
    app.setdefault("inflight", {})[req_id] = tel
    request["telemetry"] = tel
    return tel


def apply_usage_and_timings(tel, obj):
    usage = obj.get("usage")
    if isinstance(usage, dict):
        if usage.get("prompt_tokens") is not None:
            tel["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
        if usage.get("completion_tokens") is not None:
            tel["completion_tokens"] = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            tel["reasoning_tokens"] = int(details.get("reasoning_tokens") or 0)
    timings = obj.get("timings")
    if isinstance(timings, dict):
        pps = timings.get("predicted_per_second")
        if pps is not None:
            try:
                v = float(pps)
                if v > 0:
                    tel["_upstream_tok_s"] = v
            except (TypeError, ValueError):
                pass


def apply_nonstream_telemetry(tel, data, status):
    if tel is None:
        return
    try:
        obj = json.loads(data)
        if not isinstance(obj, dict):
            return
        apply_usage_and_timings(tel, obj)
        choices = obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict):
                preview = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
                if preview:
                    tel["response_preview"] = flatten_preview(preview)
        elif "results" in obj:
            tel["response_preview"] = flatten_preview(json.dumps(obj["results"], ensure_ascii=False))
        if status >= 400 and not tel.get("error"):
            e = obj.get("error")
            if isinstance(e, dict):
                tel["error"] = str(e.get("message") or e)[:200]
            elif e:
                tel["error"] = str(e)[:200]
    except Exception:
        pass


class StreamTelemetry:
    """Lightweight non-blocking SSE telemetry tap. Never modifies or delays forwarded bytes."""
    __slots__ = ("content_parts", "content_len", "reasoning_parts", "reasoning_len",
                 "line_buf", "tail_buf", "got_first")

    def __init__(self):
        self.content_parts = []
        self.content_len = 0
        self.reasoning_parts = []
        self.reasoning_len = 0
        self.line_buf = b""
        self.tail_buf = b""
        self.got_first = False

    def feed(self, chunk, tel):
        if not chunk:
            return
        try:
            if not self.got_first:
                self.got_first = True
                if tel is not None and not tel.get("ttft_s"):
                    tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
            if len(chunk) >= 4096:
                self.tail_buf = chunk[-4096:]
            else:
                self.tail_buf = (self.tail_buf + chunk)[-4096:]
            if self.content_len < 240:
                buf = self.line_buf + chunk
                lines = buf.split(b"\n")
                self.line_buf = lines[-1] if len(lines[-1]) <= 4096 else b""
                need_reasoning = self.content_len == 0 and self.reasoning_len < 240
                for raw in lines[:-1]:
                    raw = raw.strip()
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if not payload or payload == b"[DONE]":
                        continue
                    if b'"content"' not in payload and not (need_reasoning and b'"reasoning' in payload):
                        continue
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    choices = obj.get("choices")
                    if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
                        continue
                    delta = choices[0].get("delta") or {}
                    if not isinstance(delta, dict):
                        continue
                    c = delta.get("content")
                    if isinstance(c, str) and c and self.content_len < 240:
                        self.content_parts.append(c)
                        self.content_len += len(c)
                        need_reasoning = False
                    elif need_reasoning:
                        r = delta.get("reasoning_content") or delta.get("reasoning")
                        if isinstance(r, str) and r:
                            self.reasoning_parts.append(r)
                            self.reasoning_len += len(r)
                            need_reasoning = self.reasoning_len < 240
                if self.content_len >= 240:
                    self.line_buf = b""
        except Exception:
            pass

    def finalize(self, tel):
        if tel is None:
            return
        try:
            preview_raw = "".join(self.content_parts) if self.content_parts else "".join(self.reasoning_parts)
            if preview_raw:
                tel["response_preview"] = flatten_preview(preview_raw)
            parsed_any = False
            for raw in self.tail_buf.split(b"\n"):
                raw = raw.strip()
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                if not payload or payload == b"[DONE]":
                    continue
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    parsed_any = True
                    apply_usage_and_timings(tel, obj)
            if not parsed_any and (tel.get("status_code") or 200) >= 400 and not tel.get("error"):
                try:
                    obj = json.loads(self.tail_buf)
                    if isinstance(obj, dict) and obj.get("error"):
                        e = obj["error"]
                        tel["error"] = str(e.get("message") if isinstance(e, dict) else e)[:200]
                except Exception:
                    pass
        except Exception:
            pass


def finish_telemetry(app, tel):
    if tel is None:
        return
    try:
        app.setdefault("inflight", {}).pop(tel["id"], None)
        finished_at = time.time()
        duration_s = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
        status_code = int(tel["status_code"]) if tel["status_code"] is not None else 500
        ok = 200 <= status_code < 300
        ct = int(tel.get("completion_tokens") or 0)
        up_tps = tel.get("_upstream_tok_s")
        if up_tps is not None and up_tps > 0:
            tok_s = round(float(up_tps), 2)
        elif ct > 0:
            tok_s = round(ct / max(duration_s, 0.05), 2)
        else:
            tok_s = 0.0
        entry = {
            "id": tel["id"],
            "ts": round(finished_at, 3),
            "started_at": round(tel["started_at"], 3),
            "finished_at": round(finished_at, 3),
            "client": tel["client"],
            "model": tel["model"],
            "target": tel["target"],
            "machine": tel["machine"],
            "stream": bool(tel["stream"]),
            "status_code": status_code,
            "ok": ok,
            "error": tel["error"] if not ok else None,
            "duration_s": duration_s,
            "ttft_s": round(float(tel.get("ttft_s") or 0.0), 3),
            "prompt_tokens": int(tel.get("prompt_tokens") or 0),
            "completion_tokens": ct,
            "reasoning_tokens": int(tel.get("reasoning_tokens") or 0),
            "tok_s": tok_s,
            "session_id": tel["session_id"],
            "prompt_preview": tel["prompt_preview"],
            "response_preview": tel.get("response_preview") or "",
        }
        recent = app.get("recent")
        if recent is None:
            recent = collections.deque(maxlen=200)
            app["recent"] = recent
        recent.appendleft(entry)
    except Exception:
        pass


def unsafe_chat_part(body):
    """What in a restricted client's chat could make an engine open a file or an address, None when nothing can."""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return "a body without a list of messages"
    if unknown := body.keys() - RESTRICTED_CHAT_FIELDS:
        return f"the field {min(unknown)!r}"
    for message in body["messages"]:
        if not isinstance(message, dict):
            return "a message that is no object"
        if unknown := message.keys() - RESTRICTED_MESSAGE_FIELDS:
            return f"the message field {min(unknown)!r}"
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        for part in content if isinstance(content, list) else [content]:
            if not isinstance(part, dict):
                return "a message part that is no object"
            picture = part.get("image_url")
            if part.get("type") == "text" and part.keys() <= {"type", "text", "cache_control"} and isinstance(part.get("text"), str):
                continue
            if (part.get("type") == "image_url" and part.keys() <= {"type", "image_url", "cache_control"} and isinstance(picture, dict)
                    and picture.keys() <= {"url", "detail"} and str(picture.get("url")).startswith("data:image/")):
                continue
            return "a message part that is neither text nor a picture as a data:image/ URL"
    return None


async def refuse_restricted(request):
    """The error for a restricted client's request with a valid key, None when it may pass. chat() refuses decision models."""
    if (request.method, request.raw_path.partition("?")[0]) not in RESTRICTED_ROUTES:
        return err(403, "this machine may only list models and send chats", "forbidden")
    if any(name.lower().startswith("x-gvs5h-") for name in request.headers):
        return err(403, "this machine may not use X-GVS5H headers", "forbidden")
    if request.method != "POST":
        return None
    try:
        unsafe = unsafe_chat_part(await request.json())
    except ValueError:
        unsafe = "a body that is not JSON"
    return err(400, f"not allowed from this machine: {unsafe}", "invalid_request_error") if unsafe else None


@web.middleware
async def auth(request, handler):
    restricted = (request.remote or "").removeprefix("::ffff:") in RESTRICTED_ADDRESSES
    if not restricted and (request.path in ("/health", "/") or request.path.startswith("/v1/audio/")):
        return await handler(request)
    auth_header = request.headers.get("Authorization", "")
    label = load_keys().get(auth_header[7:].strip()) if auth_header.startswith("Bearer ") else None
    if not label:
        return err(401, "missing or wrong API key", "auth")
    request["client"] = label
    if restricted:
        request["restricted"] = True
        if (refused := await refuse_restricted(request)) is not None:
            return refused
    return await handler(request)


async def health(_):
    return web.json_response({"status": "ok", "tier_4090": tier()})


GVS5H_PRESETS_SERVE = os.path.expanduser(
    os.environ.get("GVS5H_PRESETS_SERVE") or _CONF.get("gvs5h_presets_serve", "~/gvs5h-local/presets.json")
)


async def gvs5h_presets(request):
    """Shared gvs5h-local presets + live merged catalog in one RTT for every client machine."""
    if ONLY_ADDED:
        await added_machines.ready(request.app)
        cfg = {**loop_judge_settings(request.app), **added_machines.presets(request.app)}
        return web.json_response(cfg, headers={"Cache-Control": "no-store"})
    try:
        with open(GVS5H_PRESETS_SERVE, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        return err(503, f"gvs5h presets unavailable: {e}", "server")
    if isinstance(cfg, dict):
        cfg = dict(cfg)
        if request is not None and judges_loops(request.app):
            cfg = {**loop_judge_settings(request.app), **cfg}
        try:
            cfg["catalog"] = _get_live_catalog(request.app if request is not None else None).to_dict()
        except Exception:
            pass
    return web.json_response(cfg, headers={"Cache-Control": "no-store"})


async def gvs5h_catalog(request):
    """Live merged cluster capability catalog (base catalog + live Basalt/Strata/Splash overlays)."""
    if ONLY_ADDED:
        await added_machines.ready(request.app)
        return web.json_response(added_machines.catalog(request.app), headers={"Cache-Control": "no-store"})
    cat = _get_live_catalog(request.app)
    return web.json_response(cat.to_dict(), headers={"Cache-Control": "no-store"})


def _gateway_breaker_telemetry(app) -> dict:
    """Return telemetry dict with open circuits (3+ upstream 5xx/transport errors in 5 min) for select_route()."""
    if not hasattr(app, "get"):
        return {}
    brk = app.get("gw_breaker") or {}
    if not isinstance(brk, dict) or not brk:
        return {}
    cutoff = time.monotonic() - 300.0
    out = {}
    for model, raw_ts in list(brk.items()):
        ts_list = [t for t in (raw_ts or []) if t >= cutoff]
        if ts_list:
            brk[model] = ts_list
        else:
            brk.pop(model, None)
        if len(ts_list) >= 3:
            out[model] = {"circuit_open": True}
    return out


def _record_gw_upstream_error(app, model: str) -> None:
    if not model or not hasattr(app, "setdefault"):
        return
    brk = app.setdefault("gw_breaker", {})
    now = time.monotonic()
    cutoff = now - 300.0
    ts_list = [t for t in (brk.get(model) or []) if t >= cutoff]
    ts_list.append(now)
    brk[model] = ts_list[-16:]


def _record_gw_upstream_success(app, model: str) -> None:
    if not model or not hasattr(app, "get"):
        return
    brk = app.get("gw_breaker")
    if isinstance(brk, dict):
        brk.pop(model, None)


def _prune_leases(app):
    leases = app.setdefault("leases", {})
    now = time.monotonic()
    for lid in [k for k, v in leases.items() if float(v.get("expires_at") or 0) <= now]:
        leases.pop(lid, None)
    return leases


def _profile_is_exclusive_single_slot(app, node: str, profile: str) -> bool:
    cat = _get_live_catalog(app)
    p = str(profile or "").strip()
    if not p:
        return False
    cid = cat.normalize_backend_model(node, p, profile=p, exact_only=True)
    if cid is None:
        cid = cat.resolve_id(p) if cat.get(p) else None
    if cid is None:
        for rec in cat.models_for_node(node):
            if str(rec.get("profile") or "").strip().lower() == p.lower():
                cid = str(rec.get("id") or "")
                break
    if cid and cat.get(cid):
        return cat.slots_of(cid) <= 1
    return False


def _reserve_node(app, node: str, profile: str, run_id: str = "") -> str | None:
    """Record an in-flight/probing node profile reservation so concurrent leases cannot race async probes."""
    if not hasattr(app, "setdefault"):
        return None
    rid = f"res-{uuid.uuid4().hex[:12]}"
    res_map = app.setdefault("active_reservations", {})
    res_map[rid] = {
        "node": str(node),
        "profile": str(profile),
        "run_id": str(run_id or ""),
        "ts": time.monotonic(),
    }
    return rid


def _release_reservation(app, res_id: str | None) -> None:
    if not res_id or not hasattr(app, "get"):
        return
    res_map = app.get("active_reservations")
    if isinstance(res_map, dict):
        res_map.pop(res_id, None)


def _conflicting_lease(
    app,
    node: str,
    profile: str,
    run_id: str = "",
    *,
    exclusive_check: bool = True,
    ignore_res_id: str | None = None,
    include_reservations: bool = False,
):
    leases = _prune_leases(app)
    p = str(profile or "").strip().lower()
    for lid, rec in leases.items():
        if rec.get("node") != node:
            continue
        if run_id and rec.get("run_id") == run_id:
            continue
        rec_p = str(rec.get("profile") or "").strip().lower()
        if rec_p != p:
            return dict(rec, lease_id=lid)
        # Exclusive 1-slot profiles (e.g. mistral5-nano, deepseek, mistral5-3080, 256k, m5 1m)
        # cannot be co-leased or hijacked by a different owner.
        if exclusive_check and _profile_is_exclusive_single_slot(app, node, rec.get("profile") or p):
            return dict(rec, lease_id=lid)
    # Check in-flight/probing node reservations ONLY when explicitly requested (e.g. gvs5h_lease_acquire)
    # so normal concurrent unleased requests queue cleanly instead of returning HTTP 409!
    if include_reservations:
        res_map = app.get("active_reservations") if hasattr(app, "get") else None
        if isinstance(res_map, dict):
            for rid, rec in list(res_map.items()):
                if rid == ignore_res_id:
                    continue
                if rec.get("node") != node:
                    continue
                if run_id and rec.get("run_id") == run_id:
                    continue
                rec_p = str(rec.get("profile") or "").strip().lower()
                if rec_p != p:
                    return dict(rec, lease_id=rid, reservation=True)
                if exclusive_check and _profile_is_exclusive_single_slot(app, node, rec.get("profile") or p):
                    return dict(rec, lease_id=rid, reservation=True)
    return None


async def gvs5h_lease_acquire(request):
    """Acquire or renew an expiring physical profile lease (returns 409 on conflict)."""
    try:
        body = await request.json()
    except Exception:
        return err(400, "body must be JSON", "invalid_request_error")
    node = str(body.get("node") or "").strip()
    profile = str(body.get("profile") or "").strip()
    run_id = str(body.get("run_id") or request.get("client") or "").strip()
    ttl_s = max(15.0, min(14400.0, float(body.get("ttl_s") or 300.0)))
    if not node or not profile:
        return err(400, "node and profile are required", "invalid_request_error")
    leases = _prune_leases(request.app)
    conflict = _conflicting_lease(
        request.app, node, profile, run_id=run_id, exclusive_check=True, include_reservations=True
    )
    if conflict:
        return web.json_response(
            {"ok": False, "error": "lease_conflict", "conflict": conflict},
            status=409,
        )
    # Renew existing lease for same (node, profile, run_id) or create a new one
    for lid, rec in leases.items():
        if rec.get("node") == node and rec.get("profile") == profile and rec.get("run_id") == run_id:
            rec["expires_at"] = time.monotonic() + ttl_s
            return web.json_response({"ok": True, "lease_id": lid, "node": node, "profile": profile, "ttl_s": ttl_s})
    lid = f"lease-{uuid.uuid4().hex[:12]}"
    leases[lid] = {
        "node": node,
        "profile": profile,
        "run_id": run_id,
        "client": str(request.get("client") or ""),
        "acquired_at": time.time(),
        "expires_at": time.monotonic() + ttl_s,
    }
    log(f"[{request.get('client')}] lease acquired {lid}: node={node} profile={profile} run={run_id} ttl={ttl_s:.0f}s")
    return web.json_response({"ok": True, "lease_id": lid, "node": node, "profile": profile, "ttl_s": ttl_s})


async def gvs5h_lease_release(request):
    lid = request.match_info.get("lease_id", "")
    leases = _prune_leases(request.app)
    removed = leases.pop(lid, None)
    return web.json_response({"ok": True, "released": bool(removed), "lease_id": lid})


async def gvs5h_route_explain(request):
    """Dry-run unified router explanation endpoint (never mutates session affinity)."""
    try:
        body = await request.json()
    except Exception:
        return err(400, "body must be JSON", "invalid_request_error")
    if ONLY_ADDED:
        if not isinstance(body, dict):
            return err(400, "body must be a JSON object", "invalid_request_error")
        await added_machines.ready(request.app)
        return web.json_response(added_machines.explain(request.app, body))
    allow_apex = bool(body.get("allow_apex", True))
    resolved_mid, reason, decision = await resolve_gvs5h_auto_detailed(
        request.app, body, allow_apex=allow_apex, request=request, persist_affinity=False
    )
    return web.json_response({
        "model": resolved_mid,
        "base_model": (decision.base_model or resolved_mid) if decision else resolved_mid,
        "reason": reason,
        "node": decision.node if decision else "",
        "profile": decision.profile if decision else "",
        "effort": decision.effort if decision else "",
        "hard_coding": bool(decision.hard_coding) if decision else False,
        "unavailable": bool(decision.unavailable) if decision else False,
        "warnings": list(decision.warnings) if decision else [],
        "ranked_candidates": list(decision.ranked_candidates) if decision else [],
    })


async def list_models(request):
    now = int(time.time())
    cat = _get_live_catalog(request.app if request is not None else None)
    models_map = _build_gateway_models(cat)
    added = added_machines.rows(request.app) if added_machines and request is not None else []
    if ONLY_ADDED:
        added = [{"id": mid, "object": "model", "created": now, "owned_by": "home", "name": name} for mid, name in (
            ("auto", "The strongest model that fits"), ("auto-fast", "The smallest model that fits"))] + added
    restricted = request is not None and request.get("restricted")   # chat() refuses decision models to these
    return web.json_response({"object": "list", "data": [
        {"id": mid, "object": "model", "created": now, "owned_by": "home", "name": m["name"],
         "context_length": m["ctx"]} for mid, m in models_map.items() if not (restricted and m["kind"] == "jev")]
        + added})


def load_small_models():
    """The small decision models, or None. A gateway that can't run them does everything else as usual."""
    if not SMALL_MODELS:
        return None
    try:
        from small_models import SmallModels
        small = SmallModels(Path(SMALL_MODELS).expanduser())
        if small.loops or small.tasks:
            return small
        log(f"small models not loaded: no loops/ or tasks/ in {SMALL_MODELS}")
    except Exception as e:
        log(f"small models not loaded: {e!r}")
    return None


def judges_loops(app):
    if not LOOP_GUARD:
        return False
    small = app.get("small_models")
    return bool(small and small.loops) if LOOP_JUDGE is None else bool(LOOP_JUDGE)


def judge_every(app):
    """How often the loop judge can look, in characters. None when that is the decision machine, which has better things to do."""
    small = app.get("small_models")
    return small.loops.look_every if small and small.loops else None


def loop_judge_settings(app):
    """For the solver, which watches its own runs, see gvs5h_local/loop_judge.py."""
    every = judge_every(app)
    return {"loop_judge": judges_loops(app), **({"loop_judge_every": every} if every else {})}


async def _ask_decision_machine(app, payload):
    async with app["session"].post(f"{DECISION}/v1/decision", json=payload, headers={"X-Gateway-Forwarded": "1"}) as r:
        status, reply = r.status, await r.read()
    schedule_rewarm(app)
    return status, reply


SMALL_STEPS_IN = 2           # seconds. The machine takes 0.3, and the solver gives up after 5
ROUTING_WAITS = 3


async def ask_decision_model(app, payload, seconds=None):
    """(status, reply bytes) of a /v1/decision request, then an HA re-warm. The small models take the questions about
    loops, so those never keep the decision machine busy, and the ones they know when that machine doesn't answer.
    After `seconds` this raises TimeoutError, but the machine still gets to finish."""
    small = app.get("small_models")
    small = small if small and small.can_answer(payload) else None
    if small and (ONLY_ADDED or small.asks_about_loops(payload)):
        return 200, json.dumps(await small.answer(payload)).encode()
    asked = asyncio.create_task(_ask_decision_machine(app, payload))
    try:
        await asyncio.wait({asked}, timeout=SMALL_STEPS_IN if small else seconds)
    finally:
        if not asked.done():
            let_finish(asked)
    if small and (not asked.done() or asked.exception() or asked.result()[0] >= 500):
        return 200, json.dumps(await small.answer(payload)).encode()
    if not asked.done():
        raise asyncio.TimeoutError
    return asked.result()


def second_try(body, model, cat):
    """The same request with settings that make repetition less likely, as far as the model takes them."""
    def at_least(key, floor, default):
        now = body.get(key)
        return max(float(now if isinstance(now, (int, float)) else default), floor)

    out = {**body, "temperature": at_least("temperature", 0.9, 0.6)}
    if cat.supports_penalties(model):
        out["presence_penalty"] = at_least("presence_penalty", 0.5, 0.0)
    return out


JUDGE_SECONDS = 3


async def thinks_in_circles(app, text):
    """Asks the decision model. An answer that comes late is a no, but the question is not cut off, because PS5LM can
    crash on that. The guard takes an error for a no."""
    asked = time.monotonic()
    status, reply = await ask_decision_model(app, question(text), seconds=120)
    return status == 200 and time.monotonic() - asked < JUDGE_SECONDS and is_stuck(json.loads(reply))


def loop_guard_for(request, body, send, model):
    """Watches the reply to `body` for a model that repeats itself. The solver does that for its own requests, so those are
    left alone. So are replies that cannot be put together again: several choices, token probabilities, and plain ones with
    tools, because engines treat an unfinished call differently in a stream."""
    headers = getattr(request, "headers", {})
    solver = headers.get("X-GVS5H-Run-Id", "").strip() or headers.get("X-GVS5H-Loop-Guard") == "client"
    watch = LOOP_GUARD and not (solver or (body.get("n") or 1) != 1 or body.get("logprobs")
                                or body.get("tools") and not body.get("stream"))
    cat = _get_live_catalog(request.app)
    return LoopGuard(body, send, (lambda b: second_try(b, model, cat)) if watch else None,
                     lambda what: log(f"[{request.get('client')}] {model}: stopped a loop ({what})"),
                     (lambda text: thinks_in_circles(request.app, text)) if judges_loops(request.app) else None,
                     judge_every=judge_every(request.app))


async def proxy(request, url, body, headers=None, response_headers=None):
    """POST body to url and pass the reply through, streaming when the client asked for it.

    2026-12-10: one retry on a connection reset before the reply starts — the keep-alive race
    (a pooled upstream connection closed by the server while a large request body is still being
    written) previously surfaced as ClientConnectionResetError('Cannot write to closing transport').
    Mid-stream resets (after headers arrive from upstream) or downstream client disconnects are
    never retried. With handler_cancellation=True, a client disconnect cancels this task and
    up.close() tears down the upstream TCP socket immediately so Basalt aborts queued swaps and
    generation.
    """
    session: ClientSession = request.app["session"]
    tel = request.get("telemetry")
    extra_hdrs = {k: str(v) for k, v in (response_headers or {}).items() if v}
    served_mid_for_brk = extra_hdrs.get("X-GVS5H-Served-Model", "")
    guard = loop_guard_for(request, body, lambda b: session.post(url, json=b, headers=headers), served_mid_for_brk)
    for attempt in (1, 2):
        upstream_replied = False
        try:
            async with guard.send(guard.body) as up:
                # A plain reply that is read as a stream only counts once it is whole, as it would without the guard.
                upstream_replied = not guard.rebuilds
                if tel is not None:
                    tel["status_code"] = up.status
                if up.status >= 500 and upstream_replied:
                    _record_gw_upstream_error(request.app, served_mid_for_brk)
                elif 200 <= up.status < 400 and upstream_replied:
                    _record_gw_upstream_success(request.app, served_mid_for_brk)
                try:
                    if not body.get("stream"):
                        status, content_type, data = await guard.read(up)
                        if guard.rebuilds:
                            if status >= 500:
                                _record_gw_upstream_error(request.app, served_mid_for_brk)
                            elif status < 400:
                                _record_gw_upstream_success(request.app, served_mid_for_brk)
                        if tel is not None:
                            tel["status_code"] = status
                            if not tel.get("ttft_s"):
                                tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
                            apply_nonstream_telemetry(tel, data, status)
                        return web.Response(body=data, status=status, content_type=content_type, headers=extra_hdrs or None)
                    stream_hdrs = {
                        "Content-Type": up.headers.get("Content-Type", "text/event-stream"),
                        "Cache-Control": "no-cache",
                        **extra_hdrs,
                    }
                    resp = web.StreamResponse(status=up.status, headers=stream_hdrs)
                    await resp.prepare(request)
                    tap = StreamTelemetry() if tel is not None else None
                    try:
                        async with aclosing(guard.chunks(up)) as chunks:
                            async for chunk in chunks:
                                await resp.write(chunk)
                                if tap is not None:
                                    tap.feed(chunk, tel)
                    finally:
                        if tap is not None:
                            tap.finalize(tel)
                    await resp.write_eof()
                    return resp
                except BaseException:
                    up.close()
                    raise
        except asyncio.CancelledError:
            raise
        except (ClientConnectionResetError, ConnectionResetError, ServerDisconnectedError) as e:
            downstream_gone = request.transport is None or request.transport.is_closing()
            if not upstream_replied and not downstream_gone and attempt == 1:
                log(f"proxy: upstream reset before reply ({e!r}); retrying once")
                continue
            _record_gw_upstream_error(request.app, served_mid_for_brk)
            raise
        except Exception:
            _record_gw_upstream_error(request.app, served_mid_for_brk)
            raise


async def basalt_up(app):
    """Basalt (the strata tier) answers on 127.0.0.1:8081. Another tier's model there (the small 4B or the 27B
    loading after a game) does not count."""
    if tier() != "strata":
        return False
    try:
        async with app["session"].get(f"{STRATA}/health", timeout=ClientTimeout(total=3)) as r:
            return r.status == 200
    except Exception:
        return False


async def strata_3080_game_watch(app):
    """Fast LAN HTTP check of game-watch-3080.ps1 (:8089/status); returns dict or None."""
    try:
        async with app["session"].get(STRATA_3080_GAME_WATCH, timeout=ClientTimeout(total=1.5)) as r:
            if r.status != 200:
                return None
            data = await r.json(content_type=None)
            return data if isinstance(data, dict) else None
    except Exception:
        return None


async def strata_3080_up(app):
    """Strata on the RTX 3080 worker is available (loaded or idle-unloaded wakeable, not gaming/vram-blocked)."""
    gw = await strata_3080_game_watch(app)
    if isinstance(gw, dict) and (gw.get("gaming") or gw.get("vram_blocked")):
        return False
    try:
        async with app["session"].get(f"{STRATA_3080}/v1/status", timeout=ClientTimeout(total=3)) as r:
            if r.status != 200:
                return False
            data = await r.json(content_type=None)
            if not isinstance(data, dict) or data.get("service") != "strata":
                return False
            loaded_val = data.get("loaded")
            if not isinstance(loaded_val, bool):
                return False
            raw_mid = str(data.get("model") or "").strip()
            raw_arch = str(data.get("arch") or "").strip()
            if loaded_val:
                if not _is_known_strata_3080_model_id(raw_mid, raw_arch, allow_empty=False):
                    return False
                return True
            if data.get("auto_load") is not True:
                return False
            act_u = data.get("activity")
            if isinstance(act_u, dict) and int(act_u.get("in_flight") or 0) > 0:
                return False
            if raw_mid and not _is_known_strata_3080_model_id(raw_mid, raw_arch, allow_empty=True):
                return False
            gpu = (data.get("machine") or {}).get("gpu") or {}
            total_mib = float(gpu.get("total_mib") or 0.0)
            used_mib = float(gpu.get("used_mib") or 0.0)
            if total_mib > 0 and (total_mib - used_mib) < STRATA_3080_MIN_FREE_VRAM_MIB:
                return False
            return True
    except Exception:
        return False


gemma_up = strata_3080_up


def fits_3080(body):
    return est_request_tokens(body) <= STRATA_3080_PROMPT_BUDGET


def basalt_model_of(m):
    return m.get("basalt_model", "home")


async def m5_splash_up(app):
    try:
        async with app["session"].get(f"{M5_SPLASH}/health", timeout=ClientTimeout(total=3)) as r:
            return r.status == 200
    except Exception:
        return False


async def heavy_basalt_loaded(app):
    """Return the loaded/loading preserve_warm/overnight/unknown model id on Basalt, else None."""
    cat = _get_live_catalog(app)
    try:
        async with app["session"].get(f"{STRATA}/v1/models", timeout=ClientTimeout(total=2)) as r:
            if r.status == 200:
                data = (await r.json()).get("data") or []
                for item in data:
                    mid = item.get("id")
                    st = (item.get("status") or {}).get("value")
                    if st not in ("loaded", "loading"):
                        continue
                    cid = cat.normalize_backend_model("rtx4090", mid, exact_only=True)
                    if cid is None:
                        return mid
                    rec = cat.get(cid)
                    if rec is None or rec.get("unknown_live"):
                        return mid
                    if rec.get("preserve_warm") or rec.get("overnight_only"):
                        return cid
    except Exception:
        pass
    return None


def _basalt_slots_active_hint(app) -> int:
    mc = app.get("monitor_cache") if hasattr(app, "get") else None
    n4 = ((mc or {}).get("nodes") or {}).get("rtx4090") or {}
    live4 = n4.get("live") if isinstance(n4.get("live"), dict) else {}
    return int(live4.get("active_slots") or 0)


async def alt_basalt_active(app):
    """True while a non-'home' Basalt model is in-flight, within its idle cooldown, or currently loading on Basalt."""
    if app.get("alt_basalt_inflight", 0) > 0:
        return True
    last_ts = app.get("alt_basalt_last_ts", 0.0)
    if last_ts and (time.monotonic() - last_ts) < BASALT_ALT_COOLDOWN_SEC:
        return True
    try:
        async with app["session"].get(f"{STRATA}/v1/models", timeout=ClientTimeout(total=2)) as r:
            if r.status == 200:
                data = (await r.json()).get("data") or []
                for item in data:
                    if item.get("id") != "home" and (item.get("status") or {}).get("value") == "loading":
                        return True
    except Exception:
        pass
    return False


def _served_headers(request, served_model: str, served_profile: str = "") -> dict:
    hdrs = {"X-GVS5H-Served-Model": str(served_model)}
    if served_profile:
        hdrs["X-GVS5H-Served-Profile"] = str(served_profile)
    req_m = request.get("requested_model") if hasattr(request, "get") else None
    if req_m and str(req_m) != str(served_model):
        hdrs["X-GVS5H-Requested-Model"] = str(req_m)
        hdrs["X-GVS5H-Substituted"] = "1"
    rr = request.get("route_reason") if hasattr(request, "get") else None
    if rr:
        hdrs["X-GVS5H-Route-Reason"] = str(rr)[:240]
    return hdrs


async def _pick_offload_3080_model(app, body, cat, *, prefer_frontier: bool = False, fp=None):
    """Pick a 3080 model for overflow/offload matching its active profile & modality/context limits."""
    if fp is None:
        fp = inspect_request_media_and_tokens(
            body.get("messages") or [],
            tools=body.get("tools"),
            requested_max_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
        )
    if "video" in fp.modalities:
        return None
    need_toks = fp.total_footprint_tokens
    # Never touch a foreign or busy-legacy 3080 model before considering ANY 3080 offload (including prefer_frontier)!
    mc = app.get("monitor_cache") if hasattr(app, "get") else None
    n3 = ((mc or {}).get("nodes") or {}).get("rtx3080") or {}
    active_m = n3.get("active_model")
    if active_m and not _is_known_strata_3080_model_id(str(active_m), ""):
        return None
    if int(n3.get("slots_active") or 0) > 0 and active_m:
        rec3 = cat.get(active_m)
        if not (rec3 and not rec3.get("unknown_live") and cat.node_of(active_m) == "rtx3080"):
            return None
    if prefer_frontier:
        front = cat.normalize_backend_model("rtx3080", None, profile="mistral5")
        if front and need_toks <= cat.ctx_of(front) and fp.modalities <= cat.modalities_of(front):
            return front
    if (
        active_m
        and cat.is_node_model(active_m, "rtx3080")
        and not cat.is_preserve_warm(active_m)
        and fp.modalities <= cat.modalities_of(active_m)
        and need_toks <= cat.ctx_of(active_m)
    ):
        return active_m
    if need_toks <= min(STRATA_3080_PROMPT_BUDGET, cat.ctx_of(QWEN4_3080_MODEL)) and fp.modalities <= cat.modalities_of(QWEN4_3080_MODEL):
        return QWEN4_3080_MODEL
    m256 = cat.normalize_backend_model("rtx3080", None, profile="256k")
    if m256 and need_toks <= cat.ctx_of(m256) and fp.modalities <= cat.modalities_of(m256):
        return m256
    return None


async def strata(request, body, m):
    app = request.app
    client = request.get("client")
    tel = request.get("telemetry")
    cat = _get_live_catalog(app)
    models_map = _build_gateway_models(cat)
    bm = basalt_model_of(m)
    req_mid = str(request.get("requested_model") or m.get("id") or body.get("model") or bm)
    req_run_id = request.headers.get("X-GVS5H-Run-Id", "").strip() if hasattr(request, "headers") else ""
    no_sub = (request.headers.get("X-GVS5H-No-Substitute", "").strip() == "1") if hasattr(request, "headers") else False
    fp = inspect_request_media_and_tokens(
        body.get("messages") or [],
        tools=body.get("tools"),
        requested_max_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
    )
    est = fp.total_prompt_tokens
    can_m5 = (fp.modalities <= {"text"}) and (fp.total_footprint_tokens <= M5_SPLASH_PROMPT_BUDGET)
    can_3080 = ("video" not in fp.modalities)

    # Enforce active 4090 profile leases across ALL routes (Opus B11 + Astra #4 exclusive 1-slot check)
    lease_conflict = _conflicting_lease(app, "rtx4090", bm, run_id=req_run_id, exclusive_check=True)
    if lease_conflict:
        if bm == "home" and not no_sub:
            if can_m5 and await m5_splash_up(app):
                log(f"[{client}] 4090 leased ({lease_conflict['profile']}): overflow -> {QWEN4_M5_MODEL}")
                if tel is not None:
                    tel["machine"], tel["target"], tel["state"] = "m5", QWEN4_M5_MODEL, "overflow"
                return await external(request, body, models_map[QWEN4_M5_MODEL])
            m3 = await _pick_offload_3080_model(app, body, cat, fp=fp) if (can_3080 and await strata_3080_up(app)) else None
            if m3 and m3 in models_map:
                log(f"[{client}] 4090 leased ({lease_conflict['profile']}): overflow -> {m3}")
                if tel is not None:
                    tel["machine"], tel["target"], tel["state"] = "3080", m3, "overflow"
                return await strata3080(request, body, models_map[m3])
        return err(
            409,
            f"RTX 4090 is leased to {lease_conflict['profile']} (run={lease_conflict.get('run_id')}); cannot evict for {bm}",
            "lease_conflict",
        )

    if bm != "home":
        # Protect a loaded overnight/unknown model (e.g., DeepSeek) from casual alt swaps unless same model
        heavy_loaded = await heavy_basalt_loaded(app)
        heavy_prof = (cat.profile_of(heavy_loaded) or heavy_loaded) if heavy_loaded else None
        heavy_is_protected = bool(
            heavy_loaded
            and heavy_prof != bm
            and (cat.is_overnight_only(heavy_loaded) or (cat.get(heavy_loaded) or {}).get("unknown_live", cat.get(heavy_loaded) is None))
        )
        has_own_lease_for_bm = bool(
            req_run_id
            and any(
                rec.get("node") == "rtx4090" and rec.get("profile") == bm and rec.get("run_id") == req_run_id
                for rec in _prune_leases(app).values()
            )
        )
        if heavy_is_protected and not has_own_lease_for_bm:
            if not no_sub and can_3080 and await strata_3080_up(app):
                want_front = cat.rank_of(req_mid) >= 4
                m3f = await _pick_offload_3080_model(app, body, cat, prefer_frontier=want_front, fp=fp)
                if m3f and m3f in models_map:
                    log(f"[{client}] 4090 holding protected {heavy_loaded}: routing {req_mid} -> {m3f}")
                    if tel is not None:
                        tel["machine"], tel["target"], tel["state"] = "3080", m3f, "overflow"
                    return await strata3080(request, body, models_map[m3f])
            return err(
                409,
                f"RTX 4090 is holding protected {heavy_loaded}; cannot evict for {bm}",
                "lease_conflict",
            )
        app["alt_basalt_inflight"] = app.get("alt_basalt_inflight", 0) + 1
        app["alt_basalt_last_ts"] = time.monotonic()
        res_id = None
        try:
            # Atomic check-and-reserve before async basalt_up probe so no conflicting lease races dispatch!
            lc_now = _conflicting_lease(app, "rtx4090", bm, run_id=req_run_id, exclusive_check=True)
            if lc_now:
                return err(
                    409,
                    f"RTX 4090 is reserved/leased to {lc_now['profile']} (run={lc_now.get('run_id')}); cannot dispatch {bm}",
                    "lease_conflict",
                )
            res_id = _reserve_node(app, "rtx4090", bm, req_run_id)
            if await basalt_up(app):
                lc_post = _conflicting_lease(app, "rtx4090", bm, run_id=req_run_id, exclusive_check=True, ignore_res_id=res_id)
                if lc_post:
                    return err(
                        409,
                        f"RTX 4090 lease conflict with {lc_post['profile']} during probe; cannot dispatch {bm}",
                        "lease_conflict",
                    )
                return await to_basalt(request, body, m)
            _release_reservation(app, res_id)
            res_id = None
            t = tier()
            if not no_sub and can_3080 and await strata_3080_up(app):
                want_front = cat.rank_of(req_mid) >= 4
                m3 = await _pick_offload_3080_model(app, body, cat, prefer_frontier=want_front, fp=fp)
                if m3 and m3 in models_map:
                    log(f"[{client}] Basalt down (tier {t}): ~{est} tokens -> {m3} on the 3080 (requested {req_mid})")
                    if tel is not None:
                        tel["machine"] = "3080"
                        tel["target"] = m3
                    return await strata3080(request, body, models_map[m3])
            if no_sub:
                return err(503, f"RTX 4090 unavailable for {req_mid} and X-GVS5H-No-Substitute=1 is set")
            return await hold(request, body, m, t, est)
        finally:
            _release_reservation(app, res_id)
            app["alt_basalt_inflight"] = max(0, app.get("alt_basalt_inflight", 1) - 1)
            app["alt_basalt_last_ts"] = time.monotonic()

    alt_active = await alt_basalt_active(app)
    heavy_loaded = await heavy_basalt_loaded(app)
    # Gemini A3 / Opus #5: An IDLE, unleased mistral5-nano on the 4090 must NOT hijack explicit 22-slot
    # home batches onto 1-lane M5! Only overflow when heavy model is overnight/unknown, actively serving,
    # within alt cooldown, or for background HERMES_CLIENTS.
    heavy_is_overnight_or_unknown = bool(
        heavy_loaded
        and (cat.is_overnight_only(heavy_loaded) or (cat.get(heavy_loaded) or {}).get("unknown_live", cat.get(heavy_loaded) is None))
    )
    heavy_is_busy = bool(heavy_loaded and (alt_active or _basalt_slots_active_hint(app) > 0))
    should_overflow_home = bool(
        heavy_is_overnight_or_unknown
        or heavy_is_busy
        or (client in HERMES_CLIENTS and (alt_active or bool(heavy_loaded)))
    )
    if should_overflow_home and not no_sub:
        why = f"holding {heavy_loaded}" if heavy_loaded else "busy with alt model"
        if can_m5 and await m5_splash_up(app):
            log(f"[{client}] Basalt {why}: routing to {QWEN4_M5_MODEL} (MacBook, ~{est} tokens)")
            if tel is not None:
                tel["machine"] = "m5"
                tel["target"] = QWEN4_M5_MODEL
                tel["state"] = "overflow"
            return await external(request, body, models_map[QWEN4_M5_MODEL])
        m3 = await _pick_offload_3080_model(app, body, cat, fp=fp) if (can_3080 and await strata_3080_up(app)) else None
        if m3 and m3 in models_map:
            log(f"[{client}] Basalt {why}: routing to {m3} (3080, ~{est} tokens)")
            if tel is not None:
                tel["machine"] = "3080"
                tel["target"] = m3
                tel["state"] = "overflow"
            return await strata3080(request, body, models_map[m3])
        if heavy_is_overnight_or_unknown:
            return err(409, f"RTX 4090 is holding protected {heavy_loaded} and no compatible overflow node is available", "lease_conflict")
        if client in HERMES_CLIENTS and alt_active:
            return await hold(request, body, m, tier(), est, wait_for_alt=True)
    elif heavy_is_overnight_or_unknown and no_sub:
        return err(409, f"RTX 4090 is holding protected {heavy_loaded} and X-GVS5H-No-Substitute=1 is set", "lease_conflict")

    res_home = None
    try:
        lc_h = _conflicting_lease(app, "rtx4090", bm, run_id=req_run_id, exclusive_check=True)
        if lc_h:
            return err(409, f"RTX 4090 is leased to {lc_h['profile']} (run={lc_h.get('run_id')}); cannot evict for {bm}", "lease_conflict")
        res_home = _reserve_node(app, "rtx4090", bm, req_run_id)
        if await basalt_up(app):
            lc_post = _conflicting_lease(app, "rtx4090", bm, run_id=req_run_id, exclusive_check=True, ignore_res_id=res_home)
            if lc_post:
                return err(
                    409,
                    f"RTX 4090 lease conflict with {lc_post['profile']} during probe; cannot dispatch {bm}",
                    "lease_conflict",
                )
            return await to_basalt(request, body, m)
    finally:
        _release_reservation(app, res_home)
    t = tier()
    if not no_sub and can_3080 and await strata_3080_up(app):
        m3 = await _pick_offload_3080_model(app, body, cat, fp=fp)
        if m3 and m3 in models_map:
            log(f"[{client}] Basalt down (tier {t}): ~{est} tokens, tools={len(body.get('tools') or [])} -> {m3} on the 3080")
            if tel is not None:
                tel["machine"] = "3080"
                tel["target"] = m3
            return await strata3080(request, body, models_map[m3])
    if no_sub:
        return err(503, f"RTX 4090 unavailable for {req_mid} and X-GVS5H-No-Substitute=1 is set")
    return await hold(request, body, m, t, est)


async def hold(request, body, m, t, est, wait_for_alt=False):
    """Keep the client's connection open until Basalt is back (or HOLD_MAX_HOURS pass), then answer from it."""
    client, stream = request.get("client"), bool(body.get("stream"))
    tel = request.get("telemetry")
    if tel is not None:
        tel["state"] = "holding"
    why = "Basalt busy with another model" if wait_for_alt else f"Basalt down (tier {t})"
    log(f"[{client}] HOLD: {why}, ~{est} tokens, tools={len(body.get('tools') or [])}: waiting up "
        f"to {HOLD_MAX_HOURS:g} h for the 4090 (nothing is loaded for it)")
    served_m = str(body.get("model") or basalt_model_of(m))
    resp = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream" if stream else "application/json", "Cache-Control": "no-cache",
        "X-Home-Queued": f"waiting for the 4090 ({why})",
        **_served_headers(request, served_m, basalt_model_of(m))})
    await resp.prepare(request)
    t0 = time.monotonic()
    last_beat = t0
    bm = basalt_model_of(m)
    req_run_id = request.headers.get("X-GVS5H-Run-Id", "").strip() if hasattr(request, "headers") else ""
    try:
        while (
            (not await basalt_up(request.app))
            or (wait_for_alt and await alt_basalt_active(request.app))
            or bool(_conflicting_lease(request.app, "rtx4090", bm, run_id=req_run_id, exclusive_check=True))
        ):
            now = time.monotonic()
            if now - t0 > HOLD_MAX_HOURS * 3600:
                log(f"[{client}] HOLD gave up after {(now - t0) / 60:.0f} min")
                if tel is not None:
                    tel["status_code"] = 503
                    tel["error"] = "hold timeout"
                msg = {"error": {"message": f"the 4090 (Basalt) stayed busy for {HOLD_MAX_HOURS:g} h; try again later",
                                 "type": "unavailable", "code": 503}}
                await resp.write((f"data: {json.dumps(msg)}\n\ndata: [DONE]\n\n" if stream
                                  else json.dumps(msg)).encode())
                await resp.write_eof()
                return resp
            if now - last_beat >= HOLD_KEEPALIVE_SEC:
                # an SSE comment, or whitespace before the JSON body: clients ignore both
                await resp.write(f": queued, waiting for the 4090 ({(now - t0) / 60:.1f} min)\n\n".encode()
                                 if stream else b" ")
                last_beat = now
            await asyncio.sleep(HOLD_POLL_SEC)
    except (ConnectionResetError, asyncio.CancelledError):
        log(f"[{client}] HOLD: the client left after {(time.monotonic() - t0) / 60:.1f} min")
        raise
    log(f"[{client}] HOLD over after {(time.monotonic() - t0) / 60:.1f} min: Basalt is back, running the request")
    if tel is not None:
        tel["state"] = "running"
    prepare_basalt(body, m)
    res_hold = _reserve_node(request.app, "rtx4090", bm, req_run_id)
    guard = loop_guard_for(request, body, lambda b: request.app["session"].post(
        f"{STRATA}/v1/chat/completions", json=b, headers=basalt_session_headers(request) or None), str(m.get("id") or served_m))
    try:
        async with guard.send(guard.body) as up:
            if tel is not None:
                tel["status_code"] = up.status
            tap = StreamTelemetry() if (tel is not None and stream) else None
            try:
                if up.status != 200:
                    log(f"[{client}] after HOLD Basalt answered {up.status}")
                if stream:
                    async with aclosing(guard.chunks(up)) as chunks:
                        async for chunk in chunks:
                            await resp.write(chunk)
                            if tap is not None:
                                tap.feed(chunk, tel)
                else:
                    status, _, data = await guard.read(up)
                    if tel is not None:
                        tel["status_code"] = status
                        if not tel.get("ttft_s"):
                            tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
                        apply_nonstream_telemetry(tel, data, status)
                    await resp.write(data)
            except BaseException:
                up.close()
                raise
            finally:
                if tap is not None:
                    tap.finalize(tel)
    finally:
        _release_reservation(request.app, res_hold)
    await resp.write_eof()
    return resp


MISTRAL5_NANO_MODELS = frozenset(
    mid for mid, r in _BASE_CATALOG.all_models().items()
    if r.get("family") == _BASE_CATALOG.family_of(MISTRAL5_NANO_MODEL)
)


def clamp_reasoning_effort(body, mid, m, *, cat=None):
    """Clamp xhigh/max -> high only for models whose catalog sets clamp_xhigh_to_high=True."""
    if m.get("kind") not in ("strata", "strata3080", "external"):
        return body
    cat = cat or _BASE_CATALOG
    should_clamp = bool(m.get("clamp_xhigh_to_high", (cat.get(mid) or {}).get("clamp_xhigh_to_high", False)))
    if not should_clamp:
        return body
    changed = False
    eff = body.get("reasoning_effort")
    if isinstance(eff, str) and eff.strip().lower() in ("xhigh", "max"):
        body = dict(body)
        body["reasoning_effort"] = "high"
        changed = True
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        ceff = ctk.get("reasoning_effort")
        if isinstance(ceff, str) and ceff.strip().lower() in ("xhigh", "max"):
            if not changed:
                body = dict(body)
            ctk2 = dict(ctk)
            ctk2["reasoning_effort"] = "high"
            body["chat_template_kwargs"] = ctk2
    return body


def prepare_basalt(body, m):
    body["model"] = m.get("basalt_model", "home")
    if m.get("experimental_speed_projection"):
        body["experimental_speed_projection"] = True
    min_mt = m.get("minMaxTokens")
    if min_mt:
        for k in ("max_tokens", "max_completion_tokens"):
            if k in body and body[k] is not None:
                try:
                    if int(body[k]) < min_mt:
                        body[k] = min_mt
                except (TypeError, ValueError):
                    pass
    if m.get("effort") is None:   # the client's own settings (Hermes)
        return
    body["reasoning_effort"] = m["effort"]
    body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}),
                                    "enable_thinking": m["effort"] != "none", "reasoning_effort": m["effort"]}
    if m["effort"] == "low":
        # 2026-11-18: hard thinking cap for the everyday coding-agent level (as the 4090 agent report used);
        # Strata wraps up the thinking at the cap and answers from there
        body["reasoning_budget_tokens"] = 4096


def basalt_session_headers(request):
    return {h: v for h in BASALT_SESSION_HEADERS if (v := request.headers.get(h, "").strip())}


async def to_basalt(request, body, m):
    served_mid = str(m.get("id") or body.get("model") or m.get("basalt_model") or QWEN4_MODEL)
    prepare_basalt(body, m)
    return await proxy(
        request,
        f"{STRATA}/v1/chat/completions",
        body,
        headers=basalt_session_headers(request) or None,
        response_headers=_served_headers(request, served_mid, basalt_model_of(m)),
    )


async def _proxy_external(request, body, m):
    served_mid = str(m.get("id") or m.get("backend_model") or QWEN4_M5_MODEL)
    body = dict(body)
    body["model"] = str(m.get("backend_model") or served_mid)
    headers = basalt_session_headers(request)
    key_file = m.get("backend_key_file")
    if key_file:
        key = Path(key_file).read_text(encoding="utf-8").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
    return await proxy(
        request,
        m["url"],
        body,
        headers=headers or None,
        response_headers=_served_headers(request, served_mid, str(m.get("splash_profile") or "1m")),
    )


async def external(request, body, m):
    """Route to an external OpenAI-compatible backend (e.g., Splash on M5 Pro), independent of 4090 tier."""
    if m.get("splash_profile"):
        return await splash_m5(request, body, m)
    return await _proxy_external(request, body, m)


class SplashM5UnavailableError(Exception):
    pass


def _detect_m5_splash_profile(m5_status):
    if not isinstance(m5_status, dict):
        return None
    mp = m5_status.get("memory_plan") if isinstance(m5_status.get("memory_plan"), dict) else {}
    budget = mp.get("budget") if isinstance(mp.get("budget"), dict) else {}
    caps = m5_status.get("capabilities") if isinstance(m5_status.get("capabilities"), dict) else {}
    slots = int(
        m5_status.get("max_concurrent_requests")
        or m5_status.get("slots_total")
        or budget.get("concurrent_requests")
        or budget.get("maximum_batch_width")
        or 0
    )
    max_ctx = int(
        m5_status.get("maximum_context_tokens")
        or m5_status.get("max_context")
        or caps.get("max_context_tokens")
        or 0
    )
    if slots == 1:
        return "1m"
    if slots >= 2:
        return "512x2"
    if max_ctx > 524288:
        return "1m"
    if max_ctx > 0:
        return "512x2"
    return None


async def _m5_splash_control_healthy(app):
    try:
        async with app["session"].get(
            f"{M5_SPLASH_CONTROL}/health", timeout=ClientTimeout(total=3)
        ) as r:
            return r.status == 200
    except Exception:
        return False


async def m5_splash_probe_profile(app):
    """Return (available, profile_name, reason) from M5 Pro Splash /status.

    If Splash :8095 is not ready or unreachable but the :8096 profile controller
    is healthy, return (True, None, None) so SplashM5Coordinator can recover/start
    the requested profile via POST :8096/switch.
    """
    key = _read_m5_key()
    headers = {"Authorization": f"Bearer {key}"} if key else None
    reason = None
    try:
        async with app["session"].get(
            f"{M5_SPLASH}/status", headers=headers, timeout=ClientTimeout(total=6)
        ) as r:
            if r.status == 200:
                st = await r.json(content_type=None)
                if isinstance(st, dict):
                    if st.get("ready", False):
                        return True, _detect_m5_splash_profile(st), None
                    reason = "Splash on M5 Pro is not ready"
                else:
                    reason = "Splash /status returned invalid JSON"
            else:
                reason = f"Splash /status returned HTTP {r.status}"
    except Exception as e:
        detail = str(e) or type(e).__name__
        reason = f"Splash on M5 Pro unreachable: {detail}"
    if await _m5_splash_control_healthy(app):
        return True, None, None
    return False, None, reason


async def _run_m5_splash_switch(app, profile):
    """POST {"profile": profile} to the M5 Pro Splash profile controller on :8096."""
    key = _read_m5_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    url = f"{M5_SPLASH_CONTROL}/switch"
    try:
        async with app["session"].post(
            url,
            json={"profile": profile},
            headers=headers or None,
            timeout=ClientTimeout(total=M5_SPLASH_SWAP_TIMEOUT_SEC),
        ) as r:
            text = (await r.text()).strip()
            if r.status != 200:
                detail = text[:300] if text else f"HTTP {r.status}"
                raise SplashM5UnavailableError(
                    f"Failed switching M5 Pro Splash to profile '{profile}': {detail}"
                )
            try:
                data = json.loads(text) if text else {}
            except Exception:
                data = {"raw": text[:200]}
            if isinstance(data, dict) and data.get("ok") is False:
                raise SplashM5UnavailableError(
                    f"M5 Pro Splash rejected profile '{profile}': {data.get('error') or text[:200]}"
                )
            return text[:200] or "ok"
    except SplashM5UnavailableError:
        raise
    except asyncio.TimeoutError:
        raise SplashM5UnavailableError(
            f"Timed out switching M5 Pro Splash to profile '{profile}' after {M5_SPLASH_SWAP_TIMEOUT_SEC}s"
        )
    except Exception as e:
        raise SplashM5UnavailableError(
            f"M5 Pro Splash control endpoint ({M5_SPLASH_CONTROL}) unreachable for profile '{profile}': {e}"
        )


class SplashM5LeaseConflictError(SplashM5UnavailableError):
    pass


class SplashM5Coordinator:
    """Async slot-capped reader/writer & profile-drain coordinator for Splash on the M5 Pro.

    - Enforces atomic slot cap (`slots_total` for active profile) and exclusive node leases.
    - Drains in-flight requests to 0 before swapping profiles, then wakes all compatible waiters.
    """
    def __init__(self):
        self.cond = asyncio.Condition()
        self.active_profile = None
        self.inflight = 0
        self.swapping = False
        self.pending_swappers = 0
        self.waiting_by_profile = {}
        self._active_res = []

    def _slot_cap(self, profile):
        spec = M5_SPLASH_PROFILES.get(profile) or {}
        return max(1, int(spec.get("slots_total") or 1))

    async def acquire(self, app, target_profile, request=None):
        client = request.get("client") if request is not None else ""
        tel = request.get("telemetry") if request is not None else None
        req_run_id = request.headers.get("X-GVS5H-Run-Id", "").strip() if (request is not None and hasattr(request, "headers")) else ""
        async with self.cond:
            self.waiting_by_profile[target_profile] = self.waiting_by_profile.get(target_profile, 0) + 1
            try:
                while True:
                    conflict = _conflicting_lease(app, "m5_pro", target_profile, run_id=req_run_id, exclusive_check=True)
                    if conflict:
                        raise SplashM5LeaseConflictError(
                            f"M5 Pro Splash is leased to {conflict['profile']} (run={conflict.get('run_id')}); cannot admit {target_profile}"
                        )
                    cap = self._slot_cap(target_profile)
                    if (
                        not self.swapping
                        and self.active_profile == target_profile
                        and self.pending_swappers == 0
                        and self.inflight < cap
                    ):
                        rid = _reserve_node(app, "m5_pro", target_profile, req_run_id)
                        self._active_res.append((app, rid))
                        self.inflight += 1
                        return rid
                    if self.swapping or (self.active_profile == target_profile and (self.inflight >= cap or self.pending_swappers > 0)):
                        await self.cond.wait()
                        continue

                    self.pending_swappers += 1
                    try:
                        while self.swapping or self.inflight > 0:
                            await self.cond.wait()
                        conflict = _conflicting_lease(app, "m5_pro", target_profile, run_id=req_run_id, exclusive_check=True)
                        if conflict:
                            raise SplashM5LeaseConflictError(
                                f"M5 Pro Splash is leased to {conflict['profile']} (run={conflict.get('run_id')}); cannot admit {target_profile}"
                            )
                        if self.active_profile == target_profile:
                            if self.inflight < self._slot_cap(target_profile):
                                rid = _reserve_node(app, "m5_pro", target_profile, req_run_id)
                                self._active_res.append((app, rid))
                                self.inflight += 1
                                self.cond.notify_all()
                                return rid
                            continue
                        self.swapping = True
                    finally:
                        self.pending_swappers -= 1

                    swap_ok = False
                    new_profile = self.active_profile
                    prev_state = tel.get("state") if tel is not None else None
                    res_id = _reserve_node(app, "m5_pro", target_profile, req_run_id)
                    try:
                        self.cond.release()
                        try:
                            avail, live_profile, reason = await m5_splash_probe_profile(app)
                            if not avail:
                                new_profile = None
                                msg = (f"Splash (qwen4-m5-pro) unavailable: {reason}."
                                       if reason else
                                       "Splash (qwen4-m5-pro) isn't available on the M5 Pro right now.")
                                raise SplashM5UnavailableError(msg)
                            conflict = _conflicting_lease(
                                app, "m5_pro", target_profile, run_id=req_run_id, exclusive_check=True, ignore_res_id=res_id
                            )
                            if conflict:
                                raise SplashM5LeaseConflictError(
                                    f"M5 Pro Splash lease conflict with {conflict['profile']} during probe"
                                )
                            if live_profile == target_profile:
                                new_profile = target_profile
                                swap_ok = True
                            else:
                                if tel is not None:
                                    tel["state"] = "swapping"
                                t0 = time.monotonic()
                                log(f"[{client}] M5 Pro Splash swap: {live_profile or 'unknown'} -> {target_profile}")
                                out = await _run_m5_splash_switch(app, target_profile)
                                dt = time.monotonic() - t0
                                log(f"[{client}] M5 Pro Splash swap complete ({dt:.2f}s): {out}")
                                new_profile = target_profile
                                swap_ok = True
                                mc = app.get("monitor_cache")
                                if isinstance(mc, dict):
                                    mc["ts"] = 0.0
                        finally:
                            if tel is not None and prev_state is not None:
                                tel["state"] = prev_state
                            await self.cond.acquire()
                    except BaseException:
                        _release_reservation(app, res_id)
                        self.active_profile = new_profile if swap_ok else None
                        self.swapping = False
                        self.cond.notify_all()
                        raise
                    else:
                        self.active_profile = new_profile
                        self.swapping = False
                        self._active_res.append((app, res_id))
                        self.inflight += 1
                        self.cond.notify_all()
                        return res_id
            finally:
                rem = self.waiting_by_profile.get(target_profile, 1) - 1
                if rem <= 0:
                    self.waiting_by_profile.pop(target_profile, None)
                else:
                    self.waiting_by_profile[target_profile] = rem

    async def release(self, invalidate=False, res_id=None):
        async with self.cond:
            self.inflight = max(0, self.inflight - 1)
            if res_id is not None:
                for i, (r_app, r_id) in enumerate(self._active_res):
                    if r_id == res_id:
                        self._active_res.pop(i)
                        _release_reservation(r_app, r_id)
                        break
            elif self._active_res:
                r_app, r_id = self._active_res.pop()
                _release_reservation(r_app, r_id)
            if invalidate:
                self.active_profile = None
            self.cond.notify_all()


def prepare_splash_m5(body, *, cat=None):
    """Adapt reasoning fields for Splash on M5 Pro using catalog effort_map (medium->low, minimal/off->none)."""
    out = dict(body)
    cat = cat or _BASE_CATALOG
    rb = out.pop("reasoning_budget_tokens", None)
    eff = out.get("reasoning_effort")
    zero_think = False
    if isinstance(eff, str) and eff.strip():
        mapped = map_effort_for_model(cat, QWEN4_M5_MODEL, eff)
        out["reasoning_effort"] = mapped
        if mapped in ("none", "off"):
            zero_think = True
    ctk = out.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        ceff = ctk.get("reasoning_effort")
        if isinstance(ceff, str) and ceff.strip():
            ctk2 = dict(ctk)
            cmapped = map_effort_for_model(cat, QWEN4_M5_MODEL, ceff)
            ctk2["reasoning_effort"] = cmapped
            if cmapped in ("none", "off"):
                ctk2["enable_thinking"] = False
                zero_think = True
            out["chat_template_kwargs"] = ctk2
    if zero_think:
        out.pop("thinking_token_budget", None)
    elif rb is not None and out.get("thinking_token_budget") is None:
        try:
            rb_int = int(rb)
            if rb_int > 0:
                out["thinking_token_budget"] = rb_int
        except (TypeError, ValueError):
            pass
    return out


async def splash_m5(request, body, m):
    """Route to Splash on M5 Pro (every M5 model name uses the 1m profile, 1 lane up to 1M)."""
    app = request.app
    coord: SplashM5Coordinator = app["splash_m5_coord"]
    target_profile = m.get("splash_profile", "1m")
    try:
        res_id = await coord.acquire(app, target_profile, request)
    except SplashM5LeaseConflictError as e:
        return err(409, str(e), "lease_conflict")
    except SplashM5UnavailableError as e:
        return err(503, str(e))
    invalidate = False
    try:
        return await _proxy_external(request, prepare_splash_m5(body, cat=_get_live_catalog(app)), m)
    except (ConnectionResetError, ClientConnectionResetError, ServerDisconnectedError, OSError):
        invalidate = True
        raise
    finally:
        await coord.release(invalidate=invalidate, res_id=res_id)


class Strata3080UnavailableError(Exception):
    pass


class Strata3080LeaseConflictError(Strata3080UnavailableError):
    pass


def _is_known_strata_3080_model_id(model_id="", arch="", *, allow_empty=True) -> bool:
    """Single-source-of-truth check delegated to gvs5h_routing.is_known_managed_3080_model_id."""
    return _routing.is_known_managed_3080_model_id(_BASE_CATALOG, model_id, arch, allow_empty=allow_empty)


async def _strata_3080_live_inflight(app) -> int | None:
    """Probe live Strata 3080 `activity.in_flight` before switching (fail closed -> None on timeout/error/foreign/incomplete status).

    Returns 0 when no HTTP session is attached (isolated unit tests mocking strata_3080_probe_profile without a session)
    or when /v1/status returns HTTP 200 with explicit boolean `loaded` confirming an auto-loadable unloaded instance
    (without foreign model) or a loaded managed Strata instance with explicit `activity.in_flight == 0`.
    """
    if not hasattr(app, "get") or app.get("session") is None:
        return 0
    try:
        async with app["session"].get(f"{STRATA_3080}/v1/status", timeout=ClientTimeout(total=2)) as r:
            if r.status != 200:
                return None
            st = await r.json(content_type=None)
            if not isinstance(st, dict) or st.get("service") != "strata":
                return None
            loaded = st.get("loaded")
            if not isinstance(loaded, bool):
                return None
            raw_mid = str(st.get("model") or "").strip()
            raw_arch = str(st.get("arch") or "").strip()
            if not loaded:
                if st.get("auto_load") is not True:
                    return None
                act_u = st.get("activity")
                if isinstance(act_u, dict) and int(act_u.get("in_flight") or 0) > 0:
                    return max(1, int(act_u["in_flight"]))
                if raw_mid and not _is_known_strata_3080_model_id(raw_mid, raw_arch):
                    return None
                return 0
            if not _is_known_strata_3080_model_id(raw_mid, raw_arch, allow_empty=False):
                return None
            act = st.get("activity")
            if not isinstance(act, dict) or act.get("in_flight") is None:
                return None
            return max(0, int(act["in_flight"]))
    except Exception:
        return None


def _detect_strata_3080_profile(slots, n_ctx, model_id="", arch=""):
    mid = str(model_id or "").strip().lower()
    arch_s = str(arch or "").strip().lower()
    if mid and not _is_known_strata_3080_model_id(mid, arch_s):
        return None
    if arch_s == "nemochonk" or "nemochonk" in mid or "mistral5" in mid or "mistral-5" in mid:
        return "mistral5"
    for pname in ("1m", "256k", "64k", "swarm", "micro"):
        spec = STRATA_3080_PROFILES.get(pname)
        if spec and slots == spec["slots_total"] and n_ctx == spec["n_ctx"]:
            return pname
    if n_ctx >= 524288:
        return "1m" if "1m" in STRATA_3080_PROFILES else "256k"
    if n_ctx >= 131072 or (slots == 1 and n_ctx > 65536):
        return "256k"
    if slots >= 8 or (0 < n_ctx <= 16384):
        return "micro"
    if slots >= 4 or (0 < n_ctx <= 32768):
        return "swarm"
    if 0 < n_ctx <= 65536:
        return "64k"
    if slots > 0 or n_ctx > 0:
        return "1m" if "1m" in STRATA_3080_PROFILES else "64k"
    return None


async def strata_3080_probe_profile(app):
    """Return (available, profile_name, block_reason) from Strata 3080 + game-watch.

    available is True when Strata is loaded OR idle-unloaded and wakeable (not gaming/vram-blocked).
    """
    gw = await strata_3080_game_watch(app)
    if isinstance(gw, dict):
        if gw.get("gaming"):
            return False, None, f"3080 is gaming ({gw.get('reason') or 'game detected'})"
        if gw.get("vram_blocked"):
            return False, None, f"3080 VRAM is blocked ({gw.get('reason') or 'low free VRAM'})"
    try:
        async with app["session"].get(f"{STRATA_3080}/v1/status", timeout=ClientTimeout(total=3)) as r:
            if r.status != 200:
                return False, None, None
            st = await r.json(content_type=None)
            if not isinstance(st, dict) or st.get("service") != "strata":
                return False, None, None
            loaded_val = st.get("loaded")
            if not isinstance(loaded_val, bool):
                return False, None, "Strata 3080 status missing 'loaded' flag"
            if not loaded_val:
                if st.get("auto_load") is not True:
                    return False, None, "Strata 3080 is unloaded and auto_load is not enabled"
                act_u = st.get("activity")
                if isinstance(act_u, dict) and int(act_u.get("in_flight") or 0) > 0:
                    return False, None, "Strata 3080 reports in-flight work while unloaded"
                raw_unloaded_m = str(st.get("model") or "").strip()
                if raw_unloaded_m and not _is_known_strata_3080_model_id(raw_unloaded_m, str(st.get("arch") or "")):
                    return False, None, f"3080 holds foreign model ({raw_unloaded_m})"
                gpu = (st.get("machine") or {}).get("gpu") or {}
                total_mib = float(gpu.get("total_mib") or 0.0)
                used_mib = float(gpu.get("used_mib") or 0.0)
                min_free = int((gw or {}).get("min_free_vram_mib") or STRATA_3080_MIN_FREE_VRAM_MIB)
                free_mib = (float(gw["vram_free_mib"]) if isinstance(gw, dict) and gw.get("vram_free_mib") is not None
                            else (total_mib - used_mib if total_mib > 0 else None))
                if free_mib is not None and free_mib < min_free:
                    return False, None, f"3080 VRAM blocked ({free_mib:.0f} MiB free < {min_free} MiB required)"
                return True, None, None
            conc = st.get("concurrency") if isinstance(st.get("concurrency"), dict) else {}
            ctx = st.get("context") if isinstance(st.get("context"), dict) else {}
            slots = int(conc.get("serving") or 1)
            n_ctx = int(ctx.get("native") or st.get("cache_max_tokens") or 0)
            raw_mid = str(st.get("model") or "").strip()
            raw_arch = str(st.get("arch") or "").strip()
            if not _is_known_strata_3080_model_id(raw_mid, raw_arch, allow_empty=False):
                return False, None, f"3080 holds unknown/foreign model ({raw_mid or 'missing'})"
            return True, _detect_strata_3080_profile(slots, n_ctx, model_id=raw_mid, arch=raw_arch), None
    except Exception:
        return False, None, None


async def _run_strata_3080_switch(profile):
    """Invoke switch-strata-3080.ps1 on the RTX 3080 worker via SSH using explicit key & known_hosts (SYSTEM-safe)."""
    cmd = [
        "ssh",
        "-i", STRATA_3080_SSH_KEY,
        "-o", f"UserKnownHostsFile={STRATA_3080_SSH_KNOWN_HOSTS}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        STRATA_3080_SSH_HOST,
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", STRATA_3080_SWITCH_SCRIPT,
        "-Profile", profile,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=STRATA_3080_SWAP_TIMEOUT_SEC)
    except asyncio.CancelledError:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        raise
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        raise Strata3080UnavailableError(f"Timed out switching 3080 Strata to profile '{profile}' after {STRATA_3080_SWAP_TIMEOUT_SEC}s")
    out = (stdout or b"").decode("utf-8", errors="replace").strip()
    err_s = (stderr or b"").decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        detail = err_s or out or f"exit code {proc.returncode}"
        raise Strata3080UnavailableError(f"Failed switching 3080 Strata to profile '{profile}': {detail[:300]}")
    return out


class Strata3080Coordinator:
    """Async slot-capped, dwell-guarded reader/writer & profile-drain coordinator for Strata on RTX 3080.

    - Concurrent requests for the active profile execute in parallel up to the profile's catalog slot cap.
    - Switching profiles wakes ALL compatible waiters concurrently (no post-switch serialization!).
    - Enforces min_dwell_s anti-thrash guard while waiters for the active profile still exist.
    - Respects active gateway leases on rtx3080 (raises Strata3080LeaseConflictError on conflicting swap).
    """
    def __init__(self, min_dwell_s: float = STRATA_3080_MIN_DWELL_SEC):
        self.cond = asyncio.Condition()
        self.active_profile = None
        self.last_switch_mono = 0.0
        self.min_dwell_s = float(min_dwell_s)
        self.inflight = 0
        self.swapping = False
        self.pending_swappers = 0
        self.waiting_by_profile = {}
        self._active_res = []

    def _slot_cap(self, profile):
        spec = STRATA_3080_PROFILES.get(profile) or {}
        return max(1, int(spec.get("slots_total") or 1))

    async def acquire(self, app, target_profile, request=None):
        client = request.get("client") if request is not None else ""
        tel = request.get("telemetry") if request is not None else None
        req_run_id = request.headers.get("X-GVS5H-Run-Id", "").strip() if (request is not None and hasattr(request, "headers")) else ""
        async with self.cond:
            self.waiting_by_profile[target_profile] = self.waiting_by_profile.get(target_profile, 0) + 1
            try:
                while True:
                    # Respect active 3080 lease held by another run!
                    if hasattr(app, "get"):
                        lconf = _conflicting_lease(app, "rtx3080", target_profile, run_id=req_run_id, exclusive_check=True)
                        if lconf:
                            raise Strata3080LeaseConflictError(
                                f"RTX 3080 is leased to profile '{lconf['profile']}' (run={lconf.get('run_id')}); cannot swap to '{target_profile}'"
                            )

                    cap = self._slot_cap(target_profile)
                    active_waiters_for_cur = self.waiting_by_profile.get(self.active_profile, 0) if self.active_profile else 0
                    within_dwell = (
                        self.active_profile is not None
                        and self.min_dwell_s > 0
                        and (time.monotonic() - self.last_switch_mono) < self.min_dwell_s
                        and active_waiters_for_cur > 0
                    )
                    # Compatible waiters enter concurrently whenever slots are ALREADY active (self.inflight > 0), or in
                    # sessionless unit tests; when idle with a live HTTP session, re-probe /v1/status to catch external swaps (Astra #2)!
                    has_session = bool(hasattr(app, "get") and app.get("session") is not None)
                    fast_same_ok = (self.inflight > 0) or (not has_session)
                    if (
                        not self.swapping
                        and self.active_profile == target_profile
                        and fast_same_ok
                        and self.inflight < cap
                        and (self.pending_swappers == 0 or within_dwell)
                    ):
                        rid = _reserve_node(app, "rtx3080", target_profile, req_run_id)
                        self._active_res.append((app, rid))
                        self.inflight += 1
                        return rid
                    if self.swapping or (self.active_profile == target_profile and fast_same_ok and (self.inflight >= cap or self.pending_swappers > 0)):
                        await self.cond.wait()
                        continue

                    # Need to probe or swap to target_profile
                    self.pending_swappers += 1
                    try:
                        while True:
                            # Re-check lease AFTER every wait so a conflicting lease acquired mid-wait aborts the swap (Astra #4)
                            if hasattr(app, "get"):
                                lconf = _conflicting_lease(app, "rtx3080", target_profile, run_id=req_run_id, exclusive_check=True)
                                if lconf:
                                    raise Strata3080LeaseConflictError(
                                        f"RTX 3080 is leased to profile '{lconf['profile']}' (run={lconf.get('run_id')}); cannot swap to '{target_profile}'"
                                    )
                            # Check compatible active profile BEFORE inflight > 0 so all queued compatible waiters
                            # fill slots concurrently once the first swapper completes (Astra #4)!
                            if not self.swapping and self.active_profile == target_profile and self.inflight > 0:
                                if self.inflight < self._slot_cap(target_profile):
                                    rid = _reserve_node(app, "rtx3080", target_profile, req_run_id)
                                    self._active_res.append((app, rid))
                                    self.inflight += 1
                                    self.cond.notify_all()
                                    return rid
                                await self.cond.wait()
                                continue
                            if self.swapping or self.inflight > 0:
                                await self.cond.wait()
                                continue
                            # Anti-thrash dwell check ONLY when switching AWAY from active_profile while compatible waiters remain
                            if (
                                self.active_profile is not None
                                and self.active_profile != target_profile
                                and self.min_dwell_s > 0
                                and self.waiting_by_profile.get(self.active_profile, 0) > 0
                            ):
                                rem_dwell = self.min_dwell_s - (time.monotonic() - self.last_switch_mono)
                                if rem_dwell > 0.05:
                                    try:
                                        await asyncio.wait_for(self.cond.wait(), timeout=min(rem_dwell, 1.0))
                                    except asyncio.TimeoutError:
                                        pass
                                    continue
                            break
                        self.swapping = True
                    finally:
                        self.pending_swappers -= 1

                    # Perform probe + optional swap outside the condition lock while holding a node reservation
                    swap_ok = False
                    new_profile = self.active_profile
                    prev_state = tel.get("state") if tel is not None else None
                    res_id = _reserve_node(app, "rtx3080", target_profile, req_run_id)
                    try:
                        self.cond.release()
                        try:
                            avail, live_profile, block_reason = await strata_3080_probe_profile(app)
                            if not avail:
                                new_profile = None
                                msg = (f"Strata (qwen4-3080) unavailable: {block_reason}."
                                       if block_reason else
                                       "Strata (qwen4-3080) isn't available on the 3080 right now (it is off, gaming, or VRAM-blocked).")
                                raise Strata3080UnavailableError(msg)
                            conflict = _conflicting_lease(
                                app, "rtx3080", target_profile, run_id=req_run_id, exclusive_check=True, ignore_res_id=res_id
                            )
                            if conflict:
                                raise Strata3080LeaseConflictError(
                                    f"RTX 3080 is leased to {conflict['profile']} (run={conflict.get('run_id')}); cannot switch to {target_profile}"
                                )
                            if live_profile == target_profile:
                                new_profile = target_profile
                                swap_ok = True
                            else:
                                # Protect live Strata 3080 in-flight work even after a gateway restart (Astra #5 + Opus N1):
                                # Fail closed (never switch) if /v1/status fails, times out, lacks activity.in_flight, or becomes foreign!
                                live_busy = await _strata_3080_live_inflight(app)
                                if live_busy is None:
                                    new_profile = None
                                    raise Strata3080UnavailableError(
                                        "Strata 3080 status could not confirm an idle managed profile before switching."
                                    )
                                while live_profile != target_profile and live_busy > 0:
                                    await asyncio.sleep(0.25)
                                    avail, live_profile, block_reason = await strata_3080_probe_profile(app)
                                    if not avail:
                                        new_profile = None
                                        msg = (f"Strata (qwen4-3080) unavailable: {block_reason}."
                                               if block_reason else
                                               "Strata (qwen4-3080) isn't available on the 3080 right now (it is off, gaming, or VRAM-blocked).")
                                        raise Strata3080UnavailableError(msg)
                                    conflict = _conflicting_lease(
                                        app, "rtx3080", target_profile, run_id=req_run_id, exclusive_check=True, ignore_res_id=res_id
                                    )
                                    if conflict:
                                        raise Strata3080LeaseConflictError(
                                            f"RTX 3080 is leased to {conflict['profile']} (run={conflict.get('run_id')}); cannot switch to {target_profile}"
                                        )
                                    if live_profile == target_profile:
                                        break
                                    live_busy = await _strata_3080_live_inflight(app)
                                    if live_busy is None:
                                        new_profile = None
                                        raise Strata3080UnavailableError(
                                            "Strata 3080 status could not confirm an idle managed profile before switching."
                                        )
                                if live_profile == target_profile:
                                    new_profile = target_profile
                                    swap_ok = True
                                else:
                                    if tel is not None:
                                        tel["state"] = "swapping"
                                    t0 = time.monotonic()
                                    log(f"[{client}] 3080 Strata swap: {live_profile or 'unknown'} -> {target_profile}")
                                    out = await _run_strata_3080_switch(target_profile)
                                    dt = time.monotonic() - t0
                                    log(f"[{client}] 3080 Strata swap complete ({dt:.2f}s): {out}")
                                    new_profile = target_profile
                                    swap_ok = True
                                    mc = app.get("monitor_cache")
                                    if isinstance(mc, dict):
                                        mc["ts"] = 0.0
                        finally:
                            if tel is not None and prev_state is not None:
                                tel["state"] = prev_state
                            await self.cond.acquire()
                    except BaseException:
                        _release_reservation(app, res_id)
                        self.active_profile = new_profile if swap_ok else None
                        self.swapping = False
                        self.cond.notify_all()
                        raise
                    else:
                        if new_profile != self.active_profile:
                            self.last_switch_mono = time.monotonic()
                        self.active_profile = new_profile
                        self.swapping = False
                        self._active_res.append((app, res_id))
                        self.inflight += 1
                        # Wake ALL waiters so every compatible request for new_profile runs concurrently!
                        self.cond.notify_all()
                        return res_id
            finally:
                rem = self.waiting_by_profile.get(target_profile, 1) - 1
                if rem <= 0:
                    self.waiting_by_profile.pop(target_profile, None)
                else:
                    self.waiting_by_profile[target_profile] = rem

    async def release(self, invalidate=False, res_id=None):
        async with self.cond:
            self.inflight = max(0, self.inflight - 1)
            if res_id is not None:
                for i, (r_app, r_id) in enumerate(self._active_res):
                    if r_id == res_id:
                        self._active_res.pop(i)
                        _release_reservation(r_app, r_id)
                        break
            elif self._active_res:
                r_app, r_id = self._active_res.pop()
                _release_reservation(r_app, r_id)
            if invalidate:
                self.active_profile = None
            self.cond.notify_all()


async def strata3080(request, body, m):
    """Route to Strata on the RTX 3080 using catalog refused_params and truthful served-model headers."""
    app = request.app
    coord: Strata3080Coordinator = app["strata3080_coord"]
    target_profile = m.get("strata_profile", "1m" if "1m" in STRATA_3080_PROFILES else "64k")
    # Opus #4 / Astra #6: Always report the ACTUAL serving 3080 model, NEVER the requested body["model"]!
    served_mid = str(
        m.get("id")
        or STRATA_3080_PROFILES.get(target_profile, {}).get("model_id")
        or QWEN4_3080_MODEL
    )
    try:
        res_id = await coord.acquire(app, target_profile, request)
    except Strata3080LeaseConflictError as e:
        return err(409, str(e), "lease_conflict")
    except Strata3080UnavailableError as e:
        return err(503, str(e))
    invalidate = False
    try:
        body = dict(body)
        body["model"] = m.get("backend_model", QWEN4_3080_MODEL)
        cat = _get_live_catalog(app)
        for refused in set(m.get("refused_params") or []) | set(cat.refused_params_of(served_mid)):
            body.pop(refused, None)
        return await proxy(
            request,
            f"{STRATA_3080}/v1/chat/completions",
            body,
            headers=basalt_session_headers(request) or None,
            response_headers=_served_headers(request, served_mid, target_profile),
        )
    except (ConnectionResetError, ClientConnectionResetError, ServerDisconnectedError, OSError):
        invalidate = True
        raise
    finally:
        await coord.release(invalidate=invalidate, res_id=res_id)


gemma = strata3080


OPTION_LINE = re.compile(r"^\s*(?:options?|choices?)\s*:\s*(.+)$", re.I | re.M)
BRACKET = re.compile(r"\[([^\[\]]*\|[^\[\]]*)\]")
BULLETS = re.compile(r"^\s*[-*]\s+(.+?)\s*$", re.M)


def parse_jev(text):
    """Returns (decision request body, question) from a chat message."""
    s = text.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if {"instructions", "schema", "contexts"} <= obj.keys():
                return obj, None
        except json.JSONDecodeError:
            pass
    choices, question = None, s
    m = OPTION_LINE.search(s)
    if m:
        choices = [c.strip() for c in re.split(r"\s*\|\s*|\s*,\s*", m.group(1)) if c.strip()]
        question = (s[:m.start()] + s[m.end():]).strip()
    elif BRACKET.search(s):
        b = BRACKET.search(s)
        choices = [c.strip() for c in b.group(1).split("|") if c.strip()]
        question = (s[:b.start()] + s[b.end():]).strip()
    else:
        bullets = BULLETS.findall(s)
        if len(bullets) >= 2:
            choices = bullets
            question = BULLETS.sub("", s).strip()
    field = ({"type": "enum", "choices": choices[:64], "description": question[:500] or "Pick the best answer."}
             if choices and len(choices) >= 2 else {"type": "boolean", "description": question[:500]})
    return {"model": "home", "instructions": "Read the user's message and answer its question as well as you can.",
            "schema": {"answer": field}, "contexts": [question or s]}, question


async def jev(request, body, _m):
    tel = request.get("telemetry")
    users = [x for x in body.get("messages", []) if x.get("role") == "user"]
    if not users:
        return err(400, "send a question", "invalid_request_error")
    req, _ = parse_jev(text_of(users[-1].get("content")))
    t0 = time.time()
    _, reply = await ask_decision_model(request.app, req)
    data = json.loads(reply)
    if tel is not None and not tel.get("ttft_s"):
        tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
    if "results" not in data:
        return err(502, f"decision failed: {json.dumps(data)[:300]}")
    lines = []
    for i, res in enumerate(data["results"]):
        if len(data["results"]) > 1:
            lines.append(f"**Context {i + 1}**")
        for name, f in res["fields"].items():
            v = f["value"]
            v = "yes" if v is True else "no" if v is False else v
            lines.append(f"- **{name}: {v}** ({f['probability'] * 100:.1f}% sure)")
    lines.append(f"\n_Jev mode on the home GPU, {(time.time() - t0) * 1000:.0f} ms. "
                 "Add 'options: a | b | c' to choose between answers; without it you get yes/no._")
    answer = "\n".join(lines)
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
    usage = {"prompt_tokens": data.get("usage", {}).get("prompt_tokens", 0), "completion_tokens": len(answer) // 4,
             "total_tokens": data.get("usage", {}).get("prompt_tokens", 0) + len(answer) // 4}
    if tel is not None:
        tel["status_code"] = 200
        tel["prompt_tokens"] = int(usage["prompt_tokens"] or 0)
        tel["completion_tokens"] = int(usage["completion_tokens"] or 0)
        tel["response_preview"] = flatten_preview(answer)
    if not body.get("stream"):
        return web.json_response({"id": cid, "object": "chat.completion", "created": created, "model": "jev-decision",
                                  "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                               "finish_reason": "stop"}], "usage": usage})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
    await resp.prepare(request)
    base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "jev-decision"}
    for delta, finish in (({"role": "assistant", "content": answer}, None), ({}, "stop")):
        chunk = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
    if (body.get("stream_options") or {}).get("include_usage"):
        await resp.write(f"data: {json.dumps({**base, 'choices': [], 'usage': usage})}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp


def schedule_rewarm(app):
    """Debounced: one HA re-warm REWARM_DELAY s after the last non-HA decision."""
    task = app.get("rewarm")
    if task and not task.done():
        task.cancel()
    app["rewarm"] = asyncio.create_task(rewarm(app))


async def rewarm(app):
    try:
        await asyncio.sleep(REWARM_DELAY)
        payload = app.get("ha_payload")
        if not payload:
            return
        body = dict(payload, contexts=['The user said: "status check"'])
        t0 = time.time()
        async with app["session"].post(f"{DECISION}/v1/decision", json=body,
                                       headers={"X-Gateway-Forwarded": "1"}) as r:
            data = await r.json(content_type=None)
        u = data.get("usage", {})
        log(f"re-warmed HA prompt: {u.get('cached_tokens')}/{u.get('prompt_tokens')} cached before, "
            f"{(time.time() - t0) * 1000:.0f} ms")
    except asyncio.CancelledError:
        pass
    except Exception as e:
        log(f"re-warm failed: {e!r}")


async def ha_payload_loop(app):
    """Rebuild HA's decision payload from live HA now and then; keep the last good one."""
    while True:
        try:
            r = await asyncio.to_thread(subprocess.run, [sys.executable, "-I", str(HA_BUILDER)], capture_output=True,
                                        timeout=120, cwd=str(HA_BUILDER.parent))
            if r.returncode != 0:
                log(f"payload rebuild failed: {r.stderr.decode(errors='replace')[-300:]}")
        except Exception as e:
            log(f"payload rebuild error: {e!r}")
        try:
            app["ha_payload"] = json.loads(HA_PAYLOAD.read_text(encoding="utf-8"))
        except Exception as e:
            log(f"payload read error: {e!r}")
        await asyncio.sleep(REBUILD_EVERY)


async def decision(request):
    """Plain /v1/decision passthrough for Hermes and other tools (any instructions/schema), then an HA re-warm."""
    try:
        body = await request.json()
    except Exception:
        return err(400, "body must be JSON", "invalid_request_error")
    body.setdefault("model", "home")
    tel = start_telemetry(request, "decision", "decision", decision_machine(), False, prompt_preview_decision(body))
    try:
        status, data = await ask_decision_model(request.app, body)
        tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
        tel["status_code"] = status
        apply_nonstream_telemetry(tel, data, status)
        return web.Response(body=data, status=status, content_type="application/json")
    except asyncio.CancelledError:
        tel["status_code"] = 499
        tel["error"] = "client disconnected"
        raise
    except Exception as e:
        tel["status_code"] = 502
        tel["error"] = str(e)[:200]
        raise
    finally:
        finish_telemetry(request.app, tel)



_AUTO_BASALT_TO_GATEWAY = _build_basalt_to_gateway(_BASE_CATALOG)
SESSION_AFFINITY_TTL_SEC = float(_CONF.get("session_affinity_ttl_sec", 1800.0))
PS5_SWAP_CONFIDENCE_MIN = float(_CONF.get("ps5_swap_confidence_min", 0.80))


def _last_user_text(body):
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            t = text_of(m.get("content")).strip()
            if t:
                return t
    return ""


DIFFICULTIES = ("trivial", "standard", "frontier", "extreme")
STRONGER_AFTER_FAILURES = 3        # of the same check in one job
HARD_CODING_QUESTION = (
    "Is this a hard coding task that needs deep thought: a complex algorithm, a concurrency or memory-ordering problem, "
    "reverse engineering, a subtle bug spread over several files, or a large multi-file refactor? "
    "Answer no for chat, home control, summaries, simple scripts, small edits, renames, typos or single small functions."
)


async def _ps5_classify_unified(app, user_text):
    """Single-call PS5 /v1/decision structured 3-field classifier (paired 60-prompt eval:
    60/60 is_trivial, 60/60 ui_visual, 59/60 hard_coding with 0 FN across P=0.70-0.90; 269.8 ms median vs 353.0 ms legacy).

    Always forwards X-Gateway-Forwarded: 1 and schedules HA prompt rewarm afterwards so HA voice
    cache is never evicted without being restored.
    """
    if not user_text:
        return {
            "is_trivial": True,
            "hard_coding": False,
            "hard_prob": 0.0,
            "multi_file": False,
            "ui_visual": False,
            "difficulty": "trivial",
            "source": "empty",
        }
    schema = {
        "is_trivial": {
            "type": "boolean",
            "description": "True for greetings, short factual Q&A, status checks, or explanations with no code to write or debug.",
        },
        "hard_coding": {
            "type": "boolean",
            "description": HARD_CODING_QUESTION,
        },
        "ui_visual": {
            "type": "boolean",
            "description": "True if this is primarily frontend UI, CSS, React/HTML visual design, or image/video understanding.",
        },
    }
    payload = {
        "model": "jev-decision",
        "instructions": "Classify this user request with structured booleans.",
        "schema": schema,
        "contexts": [user_text[:2500]],
    }
    try:
        status, reply = await ask_decision_model(app, payload, seconds=ROUTING_WAITS)
        if status != 200:
            return {
                "is_trivial": False, "hard_coding": False, "hard_prob": 0.0,
                "multi_file": False, "ui_visual": False, "difficulty": "standard",
                "source": f"http_{status}",
            }
        out = json.loads(reply)
        fields = ((out.get("results") or [{}])[0]).get("fields") or {}
        def _bf(k):
            f = fields.get(k) or {}
            return bool(f.get("value") is True), float(f.get("probability") or 0.0)
        is_triv, _ = _bf("is_trivial")
        hc_val, hc_prob = _bf("hard_coding")
        mf_val, _ = _bf("multi_file")
        ui_val, ui_prob = _bf("ui_visual")
        hard_coding = bool(hc_val and hc_prob >= PS5_SWAP_CONFIDENCE_MIN)
        ui_visual = bool(ui_val and ui_prob >= 0.70)
        if hard_coding:
            diff = "frontier"
        elif is_triv:
            diff = "trivial"
        else:
            diff = "standard"
        return {
            "is_trivial": is_triv,
            "hard_coding": hard_coding,
            "hard_prob": hc_prob,
            "multi_file": mf_val,
            "ui_visual": ui_visual,
            "difficulty": diff,
            "source": "small-models" if out.get("model") == "small-models" else "ps5",
        }
    except Exception:
        return {
            "is_trivial": False, "hard_coding": False, "hard_prob": 0.0,
            "multi_file": False, "ui_visual": False, "difficulty": "standard",
            "source": "fallback",
        }


def _remembered_judgement(aff, job):
    """How hard the job was judged before, in the words of _ps5_classify_unified, or None."""
    if not isinstance(aff, dict) or aff.get("job") != job or "diff" not in aff:
        return None
    return {"difficulty": aff["diff"], "hard_coding": aff["hard"], "hard_prob": aff["hc_prob"], "ui_visual": aff["ui_vis"], "source": "job"}


async def _judge_in_job(app, said, job_text, known):
    """A short reply such as "go on" is at least as hard as the job it belongs to."""
    if said == job_text:
        return await _ps5_classify_unified(app, said)

    async def of_job():
        return known or await _ps5_classify_unified(app, job_text)

    both = await asyncio.gather(of_job(), _ps5_classify_unified(app, said))
    harder = max(both, key=lambda found: (DIFFICULTIES.index(found["difficulty"]), found["hard_prob"]))
    return {**harder, "ui_visual": any(found["ui_visual"] for found in both)}


async def _ps5_hard_coding(app, user_text):
    """Backwards-compatible wrapper around _ps5_classify_unified."""
    res = await _ps5_classify_unified(app, user_text)
    return bool(res.get("hard_coding"))


async def _ps5_classify_auto(app, user_text):
    """Backwards-compatible wrapper around _ps5_classify_unified."""
    res = await _ps5_classify_unified(app, user_text)
    wt = "hard_reasoning" if res.get("hard_coding") else ("quick_chat" if res.get("is_trivial") else "single_code")
    return {
        "work_type": wt,
        "needs_apex": bool(res.get("hard_coding")),
        "hard": bool(res.get("hard_coding")),
        "hard_prob": float(res.get("hard_prob") or 0.0),
        "ui_visual": bool(res.get("ui_visual")),
        "source": res.get("source", "ps5"),
    }


def apply_auto_effort(body, mid, m, hard, *, cat=None):
    """Auto-routed requests: derive effort purely from catalog default_auto_effort / hard_auto_effort."""
    if m.get("kind") not in ("strata", "strata3080", "external"):
        return body
    if m.get("effort") is not None:
        return body
    cat = cat or _BASE_CATALOG
    rec = cat.get(mid) or {}
    cur = str(body.get("reasoning_effort") or "").strip().lower()
    if not rec.get("clamp_xhigh_to_high", False) and cur:
        return body
    if not hard and cur in ("none", "off", "minimal", "low"):
        return body
    target = str((rec.get("hard_auto_effort") if hard else rec.get("default_auto_effort")) or "high")
    eff = map_effort_for_model(cat, mid, target)
    body = dict(body)
    body["reasoning_effort"] = eff
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk["reasoning_effort"] = eff
    ctk.setdefault("enable_thinking", eff not in ("none", "off"))
    body["chat_template_kwargs"] = ctk
    return body


async def _probe_basalt_live(app):
    """Read 1s cached monitor_state when available; fall back to direct probe only if cache absent."""
    if hasattr(app, "get") and app.get("session") is not None:
        mon = await build_monitor_state(app)
        n4 = (mon.get("nodes") or {}).get("rtx4090") or {}
        cat = _get_live_catalog(app)
        warm = cat.normalize_backend_model("rtx4090", n4.get("active_model"), exact_only=True) if n4.get("loaded") else None
        live4 = n4.get("live") if isinstance(n4.get("live"), dict) else {}
        return {
            "available": bool(n4.get("available")),
            "loaded": bool(n4.get("loaded")),
            "asleep": bool(n4.get("asleep")),
            "warm_model": warm,
            "slots_total": int(live4.get("total_slots") or (cat.slots_of(warm) if warm else 0)),
            "slots_active": int(live4.get("active_slots") or 0),
            "n_ctx": int(cat.ctx_of(warm) if warm else 0),
            "reason": str(n4.get("state") or ""),
        }
    return {"available": False, "reason": "no_session"}


async def _probe_3080_live(app):
    if hasattr(app, "get") and app.get("session") is not None:
        mon = await build_monitor_state(app)
        n3 = (mon.get("nodes") or {}).get("rtx3080") or {}
        if not n3.get("available"):
            return {"available": False}
        raw_prof = str(n3.get("profile") or "").strip().lower()
        raw_act = str(n3.get("active_model") or "").strip()
        raw_ctx = int(n3.get("n_ctx") or 0)
        raw_slots = int(n3.get("slots_total") or 0)
        cat_use = (app.get("live_catalog") if hasattr(app, "get") else None) or _BASE_CATALOG
        raw_act_foreign = bool(raw_act and not _is_known_strata_3080_model_id(raw_act, allow_empty=False))
        if raw_act_foreign:
            prof_name = ""
        elif raw_prof:
            prof_name = raw_prof
        elif raw_act or raw_ctx or raw_slots:
            inferred = cat_use.normalize_backend_model("rtx3080", raw_act or None, n_ctx=raw_ctx, slots=raw_slots)
            prof_name = cat_use.profile_of(inferred) if (inferred and inferred in cat_use._models) else ""
        else:
            prof_name = "1m" if "1m" in STRATA_3080_PROFILES else "64k"
        spec = STRATA_3080_PROFILES.get(prof_name) or {}
        eff_model = (
            raw_act
            if raw_act_foreign
            else (
                spec.get("model_id")
                or raw_act
                or (f"qwen4-3080-{prof_name}" if prof_name else QWEN4_3080_MODEL)
            )
        )
        return {
            "available": True,
            "loaded": bool(n3.get("loaded")),
            "profile": prof_name or None,
            "model": eff_model,
            "ctx": int(raw_ctx or spec.get("n_ctx") or 65536),
            "slots_total": int(raw_slots or spec.get("slots_total") or 1),
            "slots_active": int(n3.get("slots_active") or 0),
            "vision": bool(n3.get("vision", True)),
        }
    return {"available": False}


async def _probe_m5_live(app):
    if hasattr(app, "get") and app.get("session") is not None:
        mon = await build_monitor_state(app)
        nm5 = (mon.get("nodes") or {}).get("m5pro") or {}
        if not (nm5.get("ok") and nm5.get("ready", True)):
            return {"available": False}
        prof_name = nm5.get("profile") if nm5.get("profile") in M5_SPLASH_PROFILES else "1m"
        spec = M5_SPLASH_PROFILES.get(prof_name) or {}
        return {
            "available": True,
            "profile": prof_name,
            "model": spec.get("model", QWEN4_M5_MODEL),
            "ctx": int(nm5.get("max_context") or spec.get("max_context") or 1048576),
            "slots_total": int(nm5.get("slots_total") or 1),
            "slots_active": int(nm5.get("slots_active") or 0),
            "vision": bool(nm5.get("vision", False)),
        }
    return {"available": False}


def _request_has_image(body):
    fp = inspect_request_media_and_tokens(body.get("messages") or [])
    return "image" in fp.modalities


def _get_session_affinity(app, session_id: str, scope_key):
    if not session_id or not hasattr(app, "get"):
        return None
    aff = app.get("session_affinity") or {}
    now = time.monotonic()
    key = (session_id, bool(scope_key) if isinstance(scope_key, bool) else str(scope_key))
    rec = aff.get(key)
    if rec and (now - float(rec.get("ts") or 0)) <= SESSION_AFFINITY_TTL_SEC:
        return rec
    return None


def _remembered_chat(app, request, messages, scope_key):
    """What the last request of this chat left, or None."""
    if request is None:
        return None
    if not (chats.has_reply(messages) or extract_session_id(request)):
        return None                          # a new chat, so what is known is from another one that opened with the same words
    return next(filter(None, (_get_session_affinity(app, chat, scope_key) for chat in chat_ids(request, messages))), None)


def _set_session_affinity(
    app,
    session_id: str,
    scope_key,
    *,
    model: str,
    promoted_model: str | None = None,
    said: str | None = None,
    job: str | None = None,
    diff: str | None = None,
    hard: bool | None = None,
    hc_prob: float | None = None,
    ui_vis: bool | None = None,
):
    if not session_id or not hasattr(app, "get"):
        return
    aff = app.setdefault("session_affinity", {})
    if len(aff) > 512:
        now = time.monotonic()
        for old in [k for k, v in aff.items() if now - float(v.get("ts") or 0) > SESSION_AFFINITY_TTL_SEC]:
            del aff[old]
    key = (session_id, bool(scope_key) if isinstance(scope_key, bool) else str(scope_key))
    rec = {
        "model": model,
        "promoted_model": promoted_model,
        "ts": time.monotonic(),
    }
    if said is not None:
        rec["said"] = said
    if job is not None:
        rec["job"] = job
    if diff is not None:
        rec["diff"] = diff
    if hard is not None:
        rec["hard"] = bool(hard)
    if hc_prob is not None:
        rec["hc_prob"] = float(hc_prob)
    if ui_vis is not None:
        rec["ui_vis"] = bool(ui_vis)
    aff[key] = rec


def _cluster_from_probes(b4090, m5, s3080, cat):
    """Build normalized cluster dict from probe dicts (used for both live cache and mocked unit tests)."""
    r4_avail = bool(b4090.get("available"))
    r4_warm = b4090.get("warm_model")
    r4_loaded = bool(b4090.get("loaded", bool(r4_warm)))
    r3_avail = bool(s3080.get("available"))
    r3_prof = s3080.get("profile")
    r3_m = s3080.get("model")
    r3_ctx_i = int(s3080.get("ctx") or 0)
    r3_slots_i = int(s3080.get("slots_total") or 0)
    r3_loaded = bool(s3080.get("loaded", r3_avail))
    r3_norm = (
        cat.normalize_backend_model("rtx3080", r3_m, profile=r3_prof, n_ctx=r3_ctx_i, slots=r3_slots_i)
        if (r3_avail and s3080.get("loaded", True) and (r3_m or r3_prof))
        else None
    )
    if r3_norm is None and r3_avail and s3080.get("loaded", True) and (r3_m or r3_prof):
        raw_s3 = str(r3_m or "").strip()
        r3_norm = (
            raw_s3
            if (raw_s3 and cat.get(raw_s3) is None)
            else (f"qwen4-3080-{r3_prof}" if r3_prof else f"{raw_s3}-legacy-{r3_slots_i}x{r3_ctx_i}")
        ) or None
    m5_avail = bool(m5.get("available"))
    return {
        "rtx4090": {
            "available": r4_avail,
            "state": "available" if r4_avail else str(b4090.get("reason") or "offline"),
            "active_model": cat.normalize_backend_model("rtx4090", r4_warm, exact_only=True) if r4_warm else None,
            "loaded": r4_loaded,
            "asleep": bool(b4090.get("asleep", False)),
            "slots_total": int(b4090.get("slots_total") or (cat.slots_of(r4_warm) if r4_warm else 0)),
            "slots_active": int(b4090.get("slots_active") or 0),
            "n_ctx": int(b4090.get("n_ctx") or (cat.ctx_of(r4_warm) if r4_warm else 0)),
        },
        "rtx3080": {
            "available": r3_avail,
            "state": "available" if r3_avail else "offline",
            "active_model": r3_norm,
            "profile": r3_prof,
            "loaded": r3_loaded,
            "slots_total": int(r3_slots_i or (cat.slots_of(r3_m) if r3_m else 2)),
            "slots_active": int(s3080.get("slots_active") or 0),
            "n_ctx": int(r3_ctx_i or 65536),
            "vision": bool(s3080.get("vision", True)),
        },
        "m5_pro": {
            "available": m5_avail,
            "state": "available" if m5_avail else "offline",
            "active_model": m5.get("model") or QWEN4_M5_MODEL if m5_avail else None,
            "profile": m5.get("profile") or "1m",
            "slots_total": int(m5.get("slots_total") or 1),
            "slots_active": int(m5.get("slots_active") or 0),
            "n_ctx": int(m5.get("ctx") or 1048576),
            "vision": bool(m5.get("vision", False)),
        },
    }


async def resolve_gvs5h_auto_detailed(app, body, *, allow_apex=True, request=None, persist_affinity=False):
    """Unified catalog-driven cluster router (shared with gvs5h-local via gvs5h_routing.select_route)."""
    if not isinstance(body.get("messages"), list):
        body["messages"] = []
    cat = _get_live_catalog(app)
    fp = inspect_request_media_and_tokens(
        body.get("messages") or [],
        tools=body.get("tools"),
        requested_max_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
    )
    user_text = _last_user_text(body)
    explicit_m, explicit_kw = detect_explicit_model_request(user_text, cat) if allow_apex else (None, None)

    msgs_list = body["messages"]
    job_text, job_start = chats.job(msgs_list)
    said, job = chats.fingerprint(user_text), chats.fingerprint(job_text)
    sid = next(iter(chat_ids(request, msgs_list)), "") if request is not None else ""
    req_run_id = request.headers.get("X-GVS5H-Run-Id", "").strip() if (request is not None and hasattr(request, "headers")) else ""
    aff = _remembered_chat(app, request, msgs_list, allow_apex)
    sess_model = aff.get("model") if isinstance(aff, dict) else None
    sess_promoted = aff.get("promoted_model") if isinstance(aff, dict) else None

    is_tool_continuation = (
        isinstance(msgs_list, list)
        and bool(msgs_list)
        and isinstance(msgs_list[-1], dict)
        and str(msgs_list[-1].get("role") or "").strip().lower() == "tool"
    )
    can_reuse_turn_cls = (
        is_tool_continuation
        and isinstance(aff, dict)
        and (aff.get("said"), aff.get("job")) == (said, job)
        and "diff" in aff
    )
    job_before = _remembered_judgement(aff, job)

    use_legacy_ps5 = (
        getattr(_ps5_classify_auto, "__module__", "") != __name__
        or getattr(_ps5_hard_coding, "__module__", "") != __name__
    )
    if allow_apex:
        if explicit_m:
            b4090, m5, s3080 = await asyncio.gather(
                _probe_basalt_live(app),
                _probe_m5_live(app),
                _probe_3080_live(app),
            )
            hard = cat.rank_of(explicit_m) >= 4
            diff = "extreme" if cat.rank_of(explicit_m) >= 5 else ("frontier" if hard else "standard")
            hc_prob = 1.0 if hard else 0.0
            ui_vis = False
            src_tag = f"explicit:{explicit_kw}"
        elif can_reuse_turn_cls:
            b4090, m5, s3080 = await asyncio.gather(
                _probe_basalt_live(app),
                _probe_m5_live(app),
                _probe_3080_live(app),
            )
            hard = bool(aff.get("hard"))
            diff = str(aff.get("diff") or "standard")
            hc_prob = float(aff.get("hc_prob") or 0.0)
            ui_vis = bool(aff.get("ui_vis"))
            src_tag = "tool_step_cache"
        elif use_legacy_ps5:
            cls, b4090, m5, s3080, hard = await asyncio.gather(
                _ps5_classify_auto(app, user_text),
                _probe_basalt_live(app),
                _probe_m5_live(app),
                _probe_3080_live(app),
                _ps5_hard_coding(app, user_text),
            )
            wt = cls.get("work_type", "single_code")
            needs_apex = bool(cls.get("needs_apex"))
            hard = bool(hard or (needs_apex and wt == "hard_reasoning"))
            diff = "frontier" if (hard or (needs_apex and wt == "hard_reasoning")) else ("trivial" if wt == "quick_chat" else "standard")
            hc_prob = 1.0 if hard else 0.0
            ui_vis = bool(cls.get("ui_visual"))
            src_tag = str(cls.get("source") or "ps5")
        else:
            cls_u, b4090, m5, s3080 = await asyncio.gather(
                _judge_in_job(app, user_text, job_text, job_before),
                _probe_basalt_live(app),
                _probe_m5_live(app),
                _probe_3080_live(app),
            )
            hard = bool(cls_u.get("hard_coding"))
            diff = str(cls_u.get("difficulty") or "standard")
            hc_prob = float(cls_u.get("hard_prob") or 0.0)
            ui_vis = bool(cls_u.get("ui_visual"))
            src_tag = str(cls_u.get("source") or "ps5")
    else:
        b4090, m5, s3080 = await asyncio.gather(
            _probe_basalt_live(app),
            _probe_m5_live(app),
            _probe_3080_live(app),
        )
        hard = False
        diff = "standard"
        hc_prob = 0.0
        ui_vis = False
        src_tag = "daily"

    if explicit_m:                           # a model the user names says nothing about how hard the job is
        judged = {k: aff[k] for k in ("diff", "hard", "hc_prob", "ui_vis")} if job_before else {}
    else:
        judged = {"diff": diff, "hard": hard, "hc_prob": hc_prob, "ui_vis": ui_vis}
    body["_gvs5h_turn_cls"] = {"said": said, "job": job, **judged}
    # Not part of what is remembered: after the check passes, the job is as hard as it was judged.
    if allow_apex and not explicit_m and (failures := failing_checks.most(msgs_list[job_start:], STRONGER_AFTER_FAILURES)) >= STRONGER_AFTER_FAILURES:
        hard, diff, hc_prob = True, "frontier", 1.0
        src_tag += f" same_check_failed_{failures}x"
    body["_gvs5h_hard"] = hard
    cluster = _cluster_from_probes(b4090, m5, s3080, cat)
    leases = _prune_leases(app) if hasattr(app, "get") else {}

    rreq = RouteRequest(
        user_text=user_text,
        footprint=fp,
        allow_apex=bool(allow_apex),
        allow_extreme=bool(explicit_m and cat.is_overnight_only(explicit_m)),
        difficulty=diff,
        difficulty_confidence=hc_prob,
        ui_visual=ui_vis,
        explicit_model=explicit_m,
        session_model=sess_model,
        session_promoted_model=sess_promoted,
        client_role="hermes" if (request is not None and request.get("client") in HERMES_CLIENTS) else "interactive",
        requested_effort=body.get("reasoning_effort"),
        run_id=req_run_id,
    )
    dec = select_route(rreq, cat, cluster, leases=leases, telemetry=_gateway_breaker_telemetry(app))
    # Opus R18 B1: Strata3080Coordinator queues, drains, and swaps catalogued 3080 profiles; retry with slots_active=0
    # when the only blocker is an active catalogued 3080 slot (leases, foreign models, and legacy 64k remain blocked!).
    r3_live = cluster.get("rtx3080") or {}
    if (
        dec.unavailable
        and r3_live.get("available")
        and int(r3_live.get("slots_active") or 0) > 0
        and cat.is_node_model(r3_live.get("active_model"), "rtx3080")
    ):
        queued = dict(cluster, rtx3080=dict(r3_live, slots_active=0))
        dec = select_route(rreq, cat, queued, leases=leases, telemetry=_gateway_breaker_telemetry(app))
    if persist_affinity and sid and not dec.unavailable:
        _set_session_affinity(
            app,
            sid,
            allow_apex,
            model=dec.base_model or dec.model,
            promoted_model=dec.model if dec.promotion_applied else None,
            **body["_gvs5h_turn_cls"],
        )
    reason = f"ps5({src_tag}) {dec.reason}"
    return dec.model, reason, dec


async def resolve_gvs5h_auto(app, body, *, allow_apex=True):
    mid, reason, _dec = await resolve_gvs5h_auto_detailed(app, body, allow_apex=allow_apex)
    return mid, reason


def apply_catalog_sampling_defaults(body, mid, cat):
    """Apply catalog sampling_defaults (e.g. DeepSeek anti-loop min_temp/top_p/presence_penalty) and strip refused_params."""
    if not isinstance(body, dict) or cat is None:
        return body
    sdef = cat.sampling_defaults_of(mid)
    refused = set(cat.refused_params_of(mid))
    if not sdef and not refused:
        return body
    out = dict(body)
    min_temp = sdef.get("min_temp")
    if min_temp is not None:
        cur_t = out.get("temperature")
        if cur_t is None:
            out["temperature"] = float(min_temp)
        else:
            try:
                ft = float(cur_t)
                if 0.0 < ft <= 0.35:
                    out["temperature"] = max(ft, float(min_temp))
            except (TypeError, ValueError):
                pass
    if out.get("top_p") is None and sdef.get("top_p") is not None:
        out["top_p"] = float(sdef["top_p"])
    if cat.supports_penalties(mid):
        if out.get("presence_penalty") is None and sdef.get("presence_penalty") is not None:
            out["presence_penalty"] = float(sdef["presence_penalty"])
    for rp in refused:
        out.pop(rp, None)
    return out


def added_model(request, model):
    """What a name means on the added machines: a model there, "auto" when we may pick, or None."""
    if not added_machines:
        return None
    return added_machines.find(request.app, model) or ("auto" if added_machines.picks(request.app, model) else None)


async def added_only(request):
    """Kinds of requests that the gateway's own models do not take. Without added machines there is no such address."""
    if request.method != "POST" or not (ONLY_ADDED or added_machines.rows(request.app, kind=None)):
        raise web.HTTPNotFound()
    try:
        body = await request.json()
        found = added_model(request, body.get("model"))
    except Exception:
        return err(400, "body must be a JSON object", "invalid_request_error")
    return await added_machine_chat(request, body, found) if found else err(404, "unknown model", "invalid_request_error")


async def added_machine_chat(request, body, found):
    """A model on an added machine. The package picks the engine and relays."""
    model, machine = str(body.get("model") or "auto"), found if found == "auto" else found.node
    tel = start_telemetry(request, model, model, machine, bool(body.get("stream")), prompt_preview_chat(body))
    tap = StreamTelemetry()

    request[added_machines.PICKED] = lambda endpoint: tel.update(machine=endpoint.node)
    request[added_machines.TAP] = lambda chunk: tap.feed(chunk, tel)
    request[added_machines.GUARD] = lambda sent, send: loop_guard_for(request, sent, send, model)
    log(f"[{request.get('client')}] {model} on {machine} stream={bool(body.get('stream'))}")
    try:
        resp = await added_machines.serve(request)
        tel["status_code"] = resp.status
        data = getattr(resp, "body", None)
        if isinstance(data, bytes):
            apply_nonstream_telemetry(tel, data, resp.status)
        if resp.status >= 400 and not tel["error"]:
            tel["error"] = f"HTTP {resp.status}"
        return resp
    except asyncio.CancelledError:
        tel["status_code"] = 499
        tel["error"] = "client disconnected"
        raise
    except Exception as e:
        tel["status_code"] = 502
        tel["error"] = type(e).__name__
        log(f"{model} error: {e!r}")
        return err(502, "connection lost")
    finally:
        tap.finalize(tel)
        finish_telemetry(request.app, tel)


async def chat(request):
    try:
        body = await request.json()
    except Exception:
        return err(400, "body must be JSON", "invalid_request_error")
    cat = _get_live_catalog(request.app)
    models_map = _build_gateway_models(cat)
    mid = str(body.get("model") or "")
    mid = mid.split("/", 1)[-1]           # tolerate "home/<model>" from some clients
    if mid in ("", "home"):
        mid = QWEN4_MODEL
    elif mid in ("auto", "gvs5h-auto"):
        mid = GVS5H_AUTO_MODEL
    elif mid in ("daily", "gvs5h-daily"):
        mid = GVS5H_DAILY_MODEL
    elif mid == "gemma-3080-think":
        mid = "gemma-3080"
    m = models_map.get(mid)
    if not m:
        if found := added_model(request, body.get("model")):
            return await added_machine_chat(request, body, found)
        if ONLY_ADDED:
            mid, models_map = str(body.get("model") or "auto"), [row["id"] for row in added_machines.rows(request.app)]
        names = f"choose one of: {', '.join(models_map)}" if models_map else "no model was found yet"
        return err(404, f"unknown model {mid!r}; {names}", "invalid_request_error")
    if m["kind"] == "jev" and request.get("restricted"):
        return err(403, "this machine may not ask the decision model", "forbidden")
    if not isinstance(body.get("messages"), list):
        return err(400, "messages must be a list", "invalid_request_error")
    routed_from = None
    allow_apex_scope = None
    hard = False
    route_dec = None
    direct_base_mid = None
    direct_promoted_mid = None
    turn_cls = None
    if m["kind"] == "auto":
        routed_from = mid
        allow_apex_scope = bool(m.get("allow_apex", True))
        resolved_mid, route_reason, route_dec = await resolve_gvs5h_auto_detailed(
            request.app, body, allow_apex=allow_apex_scope, request=request, persist_affinity=False
        )
        request["route_reason"] = route_reason
        if route_dec is not None and route_dec.unavailable:
            log(f"[{request.get('client')}] {routed_from} UNAVAILABLE ({route_reason})")
            return err(503, f"No live node satisfies request requirements ({route_reason})", "unavailable")
        log(f"[{request.get('client')}] {routed_from} -> {resolved_mid} ({route_reason})")
        mid = resolved_mid
        hard = bool(body.pop("_gvs5h_hard", False))
        turn_cls = body.pop("_gvs5h_turn_cls", None)
        body = dict(body, model=resolved_mid)
        m = models_map.get(resolved_mid) or MODELS.get(resolved_mid)
    else:
        direct_base_mid = m.get("id") or mid

    fp = inspect_request_media_and_tokens(
        body.get("messages") or [],
        tools=body.get("tools"),
        requested_max_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
    )
    sid = next(iter(chat_ids(request, body.get("messages"))), "")
    # Catalog-driven context & vision promotion for direct requests (auto already ran resolve_context_promotion!)
    if not routed_from:
        direct_scope = f"direct:{direct_base_mid}"
        aff = _remembered_chat(request.app, request, body.get("messages"), direct_scope)
        prev_prom = aff.get("promoted_model") if isinstance(aff, dict) else None
        prom_mid, prom_why = resolve_context_promotion(cat, mid, fp, prev_promoted_model=prev_prom)
        if prom_mid != mid and prom_mid in models_map:
            log(f"[{request.get('client')}] {mid} -> {prom_mid} ({prom_why})")
            mid = prom_mid
            direct_promoted_mid = prom_mid
            body = dict(body, model=mid)
            m = models_map[mid]

    # Physical context, modality, and tool eligibility admission guards (Astra #3 & #5)
    eff_ctx = cat.ctx_of(mid) or int(m.get("ctx") or 0)
    if eff_ctx > 0 and fp.total_footprint_tokens > eff_ctx:
        return err(
            400,
            f"Request footprint (~{fp.total_footprint_tokens} tokens including output/margin) exceeds {mid} context limit ({eff_ctx} tokens)",
            "context_length_exceeded",
        )
    if m.get("kind") != "jev":
        allowed_mods = cat.modalities_of(mid)
        if not fp.modalities.issubset(allowed_mods):
            return err(
                400,
                f"Model {mid} does not support requested modalities {sorted(fp.modalities - allowed_mods)} (supported: {sorted(allowed_mods)})",
                "unsupported_modality",
            )
        rec_m = cat.get(mid) or {}
        asked_by_name = mid == direct_base_mid and mid in DIRECT_TOOL_MODELS
        if fp.has_tools and not rec_m.get("supports_tools", True) and not asked_by_name:
            return err(
                400,
                f"Model {mid} has supports_tools=false and cannot serve tool-calling requests",
                "tools_not_supported",
            )

    request["requested_model"] = str(m.get("id") or mid)
    body = clamp_reasoning_effort(body, mid, m, cat=cat)
    if routed_from:
        body = apply_auto_effort(body, mid, m, hard, cat=cat)
        log(f"[{request.get('client')}] {routed_from} effort={body.get('reasoning_effort')} hard={hard}")
    body = apply_catalog_sampling_defaults(body, mid, cat)
    kind = m["kind"]
    machine = {"strata": "4090", "external": "m5", "strata3080": "3080", "jev": decision_machine()}[kind]
    target = (basalt_model_of(m) if kind == "strata"
              else m.get("backend_model", mid) if kind in ("external", "strata3080")
              else "jev-decision")
    tel = start_telemetry(request, mid, target, machine, bool(body.get("stream")), prompt_preview_chat(body))
    log(f"[{request.get('client')}] {mid} stream={bool(body.get('stream'))} msgs={len(body.get('messages', []))} tools={len(body.get('tools') or [])}")
    handler = {"strata": strata, "strata3080": strata3080, "jev": jev, "external": external}[kind]
    try:
        resp = await handler(request, body, m)
        if resp is not None:
            if tel["status_code"] is None:
                tel["status_code"] = resp.status
            if resp.status < 400 and sid:
                if routed_from and route_dec is not None:
                    _set_session_affinity(
                        request.app,
                        sid,
                        allow_apex_scope,
                        model=route_dec.base_model or mid,
                        promoted_model=route_dec.model if route_dec.promotion_applied else None,
                        **(turn_cls or {}),
                    )
                elif direct_base_mid:
                    _set_session_affinity(
                        request.app,
                        sid,
                        f"direct:{direct_base_mid}",
                        model=direct_base_mid,
                        promoted_model=direct_promoted_mid,
                    )
            if resp.status >= 400 and not tel.get("error"):
                try:
                    raw_body = getattr(resp, "body", None)
                    if raw_body:
                        obj = json.loads(raw_body)
                        if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
                            tel["error"] = str(obj["error"].get("message") or f"HTTP {resp.status}")[:200]
                except Exception:
                    pass
                if not tel.get("error"):
                    tel["error"] = f"HTTP {resp.status}"
        return resp
    except asyncio.CancelledError:
        tel["status_code"] = 499
        tel["error"] = "client disconnected"
        log(f"[{request.get('client')}] {mid}: client disconnected; cancelled upstream")
        raise
    except asyncio.TimeoutError:
        tel["status_code"] = 504
        tel["error"] = "timeout"
        return err(504, "the home model took too long to answer")
    except (ConnectionResetError, ClientConnectionResetError, ServerDisconnectedError) as e:
        tel["status_code"] = 502
        tel["error"] = type(e).__name__
        log(f"[{request.get('client')}] {mid}: connection lost ({type(e).__name__})")
        return err(502, "connection lost")
    except Exception as e:
        tel["status_code"] = 502
        tel["error"] = str(e)[:200]
        log(f"{mid} error: {e!r}")
        return err(502, f"backend error: {e}")
    finally:
        finish_telemetry(request.app, tel)


def _read_json_file(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_m5_key():
    try:
        return M5_SPLASH_KEY_FILE.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


async def _probe_json(session, url, headers=None):
    async with session.get(url, headers=headers, timeout=ClientTimeout(total=MONITOR_PROBE_TIMEOUT_SEC)) as r:
        if r.status != 200:
            return None
        return await r.json(content_type=None)


def _build_rtx4090_node(b_status, b_metrics, b_slots, b_models, status_file=None):
    st = b_status if isinstance(b_status, dict) else {}
    mt = b_metrics if isinstance(b_metrics, dict) else {}
    sl = b_slots if isinstance(b_slots, list) else []
    md = b_models if isinstance(b_models, dict) else {}
    ok = bool(isinstance(b_status, dict) or isinstance(b_metrics, dict))

    eng = mt.get("engine") if isinstance(mt.get("engine"), dict) else {}
    live_raw = mt.get("live") if isinstance(mt.get("live"), dict) else {}
    live_slots = live_raw.get("slots") if isinstance(live_raw.get("slots"), dict) else {}
    totals_raw = mt.get("totals") if isinstance(mt.get("totals"), dict) else {}
    act = st.get("activity") if isinstance(st.get("activity"), dict) else {}
    conc = st.get("concurrency") if isinstance(st.get("concurrency"), dict) else {}

    hw = mt.get("hardware") if isinstance(mt.get("hardware"), dict) else {}
    hw_gpus = hw.get("gpus") if isinstance(hw.get("gpus"), list) else []
    hw_gpu = hw_gpus[0] if hw_gpus and isinstance(hw_gpus[0], dict) else {}
    hw_static = mt.get("hardware_static") if isinstance(mt.get("hardware_static"), dict) else {}
    hw_static_gpus = hw_static.get("gpus") if isinstance(hw_static.get("gpus"), list) else []
    hw_static_gpu = hw_static_gpus[0] if hw_static_gpus and isinstance(hw_static_gpus[0], dict) else {}

    st_machine = st.get("machine") if isinstance(st.get("machine"), dict) else {}
    st_gpu = st_machine.get("gpu") if isinstance(st_machine.get("gpu"), dict) else {}
    st_ram = st_machine.get("ram") if isinstance(st_machine.get("ram"), dict) else {}

    mib = 1024.0 * 1024.0
    gib = 1024.0 * 1024.0 * 1024.0
    vp = hw_gpu.get("vram_parts") if isinstance(hw_gpu.get("vram_parts"), dict) else {}

    mem_used_mib = (round(float(hw_gpu["mem_used"]) / mib, 1) if hw_gpu.get("mem_used") is not None
                    else round(float(st_gpu.get("used_mib") or 0.0), 1))
    mem_total_mib = (round(float(hw_gpu["mem_total"]) / mib, 1) if hw_gpu.get("mem_total") is not None
                     else round(float(st_gpu.get("total_mib") or 0.0), 1))
    util_pct = (hw_gpu["util"] if hw_gpu.get("util") is not None else st_gpu.get("util_pct") or 0)
    temp_c = (hw_gpu["temp"] if hw_gpu.get("temp") is not None else st_gpu.get("temp_c") or 0)
    power_w = (round(float(hw_gpu["power"]), 1) if hw_gpu.get("power") is not None
               else round(float(st_gpu.get("power_w") or 0.0), 1))
    power_limit_w = round(float(hw_gpu.get("power_limit") or 0.0), 1)

    ram_used_gib = (round(float(hw["ram_used"]) / gib, 1) if hw.get("ram_used") is not None
                    else round(float(st_ram.get("used_gib") or 0.0), 1))
    ram_total_gib = (round(float(hw["ram_total"]) / gib, 1) if hw.get("ram_total") is not None
                     else round(float(st_ram.get("total_gib") or 0.0), 1))

    active_slots = (int(live_slots["active"]) if live_slots.get("active") is not None
                    else sum(1 for s in sl if isinstance(s, dict) and s.get("is_processing")))
    total_slots = (int(live_slots["total"]) if live_slots.get("total") is not None
                   else int(conc.get("serving") or len(sl) or 0))

    slots_out = []
    for i, s in enumerate(sl):
        if not isinstance(s, dict):
            continue
        is_proc = bool(s.get("is_processing", False))
        slots_out.append({
            "id": s.get("id", i),
            "is_processing": is_proc,
            "state": s.get("state") or ("processing" if is_proc else "idle"),
            "model": s.get("model") or "",
            "tok_s": round(float(s.get("tok_s") or 0.0), 2),
            "generated": int(s.get("generated") or 0),
            "max_tokens": int(s.get("max_tokens") or 0),
            "prompt_tokens": int(s.get("prompt_tokens") or 0),
            "ctx_used": int(s.get("ctx_used") or 0),
            "reused": int(s.get("reused") or 0),
            "ttft_s": round(float(s.get("ttft_s") or 0.0), 3),
        })

    raw_models = md.get("data") if isinstance(md.get("data"), list) else st.get("models")
    models_out = []
    if isinstance(raw_models, list):
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            st_val = item.get("status")
            status_str = st_val.get("value", "unknown") if isinstance(st_val, dict) else str(st_val or "unknown")
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            models_out.append({
                "id": item.get("id") or "",
                "status": status_str,
                "n_ctx": int(meta.get("n_ctx") or 0),
            })

    sf = status_file if isinstance(status_file, dict) else {}
    sf_activity = str(sf.get("activity") or "idle").strip().lower()
    sf_tier = sf.get("tier")
    sf_others = float(sf.get("vram_others") or 0.0)
    # Fix Opus B8 / Astra B6: activity='offline' or 'off' is NOT gaming!
    is_gaming = sf_activity not in ("", "idle", "offline", "off", "unknown", "stale")
    is_loaded = bool(st.get("loaded", False))
    is_loading = bool(st.get("loading", False))

    active_model = None
    for m_item in models_out:
        if m_item.get("status") == "loaded" and m_item.get("id"):
            active_model = m_item["id"]
            break
    if active_model is None and is_loaded:
        active_model = st.get("model") or eng.get("model") or None

    if is_gaming:
        node_state = "gaming"
    elif not ok:
        if sf_tier in ("none", "voice", "small", "full", "max") and sf_others >= 3328.0:
            node_state = "vram_blocked"
        else:
            node_state = "offline"
    elif is_loaded or is_loading or active_model is not None:
        node_state = "available"
    else:
        node_state = "idle_unloaded"

    return {
        "ok": ok,
        "state": node_state,
        "gaming": is_gaming,
        "available": node_state in ("available", "idle_unloaded"),
        "wakeable": node_state == "idle_unloaded",
        "active_model": active_model,
        "model": st.get("model") or eng.get("model") or "",
        "loaded": is_loaded,
        "loading": is_loading,
        "asleep": bool(st.get("asleep", False)),
        "engine": st.get("engine") or eng.get("version") or "",
        "uptime_s": int(st.get("uptime_s") or 0),
        "live": {
            "state": live_raw.get("state") or "idle",
            "tok_s": round(float(live_raw.get("tok_s") or 0.0), 2),
            "active_slots": active_slots,
            "total_slots": total_slots,
            "queued": int(live_raw.get("queued") or 0),
            "phase": live_raw.get("phase") or "",
            "prompt_tokens": int(live_raw.get("prompt_tokens") or 0),
            "generated": int(live_raw.get("generated") or 0),
        },
        "totals": {
            "requests": int(totals_raw.get("requests") or act.get("requests") or 0),
            "prompt": int(totals_raw.get("prompt") or 0),
            "reused": int(totals_raw.get("reused") or 0),
            "written": int(totals_raw.get("written") or 0),
        },
        "gpu": {
            "name": hw_static_gpu.get("name") or st_gpu.get("name") or "",
            "util_pct": util_pct,
            "mem_used_mib": mem_used_mib,
            "mem_total_mib": mem_total_mib,
            "temp_c": temp_c,
            "power_w": power_w,
            "power_limit_w": power_limit_w,
            "vram_parts": {
                "experts_mib": round(float(vp.get("experts") or 0.0) / mib, 1),
                "kv_mib": round(float(vp.get("kv") or 0.0) / mib, 1),
                "other_mib": round(float(vp.get("other") or 0.0) / mib, 1),
            },
        },
        "ram": {
            "used_gib": ram_used_gib,
            "total_gib": ram_total_gib,
            "cpu_pct": round(float(hw.get("cpu") or 0.0), 1),
        },
        "slots": slots_out,
        "models": models_out,
    }


def _build_m5pro_node(m5_status):
    m5 = m5_status if isinstance(m5_status, dict) else {}
    ok = isinstance(m5_status, dict)
    gib = 1024.0 * 1024.0 * 1024.0

    mp = m5.get("memory_plan") if isinstance(m5.get("memory_plan"), dict) else {}
    dev = mp.get("device") if isinstance(mp.get("device"), dict) else {}
    mp_model = mp.get("model") if isinstance(mp.get("model"), dict) else {}
    budget = mp.get("budget") if isinstance(mp.get("budget"), dict) else {}
    inst = m5.get("instance") if isinstance(m5.get("instance"), dict) else {}
    caps = m5.get("capabilities") if isinstance(m5.get("capabilities"), dict) else {}
    sched = m5.get("scheduler") if isinstance(m5.get("scheduler"), dict) else {}
    metrics = m5.get("metrics") if isinstance(m5.get("metrics"), dict) else {}
    cdb = metrics.get("current_decode_batch") if isinstance(metrics.get("current_decode_batch"), dict) else {}
    cache = m5.get("cache") if isinstance(m5.get("cache"), dict) else {}
    mem_act = m5.get("memory_actual") if isinstance(m5.get("memory_actual"), dict) else {}
    mem_gov = m5.get("memory_governor") if isinstance(m5.get("memory_governor"), dict) else {}
    kv = m5.get("kv") if isinstance(m5.get("kv"), dict) else {}
    reqs = m5.get("requests") if isinstance(m5.get("requests"), dict) else {}

    prefilling = int(sched.get("prefilling") or 0)
    decoding = int(sched.get("decoding") or 0)
    slots_active = prefilling + decoding
    queued = (int(sched.get("queued") or 0)
              + int(sched.get("waiting_resources") or 0)
              + int(sched.get("waiting_prefix") or 0))
    tok_s = (round(float(cdb.get("tokens_per_second") or 0.0), 2)
             if (slots_active > 0 and cdb.get("valid")) else 0.0)

    active_reqs_out = []
    for r in (m5.get("active_requests") if isinstance(m5.get("active_requests"), list) else []):
        if not isinstance(r, dict):
            continue
        active_reqs_out.append({
            "id": str(r.get("id", "")),
            "phase": r.get("phase") or "",
            "prompt_tokens": int(r.get("prompt_tokens") or 0),
            "generated_tokens": int(r.get("generated_tokens") or 0),
            "age_s": round(float(r.get("age_ms") or 0.0) / 1000.0, 1),
        })

    profile_str = _detect_m5_splash_profile(m5_status) or "" if ok else ""
    is_ready = bool(m5.get("ready", False))
    active_model = (M5_SPLASH_PROFILES.get(profile_str, {}).get("model", QWEN4_M5_MODEL)
                    if ok and is_ready else None)

    return {
        "ok": ok,
        "ready": is_ready,
        "model": QWEN4_M5_MODEL,
        "active_model": active_model,
        "profile": profile_str,
        "aliases": [mid for mid, m in MODELS.items() if m.get("splash_profile")],
        "model_full": inst.get("model") or mp_model.get("model_name") or "",
        "device_name": dev.get("device_name") or "Apple M5 Pro",
        "gpu_cores": int(dev.get("gpu_core_count") or 0),
        "max_context": int(m5.get("maximum_context_tokens") or caps.get("max_context_tokens") or 0),
        "slots_total": int(budget.get("concurrent_requests") or budget.get("maximum_batch_width") or 0),
        "slots_active": slots_active,
        "queued": queued,
        "prefilling": prefilling,
        "decoding": decoding,
        "tok_s": tok_s,
        "avg_decode_tok_s": round(float(metrics.get("decode_tokens_per_second") or 0.0), 2),
        "prefill_tok_s": round(float(metrics.get("prefill_tokens_per_second") or 0.0), 2),
        "draft_acceptance_rate": round(float(metrics.get("draft_acceptance_rate") or 0.0), 4),
        "cache_hit_rate": round(float(cache.get("hit_rate") or 0.0), 4),
        "token_hit_rate": round(float(cache.get("token_hit_rate") or 0.0), 4),
        "memory": {
            "current_gib": round(float(mem_act.get("current_bytes") or 0.0) / gib, 2),
            "peak_gib": round(float(mem_act.get("peak_bytes") or 0.0) / gib, 2),
            "limit_gib": round(float(mem_gov.get("limit_bytes") or 0.0) / gib, 2),
            "physical_gib": round(float(dev.get("physical_memory_bytes") or 0.0) / gib, 2),
            "host_avail_gib": round(float(mem_gov.get("host_available_bytes") or 0.0) / gib, 2),
            "pressure": m5.get("memory_pressure") or "normal",
            "system_pressure": mem_gov.get("system_pressure") or "normal",
            "thermal": m5.get("thermal_state") or "nominal",
        },
        "kv": {
            "pages_active": int(kv.get("pages_active") or 0),
            "pages_cache": int(kv.get("pages_cache") or 0),
            "pages_free": int(kv.get("pages_free") or 0),
            "pages_allocated": int(kv.get("pages_allocated") or 0),
        },
        "totals": {
            "submitted": int(reqs.get("submitted") or 0),
            "completed": int(reqs.get("completed") or 0),
            "cancelled": int(reqs.get("cancelled") or 0),
            "failed": int(reqs.get("failed") or 0),
            "prompt_tokens": int(cache.get("prompt_tokens") or metrics.get("prefill_input_tokens") or 0),
            "output_tokens": int(metrics.get("decode_output_tokens") or 0),
        },
        "active_requests": active_reqs_out,
    }


def _build_rtx3080_node(s_status, s_metrics, s_slots, s_models, game_watch=None):
    st = s_status if isinstance(s_status, dict) else {}
    mt = s_metrics if isinstance(s_metrics, dict) else {}
    sl = s_slots if isinstance(s_slots, list) else []
    md = s_models if isinstance(s_models, dict) else {}
    ok = bool(isinstance(s_status, dict) or isinstance(s_metrics, dict) or isinstance(s_slots, list))

    eng = mt.get("engine") if isinstance(mt.get("engine"), dict) else {}
    live_raw = mt.get("live") if isinstance(mt.get("live"), dict) else {}
    totals_raw = mt.get("totals") if isinstance(mt.get("totals"), dict) else {}
    act = st.get("activity") if isinstance(st.get("activity"), dict) else {}
    conc = st.get("concurrency") if isinstance(st.get("concurrency"), dict) else {}
    ctx = st.get("context") if isinstance(st.get("context"), dict) else {}
    last_tim = st.get("last_timings") if isinstance(st.get("last_timings"), dict) else {}

    st_machine = st.get("machine") if isinstance(st.get("machine"), dict) else {}
    st_gpu = st_machine.get("gpu") if isinstance(st_machine.get("gpu"), dict) else {}
    st_ram = st_machine.get("ram") if isinstance(st_machine.get("ram"), dict) else {}
    hw = mt.get("hardware") if isinstance(mt.get("hardware"), dict) else {}
    hw_static = mt.get("hardware_static") if isinstance(mt.get("hardware_static"), dict) else {}

    mib = 1024.0 * 1024.0
    gib = 1024.0 * 1024.0 * 1024.0

    used_mib = (round(float(st_gpu["used_mib"]), 1) if st_gpu.get("used_mib") is not None
                else round(float(hw["gpu_mem_used"]) / mib, 1) if hw.get("gpu_mem_used") is not None else 0.0)
    total_mib = (round(float(st_gpu["total_mib"]), 1) if st_gpu.get("total_mib") is not None
                 else round(float(hw["gpu_mem_total"]) / mib, 1) if hw.get("gpu_mem_total") is not None else 0.0)
    util_pct = (st_gpu["util_pct"] if st_gpu.get("util_pct") is not None else hw.get("gpu_util") or 0)
    temp_c = (st_gpu["temp_c"] if st_gpu.get("temp_c") is not None else hw.get("gpu_temp") or 0)
    power_w = (round(float(st_gpu["power_w"]), 1) if st_gpu.get("power_w") is not None
               else round(float(hw.get("gpu_power") or 0.0), 1))
    power_limit_w = round(float(hw.get("gpu_power_limit") or 0.0), 1)

    ram_used_gib = (round(float(st_ram["used_gib"]), 1) if st_ram.get("used_gib") is not None
                    else round(float(hw["ram_used"]) / gib, 1) if hw.get("ram_used") is not None else 0.0)
    ram_total_gib = (round(float(st_ram["total_gib"]), 1) if st_ram.get("total_gib") is not None
                     else round(float(hw["ram_total"]) / gib, 1) if hw.get("ram_total") is not None else 0.0)

    service = st.get("service") or ("strata" if ok else "")
    eng_ver = st.get("engine") or eng.get("version") or eng.get("engine") or ""
    engine_str = (f"{service} {eng_ver}".strip()
                  if service and eng_ver and not str(eng_ver).startswith(service)
                  else (str(eng_ver) or service))

    md_list = md.get("data") if isinstance(md.get("data"), list) else []
    md0 = md_list[0] if md_list and isinstance(md_list[0], dict) else {}
    md0_meta = md0.get("meta") if isinstance(md0.get("meta"), dict) else {}
    raw_model_id = st.get("model") or eng.get("model") or md0.get("id") or ""
    raw_arch = st.get("arch") or eng.get("arch") or ""
    model_name = STRATA_3080_DISPLAY_BY_ID.get(raw_model_id, raw_model_id) if ok else ""

    n_ctx = int(ctx.get("native") or st.get("cache_max_tokens") or eng.get("context")
                or eng.get("max_context") or md0_meta.get("n_ctx") or 0)
    slots_total = int(conc.get("serving") or live_raw.get("parallel") or len(sl) or 0)
    st_in_flight = int(act.get("in_flight") or 0) if act.get("in_flight") is not None else 0
    if live_raw.get("running") is not None:
        slots_active = max(int(live_raw["running"]), st_in_flight)
    elif act.get("in_flight") is not None:
        slots_active = st_in_flight
    else:
        slots_active = sum(1 for s in sl if isinstance(s, dict) and s.get("is_processing"))

    live_slots_list = live_raw.get("slots") if isinstance(live_raw.get("slots"), list) else []
    live_slots_by_id = {
        int(ls["slot"]): ls for ls in live_slots_list
        if isinstance(ls, dict) and ls.get("slot") is not None
    }
    slots_out = []
    for i, s in enumerate(sl):
        if not isinstance(s, dict):
            continue
        sid = int(s.get("id", i))
        ls = live_slots_by_id.get(sid) or {}
        is_proc = bool(s.get("is_processing", False))
        slots_out.append({
            "id": sid,
            "is_processing": is_proc,
            "state": ls.get("state") or ("processing" if is_proc else "idle"),
            "n_ctx": int(s.get("n_ctx") or n_ctx),
            "n_prompt_tokens": int(s.get("n_prompt_tokens") or ls.get("held_tokens") or 0),
            "held_tokens": int(ls.get("held_tokens") or s.get("n_prompt_tokens") or 0),
        })

    hit_rate = None
    mt_reqs = mt.get("requests") if isinstance(mt.get("requests"), list) else []
    for r in mt_reqs:
        if isinstance(r, dict) and r.get("hit_rate") is not None:
            try:
                hit_rate = round(float(r["hit_rate"]), 4)
            except (TypeError, ValueError):
                hit_rate = None
            break

    vis_raw = st.get("vision") if isinstance(st.get("vision"), dict) else {}
    vision_out = {
        "enabled": bool(vis_raw.get("enabled", eng.get("images", False))),
        "available": bool(vis_raw.get("available", eng.get("images", False))),
        "error": vis_raw.get("error"),
    }

    requests_total = int(act.get("requests") if act.get("requests") is not None else (totals_raw.get("requests") or 0))
    models_out = []
    for item in md_list:
        if not isinstance(item, dict):
            continue
        st_val = item.get("status")
        status_str = st_val.get("value", "unknown") if isinstance(st_val, dict) else str(st_val or "unknown")
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        models_out.append({
            "id": item.get("id") or "",
            "status": status_str,
            "n_ctx": int(meta.get("n_ctx") or item.get("context_length") or n_ctx),
        })

    gw = game_watch if isinstance(game_watch, dict) else {}
    gw_gaming = bool(gw.get("gaming", False))
    gw_vram_blocked = bool(gw.get("vram_blocked", False))
    min_free_mib = int(gw.get("min_free_vram_mib") or STRATA_3080_MIN_FREE_VRAM_MIB)
    free_mib = (float(gw["vram_free_mib"]) if gw.get("vram_free_mib") is not None
                else (max(0.0, total_mib - used_mib) if total_mib > 0 else None))
    status_ok = bool(ok and st.get("service") == "strata")
    loaded_raw = st.get("loaded")
    loaded_valid = isinstance(loaded_raw, bool)
    is_loaded = bool(loaded_raw) if loaded_valid else False
    # Astra R22 #5: Admission MUST inspect raw /v1/status fields strictly (never let /metrics or /v1/models
    # paper over missing/null/empty/marker status `model`, wrong/missing `service`, or positive `activity.in_flight`!).
    st_model_s = str(st.get("model") or "").strip()
    st_arch_s = str(st.get("arch") or "").strip()
    is_missing_marker = (not st_model_s) or (st_model_s.lower() in ("none", "null", "unloaded", "idle"))
    managed_loaded = bool(status_ok and is_loaded and _is_known_strata_3080_model_id(st_model_s, st_arch_s, allow_empty=False))
    foreign_loaded = bool(status_ok and is_loaded and not is_missing_marker and not managed_loaded)
    foreign_unloaded = bool(status_ok and loaded_valid and not is_loaded and not is_missing_marker and not _is_known_strata_3080_model_id(st_model_s, st_arch_s, allow_empty=True))
    if managed_loaded:
        profile_str = _detect_strata_3080_profile(slots_total, n_ctx, model_id=st_model_s, arch=st_arch_s) or ""
    elif status_ok and loaded_valid and not is_loaded and not foreign_unloaded and not is_missing_marker:
        profile_str = _detect_strata_3080_profile(slots_total, n_ctx, model_id=st_model_s, arch=st_arch_s) or ""
    else:
        profile_str = ""
    if is_loaded:
        if managed_loaded and profile_str in STRATA_3080_PROFILES:
            active_model = STRATA_3080_PROFILES[profile_str]["model_id"]
        elif foreign_loaded:
            active_model = st_model_s
        elif managed_loaded and profile_str:
            active_model = f"qwen4-3080-{profile_str}"
        elif managed_loaded:
            active_model = st_model_s
        else:
            active_model = None
    else:
        active_model = None

    if gw_gaming:
        node_state = "gaming"
    elif gw_vram_blocked:
        node_state = "vram_blocked"
    elif not status_ok or not loaded_valid:
        node_state = "offline"
    elif is_loaded:
        node_state = "offline" if is_missing_marker else "available"
    else:
        if free_mib is not None and free_mib < min_free_mib:
            node_state = "vram_blocked"
        elif st.get("auto_load") is True and slots_active == 0 and st_in_flight == 0 and not foreign_unloaded:
            node_state = "idle_unloaded"
        else:
            node_state = "offline"

    return {
        "ok": ok,
        "state": node_state,
        "gaming": gw_gaming,
        "available": node_state in ("available", "idle_unloaded"),
        "wakeable": node_state == "idle_unloaded",
        "active_model": active_model,
        "engine": engine_str,
        "service": service,
        "model": model_name,
        "model_id": raw_model_id,
        "profile": profile_str,
        "aliases": [mid for mid, m in MODELS.items() if m.get("kind") == "strata3080"],
        "loaded": is_loaded,
        "uptime_s": int(st.get("uptime_s") or 0),
        "n_ctx": n_ctx,
        "slots_total": slots_total,
        "slots_active": slots_active,
        "gpu": {
            "name": st_gpu.get("name") or hw_static.get("gpu_name") or "",
            "used_mib": used_mib,
            "total_mib": total_mib,
            "util_pct": util_pct,
            "temp_c": temp_c,
            "power_w": power_w,
            "power_limit_w": power_limit_w,
        },
        "ram": {
            "used_gib": ram_used_gib,
            "total_gib": ram_total_gib,
            "cpu_pct": round(float(hw.get("cpu") or 0.0), 1),
        },
        "cvec": eng.get("cvec") or "",
        "expert_slots": int(eng.get("expert_slots") or 0),
        "experts": int(eng.get("experts") or 0),
        "expert_cache_mib": int(eng.get("expert_cache_mib") or 0),
        "hit_rate": hit_rate,
        "vision": vision_out,
        "requests": requests_total,
        "live": {
            "state": live_raw.get("state") or ("active" if slots_active > 0 else "idle"),
            "tok_s": round(float(live_raw.get("tok_s") or 0.0), 2),
            "active_slots": slots_active,
            "total_slots": slots_total,
            "queued": int(live_raw.get("queued") or 0),
        },
        "last_timings": {
            "prompt_per_second": round(float(last_tim.get("prompt_per_second") or 0.0), 1),
            "predicted_per_second": round(float(last_tim.get("predicted_per_second") or 0.0), 1),
        },
        "totals": {
            "requests": requests_total,
            "prompt_tokens": int(totals_raw.get("prompt_tokens") or 0),
            "reused": int(totals_raw.get("reused") or 0),
            "output_tokens": int(totals_raw.get("output_tokens") or 0),
        },
        "slots": slots_out,
        "models": models_out,
    }


def _build_ps5_node(p_props, p_slots, p_models, p_stats):
    pr = p_props if isinstance(p_props, dict) else {}
    sl = p_slots if isinstance(p_slots, list) else []
    md = p_models if isinstance(p_models, dict) else {}
    st = p_stats if isinstance(p_stats, dict) else {}
    ok = bool(isinstance(p_props, dict) or isinstance(p_slots, list) or isinstance(p_models, dict))

    md_list = md.get("data") if isinstance(md.get("data"), list) else []
    md0 = md_list[0] if md_list and isinstance(md_list[0], dict) else {}
    md0_meta = md0.get("meta") if isinstance(md0.get("meta"), dict) else {}

    model_path = pr.get("model_path") or md0.get("id") or ""
    model_name = Path(model_path.replace("\\", "/")).stem if model_path else ""
    dgs = pr.get("default_generation_settings") if isinstance(pr.get("default_generation_settings"), dict) else {}

    n_ctx = int(dgs.get("n_ctx") or md0_meta.get("n_ctx") or 0)
    size_bytes = float(md0_meta.get("size") or 0.0)
    model_size_gib = round(size_bytes / (1024.0 ** 3), 2) if size_bytes > 0 else 0.0
    slots_total = int(pr.get("total_slots") or len(sl) or 0)
    slots_active = sum(1 for s in sl if isinstance(s, dict) and s.get("is_processing"))

    slots_out = []
    for i, s in enumerate(sl):
        if not isinstance(s, dict):
            continue
        slots_out.append({
            "id": s.get("id", i),
            "is_processing": bool(s.get("is_processing", False)),
            "n_ctx": int(s.get("n_ctx") or 0),
            "n_prompt_tokens": int(s.get("n_prompt_tokens") or 0),
            "n_prompt_tokens_processed": int(s.get("n_prompt_tokens_processed") or 0),
            "n_prompt_tokens_cache": int(s.get("n_prompt_tokens_cache") or 0),
        })

    return {
        "ok": ok,
        "host": urlsplit(PS5).netloc or "192.168.1.30:8081",
        "model": model_name,
        "n_ctx": n_ctx,
        "model_size_gib": model_size_gib,
        "decision_seqs": 64,
        "kv_type": "f16",
        "slots_total": slots_total,
        "slots_active": slots_active,
        "slots": slots_out,
        "decision_stats": {
            "requests": int(st.get("requests") or 0),
            "median_ms": round(float(st.get("median_ms") or 0.0), 1),
            "last_ms": round(float(st.get("last_ms") or 0.0), 1),
        },
    }


def _apply_probe_grace(cache, nodes, mono, status_file):
    """Hold a node's last good state for a short while when its probes fail, so one slow poll doesn't mark it offline."""
    last_ok = cache.setdefault("last_ok", {})
    sf = status_file if isinstance(status_file, dict) else {}
    basalt_tier = str(sf.get("tier") or "").strip().lower() == "strata"
    for key, node in list(nodes.items()):
        if not isinstance(node, dict):
            continue
        if node.get("ok"):
            last_ok[key] = (mono, node)
            continue
        prev = last_ok.get(key)
        if not prev or node.get("state") not in (None, "offline"):   # gaming/vram_blocked are real
            continue
        grace = BASALT_PROBE_GRACE_SEC if (key == "rtx4090" and basalt_tier) else NODE_PROBE_GRACE_SEC
        age = mono - prev[0]
        if age < grace:
            held = dict(prev[1])
            held["stale"] = True
            held["stale_s"] = round(age, 1)
            nodes[key] = held


async def _refresh_monitor_nodes(app, sess, status_file, cache):
    mono = time.monotonic()
    m5_key = _read_m5_key()
    m5_headers = {"Authorization": f"Bearer {m5_key}"} if m5_key else None
    results = await asyncio.gather(
        _probe_json(sess, f"{STRATA}/v1/status"),
        _probe_json(sess, f"{STRATA}/metrics"),
        _probe_json(sess, f"{STRATA}/slots"),
        _probe_json(sess, f"{STRATA}/v1/models"),
        _probe_json(sess, f"{M5_SPLASH}/status", headers=m5_headers),
        _probe_json(sess, f"{STRATA_3080}/v1/status"),
        _probe_json(sess, f"{STRATA_3080}/metrics"),
        _probe_json(sess, f"{STRATA_3080}/slots"),
        _probe_json(sess, f"{STRATA_3080}/v1/models"),
        _probe_json(sess, STRATA_3080_GAME_WATCH),
        _probe_json(sess, f"{PS5}/props"),
        _probe_json(sess, f"{PS5}/slots"),
        _probe_json(sess, f"{PS5}/v1/models"),
        _probe_json(sess, PS5_DECISION_STATS),
        return_exceptions=True,
    )
    clean = [None if isinstance(r, BaseException) else r for r in results]
    (b_status, b_metrics, b_slots, b_models, m5_status, s3080_status, s3080_metrics, s3080_slots, s3080_models,
     s3080_game_watch, p_props, p_slots, p_models, p_stats) = clean
    nodes = {
        "rtx4090": _build_rtx4090_node(b_status, b_metrics, b_slots, b_models, status_file=status_file),
        "m5pro": _build_m5pro_node(m5_status),
        "rtx3080": _build_rtx3080_node(s3080_status, s3080_metrics, s3080_slots, s3080_models, game_watch=s3080_game_watch),
        "ps5": _build_ps5_node(p_props, p_slots, p_models, p_stats),
    }
    _apply_probe_grace(cache, nodes, mono, status_file)
    try:
        b_models_list = b_status.get("models") if (isinstance(b_status, dict) and isinstance(b_status.get("models"), list)) else (
            b_models.get("data") if isinstance(b_models, dict) else None
        )
        s3080_overlay = (
            dict(s3080_status, profile=nodes["rtx3080"].get("profile") or "")
            if isinstance(s3080_status, dict)
            else None
        )
        app["live_catalog"] = _BASE_CATALOG.with_live_overlay(
            basalt_models=b_models_list,
            strata_3080_status=s3080_overlay,
            splash_status=m5_status if isinstance(m5_status, dict) else None,
        )
    except Exception:
        pass
    ha_recent = []
    if isinstance(p_stats, dict) and isinstance(p_stats.get("recent"), list):
        for entry in p_stats["recent"]:
            if isinstance(entry, dict) and entry.get("client") == "home-assistant":
                ha_recent.append(entry)
    cache["ts"] = time.monotonic()
    cache["nodes"] = nodes
    cache["ha_recent"] = ha_recent
    return nodes


async def build_monitor_state(app, session=None):
    now = time.time()
    mono = time.monotonic()
    status_file = _read_json_file(STATUS_FILE)
    router_data = _read_json_file(ROUTER_FILE)

    cache = app.setdefault("monitor_cache", {"ts": 0.0, "nodes": None, "ha_recent": []})
    nodes = {} if ONLY_ADDED else cache.get("nodes")
    if not ONLY_ADDED and (nodes is None or (mono - float(cache.get("ts") or 0.0)) >= MONITOR_CACHE_TTL_SEC):
        # Gemini A5: Coalesce concurrent refreshes behind one in-flight task (14 probes, never 42!)
        inflight_task = app.get("_monitor_refresh_task") if hasattr(app, "get") else None
        if inflight_task is None or inflight_task.done():
            sess = session or app["session"]
            inflight_task = asyncio.create_task(_refresh_monitor_nodes(app, sess, status_file, cache))
            if hasattr(app, "__setitem__"):
                app["_monitor_refresh_task"] = inflight_task
        try:
            nodes = await asyncio.shield(inflight_task)
        finally:
            if hasattr(app, "get") and app.get("_monitor_refresh_task") is inflight_task and inflight_task.done():
                app.pop("_monitor_refresh_task", None)
        mono = time.monotonic()

    alt_inf = int(app.get("alt_basalt_inflight", 0))
    last_ts = float(app.get("alt_basalt_last_ts", 0.0))
    b_loading_alt = any(
        m.get("id") != "home" and m.get("status") == "loading"
        for m in (nodes.get("rtx4090", {}).get("models") or [])
    )
    alt_active = bool(
        alt_inf > 0
        or (last_ts and (mono - last_ts) < BASALT_ALT_COOLDOWN_SEC)
        or b_loading_alt
    )

    inflight_out = []
    for rec in list(app.get("inflight", {}).values()):
        inflight_out.append({
            "id": rec["id"],
            "client": rec["client"],
            "model": rec["model"],
            "target": rec["target"],
            "machine": rec["machine"],
            "stream": bool(rec["stream"]),
            "state": rec["state"],
            "started_at": round(rec["started_at"], 3),
            "elapsed_s": round(max(0.0, now - rec["started_at"]), 2),
            "session_id": rec["session_id"],
            "prompt_preview": rec["prompt_preview"],
        })

    merged_recent = []
    seen_ids = set()
    for entry in list(app.get("recent", ())) + list(cache.get("ha_recent", ())):
        if not isinstance(entry, dict):
            continue
        eid = entry.get("id")
        if eid and eid in seen_ids:
            continue
        if eid:
            seen_ids.add(eid)
        merged_recent.append(entry)
    merged_recent.sort(key=lambda e: float(e.get("ts") or 0.0), reverse=True)
    merged_recent = merged_recent[:200]

    # Astra #3: Expose live gateway lease state on every node in /api/monitor so clients/batches never dispatch onto a leased node!
    active_leases_now = _prune_leases(app)
    nodes_out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (nodes or {}).items()}
    for nk, nrec in nodes_out.items():
        if isinstance(nrec, dict):
            nrec["leased"] = False
            nrec.pop("lease_profile", None)
            nrec.pop("lease_run_id", None)
    _lease_node_map = {"m5_pro": "m5pro", "rtx4090": "rtx4090", "rtx3080": "rtx3080"}
    for lrec in active_leases_now.values():
        lnode_raw = str(lrec.get("node") or "")
        lnode = _lease_node_map.get(lnode_raw, lnode_raw)
        if lnode in nodes_out and isinstance(nodes_out[lnode], dict):
            nodes_out[lnode]["leased"] = True
            nodes_out[lnode]["lease_profile"] = lrec.get("profile")
            nodes_out[lnode]["lease_run_id"] = lrec.get("run_id")

    return {
        "ts": round(now, 3),
        "gateway": {
            "started_at": round(float(app.get("gw_started_at", now)), 3),
            "tier_4090": status_file.get("tier"),
            "alt_basalt_inflight": alt_inf,
            "alt_basalt_active": alt_active,
            "status_file": status_file,
            "router": router_data,
        },
        "nodes": nodes_out,
        "leases": active_leases_now,
        "inflight": inflight_out,
        "recent": merged_recent,
    }


async def monitor_state(request):
    return web.json_response(await build_monitor_state(request.app))



async def desktop_status_loop(app):
    """Poll the RTX 4090 desktop's :8089/status and mirror it atomically to STATUS_FILE for gateway + router.

    Requires 3 consecutive poll failures (6s) before writing 'offline' so a single transient timeout
    never clobbers STATUS_FILE and defeats the 120s probe grace window.
    """
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    offline = json.dumps({"tier": "off", "mode": "off", "activity": "offline", "gpu_released": True, "pending": None})
    consecutive_fails = 0
    while True:
        ok = False
        try:
            async with app["session"].get(DESKTOP_STATUS_URL, timeout=ClientTimeout(total=2)) as r:
                if r.status == 200:
                    data = await r.text()
                    json.loads(data)  # validate JSON before writing
                    tmp.write_text(data, encoding="utf-8")
                    os.replace(tmp, STATUS_FILE)
                    consecutive_fails = 0
                    ok = True
        except Exception:
            pass
        if not ok:
            consecutive_fails += 1
            if consecutive_fails >= 3:
                try:
                    tmp.write_text(offline, encoding="utf-8")
                    os.replace(tmp, STATUS_FILE)
                except Exception:
                    pass
        await asyncio.sleep(2)


async def proxy_audio(request):
    """Forward /v1/audio/* to local stt_http.py (127.0.0.1:10310) without gateway Bearer auth."""
    url = f"{STT_HTTP}{request.rel_url}"
    body = await request.read()
    hdrs = {}
    for k in ("Content-Type", "Accept", "Authorization"):
        if k in request.headers:
            hdrs[k] = request.headers[k]
    try:
        async with request.app["session"].request(
            request.method, url, data=body, headers=hdrs, timeout=ClientTimeout(total=120)
        ) as up:
            data = await up.read()
            return web.Response(body=data, status=up.status, content_type=up.content_type)
    except Exception as e:
        return err(502, f"audio backend unavailable: {e}", "audio_proxy")


async def on_startup(app):
    # Explicit limit_per_host=0 ensures parallel same-model requests (e.g. 6x qwen4-35b-a3b-swarm)
    # are never throttled per-host to 127.0.0.1:8081; Basalt's Router handles swap draining/gating.
    app["session"] = ClientSession(
        connector=TCPConnector(limit=100, limit_per_host=0),
        # A reply may take as long as it needs while it keeps coming.
        timeout=ClientTimeout(total=None, sock_connect=5, sock_read=1800),
    )
    app["gw_started_at"] = time.time()
    app["inflight"] = {}
    app["recent"] = collections.deque(maxlen=200)
    app["monitor_cache"] = {"ts": 0.0, "nodes": None, "ha_recent": []}
    app["req_seq"] = 0
    app["alt_basalt_inflight"] = 0
    app["alt_basalt_last_ts"] = 0.0
    app["leases"] = {}
    app["session_affinity"] = {}
    app["live_catalog"] = _BASE_CATALOG
    app["strata3080_coord"] = Strata3080Coordinator()
    app["splash_m5_coord"] = SplashM5Coordinator()
    app["small_models"] = load_small_models()
    if ONLY_ADDED:
        return
    app["desktop_status_task"] = asyncio.create_task(desktop_status_loop(app))
    app["payload_task"] = asyncio.create_task(ha_payload_loop(app))


async def on_cleanup(app):
    for name in ("desktop_status_task", "payload_task"):
        if name in app:
            app[name].cancel()
    await app["session"].close()


def main():
    if ONLY_ADDED and not added_machines:
        sys.exit("only_added_machines needs the gvs5h_router package: pip install ./gvs5h-router")
    app = web.Application(middlewares=[auth], client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", list_models)
    app.router.add_get("/v1/gvs5h/presets", gvs5h_presets)
    app.router.add_get("/v1/gvs5h/catalog", gvs5h_catalog)
    app.router.add_post("/v1/gvs5h/lease", gvs5h_lease_acquire)
    app.router.add_delete("/v1/gvs5h/lease/{lease_id}", gvs5h_lease_release)
    app.router.add_post("/v1/gvs5h/route", gvs5h_route_explain)
    app.router.add_get("/monitor/state", monitor_state)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/decision", decision)
    app.router.add_route("*", "/v1/audio/{tail:.*}", proxy_audio)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    if added_machines:
        for path in ("/v1/embeddings", "/v1/completions"):
            app.router.add_route("*", path, added_only)
        own = () if ONLY_ADDED else (STRATA, STRATA_3080, PS5, DECISION, STT_HTTP, M5_SPLASH)
        added_machines.attach(app, served=own, scan_local=ONLY_ADDED)
    host, port = str(_CONF.get("host", "0.0.0.0")), int(_CONF.get("port", 8090))
    log(f"gateway started on {host}:{port}")
    web.run_app(app, host=host, port=port, print=None, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
