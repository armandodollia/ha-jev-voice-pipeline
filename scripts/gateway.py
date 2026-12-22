"""Home model gateway (2026-11-18): one OpenAI-compatible endpoint for every home model and mode, so T3 Code
(through OpenCode), Hermes and other machines on the tailnet can pick them by name.

  qwen4-35b-a3b / home                Qwen4 35B-A3B (Basalt, 4090, 22x 1M elastic), the default.
  mistral5-nano                       Mistral 5 Nano Uncensored MXFP4 (Basalt, 4090, 512K fast / auto-1M, text, 1-slot).
  mistral5-nano-1m                    Mistral 5 Nano Uncensored MXFP4 1M (Basalt, 4090, 1M, text, 1-slot).
  mistral5-nano-vision                Mistral 5 Nano Vision (Basalt, 4090, 256K, on-demand Pixtral when image attached).
  muse-glimmer-1.5                    Muse Glimmer 1.5 30B Heretic NVFP4 (Basalt, 4090, 8x 512K / auto-1M, DFlash-2, vision+video).
  muse-glimmer-1.5-1m                 Muse Glimmer 1.5 30B Heretic NVFP4 1M (Basalt, 4090, 1x 1M, DFlash-2, vision+video).
  muse-glimmer-1.5-swarm              Muse Glimmer 1.5 30B Heretic NVFP4 Swarm (Basalt, 4090, 22x 64K, fp8, text).
  deepseek-v4.1-flash                 DeepSeek V4.1 Flash 1214 Uncensored UD-IQ1_M (Basalt, 4090, 1M, DSpark spec=3, overnight).
  mistral5-3080                       Concise NemoChonk Nano 95B Heretic Ultra + CPU vision (Strata v0.2.37, 3080 64GB, 1x 256K).

Basalt down (2026-11-19: a game or stream runs, or the supervisor is between tiers): a request that fits the 3080
(prompt + tools within STRATA_3080_PROMPT_BUDGET, ~60K est. tokens) goes to qwen4-3080 (Strata) there; any other
request is HELD (never failed, and nothing is loaded on the 4090 for it) until the supervisor brings Basalt back, at
most HOLD_MAX_HOURS. While it waits, a streaming reply carries SSE comment lines and a plain reply leading spaces
every HOLD_KEEPALIVE_SEC, so the client's connection stays open; then the request runs on Basalt as if it had just
arrived. Overrides in gateway/config.json: {"hold_max_hours": 4, "hold_keepalive_sec": 15}.
  qwen4-3080                           CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS via Strata on the RTX 3080 worker
                                       (<worker-3080-ip>:8080): 2x 64K slots, tools, CPU vision, reasoning, cyber cvec.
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
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientConnectionResetError, ClientSession, ClientTimeout, ServerDisconnectedError, TCPConnector, web

ROOT = Path(__file__).resolve().parent
# One key per machine (2026-11-18): secrets\gateway-key.txt is "desktop" (PC, MacBook); every
# secrets\keys\<label>.txt adds a key named <label>. Delete a file to cut that machine off (read at each request).
KEY_DIR = ROOT / "secrets" / "keys"


def load_keys():
    keys = {(ROOT / "secrets" / "gateway-key.txt").read_text(encoding="utf-8").strip(): "desktop"}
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
    _CONF = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
except Exception:
    _CONF = {}
HOLD_MAX_HOURS = float(_CONF.get("hold_max_hours", 4))        # a held request gives up after this long
HOLD_KEEPALIVE_SEC = float(_CONF.get("hold_keepalive_sec", 15))
HOLD_POLL_SEC = 5
HERMES_CLIENTS = set(_CONF.get("hermes_clients", ["hermes-pc"]))
BASALT_ALT_COOLDOWN_SEC = float(_CONF.get("basalt_alt_cooldown_sec", 180))  # idle window before Hermes reclaims Basalt
M5_SPLASH_PROMPT_BUDGET = int(_CONF.get("m5_splash_prompt_budget", 900000))
LOG = ROOT / "gateway.log"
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

QWEN4_MODEL = "qwen4-35b-a3b"
QWEN4_SWARM_MODEL = "qwen4-35b-a3b-swarm"
QWEN4_MICRO_MODEL = "qwen4-35b-a3b-micro"
QWEN4_SWARM_32K_MODEL = "qwen4-35b-a3b-swarm-32k"
QWEN4_3080_MODEL = "qwen4-3080"
QWEN4_3080_SWARM_MODEL = "qwen4-3080-swarm"
QWEN4_3080_MICRO_MODEL = "qwen4-3080-micro"
QWEN4_3080_256K_MODEL = "qwen4-3080-256k"
MISTRAL5_3080_MODEL = "mistral5-3080"
QWEN4_M5_MODEL = "qwen4-m5-pro"
QWEN4_M5_1M_MODEL = "qwen4-m5-pro-1m"
QWEN4_M5_512K_MODEL = "qwen4-m5-pro-512k"
QWEN4_M5_SWARM_MODEL = "qwen4-m5-pro-swarm"
QWEN4_M5_MICRO_MODEL = "qwen4-m5-pro-micro"
GVS5H_AUTO_MODEL = "gvs5h-auto"
GVS5H_DAILY_MODEL = "gvs5h-daily"
STRATA_3080_MODEL_DISPLAY = "CodeAgent-v3-Qwen4-35B-A3B-IQ3_XXS"
STRATA_3080_DISPLAY_BY_ID = {
    "": STRATA_3080_MODEL_DISPLAY,
    QWEN4_3080_MODEL: STRATA_3080_MODEL_DISPLAY,
    MISTRAL5_3080_MODEL: "Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Ultra",
}
STRATA_3080_PROMPT_BUDGET = int(_CONF.get("strata_3080_prompt_budget", 60000))
STRATA_3080_SSH_HOST = os.environ.get("GATEWAY_STRATA_3080_SSH_HOST") or _CONF.get("strata_3080_ssh_host", "user@192.168.1.20")
STRATA_3080_SSH_KEY = str(ROOT / "secrets" / "strata-3080-ssh.key")
STRATA_3080_SSH_KNOWN_HOSTS = str(ROOT.parent / "ssh" / "known_hosts_3080")
STRATA_3080_SWITCH_SCRIPT = r"C:\HomeLLM\scripts\switch-strata-3080.ps1"
STRATA_3080_SWAP_TIMEOUT_SEC = 180
STRATA_3080_PROFILES = {
    "256k": {"slots_total": 1, "n_ctx": 262144, "model_id": QWEN4_3080_256K_MODEL, "backend_model": QWEN4_3080_MODEL},
    "64k": {"slots_total": 2, "n_ctx": 65536, "model_id": QWEN4_3080_MODEL, "backend_model": QWEN4_3080_MODEL},
    "swarm": {"slots_total": 4, "n_ctx": 32768, "model_id": QWEN4_3080_SWARM_MODEL, "backend_model": QWEN4_3080_MODEL},
    "micro": {"slots_total": 8, "n_ctx": 16384, "model_id": QWEN4_3080_MICRO_MODEL, "backend_model": QWEN4_3080_MODEL},
    "mistral5": {"slots_total": 1, "n_ctx": 262144, "model_id": MISTRAL5_3080_MODEL, "backend_model": MISTRAL5_3080_MODEL},
}
MISTRAL5_NANO_MODEL = "mistral5-nano"
MISTRAL5_NANO_1M_MODEL = "mistral5-nano-1m"
MISTRAL5_NANO_VISION_MODEL = "mistral5-nano-vision"
MISTRAL5_NANO_1M_PROMOTE_TOKENS = 420000
DEEPSEEK_V41_MODEL = "deepseek-v4.1-flash"
MUSE_GLIMMER_MODEL = "muse-glimmer-1.5"
MUSE_GLIMMER_1M_MODEL = "muse-glimmer-1.5-1m"
MUSE_GLIMMER_SWARM_MODEL = "muse-glimmer-1.5-swarm"
MUSE_GLIMMER_1M_PROMOTE_TOKENS = 420000
MUSE_GLIMMER_MODELS = frozenset({MUSE_GLIMMER_MODEL, MUSE_GLIMMER_1M_MODEL, MUSE_GLIMMER_SWARM_MODEL})
HEAVY_BASALT_MODELS = frozenset({
    DEEPSEEK_V41_MODEL,
    MISTRAL5_NANO_MODEL,
    MISTRAL5_NANO_1M_MODEL,
    MISTRAL5_NANO_VISION_MODEL,
    MUSE_GLIMMER_MODEL,
    MUSE_GLIMMER_1M_MODEL,
    MUSE_GLIMMER_SWARM_MODEL,
})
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
# Splash on the M5 has two profiles: 1m (default since 2026-12-17, 1 lane x 1M) and 512x2 (2 lanes x 512K,
# kept for manual use; a second lane waits on memory and adds no throughput on the M5).
M5_SPLASH_PROFILES = {
    "1m": {"slots_total": 1, "max_context": 1048576, "model": QWEN4_M5_1M_MODEL},
    "512x2": {"slots_total": 2, "max_context": 524288, "model": QWEN4_M5_MODEL},
}

MODELS = {
    GVS5H_AUTO_MODEL: {"kind": "auto", "allow_apex": True, "ctx": 1048576,
                       "name": "GVS5H Auto (PS5 smart cluster router: CodeAgent-v3 + Mistral 5 Nano 95B on 4090, M5 Pro, 3080)"},
    GVS5H_DAILY_MODEL: {"kind": "auto", "allow_apex": False, "ctx": 1048576,
                        "name": "GVS5H Daily (zero 95B swap, CodeAgent-v3 warm-reuse + M5/3080 overflow and gaming offload)"},
    QWEN4_MODEL: {"kind": "strata", "effort": None, "ctx": 1048576,
                  "name": "CodeAgent-v3 Qwen4 35B-A3B (Basalt, 4090, 1M)"},
    QWEN4_SWARM_MODEL: {"kind": "strata", "basalt_model": "home", "effort": None, "ctx": 262144,
                        "name": "CodeAgent-v3 Qwen4 35B-A3B Swarm (Basalt, 4090, 256K, 6x)"},
    QWEN4_MICRO_MODEL: {"kind": "strata", "basalt_model": "home", "effort": None, "ctx": 16384,
                        "name": "CodeAgent-v3 Qwen4 35B-A3B Micro (Basalt, 4090, 16K, 8x)"},
    QWEN4_SWARM_32K_MODEL: {"kind": "strata", "basalt_model": "home", "effort": None, "ctx": 32768,
                            "name": "CodeAgent-v3 Qwen4 35B-A3B Swarm 32K (Basalt, 4090, 32K, 8x)"},
    "qwen4-35b-a3b-swarm-uncensored": {"kind": "strata", "basalt_model": "home", "effort": None, "ctx": 262144,
                                       "name": "CodeAgent-v3 Qwen4 35B-A3B Swarm, legacy uncensored alias (Basalt, 4090, 256K, 6x)"},
    "qwen4-35b-a3b-uncensored": {"kind": "strata", "basalt_model": "home", "effort": None, "ctx": 1048576,
                                 "name": "CodeAgent-v3 Qwen4 35B-A3B legacy uncensored alias (Basalt, 4090, 1M)"},
    QWEN4_M5_MODEL: {"kind": "external", "url": f"{M5_SPLASH}/v1/chat/completions",
                     "backend_model": QWEN4_M5_MODEL, "backend_key_file": M5_SPLASH_KEY_FILE,
                     "splash_profile": "1m", "ctx": 1048576,
                     "name": "CodeAgent-v3 Qwen4 35B-A3B Abliterated GSQ-RCO IQ3_XXS (Splash, M5 Pro, 1x up to 1M, text)"},
    QWEN4_M5_1M_MODEL: {"kind": "external", "url": f"{M5_SPLASH}/v1/chat/completions",
                        "backend_model": QWEN4_M5_MODEL, "backend_key_file": M5_SPLASH_KEY_FILE,
                        "splash_profile": "1m", "ctx": 1048576,
                        "name": "CodeAgent-v3 Qwen4 35B-A3B Abliterated GSQ-RCO IQ3_XXS Full-Ctx (Splash, M5 Pro, 1x up to 1M, text)"},
    QWEN4_M5_512K_MODEL: {"kind": "external", "url": f"{M5_SPLASH}/v1/chat/completions",
                          "backend_model": QWEN4_M5_MODEL, "backend_key_file": M5_SPLASH_KEY_FILE,
                          "splash_profile": "1m", "ctx": 1048576,
                          "name": "Alias -> qwen4-m5-pro (Splash, M5 Pro, 1x up to 1M, text)"},
    QWEN4_M5_SWARM_MODEL: {"kind": "external", "url": f"{M5_SPLASH}/v1/chat/completions",
                           "backend_model": QWEN4_M5_MODEL, "backend_key_file": M5_SPLASH_KEY_FILE,
                           "splash_profile": "1m", "ctx": 1048576,
                           "name": "Alias -> qwen4-m5-pro (Splash, M5 Pro, 1x up to 1M, text)"},
    QWEN4_M5_MICRO_MODEL: {"kind": "external", "url": f"{M5_SPLASH}/v1/chat/completions",
                           "backend_model": QWEN4_M5_MODEL, "backend_key_file": M5_SPLASH_KEY_FILE,
                           "splash_profile": "1m", "ctx": 1048576,
                           "name": "Alias -> qwen4-m5-pro (Splash, M5 Pro, 1x up to 1M, text)"},
    "qwen4-cleanup": {"kind": "strata", "effort": "low", "minMaxTokens": 512, "ctx": 1048576,
                      "name": "CodeAgent-v3 Qwen4 35B-A3B Cleanup (Basalt, 4090, low)"},
    MISTRAL5_NANO_MODEL: {"kind": "strata", "basalt_model": MISTRAL5_NANO_MODEL, "effort": None, "ctx": 1048576,
                          "name": "Mistral 5 Nano Uncensored MXFP4 (Basalt, 4090, 512K fast / auto-1M, text)"},
    MISTRAL5_NANO_1M_MODEL: {"kind": "strata", "basalt_model": MISTRAL5_NANO_1M_MODEL, "effort": None, "ctx": 1048576,
                             "name": "Mistral 5 Nano Uncensored MXFP4 1M (Basalt, 4090, 1M, text)"},
    MISTRAL5_NANO_VISION_MODEL: {"kind": "strata", "basalt_model": MISTRAL5_NANO_VISION_MODEL, "effort": None, "ctx": 262144,
                                 "name": "Mistral 5 Nano Uncensored MXFP4 Vision (Basalt, 4090, 256K, on-demand Pixtral)"},
    DEEPSEEK_V41_MODEL: {"kind": "strata", "basalt_model": DEEPSEEK_V41_MODEL, "effort": None, "ctx": 1048576,
                         "name": "DeepSeek V4.1 Flash 1214 Uncensored UD-IQ1_M (Basalt, 4090, 1M, DSpark spec=3, text)"},
    MUSE_GLIMMER_MODEL: {"kind": "strata", "basalt_model": MUSE_GLIMMER_MODEL, "effort": None, "ctx": 1048576,
                         "name": "Muse Glimmer 1.5 30B Heretic NVFP4 (Basalt, 4090, 8x 512K / auto-1M, vision+video)"},
    MUSE_GLIMMER_1M_MODEL: {"kind": "strata", "basalt_model": MUSE_GLIMMER_1M_MODEL, "effort": None, "ctx": 1048576,
                            "name": "Muse Glimmer 1.5 30B Heretic NVFP4 1M (Basalt, 4090, 1x 1M, vision+video)"},
    MUSE_GLIMMER_SWARM_MODEL: {"kind": "strata", "basalt_model": MUSE_GLIMMER_SWARM_MODEL, "effort": None, "ctx": 65536,
                               "name": "Muse Glimmer 1.5 30B Heretic NVFP4 Swarm (Basalt, 4090, 22x 64K, fp8, text)"},
    QWEN4_3080_MODEL: {"kind": "strata3080", "backend_model": QWEN4_3080_MODEL, "ctx": 65536,
                       "strata_profile": "64k",
                       "name": "CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS (Strata, 3080, 2x 64K)"},
    QWEN4_3080_SWARM_MODEL: {"kind": "strata3080", "backend_model": QWEN4_3080_MODEL, "ctx": 32768,
                             "strata_profile": "swarm",
                             "name": "CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS Swarm (Strata, 3080, 4x 32K)"},
    QWEN4_3080_MICRO_MODEL: {"kind": "strata3080", "backend_model": QWEN4_3080_MODEL, "ctx": 16384,
                             "strata_profile": "micro",
                             "name": "CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS Micro (Strata, 3080, 8x 16K)"},
    QWEN4_3080_256K_MODEL: {"kind": "strata3080", "backend_model": QWEN4_3080_MODEL, "ctx": 262144,
                            "strata_profile": "256k",
                            "name": "CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS Long (Strata, 3080, 1x 256K)"},
    MISTRAL5_3080_MODEL: {"kind": "strata3080", "backend_model": MISTRAL5_3080_MODEL, "ctx": 262144,
                          "strata_profile": "mistral5",
                          "name": "Concise NemoChonk Nano 95B Heretic Ultra (Strata v0.2.37, 3080 64GB, 1x 256K + CPU vision)"},
    "gemma-3080": {"kind": "strata3080", "backend_model": QWEN4_3080_MODEL, "ctx": 65536,
                   "strata_profile": "64k",
                   "name": "Legacy alias -> qwen4-3080 (CodeAgent-v3 Qwen4 35B-A3B IQ3_XXS, Strata 3080, 2x 64K)"},
    "jev-decision": {"kind": "jev", "ctx": 4096, "name": "jev-decision (PS5 / 4090 fallback) - fixed-choice answers"},
}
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


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def est_tokens(messages):
    return sum(len(text_of(m.get("content"))) for m in messages) // 3 + 8 * len(messages)


def est_request_tokens(body):
    msgs = body.get("messages") or []
    toks = est_tokens(msgs)
    tools = body.get("tools")
    if tools:
        try:
            toks += len(json.dumps(tools, ensure_ascii=False)) // 3
        except Exception:
            pass
    for m in msgs:
        if isinstance(m, dict) and m.get("tool_calls"):
            try:
                toks += len(json.dumps(m["tool_calls"], ensure_ascii=False)) // 3
            except Exception:
                pass
    return toks


def flatten_preview(text, limit=240):
    try:
        if not text:
            return ""
        return " ".join(str(text).split())[:limit]
    except Exception:
        return ""


def extract_session_id(request):
    try:
        for h in SESSION_ID_HEADERS:
            v = request.headers.get(h, "").strip()
            if v:
                return v[:128]
    except Exception:
        pass
    return ""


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


@web.middleware
async def auth(request, handler):
    if request.path in ("/health", "/") or request.path.startswith("/v1/audio/"):
        return await handler(request)
    auth_header = request.headers.get("Authorization", "")
    label = load_keys().get(auth_header[7:].strip()) if auth_header.startswith("Bearer ") else None
    if not label:
        return err(401, "missing or wrong API key", "auth")
    request["client"] = label
    return await handler(request)


async def health(_):
    return web.json_response({"status": "ok", "tier_4090": tier()})


GVS5H_PRESETS_SERVE = os.path.expanduser(os.environ.get("GVS5H_PRESETS_SERVE", "~/gvs5h-local/presets.json"))


async def gvs5h_presets(_):
    """Shared gvs5h-local presets (pools, auto batch table, lane caps) for every client machine."""
    try:
        with open(GVS5H_PRESETS_SERVE, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        return err(503, f"gvs5h presets unavailable: {e}", "server")
    return web.json_response(cfg, headers={"Cache-Control": "no-store"})


async def list_models(_):
    now = int(time.time())
    return web.json_response({"object": "list", "data": [
        {"id": mid, "object": "model", "created": now, "owned_by": "home", "name": m["name"],
         "context_length": m["ctx"]} for mid, m in MODELS.items()]})


async def proxy(request, url, body, headers=None):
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
    for attempt in (1, 2):
        upstream_replied = False
        try:
            async with session.post(url, json=body, headers=headers) as up:
                upstream_replied = True
                if tel is not None:
                    tel["status_code"] = up.status
                try:
                    if not body.get("stream"):
                        data = await up.read()
                        if tel is not None:
                            if not tel.get("ttft_s"):
                                tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
                            apply_nonstream_telemetry(tel, data, up.status)
                        return web.Response(body=data, status=up.status, content_type=up.content_type)
                    resp = web.StreamResponse(status=up.status, headers={"Content-Type": up.headers.get("Content-Type", "text/event-stream"),
                                                                         "Cache-Control": "no-cache"})
                    await resp.prepare(request)
                    tap = StreamTelemetry() if tel is not None else None
                    try:
                        async for chunk in up.content.iter_any():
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
            if data.get("loaded"):
                return True
            if not data.get("auto_load", True):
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
    """Return the loaded/loading heavy model id (DeepSeek V4.1 / Mistral 5 Nano) on Basalt, else None."""
    try:
        async with app["session"].get(f"{STRATA}/v1/models", timeout=ClientTimeout(total=2)) as r:
            if r.status == 200:
                data = (await r.json()).get("data") or []
                for item in data:
                    mid = item.get("id")
                    st = (item.get("status") or {}).get("value")
                    if mid in HEAVY_BASALT_MODELS and st in ("loaded", "loading"):
                        return mid
    except Exception:
        pass
    return None


async def alt_basalt_active(app):
    """True while a non-'home' Basalt model (e.g. qwen4-swarm, mistral5-nano, deepseek-v4.1-flash)
    is in-flight, within its idle cooldown, or currently loading on Basalt."""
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


async def strata(request, body, m):
    app = request.app
    client = request.get("client")
    tel = request.get("telemetry")
    bm = basalt_model_of(m)
    if bm != "home":
        app["alt_basalt_inflight"] = app.get("alt_basalt_inflight", 0) + 1
        app["alt_basalt_last_ts"] = time.monotonic()
        try:
            if await basalt_up(app):
                return await to_basalt(request, body, m)
            t = tier()
            est = est_request_tokens(body)
            if fits_3080(body) and await strata_3080_up(app):
                log(f"[{client}] Basalt down (tier {t}): ~{est} tokens, tools={len(body.get('tools') or [])} -> {QWEN4_3080_MODEL} on the 3080")
                if tel is not None:
                    tel["machine"] = "3080"
                    tel["target"] = QWEN4_3080_MODEL
                return await strata3080(request, body, MODELS[QWEN4_3080_MODEL])
            return await hold(request, body, m, t, est)
        finally:
            app["alt_basalt_inflight"] = max(0, app.get("alt_basalt_inflight", 1) - 1)
            app["alt_basalt_last_ts"] = time.monotonic()

    alt_active = await alt_basalt_active(app)
    heavy_loaded = await heavy_basalt_loaded(app)
    if heavy_loaded or (client in HERMES_CLIENTS and alt_active):
        est = est_request_tokens(body)
        why = f"holding {heavy_loaded}" if heavy_loaded else "busy with alt model"
        if est <= M5_SPLASH_PROMPT_BUDGET and await m5_splash_up(app):
            log(f"[{client}] Basalt {why}: routing to {QWEN4_M5_MODEL} (MacBook, ~{est} tokens)")
            if tel is not None:
                tel["machine"] = "m5"
                tel["target"] = QWEN4_M5_MODEL
                tel["state"] = "overflow"
            return await external(request, body, MODELS[QWEN4_M5_MODEL])
        if fits_3080(body) and await strata_3080_up(app):
            log(f"[{client}] Basalt {why}: routing to {QWEN4_3080_MODEL} (3080, ~{est} tokens)")
            if tel is not None:
                tel["machine"] = "3080"
                tel["target"] = QWEN4_3080_MODEL
                tel["state"] = "overflow"
            return await strata3080(request, body, MODELS[QWEN4_3080_MODEL])
        if client in HERMES_CLIENTS and alt_active:
            return await hold(request, body, m, tier(), est, wait_for_alt=True)

    if await basalt_up(app):
        return await to_basalt(request, body, m)
    t = tier()
    est = est_request_tokens(body)
    if fits_3080(body) and await strata_3080_up(app):
        log(f"[{client}] Basalt down (tier {t}): ~{est} tokens, tools={len(body.get('tools') or [])} -> {QWEN4_3080_MODEL} on the 3080")
        if tel is not None:
            tel["machine"] = "3080"
            tel["target"] = QWEN4_3080_MODEL
        return await strata3080(request, body, MODELS[QWEN4_3080_MODEL])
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
    resp = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream" if stream else "application/json", "Cache-Control": "no-cache",
        "X-Home-Queued": f"waiting for the 4090 ({why})"})
    await resp.prepare(request)
    t0 = time.monotonic()
    last_beat = t0
    try:
        while (not await basalt_up(request.app)) or (wait_for_alt and await alt_basalt_active(request.app)):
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
    async with request.app["session"].post(f"{STRATA}/v1/chat/completions", json=body,
                                           headers=basalt_session_headers(request) or None) as up:
        if tel is not None:
            tel["status_code"] = up.status
        tap = StreamTelemetry() if (tel is not None and stream) else None
        raw_parts = [] if (tel is not None and not stream) else None
        raw_len = 0
        try:
            if up.status != 200:
                log(f"[{client}] after HOLD Basalt answered {up.status}")
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
                if tap is not None:
                    tap.feed(chunk, tel)
                elif raw_parts is not None:
                    if not tel.get("ttft_s"):
                        tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
                    if raw_len < 512 * 1024:
                        raw_parts.append(chunk)
                        raw_len += len(chunk)
        except BaseException:
            up.close()
            raise
        finally:
            if tap is not None:
                tap.finalize(tel)
            elif raw_parts:
                apply_nonstream_telemetry(tel, b"".join(raw_parts), up.status)
    await resp.write_eof()
    return resp


MISTRAL5_NANO_MODELS = {MISTRAL5_NANO_MODEL, MISTRAL5_NANO_1M_MODEL, MISTRAL5_NANO_VISION_MODEL, MISTRAL5_3080_MODEL}


def clamp_reasoning_effort(body, mid, m):
    """Explicit Qwen4 model names: clamp xhigh/max to high (everyday level). Mistral 5 Nano, Muse Glimmer 1.5, and DeepSeek V4.1 Flash keep what they asked for.
    gvs5h-auto requests are re-set afterwards by apply_auto_effort (max/xhigh only for hard coding)."""
    if mid in MISTRAL5_NANO_MODELS or mid in MUSE_GLIMMER_MODELS or mid == DEEPSEEK_V41_MODEL or m.get("kind") not in ("strata", "strata3080", "external"):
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
    body.setdefault("chat_template_kwargs", {})["enable_thinking"] = m["effort"] != "none"
    body["chat_template_kwargs"]["reasoning_effort"] = m["effort"]
    if m["effort"] == "low":
        # 2026-11-18: hard thinking cap for the everyday coding-agent level (as the 4090 agent report used);
        # Strata wraps up the thinking at the cap and answers from there
        body["reasoning_budget_tokens"] = 4096


def basalt_session_headers(request):
    return {h: v for h in BASALT_SESSION_HEADERS if (v := request.headers.get(h, "").strip())}


async def to_basalt(request, body, m):
    prepare_basalt(body, m)
    return await proxy(request, f"{STRATA}/v1/chat/completions", body,
                       headers=basalt_session_headers(request) or None)


async def _proxy_external(request, body, m):
    body["model"] = m.get("backend_model", body.get("model"))
    headers = basalt_session_headers(request)
    key_file = m.get("backend_key_file")
    if key_file:
        key = Path(key_file).read_text(encoding="utf-8").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
    return await proxy(request, m["url"], body, headers=headers or None)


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


class SplashM5Coordinator:
    """Async reader/writer & profile-drain coordinator for dual-mode Splash on the M5 Pro.

    - Multiple concurrent requests for the active profile execute in parallel with zero serialization.
    - A request for the other profile drains in-flight requests to 0 (never interrupting active calls),
      performs a single POST :8096/switch swap, and wakes all waiters for the new profile.
    """
    def __init__(self):
        self.cond = asyncio.Condition()
        self.active_profile = None
        self.inflight = 0
        self.swapping = False
        self.pending_swappers = 0

    async def acquire(self, app, target_profile, request=None):
        client = request.get("client") if request is not None else ""
        tel = request.get("telemetry") if request is not None else None
        async with self.cond:
            while True:
                if not self.swapping and self.active_profile == target_profile and self.pending_swappers == 0:
                    self.inflight += 1
                    return
                if self.swapping:
                    await self.cond.wait()
                    continue
                if self.active_profile == target_profile and self.pending_swappers > 0:
                    await self.cond.wait()
                    continue

                # Need to probe or swap to target_profile
                self.pending_swappers += 1
                try:
                    while self.swapping or self.inflight > 0:
                        await self.cond.wait()
                    if self.active_profile == target_profile:
                        self.inflight += 1
                        self.cond.notify_all()
                        return
                    self.swapping = True
                finally:
                    self.pending_swappers -= 1

                # Perform probe + optional swap outside the condition lock
                swap_ok = False
                new_profile = self.active_profile
                prev_state = tel.get("state") if tel is not None else None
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
                    self.active_profile = new_profile if swap_ok else None
                    self.swapping = False
                    self.cond.notify_all()
                    raise
                else:
                    self.active_profile = new_profile
                    self.swapping = False
                    self.inflight += 1
                    self.cond.notify_all()
                    return

    async def release(self, invalidate=False):
        async with self.cond:
            self.inflight = max(0, self.inflight - 1)
            if invalidate:
                self.active_profile = None
            if self.inflight == 0 or invalidate:
                self.cond.notify_all()


def prepare_splash_m5(body):
    """Adapt reasoning fields for Splash 1.8.1 Qwen4 on M5 Pro:
    - Splash ignores reasoning_budget_tokens and reads thinking_token_budget instead.
    - Qwen4 only accepts low/high/xhigh, so Splash aliases 'medium' -> 'high';
      map 'medium' -> 'low' so worker requests stay concise instead of silently upcasting.
    """
    out = dict(body)
    rb = out.pop("reasoning_budget_tokens", None)
    if rb is not None and out.get("thinking_token_budget") is None:
        try:
            rb_int = int(rb)
            if rb_int > 0:
                out["thinking_token_budget"] = rb_int
        except (TypeError, ValueError):
            pass
    eff = out.get("reasoning_effort")
    if isinstance(eff, str) and eff.strip().lower() == "medium":
        out["reasoning_effort"] = "low"
    ctk = out.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        ceff = ctk.get("reasoning_effort")
        if isinstance(ceff, str) and ceff.strip().lower() == "medium":
            ctk2 = dict(ctk)
            ctk2["reasoning_effort"] = "low"
            out["chat_template_kwargs"] = ctk2
    return out


async def splash_m5(request, body, m):
    """Route to Splash on M5 Pro (every M5 model name uses the 1m profile, 1 lane up to 1M)."""
    app = request.app
    coord: SplashM5Coordinator = app["splash_m5_coord"]
    target_profile = m.get("splash_profile", "1m")
    try:
        await coord.acquire(app, target_profile, request)
    except SplashM5UnavailableError as e:
        return err(503, str(e))
    invalidate = False
    try:
        return await _proxy_external(request, prepare_splash_m5(body), m)
    except (ConnectionResetError, ClientConnectionResetError, ServerDisconnectedError, OSError):
        invalidate = True
        raise
    finally:
        await coord.release(invalidate=invalidate)


class Strata3080UnavailableError(Exception):
    pass


def _detect_strata_3080_profile(slots, n_ctx, model_id="", arch=""):
    mid = str(model_id or "").strip().lower()
    arch_s = str(arch or "").strip().lower()
    if arch_s == "nemochonk" or "nemochonk" in mid or "mistral5" in mid or "mistral-5" in mid:
        return "mistral5"
    for pname in ("256k", "64k", "swarm", "micro"):
        spec = STRATA_3080_PROFILES[pname]
        if slots == spec["slots_total"] and n_ctx == spec["n_ctx"]:
            return pname
    if n_ctx >= 131072 or (slots == 1 and n_ctx > 65536):
        return "256k"
    if slots >= 8 or (0 < n_ctx <= 16384):
        return "micro"
    if slots >= 4 or (0 < n_ctx <= 32768):
        return "swarm"
    if slots > 0 or n_ctx > 0:
        return "64k"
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
            loaded = bool(st.get("loaded"))
            if not loaded:
                if not st.get("auto_load", True):
                    return False, None, "Strata 3080 is unloaded and auto_load is disabled"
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
            raw_mid = st.get("model") or ""
            raw_arch = st.get("arch") or ""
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
    except asyncio.TimeoutError:
        try:
            proc.kill()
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
    """Async reader/writer & profile-drain coordinator for multi-profile Strata on the RTX 3080 (64k, swarm, micro).

    - Multiple concurrent requests for the active profile execute in parallel with zero serialization.
    - A request for another profile drains in-flight requests to 0 (never interrupting active calls),
      performs a single SSH profile swap, and wakes all waiters for the new profile.
    """
    def __init__(self):
        self.cond = asyncio.Condition()
        self.active_profile = None
        self.inflight = 0
        self.swapping = False
        self.pending_swappers = 0

    async def acquire(self, app, target_profile, request=None):
        client = request.get("client") if request is not None else ""
        tel = request.get("telemetry") if request is not None else None
        async with self.cond:
            while True:
                if not self.swapping and self.active_profile == target_profile and self.pending_swappers == 0:
                    self.inflight += 1
                    return
                if self.swapping:
                    await self.cond.wait()
                    continue
                if self.active_profile == target_profile and self.pending_swappers > 0:
                    await self.cond.wait()
                    continue

                # Need to probe or swap to target_profile
                self.pending_swappers += 1
                try:
                    while self.swapping or self.inflight > 0:
                        await self.cond.wait()
                    if self.active_profile == target_profile:
                        self.inflight += 1
                        self.cond.notify_all()
                        return
                    self.swapping = True
                finally:
                    self.pending_swappers -= 1

                # Perform probe + optional swap outside the condition lock
                swap_ok = False
                new_profile = self.active_profile
                prev_state = tel.get("state") if tel is not None else None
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
                    self.active_profile = new_profile if swap_ok else None
                    self.swapping = False
                    self.cond.notify_all()
                    raise
                else:
                    self.active_profile = new_profile
                    self.swapping = False
                    self.inflight += 1
                    self.cond.notify_all()
                    return

    async def release(self, invalidate=False):
        async with self.cond:
            self.inflight = max(0, self.inflight - 1)
            if invalidate:
                self.active_profile = None
            if self.inflight == 0 or invalidate:
                self.cond.notify_all()


async def strata3080(request, body, m):
    """Route to Strata on the RTX 3080 (qwen4-3080 2x 64K default, qwen4-3080-swarm 4x 32K, qwen4-3080-micro 8x 16K)."""
    app = request.app
    coord: Strata3080Coordinator = app["strata3080_coord"]
    target_profile = m.get("strata_profile", "64k")
    try:
        await coord.acquire(app, target_profile, request)
    except Strata3080UnavailableError as e:
        return err(503, str(e))
    invalidate = False
    try:
        body["model"] = m.get("backend_model", QWEN4_3080_MODEL)
        if target_profile == "mistral5":
            # Strata nemochonk refuses repetition/frequency/presence penalties with HTTP 400.
            for k in ("repetition_penalty", "frequency_penalty", "presence_penalty"):
                body.pop(k, None)
        return await proxy(request, f"{STRATA_3080}/v1/chat/completions", body,
                           headers=basalt_session_headers(request) or None)
    except (ConnectionResetError, ClientConnectionResetError, ServerDisconnectedError, OSError):
        invalidate = True
        raise
    finally:
        await coord.release(invalidate=invalidate)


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
    session: ClientSession = request.app["session"]
    t0 = time.time()
    async with session.post(f"{DECISION}/v1/decision", json=req,
                            headers={"X-Gateway-Forwarded": "1"}) as up:
        data = await up.json(content_type=None)
    if tel is not None and not tel.get("ttft_s"):
        tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
    schedule_rewarm(request.app)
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
        async with request.app["session"].post(f"{DECISION}/v1/decision", json=body,
                                               headers={"X-Gateway-Forwarded": "1"}) as up:
            data = await up.read()
            status = up.status
            tel["ttft_s"] = round(max(0.0, time.monotonic() - tel["_t0"]), 3)
            tel["status_code"] = status
            apply_nonstream_telemetry(tel, data, status)
        schedule_rewarm(request.app)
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



_AUTO_FORCE_APEX_RE = re.compile(
    r"\b(?:use\s+(?:95b|nano|mistral|apex|frontier|125b)|95b|125b|mistral\s*5|mistral5[- ]nano|nano[- ]solo|gvs5h[- ]nano|apex[- ]cascade|apex[- ]single|apex[- ]multi)\b",
    re.IGNORECASE,
)
# Apex = Mistral 5 Nano 95B-A7B Uncensored MXFP4 (1M ctx, 1-slot; on-demand vision via mistral5-nano-vision).
_AUTO_NANO_RE = re.compile(
    r"\b(?:use\s+(?:95b|nano|mistral|apex|frontier|125b)|95b|125b|mistral\s*5|mistral5[- ]nano|nano[- ]solo|gvs5h[- ]nano)\b",
    re.IGNORECASE,
)
_AUTO_GLIMMER_RE = re.compile(
    r"\b(?:use\s+(?:muse|glimmer)|muse[- ]?glimmer|glimmer[- ]?1\.5|glimmer[- ]?solo|gvs5h[- ]glimmer|cascade[- ]glimmer)\b",
    re.IGNORECASE,
)
_AUTO_BASALT_TO_GATEWAY = {
    "home": QWEN4_MODEL,
    "home-uncensored": "qwen4-35b-a3b-uncensored",
    "qwen4-swarm": QWEN4_SWARM_MODEL,
    "qwen4-swarm-32k": QWEN4_SWARM_32K_MODEL,
    "qwen4-micro": QWEN4_MICRO_MODEL,
    MISTRAL5_NANO_MODEL: MISTRAL5_NANO_MODEL,
    MISTRAL5_NANO_1M_MODEL: MISTRAL5_NANO_1M_MODEL,
    MISTRAL5_NANO_VISION_MODEL: MISTRAL5_NANO_VISION_MODEL,
    DEEPSEEK_V41_MODEL: DEEPSEEK_V41_MODEL,
    MUSE_GLIMMER_MODEL: MUSE_GLIMMER_MODEL,
    MUSE_GLIMMER_1M_MODEL: MUSE_GLIMMER_1M_MODEL,
    MUSE_GLIMMER_SWARM_MODEL: MUSE_GLIMMER_SWARM_MODEL,
}


def _last_user_text(body):
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            t = text_of(m.get("content")).strip()
            if t:
                return t
    return ""


HARD_CODING_QUESTION = (
    "Is this a hard coding task that needs deep thought: a complex algorithm, a concurrency or memory-ordering problem, "
    "reverse engineering, a subtle bug spread over several files, or a large multi-file refactor? "
    "Answer no for chat, home control, summaries, simple scripts, small edits, renames, typos or single small functions."
)


async def _ps5_hard_coding(app, user_text):
    """gvs5h-auto: one yes/no from the decision model. Hard coding gets reasoning effort xhigh, everything else high.
    Concrete yes/no phrasing classifies reliably (18/18 on mixed prompts); the work_type enum rarely says hard."""
    if not user_text:
        return False
    if _AUTO_FORCE_APEX_RE.search(user_text):
        return True
    payload = {
        "model": "jev-decision",
        "instructions": "Classify the user's request.",
        "schema": {"hard_coding": {"type": "boolean", "description": HARD_CODING_QUESTION}},
        "contexts": [user_text[:2500]],
    }
    try:
        async with app["session"].post(f"{DECISION}/v1/decision", json=payload,
                                       timeout=ClientTimeout(total=3.0)) as r:
            if r.status != 200:
                return False
            out = await r.json(content_type=None)
        f = out["results"][0]["fields"]["hard_coding"]
        return f.get("value") is True and float(f.get("probability") or 0) >= 0.7
    except Exception:
        return False


def apply_auto_effort(body, mid, m, hard):
    """Auto-routed requests: max/xhigh for hard coding (Mistral 5 Nano, Qwen4 4090, M5), high otherwise.
    The 3080 stays on high; a client that asked for explicit Nano effort or less thinking keeps it."""
    if m.get("kind") not in ("strata", "strata3080", "external"):
        return body
    if m.get("effort") is not None:   # fixed-effort entries (e.g. qwen4-cleanup) keep theirs
        return body
    cur = str(body.get("reasoning_effort") or "").strip().lower()
    if mid in MISTRAL5_NANO_MODELS:
        if cur:
            return body
        eff = "max" if hard else "high"
    else:
        eff = "xhigh" if hard and m.get("kind") in ("strata", "external") else "high"
        if not hard and cur in ("none", "off", "minimal", "low"):
            return body
    body = dict(body)
    body["reasoning_effort"] = eff
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk["reasoning_effort"] = eff
    ctk.setdefault("enable_thinking", True)
    body["chat_template_kwargs"] = ctk
    return body


async def _ps5_classify_auto(app, user_text):
    if not user_text:
        return {"work_type": "quick_chat", "needs_apex": False, "source": "empty"}
    if _AUTO_FORCE_APEX_RE.search(user_text):
        return {"work_type": "hard_reasoning", "needs_apex": True, "source": "regex"}
    schema = {
        "type": "object",
        "properties": {
            "work_type": {
                "type": "string",
                "enum": ["quick_chat", "research", "single_code", "hard_reasoning"],
            },
            "needs_apex": {"type": "boolean"},
        },
        "required": ["work_type", "needs_apex"],
    }
    payload = {
        "instructions": (
            "Classify this request for a local 4-machine AI cluster: "
            "quick_chat for short Q&A, status checks, or simple commands; "
            "research for exploration, summaries, or planning; "
            "single_code for writing/fixing focused code or scripts; "
            "hard_reasoning for deep crypto, reverse engineering, complex algorithms, or subtle multi-file debugging. "
            "Set needs_apex=true ONLY when the frontier 95B Mistral 5 Nano model is genuinely needed."
        ),
        "model": "jev-decision",
        "contexts": [user_text[:2500]],
        "schema": schema,
    }
    try:
        async with app["session"].post(
            f"{DECISION}/v1/decision",
            json=payload,
            timeout=ClientTimeout(total=3.0),
        ) as r:
            if r.status != 200:
                return {"work_type": "single_code", "needs_apex": False, "source": f"http_{r.status}"}
            out = await r.json(content_type=None)
    except Exception:
        return {"work_type": "single_code", "needs_apex": False, "source": "fallback"}

    fields = {}
    if isinstance(out, dict):
        if isinstance(out.get("work_type"), str):
            fields = out
        else:
            for k in ("decisions", "results", "rows", "outputs"):
                arr = out.get(k)
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    first = arr[0]
                    fields = first.get("fields") if isinstance(first.get("fields"), dict) else first
                    break
    def _val(k):
        v = fields.get(k)
        return v.get("value") if isinstance(v, dict) else v

    wt = str(_val("work_type") or "single_code").strip().lower()
    if wt not in ("quick_chat", "research", "single_code", "hard_reasoning"):
        wt = "single_code"
    raw_apex = _val("needs_apex")
    if raw_apex is None:
        raw_apex = _val("needs_125b")
    if isinstance(raw_apex, bool):
        needs_apex = raw_apex
    elif isinstance(raw_apex, str):
        needs_apex = raw_apex.strip().lower() in ("true", "1", "yes")
    else:
        needs_apex = wt == "hard_reasoning"
    return {"work_type": wt, "needs_apex": needs_apex, "source": "ps5"}


async def _probe_basalt_live(app):
    if tier() != "strata":
        return {"available": False, "reason": f"tier={tier()}"}
    try:
        async with app["session"].get(f"{STRATA}/v1/status", timeout=ClientTimeout(total=1.5)) as r:
            if r.status != 200:
                return {"available": False, "reason": f"http_{r.status}"}
            st = await r.json(content_type=None)
    except Exception as e:
        return {"available": False, "reason": type(e).__name__}
    if not isinstance(st, dict):
        return {"available": False, "reason": "bad_status"}
    conc = st.get("concurrency") if isinstance(st.get("concurrency"), dict) else {}
    act = st.get("activity") if isinstance(st.get("activity"), dict) else {}
    raw_model = str(st.get("model") or "").strip()
    loaded = bool(st.get("loaded"))
    gw_model = _AUTO_BASALT_TO_GATEWAY.get(raw_model) if loaded else None
    slots_total = int(conc.get("serving") or conc.get("slots") or st.get("slots_total") or 0)
    slots_active = int(act.get("in_flight") or conc.get("active") or st.get("slots_active") or 0)
    n_ctx = int((st.get("context") or {}).get("native") or (MODELS.get(gw_model) or {}).get("ctx") or 0)
    return {
        "available": True,
        "loaded": loaded,
        "warm_model": gw_model,
        "slots_total": slots_total,
        "slots_active": slots_active,
        "n_ctx": n_ctx,
    }


async def _probe_3080_live(app):
    up = await strata_3080_up(app)
    if not up:
        return {"available": False}
    avail, prof, _ = await strata_3080_probe_profile(app)
    if not avail:
        return {"available": False}
    prof_name = prof if prof in STRATA_3080_PROFILES else "64k"
    model_id = STRATA_3080_PROFILES[prof_name]["model_id"]
    ctx = STRATA_3080_PROFILES[prof_name]["n_ctx"]
    return {"available": True, "profile": prof_name, "model": model_id, "ctx": ctx}


async def _probe_m5_live(app):
    up = await m5_splash_up(app)
    if not up:
        return {"available": False}
    avail, prof, _ = await m5_splash_probe_profile(app)
    if not avail:
        return {"available": False}
    prof_name = prof if prof in M5_SPLASH_PROFILES else "1m"
    model_id = M5_SPLASH_PROFILES[prof_name]["model"]
    ctx = M5_SPLASH_PROFILES[prof_name]["max_context"]
    return {"available": True, "profile": prof_name, "model": model_id, "ctx": ctx}


def _request_has_image(body):
    for msg in (body.get("messages") or []):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                    return True
    return False


async def resolve_gvs5h_auto(app, body, *, allow_apex=True):
    toks = est_request_tokens(body)
    has_image = _request_has_image(body)
    user_text = _last_user_text(body)
    if allow_apex:
        cls, b4090, m5, s3080, hard = await asyncio.gather(
            _ps5_classify_auto(app, user_text),
            _probe_basalt_live(app),
            _probe_m5_live(app),
            _probe_3080_live(app),
            _ps5_hard_coding(app, user_text),
        )
        body["_gvs5h_hard"] = hard
        wt = cls["work_type"]
        needs_apex = cls["needs_apex"]
        src_tag = cls["source"]
    else:
        b4090, m5, s3080 = await asyncio.gather(
            _probe_basalt_live(app),
            _probe_m5_live(app),
            _probe_3080_live(app),
        )
        hard = False
        wt = "daily"
        needs_apex = False
        src_tag = "daily"

    # 1. RTX 4090 available
    if b4090.get("available"):
        warm = b4090.get("warm_model")
        w_tot = b4090.get("slots_total", 0)
        w_act = b4090.get("slots_active", 0)
        w_ctx = b4090.get("n_ctx", 0)
        w_busy = w_tot > 0 and w_act >= w_tot

        # Explicit Muse Glimmer 1.5 request in Auto mode -> route to muse-glimmer-1.5 (8x 512K / auto-1M, vision+video)
        if allow_apex and _AUTO_GLIMMER_RE.search(user_text) and (not w_busy or warm in MUSE_GLIMMER_MODELS) and toks <= 900000:
            return MUSE_GLIMMER_MODEL, f"ps5({src_tag}):{wt}/muse-glimmer(hard={int(hard)}) toks={toks}"

        # Escalate to Mistral 5 Nano 95B in Auto mode when PS5 flags needs_apex + hard_coding (or explicit keyword)
        want_apex = bool(_AUTO_NANO_RE.search(user_text)) or (needs_apex and (hard or wt == "hard_reasoning"))
        if allow_apex and want_apex and (not w_busy or warm in MISTRAL5_NANO_MODELS):
            if has_image and toks <= 230000:
                return MISTRAL5_NANO_VISION_MODEL, f"ps5({src_tag}):{wt}/nano-vision(hard={int(hard)}) toks={toks}"
            if not has_image and toks <= 900000:
                return MISTRAL5_NANO_MODEL, f"ps5({src_tag}):{wt}/nano-1m(hard={int(hard)}) toks={toks}"
        if allow_apex and (needs_apex or wt == "hard_reasoning") and (not w_busy or warm == QWEN4_MODEL):
            return QWEN4_MODEL, f"ps5({src_tag}):{wt}/home-1m toks={toks}"

        # Reuse whatever 4090 model is already warm if prompt fits and a slot is free (zero Basalt swap!)
        # Never auto-reuse heavy models (deepseek-v4.1-flash / mistral5-nano) for lighter Qwen4 work —
        # preserve their warm KV cache on the 4090 and route Qwen4 traffic to M5 Pro or 3080 instead.
        if warm and warm in MODELS and warm not in HEAVY_BASALT_MODELS and not w_busy and (w_ctx <= 0 or toks <= int(w_ctx * 0.78)):
            return warm, f"ps5({src_tag}):{wt} warm4090({w_act}/{w_tot}) toks={toks}"

        # If 4090 is saturated OR currently holding a larger model (DeepSeek V4.1 / Mistral 5 Nano),
        # route Qwen4 traffic to M5 Pro or 3080 using their active profiles instead of evicting 4090 KV cache.
        heavy_alt_loaded = bool(warm and warm in HEAVY_BASALT_MODELS)
        if w_busy or heavy_alt_loaded:
            tag = "overflow" if w_busy else f"preserve4090({warm})"
            if has_image:
                if m5.get("available") and toks <= 900000:
                    return QWEN4_M5_1M_MODEL, f"ps5({src_tag}):{wt} {tag}->m5(1m,vision) toks={toks}"
            else:
                if m5.get("available") and toks <= int(m5["ctx"] * 0.78):
                    return m5["model"], f"ps5({src_tag}):{wt} {tag}->m5({m5['profile']}) toks={toks}"
                if s3080.get("available") and toks <= int(s3080["ctx"] * 0.78):
                    return s3080["model"], f"ps5({src_tag}):{wt} {tag}->3080({s3080['profile']}) toks={toks}"
                if m5.get("available") and toks <= 230000:
                    return QWEN4_M5_MODEL, f"ps5({src_tag}):{wt} {tag}->m5(256k) toks={toks}"
                if m5.get("available") and toks <= 900000:
                    return QWEN4_M5_1M_MODEL, f"ps5({src_tag}):{wt} {tag}->m5(1m) toks={toks}"
                if s3080.get("available") and toks <= 58000:
                    return QWEN4_3080_MODEL, f"ps5({src_tag}):{wt} {tag}->3080(64k) toks={toks}"

        # Default to 4090 home (CodeAgent-v3, 1M ctx, 22 slots, 32 GiB free RAM)
        return QWEN4_MODEL, f"ps5({src_tag}):{wt} default4090 toks={toks}"

    # 2. RTX 4090 unavailable (gaming / off / small tier) -> auto-offload to 3080 frontier (for apex) or M5 Pro / 3080
    want_apex_offload = bool(_AUTO_NANO_RE.search(user_text)) or (needs_apex and (hard or wt == "hard_reasoning"))
    if allow_apex and want_apex_offload and not has_image and s3080.get("available") and toks <= 230000:
        return MISTRAL5_3080_MODEL, f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->3080(mistral5,hard={int(hard)}) toks={toks}"
    if has_image and m5.get("available") and toks <= 900000:
        return QWEN4_M5_1M_MODEL, f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->m5(1m,vision) toks={toks}"
    if m5.get("available") and toks <= int(m5["ctx"] * 0.78):
        return m5["model"], f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->m5({m5['profile']}) toks={toks}"
    if m5.get("available") and toks <= 230000:
        return QWEN4_M5_MODEL, f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->m5(256k) toks={toks}"
    if m5.get("available") and toks <= 900000:
        return QWEN4_M5_1M_MODEL, f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->m5(1m) toks={toks}"
    if s3080.get("available") and toks <= int(s3080["ctx"] * 0.78):
        return s3080["model"], f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->3080({s3080['profile']}) toks={toks}"
    if s3080.get("available") and toks <= 58000:
        return QWEN4_3080_MODEL, f"ps5({src_tag}):{wt} offload4090({b4090.get('reason')})->3080(64k) toks={toks}"
    return QWEN4_MODEL, f"ps5({src_tag}):{wt} fallback4090 toks={toks}"


async def chat(request):
    try:
        body = await request.json()
    except Exception:
        return err(400, "body must be JSON", "invalid_request_error")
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
    m = MODELS.get(mid)
    if not m:
        return err(404, f"unknown model {mid!r}; choose one of: {', '.join(MODELS)}", "invalid_request_error")
    routed_from = None
    if m["kind"] == "auto":
        routed_from = mid
        allow_apex = bool(m.get("allow_apex", True))
        resolved_mid, route_reason = await resolve_gvs5h_auto(request.app, body, allow_apex=allow_apex)
        log(f"[{request.get('client')}] {routed_from} -> {resolved_mid} ({route_reason})")
        mid = resolved_mid
        hard = bool(body.pop("_gvs5h_hard", False))
        body = dict(body, model=resolved_mid)
        m = MODELS[resolved_mid]
    if mid == MISTRAL5_NANO_MODEL and _request_has_image(body):
        log(f"[{request.get('client')}] {mid} -> {MISTRAL5_NANO_VISION_MODEL} (image attached, on-demand vision)")
        mid = MISTRAL5_NANO_VISION_MODEL
        body = dict(body, model=mid)
        m = MODELS[mid]
    elif mid == MISTRAL5_NANO_MODEL and est_request_tokens(body) > MISTRAL5_NANO_1M_PROMOTE_TOKENS:
        log(f"[{request.get('client')}] {mid} -> {MISTRAL5_NANO_1M_MODEL} (prompt >{MISTRAL5_NANO_1M_PROMOTE_TOKENS} tokens, auto-expanding context to 1M)")
        mid = MISTRAL5_NANO_1M_MODEL
        body = dict(body, model=mid)
        m = MODELS[mid]
    elif mid == MUSE_GLIMMER_MODEL and est_request_tokens(body) > MUSE_GLIMMER_1M_PROMOTE_TOKENS:
        log(f"[{request.get('client')}] {mid} -> {MUSE_GLIMMER_1M_MODEL} (prompt >{MUSE_GLIMMER_1M_PROMOTE_TOKENS} tokens, auto-expanding context to 1M)")
        mid = MUSE_GLIMMER_1M_MODEL
        body = dict(body, model=mid)
        m = MODELS[mid]
    body = clamp_reasoning_effort(body, mid, m)
    if routed_from:
        body = apply_auto_effort(body, mid, m, hard)
        log(f"[{request.get('client')}] {routed_from} effort={body.get('reasoning_effort')} hard={hard}")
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
        # A dropped connection (client gone mid-stream, or upstream reset after the reply
        # started) — routine, not a backend error. proxy() already logged the retry path.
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
    is_gaming = sf_activity not in ("", "idle")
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
    if live_raw.get("running") is not None:
        slots_active = int(live_raw["running"])
    elif act.get("in_flight") is not None:
        slots_active = int(act["in_flight"])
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
    is_loaded = bool(st.get("loaded", False))
    profile_str = _detect_strata_3080_profile(slots_total, n_ctx, model_id=raw_model_id, arch=raw_arch) or "" if ok else ""
    active_model = (
        STRATA_3080_PROFILES.get(profile_str, {}).get("model_id", QWEN4_3080_MODEL)
        if is_loaded else None
    )

    if gw_gaming:
        node_state = "gaming"
    elif gw_vram_blocked:
        node_state = "vram_blocked"
    elif not ok:
        node_state = "offline"
    elif is_loaded:
        node_state = "available"
    else:
        if free_mib is not None and free_mib < min_free_mib:
            node_state = "vram_blocked"
        elif st.get("auto_load", True):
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


async def build_monitor_state(app, session=None):
    now = time.time()
    mono = time.monotonic()
    status_file = _read_json_file(STATUS_FILE)
    router_data = _read_json_file(ROUTER_FILE)

    cache = app.setdefault("monitor_cache", {"ts": 0.0, "nodes": None, "ha_recent": []})
    nodes = cache.get("nodes")
    if nodes is None or (mono - float(cache.get("ts") or 0.0)) >= MONITOR_CACHE_TTL_SEC:
        sess = session or app["session"]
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
        ha_recent = []
        if isinstance(p_stats, dict) and isinstance(p_stats.get("recent"), list):
            for entry in p_stats["recent"]:
                if isinstance(entry, dict) and entry.get("client") == "home-assistant":
                    ha_recent.append(entry)
        cache["ts"] = mono
        cache["nodes"] = nodes
        cache["ha_recent"] = ha_recent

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
        "nodes": nodes,
        "inflight": inflight_out,
        "recent": merged_recent,
    }


async def monitor_state(request):
    return web.json_response(await build_monitor_state(request.app))



async def desktop_status_loop(app):
    """Poll the RTX 4090 desktop's :8089/status and mirror it atomically to STATUS_FILE for gateway + router."""
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    offline = json.dumps({"tier": "off", "mode": "off", "activity": "offline", "gpu_released": True, "pending": None})
    while True:
        try:
            async with app["session"].get(DESKTOP_STATUS_URL, timeout=ClientTimeout(total=2)) as r:
                if r.status == 200:
                    data = await r.text()
                    json.loads(data)  # validate JSON before writing
                    tmp.write_text(data, encoding="utf-8")
                    os.replace(tmp, STATUS_FILE)
                else:
                    tmp.write_text(offline, encoding="utf-8")
                    os.replace(tmp, STATUS_FILE)
        except Exception:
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
        timeout=ClientTimeout(total=1800, sock_connect=5),
    )
    app["gw_started_at"] = time.time()
    app["inflight"] = {}
    app["recent"] = collections.deque(maxlen=200)
    app["monitor_cache"] = {"ts": 0.0, "nodes": None, "ha_recent": []}
    app["req_seq"] = 0
    app["alt_basalt_inflight"] = 0
    app["alt_basalt_last_ts"] = 0.0
    app["strata3080_coord"] = Strata3080Coordinator()
    app["splash_m5_coord"] = SplashM5Coordinator()
    app["desktop_status_task"] = asyncio.create_task(desktop_status_loop(app))
    app["payload_task"] = asyncio.create_task(ha_payload_loop(app))


async def on_cleanup(app):
    app["desktop_status_task"].cancel()
    app["payload_task"].cancel()
    await app["session"].close()


def main():
    app = web.Application(middlewares=[auth], client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", list_models)
    app.router.add_get("/v1/gvs5h/presets", gvs5h_presets)
    app.router.add_get("/monitor/state", monitor_state)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/decision", decision)
    app.router.add_route("*", "/v1/audio/{tail:.*}", proxy_audio)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    log("gateway started on 0.0.0.0:8090")
    web.run_app(app, host="0.0.0.0", port=8090, print=None, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
