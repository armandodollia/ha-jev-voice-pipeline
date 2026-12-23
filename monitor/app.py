#!/usr/bin/env python3
"""Home LLM live telemetry, usage monitor, and Web Push alerter."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import queue
import signal
import sqlite3
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from pywebpush import WebPushException, webpush
    WEBPUSH_AVAILABLE = True
except Exception:
    WEBPUSH_AVAILABLE = False
    WebPushException = Exception  # type: ignore[assignment,misc]
    webpush = None  # type: ignore[assignment]

PORT = int(os.environ.get("PORT", "8080"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
STATIC_DIR = Path(__file__).resolve().parent / "static"

GATEWAY_URL = os.environ.get("GATEWAY_URL", "https://llm-api.your-tailnet.ts.net").rstrip("/")
SPLASH_URL = os.environ.get("SPLASH_URL", "http://mac-m5.your-tailnet.ts.net:8095").rstrip("/")
PS5_URL = os.environ.get("PS5_URL", "http://192.168.1.30:8081").rstrip("/")
GATEWAY_KEY_FILE = os.environ.get("GATEWAY_KEY_FILE", "/secrets/gateway.key")
SPLASH_KEY_FILE = os.environ.get("SPLASH_KEY_FILE", "/secrets/splash.key")
POLL_INTERVAL_S = float(os.environ.get("POLL_INTERVAL_S", "1.5"))
GATEWAY_INSECURE = os.environ.get("GATEWAY_INSECURE", "0") == "1"
DEMO_MODE = os.environ.get("LLM_MONITOR_DEMO", "0") == "1"
VAPID_SUBJECT = os.environ.get("VAPID_SUBJECT", "mailto:alerts@home-llm.local")

# Samples, alerts and the text of requests are kept this long. The other request numbers stay.
KEEP_S = 7 * 86400
# An error message can quote the prompt, so it counts as text too.
TEXT_COLUMNS = ("prompt_preview", "response_preview", "error")
HAS_TEXT = "(" + " OR ".join(f"{column} <> ''" for column in TEXT_COLUMNS) + ")"
CLEAR_TEXT = ", ".join(f"{column} = ''" for column in TEXT_COLUMNS)

WINDOW_SECONDS = {
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "24h": 86400,
    "7d": 604800,
    "all": 0,
}


def read_secret(path_str: str, env_fallback: str = "") -> str:
    if env_fallback and os.environ.get(env_fallback):
        return os.environ[env_fallback].strip()
    try:
        return Path(path_str).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def make_ssl_context() -> ssl.SSLContext:
    if GATEWAY_INSECURE:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    return ssl.create_default_context()


SSL_CTX = make_ssl_context()


def http_get_json(url: str, bearer: str = "", timeout: float = 3.0) -> tuple[int, Any, str | None]:
    headers = {"Accept": "application/json", "User-Agent": "home-llm-monitor/1.0"}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        ctx = SSL_CTX if url.startswith("https://") else None
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8", errors="replace")), None
    except urllib.error.HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except Exception as exc:
        return 0, None, str(exc)[:180]



def http_get_text(url: str, timeout: float = 2.0) -> tuple[int, str, str | None]:
    req = urllib.request.Request(url, headers={"User-Agent": "home-llm-monitor/1.0"}, method="GET")
    try:
        ctx = SSL_CTX if url.startswith("https://") else None
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), None
    except urllib.error.HTTPError as exc:
        return exc.code, "", f"HTTP {exc.code}"
    except Exception as exc:
        return 0, "", str(exc)[:180]


def poll_ps5(url: str) -> dict[str, Any]:
    if not url:
        return {"ok": False, "error": "PS5_URL not configured"}
    host = url.replace("http://", "").replace("https://", "")
    hc, hdata, herr = http_get_json(f"{url}/health", timeout=2.0)
    if hc != 200:
        return {"ok": False, "host": host, "error": herr or f"HTTP {hc}"}
    mc, mdata, _ = http_get_json(f"{url}/v1/models", timeout=2.0)
    sc, sdata, _ = http_get_json(f"{url}/slots", timeout=2.0)
    mtc, mtext, _ = http_get_text(f"{url}/metrics", timeout=2.0)

    model_id = "gemma-4-E4B-it-qat-UD-Q4_K_XL"
    n_ctx = 4096
    model_size_gib = 3.93
    n_params = 0
    if mc == 200 and isinstance(mdata, dict):
        items = mdata.get("data") or []
        if items and isinstance(items[0], dict):
            raw_id = str(items[0].get("id") or "")
            if raw_id:
                model_id = Path(raw_id).stem
            meta = items[0].get("meta") or {}
            if meta.get("n_ctx"):
                n_ctx = int(meta["n_ctx"])
            if meta.get("size"):
                model_size_gib = round(float(meta["size"]) / (1024 ** 3), 2)
            if meta.get("n_params"):
                n_params = int(meta["n_params"])

    slots = []
    if sc == 200 and isinstance(sdata, list):
        for s in sdata:
            if isinstance(s, dict):
                slots.append({
                    "id": int(s.get("id") or 0),
                    "is_processing": bool(s.get("is_processing")),
                    "n_ctx": int(s.get("n_ctx") or n_ctx),
                    "n_prompt_tokens": int(s.get("n_prompt_tokens") or 0),
                    "n_prompt_tokens_cache": int(s.get("n_prompt_tokens_cache") or 0),
                })
    slots_total = len(slots) or 1
    slots_active = sum(1 for s in slots if s.get("is_processing"))

    metrics: dict[str, float] = {}
    if mtc == 200 and mtext:
        for line in mtext.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith("llamacpp:"):
                k = parts[0].split(":", 1)[1]
                try:
                    metrics[k] = float(parts[1])
                except ValueError:
                    pass
    if int(metrics.get("requests_processing", 0)) > slots_active:
        slots_active = int(metrics.get("requests_processing", 0))

    return {
        "ok": True,
        "host": host,
        "model": model_id,
        "n_ctx": n_ctx,
        "n_params": n_params,
        "model_size_gib": model_size_gib,
        "decision_seqs": 64,
        "kv_type": "f16",
        "slots_total": slots_total,
        "slots_active": slots_active,
        "slots": slots,
        "metrics": {
            "prompt_tokens_total": int(metrics.get("prompt_tokens_total", 0)),
            "prompt_tokens_cached_total": int(metrics.get("prompt_tokens_cached_total", 0)),
            "n_decode_total": int(metrics.get("n_decode_total", 0)),
            "requests_processing": int(metrics.get("requests_processing", 0)),
            "requests_deferred": int(metrics.get("requests_deferred", 0)),
        },
    }


def normalize_splash(raw: dict[str, Any]) -> dict[str, Any]:
    mem_plan = raw.get("memory_plan") or {}
    device = mem_plan.get("device") or {}
    budget = mem_plan.get("budget") or {}
    mem_actual = raw.get("memory_actual") or {}
    mem_gov = raw.get("memory_governor") or {}
    sched = raw.get("scheduler") or {}
    reqs = raw.get("requests") or {}
    metrics = raw.get("metrics") or {}
    cache = raw.get("cache") or {}
    kv = raw.get("kv") or {}
    active_reqs = raw.get("active_requests") or []
    cur_dec = metrics.get("current_decode_batch") or {}

    gib = 1024 ** 3
    slots_total = int(budget.get("concurrent_requests") or 2)
    decoding = int(sched.get("decoding") or 0)
    prefilling = int(sched.get("prefilling") or 0)
    queued = int(sched.get("queued") or 0)
    slots_active = max(len(active_reqs), decoding + prefilling)
    current_tok_s = float(cur_dec.get("tokens_per_second") or 0.0) if (slots_active > 0 and cur_dec.get("valid")) else 0.0

    parsed_active = []
    for item in active_reqs:
        if isinstance(item, dict):
            parsed_active.append({
                "id": str(item.get("id", ""))[:12],
                "phase": str(item.get("phase") or "active"),
                "prompt_tokens": int(item.get("prompt_tokens") or 0),
                "generated_tokens": int(item.get("generated_tokens") or 0),
                "age_s": round(float(item.get("age_ms") or 0.0) / 1000.0, 1),
            })

    return {
        "ok": True,
        "ready": bool(raw.get("ready", True)),
        "model": "qwen4-m5-pro",
        "model_full": str((mem_plan.get("model") or {}).get("model_name") or (raw.get("instance") or {}).get("model") or ""),
        "device_name": str(device.get("device_name") or "Apple M5 Pro"),
        "gpu_cores": int(device.get("gpu_core_count") or 20),
        "max_context": int(raw.get("maximum_context_tokens") or 262144),
        "slots_total": slots_total,
        "slots_active": min(slots_active, slots_total),
        "queued": queued,
        "prefilling": prefilling,
        "decoding": decoding,
        "tok_s": round(current_tok_s, 1),
        "avg_decode_tok_s": round(float(metrics.get("decode_tokens_per_second") or 0.0), 1),
        "prefill_tok_s": round(float(metrics.get("prefill_tokens_per_second") or 0.0), 1),
        "draft_acceptance_rate": round(float(metrics.get("draft_acceptance_rate") or 0.0), 3),
        "cache_hit_rate": round(float(cache.get("hit_rate") or 0.0), 3),
        "token_hit_rate": round(float(cache.get("token_hit_rate") or 0.0), 3),
        "memory": {
            "current_gib": round(float(mem_actual.get("current_bytes") or 0.0) / gib, 2),
            "peak_gib": round(float(mem_actual.get("peak_bytes") or 0.0) / gib, 2),
            "limit_gib": round(float(mem_gov.get("limit_bytes") or budget.get("configured_memory_limit_bytes") or 0.0) / gib, 2),
            "physical_gib": round(float(device.get("physical_memory_bytes") or 0.0) / gib, 1),
            "host_avail_gib": round(float(mem_gov.get("host_available_bytes") or 0.0) / gib, 2),
            "pressure": str(raw.get("memory_pressure") or "unknown"),
            "system_pressure": str(mem_gov.get("system_pressure") or "unknown"),
            "thermal": str(raw.get("thermal_state") or "nominal"),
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
            "prompt_tokens": int(metrics.get("prefill_input_tokens") or 0),
            "output_tokens": int(metrics.get("decode_output_tokens") or 0),
        },
        "active_requests": parsed_active,
    }


def request_ts(item: dict[str, Any]) -> float:
    return float(item.get("finished_at") or item.get("started_at") or time.time())


def without_old_text(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The gateway sends its last requests again on every poll, however old they are."""
    cutoff = time.time() - KEEP_S
    return [item if request_ts(item) >= cutoff else {**item, **dict.fromkeys(TEXT_COLUMNS, "")} for item in items]


class UsageStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._old_text_in_files = True  # The last run may have stopped before its checkpoint.
        self._init_schema()
        self._forget_before(time.time() - KEEP_S)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                f"""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA secure_delete=ON;
                CREATE TABLE IF NOT EXISTS samples (
                    ts REAL PRIMARY KEY,
                    agg_tok_s REAL NOT NULL DEFAULT 0,
                    active_slots INTEGER NOT NULL DEFAULT 0,
                    total_slots INTEGER NOT NULL DEFAULT 0,
                    inflight INTEGER NOT NULL DEFAULT 0,
                    gpu4090_util REAL,
                    gpu4090_vram_pct REAL,
                    gpu4090_temp REAL,
                    gpu4090_tok_s REAL,
                    gpu4090_model TEXT,
                    m5_mem_pct REAL,
                    m5_tok_s REAL,
                    m5_active INTEGER,
                    rtx3080_active INTEGER
                );
                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    client TEXT,
                    model TEXT,
                    target TEXT,
                    machine TEXT,
                    stream INTEGER,
                    status_code INTEGER,
                    ok INTEGER,
                    error TEXT,
                    duration_s REAL,
                    ttft_s REAL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    reasoning_tokens INTEGER,
                    tok_s REAL,
                    session_id TEXT,
                    prompt_preview TEXT,
                    response_preview TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_requests_model_ts ON requests(model, ts DESC);
                CREATE INDEX IF NOT EXISTS idx_requests_text_ts ON requests(ts) WHERE {HAS_TEXT};
                CREATE TABLE IF NOT EXISTS push_subscriptions (
                    endpoint TEXT PRIMARY KEY,
                    p256dh TEXT NOT NULL,
                    auth TEXT NOT NULL,
                    user_agent TEXT,
                    created_at REAL NOT NULL,
                    last_ok_at REAL,
                    last_error TEXT
                );
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    alert_key TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alert_events_ts ON alert_events(ts DESC);
                """
            )
            self._conn.commit()

    def record_sample(self, snap: dict[str, Any]) -> None:
        ts = float(snap.get("ts") or time.time())
        nodes = snap.get("nodes") or {}
        n4090 = nodes.get("rtx4090") or {}
        nm5 = nodes.get("m5pro") or {}
        n3080 = nodes.get("rtx3080") or {}
        nps5 = nodes.get("ps5") or {}

        live4090 = n4090.get("live") or {}
        gpu4090 = n4090.get("gpu") or {}
        m5mem = nm5.get("memory") or {}

        tok4090 = float(live4090.get("tok_s") or 0.0) if n4090.get("ok") else 0.0
        tokm5 = float(nm5.get("tok_s") or 0.0) if nm5.get("ok") else 0.0
        tok3080 = float((n3080.get("live") or {}).get("tok_s") or 0.0) if n3080.get("ok") else 0.0
        agg_tok_s = round(tok4090 + tokm5 + tok3080, 1)

        s4090_act = int(live4090.get("active_slots") or 0) if n4090.get("ok") else 0
        s4090_tot = int(live4090.get("total_slots") or 0) if n4090.get("ok") else 0
        sm5_act = int(nm5.get("slots_active") or 0) if nm5.get("ok") else 0
        sm5_tot = int(nm5.get("slots_total") or 0) if nm5.get("ok") else 0
        s3080_act = int(n3080.get("slots_active") or 0) if n3080.get("ok") else 0
        s3080_tot = int(n3080.get("slots_total") or 0) if n3080.get("ok") else 0
        sps5_act = int(nps5.get("slots_active") or 0) if nps5.get("ok") else 0
        sps5_tot = int(nps5.get("slots_total") or 0) if nps5.get("ok") else 0

        vram_used = gpu4090.get("mem_used_mib")
        vram_tot = gpu4090.get("mem_total_mib")
        vram_pct = round((float(vram_used) / float(vram_tot)) * 100.0, 1) if (vram_used is not None and vram_tot) else None

        m5_cur = m5mem.get("current_gib")
        m5_lim = m5mem.get("limit_gib")
        m5_pct = round((float(m5_cur) / float(m5_lim)) * 100.0, 1) if (m5_cur is not None and m5_lim) else None

        inflight = len(snap.get("inflight") or [])
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO samples (
                    ts, agg_tok_s, active_slots, total_slots, inflight,
                    gpu4090_util, gpu4090_vram_pct, gpu4090_temp, gpu4090_tok_s, gpu4090_model,
                    m5_mem_pct, m5_tok_s, m5_active, rtx3080_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    agg_tok_s,
                    s4090_act + sm5_act + s3080_act + sps5_act,
                    s4090_tot + sm5_tot + s3080_tot + sps5_tot,
                    inflight,
                    gpu4090.get("util_pct"),
                    vram_pct,
                    gpu4090.get("temp_c"),
                    tok4090,
                    n4090.get("model"),
                    m5_pct,
                    tokm5,
                    sm5_act,
                    s3080_act,
                ),
            )
            self._conn.commit()
        self._forget_before(ts - KEEP_S)

    def _forget_before(self, cutoff: float) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM samples WHERE ts < ?", (cutoff,))
            alerts = self._conn.execute("DELETE FROM alert_events WHERE ts < ?", (cutoff,))
            requests = self._conn.execute(f"UPDATE requests SET {CLEAR_TEXT} WHERE ts < ? AND {HAS_TEXT}", (cutoff,))
            self._conn.commit()
            self._old_text_in_files |= bool(alerts.rowcount or requests.rowcount)
            if self._old_text_in_files:
                # Until a checkpoint, the old text is still in the database file or its log.
                # Don't wait for another reader, the next sample tries again.
                timeout_ms = self._conn.execute("PRAGMA busy_timeout").fetchone()[0]
                self._conn.execute("PRAGMA busy_timeout = 0")
                try:
                    busy = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
                finally:
                    self._conn.execute(f"PRAGMA busy_timeout = {timeout_ms}")
                self._old_text_in_files = bool(busy)

    def record_requests(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        with self._lock:
            for item in items:
                req_id = str(item.get("id") or "")
                if not req_id:
                    continue
                ts = request_ts(item)
                # Writing the same request on every poll would leave copies of its text in the file.
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO requests (
                        id, ts, started_at, finished_at, client, model, target, machine,
                        stream, status_code, ok, error, duration_s, ttft_s,
                        prompt_tokens, completion_tokens, reasoning_tokens, tok_s,
                        session_id, prompt_preview, response_preview
                    ) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    WHERE NOT EXISTS (SELECT 1 FROM requests WHERE id = ? AND ts = ?)
                    """,
                    (
                        req_id,
                        ts,
                        item.get("started_at"),
                        item.get("finished_at"),
                        str(item.get("client") or "unknown"),
                        str(item.get("model") or "unknown"),
                        str(item.get("target") or ""),
                        str(item.get("machine") or ""),
                        1 if item.get("stream") else 0,
                        int(item.get("status_code") or 0),
                        1 if item.get("ok") else 0,
                        item.get("error"),
                        item.get("duration_s"),
                        item.get("ttft_s"),
                        int(item.get("prompt_tokens") or 0),
                        int(item.get("completion_tokens") or 0),
                        int(item.get("reasoning_tokens") or 0),
                        item.get("tok_s"),
                        str(item.get("session_id") or ""),
                        str(item.get("prompt_preview") or "")[:360],
                        str(item.get("response_preview") or "")[:360],
                        req_id,
                        ts,
                    ),
                )
            self._conn.commit()

    def get_history(self, window: str = "1h", max_points: int = 180) -> list[dict[str, Any]]:
        sec = WINDOW_SECONDS.get(window, 3600)
        since = time.time() - sec if sec > 0 else 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, agg_tok_s, active_slots, total_slots, inflight,
                       gpu4090_util, gpu4090_vram_pct, gpu4090_temp, gpu4090_tok_s,
                       m5_mem_pct, m5_tok_s, m5_active, rtx3080_active
                FROM samples
                WHERE ts >= ?
                ORDER BY ts ASC
                """,
                (since,),
            ).fetchall()
        data = [dict(r) for r in rows]
        if len(data) <= max_points:
            return data
        step = len(data) / max_points
        return [data[int(i * step)] for i in range(max_points)]

    def get_usage(self, window: str = "24h") -> dict[str, Any]:
        sec = WINDOW_SECONDS.get(window, 86400)
        since = time.time() - sec if sec > 0 else 0
        with self._lock:
            summary_row = self._conn.execute(
                """
                SELECT COUNT(*) AS requests,
                       SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS errors,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       AVG(CASE WHEN tok_s > 0 THEN tok_s END) AS avg_tok_s,
                       AVG(CASE WHEN duration_s > 0 THEN duration_s END) AS avg_duration_s
                FROM requests
                WHERE ts >= ?
                """,
                (since,),
            ).fetchone()

            model_rows = self._conn.execute(
                """
                SELECT model, machine,
                       COUNT(*) AS requests,
                       SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS errors,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       AVG(CASE WHEN tok_s > 0 THEN tok_s END) AS avg_tok_s,
                       AVG(CASE WHEN duration_s > 0 THEN duration_s END) AS avg_duration_s
                FROM requests
                WHERE ts >= ?
                GROUP BY model, machine
                ORDER BY requests DESC, completion_tokens DESC
                """,
                (since,),
            ).fetchall()

            client_rows = self._conn.execute(
                """
                SELECT client,
                       COUNT(*) AS requests,
                       SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS errors,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens
                FROM requests
                WHERE ts >= ?
                GROUP BY client
                ORDER BY requests DESC
                """,
                (since,),
            ).fetchall()

            recent_rows = self._conn.execute(
                """
                SELECT id, ts, started_at, finished_at, client, model, target, machine,
                       stream, status_code, ok, error, duration_s, ttft_s,
                       prompt_tokens, completion_tokens, reasoning_tokens, tok_s,
                       session_id, prompt_preview, response_preview
                FROM requests
                WHERE ts >= ?
                ORDER BY ts DESC
                LIMIT 120
                """,
                (since,),
            ).fetchall()

        summary = dict(summary_row) if summary_row else {}
        return {
            "window": window,
            "requests": int(summary.get("requests") or 0),
            "errors": int(summary.get("errors") or 0),
            "prompt_tokens": int(summary.get("prompt_tokens") or 0),
            "completion_tokens": int(summary.get("completion_tokens") or 0),
            "avg_tok_s": round(float(summary.get("avg_tok_s") or 0.0), 1),
            "avg_duration_s": round(float(summary.get("avg_duration_s") or 0.0), 2),
            "by_model": [
                {
                    "model": r["model"],
                    "machine": r["machine"],
                    "requests": int(r["requests"] or 0),
                    "errors": int(r["errors"] or 0),
                    "prompt_tokens": int(r["prompt_tokens"] or 0),
                    "completion_tokens": int(r["completion_tokens"] or 0),
                    "avg_tok_s": round(float(r["avg_tok_s"] or 0.0), 1),
                    "avg_duration_s": round(float(r["avg_duration_s"] or 0.0), 2),
                }
                for r in model_rows
            ],
            "by_client": [
                {
                    "client": r["client"],
                    "requests": int(r["requests"] or 0),
                    "errors": int(r["errors"] or 0),
                    "prompt_tokens": int(r["prompt_tokens"] or 0),
                    "completion_tokens": int(r["completion_tokens"] or 0),
                }
                for r in client_rows
            ],
            "recent": [dict(r) for r in recent_rows],
        }

    def upsert_subscription(self, endpoint: str, p256dh: str, auth: str, user_agent: str = "") -> int:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO push_subscriptions (endpoint, p256dh, auth, user_agent, created_at, last_error)
                VALUES (?, ?, ?, ?, ?, NULL)
                ON CONFLICT(endpoint) DO UPDATE SET
                    p256dh = excluded.p256dh,
                    auth = excluded.auth,
                    user_agent = excluded.user_agent,
                    last_error = NULL
                """,
                (endpoint, p256dh, auth, user_agent[:240], now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT COUNT(*) FROM push_subscriptions").fetchone()
            return int(row[0]) if row else 0

    def delete_subscription(self, endpoint: str) -> int:
        with self._lock:
            self._conn.execute("DELETE FROM push_subscriptions WHERE endpoint = ?", (endpoint,))
            self._conn.commit()
            row = self._conn.execute("SELECT COUNT(*) FROM push_subscriptions").fetchone()
            return int(row[0]) if row else 0

    def list_subscriptions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT endpoint, p256dh, auth, user_agent, created_at, last_ok_at, last_error FROM push_subscriptions"
            ).fetchall()
            return [dict(r) for r in rows]

    def count_subscriptions(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM push_subscriptions").fetchone()
            return int(row[0]) if row else 0

    def mark_subscription_result(self, endpoint: str, ok: bool, error: str | None = None) -> None:
        now = time.time()
        with self._lock:
            if ok:
                self._conn.execute(
                    "UPDATE push_subscriptions SET last_ok_at = ?, last_error = NULL WHERE endpoint = ?",
                    (now, endpoint),
                )
            else:
                self._conn.execute(
                    "UPDATE push_subscriptions SET last_error = ? WHERE endpoint = ?",
                    ((error or "")[:240], endpoint),
                )
            self._conn.commit()

    def record_alert_event(self, alert_key: str, severity: str, title: str, body: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO alert_events (ts, alert_key, severity, title, body) VALUES (?, ?, ?, ?, ?)",
                (now, alert_key, severity, title[:160], body[:400]),
            )
            self._conn.commit()

    def get_recent_alerts(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, alert_key, severity, title, body FROM alert_events ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_error_summary(self, window_s: float = 300.0) -> tuple[int, str, int]:
        cutoff = time.time() - window_s
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM requests WHERE ts >= ? AND ok = 0",
                (cutoff,),
            ).fetchone()
            cnt = int(row["cnt"] or 0) if row else 0
            if cnt == 0:
                return 0, "", 0
            latest = self._conn.execute(
                "SELECT model, status_code FROM requests WHERE ts >= ? AND ok = 0 ORDER BY ts DESC LIMIT 1",
                (cutoff,),
            ).fetchone()
            if not latest:
                return cnt, "", 0
            return cnt, str(latest["model"] or "unknown"), int(latest["status_code"] or 0)


class PushManager:
    def __init__(self, data_dir: Path, store: UsageStore) -> None:
        self.data_dir = data_dir
        self.store = store
        self.priv_path = data_dir / "vapid_private.pem"
        self.pub_path = data_dir / "vapid_public.txt"
        self.public_key = ""
        self.enabled = False
        self._send_lock = threading.Lock()
        self._init_keys()

    def _init_keys(self) -> None:
        if not WEBPUSH_AVAILABLE:
            print("[push] pywebpush/cryptography unavailable; push notifications disabled", file=sys.stderr, flush=True)
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            if self.priv_path.is_file() and self.pub_path.is_file():
                self.public_key = self.pub_path.read_text(encoding="utf-8").strip()
            else:
                priv = ec.generate_private_key(ec.SECP256R1())
                pem_bytes = priv.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                )
                pub_bytes = priv.public_key().public_bytes(
                    encoding=serialization.Encoding.X962,
                    format=serialization.PublicFormat.UncompressedPoint,
                )
                self.public_key = base64.urlsafe_b64encode(pub_bytes).rstrip(b"=").decode("ascii")
                self.priv_path.write_bytes(pem_bytes)
                try:
                    os.chmod(self.priv_path, 0o600)
                except OSError:
                    pass
                self.pub_path.write_text(self.public_key + "\n", encoding="utf-8")
            self.enabled = bool(self.public_key and self.priv_path.is_file())
        except Exception as exc:
            print(f"[push] VAPID init error: {exc}", file=sys.stderr, flush=True)
            self.enabled = False

    def send_to_all(
        self,
        title: str,
        body: str,
        *,
        tag: str,
        severity: str = "warn",
        url: str = "/",
        only_endpoint: str | None = None,
    ) -> dict[str, Any]:
        if not self.enabled or webpush is None:
            return {"ok": False, "sent": 0, "failed": 0, "removed": 0, "errors": ["Push not enabled on server"]}
        subs = self.store.list_subscriptions()
        if only_endpoint:
            subs = [s for s in subs if s["endpoint"] == only_endpoint]
        payload = json.dumps(
            {"title": title, "body": body, "tag": tag, "severity": severity, "url": url, "ts": time.time()},
            separators=(",", ":"),
        )
        sent = 0
        failed = 0
        removed = 0
        errors: list[str] = []
        with self._send_lock:
            for sub in subs:
                ep = sub["endpoint"]
                try:
                    webpush(
                        subscription_info={
                            "endpoint": ep,
                            "keys": {"p256dh": sub["p256dh"], "auth": sub["auth"]},
                        },
                        data=payload,
                        vapid_private_key=str(self.priv_path),
                        vapid_claims={"sub": VAPID_SUBJECT},
                        ttl=3600,
                        timeout=10,
                    )
                    self.store.mark_subscription_result(ep, True)
                    sent += 1
                except WebPushException as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    msg = str(exc)[:180]
                    if status in (404, 410):
                        self.store.delete_subscription(ep)
                        removed += 1
                    else:
                        self.store.mark_subscription_result(ep, False, msg)
                        failed += 1
                        errors.append(msg)
                except Exception as exc:
                    msg = str(exc)[:180]
                    self.store.mark_subscription_result(ep, False, msg)
                    failed += 1
                    errors.append(msg)
        return {"ok": sent > 0 or (failed == 0 and len(subs) == 0), "sent": sent, "failed": failed, "removed": removed, "errors": errors}

    def send_async(self, title: str, body: str, *, tag: str, severity: str = "warn", url: str = "/") -> None:
        if not self.enabled or self.store.count_subscriptions() == 0:
            return
        threading.Thread(
            target=self.send_to_all,
            kwargs={"title": title, "body": body, "tag": tag, "severity": severity, "url": url},
            name=f"push-{tag}",
            daemon=True,
        ).start()


class AlertEngine:
    """Debounced, cooldown-protected issue detector that fires Web Push alerts."""

    STARTUP_GRACE_S = 15.0

    def __init__(self, store: UsageStore, push: PushManager) -> None:
        self.store = store
        self.push = push
        self._started_at = time.monotonic()
        self._lock = threading.Lock()
        self._rules: dict[str, dict[str, Any]] = {}

    def _eval_rule(
        self,
        key: str,
        *,
        breached: bool,
        recovered: bool,
        hold_s: float,
        recover_s: float,
        cooldown_s: float,
        severity: str,
        title: str,
        body: str,
        recover_title: str,
        recover_body: str,
        now_mono: float,
    ) -> None:
        st = self._rules.setdefault(
            key,
            {
                "breach_since": None,
                "clear_since": None,
                "active": False,
                "active_since": None,
                "last_sent": 0.0,
                "severity": severity,
                "title": "",
                "body": "",
            },
        )
        if breached:
            st["clear_since"] = None
            if st["breach_since"] is None:
                st["breach_since"] = now_mono
            held = now_mono - st["breach_since"]
            if held >= hold_s:
                should_notify = (not st["active"]) or (now_mono - st["last_sent"] >= cooldown_s)
                if not st["active"]:
                    st["active"] = True
                    st["active_since"] = time.time()
                st["severity"] = severity
                st["title"] = title
                st["body"] = body
                if should_notify:
                    st["last_sent"] = now_mono
                    self.store.record_alert_event(key, severity, title, body)
                    self.push.send_async(title, body, tag=f"llm-{key}", severity=severity)
        elif recovered:
            st["breach_since"] = None
            if st["active"]:
                if st["clear_since"] is None:
                    st["clear_since"] = now_mono
                if now_mono - st["clear_since"] >= recover_s:
                    st["active"] = False
                    st["active_since"] = None
                    st["clear_since"] = None
                    self.store.record_alert_event(key, "resolved", recover_title, recover_body)
                    self.push.send_async(recover_title, recover_body, tag=f"llm-{key}", severity="resolved")
        else:
            # Hysteresis band (neither breached nor recovered)
            st["breach_since"] = None
            st["clear_since"] = None

    def evaluate(self, snap: dict[str, Any]) -> None:
        now_mono = time.monotonic()
        if now_mono - self._started_at < self.STARTUP_GRACE_S:
            return
        if DEMO_MODE:
            return

        mode = snap.get("telemetry_mode") or "offline"
        gw = snap.get("gateway") or {}
        nodes = snap.get("nodes") or {}
        n4090 = nodes.get("rtx4090") or {}
        nm5 = nodes.get("m5pro") or {}
        n3080 = nodes.get("rtx3080") or {}
        nps5 = nodes.get("ps5") or {}

        gw_down = mode != "full" or not gw.get("ok")
        gw_err = str(gw.get("note") or "Gateway telemetry unreachable")

        with self._lock:
            self._eval_rule(
                "gateway_down",
                breached=gw_down,
                recovered=not gw_down,
                hold_s=30.0,
                recover_s=15.0,
                cooldown_s=1800.0,
                severity="critical",
                title="Desktop Gateway Offline",
                body=f"Control-plane gateway unreachable ({gw_err}).",
                recover_title="Desktop Gateway Restored",
                recover_body="Full cluster telemetry from the gateway is back online.",
                now_mono=now_mono,
            )

            # Only alert per-node 4090/3080 offline when gateway itself is up (avoids duplicate alerts)
            if not gw_down:
                n4090_down = not bool(n4090.get("ok"))
                self._eval_rule(
                    "node_4090_offline",
                    breached=n4090_down,
                    recovered=not n4090_down,
                    hold_s=30.0,
                    recover_s=15.0,
                    cooldown_s=1800.0,
                    severity="critical",
                    title="RTX 4090 Basalt Offline",
                    body=str(n4090.get("error") or "Basalt endpoint on the RTX 4090 desktop is not responding."),
                    recover_title="RTX 4090 Basalt Online",
                    recover_body=f"Basalt is back online ({n4090.get('model') or 'ready'}).",
                    now_mono=now_mono,
                )

                n3080_down = not bool(n3080.get("ok"))
                self._eval_rule(
                    "node_3080_offline",
                    breached=n3080_down,
                    recovered=not n3080_down,
                    hold_s=45.0,
                    recover_s=15.0,
                    cooldown_s=1800.0,
                    severity="warn",
                    title="RTX 3080 Worker Offline",
                    body=str(n3080.get("error") or "RTX 3080 Strata server is unreachable."),
                    recover_title="RTX 3080 Worker Online",
                    recover_body="RTX 3080 Strata server is back online.",
                    now_mono=now_mono,
                )

            m5_down = not bool(nm5.get("ok"))
            self._eval_rule(
                "node_m5_offline",
                breached=m5_down,
                recovered=not m5_down,
                hold_s=45.0,
                recover_s=15.0,
                cooldown_s=1800.0,
                severity="warn",
                title="Apple M5 Pro Splash Offline",
                body=str(nm5.get("error") or "Splash on MacBook Pro is not responding."),
                recover_title="Apple M5 Pro Splash Online",
                recover_body="M5 Pro Splash is back online.",
                now_mono=now_mono,
            )

            ps5_down = not bool(nps5.get("ok"))
            self._eval_rule(
                "node_ps5_offline",
                breached=ps5_down,
                recovered=not ps5_down,
                hold_s=45.0,
                recover_s=15.0,
                cooldown_s=1800.0,
                severity="warn",
                title="PlayStation 5 PS5LM Offline",
                body=str(nps5.get("error") or "PS5LM decision server is unreachable."),
                recover_title="PlayStation 5 PS5LM Online",
                recover_body="PS5LM Gemma 4 E4B decision server is back online.",
                now_mono=now_mono,
            )

            if n4090.get("ok"):
                temp = float((n4090.get("gpu") or {}).get("temp_c") or 0.0)
                self._eval_rule(
                    "gpu_4090_hot",
                    breached=temp >= 83.0,
                    recovered=temp > 0 and temp <= 78.0,
                    hold_s=30.0,
                    recover_s=30.0,
                    cooldown_s=900.0,
                    severity="warn",
                    title=f"RTX 4090 Hot ({temp:.0f}°C)",
                    body=f"4090 GPU temperature reached {temp:.0f}°C.",
                    recover_title="RTX 4090 Temp Normal",
                    recover_body=f"4090 cooled back down to {temp:.0f}°C.",
                    now_mono=now_mono,
                )

            if nm5.get("ok"):
                mem = nm5.get("memory") or {}
                p1 = str(mem.get("pressure") or "normal").lower()
                p2 = str(mem.get("system_pressure") or "normal").lower()
                mem_bad = p1 in ("warning", "critical") or p2 in ("warning", "critical")
                self._eval_rule(
                    "m5_mem_pressure",
                    breached=mem_bad,
                    recovered=not mem_bad,
                    hold_s=30.0,
                    recover_s=30.0,
                    cooldown_s=1200.0,
                    severity="warn",
                    title="M5 Pro Memory Pressure",
                    body=f"Splash pressure={p1}, system={p2} ({mem.get('current_gib', '?')} / {mem.get('limit_gib', '?')} GiB).",
                    recover_title="M5 Pro Memory Normal",
                    recover_body="MacBook Pro memory pressure returned to normal.",
                    now_mono=now_mono,
                )

                thermal = str(mem.get("thermal") or "nominal").lower()
                therm_bad = thermal in ("serious", "critical")
                self._eval_rule(
                    "m5_thermal",
                    breached=therm_bad,
                    recovered=not therm_bad,
                    hold_s=45.0,
                    recover_s=30.0,
                    cooldown_s=1200.0,
                    severity="warn",
                    title=f"M5 Pro Thermal: {thermal.title()}",
                    body=f"MacBook Pro thermal state is {thermal}.",
                    recover_title="M5 Pro Thermal Normal",
                    recover_body="MacBook Pro thermal state returned to normal.",
                    now_mono=now_mono,
                )

            err_cnt, err_model, err_status = self.store.get_recent_error_summary(300.0)
            self._eval_rule(
                "error_burst",
                breached=err_cnt >= 3,
                recovered=err_cnt == 0,
                hold_s=5.0,
                recover_s=30.0,
                cooldown_s=900.0,
                severity="warn",
                title=f"LLM Request Errors ({err_cnt} in 5m)",
                # Alerts outlive the request, so they don't quote its error message.
                body=f"Latest failure on {err_model}: HTTP {err_status}. The monitor shows the message.",
                recover_title="LLM Request Errors Cleared",
                recover_body="No failed requests in the last 5 minutes.",
                now_mono=now_mono,
            )

    def active_alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for key, st in self._rules.items():
                if st.get("active"):
                    out.append(
                        {
                            "key": key,
                            "severity": st.get("severity"),
                            "title": st.get("title"),
                            "body": st.get("body"),
                            "since": st.get("active_since"),
                        }
                    )
            return out


def build_demo_snapshot() -> dict[str, Any]:
    now = time.time()
    return {
        "ts": now,
        "telemetry_mode": "full",
        "gateway": {
            "ok": True,
            "monitor_endpoint": True,
            "tier_4090": "strata",
            "started_at": now - 14820,
            "alt_basalt_inflight": 5,
            "alt_basalt_active": True,
        },
        "nodes": {
            "rtx4090": {
                "ok": True,
                "model": "qwen4-swarm",
                "loaded": True,
                "loading": False,
                "asleep": False,
                "engine": "0.5.7",
                "uptime_s": 104398,
                "live": {
                    "state": "generating",
                    "tok_s": 248.4,
                    "active_slots": 5,
                    "total_slots": 6,
                    "queued": 0,
                    "phase": "answering",
                    "prompt_tokens": 34649,
                    "generated": 8750,
                },
                "totals": {"requests": 1282, "prompt": 16712776, "reused": 1134654, "written": 6516180},
                "gpu": {
                    "name": "NVIDIA GeForce RTX 4090",
                    "util_pct": 97,
                    "mem_used_mib": 22990,
                    "mem_total_mib": 24564,
                    "temp_c": 52,
                    "power_w": 201.4,
                    "power_limit_w": 450,
                    "vram_parts": {"experts_mib": 12960, "kv_mib": 3472, "other_mib": 6558},
                },
                "ram": {"used_gib": 37.8, "total_gib": 63.6, "cpu_pct": 68.4},
                "slots": [
                    {"id": 0, "is_processing": True, "state": "generating", "model": "qwen4-swarm", "tok_s": 51.2, "generated": 1420, "max_tokens": 8192, "prompt_tokens": 6420, "ctx_used": 7840, "reused": 4120, "ttft_s": 0.9},
                    {"id": 1, "is_processing": True, "state": "generating", "model": "qwen4-swarm", "tok_s": 49.8, "generated": 980, "max_tokens": 8192, "prompt_tokens": 5810, "ctx_used": 6790, "reused": 3900, "ttft_s": 1.1},
                    {"id": 2, "is_processing": True, "state": "generating", "model": "qwen4-swarm", "tok_s": 48.6, "generated": 2110, "max_tokens": 16384, "prompt_tokens": 8120, "ctx_used": 10230, "reused": 5100, "ttft_s": 1.3},
                    {"id": 3, "is_processing": True, "state": "prefill", "model": "qwen4-swarm", "tok_s": 0.0, "generated": 0, "max_tokens": 8192, "prompt_tokens": 7299, "ctx_used": 7299, "reused": 2100, "ttft_s": 0.0},
                    {"id": 4, "is_processing": True, "state": "generating", "model": "qwen4-swarm", "tok_s": 50.1, "generated": 612, "max_tokens": 8192, "prompt_tokens": 7000, "ctx_used": 7612, "reused": 3200, "ttft_s": 0.8},
                    {"id": 5, "is_processing": False, "state": "idle", "model": "qwen4-swarm", "tok_s": 0.0, "generated": 0, "max_tokens": 0, "prompt_tokens": 0, "ctx_used": 0, "reused": 0, "ttft_s": 0.0},
                ],
                "models": [
                    {"id": "home", "status": "unloaded", "n_ctx": 1048576},
                    {"id": "qwen4-swarm", "status": "loaded", "n_ctx": 262144},
                    {"id": "qwen3.8-flash-next", "status": "unloaded", "n_ctx": 131072},
                ],
            },
            "m5pro": {
                "ok": True,
                "ready": True,
                "model": "qwen4-m5-pro",
                "model_full": "bartowski/bottlecapai_ThinkingCap-Qwen4-35B-A3B-GGUF:IQ3_XXS",
                "device_name": "Apple M5 Pro",
                "gpu_cores": 20,
                "max_context": 262144,
                "slots_total": 2,
                "slots_active": 2,
                "queued": 0,
                "prefilling": 0,
                "decoding": 2,
                "tok_s": 112.6,
                "avg_decode_tok_s": 98.9,
                "prefill_tok_s": 2210.6,
                "draft_acceptance_rate": 0.632,
                "cache_hit_rate": 0.908,
                "token_hit_rate": 0.567,
                "memory": {
                    "current_gib": 11.44,
                    "peak_gib": 11.98,
                    "limit_gib": 13.0,
                    "physical_gib": 24.0,
                    "host_avail_gib": 3.41,
                    "pressure": "normal",
                    "system_pressure": "normal",
                    "thermal": "nominal",
                },
                "kv": {"pages_active": 112, "pages_cache": 1594, "pages_free": 1366, "pages_allocated": 3072},
                "totals": {"submitted": 308, "completed": 299, "cancelled": 9, "failed": 0, "prompt_tokens": 2986035, "output_tokens": 1593888},
                "active_requests": [
                    {"id": "req-91a4", "phase": "decoding", "prompt_tokens": 5840, "generated_tokens": 642, "age_s": 11.8},
                    {"id": "req-91b2", "phase": "decoding", "prompt_tokens": 4120, "generated_tokens": 319, "age_s": 6.4},
                ],
            },
            "rtx3080": {
                "ok": True,
                "model": "gemma-4-E4B-it-qat-UD-Q4_K_XL",
                "aliases": ["gemma-3080", "jev-decision"],
                "n_ctx": 8192,
                "slots_total": 2,
                "slots_active": 1,
                "model_size_gib": 3.91,
                "router_worker": {"last_poll_s": 2, "tier": "gemma", "activity": "busy"},
                "slots": [
                    {"id": 0, "is_processing": True, "n_ctx": 4096, "n_prompt_tokens": 940, "n_prompt_tokens_processed": 940, "n_prompt_tokens_cache": 320},
                    {"id": 1, "is_processing": False, "n_ctx": 4096, "n_prompt_tokens": 0, "n_prompt_tokens_processed": 0, "n_prompt_tokens_cache": 0},
                ],
            },
        },
        "inflight": [
            {"id": "gw-a1", "client": "desktop", "model": "qwen4-35b-a3b-swarm", "machine": "4090", "stream": False, "state": "running", "started_at": now - 28.4, "elapsed_s": 28.4, "session_id": "inv_fc_902f7928:w1", "prompt_preview": "Reconstruct Module B cluster 0x902f7928 and verify 4 Unicorn fixtures..."},
            {"id": "gw-a2", "client": "desktop", "model": "qwen4-m5-pro", "machine": "m5", "stream": False, "state": "running", "started_at": now - 11.8, "elapsed_s": 11.8, "session_id": "inv_fc_90310a10:fast", "prompt_preview": "Classify unclassified region 0x90310a10 (312 bytes) against stock vectors..."},
            {"id": "gw-a3", "client": "hermes-pc", "model": "gemma-3080", "machine": "3080", "stream": False, "state": "running", "started_at": now - 0.4, "elapsed_s": 0.4, "session_id": "cutoff-44", "prompt_preview": "Summarize failed iteration diff and keep only the concrete register mismatch..."},
        ],
        "recent": [
            {"id": "gw-099", "ts": now - 14, "started_at": now - 31, "finished_at": now - 14, "client": "desktop", "model": "qwen4-35b-a3b-swarm", "target": "qwen4-swarm", "machine": "4090", "stream": False, "status_code": 200, "ok": True, "error": None, "duration_s": 17.2, "ttft_s": 1.1, "prompt_tokens": 6410, "completion_tokens": 1108, "reasoning_tokens": 680, "tok_s": 64.4, "session_id": "inv_fc_902f7928", "prompt_preview": "Emit byte-exact ARM Thumb-2 assembly for cluster 0x902f7928 and check replay output.", "response_preview": "Updated cluster_902f7928.s with literal pool alignment at +0x44; all 4 Unicorn replays matched."},
            {"id": "gw-098", "ts": now - 22, "started_at": now - 22.2, "finished_at": now - 22.0, "client": "desktop", "model": "jev-decision", "target": "decision", "machine": "3080", "stream": False, "status_code": 200, "ok": True, "error": None, "duration_s": 0.11, "ttft_s": 0.11, "prompt_tokens": 412, "completion_tokens": 6, "reasoning_tokens": 0, "tok_s": 54.5, "session_id": "gate-12", "prompt_preview": "Classify task difficulty: EASY or HARD for 180-byte table stub.", "response_preview": "EASY"},
            {"id": "gw-097", "ts": now - 49, "started_at": now - 63, "finished_at": now - 49, "client": "hermes-pc", "model": "qwen4-m5-pro", "target": "qwen4-m5-pro", "machine": "m5", "stream": True, "status_code": 200, "ok": True, "error": None, "duration_s": 14.1, "ttft_s": 0.7, "prompt_tokens": 4820, "completion_tokens": 1520, "reasoning_tokens": 810, "tok_s": 107.8, "session_id": "hermes-overflow", "prompt_preview": "Draft summary of today's Obsidian executive capture notes.", "response_preview": "Captured 3 action items for maintenance, Home LLM monitor deployment, and firmware rebuild."},
        ],
    }


class MonitorHub:
    def __init__(self, store: UsageStore, alerts: AlertEngine | None = None) -> None:
        self.store = store
        self.alerts = alerts
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "ts": time.time(),
            "telemetry_mode": "starting",
            "gateway": {"ok": False, "monitor_endpoint": False, "tier_4090": None},
            "nodes": {
                "rtx4090": {"ok": False, "error": "Connecting..."},
                "m5pro": {"ok": False, "error": "Connecting..."},
                "rtx3080": {"ok": False, "error": "Connecting..."},
                "ps5": {"ok": False, "error": "Connecting..."},
            },
            "inflight": [],
            "recent": [],
        }
        self._subscribers: set[queue.Queue[str]] = set()
        self._last_sample_ts = 0.0
        self._stop = threading.Event()

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=8)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def get_snapshot(self, window: str = "24h") -> dict[str, Any]:
        with self._lock:
            snap = json.loads(json.dumps(self._state))
        snap["usage"] = self.store.get_usage(window)
        return snap

    def _broadcast(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"))
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(raw)
            except Exception:
                pass

    def poll_once(self) -> None:
        if DEMO_MODE:
            snap = build_demo_snapshot()
            self.store.record_requests(snap.get("recent") or [])
            now = snap["ts"]
            if now - self._last_sample_ts >= 5.0:
                self.store.record_sample(snap)
                self._last_sample_ts = now
            with self._lock:
                self._state = snap
            self._broadcast(self.get_snapshot("24h"))
            return

        now = time.time()
        gw_key = read_secret(GATEWAY_KEY_FILE, "GATEWAY_KEY")
        splash_key = read_secret(SPLASH_KEY_FILE, "SPLASH_KEY")

        code, mon, mon_err = http_get_json(f"{GATEWAY_URL}/monitor/state", bearer=gw_key, timeout=3.5)

        if code == 200 and isinstance(mon, dict):
            snap = {
                "ts": float(mon.get("ts") or now),
                "telemetry_mode": "full",
                "notice": mon.get("notice") or None,
                "gateway": {
                    "ok": True,
                    "monitor_endpoint": True,
                    **(mon.get("gateway") or {}),
                },
                "nodes": mon.get("nodes") or {},
                "inflight": mon.get("inflight") or [],
                "recent": without_old_text(mon.get("recent") or []),
            }
            # Fallback direct Splash poll if gateway couldn't reach M5 Pro
            if not (snap["nodes"].get("m5pro") or {}).get("ok") and splash_key:
                sc, sdata, serr = http_get_json(f"{SPLASH_URL}/status", bearer=splash_key, timeout=2.5)
                if sc == 200 and isinstance(sdata, dict):
                    snap["nodes"]["m5pro"] = normalize_splash(sdata)
            gw_ps5 = snap["nodes"].get("ps5")
            if not (isinstance(gw_ps5, dict) and gw_ps5.get("ok")):
                direct_ps5 = poll_ps5(PS5_URL)
                if isinstance(gw_ps5, dict) and gw_ps5.get("decision_stats"):
                    direct_ps5["decision_stats"] = gw_ps5["decision_stats"]
                snap["nodes"]["ps5"] = direct_ps5
            self.store.record_requests(snap["recent"])
        else:
            # Gateway /monitor/state unavailable: fall back to /health + direct Splash /status
            # so M5 Pro and gateway health stay visible while retrying.
            hcode, hdata, herr = http_get_json(f"{GATEWAY_URL}/health", timeout=2.5)
            gw_ok = hcode == 200 and isinstance(hdata, dict)
            tier_4090 = (hdata or {}).get("tier_4090") if gw_ok else None

            m5_node: dict[str, Any] = {"ok": False, "error": "No Splash API key configured"}
            if splash_key:
                sc, sdata, serr = http_get_json(f"{SPLASH_URL}/status", bearer=splash_key, timeout=2.5)
                if sc == 200 and isinstance(sdata, dict):
                    m5_node = normalize_splash(sdata)
                else:
                    m5_node = {"ok": False, "error": serr or f"HTTP {sc}"}

            err_msg = mon_err or (f"HTTP {code}" if code else None) or herr or "Gateway unreachable"
            ps5_node = poll_ps5(PS5_URL)
            mode = "partial" if (gw_ok or m5_node.get("ok") or ps5_node.get("ok")) else "offline"
            notice_msg = (
                f"Desktop gateway telemetry unavailable ({err_msg}). Showing live M5 Pro and PS5 status while retrying."
                if mode == "partial"
                else "Cannot reach gateway or M5 Pro right now. Retrying automatically."
            )
            snap = {
                "ts": now,
                "telemetry_mode": mode,
                "notice": notice_msg,
                "gateway": {
                    "ok": gw_ok,
                    "monitor_endpoint": False,
                    "tier_4090": tier_4090,
                    "note": err_msg,
                },
                "nodes": {
                    "rtx4090": {
                        "ok": False,
                        "tier": tier_4090,
                        "error": err_msg,
                    },
                    "m5pro": m5_node,
                    "rtx3080": {
                        "ok": False,
                        "error": err_msg,
                    },
                    "ps5": ps5_node,
                },
                "inflight": [
                    {
                        "id": r.get("id", "m5"),
                        "client": "splash",
                        "model": "qwen4-m5-pro",
                        "machine": "m5",
                        "stream": False,
                        "state": r.get("phase", "active"),
                        "started_at": now - float(r.get("age_s") or 0.0),
                        "elapsed_s": float(r.get("age_s") or 0.0),
                        "session_id": "",
                        "prompt_preview": f"Prompt {r.get('prompt_tokens', 0):,} tok · Generated {r.get('generated_tokens', 0):,} tok",
                    }
                    for r in (m5_node.get("active_requests") or [])
                ],
                "recent": [],
            }

        if now - self._last_sample_ts >= 10.0:
            self.store.record_sample(snap)
            self._last_sample_ts = now

        with self._lock:
            self._state = snap
        if self.alerts is not None:
            try:
                self.alerts.evaluate(snap)
            except Exception as exc:
                print(f"[alerts] evaluate error: {exc}", file=sys.stderr, flush=True)
        self._broadcast(self.get_snapshot("24h"))

    def run_forever(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.poll_once()
            except Exception as exc:
                print(f"[monitor] poll error: {exc}", file=sys.stderr, flush=True)
            dt = time.monotonic() - t0
            self._stop.wait(max(0.25, POLL_INTERVAL_S - dt))

    def stop(self) -> None:
        self._stop.set()


def make_handler(
    hub: MonitorHub, store: UsageStore, push: PushManager, alerts: AlertEngine
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json_body(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return {}
            if length <= 0 or length > 65536:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8", errors="replace"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _serve_static(self, rel_path: str) -> None:
            clean = rel_path.lstrip("/") or "index.html"
            target = (STATIC_DIR / clean).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            if target.suffix == ".webmanifest":
                ctype = "application/manifest+json; charset=utf-8"
            else:
                ctype, _ = mimetypes.guess_type(str(target))
                if not ctype:
                    ctype = "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                    ctype = f"{ctype}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if target.name == "sw.js":
                self.send_header("Service-Worker-Allowed", "/")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/health":
                self._send_json({"status": "ok", "ts": time.time()})
                return

            if path == "/api/state":
                win = (qs.get("window") or ["24h"])[0]
                if win not in WINDOW_SECONDS:
                    win = "24h"
                self._send_json(hub.get_snapshot(win))
                return

            if path == "/api/history":
                win = (qs.get("window") or ["1h"])[0]
                if win not in WINDOW_SECONDS:
                    win = "1h"
                self._send_json({"window": win, "points": store.get_history(win)})
                return

            if path == "/api/push/config":
                self._send_json(
                    {
                        "enabled": push.enabled,
                        "publicKey": push.public_key,
                        "subscribers": store.count_subscriptions(),
                        "activeAlerts": alerts.active_alerts(),
                        "recentAlerts": store.get_recent_alerts(8),
                    }
                )
                return

            if path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                q = hub.subscribe()
                try:
                    initial = json.dumps(hub.get_snapshot("24h"), separators=(",", ":"))
                    self.wfile.write(f"data: {initial}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.unsubscribe(q)
                return

            if path == "/":
                self._serve_static("index.html")
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path

            if path == "/api/push/subscribe":
                if not push.enabled:
                    self._send_json({"ok": False, "error": "Push notifications are not enabled on server"}, status=503)
                    return
                body = self._read_json_body()
                sub = body.get("subscription") if isinstance(body.get("subscription"), dict) else body
                endpoint = str(sub.get("endpoint") or "").strip()
                keys = sub.get("keys") if isinstance(sub.get("keys"), dict) else {}
                p256dh = str(keys.get("p256dh") or "").strip()
                auth = str(keys.get("auth") or "").strip()
                if not endpoint.startswith("https://") or not p256dh or not auth:
                    self._send_json({"ok": False, "error": "Invalid push subscription payload"}, status=400)
                    return
                ua = str(self.headers.get("User-Agent") or "")
                count = store.upsert_subscription(endpoint, p256dh, auth, ua)
                self._send_json({"ok": True, "subscribers": count})
                return

            if path == "/api/push/unsubscribe":
                body = self._read_json_body()
                endpoint = str(body.get("endpoint") or "").strip()
                if not endpoint:
                    self._send_json({"ok": False, "error": "Missing endpoint"}, status=400)
                    return
                count = store.delete_subscription(endpoint)
                self._send_json({"ok": True, "subscribers": count})
                return

            if path == "/api/push/test":
                if not push.enabled:
                    self._send_json({"ok": False, "error": "Push notifications are not enabled on server"}, status=503)
                    return
                body = self._read_json_body()
                endpoint = str(body.get("endpoint") or "").strip() or None
                res = push.send_to_all(
                    "Home LLM Alerts Active",
                    "Push notifications are working on this device.",
                    tag="llm-test",
                    severity="test",
                    only_endpoint=endpoint,
                )
                store.record_alert_event("test", "test", "Test alert sent", f"Delivered to {res['sent']} device(s)")
                self._send_json(res, status=200 if res["ok"] else 502)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    store = UsageStore(DATA_DIR / "usage.db")
    push = PushManager(DATA_DIR, store)
    alerts = AlertEngine(store, push)
    hub = MonitorHub(store, alerts=alerts)
    poller = threading.Thread(target=hub.run_forever, name="poller", daemon=True)
    poller.start()

    server = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(hub, store, push, alerts))
    server.daemon_threads = True

    def handle_sig(signum: int, _frame: Any) -> None:
        hub.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    print(
        f"[llm-monitor] listening on 0.0.0.0:{PORT} (gateway={GATEWAY_URL}, push={'on' if push.enabled else 'off'})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        hub.stop()
        server.server_close()


if __name__ == "__main__":
    main()
