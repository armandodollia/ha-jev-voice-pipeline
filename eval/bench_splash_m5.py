#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B candidates on Apple Silicon via Splash 1.8.0.

Measures:
  - Engine load time, advertised max_context_tokens, KV/PLE/expert memory plan from /status
  - RSS & macOS swap/memory pressure after load and under 16K context
  - Task 1: Structured JSON Schema (UX Evaluator-style response_format json_schema, effort=low)
  - Task 2: Coding bugfix & logic (effort=low)
  - Task 3: OpenAI tool calling with typed arguments (effort=low)
  - Task 4: Multi-step reasoning & thinking-token discipline (effort=high)
  - Task 5: Long-context (~16K tokens) prefill tok/s + 5-marker needle recall (effort=low)
  - Task 6: Sustained streaming decode tok/s + TTFT (effort=low)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"


def http_json(path: str, payload: dict | None = None, timeout: float = 300.0) -> tuple[int, dict | str]:
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            try:
                return resp.status, json.loads(body)
            except ValueError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        return e.code, body
    except Exception as e:
        return 0, str(e)


def stream_chat(payload: dict, timeout: float = 300.0) -> dict:
    p = dict(payload)
    p["stream"] = True
    p["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(p).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    usage = None
    finish_reason = None
    chunks = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                cc = delta.get("content") or ""
                tcs = delta.get("tool_calls") or []
                if (rc or cc or tcs) and ttft is None:
                    ttft = time.perf_counter() - t0
                if rc:
                    reasoning_parts.append(rc)
                    chunks += 1
                if cc:
                    content_parts.append(cc)
                    chunks += 1
                for tc in tcs:
                    idx = tc.get("index", 0)
                    slot = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                    chunks += 1
    except Exception as e:
        return {"error": str(e), "elapsed_s": round(time.perf_counter() - t0, 3)}

    elapsed = time.perf_counter() - t0
    ttft = ttft if ttft is not None else elapsed
    gen_time = max(elapsed - ttft, 1e-6)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    comp_toks = (usage or {}).get("completion_tokens", 0)
    decode_tps = (comp_toks / gen_time) if comp_toks > 1 else 0.0
    prefill_tps = (prompt_toks / ttft) if prompt_toks > 0 and ttft > 0 else 0.0

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "usage": usage,
        "elapsed_s": round(elapsed, 3),
        "ttft_s": round(ttft, 3),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "chunks": chunks,
    }


def memory_snapshot(pid: int | None) -> dict:
    snap: dict = {}
    if pid is not None:
        # Sum RSS of splash server + child engine processes
        try:
            out = subprocess.check_output(["ps", "-axo", "pid,ppid,rss,comm"], text=True)
            rss_kb = 0
            pids = {pid}
            rows = []
            for line in out.splitlines()[1:]:
                parts = line.split(None, 3)
                if len(parts) < 4:
                    continue
                rows.append((int(parts[0]), int(parts[1]), int(parts[2]), parts[3]))
            changed = True
            while changed:
                changed = False
                for p, pp, _, _ in rows:
                    if pp in pids and p not in pids:
                        pids.add(p)
                        changed = True
            for p, _, r, _ in rows:
                if p in pids:
                    rss_kb += r
            snap["splash_rss_gib"] = round(rss_kb / (1024 * 1024), 2)
        except Exception:
            pass
    try:
        swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        snap["swap"] = swap
    except Exception:
        pass
    try:
        mp = subprocess.check_output(["memory_pressure"], text=True, timeout=5)
        for line in mp.splitlines():
            if "free percentage" in line.lower():
                snap["mem_free_pct"] = line.strip()
    except Exception:
        pass
    return snap


def wait_ready(proc: subprocess.Popen, timeout: float = 180.0) -> tuple[bool, float, dict | None]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.perf_counter() - t0, None
        code, body = http_json("/ready", timeout=3.0)
        if code == 200:
            _, st = http_json("/status", timeout=5.0)
            return True, round(time.perf_counter() - t0, 2), st if isinstance(st, dict) else None
        time.sleep(1.0)
    return False, timeout, None


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=5)
    time.sleep(3.0)


def build_long_context_prompt() -> tuple[str, list[str]]:
    markers = [
        ("SECTION_ALPHA", "KESTREL-7421"),
        ("SECTION_BETA", "COBALT-9184"),
        ("SECTION_GAMMA", "ORCHID-3056"),
        ("SECTION_DELTA", "QUARTZ-6619"),
        ("SECTION_EPSILON", "FALCON-8832"),
    ]
    filler_unit = (
        "def process_telemetry_batch(records, window_ms=250, retry_limit=3):\n"
        "    # Normalizes incoming sensor frames, filters stale timestamps, and computes rolling quantiles.\n"
        "    accepted = []\n"
        "    for idx, rec in enumerate(records):\n"
        "        if rec.get('latency_ms', 0) <= window_ms and rec.get('retries', 0) <= retry_limit:\n"
        "            accepted.append((idx, rec['host'], rec['latency_ms'], rec.get('region', 'us-central')))\n"
        "    return sorted(accepted, key=lambda x: x[2])\n\n"
    )
    # ~100 tokens per filler unit -> 150 units ~ 15,500 tokens
    chunks = []
    insert_points = {10: markers[0], 40: markers[1], 75: markers[2], 110: markers[3], 140: markers[4]}
    for i in range(150):
        if i in insert_points:
            sec, code = insert_points[i]
            chunks.append(f"# CONFIG OVERRIDE [{sec}]: AUDIT_TOKEN = '{code}'\n")
        chunks.append(f"# Block {i:03d}\n" + filler_unit)
    doc = "".join(chunks)
    prompt = (
        "Below is a long codebase log containing exactly 5 CONFIG OVERRIDE lines "
        "(SECTION_ALPHA through SECTION_EPSILON). Extract all 5 AUDIT_TOKEN values "
        "and return ONLY a JSON object mapping each section name to its exact token.\n\n"
        + doc
    )
    return prompt, [m[1] for m in markers]


def run_suite(model_id: str, extra_args: list[str], label: str, log_dir: Path) -> dict:
    log_path = log_dir / f"splash_{re.sub(r'[^A-Za-z0-9._-]+', '_', label)}.log"
    cmd = [
        "/opt/homebrew/bin/splash",
        "serve",
        "--model",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--served-model-name",
        "bench-qwen4",
        "--announce-served-name",
        "--max-cache-disk-writes",
        "20G",
        *extra_args,
    ]
    print(f"\n=== [{label}] Starting: {' '.join(cmd)} ===", flush=True)
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    result: dict = {"label": label, "model": model_id, "extra_args": extra_args, "log": str(log_path)}

    try:
        ok, load_s, status = wait_ready(proc, timeout=240.0)
        result["ready"] = ok
        result["load_s"] = load_s
        if not ok:
            result["error"] = "Server failed to become ready"
            return result

        result["status_initial"] = status
        result["mem_after_load"] = memory_snapshot(proc.pid)
        print(f"  Ready in {load_s}s | mem={result['mem_after_load']}", flush=True)

        # Warmup (short, discarded)
        _ = stream_chat({
            "model": "bench-qwen4",
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
            "reasoning_effort": "none",
        })

        tests: dict = {}

        # Task 1: Structured JSON Schema (UX Evaluator probe)
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "ux_element_map",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "primary_action": {"type": "string"},
                        "elements": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "role": {"type": "string", "enum": ["button", "link", "input", "nav"]},
                                    "risk": {"type": "string", "enum": ["safe", "destructive", "auth"]},
                                },
                                "required": ["id", "role", "risk"],
                                "additionalProperties": False,
                            },
                        },
                        "confidence": {"type": "number"},
                    },
                    "required": ["primary_action", "elements", "confidence"],
                    "additionalProperties": False,
                },
            },
        }
        t1 = stream_chat({
            "model": "bench-qwen4",
            "messages": [
                {"role": "system", "content": "You classify web UI elements into structured JSON."},
                {
                    "role": "user",
                    "content": (
                        "Classify these 3 elements from a checkout page:\n"
                        "1. id='btn-pay': <button>Place Order ($49.00)</button>\n"
                        "2. id='lnk-cancel': <a href='/cart'>Return to Cart</a>\n"
                        "3. id='inp-promo': <input placeholder='Promo code'>\n"
                        "Mark btn-pay as destructive (triggers payment), lnk-cancel as safe, inp-promo as safe."
                    ),
                },
            ],
            "response_format": schema,
            "reasoning_effort": "low",
            "max_tokens": 512,
        })
        t1_pass = False
        try:
            obj = json.loads(t1.get("content", ""))
            els = {e["id"]: e for e in obj.get("elements", [])}
            t1_pass = (
                isinstance(obj.get("primary_action"), str)
                and set(els.keys()) == {"btn-pay", "lnk-cancel", "inp-promo"}
                and els["btn-pay"]["role"] == "button"
                and els["btn-pay"]["risk"] == "destructive"
                and els["lnk-cancel"]["role"] == "link"
                and els["inp-promo"]["role"] == "input"
            )
        except Exception:
            t1_pass = False
        t1["pass"] = t1_pass
        tests["json_schema"] = t1
        print(f"  [1 json_schema] pass={t1_pass} decode={t1.get('decode_tps')} tok/s ttft={t1.get('ttft_s')}s finish={t1.get('finish_reason')}", flush=True)

        # Task 2: Coding bugfix (race condition + edge case)
        t2 = stream_chat({
            "model": "bench-qwen4",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Find the bug in this Python TTL cache and write a fixed thread-safe `get_or_set(key, fn)` method "
                        "that avoids holding the global lock while `fn()` runs AND prevents stampedes for the same key:\n"
                        "```python\n"
                        "class TTLCache:\n"
                        "    def __init__(self, ttl=60):\n"
                        "        self.ttl = ttl\n"
                        "        self.data = {}\n"
                        "        self.lock = threading.Lock()\n"
                        "    def get_or_set(self, key, fn):\n"
                        "        with self.lock:\n"
                        "            val, exp = self.data.get(key, (None, 0))\n"
                        "            if time.monotonic() < exp:\n"
                        "                return val\n"
                        "            val = fn()\n"
                        "            self.data[key] = (val, time.monotonic() + self.ttl)\n"
                        "            return val\n"
                        "```\n"
                        "Keep your response concise."
                    ),
                }
            ],
            "reasoning_effort": "low",
            "max_tokens": 900,
        })
        c2 = t2.get("content", "")
        t2_pass = (
            t2.get("finish_reason") == "stop"
            and "def get_or_set" in c2
            and any(k in c2 for k in ("Event", "Lock", "Condition", "Future"))
            and "finally" in c2
        )
        t2["pass"] = t2_pass
        tests["coding"] = t2
        print(f"  [2 coding]      pass={t2_pass} decode={t2.get('decode_tps')} tok/s ttft={t2.get('ttft_s')}s comp={((t2.get('usage') or {}).get('completion_tokens'))}", flush=True)

        # Task 3: OpenAI tool calling
        t3 = stream_chat({
            "model": "bench-qwen4",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Check the p99 latency of service 'gateway-prod' over the last 30 minutes, "
                        "and also read lines 40 to 80 of '/etc/homellm/gateway.py'."
                    ),
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "query_metrics",
                        "description": "Query service latency metrics",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "service": {"type": "string"},
                                "metric": {"type": "string", "enum": ["p50", "p95", "p99"]},
                                "window_minutes": {"type": "integer"},
                            },
                            "required": ["service", "metric", "window_minutes"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_file_lines",
                        "description": "Read a line range from a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "start_line": {"type": "integer"},
                                "end_line": {"type": "integer"},
                            },
                            "required": ["path", "start_line", "end_line"],
                        },
                    },
                },
            ],
            "reasoning_effort": "low",
            "max_tokens": 512,
        })
        t3_pass = False
        try:
            by_name = {tc["name"]: json.loads(tc["arguments"]) for tc in t3.get("tool_calls", [])}
            qm = by_name.get("query_metrics", {})
            rf = by_name.get("read_file_lines", {})
            t3_pass = (
                qm.get("service") == "gateway-prod"
                and qm.get("metric") == "p99"
                and qm.get("window_minutes") == 30
                and rf.get("path") == "/etc/homellm/gateway.py"
                and rf.get("start_line") == 40
                and rf.get("end_line") == 80
            )
        except Exception:
            t3_pass = False
        t3["pass"] = t3_pass
        tests["tool_calls"] = t3
        print(f"  [3 tool_calls]  pass={t3_pass} decode={t3.get('decode_tps')} tok/s n_calls={len(t3.get('tool_calls', []))}", flush=True)

        # Task 4: Reasoning + overthinking check (effort=high)
        # Answer: 3 workers at rates 1/6, 1/8, 1/12. First 2 hours: (1/6 + 1/8)*2 = 7/12 done. Remaining: 5/12.
        # All 3 together: 1/6 + 1/8 + 1/12 = 9/24 = 3/8 per hour. Time for remaining = (5/12)/(3/8) = 10/9 hours = 66m 40s.
        # Total time = 2 + 10/9 = 28/9 hours = 186.67 minutes -> exact fraction 28/9.
        t4 = stream_chat({
            "model": "bench-qwen4",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Worker A completes a job in 6 hours, Worker B in 8 hours, and Worker C in 12 hours. "
                        "A and B work together for 2 hours, then C joins them until the job is finished. "
                        "What is the total time from start to finish in hours as an exact reduced fraction p/q? "
                        "End your answer with `FINAL: p/q`."
                    ),
                }
            ],
            "reasoning_effort": "high",
            "max_tokens": 1536,
        })
        t4_pass = "28/9" in t4.get("content", "") and t4.get("finish_reason") == "stop"
        t4["pass"] = t4_pass
        tests["reasoning_high"] = t4
        print(f"  [4 reasoning]   pass={t4_pass} decode={t4.get('decode_tps')} tok/s comp={((t4.get('usage') or {}).get('completion_tokens'))} finish={t4.get('finish_reason')}", flush=True)

        # Task 5: Long-context (~16K tokens) prefill + 5-marker needle recall
        long_prompt, expected_codes = build_long_context_prompt()
        t5 = stream_chat({
            "model": "bench-qwen4",
            "messages": [{"role": "user", "content": long_prompt}],
            "reasoning_effort": "low",
            "max_tokens": 512,
        })
        c5 = t5.get("content", "")
        hits = sum(1 for code in expected_codes if code in c5)
        t5["hits"] = hits
        t5["pass"] = hits == len(expected_codes)
        tests["long_16k_recall"] = t5
        print(f"  [5 long_16k]    hits={hits}/5 prefill={t5.get('prefill_tps')} tok/s decode={t5.get('decode_tps')} tok/s ttft={t5.get('ttft_s')}s prompt_toks={((t5.get('usage') or {}).get('prompt_tokens'))}", flush=True)

        # Task 6: Sustained decode (~400-500 tokens)
        t6 = stream_chat({
            "model": "bench-qwen4",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a clean, self-contained Python async HTTP rate limiter using a token bucket per client IP "
                        "with sliding cleanup, asyncio.Lock per key, and full type annotations. Output only the code and brief comments."
                    ),
                }
            ],
            "reasoning_effort": "none",
            "max_tokens": 512,
        })
        t6["pass"] = len(t6.get("content", "")) > 400
        tests["sustained_decode"] = t6
        print(f"  [6 decode]      decode={t6.get('decode_tps')} tok/s ttft={t6.get('ttft_s')}s comp={((t6.get('usage') or {}).get('completion_tokens'))}", flush=True)

        result["mem_after_bench"] = memory_snapshot(proc.pid)
        _, st_after = http_json("/status", timeout=5.0)
        result["status_after"] = st_after if isinstance(st_after, dict) else None
        result["tests"] = tests

        # Summary metrics
        decode_rates = [tests[k]["decode_tps"] for k in ("json_schema", "coding", "tool_calls", "reasoning_high", "sustained_decode") if tests[k].get("decode_tps", 0) > 0]
        result["summary"] = {
            "passed": sum(1 for k in ("json_schema", "coding", "tool_calls", "reasoning_high", "long_16k_recall") if tests[k].get("pass")),
            "total": 5,
            "avg_decode_tps": round(sum(decode_rates) / len(decode_rates), 1) if decode_rates else 0.0,
            "sustained_decode_tps": t6.get("decode_tps", 0.0),
            "long_16k_prefill_tps": t5.get("prefill_tps", 0.0),
            "long_16k_decode_tps": t5.get("decode_tps", 0.0),
            "long_16k_hits": hits,
            "rss_load_gib": result["mem_after_load"].get("splash_rss_gib"),
            "rss_bench_gib": result["mem_after_bench"].get("splash_rss_gib"),
            "swap_after": result["mem_after_bench"].get("swap"),
            "mem_free_after": result["mem_after_bench"].get("mem_free_pct"),
        }
        print(f"  SUMMARY [{label}]: {json.dumps(result['summary'])}", flush=True)
        return result
    finally:
        stop_server(proc)
        log_f.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", nargs="+", required=True, help="Pairs of label=model_id|extra_args")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []

    for spec in args.candidates:
        label, rest = spec.split("=", 1)
        if "|" in rest:
            model_id, extra = rest.split("|", 1)
            extra_args = extra.split()
        else:
            model_id, extra_args = rest, []
        res = run_suite(model_id, extra_args, label, out_path.parent)
        results.append(res)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n=== FINAL BENCHMARK TABLE ===")
    print(f"{'Candidate':32s} | {'Pass':5s} | {'Avg Dec':8s} | {'Sust Dec':8s} | {'16K Pref':8s} | {'16K Dec':8s} | {'RSS GiB':7s} | {'Swap'}")
    print("-" * 115)
    for r in results:
        s = r.get("summary") or {}
        print(
            f"{r['label']:32s} | {s.get('passed',0)}/{s.get('total',5):<3} | "
            f"{s.get('avg_decode_tps',0):6.1f}/s | {s.get('sustained_decode_tps',0):6.1f}/s | "
            f"{s.get('long_16k_prefill_tps',0):6.1f}/s | {s.get('long_16k_decode_tps',0):6.1f}/s | "
            f"{str(s.get('rss_bench_gib','?')):7s} | {s.get('swap_after','')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
