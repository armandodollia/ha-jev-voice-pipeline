"""Apply the tested voice-decision profile on the dedicated decision route and expose /stats telemetry."""
import argparse
import collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import statistics
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from normalize import WRAPPER, context
from specialize_payload import PROFILES

DECISION = "/v1/decision"
MODELS = "/v1/models"
STATS = "/stats"
VOICE_FIELDS = {"action", "brightness", "color", "device", "kind", "room", "scope", "step", "temperature"}
MAX_BODY_BYTES = 2_000_000
PRIORITY_FIELDS = ("action", "device", "scope", "kind", "room", "brightness", "step", "color", "temperature")

ACTION_GUIDANCE, SCOPE_GUIDANCE = PROFILES["final-command"]


def is_voice_decision(payload):
    schema = payload.get("schema")
    contexts = payload.get("contexts")
    return (
        isinstance(schema, dict)
        and schema.keys() == VOICE_FIELDS
        and all(isinstance(field, dict) and field.get("type") == "enum" for field in schema.values())
        and isinstance(contexts, list)
        and bool(contexts)
        and all(isinstance(value, str) and value.startswith(WRAPPER) and value.endswith('"')
                for value in contexts)
    )


def apply_profile(payload):
    payload["schema"]["action"]["description"] = ACTION_GUIDANCE
    payload["schema"]["scope"]["description"] = SCOPE_GUIDANCE
    payload["contexts"] = [context(value) for value in payload["contexts"]]


def extract_prompt_preview(payload):
    try:
        if not isinstance(payload, dict):
            return ""
        contexts = payload.get("contexts")
        if isinstance(contexts, list) and contexts:
            return " ".join(str(contexts[0]).split())[:140]
        instr = payload.get("instructions")
        if instr:
            return " ".join(str(instr).split())[:140]
    except Exception:
        pass
    return ""


def summarize_decision_response(raw_bytes):
    """Return (prompt_tokens, completion_tokens, response_preview, error_text)."""
    prompt_tokens = 0
    completion_tokens = 1
    response_preview = ""
    error_text = None
    try:
        obj = json.loads(raw_bytes)
        if not isinstance(obj, dict):
            return prompt_tokens, completion_tokens, response_preview, error_text
        usage = obj.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
            if usage.get("completion_tokens") is not None:
                ct = int(usage.get("completion_tokens") or 0)
                completion_tokens = ct if ct > 0 else 1
        err = obj.get("error")
        if isinstance(err, dict):
            error_text = str(err.get("message") or err)[:200]
        elif err:
            error_text = str(err)[:200]
        results = obj.get("results")
        if isinstance(results, list) and results and isinstance(results[0], dict):
            r0 = results[0]
            dec = r0.get("decision")
            if isinstance(dec, dict):
                vals = dec
            elif isinstance(r0.get("fields"), dict):
                vals = {
                    k: (v.get("value") if isinstance(v, dict) else v)
                    for k, v in r0["fields"].items()
                }
            else:
                vals = {}
            parts = []
            if "action" in vals:
                parts.append(f"action={vals['action']}")
            if vals.get("device") not in (None, "", "none"):
                parts.append(f"device={vals['device']}")
            for k in PRIORITY_FIELDS[2:]:
                v = vals.get(k)
                if v not in (None, "", "none"):
                    if k == "scope" and v == "one_device" and vals.get("device") not in (None, "", "none"):
                        continue
                    parts.append(f"{k}={v}")
            for k, v in vals.items():
                if k not in PRIORITY_FIELDS and v not in (None, "", "none"):
                    parts.append(f"{k}={v}")
            if parts:
                response_preview = " ".join(parts)[:240]
            else:
                response_preview = " ".join(json.dumps(r0, ensure_ascii=False).split())[:240]
    except Exception:
        pass
    return prompt_tokens, completion_tokens, response_preview, error_text


class Backend:
    def __init__(self, origin, model_params, machine_name=None):
        self.origin = origin.rstrip("/")
        self.model_params = model_params
        self.machine_name = machine_name or "worker"
        self._lock = threading.Lock()
        self._seq = 0
        self._requests = 0
        self._latencies_ms = collections.deque(maxlen=100)
        self._recent = collections.deque(maxlen=100)

    def open(self, path, data=None):
        headers = {"Content-Type": "application/json"} if data is not None else {}
        return urlopen(Request(self.origin + path, data=data, headers=headers), timeout=20)

    def decision(self, data):
        payload = json.loads(data)
        if isinstance(payload, dict) and is_voice_decision(payload):
            with self.open(MODELS) as response:
                models = json.load(response)["data"]
            if len(models) == 1 and models[0].get("meta", {}).get("n_params") == self.model_params:
                apply_profile(payload)
                data = json.dumps(payload).encode()
        return self.open(DECISION, data)

    def record_decision(
        self,
        *,
        started_at,
        finished_at,
        duration_s,
        client,
        status_code,
        error,
        prompt_tokens,
        completion_tokens,
        prompt_preview,
        response_preview,
    ):
        ok = 200 <= status_code < 300
        dur_ms = round(max(0.0, duration_s * 1000.0), 1)
        dur_s = round(max(0.0, duration_s), 3)
        with self._lock:
            self._seq += 1
            self._requests += 1
            seq = self._seq
            self._latencies_ms.append(dur_ms)
            entry = {
                "id": f"ha-dec-{seq}-{int(finished_at * 1000)}",
                "ts": round(finished_at, 3),
                "started_at": round(started_at, 3),
                "finished_at": round(finished_at, 3),
                "client": client,
                "model": "jev-decision",
                "target": "decision",
                "machine": self.machine_name,
                "stream": False,
                "status_code": status_code,
                "ok": ok,
                "error": error if not ok else None,
                "duration_s": dur_s,
                "ttft_s": dur_s,
                "prompt_tokens": int(prompt_tokens or 0),
                "completion_tokens": int(completion_tokens or 0) if ok else 0,
                "reasoning_tokens": 0,
                "tok_s": 0.0,
                "session_id": "",
                "prompt_preview": prompt_preview,
                "response_preview": response_preview,
            }
            self._recent.appendleft(entry)

    def stats(self):
        with self._lock:
            lats = list(self._latencies_ms)
            ha_recent = [e for e in self._recent if e.get("client") == "home-assistant"]
            return {
                "machine": self.machine_name,
                "backend": self.origin,
                "requests": self._requests,
                "median_ms": round(statistics.median(lats), 1) if lats else 0.0,
                "last_ms": round(lats[-1], 1) if lats else 0.0,
                "recent": ha_recent,
            }


def handler(backend):
    class DecisionHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == STATS:
                data = json.dumps(backend.stats()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path not in ("/health", MODELS):
                self.send_error(404)
                return
            self.forward(backend.open, self.path)

        def do_POST(self):
            if self.path != DECISION:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError
                data = self.rfile.read(length)
            except ValueError:
                self.send_error(400, "Invalid decision body length")
                return
            self.forward_decision(data)

        def forward_decision(self, raw_req):
            started_at = time.time()
            t0 = time.monotonic()
            client = "gateway" if self.headers.get("X-Gateway-Forwarded", "").strip() == "1" else "home-assistant"
            prompt_preview = ""
            try:
                parsed = json.loads(raw_req)
                prompt_preview = extract_prompt_preview(parsed)
            except Exception:
                pass
            try:
                try:
                    response = backend.decision(raw_req)
                except HTTPError as error:
                    response = error
                with response:
                    data = response.read()
                    content_type = response.headers.get("Content-Type", "application/json")
                    status = response.code
            except (UnicodeDecodeError, json.JSONDecodeError):
                finished_at = time.time()
                backend.record_decision(
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_s=time.monotonic() - t0,
                    client=client,
                    status_code=400,
                    error="Invalid decision JSON",
                    prompt_tokens=0,
                    completion_tokens=0,
                    prompt_preview=prompt_preview,
                    response_preview="",
                )
                self.send_error(400, "Invalid decision JSON")
                return
            except (OSError, KeyError, TypeError) as exc:
                finished_at = time.time()
                backend.record_decision(
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_s=time.monotonic() - t0,
                    client=client,
                    status_code=502,
                    error=f"Decision backend unavailable: {exc}"[:200],
                    prompt_tokens=0,
                    completion_tokens=0,
                    prompt_preview=prompt_preview,
                    response_preview="",
                )
                self.send_error(502, "Decision backend unavailable")
                return

            finished_at = time.time()
            prompt_tokens, completion_tokens, response_preview, err_text = summarize_decision_response(data)
            if status >= 400 and not err_text:
                err_text = f"HTTP {status}"
            backend.record_decision(
                started_at=started_at,
                finished_at=finished_at,
                duration_s=time.monotonic() - t0,
                client=client,
                status_code=status,
                error=err_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_preview=prompt_preview,
                response_preview=response_preview,
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def forward(self, request, arg):
            try:
                try:
                    response = request(arg)
                except HTTPError as error:
                    response = error
                with response:
                    data = response.read()
                    content_type = response.headers.get("Content-Type", "application/json")
                    status = response.code
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send_error(400, "Invalid decision JSON")
                return
            except (OSError, KeyError, TypeError):
                self.send_error(502, "Decision backend unavailable")
                return
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_request(self, code="-", size="-"):
            pass

    return DecisionHandler


def create_server(port, backend, model_params, machine_name=None):
    return ThreadingHTTPServer(("127.0.0.1", port), handler(Backend(backend, model_params, machine_name)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("backend")
    parser.add_argument("model_params", type=int)
    parser.add_argument("machine_name", nargs="?", default=None)
    args = parser.parse_args()
    with create_server(args.port, args.backend, args.model_params, args.machine_name) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
