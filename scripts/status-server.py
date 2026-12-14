"""Read-only HTTP status server for the GPU desktop's state/status.json.

Binds 0.0.0.0:8089:
  GET /status -> contents of state/status.json (application/json)
  GET /health -> {"ok": true}

Configure via CLI args (--host, --port, --status-file) or STATUS_FILE env var.
"""
import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_STATUS_FILE = Path(__file__).resolve().parent.parent / "state" / "status.json"
STATUS_FILE = Path(os.environ.get("STATUS_FILE") or DEFAULT_STATUS_FILE)


def read_status_bytes(status_file: Path) -> bytes:
    last_err = None
    for _ in range(5):
        try:
            raw = status_file.read_text(encoding="utf-8-sig")
            parsed = json.loads(raw)
            return json.dumps(parsed).encode("utf-8")
        except Exception as e:
            last_err = e
            time.sleep(0.05)
    raise last_err


def make_handler(status_file: Path):
    class StatusHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, b'{"ok": true}')
                return
            if path == "/status":
                try:
                    body = read_status_bytes(status_file)
                except FileNotFoundError:
                    self._send_json(404, b'{"error": "status.json not found"}')
                    return
                except Exception as e:
                    err = json.dumps({"error": str(e)}).encode("utf-8")
                    self._send_json(503, err)
                    return
                self._send_json(200, body)
                return
            self._send_json(404, b'{"error": "not found"}')

        def log_message(self, format: str, *args) -> None:
            return

    return StatusHandler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--status-file", type=Path, default=STATUS_FILE)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.status_file))
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
