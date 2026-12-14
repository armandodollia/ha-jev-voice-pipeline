"""Loopback decision proxy that normalizes two explicit voice constructions."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import urllib.error
import urllib.request

WRAPPER = 'The user said: "'
CANCEL = re.compile(
    r"[,.!?]\s*(?:(?:wait|actually|no)\b[\s,.!?]*)?"
    r"(?:cancel that(?: request| command)?|scratch that|never mind)[.!?\s]*$",
    re.IGNORECASE,
)
COVER = re.compile(
    r"\bpull (?P<direction>down|up) (?=[\w' -]{0,48}\b(?:shade|blind)s?\b)",
    re.IGNORECASE,
)
COVER_AFTER = re.compile(
    r"\bpull (?P<target>[\w' -]{0,48}\b(?:shade|blind)s?) (?P<direction>down|up)\b",
    re.IGNORECASE,
)
COVER_ACTION = {"down": "close", "up": "open"}


def normalize(text):
    if CANCEL.search(text):
        return "I cancel that request."
    text = COVER.sub(lambda match: COVER_ACTION[match["direction"].casefold()] + " ", text)
    return COVER_AFTER.sub(
        lambda match: f'{COVER_ACTION[match["direction"].casefold()]} {match["target"]}', text
    )


def context(value):
    if value.startswith(WRAPPER) and value.endswith('"'):
        return WRAPPER + normalize(value[len(WRAPPER):-1]) + '"'
    return normalize(value)


def handler(upstream, timeout):
    class DecisionProxy(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/decision":
                self.send_error(404)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 2_000_000:
                    raise ValueError("Invalid decision payload length")
                payload = json.loads(self.rfile.read(length))
                payload["contexts"] = [context(value) for value in payload["contexts"]]
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                self.send_error(400, str(error))
                return
            request = urllib.request.Request(upstream, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = response.status
                    data = response.read()
            except urllib.error.HTTPError as error:
                status = error.code
                data = error.read()
            except OSError:
                self.send_error(502, "Decision model unavailable")
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_request(self, code="-", size="-"):
            pass

    return DecisionProxy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listen_port", type=int)
    parser.add_argument("upstream_port", type=int)
    parser.add_argument("--timeout", type=float, default=20)
    args = parser.parse_args()
    upstream = f"http://127.0.0.1:{args.upstream_port}/v1/decision"
    with ThreadingHTTPServer(("127.0.0.1", args.listen_port), handler(upstream, args.timeout)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
