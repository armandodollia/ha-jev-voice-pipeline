"""Check the decision profile at the HTTP boundary without loading models."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Thread
import unittest
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from decision_profile import ACTION_GUIDANCE, VOICE_FIELDS, create_server

E4B = 7463013674


class Worker(BaseHTTPRequestHandler):
    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply({"data": [{"meta": {"n_params": self.server.model_params}}]})
        else:
            self.reply({"status": "ok"})

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        self.reply(json.loads(data))

    def log_message(self, *args):
        pass


class DecisionProfileTest(unittest.TestCase):
    def start(self, server):
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def setUp(self):
        self.worker = ThreadingHTTPServer(("127.0.0.1", 0), Worker)
        self.worker.model_params = E4B
        self.profile = self.start(create_server(0, self.start(self.worker), E4B))
        self.payload = {
            "instructions": "Keep the live instructions and aliases.",
            "schema": {field: {"type": "enum", "description": field, "choices": ["one", "none"]}
                       for field in VOICE_FIELDS},
            "contexts": ['The user said: "Turn it on. Wait, scratch that."'],
        }

    def decide(self):
        request = Request(self.profile + "/v1/decision", json.dumps(self.payload).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=2) as response:
            return json.load(response)

    def test_applies_profile_to_e4b_and_keeps_live_choices(self):
        output = self.decide()
        self.assertEqual(output["schema"]["action"]["description"], ACTION_GUIDANCE)
        self.assertEqual(output["schema"]["device"], self.payload["schema"]["device"])
        self.assertEqual(output["instructions"], self.payload["instructions"])
        self.assertEqual(output["contexts"], ['The user said: "I cancel that request."'])

    def test_fallback_model_gets_original_request(self):
        self.worker.model_params = 11907350576
        self.assertEqual(self.decide(), self.payload)

    def test_non_voice_schema_gets_original_request(self):
        del self.payload["schema"]["temperature"]
        self.assertEqual(self.decide(), self.payload)
