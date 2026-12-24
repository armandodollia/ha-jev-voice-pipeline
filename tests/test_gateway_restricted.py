"""What the gateway allows from addresses in config.json's restricted_clients: models and chats, with a key."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import gateway
except ImportError as e:
    gateway, SKIP = None, f"gateway not importable: {e}"
else:
    SKIP = ""
    gateway.LOG = Path(tempfile.gettempdir()) / "gvs5h_test_gateway_restricted.log"

KEY = {"Authorization": "Bearer good"}
PATHS = [("GET", "/health"), ("GET", "/"), ("GET", "/v1/models"), ("GET", "/monitor/state"), ("GET", "/v1/gvs5h/catalog"),
         ("POST", "/v1/gvs5h/lease"), ("DELETE", "/v1/gvs5h/lease/x"), ("POST", "/v1/decision"), ("POST", "/v1/audio/speech"),
         ("GET", "/v1/audio/voices"), ("POST", "/v1/embeddings")]


async def reached(request):
    body = await request.json() if request.path == "/v1/chat/completions" else None
    return web.json_response({"client": request.get("client"), "body": body})


def chat(part):
    return {"model": "home", "messages": [{"role": "user", "content": [{"type": "text", "text": "see https://example.com"}, part]}]}


@unittest.skipIf(gateway is None, SKIP)
class Restricted(unittest.IsolatedAsyncioTestCase):
    async def start(self, restricted, chat_handler=reached, models_handler=reached):
        for name, new in (("RESTRICTED_ADDRESSES", frozenset({"127.0.0.1"} if restricted else {"192.0.2.9"})),
                          ("load_keys", lambda: {"good": "agents"})):
            patcher = mock.patch.object(gateway, name, new)
            patcher.start()
            self.addCleanup(patcher.stop)
        app = web.Application(middlewares=[gateway.auth])
        app["live_catalog"] = gateway._BASE_CATALOG
        app.router.add_post("/v1/chat/completions", chat_handler)
        app.router.add_get("/v1/models", models_handler)
        app.router.add_route("*", "/{tail:.*}", reached)
        client = TestClient(TestServer(app))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def status(self, client, method, path, **kw):
        async with client.request(method, path, **kw) as r:
            return r.status

    async def test_everything_needs_a_key(self):
        client = await self.start(restricted=True)
        for method, path in PATHS + [("POST", "/v1/chat/completions")]:
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                self.assertEqual(await self.status(client, method, path, headers=headers), 401, (method, path))

    async def test_a_key_only_opens_models_and_chats(self):
        client = await self.start(restricted=True)
        for method, path in PATHS:
            want = 200 if (method, path) == ("GET", "/v1/models") else 403
            self.assertEqual(await self.status(client, method, path, headers=KEY), want, (method, path))
        for path in ("/v1/models/", "/v1/models/../../monitor/state", "/%2Fmonitor/state", "/v1/chat/completions/x"):
            self.assertEqual(await self.status(client, "GET", path, headers=KEY), 403, path)

    async def test_a_chat_reaches_the_handler_with_its_body(self):
        client = await self.start(restricted=True)
        body = chat({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}})
        async with client.post("/v1/chat/completions", json=body, headers=KEY) as r:
            self.assertEqual((r.status, await r.json()), (200, {"client": "agents", "body": body}))
        self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", data=b"{", headers=KEY), 400)

    async def test_no_chat_makes_an_engine_open_a_file_or_an_address(self):
        client = await self.start(restricted=True)
        picture = "http://192.168.1.1/x.png"
        for part in ({"type": "image_url", "image_url": {"url": picture}}, {"type": "image_url", "image_url": picture},
                     {"type": "image_url", "image_url": {"url": "data:text/plain;base64,aGk="}},
                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "path": "/etc/passwd"}},
                     {"type": "video_url", "video_url": {"url": "file:///etc/passwd"}}, {"type": "image", "image": "/etc/passwd"},
                     {"type": "input_audio", "input_audio": {"data": "x"}}, {"type": "text", "text": "hi", "image_url": {"url": picture}},
                     {"type": "text", "text": {"url": picture}}, picture, None):
            self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", json=chat(part), headers=KEY), 400, part)
        plain = {"model": "home", "messages": [{"role": "user", "content": "hi"}]}
        for body in ({**plain, "images": ["\\\\192.0.2.60\\media"]}, {**plain, "mm_processor_kwargs": {}}, {"model": "home"}, [], "hi",
                     {**plain, "messages": [{**plain["messages"][0], "images": ["/etc/passwd"]}]}, {**plain, "messages": ["hi"]},
                     {**plain, "messages": [{"role": "user", "content": {"type": "image_url", "image_url": {"url": picture}}}]}):
            self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", json=body, headers=KEY), 400, body)

    async def test_a_coding_agents_chat_passes(self):
        client = await self.start(restricted=True)
        call = {"id": "1", "type": "function", "function": {"name": "sh", "arguments": "{\"url\": \"http://example.com\"}"}}
        body = {"model": "home", "stream": True, "stream_options": {"include_usage": True}, "tools": [], "tool_choice": "auto",
                "max_tokens": 5, "reasoning_effort": "high", "reasoning_budget_tokens": 9, "temperature": 0,
                "messages": [{"role": "system", "content": "s"}, {"role": "assistant", "content": None, "reasoning_content": "r", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": "1", "content": [{"type": "text", "text": "file:///x"}]}]}
        self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", json=body, headers=KEY), 200)

    async def test_an_empty_template_setting_is_filled_in(self):
        for given in ({}, {"chat_template_kwargs": None}, {"chat_template_kwargs": {"x": 1}}):
            body = dict(given)
            gateway.prepare_basalt(body, {"effort": "high"})
            self.assertEqual(body["chat_template_kwargs"], {**(given.get("chat_template_kwargs") or {}), "enable_thinking": True, "reasoning_effort": "high"})

    async def test_no_chat_uses_the_solvers_headers(self):
        client = await self.start(restricted=True)
        for name in ("X-GVS5H-Run-Id", "x-gvs5h-no-substitute"):
            self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", json=chat({"type": "text", "text": "hi"}),
                                               headers={**KEY, name: "1"}), 403, name)

    async def test_no_chat_asks_the_decision_model(self):
        client = await self.start(restricted=True, chat_handler=gateway.chat)
        for model in ("jev-decision", "home/jev-decision"):
            body = {"model": model, "messages": [{"role": "user", "content": "{}"}]}
            self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", json=body, headers=KEY), 403, model)

    async def test_only_others_see_the_decision_model(self):
        for restricted in (True, False):
            client = await self.start(restricted, models_handler=gateway.list_models)
            async with client.get("/v1/models", headers=KEY) as r:
                ids = {m["id"] for m in (await r.json())["data"]}
            self.assertEqual("jev-decision" in ids, not restricted)
            self.assertIn("gvs5h-daily", ids)

    async def test_other_addresses_keep_what_they_had(self):
        client = await self.start(restricted=False)
        for path in ("/health", "/", "/v1/audio/speech"):
            self.assertEqual(await self.status(client, "GET", path), 200, path)
        self.assertEqual(await self.status(client, "GET", "/monitor/state"), 401)
        self.assertEqual(await self.status(client, "GET", "/monitor/state", headers=KEY), 200)
        remote = chat({"type": "image_url", "image_url": {"url": "https://example.com/x.png"}})
        self.assertEqual(await self.status(client, "POST", "/v1/chat/completions", json=remote, headers=KEY), 200)


if __name__ == "__main__":
    unittest.main()
