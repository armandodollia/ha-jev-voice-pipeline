"""The loop guard inside the gateway: every route uses it, solver runs do not, and normal replies stay the same."""
import asyncio
import json
from pathlib import Path
import random
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError as e:  # needs aiohttp, which only the control plane venv has
    gateway, SKIP = None, f"not importable: {e}"
else:
    import gateway
    SKIP = ""

THOUGHT = "Wait, the rule applies after expansion, so I should filter the set first and then index into it. "
CIRCLES = ("Wait, maybe the rule says silent. ", "But the task says to answer. ", "Hmm, so which one wins? ", "Let me reconsider the rule. ")
TOOL_CALL = {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
MESSAGES = [{"role": "user", "content": "hi"}]


async def _idle(_app):
    await asyncio.Event().wait()


@unittest.skipIf(gateway is None, SKIP)
class LoopGuardInGateway(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen, self.loops, self.left, self.reply = [], 0, 0, {"content": "fine", "reasoning_content": "hm"}
        self.hang, self.fails, self.no_stream, self.code = False, False, False, 500
        self.crashes = self.circles = 0
        engine = web.Application()
        engine.router.add_get("/v1/models", lambda _: web.json_response({"data": []}))
        engine.router.add_post("/v1/decision", self.decide)
        engine.router.add_post("/{path:.*}", self.engine)
        server = TestServer(engine, handler_cancellation=True)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        url = str(server.make_url("")).rstrip("/")
        self.coordinator = mock.Mock(acquire=mock.AsyncMock(return_value="r"), release=mock.AsyncMock())
        self.up = mock.AsyncMock(return_value=True)
        for name, value in {"load_keys": lambda: {"k": "desktop"}, "log": mock.Mock(), "desktop_status_loop": _idle, "ha_payload_loop": _idle,
                            "added_machines": None, "STRATA": url, "DECISION": url, "STRATA_3080": url, "M5_SPLASH": url,
                            "SplashM5Coordinator": lambda: self.coordinator, "Strata3080Coordinator": lambda: self.coordinator,
                            "_build_gateway_models": lambda cat, build=gateway._build_gateway_models: {
                                k: {**m, "backend_key_file": None} for k, m in build(cat).items()},
                            "basalt_up": self.up, "schedule_rewarm": mock.Mock(), "HOLD_POLL_SEC": 0.01,
                            "alt_basalt_active": mock.AsyncMock(return_value=False), "m5_splash_up": mock.AsyncMock(return_value=False),
                            "strata_3080_up": mock.AsyncMock(return_value=False)}.items():
            p = mock.patch.object(gateway, name, value)
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(gateway.web, "run_app") as run:
            gateway.main()
        self.app = run.call_args.args[0]
        self.c = TestClient(TestServer(self.app, handler_cancellation=True), headers={"Authorization": "Bearer k"})
        await self.c.start_server()
        self.addAsyncCleanup(self.c.close)

    async def decide(self, request):
        self.asked.append(await request.json())
        status, answer = self.verdict
        return web.json_response(answer, status=status) if answer is not None else web.Response(text="oops")

    async def engine(self, request):
        """Loops for the first `loops` requests, then gives `reply`, streamed or not, like the real engines do."""
        body = await request.json()
        self.seen.append(body)
        looping = len(self.seen) <= self.loops
        if self.no_stream and body.get("stream"):
            return web.json_response({"error": "unsupported stream_options"}, status=500)
        if self.fails:
            error = json.dumps({"error": {"message": "out of memory", "type": "server_error"}})       # Basalt gives no code
            return web.Response(text=f"data: {error}\n\n", content_type="text/event-stream") if body.get("stream") else web.Response(text=error, status=self.code)
        head = {"id": "x", "created": 5, "model": body["model"]}
        tail = {"usage": {"prompt_tokens": 3, "completion_tokens": 7, "total_tokens": 10}, "timings": {"predicted_per_second": 50.0}}
        finish = "tool_calls" if self.reply.get("tool_calls") else "stop"
        crash = len(self.seen) <= self.crashes
        if crash and not body.get("stream"):
            request.transport.abort()                 # it dies while it works on the reply, so nothing was sent yet
        if not body.get("stream"):
            message = {"role": "assistant", "content": None, **self.reply} if not looping else {"role": "assistant", "content": "", "reasoning_content": THOUGHT * 90}
            return web.json_response({**head, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": finish}], **tail})
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await out.prepare(request)

        async def event(delta, end=None, **more):
            await out.write(b"data: " + json.dumps({**head, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": delta, "finish_reason": end}], **more}).encode() + b"\n\n")
        try:
            await event({"role": "assistant", "content": ""})
            if crash:
                request.transport.abort()
                return out
            if self.hang and not looping:
                await asyncio.sleep(30)
            if looping:
                for _ in range(90):
                    await event({"reasoning_content": THOUGHT})
                    await asyncio.sleep(0.001)
            else:
                for i in range(1200 if len(self.seen) <= self.circles else 0):
                    await event({"reasoning_content": random.Random(i).choice(CIRCLES)})
                    await asyncio.sleep(0.0005)
                for key, value in self.reply.items():
                    await event({key: [{"index": i, **v} for i, v in enumerate(value)] if key == "tool_calls" else value})
            await event({}, finish, timings=tail["timings"])
            if (body.get("stream_options") or {}).get("include_usage"):
                await out.write(b"data: " + json.dumps({**head, "choices": [], "usage": tail["usage"]}).encode() + b"\n\n")
            await out.write(b"data: [DONE]\n\n")
        except (asyncio.CancelledError, ConnectionResetError):
            self.left += 1
            raise
        return out

    async def ask(self, model, headers=None, **body):
        return await self.c.post("/v1/chat/completions", headers=headers or {}, json={"model": model, "messages": MESSAGES, **body})

    MODELS = {"4090": gateway.QWEN4_MODEL, "4090 alt": gateway.DEEPSEEK_V41_MODEL, "3080": gateway.QWEN4_3080_MODEL, "m5": gateway.QWEN4_M5_MODEL} if gateway else {}

    async def test_normal_replies_are_the_same_as_without_the_guard(self):
        for reply in ({"content": "fine", "reasoning_content": "hm"}, {"content": "héllo ✓"}, {"reasoning_content": "hm", "tool_calls": [TOOL_CALL, TOOL_CALL]},
                      {"reasoning_content": "hm"}, {}):
            for model in self.MODELS.values():
                for body in ({}, {"stream": True}, {"stream": True, "stream_options": {"include_usage": True}}, {"tools": []}):
                    self.reply = reply
                    got = []
                    for on in (True, False):
                        with mock.patch.object(gateway, "LOOP_GUARD", on):
                            r = await self.ask(model, **body)
                            data = await r.read()
                            headers = {k: v for k, v in r.headers.items() if k not in ("Date", "Content-Length")}
                            recent = {k: v for k, v in self.app["recent"][0].items() if k not in ("id", "ts", "started_at", "finished_at", "duration_s", "ttft_s")}
                            got.append((r.status, headers, data if body.get("stream") else json.loads(data), recent))
                    with self.subTest(model=model, body=body, reply=reply):
                        self.assertEqual(got[0], got[1])

    async def test_a_plain_request_with_tools_reaches_the_engine_unchanged(self):
        """Basalt leaves an unfinished call out of a plain reply, but not out of a stream. OpenCode's and other agents'
        tools must not run with half of their arguments."""
        for model in (gateway.QWEN4_MODEL, gateway.QWEN4_3080_MODEL, gateway.QWEN4_M5_MODEL):
            self.seen.clear()
            r = await self.ask(model, tools=[{"type": "function", "function": {"name": "f"}}])
            self.assertEqual((r.status, [bool(b.get("stream")) for b in self.seen]), (200, [False]), (model, await r.text()))

    async def test_streamed_requests_reach_the_engine_unchanged(self):
        for on in (True, False):
            with mock.patch.object(gateway, "LOOP_GUARD", on):
                await (await self.ask(gateway.QWEN4_MODEL, stream=True, temperature=0.1)).read()
        self.assertEqual(self.seen[0], self.seen[1])

    async def test_every_route_recovers_from_a_loop(self):
        for model in (*self.MODELS.values(), gateway.MISTRAL5_3080_MODEL):
            for stream in (False, True):
                with self.subTest(model=model, stream=stream):
                    self.seen.clear()
                    self.loops = 1
                    self.coordinator.acquire.reset_mock()
                    r = await self.ask(model, stream=stream)
                    text = await r.text()
                    self.assertEqual((r.status, len(self.seen)), (200, 2))
                    if stream:
                        self.assertIn('"fine"', text)
                        self.assertEqual(text.count("[DONE]"), 1)
                    else:
                        self.assertEqual(json.loads(text)["choices"][0]["message"]["content"], "fine")
                    self.assertLessEqual(self.coordinator.acquire.await_count, 1)
                    first, second = self.seen
                    self.assertGreaterEqual(second["temperature"], 0.9)
                    penalties = gateway._BASE_CATALOG.supports_penalties(model)
                    self.assertEqual(second.get("presence_penalty"), 0.5 if penalties else None)
                    same = lambda b: {k: v for k, v in b.items() if k not in ("temperature", "presence_penalty")}
                    self.assertEqual(same(first), same(second))
        self.assertFalse(self.app.get("active_reservations"))

    async def test_solver_runs_and_unusual_requests_are_left_alone(self):
        self.loops = 99
        for headers, body in (({"X-GVS5H-Run-Id": "r1"}, {}), ({"X-GVS5H-Loop-Guard": "client"}, {}), ({}, {"n": 2}), ({}, {"logprobs": True})):
            for stream in (False, True):
                self.seen.clear()
                text = await (await self.ask(gateway.QWEN4_MODEL, headers, stream=stream, **body)).text()
                self.assertEqual((len(self.seen), bool(self.seen[0].get("stream")), text.count(THOUGHT)), (1, stream, 90))

    async def test_an_engine_that_crashes_is_handled_as_without_the_guard(self):
        for model in self.MODELS.values():
            for crashes in (1, 2):
                got = []
                for on in (True, False):
                    self.crashes = crashes
                    self.seen.clear()
                    self.app["gw_breaker"] = {}
                    self.coordinator.release.reset_mock()
                    with mock.patch.object(gateway, "LOOP_GUARD", on):
                        r = await self.ask(model)
                        text = await r.text()
                    got.append((r.status, "fine" in text, len(self.seen), {k: len(v) for k, v in self.app["gw_breaker"].items()},
                                [c.kwargs.get("invalidate") for c in self.coordinator.release.await_args_list]))
                with self.subTest(model=model, crashes=crashes):
                    self.assertEqual(got[0], got[1])
                    self.assertEqual(got[0][:3], (200, True, 2) if crashes == 1 else (502, False, 2))

    async def test_an_engine_that_fails_after_its_reply_started_counts_as_failed(self):
        self.fails = True
        r = await self.ask(gateway.QWEN4_3080_MODEL)
        self.assertEqual((r.status, json.loads(await r.text())["error"]["message"]), (500, "out of memory"))
        self.assertEqual(len(self.app["gw_breaker"][gateway.QWEN4_3080_MODEL]), 1)

    async def test_an_engine_that_cannot_stream_works_as_before(self):
        self.no_stream = True
        for model in self.MODELS.values():
            self.app["gw_breaker"] = {}
            r = await self.ask(model)
            self.assertEqual((r.status, (await r.json())["choices"][0]["message"]["content"], self.app["gw_breaker"]), (200, "fine", {}))

    async def test_an_engine_that_is_down_counts_as_failed_once(self):
        self.no_stream = self.fails = True
        for on in (True, False):
            self.app["gw_breaker"] = {}
            with mock.patch.object(gateway, "LOOP_GUARD", on):
                self.assertEqual((await self.ask(gateway.QWEN4_3080_MODEL)).status, 500)
            self.assertEqual(len(self.app["gw_breaker"][gateway.QWEN4_3080_MODEL]), 1)

    async def test_a_refusal_does_not_clear_the_failures_before_it(self):
        self.fails, self.code = True, 400
        for on in (True, False):
            self.app["gw_breaker"] = {gateway.QWEN4_3080_MODEL: [time.monotonic()]}
            with mock.patch.object(gateway, "LOOP_GUARD", on):
                self.assertEqual((await self.ask(gateway.QWEN4_3080_MODEL)).status, 400)
            self.assertEqual(len(self.app["gw_breaker"][gateway.QWEN4_3080_MODEL]), 1)

    async def test_a_request_that_waited_for_the_4090_is_guarded_too(self):
        for stream in (False, True):
            self.up.side_effect = [False, False, True, True]
            self.seen.clear()
            self.loops = 1
            text = await (await self.ask(gateway.QWEN4_MODEL, stream=stream)).text()
            self.assertEqual(len(self.seen), 2)
            self.assertIn('"fine"', text)
            if not stream:
                self.assertEqual(json.loads(text)["choices"][0]["message"]["content"], "fine")

    async def test_a_client_that_leaves_during_the_second_try_stops_the_engine(self):
        self.loops, self.hang = 1, True
        r = await self.ask(gateway.QWEN4_MODEL, stream=True)
        async with asyncio.timeout(5):
            while len(self.seen) < 2 and await r.content.readany():
                pass
        self.assertEqual(len(self.seen), 2)
        before = self.left
        r.close()
        for _ in range(100):
            if self.left > before:
                break
            await asyncio.sleep(0.02)
        self.assertGreater(self.left, before)
        for _ in range(100):
            if not self.app["inflight"]:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(self.app["inflight"], {})

    async def test_circling_thoughts_are_shown_to_the_decision_model(self):
        fields = {"new_info": {"value": False, "probability": 0.97}, "state": {"value": "going in circles", "probability": 0.95}}
        for case, on, status, answer, tries in (
                ("yes", True, 200, {"results": [{"fields": fields}]}, 2), ("fails", True, 500, {"results": [{"fields": fields}]}, 1),
                ("not json", True, 200, None, 1), ("off", False, 200, {"results": [{"fields": fields}]}, 1)):
            for stream in (False, True):
                self.seen.clear()
                self.asked = []
                self.circles, self.verdict = 1, (status, answer)
                with mock.patch.multiple(gateway, LOOP_JUDGE=on, schedule_rewarm=mock.Mock()):
                    r = await self.ask(gateway.QWEN4_3080_MODEL, stream=stream)
                    text = await r.text()
                    warmed = gateway.schedule_rewarm.call_count
                with self.subTest(case, stream=stream):
                    self.assertEqual((r.status, len(self.seen), "fine" in text), (200, tries, True))
                    self.assertEqual(bool(self.asked), case != "off")
                    self.assertEqual(warmed, len(self.asked))

    async def test_it_starts_as_it_is_deployed(self):
        with mock.patch.object(gateway.web, "run_app") as run:
            gateway.main()
        options = run.call_args.kwargs
        self.assertEqual((options["host"], options["port"], options["handler_cancellation"]), ("0.0.0.0", 8090, True))
        self.assertEqual({name for name in ("desktop_status_task", "payload_task") if name in self.app}, {"desktop_status_task", "payload_task"})
        routes = {(r.method, r.resource.canonical) for r in self.app.router.routes()}
        self.assertLessEqual({("POST", "/v1/chat/completions"), ("*", "/v1/audio/{tail}"), ("POST", "/v1/decision")}, routes)
        self.assertNotIn(("POST", "/v1/embeddings"), routes, "only there with the package")

    def test_the_decision_model_is_only_asked_when_the_config_says_so(self):
        """Its question makes a voice command that comes at the same time wait."""
        self.assertFalse(gateway.LOOP_JUDGE)
        example = json.loads((Path(gateway.__file__).parents[1] / "control-plane/gateway.example.json").read_text())
        self.assertFalse(example.get("loop_judge") or example["small_models"])

    async def test_each_loop_is_logged(self):
        self.loops = 2
        r = await self.ask(gateway.QWEN4_MODEL)
        self.assertEqual((await r.json())["choices"][0]["finish_reason"], "length")
        lines = [c.args[0] for c in gateway.log.call_args_list if "loop" in c.args[0]]
        self.assertEqual(len(lines), 2)
        self.assertIn(gateway.QWEN4_MODEL, lines[0])


if __name__ == "__main__":
    unittest.main()
