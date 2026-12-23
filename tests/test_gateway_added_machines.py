"""Models on added machines, served through the gateway next to its own models."""
import asyncio
import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "gvs5h-router")]
try:
    import gateway
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from gvs5h_router import config, engines
    from gvs5h_router.server import REGISTRY, agent_app
    sys.path.insert(0, str(REPO / "gvs5h-router" / "tests"))
    import fakes
except ImportError as e:  # needs aiohttp, which only the control plane venv has
    gateway, fakes, SKIP = None, None, f"not importable: {e}"
else:
    SKIP = ""


async def _idle(_app):
    await asyncio.Event().wait()


class GatewayCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        for p in (mock.patch.dict(os.environ, {"GVS5H_ROUTER_HOME": home.name}),
                  mock.patch.object(gateway, "load_keys", return_value={"k": "desktop"}),
                  mock.patch.object(gateway, "desktop_status_loop", _idle),
                  mock.patch.object(gateway, "ha_payload_loop", _idle),
                  mock.patch.object(gateway, "log"),
                  mock.patch.object(gateway, "strata", self.own_model)):
            p.start()
            self.addCleanup(p.stop)
        self.own_turns = 0

    async def own_model(self, _request, _body, _m):
        self.own_turns += 1
        return web.json_response({"choices": [{"message": {"content": "own"}}]})

    async def start(self, f):
        await f.start()
        self.addAsyncCleanup(f.server.close)
        return f

    def save(self, **nodes):
        config.save({**config.load(), "nodes": nodes})

    async def gateway(self, wait_for=0):
        """The app exactly as main() builds it."""
        with mock.patch.object(gateway.web, "run_app") as run:
            gateway.main()
        self.app = run.call_args.args[0]
        c = TestClient(TestServer(self.app), headers={"Authorization": "Bearer k"})
        await c.start_server()
        self.addAsyncCleanup(c.close)
        for _ in range(200):
            reg = self.app.get(REGISTRY)
            if reg is None or len(reg.endpoints) >= wait_for:
                return c
            await asyncio.sleep(0.02)
        self.fail("the added models never showed up")

    @staticmethod
    async def ask(c, model, headers=None, messages=None, **kw):
        return await c.post("/v1/chat/completions", headers=headers or {}, json={
            "model": model, "messages": messages or [{"role": "user", "content": "PRIVATE-TEXT"}], **kw})

    @staticmethod
    async def ids(c):
        return [m["id"] for m in (await (await c.get("/v1/models")).json())["data"]]


@unittest.skipIf(gateway is None, SKIP)
class AddedMachines(GatewayCase):
    async def test_nothing_changes_without_added_machines(self):
        c = await self.gateway()
        with_package = await self.ids(c)
        r = await self.ask(c, "nope@dave")
        self.assertEqual(r.status, 404)
        self.assertIn("unknown model", (await r.json())["error"]["message"])
        with mock.patch.object(gateway, "added_machines", None):
            c = await self.gateway()
            self.assertNotIn(REGISTRY, self.app)
            self.assertEqual(await self.ids(c), with_package)
            self.assertEqual((await self.ask(c, gateway.QWEN4_MODEL)).status, 200)
            self.assertEqual((await self.ask(c, "nope@dave")).status, 404)

    async def test_new_kinds_of_requests_stay_unknown_without_added_machines(self):
        async def answers():
            c, out = await self.gateway(), []
            for path in ("/v1/embeddings", "/v1/completions", "/v1/nothing"):
                for method, body in (("POST", {"json": {"model": "x"}}), ("POST", {"data": "{"}), ("GET", {}), ("PUT", {}), ("HEAD", {}), ("OPTIONS", {})):
                    r = await c.request(method, path, **body)
                    out.append((path, method, r.status, r.headers["Content-Type"], r.headers.get("Allow"), await r.text()))
            return out
        with_package = await answers()
        with mock.patch.object(gateway, "added_machines", None):
            self.assertEqual(await answers(), with_package)

    async def test_own_added_machine(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {"params": "27B"}}, {"gemma:27b": 8192}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        self.assertEqual([i for i in await self.ids(c) if "@" in i], ["gemma:27b@attic"])
        self.assertEqual(list(self.app[REGISTRY].nodes), ["attic"])       # the gateway's own machine is not searched
        for model in ("gemma:27b@attic", "home/gemma:27b@attic", "gemma:27b"):
            r = await self.ask(c, model)
            self.assertEqual((r.status, r.headers["X-GVS5H-Served-Node"]), (200, "attic"), model)
        self.assertEqual(engine.seen[-1]["model"], "gemma:27b")
        entry = self.app["recent"][0]
        self.assertEqual((entry["client"], entry["machine"], entry["ok"]), ("desktop", "attic", True))
        self.assertIn("hello", entry["response_preview"])
        self.assertEqual(self.app["inflight"], {})

    async def test_a_model_server_the_gateway_already_handles_is_not_listed_again(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        with mock.patch.object(gateway, "STRATA", f"http://127.0.0.1:{engine.port}"):
            c = await self.gateway()
        while not self.app[REGISTRY].nodes:       # the settings are read in the background
            await asyncio.sleep(0.02)
        await self.app[REGISTRY].refresh()
        self.assertFalse([i for i in await self.ids(c) if "@" in i])

    async def test_the_gateways_own_routing_and_catalog_leave_added_machines_out(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        for path in ("/v1/gvs5h/catalog", "/v1/gvs5h/presets"):
            self.assertNotIn("attic", await (await c.get(path)).text())
        self.assertEqual((await self.ask(c, "home")).status, 200)
        self.assertEqual((self.own_turns, engine.seen), (1, []))

    async def test_machines_are_added_and_removed_while_running(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        with mock.patch.object(gateway.added_machines.attach, "__defaults__", ((), 0.05, False)):
            c = await self.gateway()
        self.assertNotIn("gemma:27b@attic", await self.ids(c))

        async def until(present):
            for _ in range(200):
                if ("gemma:27b@attic" in await self.ids(c)) == present:
                    return
                await asyncio.sleep(0.02)
            self.fail(f"present={present} never happened")

        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        await until(True)
        config.config_path().write_text("{broken")
        await asyncio.sleep(0.2)
        self.assertIn("gemma:27b@attic", await self.ids(c))
        config.config_path().write_text("{}")
        await until(False)
        self.assertEqual((await self.ask(c, "gemma:27b@attic")).status, 404)

    async def test_a_looping_stream_is_asked_again(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        seen = []

        async def loops_once(request):
            body = await request.json()
            seen.append(body)
            if len(seen) > 1:
                return await fakes.stream(request, {"choices": [{"delta": {"content": "fine"}, "finish_reason": "stop"}]}, "[DONE]")
            return await fakes.stream(request, *({"choices": [{"delta": {"reasoning_content": "over and over again " * 5}}]} for _ in range(60)))
        engine.infer = loops_once
        text = await (await self.ask(c, "gemma:27b@attic", stream=True)).text()
        self.assertEqual((len(seen), text.count('"fine"'), text.count("[DONE]"), seen[1]["temperature"]), (2, 1, 1, 0.9))
        seen.clear()
        await (await self.ask(c, "gemma:27b@attic", {"X-GVS5H-Run-Id": "r"}, stream=True)).text()
        self.assertEqual(len(seen), 1)

    async def test_a_looping_plain_reply_is_asked_again(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        seen = []

        async def loops_once(request):
            seen.append(body := await request.json())
            if not body.get("stream"):
                return web.json_response({"choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}]})
            if len(seen) > 1:
                return await fakes.stream(request, {"choices": [{"delta": {"content": "fine"}, "finish_reason": "stop"}]}, "[DONE]")
            return await fakes.stream(request, *({"choices": [{"delta": {"reasoning_content": "over and over again " * 5}}]} for _ in range(60)))
        engine.infer = loops_once
        r = await self.ask(c, "gemma:27b@attic")
        choice = (await r.json())["choices"][0]
        self.assertEqual((r.status, r.content_type, choice["message"]["content"], choice["finish_reason"], len(seen)),
                         (200, "application/json", "fine", "stop", 2))
        for extra in ({"tools": [{"type": "function", "function": {"name": "f"}}]}, {"n": 2}):
            with self.subTest("left alone", **extra):
                r = await self.ask(c, "gemma:27b@attic", **extra)
                self.assertEqual((await r.json())["choices"][0]["message"]["content"], "plain")

    async def test_an_engine_that_refuses_the_gateways_key_is_not_reported_as_the_clients_key(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)

        async def refuses(request):
            return web.json_response({}, status=400 if (await request.json()).get("stream") else 401)
        engine.infer = refuses
        self.assertEqual((await self.ask(c, "gemma:27b@attic")).status, 502)

    async def test_a_named_model_is_never_replaced_by_one_that_takes_over_its_name(self):
        engine = await self.start(fakes.llamacpp("/models/alice/coder.gguf"))
        other = fakes.llamacpp("/models/bob/coder.gguf")
        self.addAsyncCleanup(other.server.close)
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        asked = []

        async def swaps(request):
            asked.append((await request.json())["model"])
            engine.replies = other.replies
            await self.app[REGISTRY].refresh()
            return web.json_response({}, status=503)
        engine.infer = swaps
        for name in ("coder@attic", "home/coder@attic", "coder"):
            engine.replies = {**fakes.llamacpp("/models/alice/coder.gguf").replies}
            await self.app[REGISTRY].refresh()
            asked.clear()
            self.assertEqual((await self.ask(c, name)).status, 502, name)
            self.assertEqual(asked, ["/models/alice/coder.gguf"], name)

    async def test_a_second_try_never_goes_to_another_model_at_the_same_address(self):
        engine = await self.start(fakes.llamacpp("/models/alice/coder.gguf"))
        others = [fakes.llamacpp(f"/models/bob/{name}.gguf") for name in ("coder", "secret")]
        for other in others:
            self.addAsyncCleanup(other.server.close)
        config.save({**config.load(), "models": {"coder": {"drop_params": ["model"]}, "secret": {"hidden": True}}})
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        asked = []
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(engines.look, "__defaults__", ("", 0.2)).start()

        async def swaps(request):
            asked.append(1)
            engine.replies, engine.hangs = other.replies, slow
            await self.app[REGISTRY].refresh()
            engine.hangs = ()
            if refuses:
                return web.json_response({}, status=503)
            return await fakes.stream(request, *({"choices": [{"delta": {"reasoning_content": "over and over again " * 5}}]} for _ in range(60)))
        engine.infer = swaps
        for other, (refuses, stream), slow in itertools.product(others, ((True, False), (False, False), (False, True)), ((), ("/slots",), ("/health",))):
            engine.replies = fakes.llamacpp("/models/alice/coder.gguf").replies
            await self.app[REGISTRY].refresh()
            asked.clear()
            r = await self.ask(c, "coder@attic", stream=stream)
            self.assertEqual((r.status, len(asked)), (502 if refuses else 200, 1), (refuses, stream, slow))
            self.assertEqual("length" in await r.text(), not refuses)

    async def test_a_plain_reply_that_breaks_off_is_taken_over_by_another_machine(self):
        a, b = [await self.start(fakes.ollama({"gemma:27b": {}})) for _ in range(2)]
        self.save(attic={"host": "127.0.0.1", "ports": [a.port], "agent_port": 9}, barn={"host": "127.0.0.1", "ports": [b.port], "agent_port": 9})
        c = await self.gateway(2)
        broken = []

        async def breaks_off(request):
            broken.append(1)
            await fakes.stream(request, {"choices": [{"delta": {"content": "half an ans"}}]})
            request.transport.abort()
        a.infer = breaks_off
        for _ in range(2):
            r = await self.ask(c, "gemma:27b")
            self.assertEqual((r.status, (await r.json())["choices"][0]["message"]["content"]), (200, f"hello from {b.port}"))
        self.assertTrue(broken, "the first machine was never asked")

    async def test_an_engine_that_crashes_behind_its_agent_is_taken_over_by_another_machine(self):
        first, second = [await self.start(fakes.ollama({"small": {}}, {"small": 8192})) for _ in range(2)]
        agent = TestServer(agent_app({"local": {"ports": [first.port]}}, config.ensure_key(), interval=3600))
        await agent.start_server()
        self.addAsyncCleanup(agent.close)
        self.save(attic={"host": "127.0.0.1", "ports": [9], "agent_port": agent.port},
                  barn={"host": "127.0.0.1", "ports": [second.port], "agent_port": 9})
        first.die_mid_stream = True
        c = await self.gateway(2)
        r = await self.ask(c, "small")
        self.assertEqual((r.status, r.headers["X-GVS5H-Served-Node"], len(first.seen)), (200, "barn", 2))
        self.assertEqual((await self.ask(c, "small@attic")).status, 502, "nothing else has this one")

    async def test_embeddings_go_to_added_machines_only(self):
        engine = await self.start(fakes.ollama({"embed:1b": {"caps": ["embedding"]}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        self.assertEqual((await c.post("/v1/embeddings", json={"model": "embed:1b@attic", "input": "x"})).status, 200)
        self.assertNotIn("stream", engine.seen[-1])
        self.assertEqual((await c.post("/v1/embeddings", json={"model": gateway.QWEN4_MODEL, "input": "x"})).status, 404)



@unittest.skipIf(gateway is None, SKIP)
class OnlyAddedMachines(GatewayCase):
    """`only_added_machines`: the gateway on somebody else's hardware, with no models of its own."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        empty = gateway.ModelCatalog({"models": {}})
        for name, value in {"ONLY_ADDED": True, "_BASE_CATALOG": empty, "MODELS": {}}.items():
            p = mock.patch.object(gateway, name, value)
            p.start()
            self.addCleanup(p.stop)

    def save(self, **nodes):
        config.save({**config.load(), "name": "me", "local": {"ports": self.local or [9]}, "nodes": nodes})

    local = ()

    async def test_auto_and_presets_use_the_machines_found(self):
        small = await self.start(fakes.ollama({"small:4b": {"params": "4B"}}, {"small:4b": 8192}))
        big = await self.start(fakes.ollama({"big:27b": {"params": "27B", "caps": ["completion", "tools"]}}, {"big:27b": 8192}))
        self.local = [small.port]
        self.save(attic={"host": "127.0.0.1", "ports": [big.port], "agent_port": 9})
        c = await self.gateway(2)
        self.assertEqual(sorted(await self.ids(c)), ["auto", "auto-fast", "big:27b@attic", "small:4b@me"])
        for model, node in (("auto", "attic"), ("auto-fast", "me"), ("", "attic"), ("small:4b", "me")):
            r = await self.ask(c, model)
            self.assertEqual((r.status, r.headers.get("X-GVS5H-Served-Node")), (200, node), model)
            self.assertEqual(self.app["recent"][0]["machine"], node)
        presets = await (await c.get("/v1/gvs5h/presets")).json()
        self.assertEqual((presets["auto_presets"]["task"], presets["presets"]["solo"]["model"]), ("solo", "big:27b@attic"))
        self.assertEqual(sorted((await (await c.get("/v1/gvs5h/catalog")).json())["models"]), ["big:27b@attic", "small:4b@me"])
        self.assertEqual(presets["catalog"]["models"].keys(), {"big:27b@attic", "small:4b@me"})

    async def test_an_unknown_model_gets_the_names_there_are(self):
        self.save()
        c = await self.gateway()
        for model in ("auto", "nope"):
            r = await self.ask(c, model)
            self.assertEqual((r.status, (await r.json())["error"]["message"]), (404, f"unknown model '{model}'; no model was found yet"))
        engine = await self.start(fakes.ollama({"small:4b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        r = await self.ask(await self.gateway(1), "nope")
        self.assertEqual((r.status, (await r.json())["error"]["message"]), (404, "unknown model 'nope'; choose one of: small:4b@attic"))

    async def test_an_engine_that_cannot_stream_is_not_given_up_for_that(self):
        engine = await self.start(fakes.ollama({"big:70b": {"params": "70B"}}, {"big:70b": 8192}))
        small = await self.start(fakes.ollama({"small:1b": {"params": "1B"}}, {"small:1b": 8192}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9}, barn={"host": "127.0.0.1", "ports": [small.port], "agent_port": 9})
        c = await self.gateway(2)
        for status in (400, 500, 503):
            async def refuses(request):
                if (await request.json()).get("stream"):
                    return web.json_response({"error": "no streaming"}, status=status)
                return web.json_response({"choices": [{"message": {"content": "big"}, "finish_reason": "stop"}]})
            engine.infer = refuses
            r = await self.ask(c, "auto")
            self.assertEqual((r.status, r.headers["X-GVS5H-Served-Node"]), (200, "attic"), status)
        self.assertEqual(self.app[REGISTRY].endpoints["big:70b@attic"].state.cool_until, 0)

    async def test_route_says_what_auto_would_pick(self):
        small = await self.start(fakes.ollama({"small:4b": {"params": "4B"}}, {"small:4b": 8192}))
        big = await self.start(fakes.ollama({"big:27b": {"params": "27B"}}, {"big:27b": 8192}))
        self.save(attic={"host": "127.0.0.1", "ports": [big.port], "agent_port": 9}, barn={"host": "127.0.0.1", "ports": [small.port], "agent_port": 9})
        c = await self.gateway(2)
        ask = {"messages": [{"role": "user", "content": "hi"}]}
        with mock.patch.object(self.app["session"], "get", side_effect=AssertionError("contacted a default address")), \
                mock.patch.object(self.app["session"], "post", side_effect=AssertionError("contacted a default address")):
            got = await (await c.post("/v1/gvs5h/route", json=ask)).json()
            self.assertEqual((got["model"], got["base_model"], got["profile"], got["node"], got["unavailable"], got["warnings"]),
                             ("big:27b@attic", "big:27b@attic", "big:27b@attic", "attic", False, []))
            self.assertEqual([(x["model"], x["node"]) for x in got["ranked_candidates"]], [("big:27b@attic", "attic"), ("small:4b@barn", "barn")])
            self.assertEqual(got.keys(), {"model", "base_model", "reason", "node", "profile", "effort", "hard_coding", "unavailable", "warnings",
                                          "ranked_candidates"})
            got = await (await c.post("/v1/gvs5h/route", json={"messages": [{"role": "user", "content": "word " * 90000}]})).json()
            self.assertEqual((got["model"], got["unavailable"], got["ranked_candidates"]), ("", True, []))
            self.assertIn("largest context", got["reason"])
            self.assertEqual((await c.post("/v1/gvs5h/route", data="[")).status, 400)
            self.assertEqual((await c.post("/v1/gvs5h/route", json=["x"])).status, 400)

    async def test_the_first_solver_does_not_hear_that_there_are_no_models(self):
        engine = await self.start(fakes.ollama({"gemma:27b": {}}))
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        for path in ("/v1/gvs5h/presets", "/v1/gvs5h/catalog"):
            c = await self.gateway()
            self.assertEqual(len(self.app[REGISTRY].endpoints), 0)
            self.assertIn("gemma:27b@attic", await (await c.get(path)).text())

    async def test_nobody_is_told_where_a_model_file_is(self):
        engine = await self.start(fakes.llamacpp())
        self.save(attic={"host": "127.0.0.1", "ports": [engine.port], "agent_port": 9})
        c = await self.gateway(1)
        self.assertIn("/home/someone/", self.app[REGISTRY].endpoints["Tiny-1.7B-Q4_0@attic"].model.backend_id)
        for path in ("/v1/models", "/v1/gvs5h/presets", "/v1/gvs5h/catalog"):
            text = await (await c.get(path)).text()
            self.assertIn("Tiny-1.7B-Q4_0@attic", text)
            self.assertNotIn("/home/someone", text)

    async def test_nothing_else_is_contacted(self):
        c = await self.gateway()
        with mock.patch.object(self.app["session"], "get", side_effect=AssertionError("contacted a default address")):
            state = await (await c.get("/monitor/state")).json()
        self.assertEqual(state["nodes"], {})
        self.assertFalse([k for k in ("desktop_status_task", "payload_task") if k in self.app])
        self.assertEqual(await self.ids(c), ["auto", "auto-fast"])
        self.assertEqual((await self.ask(c, "auto")).status, 404)



if __name__ == "__main__":
    unittest.main()
