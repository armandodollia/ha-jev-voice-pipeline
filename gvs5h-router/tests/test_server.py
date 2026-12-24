import asyncio
import itertools
import json
import os
import tempfile
import unittest
from unittest import mock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gvs5h_router import cli, config, discovery, engines
from gvs5h_router.config import ConfigError
from gvs5h_router.server import REGISTRY, agent_app

from . import fakes
from .fakes import router_app

KEY = "cluster-key"


class Home:
    """Gives a test its own settings folder, so it never reads or writes the real one."""

    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        env = mock.patch.dict(os.environ, {"GVS5H_ROUTER_HOME": d.name})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GVS5H_ROUTER_KEY", None)


class Base(Home, unittest.IsolatedAsyncioTestCase):
    async def fake(self, f, port=None):
        await f.start(port)
        self.addAsyncCleanup(f.server.close)
        return f

    async def client(self, app, key=KEY):
        c = TestClient(TestServer(app, handler_cancellation=True), headers={"Authorization": f"Bearer {key}"} if key else {})
        await c.start_server()
        self.addAsyncCleanup(c.close)
        return c

    async def router(self, *local, nodes=None, models=None):
        cfg = {"name": "me", "local": {"ports": [f.port for f in local] or [9]}, "nodes": nodes or {}, "models": models or {}}
        return await self.client(router_app(cfg, KEY, interval=3600))

    async def agent(self, *fs, key=KEY):
        return await self.client(agent_app({"local": {"ports": [f.port for f in fs] or [9]}}, key, interval=3600))

    @staticmethod
    async def chat(c, model="auto", **kw):
        return await c.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": "hi"}], **kw})


class RouterTest(Base):
    async def test_finds_models_and_routes_by_name(self):
        a, b = await self.fake(fakes.llamacpp()), await self.fake(fakes.ollama({"gemma:27b": {"params": "27B"}}, {"gemma:27b": 8192}))
        c = await self.router(a, b)
        ids = {m["id"] for m in (await (await c.get("/v1/models")).json())["data"]}
        self.assertLessEqual({"Tiny-1.7B-Q4_0@me", "gemma:27b@me"}, ids)
        self.assertNotIn("/home/", json.dumps(sorted(ids)))
        for asked, port, sent in (("auto", b.port, "gemma:27b"), ("auto-fast", a.port, "/home/someone/models/Tiny-1.7B-Q4_0.gguf"),
                                  ("tiny-1.7b-q4_0@me", a.port, "/home/someone/models/Tiny-1.7B-Q4_0.gguf"),
                                  ("home/gemma:27b", b.port, "gemma:27b")):
            r = await self.chat(c, asked)
            self.assertEqual((await r.json())["choices"][0]["message"]["content"], f"hello from {port}", asked)
            self.assertEqual((a if port == a.port else b).seen[-1]["model"], sent)

    async def test_agent_needs_a_key_and_its_health_reveals_nothing(self):
        c = await self.client(agent_app({"local": {"ports": [9]}}, KEY, 3600), key="")
        self.assertEqual((await c.get("/agent/v1/inventory")).status, 401)
        self.assertEqual(set(await (await c.get("/health")).json()), {"status", "service", "protocol"})
        with self.assertRaises(ConfigError):
            agent_app({}, "")

    async def test_streaming(self):
        c = await self.router(await self.fake(fakes.llamacpp()))
        r = await self.chat(c, stream=True)
        self.assertIn("text/event-stream", r.headers["Content-Type"])
        self.assertTrue((await r.text()).endswith("data: [DONE]\n\n"))

    async def test_failover_before_the_reply_starts_but_not_for_a_full_id(self):
        bad, good = await self.fake(fakes.llamacpp("Big-70B.gguf", params=70 * 10**9)), await self.fake(fakes.llamacpp())
        bad.chat_status = 503
        c = await self.router(bad, good)
        r = await self.chat(c)
        self.assertEqual((r.status, r.headers["X-GVS5H-Served-Model"]), (200, "Tiny-1.7B-Q4_0@me"))
        self.assertEqual((await self.chat(c, "Big-70B@me")).status, 503)
        await bad.server.close()
        r = await self.chat(c, "Big-70B@me")
        self.assertEqual(r.status, 502)
        self.assertIn("not reachable", (await r.json())["error"]["message"])

    async def test_a_machine_that_was_removed_meanwhile_is_not_asked(self):
        bad, good = await self.fake(fakes.llamacpp("Big-70B.gguf", params=70 * 10**9)), await self.fake(fakes.llamacpp())
        c = await self.router(nodes={"a": {"host": "127.0.0.1", "agent_port": 9, "ports": [bad.port]},
                                     "b": {"host": "127.0.0.1", "agent_port": 9, "ports": [good.port]}})
        reg = c.server.app[REGISTRY]

        async def fails(_request):
            reg.configure({**reg.cfg, "nodes": {"a": reg.cfg["nodes"]["a"]}})
            return web.json_response({"error": "no"}, status=503)
        bad.infer = fails
        r = await self.chat(c)
        self.assertEqual((r.status, good.seen), (503, []))

    async def test_the_next_choice_is_made_when_it_is_needed(self):
        """A machine that was free at first may be busy by then, and loading another model there would push out the one in use."""
        first = await self.fake(fakes.llamacpp("Big-70B.gguf", params=70 * 10**9))
        other = await self.fake(fakes.ollama({"cold:30b": {"params": "30B"}, "warm:8b": {"params": "8B"}}, {"warm:8b": 8192}))
        c = await self.router(first, other)
        reg = c.server.app[REGISTRY]
        for in_use, then in ((0, "cold:30b"), (1, "warm:8b")):
            async def fails(_request):
                reg.endpoints["warm:8b@me"].state.inflight = in_use
                return web.json_response({"error": "no"}, status=503)
            first.infer = fails
            for ep in reg.endpoints.values():
                ep.state.cool_until = 0
            r = await self.chat(c)
            self.assertEqual((r.status, other.seen[-1]["model"]), (200, then))

    async def test_one_odd_machine_does_not_hide_the_others(self):
        good = await self.fake(fakes.llamacpp())
        odd = await self.fake(fakes.Fake({"/health": {"service": "gvs5h-agent"}, "/agent/v1/inventory": {
            "protocol": 1, "node": ["x"], "engines": [{"id": "not-a-port", "models": [{"backend_id": "m"}]}]}}))
        nodes = {"odd": {"host": "127.0.0.1", "agent_port": odd.port, "ports": [9]}, "good": {"host": "127.0.0.1", "agent_port": 9, "ports": [good.port]}}
        reg = (await self.router(nodes=nodes)).server.app[REGISTRY]
        self.assertIn("Tiny-1.7B-Q4_0@good", reg.endpoints)

    async def test_dying_mid_stream_ends_with_an_error_event(self):
        f = await self.fake(fakes.llamacpp())
        f.die_mid_stream = True
        r = await self.chat(await self.router(f), stream=True)
        self.assertIn("stopped mid-reply", await r.text())

    async def test_same_model_on_two_machines_shares_the_load(self):
        a, b = await self.fake(fakes.llamacpp()), await self.fake(fakes.llamacpp())
        agent = await self.agent(b)
        c = await self.router(a, nodes={"pc": {"host": "127.0.0.1", "agent_port": agent.port, "ports": [9]}})
        reg = c.server.app[REGISTRY]
        reg.endpoints["Tiny-1.7B-Q4_0@me"].state.inflight = 1
        self.assertEqual((await self.chat(c, "Tiny-1.7B-Q4_0")).headers["X-GVS5H-Served-Node"], "pc")

    async def test_max_tokens_is_cut_to_the_room_left(self):
        f = await self.fake(fakes.llamacpp(n_ctx=4096))
        await self.chat(await self.router(f), max_tokens=32768)
        self.assertLess(f.seen[0]["max_tokens"], 4096)

    async def test_a_reply_without_a_limit_is_not_cut_by_the_engine(self):
        for fake, limited in ((fakes.openai_like(None, "m-8B-4bit", header="BaseHTTP/0.6 Python/3.12.4"), True),
                              (fakes.llamacpp(), False)):
            f = await self.fake(fake)
            await self.chat(await self.router(f))
            self.assertEqual(f.seen[0].get("max_tokens", 0) > 100_000, limited)

    async def test_bad_requests(self):
        c = await self.router(await self.fake(fakes.llamacpp()))
        self.assertEqual((await self.chat(c, "nope")).status, 404)
        self.assertEqual((await c.post("/v1/chat/completions", data="{")).status, 400)
        self.assertEqual((await c.post("/v1/chat/completions", json=[1])).status, 400)
        self.assertEqual((await self.chat(await self.router())).status, 503)

    async def test_embeddings_use_an_embedding_model(self):
        f = await self.fake(fakes.ollama({"nomic:latest": {"caps": ["embedding"]}, "a:8b": {}}))
        c = await self.router(f)
        self.assertEqual((await c.post("/v1/embeddings", json={"model": "auto", "input": "x"})).status, 200)
        self.assertEqual(f.seen[0]["model"], "nomic:latest")

    async def test_overrides(self):
        a = await self.fake(fakes.ollama({"a:8b": {}, "b:8b": {}}))
        c = await self.router(a, models={"a:8b": {"tier": 5, "context": 65536, "alias": "coder"}, "b:8b@me": {"hidden": True}})
        reg = c.server.app[REGISTRY]
        self.assertEqual(list(reg.endpoints), ["a:8b@me"])
        self.assertEqual((reg.endpoints["a:8b@me"].context, reg.resolve("coder")[0].tier), (65536, 5))

    async def test_engine_with_its_own_key(self):
        f = await self.fake(fakes.splash(key="engine-secret"))
        with tempfile.NamedTemporaryFile("w", suffix=".key", delete=False) as t:
            t.write("engine-secret\n")
        self.addCleanup(os.unlink, t.name)
        cfg = {"name": "me", "local": {"ports": [9], "engines": [{"url": f.url, "api_key_file": t.name}]}}
        c = await self.client(router_app(cfg, KEY, 3600))
        self.assertEqual((await self.chat(c)).status, 200)

    async def test_client_hanging_up_frees_the_slot(self):
        f = await self.fake(fakes.llamacpp())
        started = asyncio.Event()

        async def slow(request):
            await request.json()
            started.set()
            await asyncio.sleep(30)
        f.infer = slow
        c = await self.router(f)
        task = asyncio.create_task(self.chat(c))
        await asyncio.wait_for(started.wait(), 5)
        ep = next(iter(c.server.app[REGISTRY].endpoints.values()))
        self.assertEqual(ep.inflight, 1)
        task.cancel()
        for _ in range(50):
            if ep.inflight == 0:
                break
            await asyncio.sleep(0.05)
        self.assertEqual((ep.inflight, ep.cooling), (0, False))


class AgentTest(Base):
    async def test_models_of_another_machine_appear_and_answer(self):
        engine = await self.fake(fakes.lmstudio())
        agent = await self.agent(engine)
        c = await self.router(nodes={"Gaming PC": {"host": "127.0.0.1", "agent_port": agent.port, "ports": [engine.port]}})
        reg = c.server.app[REGISTRY]
        self.assertEqual(sorted(reg.endpoints), ["coder-14b@gaming-pc", "text-embedding-small@gaming-pc"])
        self.assertEqual(reg.endpoints["coder-14b@gaming-pc"].slots, 4)
        self.assertIsNotNone(reg.endpoints["coder-14b@gaming-pc"].memory_gb)
        r = await self.chat(c, stream=True)
        self.assertEqual(r.headers["X-GVS5H-Served-Node"], "gaming-pc")
        self.assertIn("[DONE]", await r.text())
        self.assertEqual(engine.seen[0]["model"], "acme/coder-14b")

    async def test_new_and_removed_models_are_picked_up(self):
        engine = await self.fake(fakes.ollama({"a:8b": {}}))
        agent = await self.agent(engine)
        c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": agent.port, "ports": [9]}})
        reg, agent_reg = c.server.app[REGISTRY], agent.server.app[REGISTRY]
        more = fakes.ollama({"b:8b": {}, "c:8b": {}})
        engine.replies = more.replies
        await agent_reg.refresh()
        await reg.refresh()
        self.assertEqual(sorted(reg.endpoints), ["b:8b@pc", "c:8b@pc"])

    async def test_one_lost_poll_keeps_the_machine_two_drop_it(self):
        agent = await self.agent(await self.fake(fakes.ollama({"a:8b": {}})))
        c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": agent.port, "ports": [9]}})
        reg = c.server.app[REGISTRY]
        await agent.close()
        await reg.refresh()
        self.assertEqual(list(reg.endpoints), ["a:8b@pc"])
        await reg.refresh()
        self.assertEqual(list(reg.endpoints), [])

    async def polls(self, settings, *steps):
        """Each step is (what to do before the poll, the models that are listed after it)."""
        c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": 9, **settings}})
        reg = c.server.app[REGISTRY]
        with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
            for i, (change, models) in enumerate(steps):
                change()
                await reg.refresh()
                self.assertEqual(sorted(reg.endpoints), models, i)

    async def test_an_engine_too_busy_to_answer_one_poll_stays_and_comes_back_later(self):
        busy, idle = await self.fake(fakes.ollama({"a:8b": {}})), await self.fake(fakes.ollama({"b:8b": {}}))
        hangs = lambda what: lambda: setattr(busy, "hangs", what)
        both, one = ["a:8b@pc", "b:8b@pc"], ["b:8b@pc"]
        for settings in ({"ports": [busy.port, idle.port]}, {"ports": [9], "engines": [{"url": busy.url}, {"url": idle.url}]}):
            await self.polls(settings, (hangs(fakes.ALL), both), (hangs(fakes.ALL), one), (hangs(fakes.ALL), one), (hangs(()), both),
                             (hangs(fakes.ALL), both), (hangs(()), both))

    async def test_a_machine_with_one_engine_gets_no_more_time_than_others(self):
        busy = await self.fake(fakes.ollama({"a:8b": {}}))
        for settings in ({"ports": [busy.port]}, {"ports": [9], "engines": [{"url": busy.url}]}):
            busy.hangs = ()
            await self.polls(settings, (lambda: setattr(busy, "hangs", fakes.ALL), ["a:8b@pc"]), (lambda: None, []), (lambda: None, []))

    async def test_an_engine_that_is_slow_in_another_way_every_time_is_never_lost(self):
        engine = await self.fake(fakes.llamacpp(n_ctx=2048))
        for settings in ({"ports": [engine.port]}, {"ports": [9], "engines": [{"url": engine.url}]}):
            engine.hangs = ()
            c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": 9, **settings}})
            reg = c.server.app[REGISTRY]
            before = {k: ep.model.context for k, ep in reg.endpoints.items()}
            with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
                for path in ("/health", "/v1/models", "/props", "/v1/models", "/slots", "/health", "/v1/models"):
                    engine.hangs = (path,)
                    await reg.refresh()
                    self.assertEqual({k: ep.model.context for k, ep in reg.endpoints.items()}, before, path)

    async def test_what_an_engine_leaves_out_is_as_it_was(self):
        """Every part of every engine, slow, cut off or with an error, one at a time."""
        ollama = fakes.ollama({"nomic:latest": {"caps": ["embedding"]}, "a:8b": {"caps": ["completion", "tools", "vision"], "parameters": "num_ctx 16384"},
                               "b:8b": {"parameters": "num_ctx 2048"}}, running={"a:8b": 4096})
        for fake in (ollama, fakes.lmstudio(), fakes.basalt(), fakes.strata(), fakes.splash(), fakes.llama_router(),
                     fakes.llamacpp(n_ctx=2048, busy=1, vision=True), fakes.openai_like("vllm", "org/m-7B", extra={"max_model_len": 65536})):
            engine = await self.fake(fake)
            reg = (await self.router(engine)).server.app[REGISTRY]
            seen = lambda: [(e.engine, e.version, e.busy, e.models) for e in reg.nodes["me"].engines]
            before = seen()
            self.assertTrue(before[0][3])
            with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
                own = engine.replies
                for path, how in itertools.product(sorted(set(engine.paths)), ("hangs", "breaks", 500, 503, 429)):
                    if isinstance(how, int):
                        engine.replies = {**own, path: (how, {})}
                    else:
                        setattr(engine, how, (path,))
                    await reg.refresh()
                    self.assertEqual(seen(), before, (path, how))
                    engine.replies, engine.hangs, engine.breaks = own, (), ()
                    await reg.refresh()

    async def test_what_an_engine_says_now_counts_more_than_what_it_said_before(self):
        ollama = lambda n, **running: fakes.ollama({"a:8b": {"parameters": f"num_ctx {n}"}}, running)
        basalt = fakes.basalt()
        basalt.replies["/v1/models"]["data"][0]["status"]["value"] = "unloaded"
        basalt.replies["/health"] = {"status": "ok", "service": "basalt", "model": None, "loaded": False}
        no_status = fakes.basalt()
        no_status.replies["/v1/models"]["data"][0]["status"] = "unloaded"
        no_status.replies["/health"] = basalt.replies["/health"]
        no_slots = fakes.llamacpp(slots=8)
        no_slots.replies["/slots"] = (501, {})
        lmstudio, refused = fakes.lmstudio(), ollama(8192)
        lmstudio.replies["/api/v0/models"] = {"data": [{"id": "acme/coder-14b", "type": "llm", "state": "loaded", "loaded_context_length": 16384}]}
        refused.replies["/api/ps"] = (403, {})
        tools_now = fakes.lmstudio()
        tools_now.replies["/api/v0/models"] = {"data": [{"id": "acme/coder-14b", "type": "llm", "state": "loaded", "capabilities": ["tool_use"]}]}
        no_tools = fakes.lmstudio()
        no_tools.replies["/api/v1/models"]["models"][0]["capabilities"]["trained_for_tool_use"] = False
        kept_props = fakes.llamacpp(slots=8)
        kept_props.replies["/props"] = (403, {})
        refused_health = fakes.basalt()
        refused_health.replies["/v1/models"]["data"][0].pop("status")
        refused_health.replies["/health"] = (403, {})
        refused_slots = fakes.llamacpp(busy=1)
        refused_slots.replies["/slots"] = (403, {})
        for old, new, path, name, want in (
                (fakes.llamacpp(busy=1), refused_slots, "/health", "Tiny-1.7B-Q4_0@me", {"slots": 2, "busy": 0}),
                (fakes.llamacpp(n_ctx=8192), fakes.llamacpp(n_ctx=2048, slots=3), "/props", "Tiny-1.7B-Q4_0@me", {"context": 2048, "slots": 3}),
                (fakes.llamacpp(n_ctx=2048), fakes.llamacpp(n_ctx=8192), "/props", "Tiny-1.7B-Q4_0@me", {"context": 8192, "slots": 2}),
                (fakes.basalt(), basalt, "/slots", "home@me", {"loaded": False}),
                (fakes.basalt(), no_status, "/slots", "home@me", {"loaded": False}),
                (fakes.basalt(), refused_health, "/metrics", "home@me", {"loaded": True, "busy": 1}),
                (fakes.llamacpp(slots=8), kept_props, "/slots", "Tiny-1.7B-Q4_0@me", {"slots": 8}),
                (no_tools, tools_now, "/api/v1/models", "coder-14b@me", {"tools": True}),
                (fakes.llamacpp(slots=8), no_slots, "/props", "Tiny-1.7B-Q4_0@me", {"slots": 8}),
                (fakes.lmstudio(), lmstudio, "/api/v1/models", "coder-14b@me", {"context": 16384, "slots": 4, "tools": True}),
                (ollama(8192), ollama(2048), "/api/ps", "a:8b@me", {"context": 2048, "loaded": False}),
                (ollama(2048), refused, "/health", "a:8b@me", {"context": 8192}),
                (ollama(8192, **{"a:8b": 4096}), ollama(8192), "/api/ps", "a:8b@me", {"context": 4096, "loaded": True}),
                (ollama(8192, **{"a:8b": 4096}), ollama(8192, **{"a:8b": 2048}), "/api/show", "a:8b@me", {"context": 2048, "loaded": True})):
            self.addAsyncCleanup(new.server.close)
            engine = await self.fake(old)
            reg = (await self.router(engine)).server.app[REGISTRY]
            engine.replies, engine.hangs = new.replies, (path,)
            with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
                for _ in range(2):
                    await reg.refresh()
                    ep = reg.endpoints[name]
                    now = {**vars(ep.model), "busy": ep.busy}
                    self.assertEqual({k: now[k] for k in want}, want, (path, name))

    async def test_limits_of_a_model_go_when_it_is_unloaded(self):
        """Also when something else is hidden at that moment."""
        two = {"a:8b": {"parameters": "num_ctx 16384"}, "nomic:latest": {"caps": ["embedding"]}, "b:8b": {}}
        ollama, unloaded = fakes.ollama(two, {"a:8b": 2048, "b:8b": 2048}), fakes.ollama(two)
        unloaded.replies["/api/show:nomic:latest"] = unloaded.replies["/api/show:a:8b"] = (503, {})
        lmstudio, idle = fakes.lmstudio(), fakes.lmstudio()
        idle.replies["/api/v1/models"]["models"][0]["loaded_instances"] = []
        idle.replies["/v1/models"] = (403, {})
        router, rested = fakes.llama_router(), fakes.llama_router()
        for row in rested.replies["/v1/models"]["data"]:
            row.update(status={"value": "unloaded"}, context_length=None)
        rested.replies["/props"] = (403, {})
        unset = fakes.ollama({"a:8b": {"parameters": "num_ctx 0"}})
        unset.replies["/health"] = (503, {})
        for old, new, limits in ((fakes.ollama(two, {"a:8b": 2048}), unset, {"a:8b@me": (None, None)}), (ollama, unloaded, {"a:8b@me": (16384, None), "b:8b@me": (None, None)}), (lmstudio, idle, {"coder-14b@me": (None, None)}),
                                 (router, rested, {"Small-4B-GGUF:Q8@me": (None, None)})):
            self.addAsyncCleanup(new.server.close)
            engine = await self.fake(old)
            reg = (await self.router(engine)).server.app[REGISTRY]
            engine.replies = new.replies
            for _ in range(2):
                await reg.refresh()
                models = {name: reg.endpoints[name].model for name in limits}
                self.assertEqual({name: (m.context, m.slots) for name, m in models.items()}, limits)

    async def test_nothing_is_loaded_on_a_busy_engine_that_hides_what_runs(self):
        engine = await self.fake(fakes.ollama({"fast:1b": {}, "big:14b": {"caps": ["completion", "tools"]}}))
        other = await self.fake(fakes.llamacpp())
        for status in (401, 503):
            engine.replies["/api/ps"] = (status, {})
            c = await self.router(engine, other)
            c.server.app[REGISTRY].endpoints["fast:1b@me"].state.inflight = 1
            other.seen.clear()
            r = await self.chat(c, tools=[{"type": "function", "function": {"name": "f"}}])
            self.assertEqual((r.status, len(other.seen)), (200, 1))

        engine = fakes.basalt()
        engine.replies["/v1/models"]["data"][0].pop("status")
        await self.fake(engine)
        for status in (403, 503):
            engine.replies["/health"] = (status, {})
            agent = await self.agent(engine)
            for cfg in ({"nodes": {"pc": {"host": "127.0.0.1", "agent_port": agent.port, "ports": [9]}}}, {"local": [engine]}):
                await agent.server.app[REGISTRY].refresh()
                c = await self.router(*cfg.get("local", ()), nodes=cfg.get("nodes"), models={"home": {"hidden": True}})
                r = await self.chat(c)
                self.assertEqual((r.status, engine.seen), (503, []), (status, cfg))
                now = engine.replies
                for slots, want in ((429, {}), 503), ((503, {}), 503), ([{"id": 0, "is_processing": False}], 200):
                    engine.replies = {**now, "/slots": slots}
                    await agent.server.app[REGISTRY].refresh()
                    await c.server.app[REGISTRY].refresh()
                    self.assertEqual((await self.chat(c)).status, want, (status, cfg, slots))
                engine.replies = now
                engine.seen.clear()

    async def test_requests_count_until_the_engine_says_that_they_are_done(self):
        """Whatever it says about its models meanwhile: one may be loading for them."""
        engine = await self.fake(fakes.basalt())
        home, batch = (dict(row, status={"value": "unloaded"}) for row in engine.replies["/v1/models"]["data"])
        nothing = {**engine.replies, "/health": {"status": "ok", "service": "basalt", "model": None, "loaded": False}, "/v1/models": {"data": [home, batch]}}
        no_answer = [{"/slots": (status, {})} for status in (429, 503)]
        loaded = {"/v1/models": {"data": [dict(home, status={"value": "loaded"}), batch]}}
        idle = {"/slots": [{"id": 0, "is_processing": False}]}
        engine.replies = nothing
        c = await self.router(engine, models={"home": {"hidden": True}})
        for change, want in [({}, 503), *((slots, 503) for slots in no_answer), *(({**slots, **loaded}, 503) for slots in no_answer), (idle, 200)]:
            engine.replies = {**nothing, **change}
            await c.server.app[REGISTRY].refresh()
            self.assertEqual((await self.chat(c)).status, want, change)

        unlisted = {"/v1/models": (503, {})}
        for first, then, want in ((nothing, idle, 200), (idle, {"/slots": nothing["/slots"]}, 503)):
            for changes in (first, {**then, **unlisted}, no_answer[1]):
                engine.replies = {**nothing, **changes}
                await c.server.app[REGISTRY].refresh()
            self.assertEqual((await self.chat(c)).status, want, "a count is news, also when the list of models is missing")

        for changes in ({}, *[{path: (503, {}) for path in engine.replies}] * 3, no_answer[1]):
            engine.replies = {**nothing, **changes}
            await c.server.app[REGISTRY].refresh()
        self.assertEqual((await self.chat(c)).status, 503, "also after a while in which the engine said nothing at all")

    async def test_a_configured_context_goes_when_it_is_unset(self):
        """Also while the engine hides what runs. A limit it was seen to run with stays."""
        for status, (running, want) in itertools.product((403, 503), (({}, None), ({"a:8b": 2048}, 2048))):
            engine = await self.fake(fakes.ollama({"a:8b": {"parameters": "num_ctx 2048"}}, running))
            reg = (await self.router(engine)).server.app[REGISTRY]
            engine.replies["/api/show:a:8b"]["parameters"] = "num_ctx 0"
            engine.replies["/api/ps"] = (status, {})
            for _ in range(2):
                await reg.refresh()
                self.assertEqual(reg.endpoints["a:8b@me"].model.context, want, (status, running))

    async def test_a_second_request_can_use_the_model_that_the_first_is_loading(self):
        engine = await self.fake(fakes.ollama({"a:8b": {}, "b:1b": {}}))
        for running in ({"models": []}, (401, {}), (503, {})):
            engine.replies["/api/ps"] = running
            c = await self.router(engine)
            c.server.app[REGISTRY].endpoints["a:8b@me"].state.inflight = 1
            engine.seen.clear()
            r = await self.chat(c)
            self.assertEqual((r.status, [body["model"] for body in engine.seen]), (200, ["a:8b"]), running)

    async def test_what_a_slow_engine_does_say_counts(self):
        engine = await self.fake(fakes.ollama({"a:8b": {}, "b:8b": {}}, running={"a:8b": 4096}))
        cloud = fakes.ollama({"big:cloud": {"remote": "https://ollama.com"}}).replies
        reg = (await self.router(engine)).server.app[REGISTRY]
        with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
            engine.hangs, engine.replies["/api/ps"] = ("/api/show",), {"models": []}
            await reg.refresh()
            self.assertEqual({k: ep.model.loaded for k, ep in reg.endpoints.items()}, {"a:8b@me": False, "b:8b@me": False})
            for empty, path in itertools.product(({"models": []}, cloud["/api/tags"]), ("/health", "/api/version")):
                whole, engine.replies = engine.replies, {**engine.replies, "/api/tags": empty}
                engine.hangs = (path,)
                await reg.refresh()
                self.assertEqual(reg.endpoints, {}, (empty, path))
                engine.replies, engine.hangs = whole, ()
                await reg.refresh()
                self.assertEqual(len(reg.endpoints), 2)

    async def test_an_engine_that_says_what_it_is_needs_no_other_answers(self):
        engine = await self.fake(fakes.openai_like("vllm", "org/m-7B"))
        engine.breaks = ("/props", "/status", "/api/version")
        self.assertEqual(len((await self.router(engine)).server.app[REGISTRY].endpoints), 1)

    async def test_an_engine_that_restarts_behind_an_open_port_comes_back_at_once(self):
        engine = await self.fake(fakes.openai_like("vllm", "org/m-7B"))
        cuts = lambda what: lambda: setattr(engine, "breaks", what)
        await self.polls({"ports": [engine.port]}, (cuts(fakes.ALL), ["m-7B@pc"]), (lambda: None, []), (cuts(()), ["m-7B@pc"]))

    async def test_an_engine_that_hides_what_it_is_lists_nothing(self):
        for fake, path in ((fakes.lmstudio(), "/api/v1/models"), (fakes.strata(), "/v1/status"), (fakes.splash(), "/status")):
            engine = await self.fake(fake)
            engine.replies[path] = (403, {})
            node = (await self.router(engine)).server.app[REGISTRY].nodes["me"]
            self.assertEqual([(e.state, e.models) for e in node.engines], [("unclear", [])], path)

    async def test_an_engine_that_hides_its_list_gets_no_made_up_model(self):
        engine = await self.fake(fakes.splash())
        engine.replies["/v1/models"] = (401, {"error": {"message": "bad key"}})
        self.assertEqual((await self.router(engine)).server.app[REGISTRY].endpoints, {})
        engine = await self.fake(fakes.basalt())
        engine.replies["/v1/models"] = (401, {"error": {"message": "bad key"}})
        self.assertEqual([e.state for e in (await self.router(engine)).server.app[REGISTRY].nodes["me"].engines], ["unclear"])

    async def test_a_service_that_wants_a_login_is_left_alone(self):
        other = await self.fake(fakes.Fake({"/v1/models": (401, {"message": "log in first"})}))
        other.unknown_status = 401
        reg = (await self.router(other)).server.app[REGISTRY]
        asked = len(other.paths)
        await reg.refresh()
        self.assertEqual(len(other.paths), asked)

    async def test_a_stalled_engine_is_never_taken_for_a_generic_one(self):
        """Ollama's /v1/models has its cloud models too, and doesn't say so."""
        openai = lambda *names: {"/v1/models": {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "library"} for n in names]}}
        ollama = fakes.ollama({"big:cloud": {"remote": "https://ollama.com"}, "a:8b": {}})
        ollama.replies.update(openai("big:cloud", "a:8b"))
        for fake, paths in ((ollama, ("/api/tags", "/api/version")), (fakes.lmstudio(), ("/api/v1/models",)), (fakes.strata(), ("/v1/status",)), (fakes.splash(), ("/status",))):
            engine = await self.fake(fake)
            c = await self.router(engine)
            reg = c.server.app[REGISTRY]
            seen = lambda: {k: (ep.engine, ep.model.context) for k, ep in reg.endpoints.items()}
            before = seen()
            self.assertTrue(before)
            for path in paths:
                with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
                    without = before if path == "/api/version" else {}      # its other list says enough
                    for hangs, models in (((path,), before), ((path,), without), ((), before)):
                        engine.hangs = hangs
                        await reg.refresh()
                        self.assertEqual(seen(), models, path)
                    engine.hangs = (path,)
                    first_look = (await self.router(engine)).server.app[REGISTRY]
                    self.assertEqual(sorted(first_look.endpoints), sorted(without), path)
                    engine.hangs = ()

    async def test_an_error_or_a_cut_connection_does_not_show_cloud_models_either(self):
        names = "gpt-oss:120b-cloud", "glm:cloud", "own/helper:latest", "a:8b"
        ollama = fakes.ollama({**{n: {"remote": "https://ollama.com"} for n in names[:3]}, "a:8b": {}})
        engine = await self.fake(ollama)
        engine.replies["/v1/models"] = {"object": "list", "data": [{"id": n, "object": "model", "owned_by": n.split("/")[0] if "/" in n else "library"} for n in names]}
        own = dict(engine.replies)
        for paths, status, models in ((("/api/version",), 503, ["a:8b@me"]), (("/api/version",), 429, ["a:8b@me"]), (("/api/version",), 404, ["a:8b@me"]), (("/api/version",), 501, ["a:8b@me"]), (("/api/tags",), 429, []),
                                      (("/api/tags",), 500, []), (("/api/version", "/api/tags"), 502, []), (("/api/version", "/api/tags"), 429, []),
                                      (("/api/version", "/api/tags"), 403, []),
                                      (("/api/version", "/api/tags"), 404, []), (("/api/tags",), 404, [])):
            engine.replies = {**own, **{path: (status, {"error": "no"}) for path in paths}}
            reg = (await self.router(engine)).server.app[REGISTRY]
            self.assertEqual(sorted(reg.endpoints), models, (paths, status))
        engine.replies = {"/v1/models": {"object": "list", "data": [{"id": "own/helper:latest", "object": "model", "owned_by": "own"}]}}
        self.assertEqual((await self.router(engine)).server.app[REGISTRY].endpoints, {})
        engine.replies = own
        for path, models in (("/api/version", ["a:8b@me"]), ("/api/tags", [])):
            engine.breaks = (path,)
            reg = (await self.router(engine)).server.app[REGISTRY]
            self.assertEqual(sorted(reg.endpoints), models, path)

    async def test_an_agent_that_takes_over_a_slow_engine_lists_it_once(self):
        engine = await self.fake(fakes.ollama({"a:8b": {}}))
        engine.hangs = ("/health",)
        with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
            c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": 9, "ports": [engine.port]}})
            engine.hangs = ()
            agent = await self.agent(engine)
            reg = c.server.app[REGISTRY]
            reg.nodes["pc"].config["agent_port"] = agent.port
            await reg.refresh()
        self.assertEqual(list(reg.endpoints), ["a:8b@pc"])

    async def test_a_slow_health_check_hides_nothing(self):
        engine = await self.fake(fakes.llamacpp())
        engine.hangs = ("/health",)
        with mock.patch.object(engines.look, "__defaults__", ("", 0.2)):
            c = await self.router(engine)
        self.assertEqual(len(c.server.app[REGISTRY].endpoints), 1)

    async def test_an_engine_that_was_stopped_does_not_come_back_when_its_port_hangs(self):
        gone, idle = await self.fake(fakes.ollama({"a:8b": {}})), await self.fake(fakes.ollama({"b:8b": {}}))
        opened = discovery.port_open
        refuse = mock.patch.object(discovery, "port_open", lambda host, port, timeout: asyncio.sleep(0, False) if port == gone.port else opened(host, port, timeout))
        self.addCleanup(mock.patch.stopall)

        def hang():
            refuse.stop()
            gone.hangs = fakes.ALL
        await self.polls({"ports": [gone.port, idle.port]}, (refuse.start, ["b:8b@pc"]), (hang, ["b:8b@pc"]))

    async def test_facts_that_make_no_sense_are_left_out(self):
        for said, taken in ((64, 64), (15.5, 15.5), ("32", None), (-1, None), (True, None), (float("nan"), None), ([], None)):
            f = await self.fake(fakes.ollama({"cold:8b": {"params": "8B", "size": 5 * 1024**3}}))
            a = await self.agent(f)
            with mock.patch("gvs5h_router.discovery.local_facts", return_value={"os": "linux", "memory_gb": said}):
                c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": a.port, "ports": [9]}})
                await c.server.app[REGISTRY].refresh()
                self.assertEqual(c.server.app[REGISTRY].endpoints["cold:8b@pc"].memory_gb, taken, said)
                self.assertEqual((await self.chat(c)).status, 200)

    async def test_wrong_key(self):
        agent = await self.agent(await self.fake(fakes.ollama({"a:8b": {}})), key="other")
        c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": agent.port, "ports": [9]}})
        node = c.server.app[REGISTRY].nodes["pc"]
        self.assertIn("different cluster key", node.error)
        self.assertFalse(node.online)

    async def test_an_agent_keeps_two_engines_behind_one_port_apart(self):
        replies = {}
        for path in ("base", "lora"):
            replies |= {f"/{path}/v1/models": {"data": [{"id": "org/tool"}]}, f"/{path}/v1/chat/completions": {"from": path}}
        proxy = await self.fake(fakes.Fake(replies))
        a = await self.client(agent_app({"local": {"ports": [9], "engines": [{"url": f"{proxy.url}/{p}"} for p in ("base", "lora")]}}, KEY, 3600))
        c = await self.router(nodes={"pc": {"host": "127.0.0.1", "agent_port": a.port, "ports": [9]}})
        ids = [m["id"] for m in (await (await c.get("/v1/models")).json())["data"] if "tool" in m["id"]]
        self.assertEqual(len(ids), 2)
        self.assertEqual({(await (await self.chat(c, model)).json())["from"] for model in ids}, {"base", "lora"})

    async def test_agent_is_not_an_open_proxy(self):
        engine = await self.fake(fakes.ollama({"a:8b": {}}))
        agent = await self.agent(engine)
        for path in (f"/engine/{engine.port}/api/delete", "/engine/22/v1/chat/completions",
                     f"/engine/{engine.port}/v1/chat/completions/../../../api/delete"):
            self.assertIn((await agent.post(path, json={"model": "a:8b"})).status, (404, 405), path)
        async with aiohttp.ClientSession() as s, s.get(agent.make_url("/agent/v1/inventory")) as r:
            self.assertEqual(r.status, 401)

    async def test_ports_that_are_not_engines_are_not_probed_again(self):
        other = await self.fake(fakes.Fake({"/": {"hi": 1}}))
        reg = (await self.router(other)).server.app[REGISTRY]
        seen = len(other.paths)
        self.assertGreater(seen, 0)
        await reg.refresh()
        self.assertEqual(len(other.paths), seen)


class SolverFeedTest(Base):
    async def test_presets_and_catalog_come_from_live_models(self):
        a = await self.fake(fakes.llamacpp("Coder-32B.gguf", n_ctx=65536, slots=3, params=32 * 10**9))
        b = await self.fake(fakes.ollama({"small:4b": {"params": "4B", "caps": ["completion", "tools"]}, "off:4b": {}}, {"small:4b": 16384}))
        data = await (await (await self.router(a, b)).get("/v1/gvs5h/presets")).json()
        presets = data["presets"]
        self.assertEqual(presets["solo"]["model"], "Coder-32B@me")
        self.assertEqual(presets["batch"]["pool_models"], ["Coder-32B@me"] * 3 + ["small:4b@me"])
        self.assertEqual(presets["team"]["test_board_pool"], ["small:4b@me"])
        self.assertEqual(data["model_ctx"]["Coder-32B@me"], 65536)
        self.assertEqual(data["catalog"]["models"]["Coder-32B@me"]["node"], "me")
        self.assertIn(data["auto_presets"]["task"], presets)

    async def test_an_engine_that_does_not_say_whether_it_takes_tools_gets_them(self):
        tools = {"yes": ["completion", "tools"], "no": ["completion"]}
        c = await self.router(await self.fake(fakes.ollama({name: {"caps": caps} for name, caps in tools.items()})),
                              await self.fake(fakes.openai_like(None, "plain")))
        models = (await (await c.get("/v1/gvs5h/catalog")).json())["models"]
        self.assertEqual({m["name"].split()[0]: m["supports_tools"] for m in models.values()}, {"yes": True, "no": False, "plain": True})

    async def test_no_models_gives_no_presets(self):
        data = await (await (await self.router()).get("/v1/gvs5h/presets")).json()
        self.assertEqual(data["presets"], {})


class CliTest(Home, unittest.TestCase):
    def setUp(self):
        super().setUp()
        quiet = mock.patch("builtins.print")
        self.print = quiet.start()
        self.addCleanup(quiet.stop)
        ts = mock.patch.object(cli.tailscale, "status", return_value=None)
        self.status = ts.start()
        self.addCleanup(ts.stop)

    def printed(self):
        return "\n".join(str(c.args[0]) if c.args else "" for c in self.print.call_args_list)

    def test_init_creates_a_private_key_once(self):
        config.save({**config.load(), "scan_local": False})
        self.assertEqual(cli.main(["init"]), 0)
        key = config.load_key()
        self.assertGreater(len(key), 30)
        if os.name == "posix":
            self.assertEqual(config.key_path().stat().st_mode & 0o777, 0o600)
        cli.main(["init"])
        self.assertEqual(config.load_key(), key)
        self.assertNotIn(key, self.printed())

    def test_scan_does_not_contact_anything_by_default(self):
        from .test_tailscale import STATUS
        self.status.return_value = STATUS
        with mock.patch.object(cli.discovery, "port_open", side_effect=AssertionError("contacted a machine")):
            self.assertEqual(cli.main(["scan"]), 0)
        self.assertIn("gaming-pc", self.printed())

    def test_never_list_and_other_peoples_machines_are_not_contacted(self):
        from .test_tailscale import STATUS
        self.status.return_value = STATUS
        with mock.patch.object(cli, "_look", side_effect=AssertionError("contacted a machine")):
            self.assertEqual(cli.main(["nodes", "never", "work-laptop"]), 0)
            self.assertEqual(cli.main(["nodes", "add", "100.64.0.7"]), 1)
            self.assertEqual(cli.main(["nodes", "add", "someones-pc"]), 1)

    def test_add_and_remove_by_address(self):
        self.assertEqual(cli.main(["nodes", "add", "127.0.0.1", "--name", "Box", "--agent-port", "9", "--force"]), 0)
        self.assertEqual(config.load()["nodes"], {"box": {"host": "127.0.0.1", "agent_port": 9}})
        self.assertEqual(cli.main(["nodes", "remove", "box"]), 0)
        self.assertEqual(config.load()["nodes"], {})

    def test_broken_config_is_explained(self):
        config.save({})
        config.config_path().write_text("{nope")
        self.assertEqual(cli.main(["models"]), 1)
        self.assertIn("not valid JSON", self.printed())

    def test_settings_of_the_wrong_kind_are_explained(self):
        for bad in ({"scan_local": "no"}, {"name": 5}, {"local": []}, {"ports": ["x"]}, {"ports": [70000]}, {"never": [1]}, {"nodes": {"a": "host"}},
                    {"nodes": {"a": {"host": 5}}}, {"nodes": {"a": {"host": "a", "ports": 80}}}, {"nodes": {"a": {"host": "a", "agent_port": "x"}}},
                    {"nodes": {"a": {"engines": {}}}}, {"nodes": {"a": {"engines": ["http://a"]}}}, {"nodes": {"a": {"engines": [{"url": 5}]}}},
                    {"nodes": {"a": {"engines": [{"url": "a:80"}]}}}, {"nodes": {"a": {"engines": [{"url": "http://a:port"}]}}},
                    {"nodes": {"a": {"engines": [{"url": "http://a", "api_key_file": 5}]}}}, {"nodes": {"a": {"host": "a", "memory_gb": "64"}}},
                    {"local": {"ports": [True]}}, {"models": {"m": "best"}}, {"models": {"m": {"tier": "high"}}}, {"models": {"m": {"context": -1}}},
                    {"models": {"m": {"slots": 1.5}}}, {"models": {"m": {"tools": "yes"}}}, {"models": {"m": {"modalities": "image"}}},
                    {"models": {"m": {"hidden": 1}}}, {"models": {"m": {"alias": {"a": 1}}}}, {"models": {"m": {"drop_params": [5]}}}):
            config.save(bad)
            with self.subTest(bad), self.assertRaises(ConfigError):
                config.load()

    def test_every_setting_that_makes_sense_is_taken(self):
        good = {"scan_local": False, "name": "me", "ports": [8080, "8081"], "never": ["x"], "local": {"ports": [1], "memory_gb": 64},
                "nodes": {"a": {"host": "a", "ports": [1], "agent_port": 5, "memory_gb": 15.5, "note": "mine",
                                "engines": [{"url": "https://a:8443/v1", "api_key_file": "~/k"}, {"url": "http://[::1]:80"}]}, "b": {}},
                "models": {"m": {"tier": 5, "context": 10, "slots": 1, "tools": False, "modalities": ["text"], "hidden": True, "alias": "x",
                                 "drop_params": ["a"]}, "n": {"alias": ["a", "b"], "tier": None, "unknown": 1}}}
        config.save(good)
        self.assertEqual(config.load(), good)

    def test_service_text_for_each_system(self):
        for platform, want in {"darwin": "LaunchAgents", "linux": "systemctl --user", "win32": "Register-ScheduledTask"}.items():
            self.assertIn(want, cli.service_text("agent", "/x/gvs5h-router", platform))

    def test_agent_waits_for_tailscale_to_connect(self):
        with mock.patch.object(cli.tailscale, "find_cli", return_value="tailscale"), mock.patch.object(cli.time, "sleep"):
            self.status.side_effect = [None, {"BackendState": "Starting"},
                                       {"BackendState": "Running", "Self": {"TailscaleIPs": ["100.64.0.1"]}}]
            self.assertEqual(cli._bind(None), ["127.0.0.1", "100.64.0.1"])

    def test_listens_only_on_this_machine_without_tailscale(self):
        with mock.patch.object(cli.tailscale, "find_cli", return_value=None):
            self.assertEqual(cli._bind(None), ["127.0.0.1"])
            with self.assertRaises(ConfigError):
                cli._bind("tailscale")
