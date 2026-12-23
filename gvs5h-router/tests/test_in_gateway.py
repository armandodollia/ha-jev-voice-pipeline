"""The package inside another app that has its own models, keys and login."""

import asyncio
import time
from unittest import mock

from aiohttp import web

from gvs5h_router import config, in_gateway, tailscale
from gvs5h_router.registry import Registry
from gvs5h_router.server import REGISTRY

from . import fakes
from .test_server import Base
from .test_tailscale import STATUS


class InGatewayTest(Base):
    async def asyncSetUp(self):
        self.gemma = await self.fake(fakes.ollama({"gemma:27b": {}, "embed:1b": {"caps": ["embedding"]}}))
        self.qwen = await self.fake(fakes.ollama({"qwen:8b": {}}))
        config.save({**config.load(), "nodes": {
            "attic": {"host": "127.0.0.1", "ports": [self.gemma.port], "agent_port": 9},
            "barn": {"host": "127.0.0.1", "ports": [self.qwen.port], "agent_port": 9}}})

    async def gateway(self, served=()):
        async def chat(request):
            request["client"] = "desktop"             # the real gateway keeps a label here
            if in_gateway.find(request.app, (await request.json())["model"]):
                return await in_gateway.serve(request)
            return web.json_response({"own": True})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        in_gateway.attach(app, served, interval=3600)
        self.c = await self.client(app)
        app[REGISTRY].configure(in_gateway._load())      # do now what the background loop does in its own time
        await app[REGISTRY].refresh()
        return app

    async def test_lists_chat_models_and_finds_them_by_name(self):
        app = await self.gateway()
        self.assertEqual([(m["id"], m["owned_by"]) for m in in_gateway.rows(app)], [("gemma:27b@attic", "home"), ("qwen:8b@barn", "home")])
        for name, machine in (("gemma:27b", "attic"), ("home/gemma:27b@attic", "attic"), ("qwen:8b@barn", "barn")):
            self.assertEqual(in_gateway.find(app, name).node, machine, name)
        for name in ("auto", "gemma:27b@barn", "gone@barn", "", None, 5):
            self.assertIsNone(in_gateway.find(app, name), name)
        self.assertEqual((await self.chat(self.c, "qwen:8b@barn")).status, 200)
        self.assertEqual(await (await self.chat(self.c, "home")).json(), {"own": True})

    async def test_a_model_server_the_app_handles_itself_is_left_out(self):
        app = await self.gateway([f"http://127.0.0.1:{self.gemma.port}/v1", ""])
        self.assertEqual([m["id"] for m in in_gateway.rows(app)], ["qwen:8b@barn"])

    async def test_a_strangers_machine_never_gets_the_cluster_key(self):
        config.ensure_key("cluster-secret")
        config.save({**config.load(), "nodes": {"pc": {"host": "someones-pc"}, "mine": {"host": "gaming-pc"}}})
        with mock.patch.object(tailscale, "status", return_value=STATUS), self.assertLogs("gvs5h_router", "ERROR"):
            self.assertEqual(list(in_gateway._load()["nodes"]), ["mine"])

    async def test_unchanged_machines_keep_their_state_when_settings_change(self):
        app = await self.gateway()
        registry, cfg = app[REGISTRY], in_gateway._load()
        registry.endpoints["qwen:8b@barn"].state.inflight = 1
        cfg["nodes"].pop("attic")
        registry.configure(cfg)
        await registry.refresh()
        self.assertEqual([m["id"] for m in in_gateway.rows(app)], ["qwen:8b@barn"])
        self.assertEqual(registry.endpoints["qwen:8b@barn"].inflight, 1)

    async def test_nothing_that_goes_wrong_ends_the_polling(self):
        app = web.Application()
        problems = [PermissionError("no"), RuntimeError("odd"), config.ConfigError("typo")]
        done, loop = asyncio.Event(), asyncio.get_running_loop()

        def load(_scan_local):
            if problems:
                raise problems.pop(0)
            loop.call_soon_threadsafe(done.set)         # it runs in a thread
            return {"scan_local": False}
        with mock.patch.object(in_gateway, "_load", load), self.assertLogs("gvs5h_router", "ERROR") as logged:
            in_gateway.attach(app, interval=0.01)
            await self.client(app)
            await asyncio.wait_for(done.wait(), 5)
        self.assertEqual(len(logged.output), 3)

    async def test_a_key_that_cannot_be_read_does_not_stop_the_gateway(self):
        with mock.patch.object(config, "load_key", side_effect=PermissionError("no")), self.assertLogs("gvs5h_router", "ERROR"):
            await self.gateway()

    async def test_presets_wait_for_the_first_look_at_the_machines(self):
        app = web.Application()
        in_gateway.attach(app, interval=3600)
        started = time.monotonic()
        with self.assertLogs("gvs5h_router", "INFO"):
            await self.client(app)
            self.assertEqual(app[REGISTRY].endpoints, {})
            await in_gateway.ready(app, 30)          # Windows takes 2 seconds to notice a closed port
        self.assertEqual(len(in_gateway.catalog(app)["models"]), 3)
        self.assertLess(time.monotonic() - started, 20)

    async def test_a_machine_that_does_not_answer_holds_no_other_back(self):
        look_at = Registry._look_at

        async def barn_sleeps(registry, node):
            if node.name == "barn":
                await asyncio.sleep(60)
            return await look_at(registry, node)

        app = web.Application()
        in_gateway.attach(app, interval=3600)
        with mock.patch.object(Registry, "_look_at", barn_sleeps):
            await self.client(app)
            for _ in range(200):
                if in_gateway.rows(app):
                    break
                await asyncio.sleep(0.05)
        self.assertEqual([m["id"] for m in in_gateway.rows(app)], ["gemma:27b@attic"])

    async def test_they_do_not_wait_forever(self):
        app = web.Application()
        in_gateway.attach(app, interval=3600)
        with mock.patch("gvs5h_router.registry.Registry.refresh", side_effect=lambda: asyncio.sleep(60)):
            await self.client(app)
            await asyncio.wait_for(in_gateway.ready(app, 0.05), 1)
