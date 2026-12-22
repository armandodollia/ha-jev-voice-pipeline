"""The package inside another app that has its own models, keys and login."""

from unittest import mock

from aiohttp import web

from gvs5h_router import config, in_gateway, pairing, tailscale
from gvs5h_router.server import REGISTRY

from . import fakes
from .test_server import Base
from .test_tailscale import STATUS


class InGatewayTest(Base):
    async def asyncSetUp(self):
        self.engine = await self.fake(fakes.ollama({"gemma:27b": {}, "embed:1b": {"caps": ["embedding"]}}))
        self.friend = await self.fake(fakes.FriendAgent())
        config.save({**config.load(), "nodes": {
            "attic": {"host": "127.0.0.1", "ports": [self.engine.port], "agent_port": 9},
            "dave": {"owner": "friend", "host": "127.0.0.1", "agent_port": self.friend.port,
                     "pairing": pairing.save_key(fakes.FRIEND_KEY)}}})

    async def gateway(self, served=()):
        async def chat(request):
            request["client"] = "desktop"             # the real gateway keeps a label here
            body = await request.json()
            if in_gateway.find(request.app, body["model"]):
                return await in_gateway.serve(request)
            in_gateway.note_own_turn(request, body)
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
        self.assertEqual([(m["id"], m["owned_by"]) for m in in_gateway.rows(app)], [("gemma:27b@attic", "home"), ("big-70b@dave", "friend")])
        for name, machine in (("gemma:27b", "attic"), ("home/gemma:27b@attic", "attic"), ("big-70b@dave", "dave"), ("gone@dave", "dave")):
            self.assertEqual(in_gateway.machine(in_gateway.find(app, name)), machine, name)
        for name in ("auto", "big-70b", "gemma:27b@dave ", "", None, 5):
            found = in_gateway.find(app, name)
            self.assertTrue(found is None or in_gateway.machine(found) == "dave" and "@dave" in name, name)
        self.assertEqual((await self.chat(self.c, "big-70b@dave")).status, 200)

    async def test_a_model_server_the_app_handles_itself_is_left_out(self):
        app = await self.gateway([f"http://127.0.0.1:{self.engine.port}/v1", ""])
        self.assertEqual([m["id"] for m in in_gateway.rows(app)], ["big-70b@dave"])

    async def test_own_turns_are_private_unless_marked(self):
        await self.gateway()
        for headers, status in (({"X-Session-Id": "a"}, 403), ({"X-Session-Id": "b", "X-GVS5H-Share": "friends"}, 200)):
            for model, want in (("home", 200), ("big-70b@dave", status)):
                r = await self.c.post("/v1/chat/completions", headers=headers, json={"model": model, "messages": [{"role": "user", "content": "x"}]})
                self.assertEqual(r.status, want, (headers, model))
        self.assertEqual(len(self.friend.bodies), 1)

    async def test_a_strangers_machine_never_gets_the_cluster_key(self):
        config.ensure_key("cluster-secret")
        config.save({**config.load(), "nodes": {"pc": {"host": "friend-pc"}, "mine": {"host": "gaming-pc"}}})
        with mock.patch.object(tailscale, "status", return_value=STATUS), self.assertLogs("gvs5h_router", "ERROR"):
            self.assertEqual(list(in_gateway._load()["nodes"]), ["mine"])

    async def test_unchanged_machines_keep_their_state_when_settings_change(self):
        app = await self.gateway()
        registry, cfg = app[REGISTRY], in_gateway._load()
        registry.friends["big-70b@dave"].inflight = 1
        cfg["nodes"].pop("attic")
        registry.configure(cfg)
        self.assertEqual([m["id"] for m in in_gateway.rows(app)], ["big-70b@dave"])
        self.assertEqual(registry.friends["big-70b@dave"].inflight, 1)
