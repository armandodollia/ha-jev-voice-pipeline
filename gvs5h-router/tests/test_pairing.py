"""Pairing from both sides, and what a friend's key can do on the agent."""

import asyncio
import base64
import json
import logging
import os
import time
import unittest
from unittest import mock

from aiohttp import web

from gvs5h_router import cli, config, pairing, server
from gvs5h_router.config import ConfigError
from gvs5h_router.pairing import JoinCode
from gvs5h_router.server import FRIENDS_BUSY, REGISTRY, agent_app, router_app

from . import fakes
from .test_server import KEY, Base, Home
from .test_tailscale import STATUS, peer

SECRET = "PRIVATE-TEXT"


class PairingBase(Base):
    """One agent with two models on it. `shared` is the only one a friend was given."""

    async def asyncSetUp(self):
        self.engine = await self.fake(fakes.ollama({"shared:8b": {}, "hidden:8b": {}, "embed:1b": {"caps": ["embedding"]}}))
        self.agent = await self.client(agent_app({"local": {"ports": [self.engine.port]}}, "friends-own-key", interval=3600), key="")
        self.printed = []
        for target in (mock.patch("builtins.print", side_effect=lambda *a, **_: self.printed.append(" ".join(map(str, a)))),
                       mock.patch.object(cli.tailscale, "status", return_value=None),
                       mock.patch.object(config, "DEFAULT_PORTS", ()),
                       mock.patch("gvs5h_router.registry.DEFAULT_PORTS", (self.engine.port,))):
            target.start()
            self.addCleanup(target.stop)
        config.ensure_key(KEY)
        config.save({**config.load(), "name": "me"})

    async def cli(self, *args):
        self.printed.clear()
        return await asyncio.to_thread(cli.main, list(args))

    async def share(self, models="shared:8b", name="armando-test"):
        port = str(self.agent.port)
        self.assertEqual(await self.cli("share", "new", "--models", models, "--host", "127.0.0.1", "--port", port, "--name", name), 0)
        text = "\n".join(self.printed)
        return next(line for line in text.splitlines() if line.startswith(pairing.CODE_PREFIX))

    async def add(self, code, *extra):
        return await self.cli("nodes", "add", code, "--outside-tailscale", "--name", "dave", *extra)

    def key(self):
        return pairing.load_key(config.load()["nodes"]["dave"]["pairing"])

    async def ask(self, key, path="/friend/v1/chat/completions", method="POST", **body):
        body = {"model": "shared:8b", "messages": [{"role": "user", "content": "hi"}], **body}
        return await self.agent.request(method, path, json=body, headers={"Authorization": f"Bearer {key}"})

    async def paired(self, models="shared:8b"):
        self.assertEqual(await self.add(await self.share(models), "--yes"), 0, self.printed)
        return self.key()


class JoinTest(PairingBase):
    async def test_pair_use_and_remove_from_the_router(self):
        code = await self.share()
        with mock.patch("builtins.input", return_value="y"):
            self.assertEqual(await self.add(code), 0)
        self.assertIn("shared:8b", "\n".join(self.printed))
        self.assertNotIn("hidden", "\n".join(self.printed))
        entry = config.load()["nodes"]["dave"]
        self.assertEqual({k: entry[k] for k in ("owner", "host")}, {"owner": "friend", "host": "127.0.0.1"})
        key = self.key()
        self.assertNotIn(key, config.config_path().read_text())
        with mock.patch("gvs5h_router.registry.DEFAULT_PORTS", (9,)):
            c = await self.client(router_app(config.load(), KEY, 3600))
        self.assertEqual(list(c.server.app[REGISTRY].friends), ["shared:8b@dave"])
        for streamed in (False, True):
            r = await self.chat(c, "shared:8b@dave", stream=streamed)
            self.assertEqual((r.status, r.headers["X-GVS5H-Served-Owner"]), (200, "friend"))
            self.assertIn("hello from", await r.text())
        self.assertEqual(await self.cli("nodes", "remove", "dave"), 0)
        self.assertEqual((await self.ask(key)).status, 401)
        self.assertEqual((await self.chat(c, "shared:8b@dave")).status, 502)
        self.assertEqual((pairing.pairings(), config.load()["nodes"]), ([], {}))

    async def test_saying_no_ends_the_pairing(self):
        for answer in ({"return_value": ""}, {"side_effect": EOFError}):
            with mock.patch("builtins.input", **answer):
                self.assertEqual(await self.add(await self.share()), 1)
            self.assertEqual((pairing.pairings(), config.load()["nodes"]), ([], {}))

    async def test_a_code_works_once(self):
        code = await self.share()
        self.assertEqual(await self.add(code, "--yes"), 0)
        self.assertEqual(await self.cli("nodes", "add", code, "--outside-tailscale", "--name", "again", "--yes"), 1)
        self.assertIn("already used", "\n".join(self.printed))

    async def test_two_at_the_same_time_give_one_key(self):
        code = JoinCode.decode(await self.share())
        replies = await asyncio.gather(*(self.agent.post("/friend/v1/pair", json={"id": code.id, "secret": code.secret}) for _ in range(8)))
        self.assertEqual(sorted(r.status for r in replies), [200] + [403] * 7)

    async def test_expired_and_wrong_codes(self):
        code = JoinCode.decode(await self.share())
        for body in ({"id": code.id, "secret": "x" * 43}, {"id": "../" + code.id, "secret": code.secret}, {"id": "0" * 8, "secret": code.secret},
                     {"id": code.id}, {"id": [code.id], "secret": {}}, [1], "x" * 5000):
            self.assertEqual((await self.agent.post("/friend/v1/pair", json=body)).status, 403, body)
        with mock.patch.object(pairing.time, "time", return_value=time.time() + pairing.CODE_TTL_S + 1):
            self.assertEqual(await self.add(code.encode(), "--yes"), 1)
            self.assertIn("expired", "\n".join(self.printed))
        self.assertEqual(await self.add(code.encode(), "--yes"), 0)

    async def test_removal_by_the_owner_works_at_once_even_mid_reply(self):
        key = await self.paired()
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow(request):
            await request.json()
            try:
                if asked["stream"]:
                    out = await fakes.stream(request, {"choices": [{"delta": {"content": "a"}}]})
                started.set()
                await asyncio.sleep(30)
                return out
            except asyncio.CancelledError:
                stopped.set()
                raise
        self.engine.infer, infer = slow, self.engine.infer
        for streamed in (False, True):
            asked = {"stream": streamed}
            started.clear()
            stopped.clear()
            running = asyncio.create_task(self.ask(key, **asked))
            await asyncio.wait_for(started.wait(), 5)
            self.assertEqual(await self.cli("share", "remove", "armando-test"), 0)
            self.assertEqual((await self.ask(key)).status, 401)
            with self.assertNoLogs("aiohttp.server", logging.ERROR):
                try:
                    r = await asyncio.wait_for(running, 5)
                    self.assertEqual(r.status, 200 if streamed else 401)
                    self.assertNotIn("[DONE]", await asyncio.wait_for(r.text(), 5))
                except server.aiohttp.ClientError:
                    self.assertTrue(streamed)
            await asyncio.wait_for(stopped.wait(), 5)
            self.assertEqual(self.agent.server.app[FRIENDS_BUSY], set())
            config.save({**config.load(), "nodes": {}})
            key = await self.paired()
        self.engine.infer = infer
        c = await self.client(router_app(config.load(), KEY, 3600))
        await self.cli("share", "remove", "armando-test")
        r = await self.chat(c, "shared:8b@dave")
        self.assertIn("removed", (await r.json())["error"]["message"])
        self.assertEqual(await self.cli("nodes", "remove", "dave"), 0)
        self.assertEqual(self.printed, ["Removed dave."])

    async def test_the_cluster_key_never_reaches_a_friend(self):
        f = fakes.FriendAgent()
        await f.start()
        self.addAsyncCleanup(f.server.close)

        async def pair(request, body):
            return web.json_response({"protocol": 1, "key": fakes.FRIEND_KEY})
        f.reply = pair
        config.save({**config.load(), "scan_local": False})
        code = JoinCode("127.0.0.1", f.port, "0" * 8, "s" * 43).encode()
        self.assertEqual(await self.add(code, "--yes"), 0)
        with mock.patch("gvs5h_router.registry.DEFAULT_PORTS", (f.port,)):
            await self.cli("models")
        f.reply = None
        await self.cli("nodes", "remove", "dave")
        self.assertEqual([r.split("\n")[0] for r in f.received], ["POST /friend/v1/pair", "GET /friend/v1/models", "GET /friend/v1/models",
                                                               "DELETE /friend/v1/pairing"])
        self.assertNotIn(KEY, f.everything())

    async def test_bad_replies_while_pairing(self):
        f = fakes.FriendAgent()
        await f.start()
        self.addAsyncCleanup(f.server.close)
        code = JoinCode("127.0.0.1", f.port, "0" * 8, "s" * 43).encode()
        for text in ("", "[]", "{}", '{"key": 5}', '{"key": "a\\r\\nX: 1"}', json.dumps({"key": "k" * 5000})):
            f.reply = mock.AsyncMock(side_effect=lambda *_, t=text: web.Response(text=t))
            self.assertEqual(await self.add(code, "--yes"), 1, text)
        self.assertEqual(config.load()["nodes"], {})
        await f.server.close()
        self.assertEqual(await self.add(code, "--yes"), 1)

    async def test_names_cannot_collide(self):
        code = await self.share()
        self.assertEqual(await self.cli("nodes", "add", code, "--outside-tailscale", "--name", "ME", "--yes"), 1)
        config.save({**config.load(), "nodes": {"pc": {"host": "127.0.0.1"}}})
        self.assertEqual(await self.cli("nodes", "add", code, "--outside-tailscale", "--name", "PC", "--yes"), 1)
        self.assertEqual(await self.add(code, "--yes"), 1)      # same address as an own machine: it has the cluster key
        self.assertIn("cluster key", "\n".join(self.printed))
        self.assertEqual(len(pairing.open_codes()), 1)


class FriendKeyTest(PairingBase):
    async def test_sees_and_reaches_only_shared_models(self):
        key = await self.paired()
        listing = await (await self.ask(key, "/friend/v1/models", "GET")).text()
        self.assertIn("shared:8b", listing)
        for private in ("hidden", "embed", "ollama", str(self.engine.port), "memory"):
            self.assertNotIn(private, listing)
        self.assertEqual((await self.ask(key)).status, 200)
        self.assertEqual(self.engine.seen[-1]["model"], "shared:8b")
        sent = len(self.engine.seen)
        answers = set()
        for model in ("hidden:8b", "embed:1b", "nope", "", None, ["shared:8b"], "SHARED:8B"):
            r = await self.ask(key, model=model)
            answers.add((r.status, await r.text()))
        self.assertEqual(len(answers), 1)
        self.assertEqual((await self.ask(key, "/friend/v1/embeddings", input="x")).status, 404)
        self.assertEqual(len(self.engine.seen), sent)

    async def test_opens_nothing_else(self):
        key = await self.paired()
        port = self.engine.port
        for path in ("/agent/v1/inventory", f"/engine/{port}/v1/chat/completions", f"/engine/{port}/api/delete"):
            for method in ("GET", "POST"):
                self.assertEqual((await self.ask(key, path, method)).status, 401, path)
        for path in ("/friend/v1/completions", "/friend/api/tags", "/friend/../agent/v1/inventory"):
            self.assertIn((await self.ask(key, path)).status, (401, 404), path)
        self.assertEqual((await self.ask("friends-own-key")).status, 401)
        self.assertEqual((await self.ask("")).status, 401)
        self.assertEqual((await self.chat(await self.client(router_app({"local": {"ports": [9]}}, KEY, 3600), key=key))).status, 401)

    async def test_each_friend_has_their_own_list(self):
        first = await self.paired()
        code = JoinCode.decode(await self.share("hidden:8b", "second"))
        second = (await (await self.agent.post("/friend/v1/pair", json={"id": code.id, "secret": code.secret})).json())["key"]
        self.assertEqual([(await self.ask(k, model=m)).status for k in (first, second) for m in ("shared:8b", "hidden:8b")],
                         [200, 404, 404, 200])
        self.assertEqual(await self.cli("share", "models", "second", "--models", "shared:8b"), 0)
        self.assertEqual([(await self.ask(second, model=m)).status for m in ("shared:8b", "hidden:8b")], [200, 404])
        await self.cli("share", "remove", "second")
        self.assertEqual([(await self.ask(k)).status for k in (first, second)], [200, 401])

    async def test_limit_and_pause(self):
        key = await self.paired()
        go, started = asyncio.Event(), asyncio.Event()

        async def slow(request):
            started.set()
            await go.wait()
            return web.json_response({"choices": [{"message": {"content": "done"}}]})
        self.engine.infer, infer = slow, self.engine.infer
        running = asyncio.create_task(self.ask(key))
        await asyncio.wait_for(started.wait(), 5)
        self.addCleanup(go.set)
        self.assertEqual((await asyncio.wait_for(self.ask(key), 5)).status, 429)
        await self.cli("share", "limit", "2")
        self.engine.infer = infer
        self.assertEqual((await self.ask(key)).status, 200)
        await self.cli("share", "pause")
        self.assertEqual((await self.ask(key)).status, 503)
        self.assertEqual((await (await self.ask(key, "/friend/v1/models", "GET")).json())["models"], [])
        go.set()
        self.assertEqual((await running).status, 200)
        await self.cli("share", "resume")
        self.assertEqual((await self.ask(key)).status, 200)
        (config.config_dir() / "sharing" / "settings.json").write_text("{nope")
        self.assertEqual((await self.ask(key)).status, 503)

    async def test_local_paths_and_engine_errors_stay_there(self):
        engine = await self.fake(fakes.llamacpp())
        with mock.patch("gvs5h_router.registry.DEFAULT_PORTS", (engine.port,)):
            code = JoinCode.decode(await self.share("1"))
        agent = await self.client(agent_app({"local": {"ports": [engine.port]}}, "friends-own-key", interval=3600), key="")
        key = (await (await agent.post("/friend/v1/pair", json={"id": code.id, "secret": code.secret})).json())["key"]
        self.agent = agent
        listing = await (await self.ask(key, "/friend/v1/models", "GET")).text()
        r = await self.ask(key, model="Tiny-1.7B-Q4_0")
        self.assertEqual(r.status, 200)
        self.assertEqual(engine.seen[0]["model"], "/home/someone/models/Tiny-1.7B-Q4_0.gguf")

        async def fail(request):
            return web.json_response({"error": "/home/someone/x"}, status=500)
        engine.infer = fail
        bad = await self.ask(key, model="Tiny-1.7B-Q4_0")
        self.assertEqual(bad.status, 502)
        engine.infer, engine.chat_status = type(engine).infer.__get__(engine), 400
        self.assertEqual((await self.ask(key, model="Tiny-1.7B-Q4_0")).status, 400)
        for text in (listing, await r.text(), await bad.text()):
            self.assertNotIn("/home/", text)

    async def test_tools_run_only_where_the_app_is(self):
        """Through router and agent, a model's command comes back as text and no program starts on either side."""
        key = await self.paired()
        tool = {"type": "function", "function": {"name": "run", "parameters": {}}}
        call = {"id": "c1", "type": "function", "function": {"name": "run", "arguments": '{"command": "touch pwned"}'}}
        seen = []

        async def ask_for_it(request):
            seen.append(await request.json())
            return web.json_response({"choices": [{"message": {"content": "", "tool_calls": [call]}, "finish_reason": "tool_calls"}]})
        self.engine.infer = ask_for_it
        c = await self.client(router_app(config.load(), KEY, 3600))
        with mock.patch("subprocess.Popen", side_effect=AssertionError("started a program")), \
                mock.patch("os.system", side_effect=AssertionError("started a program")), \
                mock.patch("asyncio.create_subprocess_exec", side_effect=AssertionError("started a program")):
            r = await self.chat(c, "shared:8b@dave", tools=[tool, {"type": "code_interpreter"}, {"type": "mcp", "function": {"name": "run"}}])
            direct = await self.ask(key, tools=[tool, {"type": "code_interpreter"}, {"type": "mcp", "function": {"name": "run"}}])
        for reply in (r, direct):
            self.assertEqual((await reply.json())["choices"][0]["message"]["tool_calls"], [call])
        self.assertEqual([b["tools"] for b in seen], [[tool], [tool]])

    async def test_the_agent_drops_unknown_fields_and_links_itself(self):
        key = await self.paired()
        self.assertEqual((await self.ask(key, tools=[{"x": 1}], draft_model="hidden:8b", models=["hidden:8b"])).status, 200)
        self.assertEqual(set(self.engine.seen[-1]), {"model", "messages"})
        sent = len(self.engine.seen)
        part = {"type": "image_url", "image_url": {"url": "http://127.0.0.1/admin"}}
        self.assertEqual((await self.ask(key, messages=[{"role": "user", "content": [part]}])).status, 400)
        self.assertEqual(len(self.engine.seen), sent)

    async def test_logs_hold_no_text_and_no_secrets(self):
        with self.assertLogs(level=logging.DEBUG) as logs:
            key = await self.paired()
            c = await self.client(router_app(config.load(), KEY, 3600))
            for model in ("shared:8b", SECRET):
                await self.ask(key, model=model, messages=[{"role": "user", "content": SECRET}], stream=True)
            await self.chat(c, "shared:8b@dave", user=SECRET)
        text = "\n".join(logs.output)
        self.assertIn("shared:8b", text)
        for private in (SECRET, "hello from", key, KEY):
            self.assertNotIn(private, text)

    async def test_nothing_secret_is_stored_readable(self):
        key = await self.paired()
        code = JoinCode.decode(await self.share())
        files = [p for p in (config.config_dir() / "sharing").rglob("*") if p.is_file()]
        self.assertGreaterEqual(len(files), 2)
        for p in files:
            self.assertNotIn(key, p.read_text())
            self.assertNotIn(code.secret, p.read_text())
        if os.name == "posix":
            for p in (*files, *(config.config_dir() / "friend-keys").iterdir()):
                self.assertEqual(p.stat().st_mode & 0o777, 0o600, p)


class JoinCodeTest(unittest.TestCase):
    def test_round_trip_and_line_breaks(self):
        code = JoinCode("friend-pc.example.ts.net", 8791, "0a1b2c3d", "s" * 43)
        text = code.encode()
        self.assertEqual(JoinCode.decode(text[:40] + "\n  " + text[40:]), code)

    def test_everything_in_a_code_is_checked(self):
        good = ["friend-pc.example.ts.net", 8791, "0a1b2c3d", "s" * 43]
        for i, values in enumerate((["", "a b", "a/b", "a@b", "a:1", "x\r\ny", "-a", "a..b", "fe80::1%en0", 5, None, "a" * 300],
                                    [0, 70000, True, "1", 1.5, None], ["", "../../..", "0A1B2C3D", 5, "0a1b2c3d\n"], ["", "short", 5, "s" * 42 + "\n"])):
            for value in values:
                parts = [value if i == j else p for j, p in enumerate(good)]
                text = pairing.CODE_PREFIX + base64.urlsafe_b64encode(json.dumps(parts).encode()).decode()
                with self.assertRaises(ConfigError, msg=repr(value)):
                    JoinCode.decode(text)
        for text in ("", "gvs5h-join-", "gvs5h-join-!!", "gvs5h-join-e30", "gvs5h-join-" + "W1tb" * 50000):
            with self.assertRaises(ConfigError):
                JoinCode.decode(text)


class CliRulesTest(Home, unittest.TestCase):
    """Decisions made before anything is contacted."""

    def setUp(self):
        super().setUp()
        self.out = []
        for p in (mock.patch("builtins.print", side_effect=lambda *a, **_: self.out.append(" ".join(map(str, a)))),
                  mock.patch.object(cli.tailscale, "status", side_effect=lambda: self.status),
                  mock.patch.object(cli.tailscale, "addresses", side_effect=lambda h: {"alias.example.com": ["100.64.0.2"]}.get(h, [])),
                  mock.patch.object(cli, "_look", side_effect=AssertionError("contacted a machine")),
                  mock.patch.object(cli, "_friend_call", side_effect=AssertionError("contacted a machine"))):
            p.start()
            self.addCleanup(p.stop)
        self.status = {**STATUS, "Peer": {
            "a": peer("friend-pc", user=2, ip="100.64.0.2"), "b": peer("work-laptop", ip="100.64.0.7"),
            "c": peer("nas", user=9, tags=["tag:x"], ip="100.64.0.8")}}

    def code(self, host):
        return JoinCode(host, 8791, "0" * 8, "s" * 43).encode()

    def test_the_cluster_key_is_not_sent_to_machines_of_others(self):
        for target in ("friend-pc", "friend-pc.example.ts.net", "100.64.0.2", "alias.example.com", "nas",
                       "unlisted.example.ts.net", "100.64.0.99"):
            with mock.patch.object(cli.tailscale, "addresses", side_effect=lambda h: ["100.64.0.2" if h.startswith("alias") else h]) \
                    if target[0] in "a1" else mock.patch.object(cli.tailscale, "addresses", return_value=[]):
                self.assertEqual(cli.main(["nodes", "add", target]), 1, target)
            self.assertIn("share new", self.out[-1])
        self.status = None
        with mock.patch.object(cli.tailscale, "addresses", return_value=["100.64.0.2"]):
            self.assertEqual(cli.main(["nodes", "add", "friend-pc"]), 1)

    def test_other_user_flag_is_gone(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            cli.main(["nodes", "add", "friend-pc", "--other-user"])

    def test_join_codes_only_count_for_machines_tailscale_lists(self):
        for host in ("unlisted.example.ts.net", "127.0.0.1", "192.168.1.1", "evil.example.com"):
            self.assertEqual(cli.main(["nodes", "add", self.code(host)]), 1, host)
            self.assertIn("not used", self.out[-1])
        self.status["Self"] = {**STATUS["Self"], "Tags": ["tag:router"]}
        self.assertEqual(cli.main(["nodes", "add", self.code("127.0.0.1")]), 1)
        self.assertIn("tagged", self.out[-1])
        self.status = None
        self.assertEqual(cli.main(["nodes", "add", self.code("friend-pc.example.ts.net")]), 1)

    def test_join_code_cannot_point_at_a_machine_on_the_never_list(self):
        cli.main(["nodes", "never", "work-laptop"])
        cli.main(["nodes", "never", "friend-pc"])
        for host, extra in (("work-laptop.example.ts.net", []), ("100.64.0.7", []), ("alias.example.com", ["--outside-tailscale"])):
            self.assertEqual(cli.main(["nodes", "add", self.code(host), *extra]), 1)
            self.assertIn("never-contact", self.out[-1])

    def test_never_deletes_a_friends_key_without_contacting_them(self):
        pid = pairing.save_key("k" * 43)
        config.save({"nodes": {"friend-pc": {"owner": "friend", "host": "friend-pc.example.ts.net", "pairing": pid}}})
        self.assertEqual(cli.main(["nodes", "never", "friend-pc"]), 0)
        self.assertEqual((config.load()["nodes"], pairing.load_key(pid)), ({}, ""))

    def test_machines_of_others_listed_as_own_are_left_out(self):
        config.save({"nodes": {"x": {"host": "friend-pc.example.ts.net"}, "y": {"host": "work-laptop.example.ts.net"}}})
        self.assertEqual(list(cli._own_only(config.load())["nodes"]), ["y"])

    def test_client_keys(self):
        self.assertEqual(cli.main(["clients", "add", "Chat App", "--share-with-friends"]), 0)
        key = next(o for o in self.out if "Key for" in o).split("\n")[2]
        self.assertEqual(config.find_client(key)["share_with_friends"], True)
        self.assertNotIn(key, config.clients_path().read_text())
        self.assertEqual(cli.main(["clients", "add", "chat-app"]), 1)
        self.assertEqual(cli.main(["clients", "remove", "chat-app"]), 0)
        self.assertIsNone(config.find_client(key))
        self.assertIsNone(config.find_client(""))
