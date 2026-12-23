"""Friends' keys: the owner always goes first."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
    import friend_access
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError as e:  # needs aiohttp, which only the control plane venv has
    gateway, SKIP = None, f"not importable: {e}"
else:
    SKIP = ""

ME, DAVE = {"Authorization": "Bearer mine"}, {"Authorization": "Bearer daves"}


async def _idle(_app):
    await asyncio.Event().wait()


@unittest.skipIf(gateway is None, SKIP)
class FriendAccessTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.keys = Path(d.name) / "friends"
        self.keys.mkdir()
        (self.keys / "dave.txt").write_text("daves\n")
        self.access = friend_access.FriendAccess(self.keys, lambda app: gateway._prune_leases(app),
                                                 Path(d.name) / "loaded.json", idle_minutes=0.01)
        self.access.started -= 60
        self.mac = {"user_idle_s": 9999, "slots_active": 0}
        self.seen, self.gone, self.slow = [], 0, asyncio.Event()
        self.slow.set()
        engine = web.Application()
        engine.router.add_get("/v1/models", self.models)
        engine.router.add_post("/{path:.*}", self.engine)
        self.on_4090, self.down = None, False
        self.server = TestServer(engine, handler_cancellation=True)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        url = str(self.server.make_url("")).rstrip("/")
        coordinator = mock.Mock(acquire=mock.AsyncMock(return_value="r"), release=mock.AsyncMock())
        for name, value in {"FRIENDS": self.access, "load_keys": lambda: {"mine": "desktop"}, "log": mock.Mock(),
                            "desktop_status_loop": _idle, "ha_payload_loop": _idle, "added_machines": None,
                            "STRATA": url, "STRATA_3080": url, "DECISION": url, "decision_machine": lambda: "ps5",
                            "_read_m5_use": self.read_mac,
                            "SplashM5Coordinator": lambda: coordinator, "M5_SPLASH": url,
                            "_build_gateway_models": lambda cat, build=gateway._build_gateway_models: {
                                k: {**m, "backend_key_file": None} for k, m in build(cat).items()},
                            "basalt_up": mock.AsyncMock(return_value=True), "schedule_rewarm": mock.Mock(),
                            "alt_basalt_active": mock.AsyncMock(return_value=False), "m5_splash_up": mock.AsyncMock(return_value=False),
                            "strata_3080_up": mock.AsyncMock(return_value=False),
                            "Strata3080Coordinator": lambda: coordinator}.items():
            p = mock.patch.object(gateway, name, value)
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(gateway.web, "run_app") as run:
            gateway.main()
        self.app = run.call_args.args[0]
        self.c = TestClient(TestServer(self.app, handler_cancellation=True))
        await self.c.start_server()
        self.addAsyncCleanup(self.c.close)

    async def read_mac(self, _app):
        if self.mac is None:
            raise OSError("asleep")
        return self.mac

    async def models(self, _request):
        return web.json_response({"data": [{"id": self.on_4090, "status": {"value": "loaded"}}] if self.on_4090 else []})

    async def engine(self, request):
        body = await request.json()
        if self.down:
            return web.json_response({"error": {"message": "engine unavailable"}}, status=503)
        self.on_4090 = body.get("model")          # like Basalt, it loads what it is asked for
        self.seen.append(body)
        try:
            plain = "stream_options" in body          # the gateway streams these and gives the client one JSON reply
            if body.get("stream") and not plain:
                out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await out.prepare(request)
                await out.write(b'data: {"choices": [{"delta": {"content": "first"}}]}\n\n')
                await self.slow.wait()
                await out.write(b"data: [DONE]\n\n")
                return out
            if body.get("user") == "slow":
                await self.slow.wait()
            if plain:
                return web.Response(content_type="text/event-stream", text='data: {"choices": [{"delta": {"content": "hi"},'
                                                                          ' "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')
        except asyncio.CancelledError:
            self.gone += 1
            raise
        return web.json_response({"choices": [{"message": {"content": "hi"}}], "results": []})

    async def ask(self, who, model=None, **kw):
        body = {"model": model or gateway.QWEN4_MODEL, "messages": [{"role": "user", "content": "SECRET"}], **kw}
        return await self.c.post("/v1/chat/completions", headers=who, json=body)

    async def quiet(self):
        await asyncio.sleep(0.7)

    async def until(self, true):
        for _ in range(300):
            if true():
                return
            await asyncio.sleep(0.01)
        self.fail("never happened")

    async def test_friend_waits_until_the_owner_has_been_quiet(self):
        self.assertEqual((await self.ask(DAVE)).status, 200)
        self.assertEqual((await self.ask(ME)).status, 200)
        r = await self.ask(DAVE)
        self.assertEqual((r.status, (await r.json())["error"]["type"], r.headers["Retry-After"]), (503, "owner_first", "300"))
        self.assertEqual((await self.ask(DAVE, gateway.QWEN4_3080_MODEL)).status, 200, "another machine is still free")
        self.assertEqual((await self.ask(ME, gateway.QWEN4_3080_MODEL)).status, 200)
        self.assertEqual((await self.ask(DAVE, gateway.QWEN4_3080_MODEL)).status, 503)
        self.assertEqual((await self.ask(ME)).status, 200)
        await self.quiet()
        self.assertEqual((await self.ask(DAVE)).status, 200)

    async def test_owner_stops_a_running_friend_request(self):
        for model in (gateway.QWEN4_MODEL, gateway.QWEN4_3080_MODEL):
            self.slow.clear()
            before = self.gone
            plain = asyncio.create_task(self.ask(DAVE, model, user="slow"))
            stream = await self.ask(DAVE, model, stream=True)
            await self.until(lambda: len([b for b in self.seen if b.get("user") == "slow" or b.get("stream")]) % 2 == 0)
            started = time.monotonic()
            self.assertEqual((await self.ask(ME, model)).status, 200)
            self.assertLess(time.monotonic() - started, 1.0)
            r = await asyncio.wait_for(plain, 3)
            self.assertEqual((r.status, (await r.json())["error"]["type"]), (503, "owner_first"))
            text = await asyncio.wait_for(stream.text(), 3)
            self.assertIn("first", text)
            self.assertIn("the owner needs this machine", text)
            await self.until(lambda: self.gone == before + 2)
            self.assertFalse(any(self.access.friends.values()))
            await self.quiet()

    async def test_friend_use_leaves_no_trace_on_the_owners_routing(self):
        self.app["monitor_cache"] = {"ts": 0, "nodes": {"rtx4090": {"live": {"active_slots": 1}}}}
        self.assertEqual((await self.ask(DAVE, gateway.MISTRAL5_NANO_MODEL)).status, 200)
        self.assertEqual((self.app["alt_basalt_last_ts"], self.app["alt_basalt_inflight"], gateway._basalt_slots_active_hint(self.app)), (0.0, 0, 0))

    async def test_two_friends_requests_run_side_by_side_and_the_owner_is_never_refused(self):
        self.assertEqual([r.status for r in await asyncio.gather(self.ask(DAVE), self.ask(DAVE), self.ask(DAVE))], [200] * 3)
        self.assertEqual([r.status for r in await asyncio.gather(*(self.ask(ME) for _ in range(5)))], [200] * 5)
        self.assertEqual(self.access.owner["4090"], 0)

    async def test_owner_lease_keeps_friends_out_and_friends_hold_none(self):
        lease = {"node": "rtx4090", "profile": "home", "run_id": "x"}
        r = await self.c.post("/v1/gvs5h/lease", headers=DAVE, json=lease)
        self.assertEqual((r.status, self.app["leases"]), (200, {}))
        self.slow.clear()
        running = asyncio.create_task(self.ask(DAVE, user="slow"))
        await self.until(lambda: self.seen)
        r = await self.c.post("/v1/gvs5h/lease", headers=ME, json=lease)
        self.assertEqual((r.status, (await asyncio.wait_for(running, 3)).status), (200, 503))
        await self.quiet()
        self.assertEqual((await self.ask(DAVE)).status, 503)
        self.assertEqual((await self.c.post("/v1/gvs5h/lease", headers=DAVE, json=lease)).status, 409)
        lid = (await r.json())["lease_id"]
        await self.c.delete(f"/v1/gvs5h/lease/{lid}", headers=DAVE)
        self.assertIn(lid, self.app["leases"])
        await self.c.delete(f"/v1/gvs5h/lease/{lid}", headers=ME)
        await self.quiet()
        self.assertEqual((await self.ask(DAVE)).status, 200)

    async def test_waiting_and_closed_machines_are_not_for_friends(self):
        self.access.closed = frozenset(["m5"])
        self.assertEqual((await self.ask(DAVE, gateway.QWEN4_M5_MODEL)).status, 403)
        gateway.basalt_up.return_value = False            # gaming
        self.assertEqual((await self.ask(DAVE)).status, 503)
        self.assertEqual((await self.ask(DAVE, gateway.MISTRAL5_NANO_MODEL)).status, 503)
        self.assertEqual(self.seen, [])

    async def test_an_overnight_model_a_friend_loaded_never_gets_in_the_owners_way(self):
        deepseek = gateway.DEEPSEEK_V41_MODEL
        self.assertEqual((await self.ask(DAVE, deepseek)).status, 200)
        self.assertEqual((await self.ask(DAVE, deepseek)).status, 200)
        loaded = self.on_4090
        view = {"nodes": {"rtx4090": {"active_model": deepseek, "state": "available", "loaded": True}}, "ts": 0, "gateway": {}}
        with mock.patch.object(gateway, "build_monitor_state", mock.AsyncMock(return_value=view)):
            seen = await (await self.c.get("/monitor/state", headers=ME)).json()
        self.assertEqual((seen["nodes"]["rtx4090"]["active_model"], seen["nodes"]["rtx4090"]["loaded_by_friend"]), (None, deepseek))
        again = friend_access.FriendAccess(self.keys, lambda app: {}, self.access.state_file)
        self.assertTrue(again.loaded_by_friend("4090", loaded), "also after a restart")
        for model in (gateway.QWEN4_MODEL, gateway.MISTRAL5_NANO_MODEL):
            self.on_4090, self.access.loaded["4090"] = loaded, {loaded}
            self.assertEqual((await self.ask(ME, model)).status, 200, model)
            self.assertNotEqual(self.on_4090, loaded)

    async def test_a_switch_that_fails_leaves_a_friends_overnight_model_marked(self):
        deepseek = gateway.DEEPSEEK_V41_MODEL
        for who in (DAVE, ME):
            self.assertEqual((await self.ask(DAVE, deepseek)).status, 200)
            loaded, self.down = self.on_4090, True
            self.assertEqual((await self.ask(who)).status, 503)
            self.assertEqual(self.on_4090, loaded)
            self.down = False
            self.assertEqual((await self.ask(ME)).status, 200, who)
            await self.quiet()

    async def test_a_friend_who_reads_nothing_does_not_keep_the_owner_waiting(self):
        self.slow.clear()
        await self.ask(DAVE, stream=True)
        never, write = asyncio.Event(), web.StreamResponse.write

        async def stuck(response, data):
            await (never.wait() if b"the owner needs" in data else write(response, data))
        with mock.patch.object(web.StreamResponse, "write", stuck), mock.patch.object(friend_access, "GOODBYE_TIMEOUT_SEC", 1.5):
            started = time.monotonic()
            self.assertEqual((await self.ask(ME)).status, 200)
            self.assertLess(time.monotonic() - started, 1.0)
            await asyncio.sleep(1.6)

    async def test_routing_a_friend_uses_the_decision_model_only_when_it_is_free(self):
        body = {"messages": [{"role": "user", "content": "x"}]}
        state = {"nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": gateway.QWEN4_MODEL}}}
        p = mock.patch.object(gateway, "build_monitor_state", mock.AsyncMock(return_value=state))
        p.start()
        self.addCleanup(p.stop)
        for closed, owner, asked in ((["ps5"], 0, 0), ([], 1, 0), ([], 0, 1)):
            self.access.closed, self.access.owner["ps5"] = frozenset(closed), owner
            for path in ("/v1/gvs5h/route", "/v1/chat/completions"):
                self.seen.clear()
                r = await self.c.post(path, headers=DAVE, json={**body, "model": "gvs5h-auto"})
                self.assertEqual((r.status, len([b for b in self.seen if "schema" in b])), (200, asked), (closed, owner, path, await r.text()))

    async def test_the_owners_overnight_model_stays_protected_from_friends(self):
        deepseek = gateway.DEEPSEEK_V41_MODEL
        self.assertEqual((await self.ask(ME, deepseek)).status, 200)
        loaded = self.on_4090
        await self.quiet()
        self.assertEqual((await self.ask(DAVE, deepseek)).status, 200, "using it is fine")
        for model in (gateway.QWEN4_MODEL, gateway.MISTRAL5_NANO_MODEL):
            self.assertEqual((await self.ask(DAVE, model)).status, 409, model)
            self.assertEqual(self.on_4090, loaded)
        self.assertEqual((await self.ask(DAVE, deepseek)).status, 200)

    async def test_the_owner_using_a_friends_overnight_model_makes_it_theirs(self):
        deepseek = gateway.DEEPSEEK_V41_MODEL
        for who in (DAVE, ME):
            self.assertEqual((await self.ask(who, deepseek)).status, 200)
        await self.quiet()
        self.assertEqual((await self.ask(DAVE)).status, 409)

    async def test_macbook_only_while_nobody_touches_it(self):
        self.access.idle_sec = 600
        self.access.started -= 9999
        await self.until(lambda: self.access.touched["m5"])
        self.assertEqual((await self.ask(DAVE, gateway.QWEN4_M5_MODEL)).status, 200)
        for said in ({"user_idle_s": 30}, {"user_idle_s": 9999, "slots_active": 1}, {"user_idle_s": None}, None):
            self.mac = {"user_idle_s": 9999, "slots_active": 0}
            self.access.touched["m5"] = None
            with mock.patch.object(friend_access, "WATCH_EVERY_SEC", 0.02):
                self.app["friends_task"].cancel()
                self.app["friends_task"] = asyncio.create_task(self.access.watch(self.app, "m5", self.read_mac))
                await self.until(lambda: self.access.touched["m5"])
                self.slow.clear()
                before = len(self.seen)
                running = asyncio.create_task(self.ask(DAVE, gateway.QWEN4_M5_MODEL, user="slow"))
                await self.until(lambda: len(self.seen) > before)
                self.mac = {**said, "slots_active": said["slots_active"] + 1} if said and said.get("slots_active") else said
                with mock.patch.object(friend_access, "WATCH_STALE_SEC", 0.1):
                    r = await asyncio.wait_for(running, 3)
                    self.assertEqual((r.status, (await r.json())["error"]["type"]), (503, "owner_first"), said)
                    self.assertEqual((await self.ask(DAVE, gateway.QWEN4_M5_MODEL)).status, 503, said)
        self.slow.set()
        self.assertEqual((await self.ask(ME, gateway.QWEN4_M5_MODEL)).status, 200)

    async def test_friend_cannot_read_what_the_owner_does(self):
        await self.ask(ME)
        await self.ask(DAVE, gateway.QWEN4_3080_MODEL)
        self.access.touched["m5"] = None
        nodes = {"rtx4090": {"state": "available", "ok": True}, "rtx3080": {"state": "available", "ok": True}, "m5pro": {"ok": True}, "ps5": {"ok": True}}
        with mock.patch.object(gateway, "_refresh_monitor_nodes", mock.AsyncMock(return_value=nodes)):
            mine = await (await self.c.get("/monitor/state", headers=ME)).json()
            text = await (await self.c.get("/monitor/state", headers=DAVE)).text()
        self.assertNotIn("SECRET", text)
        self.assertNotIn("desktop", text)
        seen = gateway.normalize_cluster_state(json.loads(text), catalog=gateway._BASE_CATALOG, is_macos_client=False)
        self.assertEqual([seen[n]["available"] for n in ("rtx4090", "rtx3080", "m5_pro", "ps5")], [False, True, False, True])
        self.assertEqual({e["client"]: e["prompt_preview"] for e in mine["recent"]}, {"desktop": "SECRET", "friend-dave": ""})
        self.assertEqual({e["client"]: e["response_preview"] for e in mine["recent"]}, {"desktop": "hi", "friend-dave": ""})
        self.assertEqual([(await self.c.get("/other", headers=w)).status for w in (ME, DAVE)], [404, 403])

    async def test_auto_only_offers_a_friend_free_machines(self):
        cluster = lambda: {n: {"available": True, "slots_active": 1} for n in ("rtx4090", "rtx3080", "m5_pro")}
        await self.ask(ME)
        self.access.touched["m5"] = None
        dave, me = mock.MagicMock(app=self.app), mock.MagicMock(app=self.app)
        dave.get, me.get = {"client": "friend-dave"}.get, {"client": "desktop"}.get
        self.assertEqual([v["available"] for v in self.access.hide_busy(dave, cluster(), str).values()], [False, True, False])
        self.access.friends["3080"] = {"task": dave}
        self.assertEqual([v["slots_active"] for v in self.access.hide_busy(me, cluster(), str).values()], [1, 0, 1])
        self.access.loaded["4090"] = {"deepseek"}
        for active, want in (("deepseek", None), ("home", "home")):
            c = {"rtx4090": {"available": True, "active_model": active}}
            self.assertEqual(self.access.hide_busy(me, c, str)["rtx4090"]["active_model"], want)

    async def test_decisions_need_no_quiet_period(self):
        for who in (ME, DAVE):
            self.assertEqual((await self.c.post("/v1/decision", headers=who, json={"contexts": ["x"]})).status, 200)

    async def test_removing_the_key_file_ends_access_and_a_restart_counts_as_use(self):
        self.assertTrue(friend_access.FriendAccess(self.keys, lambda app: {}, self.keys / "none.json").in_use(self.app, "4090"))
        (self.keys / "dave.txt").unlink()
        self.assertEqual((await self.ask(DAVE)).status, 401)
        (self.keys / "empty.txt").write_text("")
        self.assertEqual((await self.ask({"Authorization": "Bearer "})).status, 401)


if __name__ == "__main__":
    unittest.main()
