"""Who answers a /v1/decision request: the decision machine, or the small models in the gateway."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError as e:
    gateway, SKIP = None, f"not importable: {e}"
else:
    import gateway
    import loop_guard
    from loop_guard import question
    SKIP = ""

TASK = {"schema": {"hard_coding": {"type": "boolean"}}, "contexts": ["Write a parser"]}
OTHER = {"schema": {"room": {"type": "boolean"}}, "contexts": ["Is it the kitchen?"]}


async def _idle(_app):
    await asyncio.Event().wait()


class Small:
    """Knows `hard_coding` and the question about loops."""
    asks_about_loops = staticmethod(lambda request: "new_info" in request["schema"])

    def can_answer(self, request):
        return self.asks_about_loops(request) or "hard_coding" in request["schema"]

    async def answer(self, request):
        return {"model": "small-models", "results": [{"fields": {"hard_coding": {"value": True, "probability": 0.9}}}]}


@unittest.skipIf(gateway is None, SKIP)
class SmallModelsInGateway(unittest.IsolatedAsyncioTestCase):
    def patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    async def start(self, *, small, machine_status=200):
        self.asked, self.takes, self.answered, self.cut_off = [], 0, 0, 0

        async def decide(request):
            self.asked.append(await request.json())
            try:
                await asyncio.sleep(self.takes)
            except asyncio.CancelledError:
                self.cut_off += 1
                raise
            self.answered += 1
            return web.json_response({"model": "ps5"}, status=machine_status)

        machine = web.Application()
        machine.router.add_post("/v1/decision", decide)
        server = TestServer(machine, handler_cancellation=True)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.rewarm = mock.Mock()
        url = str(server.make_url("")).rstrip("/") if machine_status else "http://127.0.0.1:9"
        for name, value in {"load_keys": lambda: {"k": "desktop"}, "log": mock.Mock(), "desktop_status_loop": _idle,
                            "ha_payload_loop": _idle, "added_machines": None, "DECISION": url,
                            "schedule_rewarm": self.rewarm, "load_small_models": lambda: small}.items():
            p = mock.patch.object(gateway, name, value)
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(gateway.web, "run_app") as run:
            gateway.main()
        client = TestClient(TestServer(run.call_args.args[0], handler_cancellation=True), headers={"Authorization": "Bearer k"})
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def ask(self, client, payload):
        async with client.post("/v1/decision", json=payload) as r:
            return r.status, (await r.json())["model"] if r.status == 200 else None

    async def test_loops_go_to_the_small_model_and_the_rest_to_the_machine(self):
        client = await self.start(small=Small())
        self.assertEqual(await self.ask(client, question("x")), (200, "small-models"))
        self.assertEqual((self.asked, self.rewarm.call_count), ([], 0))
        for payload in (TASK, OTHER):
            self.assertEqual(await self.ask(client, payload), (200, "ps5"))
        self.assertEqual([a["schema"] for a in self.asked], [TASK["schema"], OTHER["schema"]])
        self.assertEqual(self.rewarm.call_count, 2)

    async def test_the_small_model_fills_in_when_the_machine_is_away_or_broken(self):
        for status in (None, 503):
            with self.subTest(status=status):
                client = await self.start(small=Small(), machine_status=status)
                self.assertEqual(await self.ask(client, TASK), (200, "small-models"))
                self.assertEqual((await self.ask(client, OTHER))[0], status or 500)
                self.assertEqual(self.rewarm.call_count, 2 if status else 0, "only a machine that was asked needs it")

    async def test_nobody_waits_long_for_a_silent_machine_when_the_small_model_can_answer(self):
        """The solver gives a decision 5 seconds. The machine still gets to finish."""
        self.assertLessEqual(gateway.SMALL_STEPS_IN, 3)
        self.patch(mock.patch.object(gateway, "SMALL_STEPS_IN", 0.05))
        client = await self.start(small=Small())
        self.takes = 0.3
        self.assertEqual(await self.ask(client, TASK), (200, "small-models"))
        self.assertEqual((self.answered, self.rewarm.call_count), (0, 0))
        self.assertEqual(await self.ask(client, OTHER), (200, "ps5"))
        self.assertEqual((self.answered, self.rewarm.call_count), (2, 2))

    async def test_a_question_whose_client_left_is_not_cut_off(self):
        """PS5LM can crash on that. A solver that is done leaves its last question open."""
        chat = {"model": "jev-decision", "messages": [{"role": "user", "content": "Is it warm?"}]}
        for path, payload in (("/v1/decision", OTHER), ("/v1/chat/completions", chat)):
            with self.subTest(path):
                client = await self.start(small=None)
                self.takes = 0.2
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(client.post(path, json=payload), 0.1)
                await asyncio.sleep(0.3)
                self.assertEqual((len(self.asked), self.answered, self.rewarm.call_count), (1, 1, 1))

    async def test_routing_goes_on_without_a_slow_machine_and_does_not_cut_it_off(self):
        for small, source in ((Small(), "small-models"), (None, "fallback")):
            client = await self.start(small=small)
            self.takes = 0.3
            with mock.patch.multiple(gateway, SMALL_STEPS_IN=0.05, ROUTING_WAITS=0.1):
                self.assertEqual((await gateway._ps5_classify_unified(client.server.app, "Write a compiler"))["source"], source)
            self.assertEqual(self.answered, 0)
            await asyncio.sleep(0.4)
            self.assertEqual((self.answered, self.cut_off, self.rewarm.call_count), (1, 0, 1))

    async def test_a_machine_that_never_answers_does_not_keep_questions_open_for_good(self):
        self.patch(mock.patch.object(loop_guard, "LET_FINISH", 0.1))
        client = await self.start(small=None)
        self.takes = 60
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(self.ask(client, OTHER), 0.1)
        await asyncio.sleep(0.3)
        self.assertEqual(self.cut_off, 1)

    async def test_routing_uses_the_small_model_when_the_machine_is_away(self):
        for small, source, hard in ((Small(), "small-models", True), (None, "fallback", False)):
            client = await self.start(small=small, machine_status=None)
            found = await gateway._ps5_classify_unified(client.server.app, "Write a compiler")
            self.assertEqual((found["source"], found["hard_coding"], found["ui_visual"]), (source, hard, False))

    async def test_a_refusal_of_the_machine_is_passed_on(self):
        client = await self.start(small=Small(), machine_status=400)
        self.assertEqual((await self.ask(client, TASK))[0], 400)

    async def test_with_only_added_machines_no_other_machine_is_asked(self):
        client = await self.start(small=Small())
        self.patch(mock.patch.object(gateway, "ONLY_ADDED", True))
        self.assertEqual(await self.ask(client, TASK), (200, "small-models"))
        self.assertEqual(self.asked, [])

    async def test_without_small_models_the_machine_gets_everything(self):
        client = await self.start(small=None)
        self.assertEqual(await self.ask(client, question("x")), (200, "ps5"))
        self.assertEqual(self.asked, [{**question("x")}])

    async def test_a_question_of_the_guard_is_never_cut_off_and_a_late_yes_is_a_no(self):
        """PS5LM can crash when a request to it is cut off."""
        yes = json.dumps({"results": [{"fields": {"new_info": {"value": False, "probability": 1}, "state": {"value": "going in circles", "probability": 1}}}]})
        for takes, stuck in ((0, True), (0.2, False)):
            async def answer(_app, _payload, seconds):
                self.assertGreaterEqual(seconds, 60)
                await asyncio.sleep(takes)
                return 200, yes
            with mock.patch.multiple(gateway, ask_decision_model=answer, JUDGE_SECONDS=0.1):
                self.assertIs(await gateway.thinks_in_circles({}, "x"), stuck)

    async def test_the_judge_is_on_by_itself_only_with_a_small_loop_model(self):
        loops, no_loops = Small(), Small()
        loops.loops, no_loops.loops = object(), None
        for setting, small, on in ((None, loops, True), (None, no_loops, False), (None, None, False),
                                   (False, loops, False), (True, None, True)):
            with self.subTest(setting=setting, small=small), mock.patch.object(gateway, "LOOP_JUDGE", setting):
                self.assertIs(gateway.judges_loops({"small_models": small}), on)
                with mock.patch.object(gateway, "LOOP_GUARD", False):
                    self.assertFalse(gateway.judges_loops({"small_models": small}))

    async def test_the_solver_is_told_when_to_judge_its_own_runs(self):
        small = Small()
        small.loops = SimpleNamespace(look_every=6000)
        presets = Path(__file__).resolve().parents[1] / "gvs5h-local" / "presets.json"
        self.patch(mock.patch.object(gateway, "GVS5H_PRESETS_SERVE", str(presets)))
        for found, expected in ((small, True), (None, None)):
            client = await self.start(small=found)
            async with client.get("/v1/gvs5h/presets") as r:
                served = await r.json()
            self.assertIs(served.get("loop_judge"), expected)
            self.assertEqual(served.get("loop_judge_every"), 6000 if found else None)

    async def test_the_guard_looks_as_often_as_the_judge_wants(self):
        small = Small()
        small.loops = SimpleNamespace(look_every=6000)
        for found, expected in ((small, 6000), (None, None)):
            with mock.patch.object(gateway, "LoopGuard") as guard, mock.patch.object(gateway, "LOOP_JUDGE", True):
                gateway.loop_guard_for(SimpleNamespace(app={"small_models": found}, headers={}), {}, None, "m")
            self.assertEqual(guard.call_args.kwargs["judge_every"], expected)

    async def test_models_that_cannot_be_loaded_are_logged_and_left_out(self):
        for folder, package, logs in ((None, {}, 0), ("/nowhere", {}, 1), ("x", {"small_models": None}, 1)):
            with mock.patch.object(gateway, "SMALL_MODELS", folder), mock.patch.object(gateway, "log") as log, \
                    mock.patch.dict(sys.modules, package):
                self.assertIsNone(gateway.load_small_models())
                self.assertEqual(log.call_count, logs)


if __name__ == "__main__":
    unittest.main()
