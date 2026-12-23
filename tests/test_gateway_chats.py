"""How the gateway routes a chat after its first message: it stays on its model and moves up for a reason."""
import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
except ImportError as e:
    gateway, SKIP = None, f"gateway not importable: {e}"
else:
    SKIP = ""
    gateway.LOG = Path(tempfile.gettempdir()) / "gvs5h_test_gateway_chats.log"

SMALL, NANO = "qwen4-35b-a3b", "mistral5-nano"
TASK = "Port the scheduler to Rust, keep the public API as it is and make every test in tests/sched pass."
OTHER_TASK = "Write a short note for the team that says which of the old scripts are gone and which ones stay."


def judged(difficulty):
    hard = difficulty == "frontier"
    return {"is_trivial": difficulty == "trivial", "hard_coding": hard, "hard_prob": 0.95 if hard else 0.1, "multi_file": False,
            "ui_visual": False, "difficulty": difficulty, "source": "ps5"}


def user(text):
    return {"role": "user", "content": text}


SAID = {"role": "assistant", "content": "Done."}


def failed(times, command="pytest -q", code=1):
    out = []
    for number in range(times):
        out += [{"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"c{number}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}]},
                {"role": "tool", "tool_call_id": f"c{number}", "content": json.dumps({"output": "", "exit_code": code})}]
    return out


class Request(dict):
    def __init__(self, app, client, headers):
        super().__init__(client=client)
        self.app, self.headers = app, headers


@unittest.skipIf(gateway is None, SKIP)
class Chats(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = {"leases": {}, "live_catalog": gateway._BASE_CATALOG}
        self.on_4090 = {"available": True, "warm_model": SMALL, "loaded": True, "slots_total": 22, "slots_active": 0}
        self.on_m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        self.on_3080 = {"available": False}
        self.judge = mock.AsyncMock(side_effect=lambda _app, text: judged(self.difficulty.get(text, "trivial")))
        self.difficulty = {TASK: "standard", OTHER_TASK: "standard"}
        for name, new in (("_ps5_classify_unified", self.judge),
                          ("_probe_basalt_live", mock.AsyncMock(side_effect=lambda _app: dict(self.on_4090))),
                          ("_probe_m5_live", mock.AsyncMock(side_effect=lambda _app: dict(self.on_m5))),
                          ("_probe_3080_live", mock.AsyncMock(side_effect=lambda _app: dict(self.on_3080)))):
            patcher = mock.patch.object(gateway, name, new=new)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def route(self, *messages, client="hermes", headers=None, allow_apex=True):
        model, self.reason, self.decision = await gateway.resolve_gvs5h_auto_detailed(
            self.app, {"messages": list(messages)}, allow_apex=allow_apex, request=Request(self.app, client, headers or {}), persist_affinity=True)
        return model

    def asked(self):
        return [call.args[1] for call in self.judge.call_args_list]

    # A client that sends no ID, like Hermes

    async def test_a_chat_without_an_id_stays_on_its_model(self):
        self.difficulty[TASK] = "frontier"
        self.assertEqual(await self.route(user(TASK)), NANO)
        self.on_4090.update(warm_model=NANO, slots_total=1)
        self.assertEqual(await self.route(user(TASK), SAID, user(OTHER_TASK)), NANO)
        self.assertIn("session_affinity", self.reason)

    async def test_a_new_chat_with_the_same_first_words_is_judged_afresh(self):
        await self.route(user(TASK))
        await self.route(user(TASK))
        self.assertNotIn("session_affinity", self.reason)

    async def test_two_chats_that_open_with_the_same_words_do_not_mix(self):
        self.difficulty[TASK] = "frontier"
        await self.route(user(TASK))
        first = [user(TASK), {"role": "assistant", "content": "Started."}, user("go on")]
        self.assertEqual(await self.route(*first), NANO)
        self.difficulty[TASK] = "trivial"
        await self.route(user(TASK))                                   # the second chat opens
        await self.route(user(TASK), SAID, user("go on"))
        self.on_4090.update(warm_model=NANO, slots_total=1)
        self.assertEqual(await self.route(*first, SAID, user("and the next one")), NANO)
        self.assertTrue(self.decision.hard_coding)

    async def test_two_chats_that_differ_only_later_do_not_mix(self):
        self.on_4090.update(available=False)
        start = [user("Reply OK, then wait for the task."), {"role": "assistant", "content": "OK"}]
        await self.route(start[0])
        self.difficulty[TASK] = "frontier"
        self.on_4090.update(available=True, warm_model=NANO, slots_total=1)
        self.assertEqual(await self.route(*start, user(TASK)), NANO)
        self.on_4090.update(available=False)
        m5 = await self.route(start[0])
        self.on_4090.update(available=True, slots_active=1)
        self.assertEqual(await self.route(*start, user(OTHER_TASK)), m5)
        self.on_4090.update(slots_active=0)
        self.assertEqual(await self.route(*start, user(TASK), SAID, user("go on")), NANO)

    async def test_a_new_chat_with_two_messages_is_judged_afresh(self):
        for _ in range(2):
            await self.route(user("Some context."), user(TASK))
            self.assertNotIn("session_affinity", self.reason)

    async def test_messages_that_are_no_list_do_not_break_it(self):
        for messages in ({"role": "user", "content": "hi"}, "a" * 5_000_000, None, 5, True):
            body = {"model": "gvs5h-auto", "messages": messages}
            request = Request(self.app, "hermes", {})
            request.json = mock.AsyncMock(side_effect=lambda body=body: dict(body))
            self.assertEqual((await gateway.gvs5h_route_explain(request)).status, 200)
            answer = await gateway.chat(request)
            self.assertEqual((answer.status, "messages" in answer.text), (400, True))

    async def test_another_client_with_the_same_words_has_its_own_chat(self):
        await self.route(user(TASK))
        await self.route(user(TASK), SAID, user(OTHER_TASK), client="laptop")
        self.assertNotIn("session_affinity", self.reason)

    async def test_the_id_of_the_client_goes_first(self):
        await self.route(user(TASK), headers={"x-session-id": "one"})
        await self.route(user(TASK), SAID, user(OTHER_TASK), headers={"x-session-id": "two"})
        self.assertNotIn("session_affinity", self.reason)

    async def test_the_gateway_does_not_keep_the_text(self):
        await self.route(user(TASK))
        self.assertNotIn("scheduler", repr(self.app["session_affinity"]))

    # Short replies

    async def test_a_short_reply_is_as_hard_as_its_job(self):
        self.difficulty[TASK] = "frontier"
        await self.route(user(TASK))
        await self.route(user(TASK), SAID, user("yes, go on"))
        self.assertTrue(self.decision.hard_coding)
        self.assertEqual(self.asked(), [TASK, "yes, go on"])          # what it knows about the job, it does not ask again

    async def test_a_short_reply_can_make_the_job_harder(self):
        await self.route(user(TASK))
        self.difficulty["Fix the race in the queue"] = "frontier"
        await self.route(user(TASK), SAID, user("Fix the race in the queue"))
        self.assertTrue(self.decision.hard_coding)
        await self.route(user(TASK), SAID, user("Fix the race in the queue"), SAID, user("go on"))
        self.assertTrue(self.decision.hard_coding)

    async def test_after_a_restart_the_job_is_judged_with_the_reply(self):
        self.difficulty[TASK] = "frontier"
        await self.route(user(TASK), SAID, user("yes, go on"))
        self.assertTrue(self.decision.hard_coding)
        self.assertCountEqual(self.asked(), [TASK, "yes, go on"])

    async def test_a_short_reply_keeps_the_job_visual(self):
        self.judge.side_effect = lambda _app, text: {**judged("standard"), "ui_visual": text == TASK}
        with mock.patch.object(gateway, "select_route", wraps=gateway.select_route) as select:
            await self.route(user(TASK))
            await self.route(user(TASK), SAID, user("yes, go on"))
        self.assertEqual([call.args[0].ui_visual for call in select.call_args_list], [True, True])

    async def test_a_tool_step_after_a_new_job_with_the_same_reply_is_judged_again(self):
        self.difficulty[OTHER_TASK] = "frontier"
        await self.route(user(TASK), SAID, user("go on"))
        await self.route(user(TASK), SAID, user(OTHER_TASK), SAID, user("go on"), *failed(1))
        self.assertTrue(self.decision.hard_coding)

    async def test_a_new_job_is_judged_by_itself(self):
        self.difficulty[TASK] = "frontier"
        await self.route(user(TASK))
        await self.route(user(TASK), SAID, user(OTHER_TASK))
        self.assertFalse(self.decision.hard_coding)

    async def test_a_model_named_for_an_earlier_job_is_not_asked_for_again(self):
        await self.route(user("Use DeepSeek for this one please, " + TASK))
        self.assertIn("explicit", self.reason)
        await self.route(user("Use DeepSeek for this one please, " + TASK), SAID, user("go on"))
        self.assertNotIn("explicit", self.reason)
        self.assertFalse(self.decision.hard_coding)                    # naming a strong model does not make the job hard

    async def test_naming_a_model_does_not_change_how_hard_the_job_is(self):
        self.difficulty[TASK] = "frontier"
        await self.route(user(TASK))
        named = [user(TASK), SAID, user("use qwen4-35b-a3b")]
        await self.route(*named)
        self.assertIn("explicit", self.reason)
        await self.route(*named, SAID, user("go on"))
        self.assertTrue(self.decision.hard_coding)

    # Moving up

    async def test_a_check_that_keeps_failing_moves_the_job_to_a_stronger_model(self):
        self.assertEqual(await self.route(user(TASK)), SMALL)
        self.assertEqual(await self.route(user(TASK), *failed(2)), SMALL)
        self.assertEqual(await self.route(user(TASK), *failed(3)), NANO)
        self.assertIn("same_check_failed_3x", self.reason)

    async def test_it_stays_there_after_the_check_passes(self):
        await self.route(user(TASK))
        await self.route(user(TASK), *failed(3))
        self.on_4090.update(warm_model=NANO, slots_total=1)
        self.assertEqual(await self.route(user(TASK), *failed(3), *failed(1, code=0)), NANO)
        self.assertFalse(self.decision.hard_coding)

    async def test_failures_of_an_earlier_job_do_not_count(self):
        await self.route(user(TASK))
        self.assertEqual(await self.route(user(TASK), *failed(3), SAID, user(OTHER_TASK)), SMALL)

    async def test_a_reply_such_as_still_failing_belongs_to_the_job(self):
        await self.route(user(TASK))
        self.assertEqual(await self.route(user(TASK), *failed(2), SAID, user("still failing"), *failed(1)), NANO)

    async def test_failures_count_in_a_job_of_only_short_messages(self):
        await self.route(user("Fix the tests"))
        self.assertEqual(await self.route(user("Fix the tests"), *failed(2), SAID, user("still failing"), *failed(1)), NANO)

    async def test_the_daily_name_never_moves_up(self):
        await self.route(user(TASK), allow_apex=False)
        self.assertEqual(await self.route(user(TASK), *failed(5), allow_apex=False), SMALL)

    async def test_it_does_not_change_the_model_when_nothing_stronger_is_free(self):
        """A chat that moves loses what the model has already read, so it moves only for a stronger one."""
        self.assertEqual(await self.route(user(TASK)), SMALL)
        self.on_4090.update(slots_active=1)
        self.assertEqual(await self.route(user(TASK), *failed(3)), SMALL)
        self.assertIn("session_affinity", self.reason)

    async def test_it_does_not_wait_for_a_stronger_model_that_is_full(self):
        self.on_4090.update(available=False)
        m5 = await self.route(user(TASK))
        self.on_4090.update(available=True, warm_model=NANO, slots_total=1, slots_active=1)
        self.assertEqual(await self.route(user(TASK), *failed(3)), m5)
        self.on_4090.update(slots_active=0)
        self.assertEqual(await self.route(user(TASK), *failed(3)), NANO)

    async def test_it_does_not_go_where_it_could_not_be_answered(self):
        """The 4090 does not unload DeepSeek for another model, and a model that keeps failing gets no new work."""
        self.on_4090.update(available=False)
        m5 = await self.route(user(TASK))
        self.on_4090.update(available=True, warm_model="deepseek-v4.1-flash", slots_total=1)
        self.assertEqual(await self.route(user(TASK), *failed(3)), m5)
        self.on_4090.update(available=False)
        self.on_3080 = {"available": True, "model": "mistral5-3080", "loaded": True, "slots_total": 1, "slots_active": 0}
        with mock.patch.object(gateway, "_gateway_breaker_telemetry", return_value={"mistral5-3080": {"circuit_open": True}}):
            self.assertEqual(await self.route(user(TASK), *failed(3)), m5)
        self.assertEqual(await self.route(user(TASK), *failed(3)), "mistral5-3080")

    async def test_a_chat_on_a_strong_3080_model_does_not_go_back_to_a_weaker_one(self):
        self.on_4090.update(available=False)
        self.on_3080 = {"available": True, "model": "mistral5-3080", "loaded": True, "slots_total": 1, "slots_active": 0}
        self.difficulty[TASK] = "frontier"
        self.assertEqual(await self.route(user(TASK)), "mistral5-3080")
        self.on_4090.update(available=True)
        self.assertEqual(await self.route(user(TASK), SAID, user(OTHER_TASK)), "mistral5-3080")

    async def test_a_chat_sent_to_another_pc_goes_back_when_the_4090_is_idle(self):
        self.on_4090.update(available=False)
        self.assertNotEqual(await self.route(user(TASK)), SMALL)
        self.on_4090.update(available=True)
        self.assertEqual(await self.route(user(TASK), SAID, user(OTHER_TASK)), SMALL)

    async def test_it_does_not_go_to_deepseek_by_itself(self):
        await self.route(user(TASK))
        await self.route(user(TASK), *failed(3))
        self.on_4090.update(warm_model=NANO, slots_total=1)
        self.assertEqual(await self.route(user(TASK), *failed(9)), NANO)


if __name__ == "__main__":
    unittest.main()
