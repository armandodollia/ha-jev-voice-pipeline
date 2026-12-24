"""A model may write until it is done: the solver puts no limit on the length of a reply or on the time it takes."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest import mock

from tests import _test_env  # noqa: F401
from tests.served import ServedGateway, run_against, served_config

from gvs5h_local import gateway, presets, worker_agent

SOLVE = """
import os, tempfile
os.environ["GVS5H_WORKER_TOOLS"] = {tools!r}
from gvs5h_local.solver import solve_task
solve_task(task="Write out.py", workdir=tempfile.mkdtemp(), preset={preset!r}, output_files=["out.py"],
           verify_cmd="python3 -c 'assert False'", max_iters=2, timeout_s=20)
"""
TOKEN = b'data: {"choices": [{"index": 0, "delta": {"content": "x"}}]}\n'
KEEPALIVE = b": still queued\n"
DONE = b"data: [DONE]\n"


class _Clock:
    """Time that only moves when a line is read, so a slow reply takes no time to test."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class _Reply:
    headers = {"Content-Type": "text/event-stream"}

    def __init__(self, clock: _Clock, lines: list[bytes], seconds_per_line: float) -> None:
        self._clock, self._lines, self._step = clock, iter(lines), seconds_per_line

    def readline(self) -> bytes:
        self._clock.now += self._step
        return next(self._lines, b"")

    def close(self) -> None:
        pass


def _ask(call, lines: list[bytes] = [TOKEN, DONE], seconds_per_line: float = 0.0, **kwargs):
    """What `call` returns when the gateway answers with these lines, and the request it was sent."""
    sent, clock = [], _Clock()

    def answer(req, timeout=None):
        sent.append(json.loads(req.data))
        return _Reply(clock, lines, seconds_per_line)

    with mock.patch("urllib.request.urlopen", side_effect=answer), \
         mock.patch.object(gateway, "gateway_api_key", return_value="k"), \
         mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
         mock.patch.object(gateway.time, "monotonic", clock.monotonic), \
         mock.patch.object(gateway.time, "sleep"):
        out = call("deepseek-v4.1-flash", [{"role": "user", "content": "hi"}], attempts=1, judge=False, **kwargs)
    return (out["content"] if isinstance(out, dict) else out), sent[0]


class TestNoOutputCap(unittest.TestCase):
    calls = (gateway.gateway_chat, gateway.gateway_chat_stream)

    def test_no_solve_request_names_a_limit(self) -> None:
        for preset in ("solo", "team", "batch"):
            for tools in ("0", "python"):
                with self.subTest(preset=preset, tools=tools):
                    served = ServedGateway(served_config())
                    self.addCleanup(served.close)
                    proc, _ = run_against(served, SOLVE.format(preset=preset, tools=tools))
                    self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
                    self.assertTrue(served.requests)
                    self.assertEqual([r["max_tokens"] for r in served.requests if "max_tokens" in r], [])

    def test_a_limit_is_sent_only_when_the_caller_asks_for_one(self) -> None:
        for call in self.calls:
            with self.subTest(call=call.__name__):
                self.assertNotIn("max_tokens", _ask(call)[1])
                self.assertEqual(_ask(call, max_tokens=1024)[1]["max_tokens"], 1024)

    def test_a_reply_may_take_hours_while_it_keeps_coming(self) -> None:
        for call in self.calls:
            with self.subTest(call=call.__name__):
                self.assertEqual(_ask(call, [TOKEN] * 60 + [DONE], seconds_per_line=200)[0], "x" * 60)

    def test_a_reply_that_stopped_coming_is_given_up(self) -> None:
        lines = [TOKEN] + [KEEPALIVE] * 60 + [TOKEN, DONE]
        self.assertEqual(_ask(gateway.gateway_chat, lines, seconds_per_line=200)[0], "")
        with self.assertRaises(TimeoutError):
            _ask(gateway.gateway_chat_stream, lines, seconds_per_line=200)

    def test_only_a_named_limit_is_lowered_when_the_context_is_too_small(self) -> None:
        for limit, sent in ((None, [None]), (1024, [1024, 512, 256])):
            with self.subTest(limit=limit):
                asked = []

                def refuse(req, timeout=None):
                    asked.append(json.loads(req.data).get("max_tokens"))
                    raise urllib.error.HTTPError(req.full_url, 400, "", {}, io.BytesIO(b"maximum context exceeded"))

                with mock.patch("urllib.request.urlopen", side_effect=refuse), \
                     mock.patch.object(gateway, "gateway_api_key", return_value="k"), \
                     mock.patch.object(gateway, "_use_direct_local_splash", return_value=False):
                    self.assertEqual(gateway.gateway_chat("m", [{"role": "user", "content": "hi"}],
                                                          max_tokens=limit, attempts=3), "")
                    self.assertEqual(asked, sent)
                    asked.clear()
                    with self.assertRaises(RuntimeError):
                        gateway.gateway_chat_stream("m", [{"role": "user", "content": "hi"}],
                                                    max_tokens=limit, attempts=3)
                    self.assertEqual(asked, sent)

    def test_shipped_presets_hold_no_limit(self) -> None:
        cfg = json.loads(presets.BUNDLED_PRESETS_PATH.read_text(encoding="utf-8"))
        limits = [f"{name}.{key}" for name, p in cfg["presets"].items() for key in p
                  if key.endswith(("max_tokens", "total_tokens"))]
        self.assertEqual(limits, [])


class TestThinkingBudget(unittest.TestCase):
    """Thinking stays bounded, so that a long think always ends in an answer."""

    config = {"thinking_budgets": {"worker": {"high": 16384}}, "model_ctx": {"big": 1048576, "small": 16384}}

    def route(self, model: str, effort: str = "high") -> dict:
        with mock.patch.object(presets, "load_config", return_value=self.config):
            return presets.build_role_route(model, effort, "worker")

    def test_the_budget_of_the_role_and_effort_is_used(self) -> None:
        self.assertEqual(self.route("big"),
                         {"model": "big", "reasoning_effort": "high", "reasoning_budget_tokens": 16384})
        self.assertNotIn("reasoning_budget_tokens", self.route("big", "low"))

    def test_thinking_gets_at_most_half_of_a_small_context(self) -> None:
        self.assertEqual(self.route("small")["reasoning_budget_tokens"], 8192)

    def test_a_long_history_leaves_room_to_think_and_answer(self) -> None:
        system = {"role": "system", "content": "s"}
        history = [{"role": "user", "content": "word " * 60000}]
        with mock.patch.object(worker_agent, "load_config", return_value=self.config):
            kept = worker_agent._trim_worker_history("m", system, history, tool_specs=[], live_ctx=65536,
                                                     thinking_budget=16384)
        room = 65536 - worker_agent.est_prompt_tokens([system] + kept)
        self.assertGreaterEqual(room, 16384 + 8192)


if __name__ == "__main__":
    unittest.main()
