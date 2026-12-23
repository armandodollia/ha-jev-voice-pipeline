"""Tests for the optional Tier-2 decision-model thinking loop judge in gvs5h_local.loop_judge and gateway."""

from __future__ import annotations

import ast
import http.server
import json
import os
import random
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from gvs5h_local import gateway, loop_judge

WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
PARAGRAPH = (
    "Wait, the BYSETPOS rule applies after expansion, so I should filter the set first and then index into it. "
)
CIRCLES = "".join(
    random.Random(i).choice(
        (
            "Wait, maybe the rule says silent. ",
            "But the task says to answer. ",
            "Hmm, so which one wins? ",
            "Let me reconsider the rule. ",
        )
    )
    for i in range(1200)
)


def _prose_of_numbers(n: int) -> str:
    r = random.Random(7)
    return "".join(f"{r.choice(WORDS)} {r.getrandbits(64):x} " for _ in range(n // 15))[:n].ljust(n, ".")


def _sse_deltas(deltas: list[dict | str], *, finish_reason: str = "stop") -> list[str]:
    lines: list[str] = []
    for d in deltas:
        if isinstance(d, str):
            lines.append(d if d.endswith("\n") else d + "\n")
            continue
        lines.append("data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": None}]}) + "\n")
    lines.append("data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}) + "\n")
    lines.append("data: [DONE]\n")
    return lines


def _think(text: str, size: int = 80, *, empty_tool_calls: bool = False) -> list[dict]:
    out = []
    for i in range(0, len(text), size):
        d: dict = {"reasoning_content": text[i : i + size]}
        if empty_tool_calls:
            d["content"] = ""
            d["tool_calls"] = []
        out.append(d)
    return out


def _say(text: str, size: int = 80) -> list[dict]:
    return [{"content": text[i : i + size]} for i in range(0, len(text), size)]


class _SlowFakeSSEResponse:
    def __init__(self, lines: list[str], *, delay_s: float = 0.0005, status: int = 200) -> None:
        self._lines = [ln.encode("utf-8") for ln in lines]
        self._idx = 0
        self._delay_s = delay_s
        self.status = status
        self.headers = {"Content-Type": "text/event-stream"}
        self.closed = False

    def readline(self) -> bytes:
        if self.closed or self._idx >= len(self._lines):
            return b""
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        ln = self._lines[self._idx]
        self._idx += 1
        return ln

    def close(self) -> None:
        self.closed = True


class TestLoopJudgeHelpers(unittest.TestCase):
    def test_question_matches_gateway_loop_guard_contract(self) -> None:
        q = loop_judge.question("sample thinking")
        self.assertEqual(q["model"], "jev-decision")
        self.assertEqual(
            q["instructions"],
            "The context is the last part of what a language model wrote while it works on a task.",
        )
        self.assertEqual(q["contexts"], ["sample thinking"])
        self.assertEqual(q["schema"]["new_info"]["type"], "boolean")
        self.assertEqual(q["schema"]["state"]["type"], "enum")
        self.assertEqual(
            q["schema"]["state"]["choices"],
            ["going in circles", "making progress", "repeating the same text", "writing code, data or edits"],
        )

    def test_is_stuck_thresholds_and_malformed_inputs(self) -> None:
        def ans(new_v, p_new, state_v, p_state):
            return {
                "results": [
                    {
                        "fields": {
                            "new_info": {"value": new_v, "probability": p_new},
                            "state": {"value": state_v, "probability": p_state},
                        }
                    }
                ]
            }

        self.assertTrue(loop_judge.is_stuck(ans(False, 0.97, "going in circles", 0.90)))
        self.assertTrue(loop_judge.is_stuck(ans(False, 0.85, "going in circles", 0.85)))
        for nope in (
            ans(False, 0.97, "going in circles", 0.84),
            ans(False, 0.84, "going in circles", 0.97),
            ans(True, 0.99, "going in circles", 0.99),
            ans(False, 0.99, "repeating the same text", 0.99),
            ans(False, 0.99, "making progress", 0.99),
            ans(False, 0.99, "writing code, data or edits", 0.99),
            ans(False, True, "going in circles", 0.99),
            {},
            {"results": []},
            {"error": "boom"},
            [],
            None,
        ):
            self.assertFalse(loop_judge.is_stuck(nope), f"unexpected True for {nope!r}")

    def test_off_unless_the_presets_or_the_environment_turn_it_on(self) -> None:
        for env, shared, direct, expected in (
            ("", None, False, False),
            ("", True, False, True),
            ("", "yes", False, False),
            ("0", True, False, False),
            ("off", True, False, False),
            ("1", None, False, True),
            ("1", True, True, False),
        ):
            with self.subTest(env=env, shared=shared, direct=direct), \
                 mock.patch.dict(os.environ, {"GVS5H_LOOP_JUDGE": env}), \
                 mock.patch.object(gateway, "load_config", return_value={"loop_judge": shared}), \
                 mock.patch.object(gateway, "_use_direct_local_splash", return_value=direct):
                self.assertIs(gateway.loop_judge_enabled(), expected)

    def test_same_question_and_limits_as_the_gateway(self) -> None:
        guard_path = Path(__file__).resolve().parents[2] / "scripts" / "loop_guard.py"
        if not guard_path.is_file():
            self.skipTest("the gateway is not next to this copy of the solver")
        guard = ast.parse(guard_path.read_text(encoding="utf-8"))
        limits = {}
        for node in guard.body:
            if isinstance(node, ast.Assign):
                names = node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else node.targets
                values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
                limits.update({n.id: v.value for n, v in zip(names, values)
                               if isinstance(n, ast.Name) and isinstance(v, ast.Constant)})
        for name in ("WINDOW", "DENSE", "LONG", "EVERY", "AGAIN", "SURE", "CIRCLES"):
            self.assertEqual(getattr(loop_judge, name), limits[name], name)
        scope = {"CIRCLES": limits["CIRCLES"]}
        ask = next(n for n in guard.body if isinstance(n, ast.FunctionDef) and n.name == "question")
        exec(compile(ast.Module([ask], []), str(guard_path), "exec"), scope)
        self.assertEqual(loop_judge.question("text"), scope["question"]("text"))


class TestLoopJudgeStreamingBehavior(unittest.TestCase):
    def _make_judge(self, *verdicts, wait_s: float = 0.0):
        queue = list(verdicts)
        asked: list[str] = []

        def _judge(text: str) -> bool:
            asked.append(text)
            if wait_s > 0:
                time.sleep(wait_s)
            v = queue.pop(0) if queue else False
            if isinstance(v, BaseException):
                raise v
            return bool(v)

        return _judge, asked

    def _run_chat(self, replies: list[list[str]], *, judge, delay_s: float = 0.0005, attempts: int = 2, run_id: str | None = "run-1"):
        sent_bodies: list[dict] = []
        sent_headers: list[dict] = []
        resps = [_SlowFakeSSEResponse(r, delay_s=delay_s) for r in replies]
        idx = {"i": 0}

        def fake_urlopen(req, timeout=None):
            sent_bodies.append(json.loads(req.data.decode("utf-8")))
            sent_headers.append(dict(req.header_items()))
            r = resps[idx["i"]]
            idx["i"] += 1
            return r

        meta: dict = {}
        with mock.patch.object(gateway, "gateway_api_key", return_value="test-key"), \
             mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = gateway.gateway_chat(
                "mistral5-nano",
                [{"role": "user", "content": "solve"}],
                temperature=0.2,
                attempts=attempts,
                run_id=run_id,
                meta=meta,
                judge=judge,
            )
        return out, meta, sent_bodies, sent_headers, resps

    def test_circling_thoughts_stopped_after_two_yeses_and_retried_in_gateway_chat(self) -> None:
        judge, asked = self._make_judge(True, True)
        r1 = _sse_deltas([*_think(CIRCLES, empty_tool_calls=True), *_say("late answer")])
        r2 = _sse_deltas([*_think("short thought"), *_say("the answer")])
        out, meta, bodies, headers, resps = self._run_chat([r1, r2], judge=judge)
        self.assertEqual(out, "the answer")
        self.assertEqual(len(bodies), 2)
        self.assertEqual(len(asked), 2)
        self.assertTrue(all(len(t) == loop_judge.WINDOW for t in asked))
        self.assertTrue(resps[0].closed)
        self.assertEqual(bodies[0]["temperature"], 0.2)
        self.assertGreaterEqual(bodies[1]["temperature"], 0.9)
        self.assertGreaterEqual(bodies[1].get("presence_penalty", 0.0), 0.5)
        self.assertTrue(meta.get("loop_detected"))
        self.assertIn("reasoning_judge", meta.get("loop_detail", ""))
        self.assertEqual(headers[0].get("X-gvs5h-run-id"), "run-1")

    def test_circling_thoughts_in_gateway_chat_stream_auto_retries_when_unemitted(self) -> None:
        judge, asked = self._make_judge(True, True)
        r1 = _sse_deltas([*_think(CIRCLES), *_say("late answer")])
        r2 = _sse_deltas([*_think("fresh"), *_say("clean answer")])
        bodies: list[dict] = []
        resps = [_SlowFakeSSEResponse(r1), _SlowFakeSSEResponse(r2)]
        idx = {"i": 0}

        def fake_urlopen(req, timeout=None):
            bodies.append(json.loads(req.data.decode("utf-8")))
            r = resps[idx["i"]]
            idx["i"] += 1
            return r

        with mock.patch.object(gateway, "gateway_api_key", return_value="test-key"), \
             mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = gateway.gateway_chat_stream(
                "mistral5-nano",
                [{"role": "user", "content": "solve"}],
                temperature=0.2,
                attempts=2,
                run_id="run-stream-1",
                judge=judge,
            )
        self.assertEqual(res["content"], "clean answer")
        self.assertFalse(res["loop_detected"])
        self.assertEqual(len(bodies), 2)
        self.assertEqual(len(asked), 2)
        self.assertGreaterEqual(bodies[1]["temperature"], 0.9)

    def test_exact_repetition_in_gateway_chat_stream_is_reported_as_before(self) -> None:
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(req)
            return _SlowFakeSSEResponse(_sse_deltas(_think(PARAGRAPH * 60)), delay_s=0.0)

        with mock.patch.object(gateway, "gateway_api_key", return_value="test-key"), \
             mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = gateway.gateway_chat_stream("mistral5-nano", [{"role": "user", "content": "solve"}], attempts=2)
        self.assertEqual(len(calls), 1)
        self.assertTrue(res["loop_detected"])

    def test_circling_thoughts_in_gateway_chat_stream_with_callbacks_reports_loop_without_double_retry(self) -> None:
        judge, asked = self._make_judge(True, True)
        r1 = _sse_deltas([*_think(CIRCLES), *_say("late answer")])
        thought_chunks: list[str] = []
        content_chunks: list[str] = []
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            return _SlowFakeSSEResponse(r1)

        with mock.patch.object(gateway, "gateway_api_key", return_value="test-key"), \
             mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = gateway.gateway_chat_stream(
                "mistral5-nano",
                [{"role": "user", "content": "solve"}],
                attempts=2,
                on_reasoning_delta=thought_chunks.append,
                on_content_delta=content_chunks.append,
                judge=judge,
            )
        self.assertEqual(calls["n"], 1)
        self.assertEqual(len(asked), 2)
        self.assertTrue(res["loop_detected"])
        self.assertEqual(res["finish_reason"], "repetition_loop")
        self.assertIn("reasoning_judge", res["loop_detail"])
        self.assertEqual(content_chunks, [])

    def test_one_yes_or_errors_change_nothing(self) -> None:
        for verdicts in (
            (True, False, True, False),
            (TimeoutError("late"), OSError("down")),
            (True, RuntimeError("500"), True),
            (),
        ):
            with self.subTest(verdicts=verdicts):
                judge, asked = self._make_judge(*verdicts)
                r1 = _sse_deltas([*_think(CIRCLES), *_say("late answer")])
                out, meta, bodies, _, _ = self._run_chat([r1], judge=judge)
                self.assertEqual(out, "late answer")
                self.assertEqual(len(bodies), 1)
                self.assertFalse(meta.get("loop_detected", False))
                self.assertTrue(asked)

    def test_never_judges_answers_or_ordinary_varied_thinking(self) -> None:
        varied = _prose_of_numbers(40000)
        for deltas in (
            [*_think(varied), *_say("ok")],
            [*_think("hm"), *_say(CIRCLES)],
            [*_say("short")],
        ):
            judge, asked = self._make_judge(True, True)
            out, meta, bodies, _, _ = self._run_chat([_sse_deltas(deltas)], judge=judge, delay_s=0.0)
            self.assertEqual(asked, [])
            self.assertEqual(len(bodies), 1)
            self.assertFalse(meta.get("loop_detected", False))
            self.assertTrue(out)

    def test_the_try_after_a_yes_is_not_judged_even_with_another_one_left(self) -> None:
        circling = _sse_deltas([*_think(CIRCLES), *_say("the answer")])
        for ask in (gateway.gateway_chat, gateway.gateway_chat_stream):
            judge, asked = self._make_judge(True, True, True, True)
            with self.subTest(ask=ask.__name__), \
                 mock.patch.object(gateway, "gateway_api_key", return_value="k"), \
                 mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
                 mock.patch.object(gateway, "_has_local_splash", return_value=False), \
                 mock.patch.object(gateway, "_sleep_cancellable", return_value=False), \
                 mock.patch("urllib.request.urlopen", side_effect=[_SlowFakeSSEResponse(circling) for _ in range(3)]) as opened:
                got = ask("mistral5-nano", [{"role": "user", "content": "solve"}], attempts=3, judge=judge)
                self.assertEqual(got if isinstance(got, str) else got["content"], "the answer")
                self.assertEqual((len(asked), opened.call_count), (2, 2))

    def test_the_last_attempt_is_not_judged(self) -> None:
        """There a yes would cost the answer."""
        reply = _sse_deltas([*_think(CIRCLES), *_say("the answer")])
        for ask in (gateway.gateway_chat, gateway.gateway_chat_stream):
            judge, asked = self._make_judge(True, True)
            with self.subTest(ask=ask.__name__), \
                 mock.patch.object(gateway, "gateway_api_key", return_value="k"), \
                 mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
                 mock.patch.object(gateway, "_has_local_splash", return_value=False), \
                 mock.patch.object(gateway, "_sleep_cancellable", return_value=False), \
                 mock.patch("urllib.request.urlopen", side_effect=[ConnectionResetError(), _SlowFakeSSEResponse(reply)]):
                got = ask("mistral5-nano", [{"role": "user", "content": "solve"}], attempts=2, judge=judge)
                self.assertEqual(got if isinstance(got, str) else got["content"], "the answer")
                self.assertEqual(asked, [])

    def test_long_thinking_checked_periodically_every_25k(self) -> None:
        n = 120000
        judge, asked = self._make_judge()
        deltas = [*_think(_prose_of_numbers(n), size=400), *_say("done")]
        out, _, _, _, _ = self._run_chat([_sse_deltas(deltas)], judge=judge, delay_s=0.0002)
        self.assertEqual(out, "done")
        expected = 1 + (n - loop_judge.LONG) // loop_judge.EVERY
        self.assertEqual(len(asked), expected)

    def test_the_gateway_says_how_often_its_judge_wants_to_look(self) -> None:
        text = _prose_of_numbers(40000)
        for every, looks in ((8000, 5), (None, 0), ("8000", 0), (True, 0), (0, 0), (-8000, 0)):
            with self.subTest(every=every), mock.patch.object(
                gateway, "load_config", return_value={"loop_judge": True, "loop_judge_every": every}
            ), mock.patch.object(gateway, "judge_thinking_via_gateway", return_value=False) as judge:
                watch = gateway._make_thinking_watch(None, is_direct=False, may_retry=True)
                for at in range(0, len(text), 400):
                    watch.feed_reasoning(text[at : at + 400])
                    time.sleep(0.0005)
                self.assertEqual(judge.call_count, looks)

    def test_second_try_is_never_judged(self) -> None:
        judge, asked = self._make_judge(True, True, True, True)
        verbatim_loop = _sse_deltas(_think(PARAGRAPH * 60))
        second = _sse_deltas([*_think(CIRCLES), *_say("second answer")])
        out, _, bodies, _, _ = self._run_chat([verbatim_loop, second], judge=judge, attempts=2)
        self.assertEqual(out, "second answer")
        self.assertEqual(len(bodies), 2)
        self.assertEqual(asked, [])

    def test_late_second_yes_ignored_when_answer_or_finish_arrives(self) -> None:
        for tail_event in (
            {"content": "the answer"},
            None,
        ):
            with self.subTest(tail_event=tail_event):
                judge, asked = self._make_judge(True, True)
                events: list[dict] = [
                    {"reasoning_content": CIRCLES[:7000]},
                    {"reasoning_content": "a"},
                    {"reasoning_content": CIRCLES[7000:11000]},
                ]
                if tail_event is not None:
                    events.append(tail_event)
                lines = _sse_deltas(events, finish_reason="stop")
                out, meta, bodies, _, _ = self._run_chat([lines], judge=judge, delay_s=0.02)
                self.assertEqual(len(bodies), 1)
                self.assertEqual(len(asked), 2)
                self.assertFalse(meta.get("loop_detected", False))
                if tail_event is not None:
                    self.assertEqual(out, "the answer")

    def test_stream_never_waits_for_slow_judge(self) -> None:
        judge, asked = self._make_judge(True, True, wait_s=30.0)
        r1 = _sse_deltas([*_think(CIRCLES[:8000]), *_say("fast answer")])
        t0 = time.monotonic()
        out, meta, bodies, _, _ = self._run_chat([r1], judge=judge, delay_s=0.0002)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0)
        self.assertEqual(out, "fast answer")
        self.assertEqual(len(bodies), 1)
        self.assertEqual(len(asked), 1)
        self.assertFalse(meta.get("loop_detected", False))

    def test_the_gateway_is_told_that_its_guard_is_not_needed(self) -> None:
        """Else both would judge the same thinking."""
        _, _, _, headers, _ = self._run_chat([_sse_deltas(_say("ok"))], judge=None, run_id=None)
        with mock.patch.object(gateway, "gateway_api_key", return_value="k"), \
             mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
             mock.patch("urllib.request.urlopen", return_value=_SlowFakeSSEResponse(_sse_deltas(_say("ok")))) as sent:
            gateway.gateway_chat_stream("mistral5-nano", [{"role": "user", "content": "x"}])
        for got in (headers[0], dict(sent.call_args.args[0].header_items())):
            self.assertEqual(got.get("X-gvs5h-loop-guard"), "client")


class TestLoopJudgeOverRealHTTP(unittest.TestCase):
    def _start_server(self, decision_handler):
        recorded: list[tuple[str, dict, dict]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                recorded.append((self.path, hdrs, body))
                status, payload = decision_handler(self.path, hdrs, body)
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        return f"http://127.0.0.1:{srv.server_address[1]}/v1", recorded

    def test_http_decision_200_stuck_and_500_no_and_headers(self) -> None:
        mode = {"status": 200}

        def handle(_path, _hdrs, _body):
            if mode["status"] != 200:
                return mode["status"], {"error": "decision offline"}
            return 200, {
                "results": [
                    {
                        "fields": {
                            "new_info": {"value": False, "probability": 0.94},
                            "state": {"value": "going in circles", "probability": 0.91},
                        }
                    }
                ]
            }

        base, recorded = self._start_server(handle)
        loopback_opener = urllib.request.build_opener()
        with mock.patch.dict(os.environ, {"GVS5H_GATEWAY_BASE": base, "GVS5H_GATEWAY_KEY": "secret-k"}, clear=False), \
             mock.patch.object(gateway, "_use_direct_local_splash", return_value=False), \
             mock.patch("urllib.request.urlopen", side_effect=loopback_opener.open):
            self.assertTrue(gateway.judge_thinking_via_gateway("circling text", timeout=2.0))
            mode["status"] = 500
            self.assertFalse(gateway.judge_thinking_via_gateway("circling text", timeout=2.0))

        self.assertEqual(len(recorded), 2)
        path, hdrs, body = recorded[0]
        self.assertEqual(path, "/v1/decision")
        self.assertEqual(hdrs.get("authorization"), "Bearer secret-k")
        self.assertEqual(hdrs.get("x-gateway-forwarded"), "1")
        self.assertEqual(body["model"], "jev-decision")
        self.assertEqual(body["contexts"], ["circling text"])

    def test_one_question_at_a_time(self) -> None:
        release, arrived = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def handle(_path, _hdrs, _body):
            arrived.set()
            release.wait(10.0)
            return 200, {"results": []}

        base, recorded = self._start_server(handle)
        with mock.patch.dict(os.environ, {"GVS5H_GATEWAY_BASE": base, "GVS5H_GATEWAY_KEY": "secret-k"}), \
             mock.patch("urllib.request.urlopen", side_effect=urllib.request.build_opener().open):
            first = threading.Thread(target=gateway.judge_thinking_via_gateway, args=("one",), kwargs={"timeout": 10.0})
            first.start()
            self.assertTrue(arrived.wait(5.0))
            self.assertFalse(gateway.judge_thinking_via_gateway("two"))
            self.assertEqual(len(recorded), 1)
            release.set()
            first.join(5.0)
            self.assertFalse(gateway.judge_thinking_via_gateway("three"))
        self.assertEqual([body["contexts"] for _, _, body in recorded], [["one"], ["three"]])

    def test_a_late_yes_is_a_no_but_the_question_is_not_cut_off(self) -> None:
        """PS5LM can crash when a request to it is cut off."""
        yes = {"new_info": {"value": False, "probability": 0.94}, "state": {"value": "going in circles", "probability": 0.91}}

        def handle(_path, _hdrs, _body):
            time.sleep(0.4)
            return 200, {"results": [{"fields": yes}]}

        base, _ = self._start_server(handle)
        with mock.patch.dict(os.environ, {"GVS5H_GATEWAY_BASE": base, "GVS5H_GATEWAY_KEY": "secret-k"}), \
             mock.patch("urllib.request.urlopen", side_effect=urllib.request.build_opener().open):
            for seconds, stuck in ((0.1, False), (5.0, True)):
                asked = time.monotonic()
                self.assertIs(gateway.judge_thinking_via_gateway("one", timeout=seconds), stuck)
                self.assertGreaterEqual(time.monotonic() - asked, 0.4)


if __name__ == "__main__":
    unittest.main()
