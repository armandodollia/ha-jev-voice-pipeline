"""A model that repeats itself without end is stopped and asked again. Every other reply passes through unchanged."""
import asyncio
import gc
import itertools
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from aiohttp import ClientSession, ServerDisconnectedError, web
    from aiohttp.test_utils import TestServer
except ImportError as e:  # needs aiohttp, which only the control plane venv has
    loop_guard, SKIP = None, f"not importable: {e}"
else:
    import loop_guard
    SKIP = ""

PARAGRAPH = "Wait, the BYSETPOS rule applies after expansion, so I should filter the set first and then index into it. "
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()


def prose(n, seed=1):
    r = random.Random(seed)
    text = ""
    while len(text) < n:
        text += r.choice(WORDS) + (".\n" if r.random() < 0.1 else " ")
    return text


def prose_of_numbers(n):
    """Text without repeats, which does not compress well."""
    r = random.Random(7)
    return "".join(f"{r.choice(WORDS)} {r.getrandbits(64):x} " for _ in range(n // 15))[:n].ljust(n, ".")


# The same few thoughts in a new order each time: never an exact loop, but nothing new either.
CIRCLES = "".join(random.Random(i).choice(("Wait, maybe the rule says silent. ", "But the task says to answer. ", "Hmm, so which one wins? ",
                                           "Let me reconsider the rule. ")) for i in range(1200))


@unittest.skipIf(loop_guard is None, SKIP)
class RepeatingTail(unittest.TestCase):
    def tripped(self, text, limit):
        return loop_guard.repeats(text, limit)

    def test_loops_of_every_length(self):
        for unit in ("<", "ab", "\n\n<", "I should check. ", PARAGRAPH, prose(700), prose(1900)):
            for limit in (loop_guard.THINKING, loop_guard.ANSWER):
                with self.subTest(period=len(unit), limit=limit):
                    loop = unit * (max(limit, 4 * len(unit)) // len(unit) + 2)
                    self.assertTrue(self.tripped(prose(5000) + loop, limit))
                    self.assertTrue(self.tripped(prose(5000) + loop + unit[: len(unit) // 2], limit))

    def test_ordinary_text_and_short_repeats(self):
        for text in (prose(40000), PARAGRAPH * 3, prose(3000) + PARAGRAPH * 10 + prose(300), "", "x"):
            for limit in (loop_guard.THINKING, loop_guard.ANSWER):
                self.assertFalse(self.tripped(text, limit))

    def test_answers_may_hold_long_tables(self):
        ff = "    " + "0xFF, " * 16 + "\n"
        ones = "[" + "1, " * 27 + "1],\n"
        csv = "".join(f"{i},east,{'the upstream service returned an unexpected status code 503 here'}\n" for i in range(400))
        for text in (ff * 64, ones * 27, "| - | - |\n" * 500, "null, " * 1000, "-" * 5000, csv, prose(3000) * 6):
            self.assertFalse(self.tripped(text, loop_guard.ANSWER))

    def test_rows_that_differ_are_never_a_loop(self):
        rows = "".join(f"{i:06d}: the same sixty four character suffix on every single row of the table\n" for i in range(2000))
        self.assertFalse(self.tripped(rows, loop_guard.THINKING))


class Engine:
    """Plays back scripted replies. Each is a list of deltas, or a web.Response."""

    def __init__(self, *replies):
        self.replies, self.bodies, self.cut = list(replies), [], 0

    async def chat(self, request):
        self.bodies.append(await request.json())
        reply = self.replies.pop(0)
        if isinstance(reply, web.Response):
            return reply
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await out.prepare(request)
        n = len(self.bodies)
        head = {"id": f"c{n}", "object": "chat.completion.chunk", "created": n, "model": "m"}
        finish = "stop"
        try:
            for d in reply:
                await asyncio.sleep(0.005 if isinstance(reply, Raw) else 0.0005)      # like a model, one piece at a time
                if isinstance(d, bytes):
                    await out.write(d)
                    continue
                if "tool_calls" in d:
                    finish = "tool_calls"
                await out.write(b"data: " + json.dumps({**head, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}).encode() + b"\n\n")
            if isinstance(reply, Raw):
                return out
            await out.write(b"data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "timings": {"predicted_per_second": 5}}).encode() + b"\n\n")
            await out.write(b"data: " + json.dumps({**head, "choices": [], "usage": {"completion_tokens": 7}}).encode() + b"\n\ndata: [DONE]\n\n")
        except ConnectionResetError:
            self.cut += 1
            raise
        return out


class Raw(list):
    """Pieces of a stream as they come over the wire, with nothing after them."""


def think(text, size=40):
    return [{"reasoning_content": text[i:i + size]} for i in range(0, len(text), size)]


def say(text, size=40):
    return [{"content": text[i:i + size]} for i in range(0, len(text), size)]


LOOP = PARAGRAPH * 400
GOOD = [{"role": "assistant", "content": ""}, *think("short thought"), *say("the answer")]


@unittest.skipIf(loop_guard is None, SKIP)
class Guard(unittest.IsolatedAsyncioTestCase):
    async def ask(self, *replies, retry=lambda b: {**b, "temperature": 0.9}, judge=None, judge_every=None, **body):
        self.engine = Engine(*replies)
        app = web.Application()
        app.router.add_post("/", self.engine.chat)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.body = {"model": "m", "messages": [], **body}
        self.loops = []
        async with ClientSession() as session:
            send = lambda b: session.post(server.make_url("/"), json=b)
            guard = loop_guard.LoopGuard(self.body, send, retry, self.loops.append, judge, judge_every)
            async with send(guard.body) as up:
                if body.get("stream"):
                    return b"".join([c async for c in guard.chunks(up)]).decode()
                return await guard.read(up)

    @staticmethod
    def events(text):
        """What a strict client reads: every data line must hold valid JSON."""
        out = [line[6:] for event in text.split("\n\n") for line in event.split("\n") if line.startswith("data: ")]
        assert out[-1] == "[DONE]", out[-1]
        return [json.loads(x) for x in out[:-1]]

    def joined(self, text, key):
        return "".join((e["choices"][0]["delta"].get(key) or "") for e in self.events(text) if e.get("choices"))

    def finish(self, text):
        return [e["choices"][0].get("finish_reason") for e in self.events(text) if e.get("choices") and e["choices"][0].get("finish_reason")]

    # --- plain replies ---

    async def test_plain_reply_has_the_shape_the_engine_gives(self):
        status, kind, data = await self.ask([{"role": "assistant", "content": ""}, *think("hm"), *say("the answer", 4)])
        self.assertEqual((status, kind), (200, "application/json"))
        self.assertEqual(json.loads(data), {
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m", "timings": {"predicted_per_second": 5}, "usage": {"completion_tokens": 7},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "the answer", "reasoning_content": "hm"}}]})
        self.assertEqual((self.engine.bodies[0]["stream"], self.engine.bodies[0]["stream_options"]), (True, {"include_usage": True}))
        self.assertNotIn("stream", self.body)

    async def test_a_stream_with_more_than_text_is_replaced_by_the_engines_own_plain_reply(self):
        """Only the engine knows what a plain reply looks like after an error, or with parts that are not text."""
        call = {"index": 0, "id": "a", "function": {"name": "f", "arguments": '{"x'}}
        for odd in ({"tool_calls": [call]}, {"annotations": [{"url": "x"}]}, {"x": {"k": 1}}, b'data: {"error": {"message": "too long"}}\n\n',
                    b'data: {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}\n\n',
                    b'data: {"choices": [{"index": 1, "delta": {"content": "second"}}]}\n\n',
                    b'data: {"choices": [{"index": 0, "delta": {"content": "a"}}, {"index": 1, "delta": {"content": "b"}}]}\n\n',
                    b'data: {"choices": [{"index": 0, "delta": {"content": "a"}, "logprobs": {"content": [{"token": "a"}]}}]}\n\n',
                    b'data: {"choices": [{"in\n\n', b'data: {"choices": [{"in\ndata: {"choices": []}\n\n',
                    b'data: ["x"]\n\n', b'data: {"choices": ["x"]}\n\n', b'data: {"choices": [{"delta": "x"}]}\n\n', b'data: {"choices": "x"}\n\n',
                    b'event: error\ndata: {"message": "too long"}\n\n', b'{"error": "no event at all"}\n',
                    b'data: {"object": "error", "type": "BadRequestError", "message": "too long", "code": 400}\n\n',
                    b'data: {"choices": [], "object": "error"}\n\n', b'data: {"detail": "too long"}\n\n',
                    b'data: {"choices": [{"index": 0, "text": "hello"}]}\n\n', {"error": "out of memory"},
                    b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "error"}]}\n\n'):
            for status in (200, 400, 503):
                got = await self.ask([*think("a"), odd], web.json_response({"own": "reply"}, status=status))
                self.assertEqual((got[0], got[1], json.loads(got[2])), (status, "application/json", {"own": "reply"}), odd)
                self.assertEqual(self.engine.bodies[1], self.body)

    async def test_data_may_be_spread_over_several_lines(self):
        for event in (b'data: {"choices": [{"index": 0,\ndata: "delta": {"content": "on two lines"}}]}\n\n', b'data:\ndata: {"choices": [{"delta": {"content": "on two lines"}}]}\n\n'):
            got = await self.ask([event])
            self.assertEqual((len(self.engine.bodies), json.loads(got[2])["choices"][0]["message"]["content"]), (1, "on two lines"))

    async def test_a_stream_that_never_says_how_it_ended_is_not_trusted(self):
        half = b'data: {"choices": [{"index": 0, "delta": {"content": "half"}}]}\n\n'
        for body in (b"data: [DONE]\n\n", half, half + b"data: [DONE]\n\n", b""):
            end = web.Response(body=body, content_type="text/event-stream")
            got = await self.ask(end, web.json_response({"own": "reply"}, status=400))
            self.assertEqual((got[0], json.loads(got[2])), (400, {"own": "reply"}), body)

    async def test_what_is_neither_a_stream_nor_a_whole_reply_is_not_trusted(self):
        whole = json.dumps({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]})
        for text, kind in ((f"data: {whole}\n\n", "text/plain"), (f"{whole}\n", "application/x-ndjson"), (whole, "application/json"),
                           ('{"error": "unsupported stream_options"}', "application/json"), ("[]", "application/json"), ("", "application/json")):
            got = await self.ask(web.Response(text=text, content_type=kind), web.json_response({"own": "reply"}))
            self.assertEqual((got[1], json.loads(got[2]), self.engine.bodies[1]), ("application/json", {"own": "reply"}, self.body), kind)

    async def test_an_engine_that_cannot_stream_gets_the_request_as_it_was(self):
        for status in (400, 422, 500, 501):
            got = await self.ask(web.json_response({"error": "unsupported stream_options"}, status=status), web.json_response({"own": "reply"}))
            self.assertEqual((got[0], json.loads(got[2]), self.engine.bodies[1]), (200, {"own": "reply"}, self.body))

    async def test_a_refusal_that_has_nothing_to_do_with_streaming_is_final(self):
        for status in (401, 403, 404, 429):
            for kind in ("application/json", "application/problem+json", "text/plain"):
                got = await self.ask(web.Response(text="no", status=status, content_type=kind))
                self.assertEqual((*got, len(self.engine.bodies)), (status, kind, b"no", 1))

    async def rebuilt(self, *events, end=b"data: [DONE]\n\n"):
        lines = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        reply = web.Response(body=lines + end, content_type="text/event-stream")
        status, _, data = await self.ask(reply)
        self.assertEqual(status, 200)
        return json.loads(data)

    async def test_plain_reply_from_engines_that_stream_in_their_own_way(self):
        def event(finish=None, **delta):
            return {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        with self.subTest("empty values never replace real ones"):
            got = await self.rebuilt({**event(role="assistant", content="hi", annotations=[]), "usage": {"n": 7}},
                                     {**event("stop", role="", content=""), "model": "", "usage": {}}, event(""))
            choice = got["choices"][0]
            self.assertEqual((got["model"], got["usage"], choice["finish_reason"], choice["message"]), (
                "m", {"n": 7}, "stop", {"role": "assistant", "content": "hi"}))
        with self.subTest("a later part of the usage adds to the earlier one"):
            got = await self.rebuilt({**event(content="hi"), "usage": {"prompt": 3, "details": {"cached": 1}}},
                                     {**event("stop"), "usage": {"completion": 7, "details": {"thinking": 2}}})
            self.assertEqual(got["usage"], {"prompt": 3, "completion": 7, "details": {"cached": 1, "thinking": 2}})
        with self.subTest("comments and event names"):
            got = await self.rebuilt(event(content="hi"), end=b": ping\n\nid: 4\nretry: 5\nevent: message\ndata: " + json.dumps(event("stop")).encode() + b"\n\ndata:[DONE]\n\n")
            self.assertEqual(got["choices"][0]["message"]["content"], "hi")
        with self.subTest("no line end after the last event"):
            got = await self.rebuilt(event(content="hi"), end=b"data: " + json.dumps(event("stop")).encode())
            self.assertEqual((got["choices"][0]["finish_reason"], got["choices"][0]["message"]["content"]), ("stop", "hi"))
        with self.subTest("other words for a proper end"):
            for end in ("eos", "eos_token", "stop_sequence"):
                self.assertEqual((await self.rebuilt(event(end, content="hi")))["choices"][0]["finish_reason"], end)
        with self.subTest("half an emoji"):
            self.assertEqual((await self.rebuilt(event("stop", content="\ud83d")))["choices"][0]["message"]["content"], "\ud83d")
            text = await self.ask([*think(CIRCLES[:9000] + "\ud83d"), *say("x")], judge=self.judge(), stream=True)
            self.assertEqual(self.joined(text, "content"), "x")

    async def test_plain_text_reply_and_empty_reply(self):
        for deltas, content in ((GOOD, "the answer"), ([{"role": "assistant", "content": ""}, *think("hm")], None), ([{"role": "assistant"}], None)):
            _, _, data = await self.ask(deltas)
            self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], content)

    async def test_plain_loop_is_asked_again(self):
        for first in (think(LOOP), say(LOOP)):
            status, _, data = await self.ask(first, GOOD)
            reply = json.loads(data)
            self.assertEqual((status, reply["id"], reply["choices"][0]["message"]["content"]), (200, "c2", "the answer"))
            self.assertNotIn("Wait", data.decode())
            self.assertEqual([b.get("temperature") for b in self.engine.bodies], [None, 0.9])
            self.assertEqual(len(self.loops), 1)

    async def test_an_engine_with_one_slot_is_free_again_for_the_second_try(self):
        class OneSlot(Engine):
            slot = asyncio.Lock()

            async def chat(self, request):
                await asyncio.wait_for(self.slot.acquire(), 1)
                try:
                    return await super().chat(request)
                finally:
                    self.slot.release()
        with mock.patch(f"{__name__}.Engine", OneSlot):
            forever = think(PARAGRAPH * 40000)
            _, _, data = await self.ask(forever, GOOD)
            self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "the answer")
            text = await self.ask(forever, GOOD, stream=True)
            self.assertEqual(self.joined(text, "content"), "the answer")

    async def test_plain_loop_twice_is_reported_as_cut_off(self):
        for second in (think(LOOP), web.json_response({"error": "busy"}, status=503), [b'data: {"error": {"message": "out of memory"}}\n\n']):
            status, _, data = await self.ask(think(LOOP), second)
            choice = json.loads(data)["choices"][0]
            self.assertEqual((status, choice["finish_reason"], choice["message"]["content"]), (200, "length", None))
            self.assertEqual(len(self.engine.bodies), 2)

    async def test_a_second_try_that_only_loops_after_its_answer_is_kept(self):
        _, _, data = await self.ask(think(LOOP), [*say("The answer is 42. "), *say(LOOP)])
        reply = json.loads(data)
        self.assertEqual((reply["id"], reply["choices"][0]["finish_reason"]), ("c2", "length"))
        self.assertTrue(reply["choices"][0]["message"]["content"].startswith("The answer is 42. "))

    async def test_how_the_engine_cuts_its_stream_into_pieces_makes_no_difference(self):
        def event(text):
            return b"data: " + json.dumps({"id": "c2", "choices": [{"index": 0, "delta": {"content": text}}]}).encode() + b"\n\n"
        for second in (event("useful. ") + event(LOOP), (event("useful. ") + event(LOOP)).rstrip(b"\n")):
            for stream in (False, True):
                got = await self.ask(think(LOOP), web.Response(body=second, content_type="text/event-stream"), stream=stream)
                if stream:
                    self.assertTrue(self.joined(got, "content").startswith("useful. "))
                    self.assertEqual(self.finish(got), ["length"])
                else:
                    choice = json.loads(got[2])["choices"][0]
                    self.assertTrue(choice["message"]["content"].startswith("useful. "))
                    self.assertEqual(choice["finish_reason"], "length")

    async def test_an_error_next_to_a_loop_reaches_a_streaming_client(self):
        loop = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": LOOP}}]}).encode() + b"\n\n"
        for before in ([], [think(LOOP)]):
            both = web.Response(body=loop + b'data: {"error": {"message": "out of memory"}}\n\n', content_type="text/event-stream")
            text = await self.ask(*before, both, stream=True)
            self.assertIn({"error": {"message": "out of memory"}}, self.events(text))
            self.assertEqual(len(self.engine.bodies), len(before) + 1)

    async def test_what_follows_a_loop_in_the_same_piece_does_not_count(self):
        event = lambda text: b"data: " + json.dumps({"id": "c2", "choices": [{"index": 0, "delta": {"content": text}}]}).encode()
        for rest in (event("late"), event("late")[:-9]):
            second = web.Response(body=event("The answer is 42. " + LOOP) + b"\n\n" + rest, content_type="text/event-stream")
            reply = json.loads((await self.ask(think(LOOP), second))[2])
            self.assertEqual((reply["id"], reply["choices"][0]["finish_reason"]), ("c2", "length"))
            self.assertNotIn("late", reply["choices"][0]["message"]["content"])

    async def test_an_error_counts_more_than_a_loop_in_the_same_piece(self):
        loop = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": LOOP}}]}).encode() + b"\n\n"
        both = web.Response(body=loop + b'data: {"error": {"message": "out of memory"}}\n\n', content_type="text/event-stream")
        status, _, data = await self.ask(both, web.json_response({"own": "reply"}, status=503))
        self.assertEqual((status, json.loads(data)), (503, {"own": "reply"}))

    LOOPING = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": LOOP}}]}).encode() + b"\n\n" if loop_guard else b""

    async def test_an_error_that_is_only_half_there_when_a_loop_is_seen_counts_too(self):
        choice = lambda **fields: {"choices": [{"index": 0, "delta": {}, **fields}]}
        line = lambda error: b"data: " + json.dumps(error).encode()
        plain, unknown = {"error": {"message": "out of memory"}}, {"type": "overloaded"}
        for event, error in ((line(plain) + b"\n\n", plain), (line(plain) + b"\r\n\r\n", plain), (line(plain), plain),
                             (b"id: 7\n" + line(plain) + b"\n\n", plain), (b"event: error\nid: 7\n" + line(unknown) + b"\n\n", unknown),
                             *((line(e) + b"\n\n", e) for e in (choice(finish_reason="error"), choice(error="oom"), choice(delta={"error": "oom"})))):
            for at in range(1, len(event.rstrip()) + 1, 4):
                for more in (b"", b"data: [DO", b'data: {"choices": [], "us', b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n\n'):
                    if more and not event.endswith(b"\n\n"):
                        continue
                    with self.subTest(event=event, at=at, more=more):
                        pieces = [self.LOOPING + event[:at], event[at:] + more]
                        text = await self.ask(Raw(pieces), stream=True)
                        self.assertIn(error, self.events(text))
                        self.assertEqual((len(self.engine.bodies), self.finish(text)), (1, ["error" if "finish_reason" in str(error) else "length"]))
                        status, _, reply = await self.ask(Raw(pieces), web.json_response(plain, status=503))
                        self.assertEqual((status, json.loads(reply)), (503, plain))

    async def test_an_error_spread_over_several_lines_stays_whole(self):
        for event, finish in ((b'data: {"error":\ndata: {"message": "out of memory"}}\n\n', "length"), (b"data: out of\ndata: memory\n\n", "length"),
                              (b'data: {"error": "x",\ndata: "choices": [{"delta": {}, "finish_reason": "error"}]}\n\n', "error")):
            for at in range(1, len(event.rstrip()) + 1, 4):
                for rest in (event[at:], event[at:].rstrip()):
                    text = await self.ask(Raw([self.LOOPING + event[:at], rest]), stream=True)
                    self.assertIn(event.decode().strip(), text)
                    self.assertEqual((len(self.engine.bodies), text.count('"finish_reason": "'), text.count(f'"finish_reason": "{finish}"')), (1, 1, 1), text[-200:])

    async def test_half_an_event_is_not_sent_before_it_is_known_to_loop(self):
        event = b'data: {"choices": [{"index": 0,\ndata: "delta": {"reasoning_content": "' + LOOP.encode() + b'"}}]}\n\n'
        for at in (5, 40, 60, len(event) - 20):
            text = await self.ask(Raw([event[:at], event[at:]]), GOOD, stream=True)
            self.assertEqual((self.joined(text, "content"), len(self.engine.bodies)), ("the answer", 2))
            text = await self.ask(Raw([b"id: 1\n" + event[:at]]), stream=True)
            self.assertEqual(text.encode(), b"id: 1\n" + event[:at])

    async def test_an_event_counts_before_its_empty_line_is_there(self):
        answer = b'data: {"choices": [{"delta": {"content": "right answer {"},\ndata: "index": 0, "finish_reason": "stop"}]}\n'
        error = b'data: {"error":\ndata: {"message": "no { here"}}\n'
        for last in ([b"\ndata: [DONE]\n\n"], []):
            text = await self.ask(Raw([self.LOOPING + answer, *last]), GOOD, stream=True)
            self.assertEqual((len(self.engine.bodies), "right answer" in text), (1, True))
            text = await self.ask(Raw([self.LOOPING + error, *last]), GOOD, stream=True)
            self.assertEqual((len(self.engine.bodies), "no { here" in text), (1, True))
            reply = await self.ask(Raw([self.LOOPING + error, *last]), web.json_response({"own": 1}, status=503))
            self.assertEqual(reply[0], 503)

    async def test_a_very_long_event_is_read_quickly(self):
        for middle in ([b" "] * 2, [b'{"token": "x", "logprob": -0.1},'] * 2, [b'{"token": {"text": "x"}', b"},"], [b"5", b","], [b"{}", b","]):
            lines = [b"data: " + line + b"\n" for line in (b'{"choices": [{"index": 0, "delta": {"content": "x"}}], "top": [', *middle * 9999, b"{}]}")]
            reply, started = loop_guard._Reply(), time.monotonic()
            got = [reply.feed(line) for line in (*lines, b"\n")]
            self.assertLess(time.monotonic() - started, 2)
            self.assertEqual((b"".join(got), any(got[:-2]), reply.odd), (b"".join(lines) + b"\n", False, False))

    async def test_a_second_try_that_breaks_off_leaves_no_half_event(self):
        event = b'data: {"choices": [{"index": 0,\ndata: "delta": {"content": "the answer"}}]}'
        for at in (*range(1, len(event), 3), len(event)):
            text = await self.ask(think(LOOP), Raw([event[:at]]), stream=True)
            self.assertEqual((text.count("the answer"), text.count('"length"'), '"index": 0,\n' in text), (at == len(event), 1, at == len(event)))

    def fed(self, pieces, stream, **kwargs):
        """What a client gets of a reply that comes in just these pieces, and what is sent to the engine after it."""
        sent = []

        def send(body):
            sent.append(body)
            raise ConnectionError
        up = SimpleNamespace(status=200, content_type="text/event-stream", content=SimpleNamespace(iter_any=pieces), close=lambda: None)
        guard = loop_guard.LoopGuard({"stream": stream}, send, lambda body: {**body, "again": True}, lambda what: None, **kwargs)

        async def client():
            return b"".join([c async for c in guard.chunks(up)]) if stream else await guard.read(up)
        return asyncio.create_task(client()), sent

    async def test_an_error_that_began_before_the_judge_answered_is_whole(self):
        error = b'data: {"error":\ndata: {"message": "out of memory"}}\n\n'
        for stream in (True, False):
            said, asked = asyncio.Event(), []

            async def judge(text):
                asked.append(text)
                await (said.wait() if len(asked) == 2 else asyncio.sleep(0))
                return True

            async def pieces():
                for d in think(CIRCLES[:9400], 400):
                    yield b"data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}).encode() + b"\n\n"
                    await asyncio.sleep(0.001)
                yield error[:16]
                said.set()
                await asyncio.sleep(0.01)
                yield error[16:23]
                yield error[23:]
            task, sent = self.fed(pieces, stream, judge=judge)
            if stream:
                self.assertIn(error, await task)
                self.assertEqual(sent, [])
            else:                                     # asks again as the client wrote it
                with self.assertRaises(ConnectionError):
                    await task
                self.assertEqual(sent, [{"stream": False}])
            self.assertEqual(len(asked), 2)

    async def test_a_client_that_leaves_while_the_rest_of_an_event_arrives_is_not_asked_for_again(self):
        for stream, turns in itertools.product((True, False), range(5)):
            arrives = asyncio.get_running_loop().create_future()

            async def pieces():
                yield self.LOOPING + b'data: {"cho'
                yield await arrives
            task, sent = self.fed(pieces, stream)
            await asyncio.sleep(0.01)
            arrives.set_result(b'ices": []}\n\n')
            for _ in range(turns):                    # it may leave when the piece was read, but nobody has looked at it
                await asyncio.sleep(0)
            if task.done() or sent:
                continue
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(sent, [])

    async def test_a_named_end_behind_a_loop_is_given_once(self):
        event = b"event: done\ndata: [DONE]\n\n"
        for at in range(1, len(event) - 1):
            text = await self.ask(Raw([self.LOOPING + event[:at], event[at:]]), GOOD, stream=True)
            self.assertEqual((text.count("[DONE]"), len(self.finish(text))), (1, 1))

    async def test_anything_else_that_is_half_there_when_a_loop_is_seen_changes_nothing(self):
        late = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": "late"}}]}).encode() + b"\n\n"
        call = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "a"}]}}]}).encode() + b"\n\n"
        lines = b'data: {"choices": [],\ndata: "usage": {"completion_tokens": 7}}\n\n'
        for event in (b"id: 7\n" + late, b"event: message\n" + late, b": ping\n\n", b"data: [DONE]\n\n", call, lines):
            for at in range(1, event.rindex(b"\n") - 1, 5):
                for pieces in ([event[:at], event[at:]], [event[:at], event[at:] + late[:20]], [event[:at]]):
                    for stream in (False, True):
                        with self.subTest(event=event, at=at, pieces=pieces[1:], stream=stream):
                            got = await self.ask(Raw([self.LOOPING + pieces[0], *pieces[1:]]), GOOD, stream=stream)
                            self.assertEqual(self.joined(got, "content") if stream else json.loads(got[2])["choices"][0]["message"]["content"], "the answer")
                            self.assertEqual(len(self.engine.bodies), 2)

    async def test_an_engine_that_never_finishes_its_event_does_not_hold_up_the_second_try(self):
        for pieces in ([b": ping\n"] * 400, [b"id: 7\n", *[b": ping\n"] * 400], [b'data: {"cho', *[b" "] * 400]):
            with mock.patch.object(loop_guard, "END_OF_EVENT", 0.1):
                got = await asyncio.wait_for(self.ask(Raw([self.LOOPING + pieces[0], *pieces[1:]]), GOOD, stream=True), 1.5)
            self.assertEqual(self.joined(got, "content"), "the answer")

    async def test_errors_come_back_as_they_are(self):
        for again in ({}, {"retry": None}, {"stream": True}):
            bad = [web.json_response({"error": {"message": "bad"}}, status=400) for _ in range(2)]
            r = await self.ask(*bad, **again)
            self.assertEqual(json.loads(r if again.get("stream") else r[2]), {"error": {"message": "bad"}})
            self.assertEqual(len(self.engine.bodies), 1 if again else 2)
            if not again.get("stream"):
                self.assertEqual(r[:2], (400, "application/json"))

    async def test_engine_that_answers_without_streaming(self):
        r = await self.ask(web.json_response({"choices": [{"message": {"content": "x"}}]}))
        self.assertEqual((r[0], json.loads(r[2])), (200, {"choices": [{"message": {"content": "x"}}]}))

    async def test_half_a_reply_is_never_passed_off_as_whole(self):
        class Dies(Engine):
            async def chat(self, request):
                out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await out.prepare(request)
                await out.write(b'data: {"choices": [{"index": 0, "delta": {"content": "half"}}]}\n\n')
                await asyncio.sleep(0.05)
                request.transport.abort()
                return out
        with mock.patch(f"{__name__}.Engine", Dies), self.assertRaises(ServerDisconnectedError):
            await self.ask([])

    async def test_a_reply_is_ready_at_done_even_when_the_connection_stays_open(self):
        class StaysOpen(Engine):
            async def chat(self, request):
                out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await out.prepare(request)
                await out.write(b'data: {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')
                await asyncio.sleep(30)
                return out
        with mock.patch(f"{__name__}.Engine", StaysOpen):
            _, _, data = await asyncio.wait_for(self.ask([]), 5)
            self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "hi")

    # --- streamed replies ---

    async def test_stream_passes_byte_for_byte(self):
        weird = [b": comment\n\n", b"data: not json\n\n", b'data: {"choices": [{"delta": {"content": "h\xc3', b'\xa9"}}]}\r\n\r\n', b"event: x\ndata: {}\n\n", b"data: 5"]
        text = await self.ask(weird, stream=True)
        self.assertTrue(text.encode().startswith(b"".join(weird)))
        self.assertIn("[DONE]", text)
        self.assertEqual((self.engine.bodies, self.loops), ([self.body], []))

    async def test_stream_that_loops_while_thinking_is_asked_again(self):
        text = await self.ask([{"role": "assistant", "content": ""}, *think(LOOP)], GOOD, stream=True)
        self.assertEqual((self.joined(text, "content"), self.finish(text)), ("the answer", ["stop"]))
        self.assertLess(len(self.joined(text, "reasoning_content")), 4000)
        self.assertEqual([b.get("temperature") for b in self.engine.bodies], [None, 0.9])
        self.assertIn("\n: ", text)

    async def test_retry_starts_a_clean_event_when_the_last_one_was_cut(self):
        chunk = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": PARAGRAPH}}]}).encode() + b"\n\n"
        stream = chunk * 40
        for size in (7, 100, len(chunk) - 1, len(chunk) + 1, 5000):
            pieces = [stream[i:i + size] for i in range(0, len(stream), size)]
            text = await self.ask(pieces, GOOD, stream=True)
            self.assertEqual(self.joined(text, "content"), "the answer", size)

    async def test_stream_that_loops_in_its_answer_is_ended(self):
        text = await self.ask([*think("ok"), *say("intro "), *say(LOOP)], stream=True)
        self.assertEqual((self.finish(text), len(self.engine.bodies)), (["length"], 1))
        self.assertLess(len(self.joined(text, "content")), 20000)
        self.assertTrue(self.joined(text, "content").startswith("intro "))

    async def test_streamed_answer_that_loops_before_any_of_it_was_sent_is_asked_again(self):
        def up(deltas):
            async def one_piece():
                yield b"".join(b"data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}).encode() + b"\n\n" for d in deltas)
            return SimpleNamespace(status=200, content_type="text/event-stream", content=SimpleNamespace(iter_any=one_piece), close=lambda: None)

        async def send(_body):
            return up(GOOD)
        guard = loop_guard.LoopGuard({"stream": True}, send, dict, lambda what: None)
        text = b"".join([c async for c in guard.chunks(up(say("intro " + LOOP)))]).decode()
        self.assertEqual(self.joined(text, "content"), "the answer")

    async def test_a_call_to_a_tool_is_never_taken_back(self):
        call = {"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
        text = await self.ask([call, *think(LOOP)], stream=True)
        self.assertEqual((self.finish(text), len(self.engine.bodies)), (["length"], 1))

    async def test_nothing_but_thinking_is_ever_taken_back(self):
        """The client has these already, so a second reply after them would give it both."""
        for sent in ({"function_call": {"name": "f"}}, {"refusal": "no"}, {"audio": {"id": "a"}}, {"content": [{"type": "text", "text": "x"}]},
                     b'data: {"error": {"message": "too long"}}\n\n', b'data: {"choices": [{"index": 1, "delta": {"content": "second"}}]}\n\n'):
            text = await self.ask([sent, *think(LOOP)], stream=True)
            self.assertEqual((self.finish(text), len(self.engine.bodies)), (["length"], 1), sent)

    async def test_a_second_try_that_breaks_off_still_ends_the_stream(self):
        class Breaks(Engine):
            async def chat(self, request):
                if not self.bodies:
                    return await super().chat(request)
                self.bodies.append(await request.json())
                out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await out.prepare(request)
                await out.write(b'data: {"choices": [{"index": 0, "delta": {"content": "half"}}]}\n\n')
                if cut:
                    await asyncio.sleep(0.05)
                    request.transport.abort()
                return out
        for cut in (False, True):
            with mock.patch(f"{__name__}.Engine", Breaks):
                text = await self.ask(think(LOOP), stream=True)
                self.assertEqual((self.joined(text, "content"), self.finish(text)), ("half", ["length"]))

    async def test_a_second_try_always_ends_as_a_stream_should(self):
        """Whatever it broke off with: half an event, no line end, or no [DONE]."""
        half = b'data: {"choices": [{"index": 0, "delta": {"content": "half"}}]}\n\n'
        stop = b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}'
        for tail, finish in ((b'data: {"choices":[', "length"), (b"data: [DO", "length"), (b"dat", "length"), (b"data: [DONE]\n\n", "length"), (b"data:[DONE]\r\n\r\n", "length"), (b"data: [DONE]", "length"), (stop + b"\n\ndata: [DONE]", "stop"),
                             (stop, "stop"), (stop + b"\n", "stop"), (stop + b"\n\n", "stop"), (stop + b"\n\ndata: [DONE]\n\n", "stop")):
            for cut in (False, True):
                class Breaks(Engine):
                    async def chat(self, request):
                        if not self.bodies:
                            return await super().chat(request)
                        self.bodies.append(await request.json())
                        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                        await out.prepare(request)
                        await out.write(half + tail)
                        if cut:
                            await asyncio.sleep(0.05)
                            request.transport.abort()
                        return out
                with self.subTest(tail=tail, cut=cut), mock.patch(f"{__name__}.Engine", Breaks):
                    text = await self.ask(think(LOOP), stream=True)
                    self.assertEqual((self.joined(text, "content"), self.finish(text), text.count("[DONE]")), ("half", [finish], 1))

    async def test_a_second_try_is_over_at_done_even_when_the_connection_stays_open(self):
        class StaysOpen(Engine):
            async def chat(self, request):
                if not self.bodies:
                    return await super().chat(request)
                self.bodies.append(await request.json())
                out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await out.prepare(request)
                await out.write(b'data: {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": ' + end + b'}]}\n\ndata: [DONE]\n\n'
                                b'data: {"choices": [{"index": 0, "delta": {"content": "late"}, "finish_reason": "stop"}]}\n\ndata: {"x')
                await asyncio.sleep(30)
        for end, finish in ((b'"stop"', "stop"), (b"null", "length")):
            with mock.patch(f"{__name__}.Engine", StaysOpen):
                text = await asyncio.wait_for(self.ask(think(LOOP), stream=True), 5)
                self.assertEqual((self.joined(text, "content"), self.finish(text), text.count("[DONE]")), ("hi", [finish], 1))

    async def test_nothing_follows_a_second_try_that_loops_too(self):
        half = json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": LOOP}}]}) + "\n\ndata: " + json.dumps({"choices": [{"delta": {"content": "late"}}]})
        text = await self.ask(think(LOOP), [f"data: {half}".encode(), *think(prose(20000))], stream=True)
        self.assertEqual((self.joined(text, "content"), self.finish(text), len(self.loops)), ("", ["length"], 2))

    async def test_a_loop_in_the_arguments_of_a_tool_is_ended(self):
        call = [{"tool_calls": [{"index": 0, "function": {"arguments": PARAGRAPH}}]} for _ in range(400)]
        text = await self.ask(call, stream=True)
        self.assertEqual((self.finish(text), len(self.engine.bodies), len(self.loops)), (["length"], 1, 1))

    async def test_a_reply_that_ended_by_itself_is_left_alone(self):
        whole = [b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": LOOP}, "finish_reason": "length"}]}).encode() + b"\n\n"]
        text = await self.ask(whole, stream=True)
        self.assertEqual((self.loops, self.finish(text)[0], self.joined(text, "reasoning_content")), ([], "length", LOOP))

    async def test_stream_that_thinks_in_circles_twice_is_ended(self):
        for second in (think(LOOP), web.json_response({}, status=503)):
            text = await self.ask(think(LOOP), second, stream=True)
            self.assertEqual((self.finish(text), len(self.engine.bodies)), (["length"], 2))

    # --- the judge, for thinking that goes in circles in other words ---

    def judge(self, *verdicts, wait=0.0):
        """Gives these verdicts in turn, then only no. An exception is raised."""
        verdicts, self.asked = list(verdicts), []

        async def judge(text):
            self.asked.append(text)
            await asyncio.sleep(wait)
            verdict = verdicts.pop(0) if verdicts else False
            if isinstance(verdict, Exception):
                raise verdict
            return verdict
        return judge

    async def test_circling_thoughts_are_stopped_after_two_yeses_in_a_row(self):
        for stream in (False, True):
            r = await self.ask([*think(CIRCLES), *say("late answer")], GOOD, judge=self.judge(True, True), stream=stream)
            self.assertEqual((len(self.engine.bodies), len(self.asked), len(self.loops)), (2, 2, 1))
            self.assertTrue(all(len(t) == loop_guard.WINDOW for t in self.asked))
            self.assertEqual(self.joined(r, "content") if stream else json.loads(r[2])["choices"][0]["message"]["content"], "the answer")

    async def test_one_yes_or_a_judge_that_fails_changes_nothing(self):
        for verdicts in ((True, False, True, False), (TimeoutError(), OSError()), (True, TimeoutError(), True), ()):
            text = await self.ask([*think(CIRCLES), *say("late answer")], judge=self.judge(*verdicts), stream=True)
            self.assertEqual((self.joined(text, "content"), self.joined(text, "reasoning_content"), self.loops), ("late answer", CIRCLES, []))
            self.assertTrue(self.asked)

    async def test_the_judge_is_not_asked_about_ordinary_replies(self):
        varied = prose_of_numbers(40000)
        for deltas in ([*think(varied), *say("x")], [*think("hm"), *say(CIRCLES)], GOOD):
            await self.ask(deltas, judge=self.judge(True, True), stream=True)
            self.assertEqual((self.asked, self.loops), ([], []))

    async def test_long_thinking_is_checked_now_and_then(self):
        n = 120000
        await self.ask(think(prose_of_numbers(n), 400), judge=self.judge(), stream=True)
        self.assertEqual(len(self.asked), 1 + (n - loop_guard.LONG) // loop_guard.EVERY)

    async def test_a_quick_judge_looks_at_ordinary_thinking_too(self):
        n = 40000
        await self.ask(think(prose_of_numbers(n), 400), judge=self.judge(), stream=True, judge_every=8000)
        self.assertEqual(len(self.asked), 1 + (n - loop_guard.WINDOW) // 8000)

    async def test_the_second_try_is_never_judged(self):
        for stream in (False, True):
            r = await self.ask(think(LOOP), [*think(CIRCLES), *say("late answer")], judge=self.judge(True, True, True, True), stream=stream)
            self.assertEqual(self.joined(r, "content") if stream else json.loads(r[2])["choices"][0]["message"]["content"], "late answer")
            self.assertEqual(self.asked, [])

    async def test_a_second_yes_that_comes_too_late_is_ignored(self):
        def event(finish=None, **delta):
            return b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}).encode() + b"\n\n"
        for last in (event("stop"), event(content="the answer")):
            async def pieces():
                for piece in (event(reasoning_content=CIRCLES[:7000]), event(reasoning_content="a"), event(reasoning_content=CIRCLES[7000:11000]), last):
                    yield piece
                    await asyncio.sleep(0.001)
            up = SimpleNamespace(status=200, content_type="text/event-stream", content=SimpleNamespace(iter_any=pieces), close=lambda: None)
            guard = loop_guard.LoopGuard({"stream": True}, None, dict, self.fail, self.judge(True, True))
            self.assertTrue(b"".join([c async for c in guard.chunks(up)]).endswith(last))
            self.assertEqual(len(self.asked), 2)

    async def test_the_reply_does_not_wait_for_the_judge(self):
        text = await asyncio.wait_for(self.ask([*think(CIRCLES), *say("late answer")], judge=self.judge(True, True, wait=60), stream=True), 10)
        self.assertEqual((self.joined(text, "content"), len(self.asked)), ("late answer", 1))

    async def test_a_question_that_nobody_waits_for_is_not_cancelled(self):
        """PS5LM can crash when requests to it are cut off."""
        ended = []

        async def judge(_text):
            try:
                await asyncio.sleep(0.05)
                ended.append("by itself")
                raise TimeoutError
            except asyncio.CancelledError:
                ended.append("cancelled")
                raise
        unheard = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: unheard.append(context))
        await self.ask([*think(CIRCLES), *say("late answer")], judge=judge, stream=True)
        await asyncio.sleep(0.1)
        gc.collect()
        self.assertEqual((set(ended), unheard), ({"by itself"}, []))

    async def test_only_so_many_questions_are_left_open(self):
        """They hold connections that others need."""
        patcher = mock.patch.multiple(loop_guard, MOST_UNHEARD=2, _UNHEARD=set())
        patcher.start()
        self.addCleanup(patcher.stop)
        tasks = [asyncio.create_task(asyncio.sleep(0.05)) for _ in range(3)]
        for task in tasks:
            loop_guard.let_finish(task)
        await asyncio.wait(tasks)
        self.assertEqual([task.cancelled() for task in tasks], [False, False, True])

    def test_what_counts_as_a_yes(self):
        def answer(new, p_new, state, p_state):
            return {"results": [{"fields": {"new_info": {"value": new, "probability": p_new}, "state": {"value": state, "probability": p_state}}}]}
        circles = "going in circles"
        self.assertTrue(loop_guard.is_stuck(answer(False, 0.97, circles, 0.9)))
        for no in (answer(False, 0.97, circles, 0.8), answer(False, 0.8, circles, 0.9), answer(True, 0.97, circles, 0.9),
                   answer(False, 0.99, "repeating the same text", 0.99), {}, {"results": []}, {"error": "x"}, [], None):
            self.assertFalse(loop_guard.is_stuck(no), no)

    # --- left alone ---

    async def test_no_retry_function_means_no_guard(self):
        for body in ({"stream": True}, {}):
            reply = [*think(LOOP)] if body else web.json_response({"plain": True})
            out = await self.ask(reply, retry=None, **body)
            self.assertEqual(self.engine.bodies, [self.body])
            self.assertEqual(self.loops, [])
            self.assertIn(LOOP[-40:] if body else b'{"plain": true}', out if body else out[2])


if __name__ == "__main__":
    unittest.main()
