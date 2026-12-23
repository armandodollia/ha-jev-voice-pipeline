"""Stops a model that repeats itself without end, and asks it again once.

What the client gets when a reply loops:
  - a plain reply: only the second try. The engine is asked to stream, so the loop is seen while it happens, and the
    client still gets one JSON reply. That is only done for text that came to a proper end. When the engine refuses, or
    anything else shows up in the stream, such as an error, it gets the request as the client wrote it, and its own reply
    is passed on;
  - a streamed reply that has only sent thinking so far: a comment line, then the second try in the same stream;
  - a streamed reply whose answer has started: that cannot be taken back, so the stream ends there.
A reply that ends early says finish_reason "length", like any reply that was cut off. Clients know that value. OpenCode
treats an unknown one as "keep going", and Hermes only looks for a loop when it says "length".

A model can also go in circles in other words, which no exact check can see. With a decision model at hand (`judge`), long
or very repetitive thinking is shown to it, next to the reply, so nothing waits for it. Two yeses in a row count as a
loop. It only sees thinking, because it takes ordinary tables and JSON for loops, and only the first try, so the worst a
wrong yes can do is ask the model once more.

Everything else passes through as the engine sent it. The limits are far above what the solver uses for its own runs,
because every client goes through here and some answers repeat for good reason, such as tables and padding.
"""
import asyncio
import json
import re
import zlib
from contextlib import aclosing
from itertools import takewhile

from aiohttp import ClientError, ClientPayloadError, ServerDisconnectedError

THINKING = 2000        # characters of exact repetition that count as a loop
ANSWER = 16000         # the same limit Hermes uses
MAX_PERIOD = 2000
MIN_COPIES = 4
CHECK_EVERY = 256
STREAM = "text/event-stream"
BROKEN = (ClientError, OSError, asyncio.TimeoutError)
TRYING_AGAIN = b"\n: the model was repeating itself, trying again\n\n"       # ends an event that was cut in half, too


def repeats(text, limit):
    """The length of the unit that `text` ends in, when nothing else fills its last `limit` characters. Else 0."""
    anchor = text[-64:]
    at = len(text) - len(anchor)
    while (at := text.rfind(anchor, 0, at + len(anchor) - 1)) >= 0:
        period = len(text) - len(anchor) - at
        size = max(limit, MIN_COPIES * period)
        if period > MAX_PERIOD or size > len(text):
            return 0
        tail = text[-size:]
        if tail[period:] == tail[:-period]:
            return period
    return 0


# --- the decision model ---
# Chosen on 180 pieces of real and generated text. "Is this a loop?" got a no for every real case.
WINDOW = 6000          # characters it sees, which leaves room in the 4096 tokens the PS5 has
DENSE = 0.28           # it is asked when the window compresses to less than this. Normal thinking is 0.34 to 0.5,
LONG, EVERY = 50000, 25000      # or from this many characters of thinking on, then again after so many more
AGAIN = 3000           # after a yes, wait for this much new text and ask once more
SURE = 0.85
CIRCLES = "going in circles"


def question(text):
    """The /v1/decision request that asks whether a model is stuck."""
    return {"model": "jev-decision", "instructions": "The context is the last part of what a language model wrote while it works on a task.",
            "schema": {"new_info": {"type": "boolean", "description": "Does the second half contain new facts, steps or results that the first half does not?"},
                       "state": {"type": "enum", "description": "What is the model doing in this text?", "choices": [
                           CIRCLES, "making progress", "repeating the same text", "writing code, data or edits"]}},
            "contexts": [text]}


def is_stuck(reply):
    try:
        new, state = (reply["results"][0]["fields"][k] for k in ("new_info", "state"))
        return new["value"] is False and state["value"] == CIRCLES and min(new["probability"], state["probability"]) >= SURE
    except (KeyError, IndexError, TypeError):
        return False


LET_FINISH = 30        # seconds
MOST_UNHEARD = 20      # they hold connections that others need
_UNHEARD = set()


def _forget(task):
    _UNHEARD.discard(task)
    if not task.cancelled():
        task.exception()                              # else asyncio complains that nobody looked at it


def let_finish(task):
    """For a question to the decision model that nobody waits for any more. PS5LM can crash when a request to it is cut
    off, so it gets time to end by itself, unless many others already do. Then the machine hangs anyway."""
    if len(_UNHEARD) >= MOST_UNHEARD:
        task.cancel()
    _UNHEARD.add(task)                                # asyncio itself does not keep a task alive
    task.add_done_callback(_forget)
    task.get_loop().call_later(LET_FINISH, task.cancel)


class _Watch:
    """Shows the thinking of one reply to the judge, now and then. A judge that costs next to nothing can look at all of
    it, once per `every` characters."""

    def __init__(self, judge, every=None):
        self.judge, self.every, self.task = judge, every, None
        self.yeses, self.next = 0, WINDOW             # when to look again, in characters of thinking

    def stuck(self, reply):
        if self.judge is None or reply.answering:
            return False
        if self.task:
            if not self.task.done():
                return False
            yes = self.task.exception() is None and self.task.result()
            self.task = None
            self.yeses = self.yeses + 1 if yes else 0
            self.next = reply.thought + (AGAIN if yes else self.every or EVERY)
        elif reply.thought >= self.next:
            text = reply.tails[THINKING][-WINDOW:]
            if self.every or self.yeses or reply.thought >= LONG or len(zlib.compress(raw := text.encode(errors="replace"))) < DENSE * len(raw):
                self.task = asyncio.create_task(self.judge(text))
            else:
                self.next = reply.thought + WINDOW // 3
        return self.yeses == 2

    def close(self):
        if self.task:
            let_finish(self.task)


def _strings(value):
    return value if isinstance(value, str) else ""


def _keep(target, values):
    """Some engines send a field again without a value in later events, or in parts. That must not replace the real one."""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _keep(target[key], value)
        elif value is not None and not (value in ("", {}) and target.get(key)):
            target[key] = value


THOUGHTS = ("reasoning_content", "reasoning")
KINDS = (None, "", "chat.completion.chunk", "chat.completion")      # what `object` says in an event with a piece of text
CHOICE = {"index", "delta", "finish_reason", "native_finish_reason", "stop_reason", "matched_stop"}
PROBLEM = ("error", "message", "detail", "code")
TEXTS = ("role", "content", *THOUGHTS)
REFUSALS = (401, 403, 404, 429)      # these have nothing to do with streaming, so asking again would change nothing
ENDS = ("stop", "length", "content_filter", "eos", "eos_token", "stop_sequence")      # how a reply of nothing but text can come to its end
CALLS = ("tool_calls", "function_call")


def _json(data):
    try:
        return json.loads(data)
    except ValueError:
        return None


def _opens(line):
    """How many more braces a line of JSON opens than it closes."""
    code = re.sub(rb'"(?:[^"\\]|\\.)*"', b"", line)
    return code.count(b"{") - code.count(b"}")


def _is_done(line):
    name, _, value = line.partition(b":")
    return name == b"data" and value.strip() == b"[DONE]"


def _before_done(lines):
    return b"\n".join(takewhile(lambda line: not _is_done(line), lines.split(b"\n")))


def _is_whole(event):
    """Whether an event without its end lost nothing."""
    lines = (line.partition(b":") for line in event.splitlines())
    data = b"".join(value.strip() for name, _, value in lines if name == b"data")
    return data == b"[DONE]" or _json(data) is not None


def _has_problem(event):
    return any(event.get(key) for key in PROBLEM)


def _is_reply(data):
    """Whether `data` is a plain reply. Some engines give one even when they are asked to stream."""
    try:
        reply = json.loads(data)
        return "message" in reply["choices"][0] and not any(reply.get(key) for key in PROBLEM)
    except (ValueError, KeyError, IndexError, TypeError):
        return False


class _Reply:
    """Reads one streamed reply. `answering` is set once the client was given something else than thinking, `loop` once
    the reply repeats itself. `kept` stays true until the client was sent part of the answer. `odd` is set by everything
    that is not plainly a piece of text, so that a reply is only put together (`rebuild`) from what is understood."""

    def __init__(self, rebuild=False):
        self.rebuild, self.rest = rebuild, b""
        self.data = b""                               # what there is of an event whose data goes over several lines,
        self.held = b""                               # its lines, because they can't be taken back,
        self.open = 0                                 # and the braces that are open in it
        self.tails = {THINKING: "", ANSWER: ""}
        self.unchecked = self.thought = 0
        self.answering, self.kept, self.loop = False, True, ""
        self.done = self.odd = self.failed = False    # failed: odd, and it looks like the engine has a problem
        self.top, self.choice, self.texts = {}, {}, {}

    def feed(self, chunk):
        """Returns the lines that are complete now, up to an event of which only a part is there."""
        lines, newline, self.rest = (self.rest + chunk).rpartition(b"\n")
        limit = None
        for line in lines.split(b"\n") if newline else ():
            limit = self._line(line.strip()) or limit
        self.answering = self.answering or self.odd
        if limit and not self.ended and self.unchecked >= CHECK_EVERY:
            self.unchecked = 0
            if period := repeats(self.tails[limit], limit):
                self.loop = f"{'thinking' if limit == THINKING else 'answer'}, the same {period} characters over and over"
        lines += newline
        whole = _whole_until(lines, bool(self.held)) if self.data else len(lines)
        ready, self.held = (self.held + lines[:whole], lines[whole:]) if whole else (b"", self.held + lines)
        return ready

    @property
    def ended(self):
        return self.done or self.choice.get("finish_reason")

    def _line(self, line):
        """Takes in one line and returns which limit applies to the text in it."""
        if self.done:
            return None
        name, _, value = line.partition(b":")
        value = value.strip()
        if not line:
            self.odd = self.odd or bool(self.data)    # the event is over, and its data never made sense
            self.data = b""
        elif name != b"data":
            if not (name in (b"", b"id", b"retry") or name == b"event" and value in (b"", b"message")):
                self._fail()
        elif value == b"[DONE]":
            self.done = True
            self.odd = self.odd or bool(self.data)
            self.data = b""
        elif value:
            event = _json(value)
            if event is not None and not self.data or isinstance(event, dict) and ("choices" in event or _has_problem(event)):
                self.odd = self.odd or bool(self.data)      # this one is fine, but the one before never made sense
                self.data = b""
                return self._event(event)
            self.open = _opens(value) + (self.open if self.data else 0)
            self.data += value
            if not self.open and (event := _json(self.data)) is not None:
                self.data = b""
                return self._event(event)
            if not self.data.startswith(b"{"):
                self.data = b""
                self._fail()                          # words, not a piece of the reply
        return None

    def _fail(self):
        self.odd = self.failed = True

    def _event(self, event):
        choices = event.get("choices") or [] if isinstance(event, dict) else None
        if not isinstance(choices, list) or event.get("object") not in KINDS or _has_problem(event):
            self._fail()
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                _keep(self.choice, {"finish_reason": choices[0].get("finish_reason")})
            return None
        _keep(self.top, {k: v for k, v in event.items() if k != "choices" and not (k in ("id", "created") and self.top.get(k))})
        if not choices:
            return None
        choice = choices[0] if isinstance(choices[0], dict) else {"index": None}
        delta = choice.get("delta") or {}
        rest = {k: v for k, v in choice.items() if k != "delta"}
        if (len(choices) > 1 or choice.get("index", 0) != 0 or not isinstance(delta, dict) or any(v and k not in CHOICE for k, v in rest.items())
                or rest.get("finish_reason") not in (None, "", *ENDS)):
            self.odd = True
        if _has_problem(rest) or isinstance(delta, dict) and _has_problem(delta) or rest.get("finish_reason") not in (None, "", *ENDS, *CALLS):
            self._fail()
        _keep(self.choice, rest)
        return self._delta(delta) if isinstance(delta, dict) else None

    def _delta(self, delta):
        thinking = next((t for key in THOUGHTS if (t := _strings(delta.get(key)))), "")
        answer = _strings(delta.get("content"))
        for call in delta["tool_calls"] if isinstance(delta.get("tool_calls"), list) else ():
            function = call.get("function") if isinstance(call, dict) else None
            answer += _strings(function.get("arguments")) if isinstance(function, dict) else ""
        for key, value in delta.items():
            if value and key not in (*THOUGHTS, "role"):
                self.answering = True
            self.odd = self.odd or bool(value) and not (key in TEXTS and isinstance(value, str))
            if isinstance(value, str) and self.rebuild and key != "role":
                self.texts.setdefault(key, []).append(value)
        limit = ANSWER if answer else THINKING
        if text := answer or thinking:
            self.unchecked += len(text)
            self.thought += len(text) if limit == THINKING else 0
            self.tails[limit] = (self.tails[limit] + text)[-max(limit, MIN_COPIES * MAX_PERIOD):]
            return limit
        return None

    def as_json(self):
        """The whole reply, in the form the engine gives when it is not asked to stream."""
        texts = {key: "".join(pieces) for key, pieces in self.texts.items()}
        message = {"role": "assistant", **texts, "content": texts.get("content") or None}
        choice = {"index": 0, "finish_reason": None, **self.choice, "message": message}
        if self.loop:
            choice["finish_reason"] = "length"
        return {**self.top, "object": "chat.completion", "choices": [choice]}

    def ending(self):
        """What is missing at the end of a stream that is cut off, or came without its [DONE]."""
        if self.choice.get("finish_reason"):
            return b"\n\ndata: [DONE]\n\n"
        event = {**{k: self.top[k] for k in ("id", "created", "model") if k in self.top}, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
        return f"\n\ndata: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()


END_OF_EVENT = 2       # seconds to wait for the rest of an event


def _is_cut(line):
    """Whether a line without a line end is only the start of one that says nothing yet."""
    name, colon, value = (part.strip() for part in line.partition(b":"))
    return not colon or name == b"data" and b"[DONE]".startswith(value) or name == b"event" and b"message".startswith(value)


def _says_something(line):
    """Comments don't, or a server that sends them to keep the connection open would never end an event."""
    return bool(line.strip()) and not line.startswith(b":")


def _event_end(text):
    """Where the first event in `text` ends, or 0 when it can still go on."""
    end, begun = 0, False
    for line in text.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        end += len(line)
        begun = begun or _says_something(line)
        if begun and not line.strip():
            return end
    return 0


def _whole_until(lines, begun=False):
    """Where the last event that ends in `lines` does, or 0. `begun` says that they go on with one."""
    end = at = 0
    for line in lines.splitlines(keepends=True):
        at += len(line)
        begun = begun or _says_something(line)
        if begun and not line.strip():
            end, begun = at, False
    return end


async def _within(seconds, work):
    """Waits for `work`, but not longer than this. On Python 3.10 `wait_for` can miss that the client left."""
    task = asyncio.ensure_future(work)
    try:
        await asyncio.wait({task}, timeout=seconds)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    if not task.cancelled():
        task.result()


async def _late_error(chunks, begun, rest):
    """What follows of the event that `begun`, if the engine says in it that it failed. `rest` was read already."""
    text = begun + rest

    async def read_on():
        nonlocal text
        while not _event_end(text) and any(map(_says_something, text.splitlines())):
            text += await anext(chunks)
    try:
        await _within(END_OF_EVENT, read_on())
    except (StopAsyncIteration, *BROKEN):
        pass                                          # that was all of it
    end = _event_end(text)
    if not end:
        start, newline, last = text.rpartition(b"\n")
        end = len(start + newline) if _is_cut(last) else len(text)
    event = _Reply()
    event.feed(text[:end] + b"\n\n")
    return _before_done(text[len(begun):end]) if event.failed else b""


class LoopGuard:
    """Send `body` of this object to the engine, then read the reply with `chunks` or `read`.

    `send(body)` posts to the engine. `retry(body)` gives the body of the second try, or is None to leave this request
    alone. `on_loop(what)` is told about every loop. `judge(text)` says whether thinking goes in circles, when there is
    a model to ask. An error counts as a no. `judge_every` is for a judge that is quick enough to look that often.
    """

    def __init__(self, body, send, retry, on_loop, judge=None, judge_every=None):
        self.send, self.retry, self.on_loop = send, retry, on_loop
        self.judge, self.judge_every = judge, judge_every
        self.body = self.asked = body
        self.streams = bool(body.get("stream"))       # whether the client wants a stream
        if retry and not self.streams:
            self.body = {**body, "stream": True, "stream_options": {"include_usage": True}}

    def _readable(self, up):
        return self.retry is not None and up.status == 200 and up.content_type == STREAM

    @property
    def rebuilds(self):
        """Whether the engine is asked to stream for a client that does not want that. Then only `read` knows the status."""
        return self.body is not self.asked

    async def _ask_again(self):
        """The reply to the second try, or None when the engine does not take it."""
        try:
            up = await self.send(self.retry(self.body))
        except BROKEN:
            return None
        if self._readable(up):
            return up
        up.close()
        return None

    async def chunks(self, up):
        """The bytes for a streaming client. Use it inside `aclosing`, so a client that leaves also ends the retry."""
        if not self._readable(up):
            async for chunk in up.content.iter_any():
                yield chunk
            return
        reply = _Reply()
        async with aclosing(self._lines(up, reply, self.judge)) as pieces:
            async for lines in pieces:
                yield lines
        if (rest := reply.held + reply.rest) and not reply.loop:
            yield rest
        if reply.loop and reply.kept:
            yield TRYING_AGAIN
            if (again := await self._ask_again()) is not None:
                reply = _Reply()
                try:
                    async with aclosing(self._lines(again, reply, last=True)) as pieces:
                        async for lines in pieces:
                            yield _before_done(lines)     # `ending` may have to say something before that
                            if reply.done:
                                break
                except BROKEN:
                    pass                              # ended below
                finally:
                    again.close()
                if not reply.loop and not reply.done and _is_whole(reply.held + reply.rest):
                    yield _before_done(reply.feed(b"\n"))
            yield reply.ending()
        elif reply.loop:
            yield reply.ending()

    async def _read(self, up, reply, judge):
        """Feeds `reply` and yields the complete lines, until it ends or loops."""
        watch = _Watch(judge, self.judge_every)
        chunks = up.content.iter_any()
        try:
            async for chunk in chunks:
                lines = reply.feed(chunk)
                if not reply.loop and not reply.ended and watch.stuck(reply):
                    reply.loop = "thinking, the same points in other words"
                if reply.loop:
                    yield await self._whole_events(chunks, lines, reply)
                    return
                yield lines
        finally:
            watch.close()

    @staticmethod
    async def _whole_events(chunks, lines, reply):
        """`lines` of a reply that is stopped here, with an error that was still on its way and without half an event."""
        begun = (lines + reply.held)[_whole_until(lines + reply.held):]
        if error := await _late_error(chunks, begun, reply.rest):
            reply.rest = b""
            return lines + reply.feed(error + b"\n\n")
        return lines

    async def _lines(self, up, reply, judge=None, last=False):
        """The lines for a streaming client. Those in which a loop is seen are held back when the model can be asked again."""
        async with aclosing(self._read(up, reply, judge)) as pieces:
            async for lines in pieces:
                if reply.loop:
                    self._stop(up, reply)
                    if reply.kept and not reply.odd and not last:
                        return
                reply.kept = not reply.answering
                if lines:
                    yield lines

    def _stop(self, up, reply):
        up.close()                                    # the engine stops when the connection closes
        self.on_loop(reply.loop)

    async def read(self, up):
        """(status, content type, bytes) for a client that wants one JSON reply. An engine that stops halfway raises
        ServerDisconnectedError, as it would when it is not asked to stream."""
        if not self.rebuilds:
            return up.status, up.content_type, await up.read()
        if not self._readable(up):
            refused = up.status in REFUSALS and up.content_type != STREAM
            if refused or up.status == 200 and up.content_type == "application/json":
                data = await up.read()
                if refused or _is_reply(data):
                    return up.status, up.content_type, data
            up.close()
            return await self._as_written()
        reply = await self._collect(up, self.judge)
        if reply.odd:
            return await self._as_written()
        if reply.loop and (again := await self._ask_again()) is not None:
            try:
                second = await self._collect(again)
            except BROKEN:
                second = reply
            finally:
                again.close()
            reply = reply if second.odd else second
        return 200, "application/json", json.dumps(reply.as_json()).encode()

    async def _as_written(self):
        """The engine's own reply to the request as the client wrote it."""
        async with self.send(self.asked) as own:
            return own.status, own.content_type, await own.read()

    async def _collect(self, up, judge=None):
        reply = _Reply(rebuild=True)
        try:
            async with aclosing(self._read(up, reply, judge)) as pieces:
                async for _ in pieces:
                    if reply.done or reply.odd:
                        break
        except ClientPayloadError as e:
            raise ServerDisconnectedError() from e
        if not reply.loop:
            reply.feed(b"\n\n")                       # the last event may come without a line end
        reply.odd = reply.odd or not (reply.loop or reply.choice.get("finish_reason"))
        if reply.odd:
            up.close()                                # some engines only take one request at a time
        elif reply.loop:
            self._stop(up, reply)
        return reply
