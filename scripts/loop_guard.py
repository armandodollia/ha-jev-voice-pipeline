"""Stops a model that repeats itself without end, and asks it again once.

What the client gets when a reply loops:
  - a plain reply: only the second try. The engine is asked to stream, so the loop is seen while it happens, and the
    client still gets one JSON reply;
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
import zlib
from contextlib import aclosing

from aiohttp import ClientError, ClientPayloadError, ServerDisconnectedError

THINKING = 2000        # characters of exact repetition that count as a loop
ANSWER = 16000         # the same limit Hermes uses
MAX_PERIOD = 2000
MIN_COPIES = 4
CHECK_EVERY = 256
STREAM = "text/event-stream"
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


_UNHEARD = set()


def _forget(task):
    _UNHEARD.discard(task)
    if not task.cancelled():
        task.exception()                              # else asyncio complains that nobody looked at it


class _Watch:
    """Shows the thinking of one reply to the judge, now and then."""

    def __init__(self, judge):
        self.judge, self.task = judge, None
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
            self.next = reply.thought + (AGAIN if yes else EVERY)
        elif reply.thought >= self.next:
            text = reply.tails[THINKING][-WINDOW:]
            if self.yeses or reply.thought >= LONG or len(zlib.compress(raw := text.encode(errors="replace"))) < DENSE * len(raw):
                self.task = asyncio.create_task(self.judge(text))
            else:
                self.next = reply.thought + WINDOW // 3
        return self.yeses == 2

    def close(self):
        """An open question is left to end by itself, because PS5LM can crash when requests to it are cut off."""
        if self.task:
            _UNHEARD.add(self.task)                   # asyncio itself does not keep a task alive
            self.task.add_done_callback(_forget)


def _strings(value):
    return value if isinstance(value, str) else ""


def _keep(target, values):
    """Some engines send a field again without a value in later events. That must not replace the real one."""
    target.update({k: v for k, v in values.items() if v is not None and not (v in ("", [], {}) and target.get(k))})


class _Reply:
    """Reads one streamed reply. `answering` is set once text or a tool call came, `loop` once it repeats itself.
    `kept` stays true until the client was sent part of the answer."""

    def __init__(self):
        self.rest = b""
        self.tails = {THINKING: "", ANSWER: ""}
        self.unchecked = self.thought = 0
        self.answering, self.kept, self.loop = False, True, ""
        self.done, self.error = False, None
        self.top, self.choice, self.texts, self.message = {}, {}, {}, {}
        self.calls, self.open_calls = [], {}          # all tool calls, and the one each index stands for now

    def feed(self, chunk):
        """Returns the lines that are complete now."""
        lines, newline, self.rest = (self.rest + chunk).rpartition(b"\n")
        limit = None
        for line in lines.split(b"\n"):
            if line.startswith(b"data:"):
                limit = self._event(line[5:].strip()) or limit
        if limit and not self.ended and self.unchecked >= CHECK_EVERY:
            self.unchecked = 0
            if period := repeats(self.tails[limit], limit):
                self.loop = f"{'thinking' if limit == THINKING else 'answer'}, the same {period} characters over and over"
        return lines + newline

    @property
    def ended(self):
        return self.done or self.choice.get("finish_reason")

    def _event(self, data):
        """Takes in one event and returns which limit applies to the text in it."""
        if data == b"[DONE]":
            self.done = True
            return None
        try:
            event = json.loads(data)
        except ValueError:
            return None
        if not isinstance(event, dict):
            return None
        if event.get("error"):
            self.error = event
        _keep(self.top, {k: v for k, v in event.items() if k != "choices" and not (k in ("id", "created") and self.top.get(k))})
        choices = event.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            return None
        _keep(self.choice, {k: v for k, v in choice.items() if k not in ("delta", "message")})
        delta = choice.get("delta")
        if delta is None and not (self.texts or self.calls):
            delta = choice.get("message")             # the whole reply in one event
        return self._delta(delta) if isinstance(delta, dict) else None

    def _delta(self, delta):
        thinking = _strings(delta.get("reasoning_content")) or _strings(delta.get("reasoning"))
        answer = _strings(delta.get("content"))
        for key, value in delta.items():
            if key == "tool_calls" and isinstance(value, list):
                for position, call in enumerate(value):
                    if isinstance(call, dict):
                        answer += self._tool_call(call, position)
                        self.answering = True
            elif isinstance(value, str) and key != "role":
                self.texts.setdefault(key, []).append(value)
            elif isinstance(value, list) and isinstance(self.message.get(key), list):
                self.message[key] += value
            else:
                _keep(self.message, {key: value})
        self.answering = self.answering or bool(answer)
        limit = ANSWER if answer else THINKING
        if text := answer or thinking:
            self.unchecked += len(text)
            self.thought += len(text) if limit == THINKING else 0
            self.tails[limit] = (self.tails[limit] + text)[-max(limit, MIN_COPIES * MAX_PERIOD):]
            return limit
        return None

    def _tool_call(self, delta, position):
        """Adds a piece of a tool call. Not every engine numbers its calls, so a new id with a name starts a new one."""
        function = delta.get("function") if isinstance(delta.get("function"), dict) else {}
        name, arguments = _strings(function.get("name")), function.get("arguments")
        if isinstance(arguments, (dict, list)):
            arguments = json.dumps(arguments)
        arguments = _strings(arguments)
        index = delta.get("index") if isinstance(delta.get("index"), int) else position
        call = self.open_calls.get(index)
        if call is None or name and delta.get("id") and call.get("id") not in (None, "", delta["id"]):
            call = self.open_calls[index] = {"function": {"name": "", "arguments": ""}}
            self.calls.append(call)
        _keep(call, {k: v for k, v in delta.items() if k not in ("index", "function")})
        call["function"]["name"] += name
        call["function"]["arguments"] += arguments
        return arguments

    def as_json(self):
        """The whole reply, in the form the engine gives when it is not asked to stream."""
        message = {"role": "assistant", "content": ""}
        _keep(message, self.message)
        _keep(message, {key: "".join(pieces) for key, pieces in self.texts.items()})
        if self.calls:
            message["content"] = message["content"] or None
            message["tool_calls"] = self.calls
        choice = {"index": 0, "finish_reason": None, **self.choice, "message": message}
        if self.loop:
            choice["finish_reason"] = "length"
        return {**self.top, "object": "chat.completion", "choices": [choice]}

    def ending(self):
        """The last events of a stream that is cut off."""
        event = {**{k: self.top[k] for k in ("id", "created", "model") if k in self.top}, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
        return f"\ndata: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()


class LoopGuard:
    """Send `body` of this object to the engine, then read the reply with `chunks` or `read`.

    `send(body)` posts to the engine. `retry(body)` gives the body of the second try, or is None to leave this request
    alone. `on_loop(what)` is told about every loop. `judge(text)` says whether thinking goes in circles, when there is
    a model to ask. An error counts as a no.
    """

    def __init__(self, body, send, retry, on_loop, judge=None):
        self.send, self.retry, self.on_loop, self.judge = send, retry, on_loop, judge
        self.body = body
        self.streams = bool(body.get("stream"))       # whether the client wants a stream
        if retry and not self.streams:
            self.body = {**body, "stream": True, "stream_options": {"include_usage": True}}

    def _readable(self, up):
        return self.retry is not None and up.status == 200 and up.content_type == STREAM

    def rebuilds(self, up):
        """Whether `read` puts a JSON reply together from a stream."""
        return self._readable(up) and not self.streams

    async def _ask_again(self):
        """The reply to the second try, or None when the engine does not take it."""
        try:
            up = await self.send(self.retry(self.body))
        except (ClientError, OSError, TimeoutError):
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
        async for lines in self._lines(up, reply, self.judge):
            yield lines
        if reply.loop and reply.kept:
            yield TRYING_AGAIN
            if (again := await self._ask_again()) is not None:
                try:
                    reply = _Reply()
                    async for lines in self._lines(again, reply):
                        yield lines
                finally:
                    again.close()
        if reply.loop:
            yield reply.ending()

    @staticmethod
    async def _read(up, reply, judge):
        """Feeds `reply` and yields the complete lines, until it ends or loops."""
        watch = _Watch(judge)
        try:
            async for chunk in up.content.iter_any():
                lines = reply.feed(chunk)
                if not reply.loop and not reply.ended and watch.stuck(reply):
                    reply.loop = "thinking, the same points in other words"
                yield lines
                if reply.loop:
                    return
        finally:
            watch.close()

    async def _lines(self, up, reply, judge=None):
        async with aclosing(self._read(up, reply, judge)) as pieces:
            async for lines in pieces:
                if reply.loop:
                    self._stop(up, reply)
                    if reply.kept:
                        return
                reply.kept = not reply.answering
                if lines:
                    yield lines
        if reply.rest and not reply.loop:
            yield reply.rest

    def _stop(self, up, reply):
        up.close()                                    # the engine stops when the connection closes
        self.on_loop(reply.loop)

    async def read(self, up):
        """(status, content type, bytes) for a client that wants one JSON reply. An engine that stops halfway raises
        ServerDisconnectedError, as it would when it is not asked to stream."""
        if not self._readable(up):
            return up.status, up.content_type, await up.read()
        reply = await self._collect(up, self.judge)
        if reply.loop and (again := await self._ask_again()) is not None:
            try:
                second = await self._collect(again)
            except (ClientError, OSError, TimeoutError):
                second = reply
            finally:
                again.close()
            reply = reply if second.error else second
        if reply.error:
            code = reply.error["error"].get("code") if isinstance(reply.error["error"], dict) else None
            return code if isinstance(code, int) and 400 <= code < 600 else 500, "application/json", json.dumps(reply.error).encode()
        return 200, "application/json", json.dumps(reply.as_json()).encode()

    async def _collect(self, up, judge=None):
        reply = _Reply()
        try:
            async for _ in self._read(up, reply, judge):
                pass
        except ClientPayloadError as e:
            raise ServerDisconnectedError() from e
        reply.feed(b"\n")                             # the last event may come without a line end
        if reply.loop:
            self._stop(up, reply)
        elif not (reply.done or reply.error or reply.choice.get("finish_reason")):
            raise ServerDisconnectedError()
        return reply
