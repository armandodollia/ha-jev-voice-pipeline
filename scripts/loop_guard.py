"""Stops a model that repeats itself without end, and asks it again once.

What the client gets when a reply loops:
  - a plain reply: only the second try. The engine is asked to stream, so the loop is seen while it happens, and the
    client still gets one JSON reply;
  - a streamed reply that has only sent thinking so far: a comment line, then the second try in the same stream;
  - a streamed reply whose answer has started: that cannot be taken back, so the stream ends there.
A reply that ends early says finish_reason "length", like any reply that was cut off. Clients know that value. OpenCode
treats an unknown one as "keep going", and Hermes only looks for a loop when it says "length".

Everything else passes through as the engine sent it. The limits are far above what the solver uses for its own runs,
because every client goes through here and some answers repeat for good reason, such as tables and padding.
"""
import json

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


def _strings(value):
    return value if isinstance(value, str) else ""


class _Reply:
    """Reads one streamed reply. `answering` is set once text or a tool call came, `loop` once it repeats itself.
    `kept` stays true until the client was sent part of the answer."""

    def __init__(self):
        self.rest = b""
        self.tails = {THINKING: "", ANSWER: ""}
        self.unchecked = 0
        self.answering, self.kept, self.loop = False, True, ""
        self.done, self.error = False, None
        self.top, self.choice, self.message, self.calls = {}, {}, {}, {}

    def feed(self, chunk):
        """Returns the lines that are complete now."""
        lines, newline, self.rest = (self.rest + chunk).rpartition(b"\n")
        limit = None
        for line in lines.split(b"\n"):
            if line.startswith(b"data:"):
                limit = self._event(line[5:].strip()) or limit
        ended = self.done or self.choice.get("finish_reason")
        if limit and not ended and self.unchecked >= CHECK_EVERY:
            self.unchecked = 0
            if period := repeats(self.tails[limit], limit):
                self.loop = f"{'thinking' if limit == THINKING else 'answer'}, the same {period} characters over and over"
        return lines + newline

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
        for key, value in event.items():
            if key != "choices" and value is not None and not (key in ("id", "created") and key in self.top):
                self.top[key] = value
        choices = event.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            return None
        self.choice.update({k: v for k, v in choice.items() if k != "delta" and v is not None})
        delta = choice.get("delta")
        return self._delta(delta) if isinstance(delta, dict) else None

    def _delta(self, delta):
        thinking = _strings(delta.get("reasoning_content")) or _strings(delta.get("reasoning"))
        answer = _strings(delta.get("content"))
        for key, value in delta.items():
            if key == "tool_calls" and isinstance(value, list):
                for call in value:
                    if isinstance(call, dict):
                        answer += self._tool_call(call)
                        self.answering = True
            elif isinstance(value, str) and key != "role":
                self.message.setdefault(key, []).append(value)
            elif isinstance(value, list) and isinstance(self.message.get(key, []), list):
                self.message.setdefault(key, []).extend(value)
            elif value is not None:
                self.message[key] = value
        self.answering = self.answering or bool(answer)
        limit = ANSWER if answer else THINKING
        if text := answer or thinking:
            self.unchecked += len(text)
            self.tails[limit] = (self.tails[limit] + text)[-max(limit, MIN_COPIES * MAX_PERIOD):]
            return limit
        return None

    def _tool_call(self, delta):
        call = self.calls.setdefault(delta.get("index", 0), {})
        function = delta.get("function") if isinstance(delta.get("function"), dict) else {}
        call.update({k: v for k, v in delta.items() if k not in ("index", "function") and v is not None})
        whole = call.setdefault("function", {"name": "", "arguments": ""})
        for key in ("name", "arguments"):
            whole[key] += _strings(function.get(key))
        return _strings(function.get("arguments"))

    def as_json(self):
        """The whole reply, in the form the engine gives when it is not asked to stream."""
        message = {"role": "assistant", "content": ""}
        for key, value in self.message.items():
            joined = isinstance(value, list) and all(isinstance(v, str) for v in value)
            message[key] = "".join(value) if joined else value
        if self.calls:
            message["content"] = message["content"] or None
            message["tool_calls"] = list(self.calls.values())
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
    alone. `on_loop(what)` is told about every loop.
    """

    def __init__(self, body, send, retry, on_loop):
        self.send, self.retry, self.on_loop = send, retry, on_loop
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
        async for lines in self._lines(up, reply):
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

    async def _lines(self, up, reply):
        async for chunk in up.content.iter_any():
            lines = reply.feed(chunk)
            if reply.loop:
                self._stop(up, reply)
                if reply.kept:
                    return
            reply.kept = not reply.answering
            if lines:
                yield lines
            if reply.loop:
                return
        if reply.rest:
            yield reply.rest

    def _stop(self, up, reply):
        up.close()                                    # the engine stops when the connection closes
        self.on_loop(reply.loop)

    async def read(self, up):
        """(status, content type, bytes) for a client that wants one JSON reply. An engine that stops halfway raises
        ServerDisconnectedError, as it would when it is not asked to stream."""
        if not self._readable(up):
            return up.status, up.content_type, await up.read()
        reply = await self._collect(up)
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
        return 200, "application/json", json.dumps(reply.as_json(), ensure_ascii=False).encode()

    async def _collect(self, up):
        reply = _Reply()
        try:
            async for chunk in up.content.iter_any():
                reply.feed(chunk)
                if reply.loop:
                    self._stop(up, reply)
                    return reply
        except ClientPayloadError as e:
            raise ServerDisconnectedError() from e
        if not (reply.done or reply.error or reply.choice.get("finish_reason")):
            raise ServerDisconnectedError()
        return reply
