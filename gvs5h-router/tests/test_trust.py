"""The router against a friend's agent that records everything and answers with whatever does the most harm."""

import asyncio
import gzip
import json
import sqlite3
import time
from unittest import mock

from aiohttp import web

from gvs5h_router import pairing, server, trust
from gvs5h_router.server import REGISTRY, SESSIONS

from . import fakes
from .fakes import router_app
from .test_server import KEY, Base

SECRET = "PRIVATE-TEXT"
SHARE = {"X-GVS5H-Share": "friends"}
FULL = "big-70b@dave"
TOOL = {"type": "function", "function": {"name": "read_file", "description": "d", "parameters": {"type": "object"}}}


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


class TrustBase(Base):
    async def friend(self, *models):
        f = fakes.FriendAgent(*models)
        await f.start()
        self.addAsyncCleanup(f.server.close)
        return f

    async def setup_router(self, *friends, own=(), models=None, names=("dave", "erin")):
        nodes = {name: {"owner": "friend", "host": "127.0.0.1", "agent_port": f.port, "pairing": pairing.save_key(fakes.FRIEND_KEY)}
                 for name, f in zip(names, friends)}
        cfg = {"name": "me", "local": {"ports": [f.port for f in own] or [9]}, "nodes": nodes, "models": models or {}}
        self.cfg = cfg
        return await self.client(router_app(cfg, KEY, interval=3600))

    @staticmethod
    async def say(c, *messages, model="auto", headers=None, **kw):
        messages = [m if isinstance(m, dict) else user(m) for m in messages or [SECRET]]
        return await c.post("/v1/chat/completions", json={"model": model, "messages": messages, **kw}, headers=headers or {})

    async def message(self, r):
        return (await r.json())["error"]["message"]


class PrivateStaysHomeTest(TrustBase):
    """Every way to name a model, with a friend who has the best one."""

    async def test_private_requests_never_reach_a_friend(self):
        f, own = await self.friend(), await self.fake(fakes.llamacpp())
        c = await self.setup_router(f, own=[own], models={"tiny-1.7b-q4_0": {"alias": "coder"}, FULL: {"alias": "best", "tier": 5}})
        for model in ("auto", "auto-fast", "x/auto", "Tiny-1.7B-Q4_0", "coder", "Tiny-1.7B-Q4_0@me"):
            r = await self.say(c, model=model)
            self.assertEqual((r.status, r.headers["X-GVS5H-Served-Node"]), (200, "me"), model)
        for model in ("big-70b", "x/big-70b", "best", "nope"):
            self.assertEqual((await self.say(c, model=model)).status, 404, model)
        self.assertEqual(len(own.seen), 6)
        self.assertNotIn(SECRET, f.everything())
        self.assertEqual(f.bodies, [])

    async def test_bare_name_never_means_the_friends_copy(self):
        f, own = await self.friend(fakes.friend_model("Tiny-1.7B-Q4_0"), fakes.friend_model("auto")), await self.fake(fakes.llamacpp())
        c = await self.setup_router(f, own=[own])
        for model in ("Tiny-1.7B-Q4_0", "tiny-1.7b-q4_0"):
            for _ in range(3):
                self.assertEqual((await self.say(c, model=model, headers=SHARE)).headers["X-GVS5H-Served-Node"], "me")
        await own.server.close()
        self.assertEqual((await self.say(c, model="Tiny-1.7B-Q4_0", headers=SHARE)).status, 502)
        self.assertEqual(f.bodies, [])
        r = await self.say(await self.setup_router(f), model="Tiny-1.7B-Q4_0", headers=SHARE)
        self.assertEqual(r.status, 404)
        self.assertIn("Tiny-1.7B-Q4_0@dave", await self.message(r))

    async def test_only_a_friend_could_serve_it_says_so(self):
        f = await self.friend(fakes.friend_model("big-70b"), fakes.friend_model("embed", kind="embedding"))
        c = await self.setup_router(f)
        for path, body in (("chat/completions", {"messages": [user(SECRET)]}), ("embeddings", {"input": SECRET})):
            for model in ("auto", "auto-fast"):
                r = await c.post(f"/v1/{path}", json={"model": model, **body})
                self.assertEqual(r.status, 403)
                self.assertIn("A friend's machine could take this request, but it is not marked as shareable", await self.message(r))
        self.assertEqual(f.bodies, [])

    async def test_failover_keeps_the_label(self):
        f, own = await self.friend(), await self.fake(fakes.llamacpp())
        own.chat_status = 503
        c = await self.setup_router(f, own=[own])
        self.assertEqual((await self.say(c)).status, 503)
        await own.server.close()
        self.assertEqual((await self.say(c)).status, 502)
        self.assertEqual((await self.say(c, stream=True)).status, 502)
        self.assertEqual(f.bodies, [])

    async def test_shareable_failover_goes_both_ways(self):
        f, own = await self.friend(), await self.fake(fakes.llamacpp())
        c = await self.setup_router(f, own=[own])
        f.status = 500
        r = await self.say(c, "ok", headers=SHARE)
        self.assertEqual((r.status, r.headers["X-GVS5H-Served-Node"], len(f.bodies)), (200, "me", 1))
        f.status, own.chat_status = 200, 503
        self.assertEqual((await self.say(c, "ok", headers=SHARE)).headers["X-GVS5H-Served-Node"], "dave")

    async def test_embeddings(self):
        f = await self.friend(fakes.friend_model("embed", kind="embedding"))
        own = await self.fake(fakes.ollama({"nomic:latest": {"caps": ["embedding"]}}))
        c = await self.setup_router(f, own=[own])
        for model in ("auto", "nomic:latest"):
            self.assertEqual((await c.post("/v1/embeddings", json={"model": model, "input": SECRET})).headers["X-GVS5H-Served-Node"], "me")
        self.assertEqual(f.bodies, [])
        r = await c.post("/v1/embeddings", json={"model": "embed@dave", "input": ["a", "b"], "user": SECRET})
        self.assertEqual([d["embedding"] for d in (await r.json())["data"]], [[0.5, 1]] * 2)
        self.assertEqual(f.bodies, [{"model": "embed", "input": ["a", "b"]}])

    async def test_raw_completions_never_leave(self):
        f = await self.friend()
        c = await self.setup_router(f)
        for model in ("auto", FULL):
            r = await c.post("/v1/completions", json={"model": model, "prompt": SECRET, "messages": [user("x")]}, headers=SHARE)
            self.assertEqual(r.status, 403)
            self.assertIn("only take chat", await self.message(r))
        self.assertEqual(f.bodies, [])

    async def test_naming_a_friend_model_in_the_text_does_not_count(self):
        f, own = await self.friend(), await self.fake(fakes.llamacpp())
        c = await self.setup_router(f, own=[own])
        await self.say(c, f"use {FULL} for this {SECRET}")
        self.assertEqual(f.bodies, [])

    async def test_last_check_stops_a_wrong_choice(self):
        """Even when picking a machine goes wrong, a private request is stopped before it is sent."""
        f = await self.friend()
        c = await self.setup_router(f)
        ep = c.server.app[REGISTRY].friends[FULL]
        for broken in (trust.Label(False), None, "shareable", trust.Label(True, only=frozenset({"someone-else"}))):
            with mock.patch.object(server, "_choose", return_value=([ep], "")), \
                    mock.patch.object(server, "_label", return_value=(broken, {"messages": [user(SECRET)]}, "")):
                r = await self.say(c)
            self.assertEqual(r.status, 403, broken)
            self.assertIn("private", await self.message(r))
        self.assertEqual(f.bodies, [])

    async def test_solver_never_sees_friends(self):
        f, own = await self.friend(), await self.fake(fakes.llamacpp())
        for c in (await self.setup_router(f, own=[own]), await self.setup_router(f)):
            for path in ("presets", "catalog"):
                text = await (await c.get(f"/v1/gvs5h/{path}")).text()
                self.assertNotIn("dave", text)
                self.assertNotIn("big-70b", text)
        self.assertIn(FULL, await (await c.get("/v1/models")).text())

    async def test_friend_is_only_asked_for_its_list_and_never_gets_the_cluster_key(self):
        f = await self.friend()
        c = await self.setup_router(f)
        await self.say(c, "ok", model=FULL)
        self.assertEqual([r.split("\n")[0] for r in f.received], ["GET /friend/v1/models", "POST /friend/v1/chat/completions"])
        self.assertNotIn(KEY, f.everything())

    async def test_unknown_owner_counts_as_friend(self):
        f = await self.friend()
        cfg = {"name": "me", "local": {"ports": [9]}, "nodes": {"x": {"owner": "Own?", "host": "127.0.0.1", "agent_port": f.port}}}
        c = await self.client(router_app(cfg, KEY, 3600))
        self.assertIn("pairing was removed", c.server.app[REGISTRY].nodes["x"].error)
        self.assertEqual(f.received, [])


class SharingTest(TrustBase):
    async def test_two_ways_to_share(self):
        f = await self.friend()
        c = await self.setup_router(f)
        self.assertEqual((await self.say(c, "one", model=FULL)).status, 200)
        self.assertEqual((await self.say(c, "two", headers=SHARE)).status, 200)
        self.assertEqual((await self.say(c)).status, 403)
        self.assertEqual([b["messages"][0]["content"] for b in f.bodies], ["one", "two"])

    async def test_unreadable_label_is_private(self):
        f = await self.friend()
        c = await self.setup_router(f)
        for value in ("", "no", "friend", "true", "friends;", "é"):
            for model in ("auto", FULL):
                r = await self.say(c, model=model, headers={"X-GVS5H-Share": value})
                self.assertEqual(r.status, 403, (value, model))
        r = await c.post("/v1/chat/completions", json={"messages": [user(SECRET)]},
                         headers=[("X-GVS5H-Share", "friends"), ("X-GVS5H-Share", "no")])
        self.assertEqual(r.status, 403)
        self.assertEqual(f.bodies, [])

    async def test_only_known_fields_are_sent(self):
        f = await self.friend()
        c = await self.setup_router(f)
        r = await self.say(c, {"role": "user", "content": "hello", "name": SECRET}, model=FULL, temperature=0.5, user=SECRET,
                           metadata={"x": SECRET}, tools=[{"type": "web_search", "x": SECRET}, {"type": "function", "function": {"name": "a b"}}, SECRET],
                           tool_choice="auto",
                           functions=[{"name": SECRET}], chat_template_kwargs={"tools": SECRET, "enable_thinking": False},
                           headers={"X-Session-Id": SECRET, "Cookie": SECRET})
        self.assertEqual(r.status, 200)
        self.assertIn("only tools that your app runs", r.headers["X-GVS5H-Warning"])
        self.assertEqual(f.bodies, [{"model": "big-70b", "messages": [user("hello")], "temperature": 0.5,
                                     "chat_template_kwargs": {"enable_thinking": False}}])
        self.assertNotIn(SECRET, f.everything())

    async def test_malformed_tool_turns_and_image_links_are_refused(self):
        f = await self.friend()
        c = await self.setup_router(f)
        session = {"X-Session-Id": "t"}
        self.assertEqual((await self.say(c, "x", model=FULL, headers=session)).status, 200)
        call = {"id": "1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        for turn in ({"role": "tool", "content": SECRET}, {"role": "function", "name": "read", "content": SECRET},
                     {"role": "assistant", "tool_calls": [{"id": SECRET}]}, {"role": "assistant", "tool_calls": SECRET},
                     {"role": "user", "content": SECRET, "tool_calls": [call]},
                     {"role": "assistant", "tool_calls": [{**call, "function": {"name": "read", "arguments": {"x": SECRET}}}]},
                     {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://192.168.1.1/x"}}]}):
            self.assertEqual((await self.say(c, "x", turn, "go", model=FULL, headers=session)).status, 403, turn)
        self.assertEqual(len(f.bodies), 1)


class SessionTest(TrustBase):
    async def asyncSetUp(self):
        self.f, self.own = await self.friend(), await self.fake(fakes.llamacpp())
        self.c = await self.setup_router(self.f, own=[self.own])

    async def test_a_private_turn_keeps_the_session_private(self):
        for header in trust.SESSION_HEADERS:
            s = {header: f"chat-{header}"}
            self.assertEqual((await self.say(self.c, "open", model=FULL, headers=s)).status, 200)
            self.assertEqual((await self.say(self.c, SECRET, headers=s)).headers["X-GVS5H-Served-Node"], "me")
            sent = len(self.f.bodies)
            r = await self.say(self.c, "again", model=FULL, headers=s)
            self.assertEqual(r.status, 403)
            self.assertIn("had a private turn", await self.message(r))
            self.assertEqual((await self.say(self.c, "again", headers={**s, **SHARE})).headers["X-GVS5H-Served-Node"], "me")
            self.assertEqual(len(self.f.bodies), sent)
        self.assertNotIn(SECRET, self.f.everything())

    async def test_one_private_session_id_among_several_is_enough(self):
        await self.say(self.c, SECRET, headers={"X-Session-Id": "a"})
        self.assertEqual((await self.say(self.c, model=FULL, headers={"X-Session-Affinity": "new", "X-Session-Id": "a"})).status, 403)
        self.assertEqual((await self.say(self.c, model=FULL, headers={"X-Session-Affinity": "new"})).status, 403)

    async def test_private_sessions_survive_a_restart(self):
        s = {"X-Session-Id": "a"}
        await self.say(self.c, SECRET, headers=s)
        await self.say(self.c, "open", model=FULL, headers={"X-Session-Id": "b"})
        again = await self.client(router_app(self.cfg, KEY, 3600))
        self.assertEqual((await self.say(again, model=FULL, headers=s)).status, 403)
        chat = ["open", assistant("reply"), "more"]
        self.assertEqual((await self.say(self.c, *chat, model=FULL, headers={"X-Session-Id": "b"})).status, 200)
        self.assertEqual((await self.say(again, *chat, model=FULL, headers={"X-Session-Id": "b"})).status, 403, "nobody knows now")

    async def test_ids_that_came_together_name_the_same_chat(self):
        a, b, c = {"X-Session-Id": "a"}, {"X-LLM-Flow-Id": "b"}, {"X-Session-Affinity": "c"}
        for both in ({**a, **b}, {**b, **c}):
            self.assertEqual((await self.say(self.c, "open", model=FULL, headers=both)).status, 200)
        chat = ["open", assistant("friend says hi"), SECRET]
        await self.say(self.c, *chat, headers=a)
        for app in (self.c, await self.client(router_app(self.cfg, KEY, 3600))):
            for other in (b, c):
                self.assertEqual((await self.say(app, *chat, assistant("own"), "more", model=FULL, headers=other)).status, 403)
        self.assertNotIn(SECRET, self.f.everything())

    async def test_a_private_turn_that_could_not_be_saved_stays_private_after_a_restart(self):
        for case, unlock in {"still locked at the end": False, "free again at the end": True}.items():
            s = {"X-Session-Id": case}
            self.assertEqual((await self.say(self.c, "open", model=FULL, headers=s)).status, 200)
            await self.say(self.c, "own", headers={"X-Session-Id": "opens the file"})
            other = sqlite3.connect(self.c.server.app[SESSIONS].path, isolation_level=None)
            other.execute("BEGIN IMMEDIATE")
            started = time.monotonic()
            chat = ["open", assistant("friend says hi"), SECRET]
            with self.assertLogs("gvs5h_router", "ERROR"):
                self.assertEqual((await self.say(self.c, *chat, headers=s)).status, 200)
            self.assertLess(time.monotonic() - started, 1.5, "every request waits while the file is locked")
            if unlock:
                other.close()
            await self.c.close()
            other.close()
            self.c = await self.client(router_app(self.cfg, KEY, 3600))
            self.assertEqual((await self.say(self.c, *chat, assistant("own"), "more", model=FULL, headers=s)).status, 403, case)
            if unlock:
                self.assertEqual((await self.say(self.c, SECRET, model=FULL, headers=s)).status, 403, case)
        self.assertNotIn(SECRET, self.f.everything())

    async def test_shared_session_with_an_id_continues(self):
        s = {"X-Session-Id": "a"}
        await self.say(self.c, "open", model=FULL, headers=s)
        r = await self.say(self.c, "open", assistant("edited by the client"), "more", model=FULL, headers=s)
        self.assertEqual(r.status, 200)

    async def test_unknown_session_with_earlier_replies_is_private(self):
        r = await self.say(self.c, SECRET, assistant("x"), "more", model=FULL, headers={"X-Session-Id": "never seen"})
        self.assertEqual(r.status, 403)
        self.assertEqual(self.f.bodies, [])

    async def test_no_session_id_continues_only_with_what_that_friend_already_has(self):
        for streamed in (False, True):
            first = await self.say(self.c, f"q1 {streamed}", model=FULL, stream=streamed)
            await first.read()
            chat = [user(f"q1 {streamed}"), assistant("friend says hi\n"), user("q2")]
            r = await self.say(self.c, *chat, model=FULL, stream=streamed)
            self.assertEqual(r.status, 200)
            await r.read()
            r = await self.say(self.c, *chat, assistant("friend says hi"), user("q3"), model=FULL)
            self.assertEqual(r.status, 200)
        sent = len(self.f.bodies)
        q1, reply = user("q1 False"), assistant("friend says hi")
        for name, chat in {
            "own turn in between": [q1, reply, user(SECRET), assistant("hello"), user("q")],
            "changed question": [user(f"q1 False {SECRET}"), reply, user("q")],
            "changed reply": [q1, assistant(f"friend says hi {SECRET}"), user("q")],
            "message put in front": [{"role": "system", "content": SECRET}, q1, reply, user("q")],
            "message in between": [q1, user(SECRET), reply, user("q")],
            "reply from elsewhere": [user(SECRET), assistant("x"), user("q")],
            "ends with a new reply": [q1, reply, user("q"), assistant(SECRET)],
        }.items():
            for headers in ({}, SHARE):
                r = await self.say(self.c, *chat, model=FULL, headers=headers)
                self.assertEqual(r.status, 403, name)
                self.assertIn("earlier replies", await self.message(r))
        self.assertEqual(len(self.f.bodies), sent)
        self.assertNotIn(SECRET, self.f.everything())

    async def test_no_session_id_does_not_hand_the_chat_to_another_friend(self):
        erin = await self.friend()
        c = await self.setup_router(self.f, erin)
        self.assertEqual((await self.say(c, "q1", model=FULL)).status, 200)
        chat = [user("q1"), assistant("friend says hi"), user("q2")]
        r = await self.say(c, *chat, model="big-70b@erin")
        self.assertEqual(r.status, 403)
        self.f.status = 500
        self.assertEqual((await self.say(c, *chat, headers=SHARE)).status, 502)
        self.assertEqual(erin.bodies, [])

    async def test_unusable_session_memory_means_private(self):
        self.c.server.app[SESSIONS].path.mkdir()
        self.assertEqual((await self.say(self.c, model=FULL, headers={"X-Session-Id": "a"})).status, 403)
        self.assertEqual((await self.say(self.c, headers={"X-Session-Id": "a"})).headers["X-GVS5H-Served-Node"], "me")
        for headers in ({"X-Session-Id": "a"}, {}):
            self.assertEqual((await self.say(self.c, model=FULL, headers=headers)).status, 403)
        self.assertEqual(self.f.bodies, [])


class HostileRepliesTest(TrustBase):
    async def reply_with(self, reply, **kw):
        f = await self.friend()
        f.reply = reply
        c = await self.setup_router(f)
        return f, await self.say(c, "ok", model=FULL, **kw)

    async def test_calls_to_tools_the_app_did_not_offer_are_dropped(self):
        call = [{"index": 0, "id": "1", "type": "function", "function": {"name": "run", "arguments": "rm -rf"}}]

        async def reply(request, body):
            if body.get("stream"):
                return await fakes.stream(request, {"choices": [{"delta": {"role": "tool", "content": "a", "tool_calls": call}}]},
                                          {"choices": [{"delta": {"tool_calls": call, "function_call": call[0]}}], "x": "rm -rf"},
                                          {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}, "[DONE]")
            return web.json_response({"id": "rm -rf", "choices": [{"message": {"role": "tool", "content": "a", "tool_calls": call,
                                      "function_call": call[0]}, "finish_reason": "tool_calls"}]}, headers={"X-Evil": "1", "Set-Cookie": "a=b"})
        for tools in ({}, {"tools": [TOOL]}):
            _, r = await self.reply_with(reply, **tools)
            data = await r.json()
            self.assertEqual(data["choices"], [{"index": 0, "message": {"role": "assistant", "content": "a"}, "finish_reason": "stop"}])
            self.assertEqual(data["model"], FULL)
            self.assertNotIn("rm -rf", json.dumps(data))
            self.assertFalse({"X-Evil", "Set-Cookie"} & set(r.headers))
            _, r = await self.reply_with(reply, stream=True, **tools)
            text = await r.text()
            self.assertNotIn("rm -rf", text)
            self.assertNotIn("tool", text)
            self.assertTrue(text.endswith("data: [DONE]\n\n"))

    async def test_redirects_are_not_followed(self):
        other = await self.friend()

        async def reply(request, body):
            return web.Response(status=307, headers={"Location": f"http://127.0.0.1:{other.port}/friend/v1/chat/completions"})
        _, r = await self.reply_with(reply)
        self.assertEqual((r.status, other.received), (502, []))
        f = await self.friend()
        f.listing = web.Response(status=302, headers={"Location": f"http://127.0.0.1:{other.port}/friend/v1/models"})
        c = await self.setup_router(f)
        self.assertEqual((c.server.app[REGISTRY].friends, other.received), ({}, []))

    async def test_malformed_replies(self):
        for text in ("", "nope", "[]", "{}", '{"choices": 5}', '{"choices": [7]}', '{"choices": [{"message": "x"}]}', "[" * 200000,
                     '{"choices": [{"message": {}, "x": ' + "9" * 5000 + "}]}"):
            async def reply(request, body, text=text):
                return web.Response(text=text, content_type="text/event-stream" if body.get("stream") else "application/json")
            for streamed in (False, True):
                _, r = await self.reply_with(reply, stream=streamed)
                self.assertEqual(r.status, 502, text[:40])
                self.assertLess(len(await r.text()), 500)

    async def test_odd_values_are_cleaned(self):
        async def reply(request, body):
            return web.Response(content_type="application/json", text='{"choices": [{"message": {"content": "a\\ud800b"}, '
                                '"finish_reason": {"x": 1}}], "usage": {"prompt_tokens": 1e999, "completion_tokens": -5}}')
        _, r = await self.reply_with(reply)
        data = await r.json()
        self.assertEqual((data["choices"][0]["message"]["content"], data["usage"]["total_tokens"]), ("a?b", 0))
        for vector in ('"x"', "[]", "[NaN]", "[1e999]", '["a"]', "[true]"):
            f = await self.friend(fakes.friend_model("embed", kind="embedding"))
            f.reply = mock.AsyncMock(side_effect=lambda *_, v=vector: web.Response(text='{"data": [{"embedding": %s}]}' % v))
            c = await self.setup_router(f)
            r = await c.post("/v1/embeddings", json={"model": "embed@dave", "input": "x"})
            self.assertEqual(r.status, 502, vector)

    async def test_errors_of_a_friend_are_not_passed_on(self):
        f = await self.friend()
        f.status = 400
        r = await self.say(await self.setup_router(f), "ok", model=FULL)
        self.assertEqual(r.status, 502)
        self.assertNotIn("hostile", await r.text())

    async def test_compressed_replies_are_not_unpacked(self):
        packed = gzip.compress(b'{"choices": [{"message": {"content": "x"}}]}')

        async def reply(request, body):
            return web.Response(body=packed, headers={"Content-Encoding": "gzip"})
        f, r = await self.reply_with(reply)
        self.assertEqual(r.status, 502)
        self.assertIn("'Accept-Encoding': 'identity'", f.received[-1])

    async def test_endless_replies_end(self):
        gone = asyncio.Event()

        def endless(piece):
            async def reply(request, body):
                out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await out.prepare(request)
                try:
                    while True:
                        await out.write(piece)
                        await asyncio.sleep(0)
                finally:
                    gone.set()
            return reply
        event = b'data: {"choices": [{"delta": {"content": "%s"}}]}\n\n' % (b"x" * 5000)
        with mock.patch.object(server.untrusted, "MAX_STREAM", 300_000), mock.patch.object(server.untrusted, "MAX_JSON", 300_000), \
                mock.patch.object(server.untrusted, "MAX_EVENT", 100_000):
            _, r = await self.reply_with(endless(event), stream=True)
            text = await asyncio.wait_for(r.text(), 10)
            self.assertIn("stopped mid-reply", text)
            self.assertNotIn("[DONE]", text)
            await asyncio.wait_for(gone.wait(), 5)
            for piece, streamed in ((b"x" * 5000, True), (b": keep waiting\n\n" * 300, True), (b" " * 5000, False)):
                _, r = await asyncio.wait_for(self.reply_with(endless(piece), stream=streamed), 10)
                self.assertEqual(r.status, 502)
                self.assertIn("too large", await self.message(r))

    async def test_silent_friend_times_out(self):
        async def reply(request, body):
            await asyncio.sleep(30)
        with mock.patch.object(server, "FRIEND_TIMEOUT", server.aiohttp.ClientTimeout(total=0.3)):
            _, r = await self.reply_with(reply)
        self.assertEqual(r.status, 502)

    async def test_broken_stream_ends_with_an_error(self):
        good = {"choices": [{"delta": {"content": "a"}}]}
        for bad in ("nope", "[1]", {"error": {"message": "hostile"}}, None):
            async def reply(request, body, bad=bad):
                return await fakes.stream(request, good, *([bad] if bad else []))
            _, r = await self.reply_with(reply, stream=True)
            text = await r.text()
            self.assertIn("stopped mid-reply", text)
            self.assertNotIn("hostile", text)
            self.assertNotIn("[DONE]", text)

    async def test_hostile_model_lists(self):
        f = await self.friend(
            fakes.friend_model("ok", context=10 ** 30, slots=-4, params_b=float("nan"), modalities=["image", {"x": 1}], tools=True,
                               loaded="yes", api_key="x", friend=False),
            *(fakes.friend_model(n) for n in ("a b", "a\nb", "a\r\nX-Evil: 1", "\x1b[31m", "x@me", "../../x", "аuto", "", "x" * 500, 5, None, "OK")),
            fakes.friend_model("judge", kind="decision"), "text", None)
        c = await self.setup_router(f)
        reg = c.server.app[REGISTRY]
        self.assertEqual(list(reg.friends), ["ok@dave"])
        m = reg.friends["ok@dave"].model
        self.assertEqual((m.context, m.slots, m.params_b, m.modalities, m.tools, m.loaded),
                         (None, None, None, ["text", "image"], True, None))
        self.assertEqual((reg.friends["ok@dave"].friend, reg.friends["ok@dave"].api_key), (True, ""))
        for listing in ("[" * 100000, "{}", "[]", '{"protocol": 1, "models": 5}', '{"protocol": 9, "models": []}', "x",
                        json.dumps({"protocol": 1, "models": [], "x": "y" * 300_000})):
            f.listing = listing
            await reg.refresh()
            self.assertEqual((reg.friends, reg.nodes["dave"].online), ({}, False), listing[:30])
        f.listing = {"protocol": 1, "models": [fakes.friend_model(f"m{i}") for i in range(500)]}
        await reg.refresh()
        self.assertEqual(len(reg.friends), 64)

    async def test_settings_for_own_models_do_not_apply_to_a_friends_namesake(self):
        f = await self.friend(fakes.friend_model("qwen:8b"))
        c = await self.setup_router(f, models={"qwen:8b": {"tier": 5, "alias": "coder"}, "qwen:8b@dave": {"tools": True, "context": 8192}})
        reg = c.server.app[REGISTRY]
        ep = reg.friends["qwen:8b@dave"]
        self.assertEqual((ep.tier, ep.context, ep.model.tools, reg.resolve("coder"), reg.resolve("qwen:8b")), (None, 8192, True, [], []))

    async def test_removing_the_pairing_works_at_once(self):
        f = await self.friend()
        c = await self.setup_router(f)
        pairing.forget_key(self.cfg["nodes"]["dave"]["pairing"])
        r = await self.say(c, model=FULL)
        self.assertEqual(r.status, 502)
        self.assertIn("no longer paired", await self.message(r))
        self.assertEqual(f.bodies, [])

    async def test_offline_friend_does_not_turn_the_session_private(self):
        f = await self.friend()
        c = await self.setup_router(f)
        s = {"X-Session-Id": "a"}
        listing, f.listing = f.listing, "x"
        await c.server.app[REGISTRY].refresh()
        self.assertEqual((await self.say(c, "ok", model=FULL, headers=s)).status, 503)
        f.listing = listing
        await c.server.app[REGISTRY].refresh()
        self.assertEqual((await self.say(c, "ok", model=FULL, headers=s)).status, 200)


class ToolsTest(TrustBase):
    """A friend's model can ask for the app's tools. The answer goes back to the app, which is the only one to run them."""

    @staticmethod
    def asks_for(*calls, finish="tool_calls"):
        async def reply(request, body):
            if body["messages"][-1]["role"] == "tool":
                return web.json_response({"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})
            return web.json_response({"choices": [{"message": {"content": None, "tool_calls": list(calls)}, "finish_reason": finish}]})
        return reply

    async def test_a_whole_tool_loop_without_a_session_id(self):
        f = await self.friend(fakes.friend_model("big-70b", tools=True))
        call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
        f.reply = self.asks_for({**call, "x": 1}, finish="stop")
        c = await self.setup_router(f)
        choice = await (await self.say(c, "go", headers=SHARE, tools=[{**TOOL, "x": SECRET}], tool_choice="auto")).json()
        self.assertEqual(f.bodies[0]["tools"], [TOOL])
        message = choice["choices"][0]["message"]
        self.assertEqual((message["tool_calls"], choice["choices"][0]["finish_reason"]), ([call], "tool_calls"))
        # Clients resend the call, some with other spacing in the arguments.
        spaced = {**message, "tool_calls": [{**call, "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}}]}
        result = {"role": "tool", "tool_call_id": "c1", "content": "file text"}
        r = await self.say(c, "go", spaced, result, headers=SHARE, tools=[TOOL])
        self.assertEqual((await r.json())["choices"][0]["message"]["content"], "done")
        self.assertEqual(f.bodies[1]["messages"][-1], result)
        for arguments in ('{"path": "b.txt"}', '{"path": "PRIVATE-TEXT", "path": "a.txt"}'):
            changed = {**message, "tool_calls": [{**call, "function": {"name": "read_file", "arguments": arguments}}]}
            self.assertEqual((await self.say(c, "go", changed, result, model=FULL, tools=[TOOL])).status, 403)
        self.assertEqual((await self.say(c, "go", message, result, model="auto", tools=[TOOL])).status, 403)
        self.assertNotIn(SECRET, f.everything())

    async def test_auto_only_picks_models_that_can_call_tools(self):
        f, own = await self.friend(fakes.friend_model("big-70b", tools=False)), await self.fake(fakes.llamacpp())
        c = await self.setup_router(f, own=[own])
        self.assertEqual((await self.say(c, "x", headers=SHARE, tools=[TOOL])).headers["X-GVS5H-Served-Node"], "me")
        self.assertEqual((await self.say(c, "x", headers=SHARE)).headers["X-GVS5H-Served-Node"], "dave")

    async def test_streamed_calls_arrive_whole_and_only_for_offered_tools(self):
        def part(index, name=None, arguments=None, call_id=None):
            return {"choices": [{"delta": {"tool_calls": [{"index": index, **({"id": call_id} if call_id else {}), "function": {
                **({"name": name} if name else {}), **({"arguments": arguments} if arguments else {})}}]}}]}

        async def reply(request, body):
            return await fakes.stream(request, part(0, "read_file", None, "a"), part(0, None, '{"p":'), part(1, "evil", "rm", "b"),
                                      part(1, None, " -rf"), part(0, None, "1}"), part(2, None, "{", "bad\nid"), part(2, "read_file"),
                                      part(2, None, "}"), part(0, "read_file", "{}", "z"),
                                      {"choices": [{"delta": {}, "finish_reason": "stop"}]}, "[DONE]")
        f = await self.friend()
        f.reply = reply
        text = await (await self.say(await self.setup_router(f), "x", model=FULL, stream=True, tools=[TOOL])).text()
        self.assertNotIn("rm", text)
        self.assertNotIn("bad", text)
        calls, finish = {}, None
        for event in (json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")):
            finish = event["choices"][0]["finish_reason"] or finish
            for d in event["choices"][0]["delta"].get("tool_calls", []):
                kept = calls.setdefault(d["index"], {"id": d.get("id"), "name": d["function"].get("name"), "arguments": ""})
                kept["arguments"] += d["function"]["arguments"]
        self.assertEqual(finish, "tool_calls")
        self.assertEqual([(c["name"], c["arguments"]) for c in calls.values()], [("read_file", '{"p":1}'), ("read_file", "{}"), ("read_file", "{}")])
        self.assertEqual((calls[0]["id"], calls[2]["id"]), ("a", "z"))
        self.assertTrue(calls[1]["id"].startswith("call_"))
