import time
import unittest
from unittest import mock

import aiohttp

from gvs5h_router import engines

from . import fakes


class EngineTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = aiohttp.ClientSession()
        self.addAsyncCleanup(self.session.close)

    async def identify(self, fake, key=""):
        await fake.start()
        self.addAsyncCleanup(fake.server.close)
        found = (await engines.look(self.session, fake.url, key))[0]
        return found and engines.settled(found, None)

    async def test_every_engine_is_recognised(self):
        cases = {
            "ollama": fakes.ollama({"a:8b": {}}), "lmstudio": fakes.lmstudio(), "llama.cpp": fakes.llamacpp(),
            "vllm": fakes.openai_like("vllm", "org/m-7B", extra={"max_model_len": 65536}),
            "sglang": fakes.openai_like("sglang", "org/m-7B", extra={"max_model_len": 65536}),
            "mlx": fakes.openai_like(None, "mlx-community/m-8B-4bit", header="BaseHTTP/0.6 Python/3.12.4"),
            "basalt": fakes.basalt(), "strata": fakes.strata(), "splash": fakes.splash(),
            "openai": fakes.openai_like("someone", "org/m-7B"),
        }
        for name, fake in cases.items():
            with self.subTest(name):
                found = await self.identify(fake)
                self.assertIsNotNone(found)
                self.assertEqual(found.engine, name)
                self.assertTrue(found.models)

    async def test_ollama_uses_the_running_context_not_the_trained_maximum(self):
        found = await self.identify(fakes.ollama(
            {"on:8b": {"caps": ["completion", "tools", "vision"]}, "off:8b": {}, "set:8b": {"parameters": "stop x\nnum_ctx 16384"},
             "less:8b": {"parameters": "num_ctx 2048"}}, running={"on:8b": 4096, "less:8b": 8192}))
        by = {m.backend_id: m for m in found.models}
        self.assertEqual((by["on:8b"].context, by["on:8b"].context_max, by["on:8b"].loaded), (4096, 131072, True))
        self.assertEqual((by["on:8b"].tools, by["on:8b"].modalities), (True, ["text", "image"]))
        self.assertEqual((by["off:8b"].context, by["off:8b"].loaded, by["off:8b"].tools), (None, False, False))
        self.assertEqual(by["set:8b"].context, 16384)
        self.assertEqual(by["less:8b"].context, 2048, "the next request makes Ollama load it with that")

    async def test_ollama_cloud_models_are_hidden(self):
        found = await self.identify(fakes.ollama({"big:cloud": {"remote": "https://ollama.com"}, "a:8b": {}}))
        self.assertEqual([m.backend_id for m in found.models], ["a:8b"])
        self.assertIn("1 cloud", found.note)

    async def test_ollama_embedding_model(self):
        found = await self.identify(fakes.ollama({"nomic:latest": {"caps": ["embedding"]}}))
        self.assertEqual(found.models[0].kind, "embedding")

    async def test_lmstudio(self):
        found = await self.identify(fakes.lmstudio())
        chat, embed = found.models
        self.assertEqual((chat.context, chat.context_max, chat.slots, chat.tools, chat.loaded), (32768, 262144, 4, True, True))
        self.assertEqual((embed.kind, embed.loaded, embed.context), ("embedding", False, None))

    async def test_llamacpp_context_is_per_slot(self):
        found = await self.identify(fakes.llamacpp(n_ctx=2048, slots=2, busy=1))
        m = found.models[0]
        self.assertEqual((m.context, m.context_max, m.slots, found.busy, m.tools, m.params_b), (2048, 40960, 2, 1, True, 1.72))

    async def test_llamacpp_router_mode(self):
        found = await self.identify(fakes.llama_router())
        self.assertEqual([(m.loaded, m.context, m.modalities) for m in found.models],
                         [(False, None, ["text", "image"]), (True, 16384, ["text", "image"])])

    async def test_llamacpp_still_loading(self):
        fake = fakes.Fake({"/health": (503, {"error": {"message": "Loading model", "code": 503}})})
        found = await self.identify(fake)
        self.assertEqual((found.engine, found.state), ("llama.cpp", "loading"))

    async def test_basalt_reports_slots_and_which_model_is_loaded(self):
        found = await self.identify(fakes.basalt())
        home, batch = found.models
        self.assertEqual((home.loaded, home.slots, "video" in home.modalities), (True, 22, True))
        self.assertEqual((batch.loaded, batch.slots, found.busy), (False, 32, 1))

    async def test_basalt_reads_build_version_from_metrics(self):
        fake = fakes.basalt()
        fake.replies["/metrics"] = {"build": {"version": "0.11.0", "commit": "27adf96673"}, "engine": {"commit": "27adf96673"}}
        found = await self.identify(fake)
        self.assertEqual(found.version, "0.11.0")

    async def test_key_protected_server_is_reported_not_hidden(self):
        self.assertEqual((await self.identify(fakes.splash(key="k"))).state, "needs_key")
        self.assertEqual((await self.identify(fakes.splash(key="k"), key="k")).engine, "splash")

    async def test_other_web_services_are_ignored(self):
        self.assertIsNone(await self.identify(fakes.Fake({"/health": {"status": "ok"}, "/": {"hello": 1}})))
        self.assertIsNone(await self.identify(fakes.Fake({"/v1/models": (401, {"detail": "login"})})))
        catch_all = fakes.Fake({})
        catch_all.unknown_status = 200
        self.assertIsNone(await self.identify(catch_all))

    async def test_broken_metadata_does_not_crash(self):
        for replies in ({"/v1/models": {"data": [None, {"id": ""}, {"id": "ok-7b"}]}},
                        {"/api/version": {"version": "1"}, "/api/tags": {"models": [None, {}, {"name": "x"}]}},
                        {"/v1/models": {"data": "nope"}}):
            await self.identify(fakes.Fake(replies))

    async def test_no_field_of_any_engine_can_break_the_reading(self):
        """Every value in every reply is replaced by values of another kind, one at a time."""
        def variants(value):
            for wrong in (None, "x", -5, True, [], {}, [1], [[]], {"a": 1}, float("inf")):
                yield wrong
            for key in value if isinstance(value, dict) else range(len(value)) if isinstance(value, list) else ():
                for v in variants(value[key]):
                    yield {**value, key: v} if isinstance(value, dict) else [*value[:key], v, *value[key + 1:]]

        class Replies:
            def __init__(self, replies):
                self.url, self.replies = "http://x", replies

            async def get(self, path):
                value = self.replies.get(path)
                status, data = value if isinstance(value, tuple) else (200 if path in self.replies else 404, value)
                return engines.Reply(status, data)

            async def post(self, path, body):
                return await self.get(f"{path}:{body['model']}")

        kinds = {"backend_id": str, "kind": str, "loaded": (bool, type(None)), "context": (int, type(None)), "context_max": (int, type(None)),
                 "slots": (int, type(None)), "modalities": list, "tools": (bool, type(None)), "params_b": (int, float, type(None)),
                 "size_bytes": (int, type(None)), "quant": str, "family": str}
        tried = 0
        for make in (lambda: fakes.ollama({"a:8b": {}}, {"a:8b": 4096}), fakes.lmstudio, fakes.llamacpp, fakes.llama_router, fakes.basalt,
                     fakes.strata, fakes.splash, lambda: fakes.openai_like("vllm", "org/m-7B", extra={"max_model_len": 65536})):
            replies = make().replies
            for path, value in replies.items():
                for v in variants(value):
                    for detect in engines.DETECTORS:
                        found = await detect(Replies({**replies, path: v}))
                        found = found and engines.settled(found, None)
                        self.assertIsInstance(found.busy if found else 0, int)
                        for m in found.models if found else ():
                            for name, kind in kinds.items():
                                self.assertIsInstance(getattr(m, name), kind, (detect.__name__, path, v, name))
                            self.assertTrue(all(isinstance(x, str) for x in m.modalities))
                    tried += 1
        self.assertGreater(tried, 2000)

    async def test_a_broken_check_does_not_keep_the_others_from_looking(self):
        def broken(_probe):
            raise RuntimeError("odd")
        with mock.patch.object(engines, "DETECTORS", (broken, *engines.DETECTORS)):
            self.assertEqual((await self.identify(fakes.strata())).engine, "strata")
        self.assertIsNone((await engines.look(self.session, "http://127.0.0.1:9", api_key="two\nlines", timeout=1))[0])

    def test_an_agents_list_is_read_with_care(self):
        info = engines.EngineInfo.from_dict({"engine": 5, "busy": "x", "models": [{"backend_id": "a", "context": "x", "slots": 0, "modalities": "image",
                                                                     "loaded": "yes", "tools": 1, "params_b": "7B", "size_bytes": 1.5e9, "kind": None},
                                                                    {"backend_id": 5}, "x"]}, "http://a/engine/1")
        self.assertEqual((info.busy, info.models), (0, [engines.ModelInfo("a", size_bytes=1500000000)]))
        whole = engines.ModelInfo("b", "embedding", False, 1, 2, 3, ["text", "image"], True, 0.5, 6, "q", "f")
        self.assertEqual(engines.EngineInfo.from_dict({"models": [vars(whole)]}, "u").models, [whole])

    async def test_long_lists_are_read_to_the_end(self):
        rows = [{"id": f"m{i}", "object": "model", "note": "x" * 1000} for i in range(1000)]
        found = await self.identify(fakes.Fake({"/v1/models": {"object": "list", "data": rows}}))
        self.assertEqual(len(found.models), 1000)

    async def test_nothing_listening(self):
        self.assertIsNone((await engines.look(self.session, "http://127.0.0.1:9", timeout=1))[0])

    async def test_a_server_that_answers_next_to_nothing_is_given_up_on(self):
        fake = await fakes.Fake({"/health": {"status": "ok"}}).start()
        self.addAsyncCleanup(fake.server.close)
        fake.hangs = fakes.ALL_BUT_HEALTH
        started = time.monotonic()
        self.assertEqual(await engines.look(self.session, fake.url, timeout=0.2), (None, True))
        self.assertLess(time.monotonic() - started, 1.2)

    def test_params_from(self):
        for text, want in {"8.0B": 8.0, "137M": 0.137, "Qwen4-35B-A3B": 35.0, "gemma4": None, "llama3.1:8b": 8.0,
                           "phi_4_14b_q4": 14.0, "model-4bit": None}.items():
            self.assertEqual(engines.params_from(text), want, text)
