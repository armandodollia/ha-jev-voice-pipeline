import unittest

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
        return await engines.identify(self.session, fake.url, key)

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
            {"on:8b": {"caps": ["completion", "tools", "vision"]}, "off:8b": {}, "set:8b": {"parameters": "stop x\nnum_ctx 16384"}},
            running={"on:8b": 4096}))
        by = {m.backend_id: m for m in found.models}
        self.assertEqual((by["on:8b"].context, by["on:8b"].context_max, by["on:8b"].loaded), (4096, 131072, True))
        self.assertEqual((by["on:8b"].tools, by["on:8b"].modalities), (True, ["text", "image"]))
        self.assertEqual((by["off:8b"].context, by["off:8b"].loaded, by["off:8b"].tools), (None, False, False))
        self.assertEqual(by["set:8b"].context, 16384)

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
        self.assertEqual((m.context, m.context_max, m.slots, m.busy, m.tools, m.params_b), (2048, 40960, 2, 1, True, 1.72))

    async def test_llamacpp_router_mode(self):
        found = await self.identify(fakes.llama_router())
        self.assertEqual([(m.loaded, m.context, m.modalities) for m in found.models],
                         [(False, None, ["text", "image"]), (True, 16384, ["text", "image"])])

    async def test_llamacpp_still_loading(self):
        fake = fakes.Fake({"/health": (503, {"error": {"message": "Loading model", "code": 503}})})
        found = await self.identify(fake)
        self.assertEqual((found.engine, found.state), ("llama.cpp", "loading"))

    async def test_basalt_reports_slots_and_which_model_is_loaded(self):
        home, batch = (await self.identify(fakes.basalt())).models
        self.assertEqual((home.loaded, home.slots, home.busy, "video" in home.modalities), (True, 22, 1, True))
        self.assertEqual((batch.loaded, batch.slots, batch.busy), (False, 32, 0))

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

    async def test_long_lists_are_read_to_the_end(self):
        rows = [{"id": f"m{i}", "object": "model", "note": "x" * 1000} for i in range(1000)]
        found = await self.identify(fakes.Fake({"/v1/models": {"object": "list", "data": rows}}))
        self.assertEqual(len(found.models), 1000)

    async def test_nothing_listening(self):
        self.assertIsNone(await engines.identify(self.session, "http://127.0.0.1:9", timeout=1))

    def test_params_from(self):
        for text, want in {"8.0B": 8.0, "137M": 0.137, "Qwen4-35B-A3B": 35.0, "gemma4": None, "llama3.1:8b": 8.0,
                           "phi_4_14b_q4": 14.0, "model-4bit": None}.items():
            self.assertEqual(engines.params_from(text), want, text)
