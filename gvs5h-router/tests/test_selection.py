import time
import unittest

from gvs5h_router.engines import ModelInfo
from gvs5h_router.registry import Endpoint, State, public_name
from gvs5h_router.selection import AUTO, AUTO_FAST, Need, NoModel, need_of, rank, spread

GB = 1024 ** 3


def ep(name, node="a", url=None, **kw):
    top = {k: kw.pop(k) for k in ("tier", "memory_gb", "engine_busy") if k in kw}
    state = State(kw.pop("inflight", 0), kw.pop("cool_until", 0.0))
    kw.setdefault("loaded", True)
    kw.setdefault("context", 32768)
    return Endpoint(f"{name}@{node}", name, node, "x", url or f"http://{node}/{name}", ModelInfo(name, **kw), state=state, **top)


def first(endpoints, need=None, mode=AUTO):
    return rank(endpoints, need or Need(), mode)[0][0].name


class RankTest(unittest.TestCase):
    def test_bigger_wins_auto_and_smaller_wins_fast(self):
        pool = [ep("small", params_b=4), ep("big", params_b=35)]
        self.assertEqual(first(pool), "big")
        self.assertEqual(first(pool, mode=AUTO_FAST), "small")

    def test_a_loaded_model_beats_one_slightly_better_but_not_a_much_better_one(self):
        loaded = ep("loaded", params_b=14)
        self.assertEqual(first([loaded, ep("cold", params_b=35, loaded=False)]), "loaded")
        self.assertEqual(first([ep("tiny", params_b=1), ep("cold", params_b=35, loaded=False)]), "cold")

    def test_rated_models_come_before_unrated(self):
        self.assertEqual(first([ep("unknown", params_b=120), ep("rated", tier=2)]), "rated")

    def test_never_swaps_out_a_model_in_use(self):
        busy = ep("tiny", url="http://gpu", params_b=1, engine_busy=1)
        cold = ep("huge", url="http://gpu", params_b=70, loaded=False, engine_busy=1)
        self.assertEqual(first([busy, cold]), "tiny")
        busy.engine_busy, cold.engine_busy, busy.state.inflight = 0, 0, 1
        self.assertEqual(first([busy, cold]), "tiny")

    def test_skips_models_too_big_for_the_machine(self):
        self.assertEqual(first([ep("huge", params_b=70, loaded=False, size_bytes=40 * GB, memory_gb=16),
                                ep("ok", params_b=8, loaded=False, size_bytes=5 * GB, memory_gb=16)]), "ok")

    def test_a_model_in_use_is_not_pushed_out_even_when_nothing_else_fits(self):
        busy = ep("tiny", url="http://gpu", tools=False, inflight=1)
        cold = ep("huge", url="http://gpu", tools=True, loaded=False)
        with self.assertRaisesRegex(NoModel, "in use"):
            rank([busy, cold], Need(tools=True))
        with self.assertRaisesRegex(NoModel, "in use"):
            rank([ep("cold", loaded=False, engine_busy=1)], Need())
        asked = ep("cold", url="http://gpu", tier=5, loaded=False, inflight=1, engine_busy=1)
        self.assertEqual(first([ep("tiny", url="http://gpu", engine_busy=1), asked]), "tiny", "a request for it doesn't mean that it gets loaded")
        asked = ep("cold", url="http://gpu", tier=5, loaded=False, inflight=1)
        self.assertEqual(first([ep("tiny", url="http://gpu", inflight=1), asked]), "tiny")
        self.assertEqual(rank([busy, cold], Need(tools=True), now=False)[0], [cold], "presets are for later, too")

    def test_a_model_too_big_for_the_machine_is_only_used_by_name(self):
        for now in (True, False):
            with self.assertRaisesRegex(NoModel, "memory.*huge@a"):
                rank([ep("huge", loaded=False, size_bytes=40 * GB, memory_gb=16)], Need(), now=now)

    def test_context_filter_and_message(self):
        pool = [ep("short", params_b=70, context=4096), ep("long", params_b=8, context=131072)]
        self.assertEqual(first(pool, Need(prompt_tokens=20000)), "long")
        with self.assertRaisesRegex(NoModel, "131072"):
            rank(pool, Need(prompt_tokens=200000))

    def test_unknown_context_is_used_only_as_a_last_resort_with_a_warning(self):
        unknown = ep("u", context=None, context_max=131072)
        self.assertEqual(first([unknown, ep("known", params_b=1)], Need(prompt_tokens=20000)), "known")
        ranked, warning = rank([unknown], Need(prompt_tokens=20000))
        self.assertEqual(ranked[0].name, "u")
        self.assertIn("context", warning)

    def test_tools_and_images(self):
        pool = [ep("plain", params_b=70, tools=False), ep("maybe", params_b=35), ep("sure", params_b=4, tools=True)]
        self.assertEqual(first(pool, Need(tools=True)), "sure")
        self.assertIn("unknown", rank(pool[:2], Need(tools=True))[1])
        with self.assertRaisesRegex(NoModel, "tool"):
            rank(pool[:1], Need(tools=True))
        with self.assertRaisesRegex(NoModel, "image"):
            rank(pool, Need(modalities=frozenset({"image"})))

    def test_embedding_models_never_answer_chat(self):
        with self.assertRaises(NoModel):
            rank([ep("e", kind="embedding")], Need())

    def test_failing_machine_goes_last(self):
        pool = [ep("bad", params_b=70, cool_until=time.monotonic() + 60), ep("good", params_b=4)]
        self.assertEqual(first(pool), "good")

    def test_spread_prefers_the_idle_copy(self):
        self.assertEqual(spread([ep("m", "a", inflight=1), ep("m", "b")])[0].node, "b")
        self.assertEqual(spread([ep("m", "a", engine_busy=1), ep("m", "b")])[0].node, "b", "with requests of others")

    def test_need_counts_text_images_and_tools(self):
        need = need_of({"messages": [{"role": "user", "content": [{"type": "text", "text": "x" * 320},
                                                                  {"type": "image_url", "image_url": {"url": "data:"}}]}],
                        "tools": [{"type": "function"}], "max_tokens": 999})
        self.assertGreaterEqual(need.prompt_tokens, 1600)
        self.assertEqual((need.output_tokens, need.modalities, need.tools), (999, frozenset({"image"}), True))

    def test_public_names_hide_local_paths(self):
        for raw, want in {"/home/me/m/Tiny-Q4.gguf": "Tiny-Q4", r"C:\Users\me\Big-00001-of-00002.gguf": "Big",
                          "org/Model-7B": "Model-7B", "qwen3:8b": "qwen3:8b", "/Users/me/mlx/model/": "model"}.items():
            self.assertEqual(public_name(raw), want)
