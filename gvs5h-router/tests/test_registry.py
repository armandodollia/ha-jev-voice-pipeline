"""Names and state of the models the registry knows about."""

import itertools
import time
import unittest

from gvs5h_router.engines import EngineInfo, ModelInfo, settled
from gvs5h_router.registry import Registry


def registry(*engines, node="pc", **cfg):
    """`engines` are (port, model ids or ModelInfo)."""
    reg = Registry({"scan_local": False, "nodes": {node: {"host": "10.0.0.1"}}, **cfg}, "", None)
    show(reg, *engines, node=node)
    return reg


def show(reg, *engines, node="pc", busy=0):
    reg.nodes[node].engines = [
        settled(EngineInfo("x", f"http://10.0.0.1:{port}", models=[m if isinstance(m, ModelInfo) else ModelInfo(m) for m in models], busy=busy), None)
        for port, models in engines]
    reg._rebuild()


def backends(reg):
    return {ep_id: (ep.url.rsplit(":", 1)[-1], ep.model.backend_id) for ep_id, ep in reg.endpoints.items()}


class Names(unittest.TestCase):
    def test_a_name_means_the_same_model_in_whatever_order_they_are_found(self):
        engines = [(1, ["org1/tool", "org2/tool", "alone"]), (2, ["org1/tool", "/home/me/a/tool.gguf", "/home/me/b/tool.gguf"]), (3, ["other"])]
        first = backends(registry(*engines))
        self.assertEqual(len(first), 7)
        self.assertEqual((first["alone@pc"], first["org1--tool@pc:1"]), (("1", "alone"), ("1", "org1/tool")))
        self.assertNotIn("tool@pc", first)
        self.assertNotIn("/home", "".join(first))
        for order in itertools.permutations(engines):
            self.assertEqual(backends(registry(*((port, models[::-1]) for port, models in order))), first)

    def test_the_short_id_only_works_while_it_means_one_model(self):
        same = registry((1, ["org/tool"]), (2, ["org/tool"]))
        self.assertEqual(sorted(e.id for e in same.resolve("tool@pc")), ["tool@pc:1", "tool@pc:2"])
        self.assertEqual(registry((1, ["org1/tool"]), (2, ["org2/tool"])).resolve("tool@pc"), [])

    def test_two_engines_behind_one_port_stay_apart(self):
        """A proxy can serve them under different paths."""
        engines = [("8000/base", ["org/tool"]), ("8000/lora", ["org/tool"]), (1, ["tool"])]
        first = {ep_id: ep.url for ep_id, ep in registry(*engines).endpoints.items()}
        self.assertEqual(len(first), 3)
        self.assertNotIn("lora", "".join(first))
        for order in itertools.permutations(engines):
            self.assertEqual({ep_id: ep.url for ep_id, ep in registry(*order).endpoints.items()}, first)

    def test_a_model_listed_twice_by_one_engine_is_one_model(self):
        self.assertEqual(list(registry((1, ["tool", "tool"])).endpoints), ["tool@pc"])

    def test_a_full_id_wins_over_an_alias(self):
        reg = registry((1, ["a", "b"]), models={"a": {"alias": "b@pc"}})
        self.assertEqual([e.name for e in reg.resolve("B@pc")], ["b"])
        self.assertEqual([e.name for e in reg.resolve("home/b@pc")], ["b"])

    def test_settings_for_the_short_id_stay_when_a_second_copy_shows_up(self):
        reg = registry((1, ["tool"]), (2, ["tool"]), models={"tool@pc": {"tier": 4}})
        self.assertEqual([e.tier for e in reg.endpoints.values()], [4, 4])


class StateOfModels(unittest.TestCase):
    def test_requests_and_cool_downs_outlive_every_refresh(self):
        reg = registry((1, ["tool"]))
        before = reg.endpoints["tool@pc"]
        before.state.inflight, before.state.cool_until = 1, time.monotonic() + 60
        show(reg)                                          # gone for a moment
        self.assertEqual(reg.endpoints, {})
        show(reg, (2, ["tool"]), (1, ["tool"]))            # and back under a longer name
        now = reg.endpoints["tool@pc:1"]
        self.assertEqual((now.inflight, now.cooling), (1, True))
        self.assertEqual(reg.endpoints["tool@pc:2"].inflight, 0)
        before.state.inflight -= 1
        self.assertEqual(now.inflight, 0)

    def test_an_idle_model_that_is_gone_is_forgotten(self):
        reg = registry((1, ["tool"]))
        show(reg)
        self.assertEqual(reg._states, {})

    def test_a_hidden_model_still_keeps_its_engine_busy(self):
        reg = registry(models={"secret": {"hidden": True}})
        show(reg, (1, ["secret", "other"]), busy=1)
        self.assertEqual([(e.id, e.engine_busy) for e in reg.endpoints.values()], [("other@pc", 1)])
