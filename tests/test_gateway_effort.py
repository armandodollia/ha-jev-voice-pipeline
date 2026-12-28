"""Check the reasoning effort the gateway sends: xhigh only for hard coding on gvs5h-auto, high for everything else."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
except ImportError as e:  # gateway needs aiohttp, which only the control plane venv has
    gateway = None
    SKIP = f"gateway not importable: {e}"
else:
    SKIP = ""


def effort(body):
    return body.get("reasoning_effort"), (body.get("chat_template_kwargs") or {}).get("reasoning_effort")


@unittest.skipIf(gateway is None, SKIP)
class AutoEffort(unittest.TestCase):
    def apply(self, mid, hard, **body):
        return gateway.apply_auto_effort(dict(body), mid, gateway.MODELS[mid], hard)

    def test_hard_coding_on_basalt_gets_xhigh(self):
        self.assertEqual(effort(self.apply(gateway.QWEN4_MODEL, True)), ("xhigh", "xhigh"))

    def test_hard_coding_on_m5_gets_xhigh(self):
        self.assertEqual(effort(self.apply(gateway.QWEN4_M5_MODEL, True)), ("xhigh", "xhigh"))

    def test_hard_coding_on_3080_stays_high(self):
        self.assertEqual(effort(self.apply(gateway.QWEN4_3080_MODEL, True)), ("high", "high"))

    def test_everyday_gets_high(self):
        self.assertEqual(effort(self.apply(gateway.QWEN4_MODEL, False)), ("high", "high"))

    def test_everyday_client_xhigh_becomes_high(self):
        body = gateway.clamp_reasoning_effort({"reasoning_effort": "xhigh"}, gateway.QWEN4_MODEL,
                                              gateway.MODELS[gateway.QWEN4_MODEL])
        self.assertEqual(effort(self.apply(gateway.QWEN4_MODEL, False, **body))[0], "high")

    def test_client_asking_for_less_keeps_it(self):
        self.assertEqual(self.apply(gateway.QWEN4_MODEL, False, reasoning_effort="low")["reasoning_effort"], "low")

    def test_fixed_effort_entry_keeps_its_own(self):
        self.assertNotIn("reasoning_effort", self.apply("qwen4-cleanup", True))

    def test_nano_untouched(self):
        self.assertEqual(self.apply(gateway.MISTRAL5_NANO_MODEL, True, reasoning_effort="max")["reasoning_effort"], "max")

    def test_nano_defaults_to_max_on_hard_when_unset(self):
        self.assertEqual(effort(self.apply(gateway.MISTRAL5_NANO_MODEL, True)), ("max", "max"))
        self.assertEqual(effort(self.apply(gateway.MISTRAL5_NANO_MODEL, False)), ("high", "high"))

    def test_auto_effort_maps_explicit_effort_through_catalog(self):
        self.assertEqual(effort(self.apply(gateway.MUSE_GLIMMER_MODEL, False, reasoning_effort="max")), ("xhigh", "xhigh"))
        self.assertEqual(effort(self.apply(gateway.MISTRAL5_NANO_MODEL, False, reasoning_effort="none")), ("low", "low"))
        self.assertEqual(effort(self.apply(gateway.MISTRAL5_NANO_MODEL, False, reasoning_effort="medium")), ("high", "high"))
        self.assertEqual(effort(self.apply(gateway.QWEN4_MODEL, False, reasoning_effort="medium")), ("medium", "medium"))
        self.assertEqual(effort(self.apply(gateway.QWEN4_MODEL, True, reasoning_effort="low")), ("low", "low"))
        self.assertEqual(effort(self.apply(gateway.QWEN4_MODEL, True, reasoning_effort="medium")), ("medium", "medium"))
        self.assertEqual(effort(self.apply(gateway.QWEN4_M5_MODEL, False, reasoning_effort="medium")), ("low", "low"))
        self.assertEqual(effort(self.apply(gateway.QWEN4_M5_MODEL, True, reasoning_effort="low")), ("low", "low"))
        self.assertEqual(effort(self.apply(gateway.QWEN4_M5_MODEL, True, reasoning_effort="medium")), ("low", "low"))
        self.assertEqual(effort(self.apply(gateway.DEEPSEEK_V41_MODEL, False)), ("medium", "medium"))
        self.assertEqual(effort(self.apply(gateway.DEEPSEEK_V41_MODEL, True)), ("max", "max"))
        self.assertEqual(effort(self.apply(gateway.DEEPSEEK_V41_MODEL, False, reasoning_effort="none")), ("none", "none"))


@unittest.skipIf(gateway is None, SKIP)
class Clamp(unittest.TestCase):
    def test_explicit_qwen4_xhigh_clamped(self):
        body = {"reasoning_effort": "xhigh", "chat_template_kwargs": {"reasoning_effort": "max"}}
        out = gateway.clamp_reasoning_effort(body, gateway.QWEN4_MODEL, gateway.MODELS[gateway.QWEN4_MODEL])
        self.assertEqual(effort(out), ("high", "high"))
        self.assertEqual(body["reasoning_effort"], "xhigh")  # the caller's dict is not changed

    def test_nano_keeps_xhigh_and_max(self):
        for mid in (gateway.MISTRAL5_NANO_MODEL, gateway.MISTRAL5_NANO_1M_MODEL, gateway.MISTRAL5_NANO_VISION_MODEL):
            out = gateway.clamp_reasoning_effort({"reasoning_effort": "xhigh"}, mid, gateway.MODELS[mid])
            self.assertEqual(out["reasoning_effort"], "xhigh")
            out2 = gateway.clamp_reasoning_effort({"reasoning_effort": "max"}, mid, gateway.MODELS[mid])
            self.assertEqual(out2["reasoning_effort"], "max")

    def test_muse_glimmer_keeps_xhigh_and_max(self):
        for mid in (gateway.MUSE_GLIMMER_MODEL, gateway.MUSE_GLIMMER_1M_MODEL, gateway.MUSE_GLIMMER_SWARM_MODEL):
            out = gateway.clamp_reasoning_effort({"reasoning_effort": "xhigh"}, mid, gateway.MODELS[mid])
            self.assertEqual(out["reasoning_effort"], "xhigh")
            out2 = gateway.clamp_reasoning_effort({"reasoning_effort": "max"}, mid, gateway.MODELS[mid])
            self.assertEqual(out2["reasoning_effort"], "max")

    def test_deepseek_v41_keeps_xhigh_and_max(self):
        out = gateway.clamp_reasoning_effort({"reasoning_effort": "xhigh"}, gateway.DEEPSEEK_V41_MODEL,
                                             gateway.MODELS[gateway.DEEPSEEK_V41_MODEL])
        self.assertEqual(out["reasoning_effort"], "xhigh")
        out2 = gateway.clamp_reasoning_effort({"reasoning_effort": "max"}, gateway.DEEPSEEK_V41_MODEL,
                                              gateway.MODELS[gateway.DEEPSEEK_V41_MODEL])
        self.assertEqual(out2["reasoning_effort"], "max")


if __name__ == "__main__":
    unittest.main()
