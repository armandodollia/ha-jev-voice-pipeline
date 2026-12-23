"""M5 Splash profile detection (512x2 / 1m) and the shared gvs5h presets endpoint."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
except ImportError as e:  # gateway needs aiohttp, which only the control plane venv has
    gateway = None
    SKIP = f"gateway not importable: {e}"
else:
    SKIP = ""
    gateway.LOG = Path(tempfile.gettempdir()) / "gvs5h_test_gateway_m5.log"


@unittest.skipIf(gateway is None, SKIP)
class M5Profiles(unittest.TestCase):
    def test_two_lanes_is_512x2(self):
        self.assertEqual(gateway._detect_m5_splash_profile({"max_concurrent_requests": 2, "maximum_context_tokens": 524288}), "512x2")

    def test_one_lane_is_1m(self):
        self.assertEqual(gateway._detect_m5_splash_profile({"max_concurrent_requests": 1, "maximum_context_tokens": 1048576}), "1m")

    def test_every_m5_name_uses_1m(self):
        profiles = {mid: m["splash_profile"] for mid, m in gateway.MODELS.items() if m.get("splash_profile")}
        self.assertIn(gateway.QWEN4_M5_MODEL, profiles)
        self.assertEqual(set(profiles.values()), {"1m"})


@unittest.skipIf(gateway is None, SKIP)
class SharedPresets(unittest.TestCase):
    def test_serves_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "presets.json"
            p.write_text(json.dumps({"presets": {"cascade-8": {}}}), encoding="utf-8")
            with mock.patch.object(gateway, "GVS5H_PRESETS_SERVE", str(p)):
                r = asyncio.run(gateway.gvs5h_presets(None))
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(r.body)["presets"], {"cascade-8": {}})

    def test_missing_file_is_503(self):
        with mock.patch.object(gateway, "GVS5H_PRESETS_SERVE", "/nonexistent/presets.json"):
            r = asyncio.run(gateway.gvs5h_presets(None))
        self.assertEqual(r.status, 503)


@unittest.skipIf(gateway is None, SKIP)
class Heavy4090Preservation(unittest.TestCase):
    def test_auto_routes_qwen4_to_m5_or_3080_when_4090_holds_heavy_model(self):
        b4090 = {
            "available": True,
            "warm_model": gateway.DEEPSEEK_V41_MODEL,
            "slots_total": 1,
            "slots_active": 0,
            "n_ctx": 1048576,
        }
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
        cls = {"work_type": "quick_chat", "needs_apex": False, "hard": False, "source": "ps5"}
        body = {"messages": [{"role": "user", "content": "Say hello"}]}

        async def _run(m5_state, s3080_state, b_state=b4090):
            with mock.patch.object(gateway, "_ps5_classify_auto", new=mock.AsyncMock(return_value=cls)), \
                 mock.patch.object(gateway, "_ps5_hard_coding", new=mock.AsyncMock(return_value=False)), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b_state)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5_state)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080_state)):
                return await gateway.resolve_gvs5h_auto({}, body, allow_apex=True)

        # Idle 4090 holding DeepSeek V4.1 -> routes quick_chat to M5 Pro or 3080 instead of evicting DeepSeek
        model1, reason1 = asyncio.run(_run(m5, s3080))
        self.assertIn(model1, (gateway.QWEN4_M5_MODEL, gateway.QWEN4_3080_MODEL))
        self.assertNotEqual(model1, gateway.QWEN4_MODEL)

        # If M5 Pro is unavailable -> routes to 3080 Qwen4 instead of evicting DeepSeek
        model2, reason2 = asyncio.run(_run({"available": False}, s3080))
        self.assertEqual(model2, gateway.QWEN4_3080_MODEL)

        # Single-slot preserve_warm models (Mistral 5 Nano 512K/1M, Muse Glimmer 1M) are preserved on quick_chat
        for heavy_m in (
            gateway.MISTRAL5_NANO_MODEL,
            gateway.MISTRAL5_NANO_1M_MODEL,
            gateway.MUSE_GLIMMER_1M_MODEL,
        ):
            self.assertEqual(gateway._AUTO_BASALT_TO_GATEWAY.get(heavy_m), heavy_m)
            b_heavy = dict(b4090, warm_model=heavy_m, slots_total=1)
            model_h, _ = asyncio.run(_run(m5, s3080, b_state=b_heavy))
            self.assertIn(model_h, (gateway.QWEN4_M5_MODEL, gateway.QWEN4_3080_MODEL))

        # Multi-slot models (Muse Glimmer 1.5 8x) ARE reused directly with zero swap when slots are free!
        b_glimmer = dict(b4090, warm_model=gateway.MUSE_GLIMMER_MODEL, slots_total=8, slots_active=0)
        model_g, _ = asyncio.run(_run(m5, s3080, b_state=b_glimmer))
        self.assertEqual(model_g, gateway.MUSE_GLIMMER_MODEL)

    def test_strata_routes_home_to_m5_or_3080_when_heavy_model_loaded_on_4090(self):
        class _FakeReq(dict):
            def __init__(self, app, client="hermes-pc"):
                super().__init__(client=client, telemetry={})
                self.app = app

        body = {"model": gateway.QWEN4_MODEL, "messages": [{"role": "user", "content": "hi"}]}
        m = gateway.MODELS[gateway.QWEN4_MODEL]

        async def _run(m5_ok, s3080_ok):
            req = _FakeReq({"alt_basalt_inflight": 0, "alt_basalt_last_ts": 0.0})
            with mock.patch.object(gateway, "alt_basalt_active", new=mock.AsyncMock(return_value=False)), \
                 mock.patch.object(gateway, "heavy_basalt_loaded", new=mock.AsyncMock(return_value=gateway.DEEPSEEK_V41_MODEL)), \
                 mock.patch.object(gateway, "m5_splash_up", new=mock.AsyncMock(return_value=m5_ok)), \
                 mock.patch.object(gateway, "strata_3080_up", new=mock.AsyncMock(return_value=s3080_ok)), \
                 mock.patch.object(gateway, "external", new=mock.AsyncMock(return_value="M5_OK")) as m_ext, \
                 mock.patch.object(gateway, "strata3080", new=mock.AsyncMock(return_value="3080_OK")) as m_3080, \
                 mock.patch.object(gateway, "to_basalt", new=mock.AsyncMock(return_value="4090_OK")) as m_4090:
                res = await gateway.strata(req, body, m)
                return res, req["telemetry"], m_ext.called, m_3080.called, m_4090.called

        res1, tel1, ext1, s1, b1 = asyncio.run(_run(True, True))
        self.assertEqual(res1, "M5_OK")
        self.assertEqual(tel1["target"], gateway.QWEN4_M5_MODEL)
        self.assertFalse(b1)

        res2, tel2, ext2, s2, b2 = asyncio.run(_run(False, True))
        self.assertEqual(res2, "3080_OK")
        self.assertEqual(tel2["target"], gateway.QWEN4_3080_MODEL)
        self.assertFalse(b2)


@unittest.skipIf(gateway is None, SKIP)
class Strata3080FrontierProfiles(unittest.TestCase):
    def test_detect_3080_profiles_distinguishes_mistral5_and_qwen4_256k(self):
        self.assertEqual(gateway._detect_strata_3080_profile(1, 262144, model_id="mistral5-3080", arch="nemochonk"), "mistral5")
        self.assertEqual(gateway._detect_strata_3080_profile(1, 1048576, model_id="qwen4-3080"), "1m")
        self.assertEqual(gateway._detect_strata_3080_profile(1, 262144, model_id="qwen4-3080"), "256k")
        self.assertEqual(gateway._detect_strata_3080_profile(2, 65536, model_id="qwen4-3080"), "64k")
        self.assertEqual(gateway._detect_strata_3080_profile(4, 32768, model_id="qwen4-3080"), "swarm")
        self.assertEqual(gateway._detect_strata_3080_profile(8, 16384, model_id="qwen4-3080"), "micro")

    def test_auto_offloads_hard_apex_to_mistral5_3080_when_4090_offline(self):
        b4090 = {"available": False, "reason": "tier=none"}
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
        cls = {"work_type": "hard_reasoning", "needs_apex": True, "source": "ps5"}
        body = {"messages": [{"role": "user", "content": "Prove this distributed consensus invariant"}]}

        async def _run(allow_apex):
            with mock.patch.object(gateway, "_ps5_classify_auto", new=mock.AsyncMock(return_value=cls)), \
                 mock.patch.object(gateway, "_ps5_hard_coding", new=mock.AsyncMock(return_value=True)), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                return await gateway.resolve_gvs5h_auto({}, body, allow_apex=allow_apex)

        model_auto, reason_auto = asyncio.run(_run(True))
        self.assertEqual(model_auto, gateway.MISTRAL5_3080_MODEL)
        self.assertIn("node=rtx3080", reason_auto)

        model_daily, _ = asyncio.run(_run(False))
        self.assertIn(model_daily, (gateway.QWEN4_3080_MODEL, gateway.QWEN4_M5_MODEL))
        self.assertNotEqual(model_daily, gateway.MISTRAL5_3080_MODEL)

    def test_mistral5_3080_preserves_max_effort_and_auto_uses_max_when_hard(self):
        m = gateway.MODELS[gateway.MISTRAL5_3080_MODEL]
        kept = gateway.clamp_reasoning_effort({"reasoning_effort": "max"}, gateway.MISTRAL5_3080_MODEL, m)
        self.assertEqual(kept["reasoning_effort"], "max")
        auto_hard = gateway.apply_auto_effort({}, gateway.MISTRAL5_3080_MODEL, m, hard=True)
        self.assertEqual(auto_hard["reasoning_effort"], "max")
        auto_norm = gateway.apply_auto_effort({}, gateway.MISTRAL5_3080_MODEL, m, hard=False)
        self.assertEqual(auto_norm["reasoning_effort"], "high")

    def test_auto_routes_explicit_muse_glimmer_request_to_muse_glimmer_15(self):
        b4090 = {
            "available": True,
            "warm_model": gateway.QWEN4_MODEL,
            "slots_total": 22,
            "slots_active": 0,
            "n_ctx": 1048576,
        }
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
        cls = {"work_type": "single_code", "needs_apex": False, "source": "ps5"}
        body = {"messages": [{"role": "user", "content": "Use muse-glimmer-1.5 to refactor this parser"}]}

        async def _run():
            with mock.patch.object(gateway, "_ps5_classify_auto", new=mock.AsyncMock(return_value=cls)), \
                 mock.patch.object(gateway, "_ps5_hard_coding", new=mock.AsyncMock(return_value=False)), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                return await gateway.resolve_gvs5h_auto({}, body, allow_apex=True)

        model, reason = asyncio.run(_run())
        self.assertEqual(model, gateway.MUSE_GLIMMER_MODEL)
        self.assertIn("muse-glimmer", reason)


if __name__ == "__main__":
    unittest.main()
