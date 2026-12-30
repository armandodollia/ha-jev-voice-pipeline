"""Verify explicit-only routing, eviction protection, effort handling, and catalog parity for deepseek-v4.1-flash-fast."""
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gvs5h_routing  # noqa: E402

try:
    import gateway  # noqa: E402
except ImportError as e:
    gateway = None
    SKIP = f"gateway not importable: {e}"
else:
    SKIP = ""

FAST_ID = "deepseek-v4.1-flash-fast"
STD_ID = "deepseek-v4.1-flash"


class DeepSeekFastCatalogAndRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cat = gvs5h_routing.ModelCatalog(
            gvs5h_routing.load_catalog_dict(ROOT / "control-plane" / "cluster_catalog.json")
        )

    def test_catalog_entry_and_canonical_tier_unchanged(self) -> None:
        rec = self.cat.get(FAST_ID)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["backend_model"], FAST_ID)
        self.assertEqual(rec["profile"], FAST_ID)
        self.assertEqual(rec["tier_4090"], "deepseek")
        self.assertFalse(rec["auto_selectable"])
        self.assertFalse(rec["allow_auto_reuse"])
        self.assertTrue(rec["preserve_warm"])
        self.assertTrue(rec["overnight_only"])
        self.assertFalse(rec["supports_tools"])
        self.assertEqual(rec["default_auto_effort"], "medium")
        self.assertEqual(self.cat.model_for_4090_tier("deepseek"), STD_ID)

    def test_control_plane_and_gvs5h_local_data_parity(self) -> None:
        cp_cat = json.loads((ROOT / "control-plane" / "cluster_catalog.json").read_text())
        gl_cat = json.loads((ROOT / "gvs5h-local" / "gvs5h_local" / "data" / "cluster_catalog.json").read_text())
        self.assertEqual(cp_cat, gl_cat)
        cp_p = json.loads((ROOT / "control-plane" / "presets.json").read_text())
        gl_p1 = json.loads((ROOT / "gvs5h-local" / "presets.json").read_text())
        gl_p2 = json.loads((ROOT / "gvs5h-local" / "gvs5h_local" / "data" / "presets.json").read_text())
        self.assertEqual(gl_p1, gl_p2)
        for p in (cp_p, gl_p1, gl_p2):
            self.assertEqual(p["model_ctx"][FAST_ID], 1048576)
            self.assertEqual(p["model_hard_max_tokens"][FAST_ID], 240000)
            self.assertEqual(p["presets"]["deepseek-fast"]["model"], FAST_ID)
            self.assertEqual(p["presets"]["deepseek-fast"]["slot_4090"], FAST_ID)
            self.assertTrue(p["presets"]["deepseek-fast"]["experimental"])
        self.assertEqual(cp_p["presets"]["deepseek-fast"], gl_p1["presets"]["deepseek-fast"])

    def test_never_auto_selected_across_auto_daily_hard_or_image(self) -> None:
        cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b", "slots_active": 0, "slots_total": 22},
            "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080", "slots_active": 0, "slots_total": 1},
            "m5_pro": {"available": True, "state": "available", "active_model": "qwen4-m5-pro", "slots_active": 0, "slots_total": 1},
        }
        img_fp = gvs5h_routing.inspect_request_media_and_tokens([
            {"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
        ])
        cases = [
            gvs5h_routing.RouteRequest(user_text="hello", difficulty="standard", allow_apex=True),
            gvs5h_routing.RouteRequest(user_text="write a compiler", difficulty="frontier", allow_apex=True),
            gvs5h_routing.RouteRequest(user_text="solve this hard proof", difficulty="extreme", allow_apex=True),
            gvs5h_routing.RouteRequest(user_text="describe this image", footprint=img_fp, ui_visual=True, difficulty="standard", allow_apex=True),
            gvs5h_routing.RouteRequest(user_text="write a compiler", difficulty="frontier", allow_apex=False),
            gvs5h_routing.RouteRequest(user_text="describe this image", footprint=img_fp, difficulty="standard", allow_apex=False),
        ]
        for req in cases:
            dec = gvs5h_routing.select_route(req, self.cat, cluster)
            self.assertNotIn(dec.model, (STD_ID, FAST_ID), f"unexpected auto pick for {req}")

    def test_explicit_keyword_matches_fast_only_with_directive(self) -> None:
        mid, _ = gvs5h_routing.detect_explicit_model_request("Please use deepseek-v4.1-flash-fast for this", self.cat)
        self.assertEqual(mid, FAST_ID)
        mid2, _ = gvs5h_routing.detect_explicit_model_request("Tell me about deepseek-v4.1-flash-fast benchmarks", self.cat)
        self.assertIsNone(mid2)


@unittest.skipIf(gateway is None, SKIP)
class DeepSeekFastGatewayTests(unittest.TestCase):
    def _fake_req(self, app, headers=None, client="client-a", requested_model=FAST_ID):
        class _FakeReq(dict):
            def __init__(self):
                super().__init__(client=client, telemetry={}, requested_model=requested_model)
                self.app = app
                self.headers = headers or {}

        return _FakeReq()

    def test_fast_alias_cannot_evict_loaded_standard_deepseek(self) -> None:
        app = {"leases": {}, "alt_basalt_inflight": 0, "alt_basalt_last_ts": 0.0, "live_catalog": gateway._BASE_CATALOG}
        req = self._fake_req(app, headers={"X-GVS5H-No-Substitute": "1"}, requested_model=FAST_ID)
        body = {"model": FAST_ID, "messages": [{"role": "user", "content": "hi"}]}
        with mock.patch.object(gateway, "heavy_basalt_loaded", new=mock.AsyncMock(return_value=STD_ID)):
            resp = asyncio.run(gateway.strata(req, body, gateway.MODELS[FAST_ID]))
        self.assertEqual(resp.status, 409)

    def test_fast_alias_cannot_evict_leased_standard_deepseek(self) -> None:
        app = {"leases": {}, "alt_basalt_inflight": 0, "alt_basalt_last_ts": 0.0, "live_catalog": gateway._BASE_CATALOG}
        app["leases"]["l1"] = {
            "node": "rtx4090",
            "profile": STD_ID,
            "run_id": "relay-run",
            "expires_at": 1e18,
        }
        req = self._fake_req(app, headers={"X-GVS5H-Run-Id": "other-run"}, requested_model=FAST_ID)
        body = {"model": FAST_ID, "messages": [{"role": "user", "content": "hi"}]}
        resp = asyncio.run(gateway.strata(req, body, gateway.MODELS[FAST_ID]))
        self.assertEqual(resp.status, 409)

    def test_loaded_fast_alias_is_protected_from_mistral_eviction(self) -> None:
        app = {"leases": {}, "alt_basalt_inflight": 0, "alt_basalt_last_ts": 0.0, "live_catalog": gateway._BASE_CATALOG}
        req = self._fake_req(app, headers={"X-GVS5H-No-Substitute": "1"}, requested_model="mistral5-nano")
        body = {"model": "mistral5-nano", "messages": [{"role": "user", "content": "hi"}]}
        with mock.patch.object(gateway, "heavy_basalt_loaded", new=mock.AsyncMock(return_value=FAST_ID)):
            resp = asyncio.run(gateway.strata(req, body, gateway.MODELS["mistral5-nano"]))
        self.assertEqual(resp.status, 409)

    def test_effort_propagation_for_fast_alias(self) -> None:
        m = gateway.MODELS[FAST_ID]
        out_default = gateway.apply_auto_effort({}, FAST_ID, m, False)
        self.assertEqual(out_default["reasoning_effort"], "medium")
        out_low = gateway.apply_auto_effort({"reasoning_effort": "low"}, FAST_ID, m, False)
        self.assertEqual(out_low["reasoning_effort"], "low")
        out_max = gateway.clamp_reasoning_effort({"reasoning_effort": "max"}, FAST_ID, m)
        self.assertEqual(out_max["reasoning_effort"], "max")


if __name__ == "__main__":
    unittest.main()
