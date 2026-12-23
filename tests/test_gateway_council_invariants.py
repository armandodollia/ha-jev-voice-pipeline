"""Council Round 1+2 regression & invariant tests for control-plane gateway.py."""
import asyncio
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
    import gvs5h_routing
except ImportError as e:
    gateway = None
    gvs5h_routing = None
    SKIP = f"gateway not importable: {e}"
else:
    SKIP = ""
    gateway.LOG = Path(tempfile.gettempdir()) / "gvs5h_test_gateway_invariants.log"


@unittest.skipIf(gateway is None, SKIP)
class GatewayCouncilInvariants(unittest.TestCase):
    def test_offline_activity_is_not_gaming(self):
        """Opus B8 / Astra B6: activity='offline' must NEVER set gaming=True."""
        node = gateway._build_rtx4090_node(None, None, None, None, status_file={"activity": "offline", "tier": "off"})
        self.assertFalse(node["gaming"])
        self.assertEqual(node["state"], "offline")

        node_g = gateway._build_rtx4090_node(None, None, None, None, status_file={"activity": "gaming", "tier": "none"})
        self.assertTrue(node_g["gaming"])
        self.assertEqual(node_g["state"], "gaming")

    def test_base64_image_does_not_inflate_tokens(self):
        """Opus B4 / Astra B2: 900KB base64 PNG counts as ~1500 image tokens, not 300K."""
        body = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 900_000}},
                ],
            }]
        }
        toks = gateway.est_request_tokens(body)
        self.assertLess(toks, 2500)

    def test_prepare_splash_m5_maps_minimal_and_off_to_none(self):
        """prepare_splash_m5 maps medium->low, minimal/off->none and drops thinking_token_budget on none."""
        for eff in ("minimal", "off", "none"):
            out = gateway.prepare_splash_m5({"reasoning_effort": eff, "reasoning_budget_tokens": 2048})
            self.assertEqual(out["reasoning_effort"], "none")
            self.assertNotIn("thinking_token_budget", out)
        out_med = gateway.prepare_splash_m5({"reasoning_effort": "medium", "reasoning_budget_tokens": 4096})
        self.assertEqual(out_med["reasoning_effort"], "low")
        self.assertEqual(out_med["thinking_token_budget"], 4096)

    def test_lease_conflict_blocks_mistral_evicting_deepseek(self):
        """Opus B11: Active 4090 lease for deepseek-v4.1-flash returns 409 on conflicting mistral5-nano."""
        class _FakeReq(dict):
            def __init__(self, app, headers=None, client="client-a"):
                super().__init__(client=client, telemetry={})
                self.app = app
                self.headers = headers or {}

        app = {"leases": {}, "alt_basalt_inflight": 0, "alt_basalt_last_ts": 0.0, "live_catalog": gateway._BASE_CATALOG}
        app["leases"]["l1"] = {
            "node": "rtx4090",
            "profile": "deepseek-v4.1-flash",
            "run_id": "overnight-run",
            "expires_at": 1e18,
        }
        req = _FakeReq(app, headers={"X-GVS5H-Run-Id": "other-run"})
        body = {"model": "mistral5-nano", "messages": [{"role": "user", "content": "hi"}]}
        m = gateway.MODELS["mistral5-nano"]
        resp = asyncio.run(gateway.strata(req, body, m))
        self.assertEqual(resp.status, 409)

    def test_strata3080_coordinator_concurrent_post_switch_and_slot_cap(self):
        """Astra B6 / Gemini B6: After switch to swarm (4 slots), 4 waiters run concurrently and 5th waits for slot."""
        async def _run():
            coord = gateway.Strata3080Coordinator(min_dwell_s=0.0)
            app = {"leases": {}, "monitor_cache": {}}
            entered = []
            gate = asyncio.Event()

            with mock.patch.object(gateway, "strata_3080_probe_profile", new=mock.AsyncMock(return_value=(True, "1m", None))), \
                 mock.patch.object(gateway, "_run_strata_3080_switch", new=mock.AsyncMock(return_value="ok")) as m_sw:

                async def _worker(idx):
                    await coord.acquire(app, "swarm", None)
                    entered.append(idx)
                    await gate.wait()
                    await coord.release()

                tasks = [asyncio.create_task(_worker(i)) for i in range(1, 6)]
                await asyncio.sleep(0.05)
                # Exactly 4 entered concurrently (slot cap=4 for swarm), 5th blocked until release!
                self.assertEqual(len(entered), 4)
                self.assertEqual(m_sw.call_count, 1)
                gate.set()
                await asyncio.gather(*tasks)
                self.assertEqual(len(entered), 5)

        asyncio.run(_run())

    def test_live_basalt_overlay_discovers_and_protects_unknown_model(self):
        """Unknown model live on Basalt becomes listable and protected from eviction with zero Python edits."""
        ov = gateway._BASE_CATALOG.with_live_overlay(
            basalt_models=[{
                "id": "brand-new-model-70b",
                "status": {"value": "loaded"},
                "meta": {"n_ctx": 262144},
                "basalt": {"slots": 1},
            }]
        )
        models_map = gateway._build_gateway_models(ov)
        self.assertIn("brand-new-model-70b", models_map)
        self.assertTrue(ov.is_preserve_warm("brand-new-model-70b"))
        self.assertFalse(ov.get("brand-new-model-70b")["auto_selectable"])

    def test_video_request_when_4090_offline_returns_unavailable(self):
        """Video prompt with 4090 offline returns unavailable=True rather than silently routing to text-only M5."""
        b4090 = {"available": False, "reason": "gaming"}
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
        body = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "analyze this video"},
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                ],
            }]
        }
        async def _run():
            with mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={
                "is_trivial": False, "hard_coding": False, "hard_prob": 0.1,
                "multi_file": False, "ui_visual": True, "difficulty": "standard", "source": "ps5",
            })), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                return await gateway.resolve_gvs5h_auto_detailed({}, body, allow_apex=True)

        _mid, _reason, dec = asyncio.run(_run())
        self.assertTrue(dec.unavailable)


    def test_web_application_is_accepted_by_catalog_and_lease_helpers(self):
        """aiohttp.web.Application is a MutableMapping, not a dict — all app helpers must accept it!"""
        from aiohttp import web
        app = web.Application()
        app["live_catalog"] = gateway._BASE_CATALOG
        app["leases"] = {}
        self.assertIs(gateway._get_live_catalog(app), gateway._BASE_CATALOG)
        self.assertIsInstance(gateway._prune_leases(app), dict)
        gateway._set_session_affinity(app, "s1", True, model="qwen4-35b-a3b")
        self.assertEqual(gateway._get_session_affinity(app, "s1", True)["model"], "qwen4-35b-a3b")

    def test_exclusive_single_slot_lease_blocks_second_owner_same_profile(self):
        """Astra #4: Two owners cannot both hold leases on a 1-slot exclusive profile like mistral5-nano."""
        class _FakeReq(dict):
            def __init__(self, app, payload, client="c1"):
                super().__init__(client=client)
                self.app = app
                self._payload = payload
                self.headers = {}

            async def json(self):
                return self._payload

        app = {"leases": {}, "live_catalog": gateway._BASE_CATALOG}
        r1 = asyncio.run(gateway.gvs5h_lease_acquire(_FakeReq(app, {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "run-A"})))
        self.assertEqual(r1.status, 200)
        # Same owner renewal succeeds
        r1_ren = asyncio.run(gateway.gvs5h_lease_acquire(_FakeReq(app, {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "run-A"})))
        self.assertEqual(r1_ren.status, 200)
        # Different owner on 1-slot mistral5-nano MUST get 409!
        r2 = asyncio.run(gateway.gvs5h_lease_acquire(_FakeReq(app, {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "run-B"})))
        self.assertEqual(r2.status, 409)

    def test_dry_run_route_explain_never_mutates_session_affinity(self):
        """Astra #3: /v1/gvs5h/route dry-run must NEVER seed or mutate session_affinity."""
        class _FakeReq(dict):
            def __init__(self, app, payload):
                super().__init__(client="c1")
                self.app = app
                self._payload = payload
                self.headers = {"x-session-id": "dry-sess-1"}

            async def json(self):
                return self._payload

        app = {"leases": {}, "live_catalog": gateway._BASE_CATALOG}
        b4090 = {"available": True, "warm_model": "qwen4-35b-a3b", "loaded": True, "slots_total": 22, "slots_active": 0}
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}

        async def _run():
            with mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={
                "is_trivial": False, "hard_coding": False, "hard_prob": 0.1,
                "multi_file": False, "ui_visual": False, "difficulty": "standard", "source": "ps5",
            })), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                return await gateway.gvs5h_route_explain(_FakeReq(app, {"messages": [{"role": "user", "content": "hi"}]}))

        resp = asyncio.run(_run())
        self.assertEqual(resp.status, 200)
        self.assertFalse(app.get("session_affinity"), "Dry-run route_explain must not mutate session_affinity")

    def test_impossible_context_footprint_rejected_with_400(self):
        """Astra #5 / B8: 400K input + 240K max_tokens on 524K profile (no 1M fit for >1M) returns HTTP 400."""
        class _FakeReq(dict):
            def __init__(self, app, payload):
                super().__init__(client="c1")
                self.app = app
                self.headers = {}
                self._payload = payload

            async def json(self):
                return self._payload

        app = {"leases": {}, "live_catalog": gateway._BASE_CATALOG}
        # 900K tokens prompt + 240K max_tokens > 1M ctx on mistral5-nano-1m!
        body = {
            "model": "mistral5-nano-1m",
            "messages": [{"role": "user", "content": "x" * (900_000 * 3)}],
            "max_tokens": 240000,
        }
        resp = asyncio.run(gateway.chat(_FakeReq(app, body)))
        self.assertEqual(resp.status, 400)

    def test_idle_unleased_nano_does_not_hijack_home_and_respects_no_sub_and_modalities(self):
        """Gemini A3 / Opus #5: Idle unleased mistral5-nano must NOT hijack explicit 4090 home batches onto M5;
        busy/overnight overflow must respect X-GVS5H-No-Substitute and never send images to text-only M5."""
        class _FakeReq(dict):
            def __init__(self, app, headers=None, client="gvs5h-local"):
                super().__init__(client=client, telemetry={})
                self.app = app
                self.headers = headers or {}

        app = {
            "leases": {},
            "alt_basalt_inflight": 0,
            "alt_basalt_last_ts": 0.0,
            "live_catalog": gateway._BASE_CATALOG,
            "monitor_cache": {"nodes": {"rtx4090": {"live": {"active_slots": 0}}}},
        }
        m_home = gateway.MODELS["qwen4-35b-a3b"]
        body_txt = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "batch task"}]}

        async def _run_idle_nano():
            with mock.patch.object(gateway, "heavy_basalt_loaded", new=mock.AsyncMock(return_value="mistral5-nano")), \
                 mock.patch.object(gateway, "alt_basalt_active", new=mock.AsyncMock(return_value=False)), \
                 mock.patch.object(gateway, "basalt_up", new=mock.AsyncMock(return_value=True)), \
                 mock.patch.object(gateway, "to_basalt", new=mock.AsyncMock(return_value="BASALT")) as m_b, \
                 mock.patch.object(gateway, "external", new=mock.AsyncMock(return_value="M5")) as m_e:
                out = await gateway.strata(_FakeReq(app), body_txt, m_home)
                return out, m_b.call_count, m_e.call_count

        out, b_cnt, e_cnt = asyncio.run(_run_idle_nano())
        self.assertEqual(out, "BASALT")
        self.assertEqual(b_cnt, 1)
        self.assertEqual(e_cnt, 0)

        # Image payload during active overnight DeepSeek must NOT overflow to text-only M5!
        body_img = {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}],
        }
        async def _run_img_overflow():
            with mock.patch.object(gateway, "heavy_basalt_loaded", new=mock.AsyncMock(return_value="deepseek-v4.1-flash")), \
                 mock.patch.object(gateway, "alt_basalt_active", new=mock.AsyncMock(return_value=False)), \
                 mock.patch.object(gateway, "m5_splash_up", new=mock.AsyncMock(return_value=True)), \
                 mock.patch.object(gateway, "strata_3080_up", new=mock.AsyncMock(return_value=True)), \
                 mock.patch.object(gateway, "external", new=mock.AsyncMock(return_value="M5")) as m_e, \
                 mock.patch.object(gateway, "strata3080", new=mock.AsyncMock(return_value="3080")) as m_3:
                out = await gateway.strata(_FakeReq(app), body_img, m_home)
                return out, m_e.call_count, m_3.call_count

        out_img, m5_cnt, s3_cnt = asyncio.run(_run_img_overflow())
        self.assertEqual(out_img, "3080")
        self.assertEqual(m5_cnt, 0)
        self.assertEqual(s3_cnt, 1)

    def test_strata3080_reports_true_served_model_and_substituted_header(self):
        """Opus #4 / Astra #6: When 4090 mistral5-nano is served by mistral5-3080, header reports mistral5-3080 + X-GVS5H-Substituted=1."""
        class _FakeReq(dict):
            def __init__(self, app):
                super().__init__(client="c1", telemetry={}, requested_model="mistral5-nano")
                self.app = app
                self.headers = {}

        coord = gateway.Strata3080Coordinator(min_dwell_s=0.0)
        coord.active_profile = "mistral5"
        app = {"strata3080_coord": coord, "leases": {}, "live_catalog": gateway._BASE_CATALOG}
        captured_hdrs = {}

        async def _fake_proxy(req, url, body, headers=None, response_headers=None):
            captured_hdrs.update(response_headers or {})
            return "OK"

        async def _run():
            with mock.patch.object(gateway, "proxy", side_effect=_fake_proxy):
                return await gateway.strata3080(
                    _FakeReq(app),
                    {"model": "mistral5-nano", "messages": [{"role": "user", "content": "hi"}]},
                    gateway.MODELS["mistral5-3080"],
                )

        asyncio.run(_run())
        self.assertEqual(captured_hdrs.get("X-GVS5H-Served-Model"), "mistral5-3080")
        self.assertEqual(captured_hdrs.get("X-GVS5H-Substituted"), "1")

    def test_strata3080_coordinator_fills_all_4_swarm_slots_after_drain_and_rechecks_lease(self):
        """Astra #4: 4 queued swarm waiters fill all 4 slots concurrently after a 64k request drains."""
        async def _run():
            coord = gateway.Strata3080Coordinator(min_dwell_s=0.0)
            coord.active_profile = "64k"
            coord.inflight = 1
            app = {"leases": {}, "monitor_cache": {}}
            entered = []
            gate = asyncio.Event()

            with mock.patch.object(gateway, "strata_3080_probe_profile", new=mock.AsyncMock(return_value=(True, "64k", None))), \
                 mock.patch.object(gateway, "_run_strata_3080_switch", new=mock.AsyncMock(return_value="ok")) as m_sw:

                async def _swarm_w(i):
                    await coord.acquire(app, "swarm", None)
                    entered.append(i)
                    await gate.wait()
                    await coord.release()

                tasks = [asyncio.create_task(_swarm_w(i)) for i in range(4)]
                await asyncio.sleep(0.03)
                self.assertEqual(len(entered), 0)
                # Release the single 64k inflight request -> all 4 swarm workers must enter concurrently!
                await coord.release()
                await asyncio.sleep(0.06)
                self.assertEqual(len(entered), 4, f"Expected all 4 swarm workers concurrently, got {len(entered)}")
                self.assertEqual(m_sw.call_count, 1)
                gate.set()
                await asyncio.gather(*tasks)

        asyncio.run(_run())

    def test_build_monitor_state_coalesces_concurrent_probes_to_14_not_42(self):
        """Gemini A5: 3 concurrent _probe_* calls trigger ONE monitor refresh (14 probes, NOT 42)."""
        probe_count = {"n": 0}

        async def _slow_probe(*args, **kwargs):
            probe_count["n"] += 1
            await asyncio.sleep(0.02)
            return {}

        async def _run():
            app = {"session": object(), "monitor_cache": {"ts": 0.0, "nodes": None, "ha_recent": []}}
            with mock.patch.object(gateway, "_probe_json", side_effect=_slow_probe):
                await asyncio.gather(
                    gateway._probe_basalt_live(app),
                    gateway._probe_m5_live(app),
                    gateway._probe_3080_live(app),
                )

        asyncio.run(_run())
        self.assertEqual(probe_count["n"], 14, f"Expected 14 coalesced probes, got {probe_count['n']}")

    def test_gateway_circuit_breaker_opens_after_3_errors(self):
        """Gemini A7: 3 upstream errors within 5 min open the gateway breaker passed into select_route()."""
        app = {}
        gateway._record_gw_upstream_error(app, "qwen4-3080")
        gateway._record_gw_upstream_error(app, "qwen4-3080")
        self.assertEqual(gateway._gateway_breaker_telemetry(app), {})
        gateway._record_gw_upstream_error(app, "qwen4-3080")
        self.assertTrue(gateway._gateway_breaker_telemetry(app)["qwen4-3080"]["circuit_open"])
        gateway._record_gw_upstream_success(app, "qwen4-3080")
        self.assertEqual(gateway._gateway_breaker_telemetry(app), {})

    def test_session_affinity_435k_390k_300k_demotion_and_daily_auto_isolation(self):
        """Gemini A4 / Astra #5: 435K->1m promotes, 390K stays 1m (hysteresis), 300K demotes back to base; daily/auto isolated."""
        cat = gateway._BASE_CATALOG
        app = {"leases": {}, "live_catalog": cat}
        b4090 = {"available": True, "warm_model": "mistral5-nano", "loaded": True, "slots_total": 1, "slots_active": 0}
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}

        class _FakeReq(dict):
            def __init__(self, app, sid, run_id=""):
                super().__init__(client="c1")
                self.app = app
                self.headers = {"x-session-id": sid}
                if run_id:
                    self.headers["X-GVS5H-Run-Id"] = run_id

        async def _step(prompt_toks, allow_apex=True, sid="hyst-1"):
            body = {"messages": [{"role": "user", "content": "a" * (prompt_toks * 3)}]}
            with mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={
                "is_trivial": False, "hard_coding": True, "hard_prob": 0.95,
                "multi_file": False, "ui_visual": False, "difficulty": "frontier", "source": "ps5",
            })), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                return await gateway.resolve_gvs5h_auto_detailed(
                    app, body, allow_apex=allow_apex, request=_FakeReq(app, sid), persist_affinity=True
                )

        m1, _, d1 = asyncio.run(_step(435_000, True))
        self.assertEqual(m1, "mistral5-nano-1m")
        self.assertEqual(d1.base_model, "mistral5-nano")
        self.assertEqual(gateway._get_session_affinity(app, "hyst-1", True)["model"], "mistral5-nano")
        self.assertEqual(gateway._get_session_affinity(app, "hyst-1", True)["promoted_model"], "mistral5-nano-1m")

        m2, _, _ = asyncio.run(_step(390_000, True))
        self.assertEqual(m2, "mistral5-nano-1m")

        m3, _, d3 = asyncio.run(_step(300_000, True))
        self.assertEqual(m3, "mistral5-nano")
        self.assertIsNone(d3.promotion_applied)
        self.assertIsNone(gateway._get_session_affinity(app, "hyst-1", True)["promoted_model"])

        # Daily scope must be completely isolated from Auto scope on the same session id!
        m_daily, _, _ = asyncio.run(_step(1000, allow_apex=False, sid="hyst-1"))
        self.assertNotIn("mistral5", m_daily)
        self.assertEqual(gateway._get_session_affinity(app, "hyst-1", True)["model"], "mistral5-nano")

    def test_gvs5h_presets_embeds_live_catalog_and_run_id_passes_to_route(self):
        """Gemini A1 & A8: /v1/gvs5h/presets embeds live catalog; X-GVS5H-Run-Id lets lease owner reuse own 1-slot lease."""
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"presets": {"nano-solo": {"engine": "single_retry"}}}, tf)
            tpath = tf.name
        try:
            class _Req(dict):
                def __init__(self, app):
                    super().__init__(client="c1")
                    self.app = app
                    self.headers = {"X-GVS5H-Run-Id": "owner-1"}

            app = {
                "live_catalog": gateway._BASE_CATALOG,
                "leases": {"l1": {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "owner-1", "expires_at": 1e18}},
            }
            with mock.patch.object(gateway, "GVS5H_PRESETS_SERVE", tpath):
                resp = asyncio.run(gateway.gvs5h_presets(_Req(app)))
            payload = json.loads(resp.body.decode("utf-8"))
            self.assertIn("catalog", payload)
            self.assertIn("mistral5-nano", payload["catalog"]["models"])

            # Owner with matching X-GVS5H-Run-Id is allowed to route onto its own leased 1-slot mistral5-nano!
            b4090 = {"available": True, "warm_model": "mistral5-nano", "loaded": True, "slots_total": 1, "slots_active": 0}
            m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
            s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
            async def _run_owner():
                with mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={
                    "is_trivial": False, "hard_coding": True, "hard_prob": 0.95,
                    "multi_file": False, "ui_visual": False, "difficulty": "frontier", "source": "ps5",
                })), \
                     mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                     mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                     mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                    return await gateway.resolve_gvs5h_auto_detailed(
                        app, {"messages": [{"role": "user", "content": "hard proof"}]}, allow_apex=True, request=_Req(app)
                    )
            mid_owner, _, _ = asyncio.run(_run_owner())
            self.assertEqual(mid_owner, "mistral5-nano")
        finally:
            Path(tpath).unlink(missing_ok=True)

    def test_tool_continuation_skips_redundant_ps5_and_swarm_hard_effort_never_none(self):
        """Opus non-blocking: Tool-continuation turns reuse cached PS5 classification; swarm hard effort never resolves to 'none'."""
        class _Req(dict):
            def __init__(self, app):
                super().__init__(client="c1")
                self.app = app
                self.headers = {"X-Session-Id": "tool-sess-1"}

        app = {"live_catalog": gateway._BASE_CATALOG}
        b4090 = {"available": True, "warm_model": "qwen4-35b-a3b", "loaded": True, "slots_total": 22, "slots_active": 0}
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
        ps5_mock = mock.AsyncMock(return_value={
            "is_trivial": False, "hard_coding": False, "hard_prob": 0.1,
            "ui_visual": False, "difficulty": "standard", "source": "ps5",
        })

        async def _run():
            with mock.patch.object(gateway, "_ps5_classify_unified", new=ps5_mock), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)):
                # Turn 1: initial user prompt calls PS5 once
                m1, r1, _ = await gateway.resolve_gvs5h_auto_detailed(
                    app,
                    {"messages": [{"role": "user", "content": "Refactor parser.py"}]},
                    allow_apex=True,
                    request=_Req(app),
                    persist_affinity=True,
                )
                # Turn 2: tool-continuation turn with same user_text MUST NOT call PS5 again!
                m2, r2, _ = await gateway.resolve_gvs5h_auto_detailed(
                    app,
                    {"messages": [
                        {"role": "user", "content": "Refactor parser.py"},
                        {"role": "assistant", "content": "reading"},
                        {"role": "tool", "content": "file contents"},
                    ]},
                    allow_apex=True,
                    request=_Req(app),
                    persist_affinity=True,
                )
                return m1, r1, m2, r2

        m1, _r1, m2, r2 = asyncio.run(_run())
        self.assertEqual(ps5_mock.call_count, 1)
        self.assertEqual(m1, m2)
        self.assertIn("tool_step_cache", r2)

        # Verify apply_auto_effort never yields 'none' for hard tasks on swarm/micro profiles
        for mid in ("qwen4-35b-a3b-swarm", "qwen4-35b-a3b-swarm-32k", "muse-glimmer-1.5-swarm", "qwen4-3080-swarm", "qwen4-3080-micro"):
            rec = gateway._BASE_CATALOG.get(mid)
            out = gateway.apply_auto_effort({}, mid, rec, hard=True, cat=gateway._BASE_CATALOG)
            self.assertNotIn(out.get("reasoning_effort"), (None, "", "none", "off"), f"{mid} got {out}")

    def test_r4_chat_tool_continuation_direct_eligibility_sampling_and_atomic_reservations(self):
        """Gemini #3, Astra #3/#4, User DeepSeek anti-loop: end-to-end gateway.chat() tool cache, direct modality/tool 400s, DeepSeek sampling_defaults, and atomic probe reservations."""
        class _FakeReq(dict):
            def __init__(self, app, body_dict, headers=None):
                super().__init__(client="c1")
                self.app = app
                self._body = body_dict
                self.headers = dict(headers or {})

            async def json(self):
                return self._body

        app = {"live_catalog": gateway._BASE_CATALOG, "leases": {}, "active_reservations": {}}
        b4090 = {"available": True, "warm_model": "qwen4-35b-a3b", "loaded": True, "slots_total": 22, "slots_active": 0}
        m5 = {"available": True, "model": gateway.QWEN4_M5_MODEL, "ctx": 1048576, "profile": "1m"}
        s3080 = {"available": True, "model": gateway.QWEN4_3080_MODEL, "ctx": 65536, "profile": "64k"}
        ps5_mock = mock.AsyncMock(return_value={
            "is_trivial": False, "hard_coding": True, "hard_prob": 0.95,
            "ui_visual": False, "difficulty": "frontier", "source": "ps5",
        })
        captured_bodies = []

        async def _fake_strata(req, body, m):
            captured_bodies.append(dict(body))
            return gateway.web.json_response({"ok": True}, status=200)

        async def _run_chat_checks():
            with mock.patch.object(gateway, "_ps5_classify_unified", new=ps5_mock), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value=m5)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value=s3080)), \
                 mock.patch.object(gateway, "strata", side_effect=_fake_strata):
                # Turn 1 (user) -> calls PS5 once and persists turn_cls via chat()!
                req1 = _FakeReq(app, {"model": "gvs5h-auto", "messages": [{"role": "user", "content": "Prove lock-free safety"}]}, {"X-Session-Id": "chat-s1"})
                r1 = await gateway.chat(req1)
                self.assertEqual(r1.status, 200)
                # Turn 2 (tool continuation, same user_text) -> MUST hit tool_step_cache with ZERO extra PS5 calls!
                req2 = _FakeReq(app, {
                    "model": "gvs5h-auto",
                    "messages": [
                        {"role": "user", "content": "Prove lock-free safety"},
                        {"role": "assistant", "content": "running tool"},
                        {"role": "tool", "content": "ok"},
                    ],
                }, {"X-Session-Id": "chat-s1"})
                r2 = await gateway.chat(req2)
                self.assertEqual(r2.status, 200)
                self.assertIn("tool_step_cache", req2.get("route_reason", ""))
                self.assertEqual(ps5_mock.call_count, 1)

                # Direct dispatch rejects video on 3080, image on text-only M5, tools on DeepSeek!
                r_vid3080 = await gateway.chat(_FakeReq(app, {
                    "model": "qwen4-3080",
                    "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}}]}],
                }))
                self.assertEqual(r_vid3080.status, 400)
                r_imgm5 = await gateway.chat(_FakeReq(app, {
                    "model": "qwen4-m5-pro",
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}],
                }))
                self.assertEqual(r_imgm5.status, 400)
                r_dstools = await gateway.chat(_FakeReq(app, {
                    "model": "deepseek-v4.1-flash",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                }))
                self.assertEqual(r_dstools.status, 400)

                # Direct DeepSeek call applies catalog sampling_defaults (anti-loop temp=1.0, top_p=0.95, pp=0.15)!
                r_ds_ok = await gateway.chat(_FakeReq(app, {
                    "model": "deepseek-v4.1-flash",
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.2,
                }))
                self.assertEqual(r_ds_ok.status, 200)
                ds_body = captured_bodies[-1]
                self.assertEqual(ds_body.get("temperature"), 1.0)
                self.assertEqual(ds_body.get("top_p"), 0.95)
                self.assertEqual(ds_body.get("presence_penalty"), 0.15)

        asyncio.run(_run_chat_checks())

        # Atomic reservations block conflicting lease acquisition during async probes, and M5 honors exclusive leases!
        async def _run_reservation_checks():
            app2 = {"live_catalog": gateway._BASE_CATALOG, "leases": {}, "active_reservations": {}}
            probe_started = asyncio.Event()
            release_probe = asyncio.Event()

            async def _paused_3080_probe(_app):
                probe_started.set()
                await release_probe.wait()
                return True, "swarm", ""

            coord3080 = gateway.Strata3080Coordinator()
            with mock.patch.object(gateway, "strata_3080_probe_profile", side_effect=_paused_3080_probe):
                t_acq = asyncio.create_task(coord3080.acquire(app2, "swarm", _FakeReq(app2, {}, {"X-GVS5H-Run-Id": "run-a"})))
                await probe_started.wait()
                # Conflicting lease during async 3080 probe MUST get HTTP 409!
                l_resp = await gateway.gvs5h_lease_acquire(_FakeReq(app2, {"node": "rtx3080", "profile": "mistral5", "run_id": "run-b"}))
                self.assertEqual(l_resp.status, 409)
                release_probe.set()
                await t_acq
                await coord3080.release()

            # Exclusive M5 lease blocks another owner's SplashM5Coordinator.acquire!
            app2["leases"]["l-m5"] = {"node": "m5_pro", "profile": "1m", "run_id": "owner-m5", "expires_at": 1e18}
            coord_m5 = gateway.SplashM5Coordinator()
            with self.assertRaises(gateway.SplashM5LeaseConflictError):
                await coord_m5.acquire(app2, "1m", _FakeReq(app2, {}, {"X-GVS5H-Run-Id": "other-owner"}))

        asyncio.run(_run_reservation_checks())

    def test_r5_concurrent_unleased_traffic_queues_while_conflicting_leases_stay_409(self) -> None:
        """Gemini #1 / Opus N1 / Astra #4: Concurrent unleased traffic on 4090/M5/3080 MUST queue (200), while competing lease acquires get 409 during both probe AND upstream stream!"""
        class _FakeReq(dict):
            def __init__(self, app, body=None, headers=None, client="client-a"):
                super().__init__(client=client)
                self.app = app
                self._body = body or {}
                self.headers = headers or {}
            async def json(self):
                return self._body

        async def _run():
            # 1. Two concurrent unleased Nano requests on 4090 both succeed (200, 200), NOT 409!
            app = {"live_catalog": gateway._BASE_CATALOG, "leases": {}, "active_reservations": {}}
            t1_in = asyncio.Event()
            t1_go = asyncio.Event()
            calls = []

            async def _fake_to_basalt(req, body, m):
                calls.append(body.get("model"))
                if len(calls) == 1:
                    t1_in.set()
                    await t1_go.wait()
                return gateway.web.json_response({"ok": True}, status=200)

            with mock.patch.object(gateway, "basalt_up", new=mock.AsyncMock(return_value=True)), \
                 mock.patch.object(gateway, "heavy_basalt_loaded", new=mock.AsyncMock(return_value=None)), \
                 mock.patch.object(gateway, "alt_basalt_active", new=mock.AsyncMock(return_value=False)), \
                 mock.patch.object(gateway, "to_basalt", side_effect=_fake_to_basalt):
                # Nano + Nano
                r1_task = asyncio.create_task(gateway.strata(_FakeReq(app), {"model": "mistral5-nano", "messages": []}, gateway.MODELS["mistral5-nano"]))
                await asyncio.wait_for(t1_in.wait(), 2)
                # Competing lease during active Nano stream MUST get 409 (Astra #4), EVEN when same API-key client omits run_id (Gemini #5)!
                l_409 = await gateway.gvs5h_lease_acquire(_FakeReq(app, {"node": "rtx4090", "profile": "deepseek-v4.1-flash", "run_id": "run-b"}))
                self.assertEqual(l_409.status, 409)
                l_409_same_client = await gateway.gvs5h_lease_acquire(_FakeReq(app, {"node": "rtx4090", "profile": "deepseek-v4.1-flash"}))
                self.assertEqual(l_409_same_client.status, 409)
                # Second unleased Nano request MUST return 200, NOT 409 (Opus N1 / Gemini #1)!
                r2 = await gateway.strata(_FakeReq(app), {"model": "mistral5-nano", "messages": []}, gateway.MODELS["mistral5-nano"])
                self.assertEqual(r2.status, 200)
                # Home streaming + Glimmer arriving MUST return 200, NOT 409!
                t1_go.set()
                r1 = await r1_task
                self.assertEqual(r1.status, 200)

                calls.clear()
                t1_in.clear()
                t1_go.clear()
                rh_task = asyncio.create_task(gateway.strata(_FakeReq(app), {"model": "qwen4-35b-a3b", "messages": []}, gateway.MODELS["qwen4-35b-a3b"]))
                await asyncio.wait_for(t1_in.wait(), 2)
                rg = await gateway.strata(_FakeReq(app), {"model": "muse-glimmer-1.5", "messages": []}, gateway.MODELS["muse-glimmer-1.5"])
                self.assertEqual(rg.status, 200)
                t1_go.set()
                self.assertEqual((await rh_task).status, 200)

            # 2. Three concurrent M5 requests during cold probe ALL queue and succeed, while competing lease gets 409 during BOTH probe AND active stream!
            app_m5 = {"live_catalog": gateway._BASE_CATALOG, "leases": {}, "active_reservations": {}}
            p_start, p_go = asyncio.Event(), asyncio.Event()

            async def _m5_probe(_app):
                p_start.set()
                await p_go.wait()
                return True, "1m", None

            coord_m5 = gateway.SplashM5Coordinator()
            with mock.patch.object(gateway, "m5_splash_probe_profile", side_effect=_m5_probe):
                a1 = asyncio.create_task(coord_m5.acquire(app_m5, "1m", _FakeReq(app_m5)))
                await asyncio.wait_for(p_start.wait(), 2)
                # Competing lease during probe -> 409
                self.assertEqual((await gateway.gvs5h_lease_acquire(_FakeReq(app_m5, {"node": "m5_pro", "profile": "1m", "run_id": "run-x"}))).status, 409)
                # Two more normal unleased M5 requests arrive during probe -> MUST wait, NOT raise 409!
                a2 = asyncio.create_task(coord_m5.acquire(app_m5, "1m", _FakeReq(app_m5)))
                a3 = asyncio.create_task(coord_m5.acquire(app_m5, "1m", _FakeReq(app_m5)))
                p_go.set()
                rid1 = await asyncio.wait_for(a1, 2)
                # Competing lease during active M5 upstream stream -> STILL 409 (Astra #4)!
                self.assertEqual((await gateway.gvs5h_lease_acquire(_FakeReq(app_m5, {"node": "m5_pro", "profile": "1m", "run_id": "run-x"}))).status, 409)
                await coord_m5.release(res_id=rid1)
                rid2 = await asyncio.wait_for(a2, 2)
                await coord_m5.release(res_id=rid2)
                rid3 = await asyncio.wait_for(a3, 2)
                await coord_m5.release(res_id=rid3)
                self.assertEqual(len(app_m5["active_reservations"]), 0)

            # 3. Two concurrent 3080 mistral5 requests during probe BOTH succeed, while competing lease gets 409 during BOTH probe AND active stream!
            app_3080 = {"live_catalog": gateway._BASE_CATALOG, "leases": {}, "active_reservations": {}}
            p3_start, p3_go = asyncio.Event(), asyncio.Event()

            async def _3080_probe(_app):
                p3_start.set()
                await p3_go.wait()
                return True, "mistral5", None

            coord_3 = gateway.Strata3080Coordinator()
            with mock.patch.object(gateway, "strata_3080_probe_profile", side_effect=_3080_probe):
                b1 = asyncio.create_task(coord_3.acquire(app_3080, "mistral5", _FakeReq(app_3080)))
                await asyncio.wait_for(p3_start.wait(), 2)
                self.assertEqual((await gateway.gvs5h_lease_acquire(_FakeReq(app_3080, {"node": "rtx3080", "profile": "swarm", "run_id": "run-y"}))).status, 409)
                b2 = asyncio.create_task(coord_3.acquire(app_3080, "mistral5", _FakeReq(app_3080)))
                p3_go.set()
                r3_1 = await asyncio.wait_for(b1, 2)
                # Competing lease during active 3080 upstream stream -> STILL 409 (Astra #4)!
                self.assertEqual((await gateway.gvs5h_lease_acquire(_FakeReq(app_3080, {"node": "rtx3080", "profile": "swarm", "run_id": "run-y"}))).status, 409)
                await coord_3.release(res_id=r3_1)
                r3_2 = await asyncio.wait_for(b2, 2)
                await coord_3.release(res_id=r3_2)
                self.assertEqual(len(app_3080["active_reservations"]), 0)

            # 4. Astra #3: build_monitor_state exposes active leases (leased=True) on rtx4090/rtx3080/m5pro!
            app_mon = {
                "live_catalog": gateway._BASE_CATALOG,
                "leases": {},
                "active_reservations": {},
                "monitor_cache": {
                    "ts": 1e18,
                    "nodes": {
                        "rtx4090": {"available": True, "active_model": "mistral5-nano", "loaded": True},
                        "rtx3080": {"available": True},
                        "m5pro": {"ok": True},
                    },
                    "ha_recent": [],
                },
            }
            l_acq = await gateway.gvs5h_lease_acquire(_FakeReq(app_mon, {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "run-mon"}))
            self.assertEqual(l_acq.status, 200)
            ms = await gateway.build_monitor_state(app_mon)
            self.assertTrue(ms["nodes"]["rtx4090"]["leased"])
            self.assertFalse(ms["nodes"]["rtx3080"]["leased"])

            # 5. Gemini #3 + Astra #3/#5 (Round 8/9): heavy_is_protected MUST return 409 (never fall through to to_basalt)
            # when no_sub=False and 3080 is down, for protected DeepSeek, unknown models, AND namespaced custom/* models!
            for loaded_m in ("deepseek-v4.1-flash", "custom-unknown-999b", "custom/mistral5-nano"):
                app_prot = {"live_catalog": gateway._BASE_CATALOG, "leases": {}, "active_reservations": {}}
                basalt_called = False

                async def _spy_basalt(*a, **kw):
                    nonlocal basalt_called
                    basalt_called = True
                    return gateway.web.json_response({"ok": True})

                async def _no_3080(_app):
                    return False

                async def _heavy(_app):
                    return loaded_m

                with mock.patch.object(gateway, "heavy_basalt_loaded", side_effect=_heavy), \
                     mock.patch.object(gateway, "strata_3080_up", side_effect=_no_3080), \
                     mock.patch.object(gateway, "to_basalt", side_effect=_spy_basalt):
                    resp_p = await gateway.strata(
                        _FakeReq(app_prot, headers={}),
                        {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": "hi"}]},
                        gateway.MODELS["muse-glimmer-1.5"],
                    )
                self.assertEqual(resp_p.status, 409, f"expected 409 for protected {loaded_m}")
                self.assertFalse(basalt_called, f"to_basalt must NOT be called when {loaded_m} is protected")

        asyncio.run(_run())

    def test_r13_3080_1m_overlay_and_legacy_64k_protection(self) -> None:
        """Round 13 (Gemini #4 + Astra #5 + Opus NB): live 3080 overlay never clobbers 1M ctx; active legacy 64K blocks 1M swap; 1x64K detects 64k."""
        # 1. Opus NB: 1-slot 64K detects "64k", NOT "1m"
        self.assertEqual(gateway._detect_strata_3080_profile(1, 65536, model_id="qwen4-3080"), "64k")
        self.assertEqual(gateway._detect_strata_3080_profile(2, 65536, model_id="qwen4-3080"), "64k")
        self.assertEqual(gateway._detect_strata_3080_profile(1, 1048576, model_id="qwen4-3080"), "1m")

        # 2. Gemini #4: live overlay for micro/swarm/256k/legacy 64k never clobbers qwen4-3080 (1M) ctx
        for slots, ctx in ((8, 16384), (4, 32768), (1, 262144), (2, 65536)):
            ov = gateway._BASE_CATALOG.with_live_overlay(
                strata_3080_status={"loaded": True, "model": "qwen4-3080", "concurrency": {"serving": slots}, "context": {"native": ctx}}
            )
            self.assertEqual(ov.ctx_of("qwen4-3080"), 1048576, (slots, ctx))

        # 3. Astra #5: Active legacy 64K worker (serving=2, native=65536, in_flight=1) stays profile="64k" and returns unavailable=True for 1M request
        st = {"service": "strata", "loaded": True, "model": "qwen4-3080", "context": {"native": 65536}, "concurrency": {"serving": 2}, "activity": {"in_flight": 1}, "vision": {"available": True}}
        n3 = gateway._build_rtx3080_node(st, None, None, None)
        self.assertEqual(n3["profile"], "64k")
        self.assertNotEqual(n3["active_model"], "qwen4-3080")
        with mock.patch.object(gateway, "build_monitor_state", new=mock.AsyncMock(return_value={"nodes": {"rtx3080": n3}})), \
             mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value={"available": False})), \
             mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value={"available": False})), \
             mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={"difficulty": "standard"})), \
             mock.patch.object(gateway, "log"):
            body = {"messages": [{"role": "user", "content": "A" * 1000000}]}
            _, _, dec = asyncio.run(gateway.resolve_gvs5h_auto_detailed({"session": object()}, body))
            self.assertTrue(dec.unavailable, (n3, dec))

    def test_r19_gateway_auto_daily_queue_on_busy_3080_and_strict_drain(self) -> None:
        """Opus R18 B1 + Astra R18 #2c/#5: gvs5h-auto/daily queue onto busy catalogued 3080 (never 503), and failed drain probe never switches."""
        st_busy = {
            "service": "strata",
            "loaded": True,
            "model": "qwen4-3080",
            "context": {"native": 32768},
            "concurrency": {"serving": 4},
            "activity": {"in_flight": 1},
            "vision": {"available": True},
        }
        st_idle = dict(st_busy, activity={"in_flight": 0})
        n3_sw = gateway._build_rtx3080_node(st_busy, None, None, None)

        # 1. Opus R18 B1: With 4090 gaming, M5 off, 3080 busy on swarm (32K), and 150K-char prompt,
        # BOTH gvs5h-auto and gvs5h-daily resolve to qwen4-3080 (1M) so Strata3080Coordinator queues and drains!
        for allow_apex in (True, False):
            with mock.patch.object(gateway, "build_monitor_state", new=mock.AsyncMock(return_value={"nodes": {"rtx3080": n3_sw}})), \
                 mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value={"available": False, "reason": "gaming"})), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value={"available": False})), \
                 mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={"difficulty": "standard"})):
                mid, _why, dec = asyncio.run(
                    gateway.resolve_gvs5h_auto_detailed(
                        {"session": object(), "leases": {}},
                        {"messages": [{"role": "user", "content": "x" * 150000}]},
                        allow_apex=allow_apex,
                    )
                )
                self.assertFalse(dec.unavailable, (allow_apex, dec))
                self.assertEqual(mid, "qwen4-3080", (allow_apex, mid, dec))

        # 2. Astra R18 #5: Failed drain probe (HTTP 503 after initial busy swarm) MUST fail closed (0 switches), while drained succeeds (1 switch)
        class _Resp:
            def __init__(self, payload):
                self.status = payload if isinstance(payload, int) else 200
                self._p = payload
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False
            async def json(self, **_kw):
                return self._p

        class _SeqSess:
            def __init__(self, seq):
                self.seq = seq
                self.i = 0
            def get(self, *_a, **_kw):
                v = self.seq[min(self.i, len(self.seq) - 1)]
                self.i += 1
                return _Resp(v)

        async def _run_drain(seq):
            coord = gateway.Strata3080Coordinator(min_dwell_s=0.0)
            app = {"session": _SeqSess(seq), "leases": {}, "monitor_cache": {}}
            with mock.patch.object(gateway, "strata_3080_game_watch", new=mock.AsyncMock(return_value={})), \
                 mock.patch.object(gateway, "_run_strata_3080_switch", new=mock.AsyncMock(return_value="ok")) as sw:
                try:
                    rid = await coord.acquire(app, "1m", None)
                    await coord.release(res_id=rid)
                    return True, sw.call_count
                except gateway.Strata3080UnavailableError:
                    return False, sw.call_count

        ok_503, sw_503 = asyncio.run(_run_drain([st_busy, 503]))
        self.assertEqual((ok_503, sw_503), (False, 0))
        ok_dr, sw_dr = asyncio.run(_run_drain([st_busy, st_busy, st_idle, st_idle]))
        self.assertEqual((ok_dr, sw_dr), (True, 1))

    def test_r21_discovered_4090_reuse_and_3080_probe_consistency(self):
        """Opus R21 blocker + Astra R21 #2/#5 + Opus NB1: discovered 4090 reuse, prefixed foreign 3080, and incomplete 3080 status."""
        # 1. Discovered uncatalogued 4090 model keeps turn-2 session affinity and busy-slot explicit reuse in gateway Auto!
        live_cat = gateway._BASE_CATALOG.with_live_overlay(
            basalt_models=[{"id": "llama-4-scout-109b", "status": {"value": "loaded"}, "meta": {"n_ctx": 131072, "slots": 4}}]
        )
        for slots_active, prompt, sess_m in (
            (0, "now make it rhyme", "llama-4-scout-109b"),
            (1, "Use llama-4-scout-109b to explain this", None),
        ):
            app_u = {"session": object(), "leases": {}, "live_catalog": live_cat}
            if sess_m:
                gateway._set_session_affinity(app_u, "u-sess", True, model=sess_m)
            b4090 = {"available": True, "warm_model": "llama-4-scout-109b", "loaded": True, "slots_total": 4, "slots_active": slots_active}
            with mock.patch.object(gateway, "_probe_basalt_live", new=mock.AsyncMock(return_value=b4090)), \
                 mock.patch.object(gateway, "_probe_3080_live", new=mock.AsyncMock(return_value={"available": True, "loaded": False, "model": "qwen4-3080", "ctx": 1048576})), \
                 mock.patch.object(gateway, "_probe_m5_live", new=mock.AsyncMock(return_value={"available": True, "model": "qwen4-m5-pro", "ctx": 1048576})), \
                 mock.patch.object(gateway, "_ps5_classify_unified", new=mock.AsyncMock(return_value={"difficulty": "standard"})):
                req_u = mock.MagicMock()
                req_u.headers = {"X-Session-Id": "u-sess"}
                mid, _why, dec = asyncio.run(
                    gateway.resolve_gvs5h_auto_detailed(
                        app_u,
                        {"messages": [{"role": "user", "content": prompt}]},
                        allow_apex=True,
                        request=req_u,
                    )
                )
                self.assertFalse(dec.unavailable, (slots_active, dec))
                self.assertEqual(mid, "llama-4-scout-109b", (slots_active, mid, dec))

        # 2. Prefixed foreign 3080 model stays foreign through _probe_3080_live, and missing/no-model/unloaded-no-auto statuses fail closed!
        n3_pref = gateway._build_rtx3080_node(
            {"service": "strata", "loaded": True, "model": "openai/qwen4-3080", "context": {"native": 1048576}, "concurrency": {"serving": 1}, "activity": {"in_flight": 0}},
            None, None, None,
        )
        self.assertEqual((n3_pref["active_model"], n3_pref["profile"]), ("openai/qwen4-3080", ""))
        with mock.patch.object(gateway, "build_monitor_state", new=mock.AsyncMock(return_value={"nodes": {"rtx3080": n3_pref}})):
            p3 = asyncio.run(gateway._probe_3080_live({"session": object()}))
        self.assertEqual((p3["model"], p3["profile"]), ("openai/qwen4-3080", None))

        for bad_st in (
            {"service": "strata", "loaded": True, "context": {"native": 1048576}, "concurrency": {"serving": 1}, "activity": {"in_flight": 0}},
            {"service": "strata", "loaded": True, "model": "none", "context": {"native": 1048576}, "concurrency": {"serving": 1}, "activity": {"in_flight": 0}},
            {"service": "strata", "loaded": False, "model": "qwen4-3080", "context": {"native": 1048576}, "concurrency": {"serving": 1}, "activity": {"in_flight": 0}},
            {"service": "strata", "loaded": False, "auto_load": True, "model": "qwen4-3080", "activity": {"in_flight": 1}},
            {"loaded": True, "model": "qwen4-3080", "context": {"native": 1048576}, "concurrency": {"serving": 1}, "activity": {"in_flight": 0}},
            {"service": "other", "loaded": True, "model": "qwen4-3080", "context": {"native": 1048576}, "concurrency": {"serving": 1}, "activity": {"in_flight": 0}},
        ):
            n3_bad = gateway._build_rtx3080_node(
                bad_st,
                {"engine": {"model": "qwen4-3080"}, "live": {"running": 0}},
                None,
                {"data": [{"id": "qwen4-3080"}]},
            )
            self.assertFalse(n3_bad["available"], (bad_st, n3_bad))


if __name__ == "__main__":
    unittest.main()
