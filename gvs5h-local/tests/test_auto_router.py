"""Unit tests for Auto/Daily 2-mode PS5 router, sticky tiering, and gaming-GPU offload."""

from __future__ import annotations

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import acp_bridge, gateway, presets, router, solver


def _cluster(
    *,
    r4_state: str = "available",
    r4_model: str | None = "qwen4-35b-a3b",
    r3_state: str = "available",
    r3_model: str | None = "qwen4-3080",
    m5_ok: bool = True,
    m5_free: int = 60,
) -> dict:
    mon = {
        "nodes": {
            "rtx4090": {
                "state": r4_state,
                "gaming": r4_state == "gaming",
                "available": r4_state in ("available", "idle_unloaded"),
                "wakeable": r4_state == "idle_unloaded",
                "active_model": r4_model if r4_state == "available" else None,
            },
            "rtx3080": {
                "state": r3_state,
                "gaming": r3_state == "gaming",
                "available": r3_state in ("available", "idle_unloaded"),
                "wakeable": r3_state == "idle_unloaded",
                "active_model": r3_model if r3_state == "available" else None,
            },
            "ps5": {"online": True, "state": "available"},
        }
    }
    return gateway.parse_cluster_availability(
        mon,
        m5_ok,
        {"free_pct": m5_free, "min_free_pct": 15, "splash_ready": m5_ok},
    )


class TestAutoDailyRouter(unittest.TestCase):
    def setUp(self) -> None:
        # Opus R18 N4: Isolate telemetry DB per test so prior telemetry entries never affect router unit tests!
        self._tel_tmp = tempfile.TemporaryDirectory()
        self._tel_patch = mock.patch.dict("os.environ", {"GVS5H_TELEMETRY_DB": str(Path(self._tel_tmp.name) / "tel.sqlite")})
        self._tel_patch.start()
        from gvs5h_local import telemetry as _tel
        _tel._DEFAULT_STORE = None

    def tearDown(self) -> None:
        from gvs5h_local import telemetry as _tel
        _tel._DEFAULT_STORE = None
        self._tel_patch.stop()
        self._tel_tmp.cleanup()

    def test_idle_unloaded_is_wakeable_and_available_while_gaming_is_blocked(self) -> None:
        c_idle = _cluster(r4_state="idle_unloaded", r3_state="idle_unloaded")
        self.assertTrue(c_idle["rtx4090"]["available"])
        self.assertTrue(c_idle["rtx4090"]["wakeable"])
        self.assertFalse(c_idle["rtx4090"]["gaming"])
        self.assertTrue(c_idle["rtx3080"]["available"])
        self.assertTrue(c_idle["rtx3080"]["wakeable"])

        c_game = _cluster(r4_state="gaming", r3_state="vram_blocked")
        self.assertFalse(c_game["rtx4090"]["available"])
        self.assertTrue(c_game["rtx4090"]["gaming"])
        self.assertFalse(c_game["rtx3080"]["available"])

    def test_auto_mode_work_types_and_upward_only_sticky_tier(self) -> None:
        c_home = _cluster(r4_state="available", r4_model="qwen4-35b-a3b")

        # Everyday verified single_code -> home-race
        r1 = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": False},
            c_home,
            has_verify_cmd=True,
            prompt_chars=4000,
        )
        self.assertEqual(r1["orchestrator_model"], "qwen4-35b-a3b")
        self.assertEqual(r1["solve_preset"], "home-race")
        self.assertEqual(r1["sticky_4090_tier"], "home")
        self.assertIn("[ps5-auto]", r1["summary"])

        # Unverified or weak-verify single_code -> gvs5h-qwen4-256k-board (zero 4090 swap)
        r2 = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": True},
            c_home,
            has_verify_cmd=False,
        )
        self.assertEqual(r2["solve_preset"], "gvs5h-qwen4-256k-board")

        # Verified manager-needed 35B single_code -> apex-multi (fast 35B GVS5H)
        r2b = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": True},
            c_home,
            has_verify_cmd=True,
        )
        self.assertEqual(r2b["solve_preset"], "apex-multi")

        # hard_reasoning -> auto-escalates to Mistral 5 Nano solo default (3080 arm orchestrates so 4090 stays warm; board is opt-in or verify-fail fallback)
        r3 = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True},
            c_home,
            sticky_4090_tier="home",
        )
        self.assertEqual(r3["orchestrator_model"], "qwen4-3080")
        self.assertEqual(r3["solve_preset"], "nano-solo")
        self.assertEqual(r3["sticky_4090_tier"], "apex")

        # hard_reasoning with strong verify & no manager -> fast Mistral 5 Nano nano-solo orchestrated by 3080 arm
        r3b = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": False},
            c_home,
            has_verify_cmd=True,
            prompt_chars=12000,
        )
        self.assertEqual(r3b["orchestrator_model"], "qwen4-3080")
        self.assertEqual(r3b["solve_preset"], "nano-solo")

        # Next turn is quick_chat -> stays sticky on apex (3080 orchestrator preserves warm 4090 Mistral KV cache)
        r4 = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_apex": False, "needs_manager": False},
            c_home,
            sticky_4090_tier=r3["sticky_4090_tier"],
        )
        self.assertEqual(r4["orchestrator_model"], "qwen4-3080")
        self.assertEqual(r4["sticky_4090_tier"], "apex")

        # bulk_batch context autoscaling (aligned to Basalt max-running=22 + Splash m5_max_lanes=2):
        # - GVS5H_WORKER_TOOLS=0 & <=20K chars (unverified) -> cascade-32 (32 slots: 22x 4090 + 2x M5 micro + 8x 3080 micro)
        # - GVS5H_WORKER_TOOLS=0 & <=20K chars (verified)   -> cascade-fast-22 (same 32 slots, minimal effort, no gate)
        # - <=56K chars (or tools=1) -> cascade-28-32k (28 slots: 22x 4090 + 2x M5 64K + 4x 3080 32K)
        # - >56K chars -> cascade-8 (8 slots @ 256K)
        r_batch_20 = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False},
            c_home,
            prompt_chars=12000,
            task_count=8,
            worker_tools_off=True,
        )
        self.assertEqual(r_batch_20["batch_preset"], "cascade-32")
        r_batch_16 = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False},
            c_home,
            prompt_chars=12000,
            task_count=8,
            worker_tools_off=False,
        )
        self.assertEqual(r_batch_16["batch_preset"], "cascade-28-32k")
        r_batch_8 = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False},
            c_home,
            prompt_chars=70000,
            task_count=8,
            worker_tools_off=True,
        )
        self.assertEqual(r_batch_8["batch_preset"], "cascade-8")

        # resolve_batch_preset includes context_files sizes when picking tier
        with tempfile.TemporaryDirectory() as td:
            ctx_big = Path(td) / "big_ctx.txt"
            ctx_big.write_text("x" * 60000, encoding="utf-8")
            ctx_small = Path(td) / "small_ctx.txt"
            ctx_small.write_text("y" * 8000, encoding="utf-8")
            p_small, _ = router.resolve_batch_preset(
                "auto",
                tasks=[{"task": "compact", "context_files": ["small_ctx.txt"]}, {"task": "compact2"}],
                cluster=c_home,
                default_workdir=td,
                worker_tools_off=True,
            )
            self.assertEqual(p_small, "cascade-32")
            p_big, _ = router.resolve_batch_preset(
                "auto",
                tasks=[{"task": "compact", "context_files": ["big_ctx.txt"]}, {"task": "compact2"}],
                cluster=c_home,
                default_workdir=td,
                worker_tools_off=True,
            )
            self.assertEqual(p_big, "cascade-8")

            # Verified compact batches (<=20K chars) auto-select cascade-fast-22 (22x 4090 + 2x M5 + 8x 3080, minimal, gate=null)
            ctx_short = Path(td) / "short_verified.txt"
            ctx_short.write_text("a" * 6500, encoding="utf-8")
            ctx_med = Path(td) / "med_verified.txt"
            ctx_med.write_text("b" * 10500, encoding="utf-8")
            p_fast_short, _ = router.resolve_batch_preset(
                "auto",
                tasks=[
                    {"task": "short1", "context_files": ["short_verified.txt"], "verify_cmd": "true"},
                    {"task": "short2", "context_files": ["short_verified.txt"], "verify_cmd": "true"},
                ],
                cluster=c_home,
                default_workdir=td,
                worker_tools_off=True,
            )
            self.assertEqual(p_fast_short, "cascade-fast-22")
            p_fast_med, _ = router.resolve_batch_preset(
                "auto",
                tasks=[
                    {"task": "med1", "context_files": ["med_verified.txt"], "verify_cmd": "true"},
                    {"task": "med2", "context_files": ["med_verified.txt"], "verify_cmd": "true"},
                ],
                cluster=c_home,
                default_workdir=td,
                worker_tools_off=True,
            )
            self.assertEqual(p_fast_med, "cascade-fast-22")

    def test_auto_reuses_already_warm_4090_model(self) -> None:
        # Warm single-slot preserve_warm model (mistral5-nano): quick_chat preserves 4090 KV by routing
        # to M5/3080 WITHOUT poisoning the fresh session's sticky_4090_tier to apex!
        c_warm_nano = _cluster(r4_state="available", r4_model="mistral5-nano")
        r = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_apex": False, "needs_manager": False},
            c_warm_nano,
        )
        self.assertIn(r["orchestrator_model"], ("qwen4-3080", "qwen4-m5-pro"))
        self.assertEqual(r["sticky_4090_tier"], "home")
        # If 3080 is gaming while 4090 holds mistral5-nano, fall back to M5 Pro so 4090 stays warm
        c_warm_nano_no3080 = _cluster(r4_state="available", r4_model="mistral5-nano", r3_state="gaming", m5_ok=True)
        r_m5 = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_apex": False, "needs_manager": False},
            c_warm_nano_no3080,
        )
        self.assertEqual(r_m5["orchestrator_model"], "qwen4-m5-pro")
        self.assertEqual(r_m5["sticky_4090_tier"], "home")
        # Warm multi-slot model (muse-glimmer-1.5, 8 slots): IS reused directly with zero swap!
        c_warm_glimmer = _cluster(r4_state="available", r4_model="muse-glimmer-1.5")
        r_gl = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_apex": False, "needs_manager": False},
            c_warm_glimmer,
        )
        self.assertEqual(r_gl["orchestrator_model"], "muse-glimmer-1.5")
        self.assertEqual(r_gl["sticky_4090_tier"], "glimmer")

    def test_daily_mode_never_swaps_4090_and_caps_home_to_one_slot(self) -> None:
        c_home = _cluster(r4_state="available", r4_model="qwen4-35b-a3b")
        r = router.resolve_session_route(
            "daily",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True},
            c_home,
        )
        self.assertEqual(r["orchestrator_model"], "qwen4-35b-a3b")
        self.assertEqual(r["solve_preset"], "gvs5h-daily")
        self.assertEqual(r["batch_preset"], "daily-batch")
        self.assertFalse(r["needs_apex"])
        self.assertIn("[ps5-daily]", r["summary"])

        # Long-context Daily (>180K chars) -> gvs5h-daily-256k (zero swap, 1 slot)
        r_big = router.resolve_session_route(
            "daily",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": True},
            c_home,
            prompt_chars=210000,
        )
        self.assertEqual(r_big["solve_preset"], "gvs5h-daily-256k")

        # Verify daily presets cap 4090 home to at most 1 of 2 slots (leaving 2nd slot free for Hermes)
        all_p = presets.list_presets()
        self.assertEqual(all_p["daily"]["pool_models"].count("qwen4-35b-a3b"), 1)
        self.assertEqual(all_p["daily-race"]["pool_models"].count("qwen4-35b-a3b"), 1)
        self.assertNotIn("qwen4-35b-a3b", all_p["gvs5h-daily"]["test_board_pool"])
        self.assertNotIn("qwen4-35b-a3b", all_p["gvs5h-daily-256k"]["test_board_pool"])

    def test_automatic_offload_when_4090_or_3080_is_gaming(self) -> None:
        # 4090 gaming -> offloads to M5 Pro + 3080, zero 4090 models
        c_4090_game = _cluster(r4_state="gaming", r3_state="available", m5_ok=True)
        r = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": False},
            c_4090_game,
        )
        self.assertEqual(r["orchestrator_model"], "qwen4-m5-pro")
        self.assertIn("4090(gaming)", r["excluded"])
        self.assertFalse(router.is_4090_model(r["orchestrator_model"]))

        # 4090 gaming + M5 low RAM -> offloads to 3080 only
        c_3080_only = _cluster(r4_state="gaming", r3_state="available", m5_ok=False, m5_free=8)
        r2 = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": False},
            c_3080_only,
        )
        self.assertEqual(r2["orchestrator_model"], "qwen4-3080")
        self.assertEqual(r2["solve_preset"], "3080-only")
        self.assertIn("4090(gaming)", r2["excluded"])
        self.assertIn("M5(low_ram:8%)", r2["excluded"])

        # 3080 gaming -> compact <=32K batch stays on cascade-28-32k so _effective_pool keeps 22x 4090 + 1x M5 = 23 live arms (0 3080 slots)
        c_3080_game = _cluster(r4_state="available", r3_state="gaming", m5_ok=True)
        r3 = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False},
            c_3080_game,
            prompt_chars=5000,
            task_count=6,
            worker_tools_off=False,
        )
        self.assertEqual(r3["batch_preset"], "cascade-28-32k")
        self.assertIn("3080(gaming)", r3["excluded"])
        pool16, _ = solver._effective_pool(presets.get_preset("cascade-28-32k")[1], cluster=c_3080_game)
        self.assertEqual(len(pool16), 23)
        self.assertFalse(any(router.is_3080_model(m) for m in pool16))

    def test_solver_auto_offloads_gaming_4090_and_3080(self) -> None:
        seen_models: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            def fake_chat(model, messages, **kwargs):
                seen_models.append(model)
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 15, "prompt_tokens": 40, "finish_reason": "stop"})
                return "### FILE: ok.py\n```python\nVAL = 42\n```\n### STATUS\nsolved"

            c_4090_game = _cluster(r4_state="gaming", r3_state="gaming", m5_ok=True)
            with mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}), \
                 mock.patch.object(router, "gateway_decision", return_value={"work_type": "single_code", "needs_125b": False, "needs_manager": False}):
                res = solver.solve_task(
                    task="Write VAL = 42 in ok.py",
                    workdir=td,
                    preset="auto",
                    output_files=["ok.py"],
                    verify_cmd=f'{sys.executable} -c "import ok; assert ok.VAL == 42"',
                    max_iters=1,
                    task_id="ut_offload",
                    cluster_override=c_4090_game,
                )
            self.assertTrue(res["passed"])
            self.assertTrue(seen_models)
            for m in seen_models:
                self.assertEqual(m, "qwen4-m5-pro-1m")

    def test_explicit_nano_and_audit_request_routes_to_nano(self) -> None:
        # Default frontier nano routes to verified solo default (nano-solo); explicit peer_board opts into gvs5h-nano-swarm32k
        r = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "wants_nano": True},
            _cluster(),
        )
        self.assertEqual(r["orchestrator_model"], "qwen4-3080")
        self.assertEqual(r["solve_preset"], "nano-solo")

        r_board = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "wants_nano": True, "board_explicit": "peer_board"},
            _cluster(),
        )
        self.assertEqual(r_board["orchestrator_model"], "qwen4-3080-swarm")
        self.assertEqual(r_board["solve_preset"], "gvs5h-nano-swarm32k")

        # Explicit white-box audit request -> gvs5h-nano-audit (1-slot sequential auditor), 3080 orchestrator
        r_aud = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "wants_audit": True},
            _cluster(),
        )
        self.assertEqual(r_aud["orchestrator_model"], "qwen4-3080-swarm")
        self.assertEqual(r_aud["solve_preset"], "gvs5h-nano-audit")

    def test_classify_work_ps5_parses_ps5lm_fields_and_apex_steering(self) -> None:
        fake_ps5_resp = {
            "decisions": [
                {
                    "fields": {
                        "work_type": {"value": "single_code"},
                        "needs_apex": {"value": False},
                        "needs_manager": {"value": True},
                    }
                }
            ]
        }
        res = router.classify_work_ps5(
            "Fix parser bug in foo.py",
            decision_fn=lambda *a, **kw: fake_ps5_resp,
        )
        self.assertEqual(res["work_type"], "single_code")
        self.assertFalse(res["needs_apex"])
        self.assertTrue(res["needs_manager"])

        # Explicit user Mistral 5 Nano steering upgrades needs_apex=True
        res2 = router.classify_work_ps5(
            "Use mistral5-nano to debug this AES key schedule",
            decision_fn=lambda *a, **kw: fake_ps5_resp,
        )
        self.assertTrue(res2["needs_apex"])
        self.assertTrue(res2["wants_nano"])
        self.assertEqual(res2["work_type"], "hard_reasoning")

        # swarm_explore research prompt never swaps 4090 to qwen4-swarm even if PS5 guesses bulk_batch
        fake_batch_resp = {"work_type": "bulk_batch", "needs_apex": False, "needs_manager": False}
        res3 = router.classify_work_ps5(
            "Use swarm_explore to check the remaining emulator leads in parallel",
            decision_fn=lambda *a, **kw: fake_batch_resp,
        )
        self.assertEqual(res3["work_type"], "research")
        r_chat = router.resolve_session_route("auto", fake_batch_resp, _cluster(r4_model="qwen4-35b-a3b"), task_count=1)
        self.assertEqual(r_chat["orchestrator_model"], "qwen4-35b-a3b")

    def test_solve_escalation_promotes_session_sticky_tier_to_apex(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s = {
                "id": "s_esc",
                "cwd": td,
                "preset": "auto",
                "effort": "medium",
                "sticky_4090_tier": "home",
                "_turn_route": {"orchestrator_model": "qwen4-35b-a3b", "sticky_4090_tier": "home", "cluster": _cluster()},
            }
            fake_solve_res = {
                "task_id": "t1",
                "passed": True,
                "preset": "gvs5h-nano-swarm32k",
                "slot_4090": "mistral5-nano",
                "primary_model": "mistral5-nano",
                "gate_tier": "multiagent_standard",
                "elapsed_s": 5.0,
                "calls": 2,
                "files_written": ["a.py"],
                "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
            }
            with mock.patch.object(acp_bridge, "_notify"), \
                 mock.patch.object(acp_bridge, "solve_task", return_value=fake_solve_res):
                acp_bridge._tool_gvs5h_solve("s_esc", s, "tc1", {"task": "Solve hard crypto", "output_files": ["a.py"]})
            self.assertEqual(s["sticky_4090_tier"], "apex")
            self.assertEqual(s["_turn_route"]["orchestrator_model"], "qwen4-3080-swarm")

    def test_steering_cancel_aborts_parallel_gvs5h_solve_fast(self) -> None:
        import threading
        import time

        started = threading.Event()

        def slow_chat(model, messages, **kwargs):
            started.set()
            ev = kwargs.get("cancel_event")
            if ev is not None:
                ev.wait(10.0)
                if ev.is_set():
                    meta = kwargs.get("meta")
                    if meta is not None:
                        meta["cancelled"] = True
                    return ""
            time.sleep(5.0)
            return "too slow"

        with tempfile.TemporaryDirectory() as td:
            cancel_ev = threading.Event()
            t0 = time.monotonic()

            def _trigger_cancel() -> None:
                started.wait(2.0)
                time.sleep(0.1)
                cancel_ev.set()

            threading.Thread(target=_trigger_cancel, daemon=True).start()
            with mock.patch.object(solver, "gateway_chat", side_effect=slow_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}):
                res = solver.solve_task(
                    task="Slow parallel task",
                    workdir=td,
                    preset="home-race",
                    output_files=["out.py"],
                    verify_cmd="true",
                    max_iters=3,
                    cluster_override=_cluster(),
                    cancel_event=cancel_ev,
                )
            elapsed = time.monotonic() - t0
            self.assertTrue(res["cancelled"])
            self.assertFalse(res["passed"])
            self.assertLess(elapsed, 1.5, f"Expected fast cancel (<1.5s), took {elapsed:.2f}s")

    def test_open_cancellable_aborts_blocked_urlopen_fast(self) -> None:
        import threading
        import time

        cancel_ev = threading.Event()
        release = threading.Event()

        def blocked_open(req, timeout=30):
            release.wait(5.0)
            raise RuntimeError("late finish")

        t0 = time.monotonic()
        threading.Timer(0.1, cancel_ev.set).start()
        try:
            with mock.patch("urllib.request.urlopen", side_effect=blocked_open):
                with self.assertRaises(gateway._RequestCancelled):
                    gateway._open_cancellable(object(), 30, cancel_ev)
        finally:
            release.set()
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_tooling_guidance_and_ps5_tooling_domain_and_tmp_read_file(self) -> None:
        from gvs5h_local import tooling

        caps = tooling.probe_host_capabilities()
        self.assertIn("platform", caps)
        self.assertIn("clis", caps)

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "tools").mkdir()
            (Path(td) / "tools" / "aes_helper.py").write_text("# helper\n", encoding="utf-8")
            guidance = tooling.build_tooling_guidance("crypto_hash", workdir=td)
            self.assertIn("Tooling rule:", guidance)
            self.assertIn("Do NOT hand-roll SHA-256", guidance)
            self.assertIn("tools/aes_helper.py", guidance)
            if sys.platform == "darwin":
                self.assertIn("CommonCrypto/CommonDigest.h", guidance)

        # PS5LM tooling_domain parsing + summary tag
        fake_ps5 = {
            "decisions": [
                {
                    "fields": {
                        "work_type": {"value": "hard_reasoning"},
                        "needs_125b": {"value": True},
                        "needs_manager": {"value": False},
                        "tooling_domain": {"value": "crypto_hash"},
                    }
                }
            ]
        }
        cls = router.classify_work_ps5("Decrypt firmware AES-CBC and verify SHA-256", decision_fn=lambda *a, **kw: fake_ps5)
        self.assertEqual(cls["tooling_domain"], "crypto_hash")
        r = router.resolve_session_route("auto", cls, _cluster())
        self.assertEqual(r["tooling_domain"], "crypto_hash")
        self.assertIn("tools=crypto_hash", r["summary"])

        # read_file allows /tmp scratch files while still blocking /etc/passwd
        with tempfile.TemporaryDirectory() as td, tempfile.NamedTemporaryFile(dir="/tmp", suffix=".c", delete=False) as tf:
            tf.write(b"int main(void) { return 0; }\n")
            tmp_path = tf.name
        try:
            res = acp_bridge._tool_read_file(td, {"path": tmp_path})
            self.assertIn("int main", res["content"])
            with self.assertRaises(ValueError):
                acp_bridge._tool_read_file(td, {"path": "/etc/passwd"})
        finally:
            try:
                Path(tmp_path).unlink()
            except OSError:
                pass

    def test_explicit_cascade12_batch_injects_ps5_tooling_domain(self) -> None:
        seen_sys: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            def fake_decision(instructions, contexts, schema, **kwargs):
                if "tooling_domain" in (schema.get("properties") or {}):
                    return {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False, "tooling_domain": "binary_re"}
                return {"tier": "fast_single"}

            def fake_chat(model, messages, **kwargs):
                if messages:
                    seen_sys.append(messages[0].get("content", ""))
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 12, "prompt_tokens": 30, "finish_reason": "stop"})
                return "### FILE: mod.py\n```python\nOK = True\n```\n### STATUS\nsolved"

            tasks = [
                {
                    "id": "fw1",
                    "task": "Decode firmware ELF section header and verify SHA-256",
                    "output_files": ["mod.py"],
                    "verify_cmd": f'{sys.executable} -c "import mod; assert mod.OK"',
                }
            ]
            with mock.patch.object(solver, "gateway_decision", side_effect=fake_decision), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_batch(
                    tasks=tasks,
                    preset="cascade-28-32k",
                    default_workdir=td,
                    cluster_override=_cluster(),
                )
            self.assertEqual(res["passed"], 1)
            self.assertEqual(res["tooling_domain"], "binary_re")
            self.assertTrue(any("Installed binary/RE tooling" in s for s in seen_sys))

    def test_acp_swarm_explore_skips_gaming_3080(self) -> None:
        seen_models: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            c_3080_game = _cluster(r4_state="available", r3_state="gaming", m5_ok=True)
            s = {
                "id": "s_game3080",
                "cwd": td,
                "preset": "auto",
                "effort": "medium",
                "cancel_event": acp_bridge.threading.Event(),
                "_turn_route": {"cluster": c_3080_game, "orchestrator_model": "qwen4-35b-a3b"},
            }
            with mock.patch.object(acp_bridge, "_notify"), \
                 mock.patch.object(
                     acp_bridge,
                     "gateway_chat_stream",
                     side_effect=lambda model, msgs, **kw: (
                         seen_models.append(model)
                         or {"content": "found", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "usage": {}}
                     ),
                 ):
                out = acp_bridge._tool_swarm_explore(
                    "s_game3080",
                    s,
                    "tc_exp",
                    {"tasks": [{"id": "a", "prompt": "check A"}, {"id": "b", "prompt": "check B"}]},
                )
            self.assertEqual(out["succeeded"], 2)
            self.assertEqual(set(seen_models), {"qwen4-m5-pro"})

    def test_auto_and_daily_board_routing_rules(self) -> None:
        c_home = _cluster(r4_state="available", r4_model="qwen4-35b-a3b")
        c_swarm = _cluster(r4_state="available", r4_model="qwen4-35b-a3b-swarm-32k")
        c_3080_only = _cluster(r4_state="gaming", r3_state="available", m5_ok=False, m5_free=8)

        # 1. Auto + explicit peer_board on hard_reasoning -> gvs5h-nano-swarm32k (opt-in board)
        r_auto_b = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "board_mode": "peer_board", "board_explicit": "peer_board"},
            c_home,
            has_verify_cmd=False,
        )
        self.assertEqual(r_auto_b["solve_preset"], "gvs5h-nano-swarm32k")
        self.assertEqual(r_auto_b["orchestrator_model"], "qwen4-3080-swarm")
        self.assertTrue(r_auto_b["board_policy"]["board_enabled"])
        self.assertIn("board=peer_board", r_auto_b["summary"])

        # 2. Auto + explicit peer_board on long-context (>120K) hard_reasoning -> gvs5h-nano-board (3080 256K orchestrator)
        r_nano_b = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "wants_nano": True, "board_mode": "peer_board", "board_explicit": "peer_board"},
            c_home,
            prompt_chars=150000,
        )
        self.assertEqual(r_nano_b["solve_preset"], "gvs5h-nano-board")
        self.assertEqual(r_nano_b["orchestrator_model"], "qwen4-3080-256k")

        # 3. Auto warm on 32K swarm: PS5 peer_board guess stays solo/off, while explicit board_explicit='peer_board' enables swarm-board-32k!
        r_sw32_guess = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": True, "board_mode": "peer_board"},
            c_swarm,
            prompt_chars=12000,
        )
        self.assertFalse(r_sw32_guess["board_policy"]["board_enabled"])
        r_sw32 = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": True, "board_mode": "peer_board", "board_explicit": "peer_board"},
            c_swarm,
            prompt_chars=12000,
        )
        self.assertEqual(r_sw32["solve_preset"], "swarm-board-32k")
        self.assertEqual(r_sw32["board_policy"]["max_posts_per_seat"], 4)

        # 4. Daily + peer_board -> gvs5h-daily (default) or daily-board (explicit "use board"), max 1 4090 slot
        r_daily_b = router.resolve_session_route(
            "daily",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": True, "board_mode": "peer_board"},
            c_home,
        )
        self.assertEqual(r_daily_b["solve_preset"], "gvs5h-daily")
        self.assertEqual(r_daily_b["orchestrator_model"], "qwen4-35b-a3b")
        r_daily_exp = router.resolve_session_route(
            "daily",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": True, "board_mode": "peer_board", "board_explicit": "peer_board"},
            c_home,
        )
        self.assertEqual(r_daily_exp["solve_preset"], "daily-board")
        all_p = presets.list_presets()
        self.assertEqual(all_p["daily-board"]["pool_models"].count("qwen4-35b-a3b"), 1)

        # 5. High-throughput verified bulk_batch -> main board OFF, hard-tail escalate_only ON
        r_batch = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False, "board_mode": "off"},
            c_home,
            has_verify_cmd=True,
            prompt_chars=10000,
            task_count=10,
            worker_tools_off=False,
        )
        self.assertFalse(r_batch["board_policy"]["board_enabled"])
        self.assertEqual(r_batch["board_policy"]["board_mode"], "escalate_only")
        self.assertEqual(r_batch["board_policy"]["escalate_board_preset"], "swarm-board-32k")
        self.assertEqual(r_batch["batch_preset"], "cascade-28-32k")

        # 6. Shared-discovery binary_re batch -> file_shelf_only, no chat rounds
        r_re = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "tooling_domain": "binary_re", "board_mode": "off"},
            c_home,
            has_verify_cmd=True,
            prompt_chars=12000,
            task_count=12,
        )
        self.assertFalse(r_re["board_policy"]["board_enabled"])
        self.assertEqual(r_re["board_policy"]["board_mode"], "file_shelf_only")
        self.assertTrue(r_re["board_policy"]["shared_shelf_batch"])
        self.assertEqual(r_re["board_policy"]["max_posts_per_seat"], 0)

        # 7. Tight 16K 3080-micro offload with explicit board requested -> capped at micro-board-16k (2 posts/seat)
        r_16k = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "board_mode": "peer_board", "board_explicit": "peer_board"},
            c_3080_only,
            prompt_chars=6000,
            worker_tools_off=True,
        )
        self.assertEqual(r_16k["solve_preset"], "micro-board-16k")
        self.assertEqual(r_16k["board_policy"]["max_posts_per_seat"], 2)
        self.assertEqual(all_p["micro-board-16k"]["max_posts_per_seat"], 2)
        self.assertEqual(all_p["micro-board-16k"]["max_msg_len"], 280)

        # 8. Explicit steering overrides ("no board" -> nano-solo when verified/no-mgr or gvs5h-nano-swarm32k)
        fake_on = {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": False, "board_mode": "peer_board"}
        cls_off = router.classify_work_ps5("Solve this with no board", decision_fn=lambda *a, **kw: fake_on)
        self.assertEqual(cls_off["board_mode"], "off")
        self.assertEqual(cls_off["board_explicit"], "off")
        r_off = router.resolve_session_route("auto", cls_off, c_home, has_verify_cmd=True)
        self.assertFalse(r_off["board_policy"]["board_enabled"])
        self.assertEqual(r_off["solve_preset"], "nano-solo")

    def test_evaluate_turn_progress_ps5_parsing_and_fallback(self) -> None:
        # 1) Direct PS5LM decisions[0].fields envelope parsing
        ps5_envelope = {
            "decisions": [
                {
                    "fields": {
                        "action": {"value": "nudge_synthesize"},
                        "reason": {"value": "over_exploring"},
                    }
                }
            ]
        }
        out = router.evaluate_turn_progress_ps5(
            "Analyze logs",
            round_idx=9,
            tool_counts={"swarm_explore": 3, "run_command": 4},
            recent_rounds=["r7:swarm_explore(ok,4000c)", "r8:run_command(ok,500c)", "r9:swarm_explore(ok,4200c)"],
            duplicate_hits=1,
            stall_streak=0,
            fail_streak=0,
            nudges_sent=0,
            decision_fn=lambda *a, **kw: ps5_envelope,
        )
        self.assertEqual(out["action"], "nudge_synthesize")
        self.assertEqual(out["reason"], "over_exploring")
        self.assertEqual(out["source"], "ps5")

        # 2) Fallback when PS5 is offline/empty: progressing -> continue; spinning -> nudge -> force_wrap
        fb_ok = router.evaluate_turn_progress_ps5(
            "Implement feature",
            round_idx=12,
            tool_counts={"read_file": 4, "gvs5h_solve": 2, "run_command": 3},
            recent_rounds=["r11:gvs5h_solve(ok,900c)", "r12:run_command(ok,200c)"],
            duplicate_hits=0,
            stall_streak=0,
            fail_streak=0,
            nudges_sent=0,
            decision_fn=lambda *a, **kw: {},
        )
        self.assertEqual(fb_ok["action"], "continue")
        self.assertEqual(fb_ok["source"], "fallback")

        fb_nudge = router.evaluate_turn_progress_ps5(
            "Debug issue",
            round_idx=6,
            tool_counts={"run_command": 6},
            recent_rounds=["r5:run_command(ok,300c*dup)", "r6:run_command(ok,300c*dup)"],
            duplicate_hits=2,
            stall_streak=2,
            fail_streak=0,
            nudges_sent=0,
            decision_fn=lambda *a, **kw: {},
        )
        self.assertEqual(fb_nudge["action"], "nudge_synthesize")
        self.assertEqual(fb_nudge["reason"], "repeating_tools")

        fb_wrap = router.evaluate_turn_progress_ps5(
            "Debug issue",
            round_idx=8,
            tool_counts={"run_command": 8},
            recent_rounds=["r7:run_command(ok,300c*dup)", "r8:run_command(ok,300c*dup)"],
            duplicate_hits=3,
            stall_streak=2,
            fail_streak=0,
            nudges_sent=1,
            decision_fn=lambda *a, **kw: {},
        )
        self.assertEqual(fb_wrap["action"], "force_wrap")

        # 3) Consecutive failed gvs5h_solve runs trigger nudge_synthesize -> force_wrap (stuck_errors)
        fb_solve_fail = router.evaluate_turn_progress_ps5(
            "Build local shim",
            round_idx=5,
            tool_counts={"gvs5h_solve": 2},
            recent_rounds=["r3:gvs5h_solve(fail,900c)", "r5:gvs5h_solve(fail,920c)"],
            duplicate_hits=0,
            stall_streak=0,
            fail_streak=2,
            failed_solves=2,
            nudges_sent=0,
            decision_fn=lambda *a, **kw: {},
        )
        self.assertEqual(fb_solve_fail["action"], "nudge_synthesize")
        self.assertEqual(fb_solve_fail["reason"], "stuck_errors")

    def test_heavy_tasks_upgrade_standard_tool_mode_to_python(self) -> None:
        fake_std = {
            "work_type": "hard_reasoning",
            "needs_apex": True,
            "needs_manager": True,
            "tooling_domain": "none",
            "tool_mode": "standard",
            "board_mode": "off",
        }
        cls_hard = router.classify_work_ps5(
            "Build a multi-file offline local API shim prototype",
            has_verify_cmd=True,
            decision_fn=lambda *a, **kw: fake_std,
        )
        self.assertEqual(cls_hard["tool_mode"], "python")

        # Trivial single-file edit without verify_cmd / apex still keeps 'standard'
        fake_tiny = {
            "work_type": "single_code",
            "needs_apex": False,
            "needs_manager": False,
            "tooling_domain": "none",
            "tool_mode": "standard",
            "board_mode": "off",
        }
        cls_tiny = router.classify_work_ps5(
            "Fix typo in README.md",
            has_verify_cmd=False,
            decision_fn=lambda *a, **kw: fake_tiny,
        )
        self.assertEqual(cls_tiny["tool_mode"], "standard")

    def test_3080_64gb_frontier_offload_and_sampling(self) -> None:
        # 4090 offline + hard reasoning in auto mode -> uses 3080 Mistral 5 Nano 95B + M5 Pro test peer
        c_off = _cluster(r4_state="offline", r3_state="available", m5_ok=True)
        r_hard = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True},
            c_off,
        )
        self.assertEqual(r_hard["orchestrator_model"], "qwen4-m5-pro")
        self.assertEqual(r_hard["solve_preset"], "gvs5h-offload-nano")

        # Standalone 3080 (4090 offline + M5 unavailable) + hard_reasoning -> nano-3080-solo
        c_3080 = _cluster(r4_state="offline", r3_state="available", m5_ok=False, m5_free=8)
        r_solo = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": False},
            c_3080,
        )
        self.assertEqual(r_solo["orchestrator_model"], "mistral5-3080")
        self.assertEqual(r_solo["solve_preset"], "nano-3080-solo")

        # Daily mode keeps fast Qwen4 offload (zero heavy 95B swap)
        r_daily = router.resolve_session_route(
            "daily",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True},
            c_off,
        )
        self.assertEqual(r_daily["solve_preset"], "gvs5h-offload")

        # _normalize_3080_model recognizes mistral5-3080
        self.assertEqual(gateway._normalize_3080_model({"profile": "mistral5", "loaded": True}), "mistral5-3080")
        self.assertTrue(router.is_3080_model("mistral5-3080"))

        # Strata nemochonk refuses repetition/presence penalties: verify they are stripped for mistral5-3080
        body: dict = {}
        gateway._apply_model_sampling_defaults(
            body, "mistral5-3080", temperature=0.2, presence_penalty=0.1, repetition_penalty=1.05
        )
        self.assertNotIn("presence_penalty", body)
        self.assertNotIn("repetition_penalty", body)

    def test_muse_glimmer_15_and_mistral5_nano_1m_routing(self) -> None:
        # Basalt normalization and 4090 tier mapping
        for m in ("muse-glimmer-1.5", "muse-glimmer-1.5-1m", "muse-glimmer-1.5-swarm"):
            self.assertTrue(router.is_4090_model(m))
            self.assertEqual(router.tier_for_4090_model(m), "glimmer")
            self.assertEqual(gateway._normalize_4090_model(m), m)
        self.assertEqual(router.model_for_4090_tier("glimmer"), "muse-glimmer-1.5")
        self.assertTrue(router.is_4090_model("mistral5-nano-1m"))
        self.assertEqual(router.tier_for_4090_model("mistral5-nano-1m"), "apex")
        self.assertEqual(gateway._normalize_4090_model("mistral5-nano-1m"), "mistral5-nano-1m")

        # Explicit muse-glimmer prompt -> wants_glimmer=True -> glimmer-solo (verified) or gvs5h-glimmer-board
        cls_g = router.classify_work_ps5(
            "Use muse-glimmer-1.5 to refactor parser.py",
            has_verify_cmd=True,
            decision_fn=lambda *a, **kw: {
                "work_type": "single_code",
                "needs_apex": False,
                "needs_manager": False,
                "direct_solve": False,
                "tooling_domain": "none",
                "tool_mode": "python",
                "board_mode": "off",
            },
        )
        self.assertTrue(cls_g["wants_glimmer"])
        c = _cluster(r4_model="qwen4-35b-a3b")
        r_solo = router.resolve_session_route("auto", cls_g, c, has_verify_cmd=True, prompt_chars=2000)
        self.assertEqual(r_solo["orchestrator_model"], "muse-glimmer-1.5")
        self.assertEqual(r_solo["solve_preset"], "glimmer-solo")
        self.assertEqual(r_solo["batch_preset"], "cascade-glimmer-8")
        self.assertEqual(r_solo["sticky_4090_tier"], "glimmer")

        # Default Glimmer stays glimmer-solo; explicit peer_board opts into gvs5h-glimmer-board
        cls_gb = dict(cls_g, needs_manager=True)
        r_solo_def = router.resolve_session_route("auto", cls_gb, c, has_verify_cmd=False, prompt_chars=5000)
        self.assertEqual(r_solo_def["solve_preset"], "glimmer-solo")
        cls_gb_exp = dict(cls_g, needs_manager=True, board_explicit="peer_board")
        r_board = router.resolve_session_route("auto", cls_gb_exp, c, has_verify_cmd=False, prompt_chars=5000)
        self.assertEqual(r_board["solve_preset"], "gvs5h-glimmer-board")

        # Large compact tools-off Glimmer batch -> cascade-glimmer-22
        r_b22 = router.resolve_session_route(
            "auto",
            dict(cls_g, work_type="bulk_batch"),
            c,
            has_verify_cmd=True,
            prompt_chars=12000,
            task_count=20,
            worker_tools_off=True,
        )
        self.assertEqual(r_b22["batch_preset"], "cascade-glimmer-22")

        # Sticky upward-only: glimmer upgrades to apex on hard_reasoning, never downgrades to home
        r_up = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True},
            c,
            sticky_4090_tier="glimmer",
        )
        self.assertEqual(r_up["sticky_4090_tier"], "apex")
        r_stay = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_apex": False, "needs_manager": False},
            c,
            sticky_4090_tier="glimmer",
        )
        self.assertEqual(r_stay["sticky_4090_tier"], "glimmer")
        self.assertEqual(r_stay["orchestrator_model"], "muse-glimmer-1.5")


if __name__ == "__main__":
    unittest.main()
