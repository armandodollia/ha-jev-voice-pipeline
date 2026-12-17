"""Unit tests for Auto/Daily 2-mode PS5 router, sticky tiering, and gaming-GPU offload."""

from __future__ import annotations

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

        # Unverified or manager-needed single_code -> home-split
        r2 = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": True},
            c_home,
            has_verify_cmd=False,
        )
        self.assertEqual(r2["solve_preset"], "home-split")

        # hard_reasoning -> escalates to 125B apex-cascade
        r3 = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": True},
            c_home,
            sticky_4090_tier="home",
        )
        self.assertEqual(r3["orchestrator_model"], "qwen4-35b-a3b")
        self.assertEqual(r3["solve_preset"], "apex-cascade")
        self.assertEqual(r3["sticky_4090_tier"], "apex")

        # Next turn is quick_chat -> stays sticky on apex (never thrashes back down mid-chat)
        r4 = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_125b": False, "needs_manager": False},
            c_home,
            sticky_4090_tier=r3["sticky_4090_tier"],
        )
        self.assertEqual(r4["orchestrator_model"], "qwen4-35b-a3b")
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
        c_warm_125b = _cluster(r4_state="available", r4_model="qwen3.8-flash-next")
        r = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_125b": False, "needs_manager": False},
            c_warm_125b,
        )
        self.assertEqual(r["orchestrator_model"], "qwen4-35b-a3b")
        self.assertEqual(r["sticky_4090_tier"], "apex")

    def test_daily_mode_never_swaps_4090_and_caps_home_to_one_slot(self) -> None:
        c_home = _cluster(r4_state="available", r4_model="qwen4-35b-a3b")
        r = router.resolve_session_route(
            "daily",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": True},
            c_home,
        )
        self.assertEqual(r["orchestrator_model"], "qwen4-35b-a3b")
        self.assertEqual(r["solve_preset"], "daily-split")
        self.assertEqual(r["batch_preset"], "daily")
        self.assertFalse(r["needs_125b"])
        self.assertIn("[ps5-daily]", r["summary"])

        # Verify daily presets cap 4090 home to at most 1 of 2 slots (leaving 2nd slot free for Hermes)
        all_p = presets.list_presets()
        self.assertEqual(all_p["daily"]["pool_models"].count("qwen4-35b-a3b"), 1)
        self.assertEqual(all_p["daily-race"]["pool_models"].count("qwen4-35b-a3b"), 1)
        self.assertNotIn("qwen4-35b-a3b", all_p["daily-split"]["worker_pool"])
        self.assertNotIn("qwen4-35b-a3b", all_p["daily-split"]["fast_pool"])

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

        # 3080 gaming -> compact <=32K batch stays on cascade-28-32k so _effective_pool keeps 22x 4090 + 2x M5 = 24 live arms (0 3080 slots)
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
        self.assertEqual(len(pool16), 24)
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
                self.assertEqual(m, "qwen4-m5-pro")

    def test_explicit_swift_request_routes_to_swift(self) -> None:
        r = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_125b": True, "needs_manager": True, "wants_swift": True},
            _cluster(),
        )
        self.assertEqual(r["orchestrator_model"], "qwen3.8-flash-next")
        self.assertEqual(r["solve_preset"], "apex-swift")

    def test_classify_work_ps5_parses_ps5lm_fields_and_125b_steering(self) -> None:
        fake_ps5_resp = {
            "decisions": [
                {
                    "fields": {
                        "work_type": {"value": "single_code"},
                        "needs_125b": {"value": False},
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
        self.assertFalse(res["needs_125b"])
        self.assertTrue(res["needs_manager"])

        # Explicit user 125b steering upgrades needs_125b=True
        res2 = router.classify_work_ps5(
            "Use 125b to debug this AES key schedule",
            decision_fn=lambda *a, **kw: fake_ps5_resp,
        )
        self.assertTrue(res2["needs_125b"])
        self.assertEqual(res2["work_type"], "hard_reasoning")

        # swarm_explore research prompt never swaps 4090 to qwen4-swarm even if PS5 guesses bulk_batch
        fake_batch_resp = {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False}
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
                "preset": "apex-cascade",
                "slot_4090": "qwen3.8-flash-next",
                "primary_model": "qwen3.8-flash-next",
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
            self.assertEqual(s["_turn_route"]["orchestrator_model"], "qwen4-35b-a3b")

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
                    preset="apex-cascade",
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
                    preset="cascade-12",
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


if __name__ == "__main__":
    unittest.main()
