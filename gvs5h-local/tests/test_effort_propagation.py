"""Targeted tests for reasoning_effort propagation, model effort mapping, and budget bounds."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import cli, presets, router, served, solver
from gvs5h_local.routing_core import (
    ModelCatalog,
    load_catalog_dict,
    map_effort_for_model,
    pick_effort,
    resolve_effort_override,
)


class TestEffortPropagation(unittest.TestCase):
    def test_pick_effort_and_map_effort_boundary_matrix(self) -> None:
        cat = ModelCatalog(load_catalog_dict())
        # Direct model mapping for max / none across every family
        expected_max = {
            "qwen4-35b-a3b": "high",
            "qwen4-3080": "high",
            "qwen4-m5-pro": "high",
            "muse-glimmer-1.5": "xhigh",
            "muse-glimmer-1.5-1m": "xhigh",
            "muse-glimmer-1.5-swarm": "xhigh",
            "mistral5-nano": "max",
            "mistral5-3080": "max",
            "deepseek-v4.1-flash": "max",
        }
        expected_none = {
            "qwen4-35b-a3b": "none",
            "qwen4-3080": "none",
            "qwen4-m5-pro": "none",
            "muse-glimmer-1.5": "none",
            "mistral5-nano": "low",
            "mistral5-3080": "low",
            "deepseek-v4.1-flash": "none",
        }
        for model_id, want in expected_max.items():
            with self.subTest(op="map", model=model_id, effort="max"):
                self.assertEqual(map_effort_for_model(cat, model_id, "max"), want)
        for model_id, want in expected_none.items():
            with self.subTest(op="map", model=model_id, effort="none"):
                self.assertEqual(map_effort_for_model(cat, model_id, "none"), want)

        # Shared virtual-routing / gateway auto-effort decision boundary (S2-02)
        auto_cases = [
            ("muse-glimmer-1.5", False, "max", "xhigh"),
            ("mistral5-nano", False, "none", "low"),
            ("mistral5-nano", False, "medium", "high"),
            ("mistral5-nano", True, "max", "max"),
            ("qwen4-35b-a3b", False, "medium", "medium"),
            ("qwen4-35b-a3b", True, "low", "low"),
            ("qwen4-35b-a3b", True, "medium", "medium"),
            ("qwen4-m5-pro", False, "medium", "low"),
            ("qwen4-m5-pro", True, "low", "low"),
            ("qwen4-m5-pro", True, "medium", "low"),
            ("qwen4-35b-a3b", False, "xhigh", "high"),
            ("qwen4-35b-a3b", True, None, "xhigh"),
            ("qwen4-35b-a3b", False, None, "high"),
            ("deepseek-v4.1-flash", False, None, "medium"),
            ("deepseek-v4.1-flash", True, None, "max"),
            ("deepseek-v4.1-flash", False, "none", "none"),
            ("deepseek-v4.1-flash", False, "low", "low"),
        ]
        for model_id, hard, req_eff, want in auto_cases:
            with self.subTest(op="pick_effort", model=model_id, hard=hard, requested=req_eff):
                got = pick_effort(cat, model_id, hard, req_eff)
                self.assertEqual(got, want)
                supported = (cat.get(model_id) or {}).get("supported_efforts")
                if supported:
                    self.assertIn(got, supported)

    def test_build_role_route_bounds_thinking_when_mapped_model_still_thinks(self) -> None:
        # DeepSeek max gets max budget; legacy payload without "max" falls back to "xhigh".
        r_max = presets.build_role_route("deepseek-v4.1-flash", "max", "primary_plan")
        self.assertEqual(r_max["reasoning_effort"], "max")
        self.assertEqual(r_max["reasoning_budget_tokens"], 10240)

        legacy_cfg = {
            "thinking_budgets": {"primary_plan": {"xhigh": 10240}},
            "model_ctx": {"deepseek-v4.1-flash": 1048576},
        }
        with mock.patch.object(presets, "load_config", return_value=legacy_cfg):
            r_legacy = presets.build_role_route("deepseek-v4.1-flash", "max", "primary_plan")
        self.assertEqual(r_legacy["reasoning_budget_tokens"], 10240)

        # DeepSeek "none" truly disables thinking -> omits budget.
        r_ds_none = presets.build_role_route("deepseek-v4.1-flash", "none", "worker")
        self.assertEqual(r_ds_none["reasoning_effort"], "none")
        self.assertNotIn("reasoning_budget_tokens", r_ds_none)

        # Mistral has no "none" (maps to "low") -> must stay bounded by the low worker budget, not unbounded (F1).
        for m_id in ("mistral5-3080", "mistral5-nano"):
            for eff in ("none", "minimal"):
                with self.subTest(model=m_id, effort=eff):
                    r = presets.build_role_route(m_id, eff, "worker")
                    self.assertEqual(r["reasoning_budget_tokens"], 6144)

        # Qwen4 "minimal" on worker role has no explicit "minimal" budget -> falls back to "low" worker budget.
        r_q_min = presets.build_role_route("qwen4-35b-a3b", "minimal", "worker")
        self.assertEqual(r_q_min["reasoning_budget_tokens"], 6144)

    def test_solve_task_overnight_propagates_effort_and_keeps_cutoff_none(self) -> None:
        fake_cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "deepseek-v4.1-flash"},
            "rtx3080": {"available": True, "state": "available", "active_model": "mistral5-3080"},
            "m5_pro": {"available": True, "state": "available", "free_pct": 60},
            "ps5": {"available": True, "state": "available"},
            "monitor_ok": True,
        }
        for req_eff, want_plan, want_wrk, want_tb, want_frontier_tb in (
            (None, "xhigh", "high", "high", "high"),
            ("max", "max", "max", "max", "max"),
            ("low", "low", "low", "low", "low"),
            ("none", "none", "none", "none", "none"),
        ):
            with self.subTest(reasoning_effort=req_eff):
                captured: dict = {}

                def fake_multiagent(ws, full_problem, workdir, output_files, verify_cmd, role_routes, **kw):
                    captured["routes"] = role_routes
                    captured["kw"] = kw
                    return True, {}, "ok", {"ran": False, "passed": True, "returncode": 0, "output": ""}

                with tempfile.TemporaryDirectory() as td, \
                     mock.patch.object(solver, "_run_multiagent", side_effect=fake_multiagent), \
                     mock.patch.object(solver.LeaseKeeper, "start", return_value=False):
                    res = solver.solve_task(
                        task="Implement widget",
                        workdir=td,
                        preset="gvs5h-overnight",
                        cluster_override=fake_cluster,
                        reasoning_effort=req_eff,
                    )
                self.assertTrue(res["passed"])
                self.assertEqual(captured["routes"]["primary_plan"]["reasoning_effort"], want_plan)
                self.assertEqual(captured["routes"]["worker"]["reasoning_effort"], want_wrk)
                self.assertEqual(captured["routes"]["cutoff_summary"]["reasoning_effort"], "none")
                self.assertEqual(captured["kw"]["test_board_effort"], want_tb)
                self.assertEqual(captured["kw"]["frontier_test_effort"], want_frontier_tb)
                self.assertEqual(captured["kw"]["auditor_effort"], want_wrk)

    def test_multiagent_test_board_applies_frontier_and_standard_tester_efforts(self) -> None:
        # Exercise real _run_multiagent -> _run_bg_tester route construction instead of mocking _run_multiagent (S2-06).
        import threading

        for tb_eff, frontier_eff, want_frontier, want_std in (
            ("low", "high", "high", "low"),
            ("max", "max", "max", "max"),
        ):
            with self.subTest(tb_eff=tb_eff, frontier_eff=frontier_eff):
                seen_routes: dict[str, dict] = {}
                seen_lock = threading.Lock()
                both_seen = threading.Event()

                def fake_exec_worker(ws, **kw):
                    if kw["role"].startswith("test_board:"):
                        with seen_lock:
                            seen_routes[kw["model"]] = kw["route"]
                            if len(seen_routes) >= 2:
                                both_seen.set()
                        return {"passed": True, "files": {}, "answer": "ok", "notes": "ok", "verify": {"ran": False, "passed": True, "returncode": 0, "output": ""}}
                    both_seen.wait(timeout=2.0)
                    return {"passed": True, "files": {"a.py": "x = 1\n"}, "answer": "done", "notes": "done", "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

                def fake_ws_chat(ws, role, msgs, role_routes, **kw):
                    if role == "primary_plan":
                        return "### PLAN\np\n### TASKS\n- t"
                    if role == "primary_manage":
                        return '{"status": "continue", "next": "write a.py", "tasks": [{"id": 1, "status": "todo", "result": ""}]}'
                    both_seen.wait(timeout=2.0)
                    return "```python path=a.py\nx = 1\n```\n"

                with tempfile.TemporaryDirectory() as td:
                    ws = solver.LedgerWorkspace(Path(td) / "art", "tb_eff_test")
                    routes = presets.build_multiagent_routes("muse-glimmer-1.5", mgr_effort="low", wrk_effort="low")
                    with mock.patch.object(solver, "_ws_chat", side_effect=fake_ws_chat), \
                         mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_exec_worker), \
                         mock.patch.object(solver, "_configure_test_board_with_decision", return_value={"active_peers": 2, "focus_mode": "balanced"}), \
                         mock.patch.object(solver, "run_verify_cmd", return_value={"ran": True, "passed": True, "returncode": 0, "output": "ok"}):
                        passed, _files, _txt, _v = solver._run_multiagent(
                            ws,
                            "Write a.py",
                            td,
                            ["a.py"],
                            "true",
                            routes,
                            max_iters=1,
                            skip_ideation=True,
                            test_board_pool=["mistral5-3080", "qwen4-m5-pro"],
                            test_board_effort=tb_eff,
                            frontier_test_effort=frontier_eff,
                            test_board_grace_s=1.0,
                        )
                self.assertTrue(passed)
                self.assertTrue(both_seen.is_set())
                self.assertEqual(seen_routes["mistral5-3080"]["reasoning_effort"], want_frontier)
                self.assertEqual(seen_routes["qwen4-m5-pro"]["reasoning_effort"], want_std)

    def test_solve_task_rejects_invalid_effort_before_cluster_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "_cluster_availability", side_effect=AssertionError("must validate before cluster")):
            with self.assertRaises(ValueError):
                solver.solve_task(task="x", workdir=td, preset="nano-solo", reasoning_effort="ultra")

    def test_single_retry_skips_fast_medium_downgrade_when_explicit_effort_set(self) -> None:
        fake_cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "muse-glimmer-1.5"},
            "rtx3080": {"available": True, "state": "available"},
            "m5_pro": {"available": True, "state": "available", "free_pct": 60},
            "ps5": {"available": True, "state": "available"},
            "monitor_ok": True,
        }
        seen_efforts: list[str] = []

        def fake_single(ws, problem, workdir, output_files, verify_cmd, route, c_route, **kw):
            seen_efforts.append(route["reasoning_effort"])
            return True, {}, "ok", {"ran": True, "passed": True, "returncode": 0, "output": "ok"}

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "_triage_complexity", return_value="fast_single"), \
             mock.patch.object(solver, "_run_single_retry", side_effect=fake_single), \
             mock.patch.object(solver, "get_preset", return_value=("glimmer-solo", {"engine": "single_retry", "model": "muse-glimmer-1.5", "wrk_effort": "high", "gate_model": "jev-decision"})):
            solver.solve_task(
                task="x",
                workdir=td,
                preset="glimmer-solo",
                verify_cmd="true",
                cluster_override=fake_cluster,
                reasoning_effort="high",
            )
        self.assertEqual(seen_efforts, ["high"])

    def test_batch_whitespace_item_inherits_batch_override_and_resumes_checkpoint(self) -> None:
        # Whitespace-only per-item effort must fall back to batch effort for both execution and fingerprinting (S2-03).
        self.assertEqual(resolve_effort_override("  ", "max"), "max")
        base_item = {"id": "t1", "task": "do x", "output_files": ["out.txt"], "verify_cmd": "true"}
        blank_item = {**base_item, "reasoning_effort": "  "}
        low_item = {**base_item, "reasoning_effort": "low"}

        self.assertEqual(
            solver._task_fingerprint(base_item, "/tmp"),
            solver._task_fingerprint(base_item, "/tmp", reasoning_effort=None),
        )
        self.assertEqual(
            solver._task_fingerprint(blank_item, "/tmp", reasoning_effort="max"),
            solver._task_fingerprint(base_item, "/tmp", reasoning_effort="max"),
        )
        self.assertNotEqual(
            solver._task_fingerprint(blank_item, "/tmp", reasoning_effort="max"),
            solver._task_fingerprint(base_item, "/tmp", reasoning_effort=None),
        )
        self.assertNotEqual(
            solver._task_fingerprint(low_item, "/tmp", reasoning_effort="max"),
            solver._task_fingerprint(base_item, "/tmp", reasoning_effort="max"),
        )

        fake_cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b"},
            "rtx3080": {"available": False, "state": "offline"},
            "m5_pro": {"available": False, "state": "offline"},
            "ps5": {"available": False, "state": "offline"},
            "monitor_ok": True,
        }
        calls: list[str | None] = []

        def fake_solve(**kw):
            calls.append(kw.get("reasoning_effort"))
            p = Path(kw["workdir"]) / "out.txt"
            p.write_text("ok\n", encoding="utf-8")
            return {
                "task_id": kw["task_id"],
                "passed": True,
                "primary_model": "qwen4-35b-a3b",
                "files_written": ["out.txt"],
                "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
            }

        with tempfile.TemporaryDirectory() as td:
            ckpt = str(Path(td) / "ckpt.jsonl")
            with mock.patch.object(solver, "solve_task", side_effect=fake_solve), \
                 mock.patch.object(solver.LeaseKeeper, "start", return_value=False):
                # Run 1 with batch effort "max" and whitespace-only item effort -> executes with "max"
                r1 = solver.solve_batch(
                    tasks=[blank_item],
                    preset="nano-solo",
                    default_workdir=td,
                    checkpoint_file=ckpt,
                    cluster_override=fake_cluster,
                    reasoning_effort="max",
                )
                self.assertEqual(r1["passed"], 1)
                self.assertEqual(calls, ["max"])

                # Run 2 with same effort ("max") -> resumes cleanly from checkpoint without re-running
                r2 = solver.solve_batch(
                    tasks=[blank_item],
                    preset="nano-solo",
                    default_workdir=td,
                    checkpoint_file=ckpt,
                    cluster_override=fake_cluster,
                    reasoning_effort="max",
                )
                self.assertEqual(r2["passed"], 1)
                self.assertEqual(calls, ["max"])

                # Run 3 with different effort ("low") -> invalidates checkpoint and re-runs with "low"
                r3 = solver.solve_batch(
                    tasks=[blank_item],
                    preset="nano-solo",
                    default_workdir=td,
                    checkpoint_file=ckpt,
                    cluster_override=fake_cluster,
                    reasoning_effort="low",
                )
                self.assertEqual(r3["passed"], 1)
                self.assertEqual(calls, ["max", "low"])

    def test_solve_plan_fanout_forwards_reasoning_effort(self) -> None:
        fake_cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "deepseek-v4.1-flash"},
            "rtx3080": {"available": False, "state": "offline"},
            "m5_pro": {"available": False, "state": "offline"},
            "ps5": {"available": False, "state": "offline"},
            "monitor_ok": True,
        }
        seen_subtask_eff: list[str | None] = []

        def fake_sub_solve(**kw):
            seen_subtask_eff.append(kw.get("reasoning_effort"))
            (Path(kw["workdir"]) / "a.py").write_text("A = 1\n", encoding="utf-8")
            return {"passed": True, "files_written": ["a.py"], "verify": {"ran": False, "passed": True, "returncode": 0, "output": ""}}

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "solve_task", side_effect=fake_sub_solve):
            pf = solver.solve_plan_fanout(
                task="build a.py",
                workdir=td,
                output_files=["a.py"],
                cluster_override=fake_cluster,
                subtasks_override=[{"id": "s1", "owns_files": ["a.py"], "interfaces": "", "depends_on": [], "desc": "write a.py"}],
                reasoning_effort="max",
            )
        self.assertTrue(pf["passed"])
        self.assertEqual(seen_subtask_eff, ["max"])

    def test_cli_dry_run_emits_mapped_effort_across_auto_daily_offload_and_discovered(self) -> None:
        # Exercise real cli.main_solve -> router.explain_route JSON output across all routing paths (S2-09 / S2-11 / R3-01).
        def run_dry(
            mode: str,
            effort: str,
            *,
            cluster: dict | None = None,
            discovered_cfg: dict | None = None,
            cls_override: dict | None = None,
        ) -> dict:
            buf = io.StringIO()
            with contextlib.ExitStack() as stack:
                stack.enter_context(contextlib.redirect_stdout(buf))
                if discovered_cfg is not None:
                    stack.enter_context(mock.patch.object(router, "load_config", return_value=discovered_cfg))
                else:
                    stack.enter_context(mock.patch.object(router, "fetch_cluster_availability", return_value=cluster))
                    stack.enter_context(mock.patch.object(served, "discovered", return_value=False))
                if cls_override is not None:
                    stack.enter_context(mock.patch.object(router, "classify_work_ps5", return_value=cls_override))
                with self.assertRaises(SystemExit) as cm:
                    cli.main_solve(["--task", "Write a small helper function", "--preset", mode, "--dry-run", "--effort", effort])
            self.assertEqual(cm.exception.code, 0)
            return json.loads(buf.getvalue())

        qwen4_4090 = {
            "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b"},
            "rtx3080": {"available": False, "state": "offline"},
            "m5_pro": {"available": False, "state": "offline"},
            "ps5": {"available": False, "state": "offline"},
            "monitor_ok": True,
        }
        qwen4_4090_busy = {
            **qwen4_4090,
            "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b", "slots_active": 1},
        }
        qwen4_3080_offload = {
            "rtx4090": {"available": False, "state": "offline"},
            "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080"},
            "m5_pro": {"available": False, "state": "offline"},
            "ps5": {"available": False, "state": "offline"},
            "monitor_ok": True,
        }
        discovered_cfg = {
            "generated_by": "gvs5h-router",
            "auto_presets": {"task": "solo", "batch": "solo"},
            "presets": {"solo": {"engine": "single_retry", "model": "deepseek-v4.1-flash", "pool_models": ["deepseek-v4.1-flash"]}},
            "catalog": load_catalog_dict(),
        }
        hard_cls = {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": False, "tooling_domain": "none", "tool_mode": "python"}

        for label, mode, kwargs, want_by_eff in (
            ("auto-4090", "auto", {"cluster": qwen4_4090}, {"low": "low", "xhigh": "high", "max": "high"}),
            ("auto-4090-hard-qwen4", "auto", {"cluster": qwen4_4090_busy, "cls_override": hard_cls}, {"low": "low", "medium": "medium", "high": "high", "max": "high"}),
            ("daily-4090", "daily", {"cluster": qwen4_4090}, {"low": "low", "xhigh": "high", "max": "high"}),
            ("auto-3080-offload", "auto", {"cluster": qwen4_3080_offload}, {"low": "low", "max": "high"}),
            ("discovered", "auto", {"discovered_cfg": discovered_cfg}, {"low": "low", "xhigh": "max", "max": "max"}),
        ):
            for req_eff, want_eff in want_by_eff.items():
                with self.subTest(path=label, effort=req_eff):
                    out = run_dry(mode, req_eff, **kwargs)["route"]
                    self.assertEqual(out["requested_effort"], req_eff)
                    self.assertEqual(out["effort"], want_eff)
                    self.assertTrue(out.get("effort_model"))


if __name__ == "__main__":
    unittest.main()
