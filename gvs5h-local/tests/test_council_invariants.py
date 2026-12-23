"""Council Round 1+2 regression & invariant tests for gvs5h-local.

Covers all 15 DeepSeek-led GVS5H rubric tests + all Auto-mode, publication, modality,
telemetry, hysteresis, batch-escalation, and zero-hardcode synthetic-model invariants.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shlex
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import acp_bridge, gateway, presets, router, solver, telemetry, worker_agent
from gvs5h_local.routing_core import (
    ModelCatalog,
    RequestFootprint,
    RouteRequest,
    classify_failure_kind,
    classify_repro_outcome,
    detect_explicit_model_request,
    inspect_request_media_and_tokens,
    map_effort_for_model,
    next_escalation_model,
    normalize_cluster_state,
    pick_cross_family_auditor,
    plan_phase_topology,
    resolve_context_promotion,
    select_route,
)
from gvs5h_local.telemetry import compute_dynamic_tail_cutoff


def _full_cluster(
    *,
    r4_avail: bool = True,
    r4_model: str | None = "qwen4-35b-a3b",
    r4_slots_tot: int = 22,
    r4_slots_act: int = 0,
    r3_avail: bool = True,
    r3_model: str | None = "qwen4-3080",
    r3_prof: str = "64k",
    m5_avail: bool = True,
    ps5_avail: bool = True,
) -> dict:
    return {
        "rtx4090": {
            "available": r4_avail,
            "state": "available" if r4_avail else "gaming",
            "active_model": r4_model if r4_avail else None,
            "loaded": bool(r4_avail and r4_model),
            "asleep": False,
            "slots_total": r4_slots_tot if r4_avail else 0,
            "slots_active": r4_slots_act,
            "n_ctx": 1048576 if r4_avail else 0,
        },
        "rtx3080": {
            "available": r3_avail,
            "state": "available" if r3_avail else "gaming",
            "active_model": r3_model if r3_avail else None,
            "profile": r3_prof if r3_avail else None,
            "loaded": bool(r3_avail and r3_model),
            "slots_total": 2 if r3_avail else 0,
            "slots_active": 0,
            "n_ctx": 65536 if r3_avail else 0,
            "vision": r3_avail,
        },
        "m5_pro": {
            "available": m5_avail,
            "state": "available" if m5_avail else "low_ram",
            "active_model": "qwen4-m5-pro" if m5_avail else None,
            "profile": "1m",
            "slots_total": 1 if m5_avail else 0,
            "slots_active": 0,
            "n_ctx": 1048576 if m5_avail else 0,
            "vision": False,
            "free_pct": 60 if m5_avail else 8,
        },
        "ps5": {"available": ps5_avail, "state": "available" if ps5_avail else "offline"},
    }


class TestDeepSeekRubricInvariants(unittest.TestCase):
    """All 15 required unit tests from Seat 2 (Opus 5.6) + Seat 1/3 DeepSeek-led rubrics."""

    def test_late_harvest_advisory_peer_test_does_not_reject_correct_code(self) -> None:
        """Opus #1 / Gemini B1: Blind 35B peer test failures stay advisory (reported in unresolved_evidence)
        and do NOT falsely roll back a passing candidate; only auditor-proven repros hard-block PASS."""
        with tempfile.TemporaryDirectory() as td:
            round_n = {"w": 0}

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f(x)\n### TASKS\n- [todo] implement"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nCheck edge cases\n### NEXT\n- implement"
                if "primary manager" in sys_txt.lower():
                    return f"### STATUS\ncontinue\n### NEXT\nImplement f.py round {round_n['w'] + 1}\n### TASKS\n- [todo] implement"
                round_n["w"] += 1
                if round_n["w"] == 1:
                    return "### FILE: f.py\n```python\ndef f(x): return 0\n```\n### NOTES\nr1\n### STATUS\npartial"
                return "### FILE: f.py\n```python\ndef f(x): return x\n```\n### NOTES\nr2\n### STATUS\nsolved"

            def fake_tool_worker(ws, **kw):
                b = kw.get("board")
                seat = kw.get("seat")
                if b and seat:
                    # Hallucinated/over-strict blind 35B peer test!
                    b.share_file(seat, "hallucinated_tests.py", "import f\nassert f.f(5) == 999\n")
                return {"answer": "shared", "files": {}, "notes": "", "cancelled": False}

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "tight_2", "focus_mode": "edge_cases", "verdict": "audit_with_lead"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_tool_worker), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Implement identity f(x) in f.py",
                    workdir=td,
                    preset="gvs5h-daily",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=2,
                    cluster_override=_full_cluster(),
                    task_id="ut_b1_advisory_peer",
                )
            self.assertTrue(res["passed"], "Hallucinated blind peer test must NOT reject correct code")
            self.assertTrue(res.get("unresolved_evidence"), "Unreviewed peer failure must be reported in unresolved_evidence")
            self.assertIn("def f(x): return x", (Path(td) / "f.py").read_text(encoding="utf-8"))

    def test_failed_round1_forwards_tests(self) -> None:
        """B2: Failed Round 1 must harvest & stage peer tests so Round 2 receives them."""
        with tempfile.TemporaryDirectory() as td:
            round_n = {"w": 0}
            saw_staged_in_r2 = {"ok": False}

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                user_txt = "\n".join(str(m.get("content") or "") for m in messages[1:])
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f(x)\n### TASKS\n- [todo] implement"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nCheck edge cases\n### NEXT\n- implement"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nFix f.py\n### TASKS\n- [todo] fix"
                round_n["w"] += 1
                if round_n["w"] == 1:
                    return "### FILE: f.py\n```python\ndef f(x): return 0\n```\n### NOTES\nr1\n### STATUS\npartial"
                if "_peer_audit/" in user_txt or "harvested after failed Round 1" in user_txt:
                    saw_staged_in_r2["ok"] = True
                return "### FILE: f.py\n```python\ndef f(x): return x\n```\n### NOTES\nr2\n### STATUS\nsolved"

            def fake_tool_worker(ws, **kw):
                b = kw.get("board")
                seat = kw.get("seat")
                if b and seat:
                    b.share_file(seat, "edge_tests.py", "import f\nassert f.f(-7) == -7\n")
                return {"answer": "shared", "files": {}, "notes": "", "cancelled": False}

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "tight_2", "focus_mode": "edge_cases", "verdict": "accept_lead"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_tool_worker), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Implement identity f(x) in f.py",
                    workdir=td,
                    preset="gvs5h-daily",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=2,
                    cluster_override=_full_cluster(),
                    task_id="ut_b2_r1_forward",
                )
            self.assertTrue(res["passed"])
            self.assertTrue(saw_staged_in_r2["ok"], "Peer test harvested after failed R1 must reach Round 2")

    def test_round2_reruns_proven_repro(self) -> None:
        """B3: Auditor's proven failing reproducer MUST be re-run against Round 2; unfixed code cannot PASS."""
        with tempfile.TemporaryDirectory() as td:
            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f\n### TASKS\n- [todo] f"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- f"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nImplement f.py\n### TASKS\n- [todo] f"
                # Worker ALWAYS emits buggy abs(x) (passes smoke f(5)==5, fails repro f(-2)==-2)
                return "### FILE: f.py\n```python\ndef f(x): return abs(x)\n```\n### NOTES\nbuggy\n### STATUS\nsolved"

            def fake_tool_worker(ws, **kw):
                role = str(kw.get("role") or "")
                if "auditor" in role:
                    return {
                        "answer": "Found bug on negative inputs",
                        "files": {"_auditor_repro.py": "import f\nassert f.f(-2) == -2\n"},
                        "notes": "",
                        "cancelled": False,
                    }
                return {"answer": "done", "files": {}, "notes": "", "cancelled": False}

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "tight_2", "focus_mode": "edge_cases", "verdict": "accept_lead"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_tool_worker), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Implement identity f(x) in f.py",
                    workdir=td,
                    preset="gvs5h-nano-audit",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=2,
                    cluster_override=_full_cluster(),
                    task_id="ut_b3_repro_gate",
                )
            self.assertFalse(res["passed"], "Candidate still failing auditor's proven reproducer must NOT pass")

    def test_fast_helper_cannot_preempt_lead(self) -> None:
        """B4: In a mixed worker_pool (Lead + fast helper), a fast helper's smoke pass must NEVER cancel the Lead."""
        with tempfile.TemporaryDirectory() as td:
            lead_finished = threading.Event()
            custom_preset = {
                "engine": "multiagent",
                "model": "mistral5-nano",
                "slot_4090": "mistral5-nano",
                "mgr_effort": "low",
                "wrk_effort": "high",
                "worker_pool": ["mistral5-nano", "qwen4-m5-pro"],
                "lead_only_winners": True,
                "multi_max_iters": 1,
                "max_tokens": 16384,
                "gate_model": None,
                "use_json_mgr": False,
            }

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f\n### TASKS\n- [todo] f"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- f"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nWrite f.py\n### TASKS\n- [todo] f"
                if model == "qwen4-m5-pro":
                    # Fast buggy helper passes smoke immediately
                    return "### FILE: f.py\n```python\ndef f(x): return abs(x)  # HELPER\n```\n### STATUS\nsolved"
                # Slower correct lead
                time.sleep(0.15)
                lead_finished.set()
                return "### FILE: f.py\n```python\ndef f(x): return x  # LEAD\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "get_preset", return_value=("ut-mixed", custom_preset)), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Implement f(x) = x in f.py",
                    workdir=td,
                    preset="ut-mixed",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_b4_no_preempt",
                )
            self.assertTrue(res["passed"])
            self.assertTrue(lead_finished.is_set(), "Lead branch must not be cancelled by fast helper")
            self.assertIn("# LEAD", (Path(td) / "f.py").read_text(encoding="utf-8"))

    def test_all_helpers_raise_falls_back_to_lead(self) -> None:
        """B8: If every parallel helper branch raises, the round falls back to the Lead instead of crashing."""
        with tempfile.TemporaryDirectory() as td:
            custom_preset = {
                "engine": "lead_fleet",
                "plan_model": "deepseek-v4.1-flash",
                "worker_model": "qwen4-m5-pro",
                "worker_pool": ["qwen4-m5-pro", "qwen4-3080"],
                "mgr_effort": "low",
                "wrk_effort": "high",
                "multi_max_iters": 1,
                "max_tokens": 16384,
                "gate_model": None,
                "use_json_mgr": False,
            }
            worker_models_seen: list[str] = []

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                user_txt = "\n".join(str(m.get("content") or "") for m in messages[1:])
                if "write a tight strategy" in sys_txt.lower() or "role: planner" in user_txt.lower():
                    return "### PLAN\nImplement f\n### TASKS\n- [todo] f"
                if "first worker" in sys_txt.lower() or "role: ideation" in user_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- f"
                if "primary manager" in sys_txt.lower() or "primary manager" in user_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nWrite f.py\n### TASKS\n- [todo] f"
                worker_models_seen.append(model)
                if model != "deepseek-v4.1-flash":
                    raise RuntimeError(f"helper {model} crashed!")
                return "### FILE: f.py\n```python\nX = 42\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "get_preset", return_value=("ut-fallback-lead", custom_preset)), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Write X = 42 in f.py",
                    workdir=td,
                    preset="ut-fallback-lead",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.X == 42"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_b8_lead_fallback",
                )
            self.assertTrue(res["passed"])
            self.assertIn("deepseek-v4.1-flash", worker_models_seen)

    def test_manage_runs_on_lead(self) -> None:
        """Heterogeneous/lead_fleet primary_manage MUST run on plan_model (Lead), NOT worker_model."""
        routes = presets.build_heterogeneous_routes(
            "deepseek-v4.1-flash",
            "qwen4-m5-pro",
            plan_effort="xhigh",
            worker_effort="high",
            mgr_effort="high",
        )
        self.assertEqual(routes["primary_plan"]["model"], "deepseek-v4.1-flash")
        self.assertEqual(routes["primary_manage"]["model"], "deepseek-v4.1-flash")
        self.assertEqual(routes["finalize"]["model"], "deepseek-v4.1-flash")
        self.assertEqual(routes["worker"]["model"], "qwen4-m5-pro")

    def test_worker_pool_reaches_engine(self) -> None:
        """B5: worker_pool configured on a multiagent/lead_fleet preset reaches _run_multiagent."""
        with tempfile.TemporaryDirectory() as td:
            seen_models: list[str] = []
            custom_preset = {
                "engine": "multiagent",
                "model": "qwen4-35b-a3b",
                "worker_pool": ["qwen4-m5-pro", "qwen4-3080"],
                "mgr_effort": "low",
                "wrk_effort": "medium",
                "multi_max_iters": 1,
                "max_tokens": 8192,
                "gate_model": None,
                "use_json_mgr": False,
            }

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nDo it\n### TASKS\n- [todo] x"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- x"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nWrite a.py\n### TASKS\n- [todo] a"
                seen_models.append(model)
                time.sleep(0.05)
                return "### FILE: a.py\n```python\nA = 1\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "get_preset", return_value=("ut-wp", custom_preset)), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Write A = 1 in a.py",
                    workdir=td,
                    preset="ut-wp",
                    output_files=["a.py"],
                    verify_cmd=f'{sys.executable} -c "import a; assert a.A == 1"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_b5_wp",
                )
            self.assertTrue(res["passed"])
            self.assertTrue(any(m in ("qwen4-m5-pro", "qwen4-3080") for m in seen_models), seen_models)

    def test_partial_files_merge(self) -> None:
        """solve_plan_fanout: two workers owning disjoint files integrate cleanly and pass global verify."""
        with tempfile.TemporaryDirectory() as td:
            plan_json = json.dumps({
                "subtasks": [
                    {"id": "s1", "owns_files": ["mod_a.py"], "interfaces": "VAL_A = 20", "depends_on": [], "desc": "Write mod_a.py"},
                    {"id": "s2", "owns_files": ["mod_b.py"], "interfaces": "VAL_B = 22", "depends_on": [], "desc": "Write mod_b.py"},
                ]
            })

            def fake_plan_chat(model, messages, **kwargs):
                return f"```json\n{plan_json}\n```"

            def fake_sub_solve(**kw):
                outs = kw["output_files"]
                sub_wd = Path(kw["workdir"])
                if outs == ["mod_a.py"]:
                    (sub_wd / "mod_a.py").write_text("VAL_A = 20\n", encoding="utf-8")
                elif outs == ["mod_b.py"]:
                    (sub_wd / "mod_b.py").write_text("VAL_B = 22\n", encoding="utf-8")
                return {"passed": True, "files_written": outs}

            with mock.patch.object(solver, "gateway_chat", side_effect=fake_plan_chat), \
                 mock.patch.object(solver, "solve_task", side_effect=fake_sub_solve):
                res = solver.solve_plan_fanout(
                    task="Create mod_a.py and mod_b.py whose values sum to 42",
                    workdir=td,
                    output_files=["mod_a.py", "mod_b.py"],
                    verify_cmd=f'{sys.executable} -c "import mod_a, mod_b; assert mod_a.VAL_A + mod_b.VAL_B == 42"',
                    cluster_override=_full_cluster(),
                )
            self.assertTrue(res["passed"])
            self.assertEqual(res["engine"], "plan_fanout")
            self.assertEqual(sorted(res["files_written"]), ["mod_a.py", "mod_b.py"])
            self.assertEqual(res["lead_reloads"], 0)

    def test_overlapping_ownership_rejected(self) -> None:
        """Overlapping owns_files or dependency cycles MUST be rejected cleanly by validate_task_graph."""
        ok1, _waves1, err1 = solver.validate_task_graph(
            [
                {"id": "a", "owns_files": ["shared.py"], "depends_on": []},
                {"id": "b", "owns_files": ["shared.py"], "depends_on": []},
            ],
            ["shared.py"],
        )
        self.assertFalse(ok1)
        self.assertIn("overlapping_ownership", err1)

        ok2, _waves2, err2 = solver.validate_task_graph(
            [
                {"id": "a", "owns_files": ["a.py"], "depends_on": ["b"]},
                {"id": "b", "owns_files": ["b.py"], "depends_on": ["a"]},
            ],
            ["a.py", "b.py"],
        )
        self.assertFalse(ok2)
        self.assertIn("cycle", err2)

    def test_single_3080_profile_per_phase(self) -> None:
        """plan_phase_topology normalizes mixed 3080 profiles so zero mid-phase 3080 SSH ping-pong occurs."""
        cat = presets.get_catalog()
        cl = _full_cluster()
        topo = plan_phase_topology(
            cat,
            lead_model="deepseek-v4.1-flash",
            prompt_tokens=8000,
            cluster=cl,
            worker_pool=["qwen4-3080", "qwen4-3080-swarm", "qwen4-m5-pro", "qwen4-m5-pro"],
            test_board_pool=["qwen4-3080-256k", "qwen4-m5-pro"],
            auditor_model="mistral5-3080",
            cutoff_model="qwen4-3080-swarm",
            m5_max_lanes=1,
            pin_3080_profile="mistral5",
        )
        self.assertEqual(topo["rtx3080_profile"], "mistral5")
        self.assertEqual(topo["auditor_model"], "mistral5-3080")
        # All non-mistral5 3080 models stripped from worker_pool, test_board_pool, and cutoff_model!
        for m in topo["worker_pool"] + topo["test_board_pool"] + [topo["cutoff_model"]]:
            if cat.node_of(m) == "rtx3080":
                self.assertEqual(cat.profile_of(m), "mistral5")
        # Joint M5 cap honored across worker_pool + test_board_pool (<= 1)!
        self.assertLessEqual(topo["m5_lanes_used"], 1)

    def test_auditor_differs_in_family_and_is_live(self) -> None:
        """B9: pick_cross_family_auditor never returns same family as Lead and skips unavailable nodes."""
        cat = presets.get_catalog()
        # With 3080 live, DeepSeek lead gets cross-family Mistral (never deepseek!)
        aud = pick_cross_family_auditor(cat, "deepseek-v4.1-flash", 10000, _full_cluster())
        self.assertIsNotNone(aud)
        self.assertNotEqual(cat.family_of(aud), "deepseek")
        self.assertEqual(aud, "mistral5-3080")
        # With 4090 gaming AND 3080 gaming, returns M5 (or None if nothing cross-family live) — NEVER offline 4090!
        cl_4090_down = _full_cluster(r4_avail=False, r3_avail=True)
        aud2 = pick_cross_family_auditor(cat, "deepseek-v4.1-flash", 10000, cl_4090_down)
        self.assertNotEqual(cat.node_of(aud2), "rtx4090")

    def test_lead_context_not_capped_at_60k(self) -> None:
        """B6: A 300K context file reaches a 1M Lead without being truncated to 60K."""
        with tempfile.TemporaryDirectory() as td:
            big_path = Path(td) / "big_spec.txt"
            sentinel = "END_OF_300K_SPEC_SENTINEL_999"
            big_path.write_text(("A" * 290000) + "\n" + sentinel + "\n", encoding="utf-8")
            seen_prompts: list[str] = []

            def fake_chat(model, messages, **kwargs):
                seen_prompts.append("\n".join(str(m.get("content") or "") for m in messages))
                return "### FILE: out.py\n```python\nOK = True\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Read big_spec.txt and write OK=True in out.py",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["out.py"],
                    context_files=["big_spec.txt"],
                    verify_cmd=f'{sys.executable} -c "import out; assert out.OK"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_b6_300k",
                )
            self.assertTrue(res["passed"])
            self.assertTrue(any(sentinel in p for p in seen_prompts), "300K context file was truncated before reaching 1M Lead")

    def test_served_model_mismatch_detected(self) -> None:
        """B10: gateway_chat records served_model and flags served_model_mismatch when gateway substitutes another model."""
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}\n',
            b"data: [DONE]\n",
        ]

        class _FakeResp:
            headers = {"X-GVS5H-Served-Model": "qwen4-3080"}
            def __init__(self):
                self._it = iter(sse_lines)
            def readline(self):
                return next(self._it, b"")
            def close(self):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        meta: dict = {}
        with mock.patch.object(gateway, "_resolve_chat_endpoint", return_value=("http://fake/v1/chat/completions", "k", "deepseek-v4.1-flash", False)), \
             mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            out = gateway.gateway_chat("deepseek-v4.1-flash", [{"role": "user", "content": "hi"}], meta=meta)
        self.assertEqual(out, "ok")
        self.assertEqual(meta["served_model"], "qwen4-3080")
        self.assertTrue(meta["served_model_mismatch"])

    def test_lease_blocks_other_heavy_model(self) -> None:
        """B11: Active 4090 lease for deepseek-v4.1-flash blocks mistral5-nano from scoring on rtx4090."""
        cat = presets.get_catalog()
        cl = _full_cluster(r4_model="deepseek-v4.1-flash", r4_slots_tot=1)
        leases = {"l1": {"node": "rtx4090", "profile": "deepseek-v4.1-flash", "run_id": "overnight-1"}}
        fp = inspect_request_media_and_tokens([{"role": "user", "content": "Solve hard algorithm"}])
        dec = select_route(
            RouteRequest(user_text="Solve hard algorithm", footprint=fp, allow_apex=True, difficulty="frontier"),
            cat,
            cl,
            leases=leases,
        )
        # Mistral on 4090 is blocked by DeepSeek lease -> routes to 3080 frontier (mistral5-3080), never evicts 4090!
        self.assertNotEqual(dec.node, "rtx4090")
        self.assertEqual(dec.model, "mistral5-3080")

    def test_registry_only_model_addition(self) -> None:
        """Adding, renaming, and removing a synthetic model in catalog JSON works with ZERO Python edits."""
        base_data = presets.get_catalog().to_dict()
        syn_data = copy.deepcopy(base_data)
        # Add synthetic frontier model on 4090 AND remove deepseek-v4.1-flash
        syn_data["models"].pop("deepseek-v4.1-flash", None)
        syn_data["models"]["synthetic-omega-200b"] = {
            "kind": "strata",
            "node": "rtx4090",
            "engine": "basalt",
            "resource_group": "rtx4090_basalt",
            "backend_model": "synthetic-omega-200b",
            "profile": "synthetic-omega-200b",
            "family": "omega",
            "tier": "frontier",
            "tier_4090": "apex",
            "rank": 4,
            "ctx": 1048576,
            "hard_max_tokens": 131072,
            "slots": 2,
            "modalities": ["text", "image"],
            "supports_tools": True,
            "supports_penalties": True,
            "supported_efforts": ["max", "high", "low"],
            "effort_map": {"xhigh": "max"},
            "auto_selectable": True,
            "allow_auto_reuse": True,
            "preserve_warm": False,
            "overnight_only": False,
            "live_solver": True,
            "roles": ["chat", "lead", "auditor"],
            "cold_load_s": 4.0,
            "est_decode_tps": 210.0,
            "est_prefill_tps": 5000.0,
            "est_output_ratio": 1.0,
            "explicit_keywords": ["omega 200b", "synthetic-omega-200b"],
            "name": "Synthetic Omega 200B",
        }
        syn_cat = ModelCatalog(syn_data)
        self.assertIsNone(syn_cat.get("deepseek-v4.1-flash"))
        self.assertEqual(syn_cat.node_of("synthetic-omega-200b"), "rtx4090")
        self.assertEqual(map_effort_for_model(syn_cat, "synthetic-omega-200b", "xhigh"), "max")
        # Explicit keyword detection finds synthetic model automatically
        em, _ = detect_explicit_model_request("Please use omega 200b for this", syn_cat)
        self.assertEqual(em, "synthetic-omega-200b")
        # Cross-family escalation from qwen4 discovers synthetic-omega-200b automatically
        fp = inspect_request_media_and_tokens([{"role": "user", "content": "Hard proof"}])
        esc = next_escalation_model(syn_cat, "qwen4-35b-a3b", {"qwen4"}, fp, _full_cluster())
        self.assertIn(esc, ("muse-glimmer-1.5", "synthetic-omega-200b", "mistral5-nano"))
        # Cross-family auditor for mistral5-nano picks synthetic-omega-200b or glimmer (never mistral)
        aud = pick_cross_family_auditor(syn_cat, "mistral5-nano", 5000, _full_cluster())
        self.assertNotEqual(syn_cat.family_of(aud), "mistral")


class TestAutoModeAndPublicationInvariants(unittest.TestCase):
    """Auto mode, publication safety, modality, telemetry, and static drift invariants."""

    def test_solo_fallback_publication_never_rolls_back(self) -> None:
        """Opus B1 / Astra B1 / Gemini B1: When solo preset fails and fallback passes, verified file stays on disk!"""
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "ans.py"
            target.write_text("ANS = 0\n", encoding="utf-8")
            calls = {"n": 0}

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nSet ANS=99\n### TASKS\n- [todo] ans"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- ans"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nWrite ans.py\n### TASKS\n- [todo] ans"
                calls["n"] += 1
                if calls["n"] == 1:
                    # First attempt (nano-solo) fails verify
                    return "### FILE: ans.py\n```python\nANS = 1\n```\n### STATUS\nsolved"
                # Fallback attempt (gvs5h-nano-swarm32k) passes verify!
                return "### FILE: ans.py\n```python\nANS = 99\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "tight_2", "focus_mode": "edge_cases", "verdict": "accept_lead"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", return_value={"answer": "ok", "files": {}, "notes": "", "cancelled": False}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Set ANS = 99 in ans.py",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["ans.py"],
                    verify_cmd=f'{sys.executable} -c "import ans; assert ans.ANS == 99"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_pub_solo_fallback",
                )
            self.assertTrue(res["passed"])
            self.assertEqual(res["files_written"], ["ans.py"])
            self.assertIn("ANS = 99", target.read_text(encoding="utf-8"), "Outer finally rolled back winning fallback file!")

    def test_base64_image_not_inflated_and_video_routing(self) -> None:
        """Opus B4 / Astra B2 / Gemini B5: 900KB base64 PNG must NOT inflate token count, and video routes to video-capable node."""
        b64_png = "A" * 900_000
        msgs_img = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this screenshot?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ],
        }]
        fp_img = inspect_request_media_and_tokens(msgs_img)
        self.assertIn("image", fp_img.modalities)
        self.assertLess(fp_img.total_prompt_tokens, 2500, f"Base64 PNG inflated tokens to {fp_img.total_prompt_tokens}")

        msgs_vid = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this clip"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + "B" * 200_000}},
            ],
        }]
        fp_vid = inspect_request_media_and_tokens(msgs_vid)
        self.assertIn("video", fp_vid.modalities)
        cat = presets.get_catalog()
        # With 4090 available, video goes to video-capable 4090 model (glimmer or home)
        dec_ok = select_route(RouteRequest(footprint=fp_vid, allow_apex=True, difficulty="standard"), cat, _full_cluster())
        self.assertFalse(dec_ok.unavailable)
        self.assertTrue(cat.supports_modalities(dec_ok.model, {"video"}))
        # With 4090 offline, NO live node supports video -> unavailable=True (never silently routes to text-only M5!)
        dec_off = select_route(RouteRequest(footprint=fp_vid, allow_apex=True, difficulty="standard"), cat, _full_cluster(r4_avail=False))
        self.assertTrue(dec_off.unavailable)

    def test_negation_and_meta_questions_never_trigger_swap(self) -> None:
        """Opus B2 / Astra B3 / Gemini B2: Negations and meta-questions never trigger explicit model routing."""
        cat = presets.get_catalog()
        for text in (
            "Don't use mistral 5 for this",
            "Do not use deepseek here",
            "Why was mistral 5 slow yesterday?",
            "Explain muse glimmer 1.5 architecture",
            "Compare apex-multi and nano-solo",
        ):
            m, kw = detect_explicit_model_request(text, cat)
            self.assertIsNone(m, f"False explicit match {m!r} ({kw!r}) for {text!r}")

        for text, expected in (
            ("Use mistral 5 nano to audit this", "mistral5-nano"),
            ("Switch to muse glimmer 1.5 for this UI", "muse-glimmer-1.5"),
            ("Run on deepseek v4.1 for overnight analysis", "deepseek-v4.1-flash"),
        ):
            m, _ = detect_explicit_model_request(text, cat)
            self.assertEqual(m, expected, f"Missed explicit match for {text!r}")

    def test_m5_text_only_and_256k_vision_overflow_to_glimmer(self) -> None:
        """M5 Pro is text-only; >220K image prompt on mistral5-nano overflows to muse-glimmer-1.5."""
        cat = presets.get_catalog()
        self.assertFalse(cat.supports_modalities("qwen4-m5-pro", {"image"}))
        # When 4090 offline and image attached, routes to 3080 (CPU vision), NEVER text-only M5!
        fp_img = inspect_request_media_and_tokens([
            {"role": "user", "content": [{"type": "text", "text": "Inspect"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
        ])
        dec = select_route(RouteRequest(footprint=fp_img, allow_apex=True, difficulty="standard"), cat, _full_cluster(r4_avail=False))
        self.assertEqual(dec.node, "rtx3080")
        # >220K token image prompt on mistral5-nano overflows to muse-glimmer-1.5 (512K vision)!
        fp_big_img = inspect_request_media_and_tokens([
            {"role": "user", "content": [{"type": "text", "text": "x" * 950_000}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
        ])
        prom, why = resolve_context_promotion(cat, "mistral5-nano", fp_big_img)
        self.assertEqual(prom, "muse-glimmer-1.5")
        self.assertIn("vision_overflow", why)

    def test_context_promotion_hysteresis_420k_360k(self) -> None:
        """Promote >420K to -1m, hold -1m between 360K..420K (no oscillation!), demote only <360K."""
        cat = presets.get_catalog()
        # Note: inspect_request_media_and_tokens uses ~3.1 chars/token for dense text
        fp_430k = inspect_request_media_and_tokens([{"role": "user", "content": "x" * int(435_000 * 3.15)}])
        fp_390k = inspect_request_media_and_tokens([{"role": "user", "content": "x" * int(390_000 * 3.15)}])
        fp_300k = inspect_request_media_and_tokens([{"role": "user", "content": "x" * int(300_000 * 3.15)}])

        p1, _ = resolve_context_promotion(cat, "mistral5-nano", fp_430k)
        self.assertEqual(p1, "mistral5-nano-1m")
        # Hysteresis hold at 390K
        p2, why2 = resolve_context_promotion(cat, "mistral5-nano", fp_390k, prev_promoted_model="mistral5-nano-1m")
        self.assertEqual(p2, "mistral5-nano-1m")
        self.assertIn("hysteresis", why2)
        # Below 360K returns to base 512K profile
        p3, _ = resolve_context_promotion(cat, "mistral5-nano", fp_300k, prev_promoted_model="mistral5-nano-1m")
        self.assertEqual(p3, "mistral5-nano")

    def test_unverified_glimmer_cascade_runs_at_least_one_call(self) -> None:
        """Opus B6: Unverified cascade_pool (verify_cmd=None) runs >=1 call instead of returning 0-call failure."""
        with tempfile.TemporaryDirectory() as td:
            called = {"n": 0}

            def fake_chat(model, messages, **kwargs):
                called["n"] += 1
                return "Here is the explanation."

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Explain quicksort briefly",
                    workdir=td,
                    preset="cascade-glimmer-8",
                    verify_cmd=None,
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_b6_unverified_cascade",
                )
            self.assertGreaterEqual(called["n"], 1)
            self.assertTrue(res["passed"])

    def test_telemetry_excludes_mocks_and_triggers_circuit_breaker(self) -> None:
        """Telemetry ignores <2s mocks, cancelled, infra errors, and unverified runs; 3 upstream errors open 5m circuit."""
        with tempfile.TemporaryDirectory() as td:
            store = telemetry.TelemetryStore(Path(td) / "tel.sqlite")
            # All 4 should be ignored for pass-rate EWMA
            self.assertFalse(store.record_outcome(requested_model="m1", served_model="m1", passed=True, verified=True, elapsed_s=0.3))
            self.assertFalse(store.record_outcome(requested_model="m1", served_model="m1", passed=True, verified=False, elapsed_s=5.0))
            self.assertFalse(store.record_outcome(requested_model="m1", served_model="m1", passed=False, verified=True, cancelled=True, elapsed_s=5.0))
            self.assertFalse(store.record_outcome(requested_model="m1", served_model="m1", passed=False, verified=True, infra_error=True, elapsed_s=5.0))
            self.assertEqual(store.snapshot_for_model("m1")["n"], 0)
            # 5 genuine verified runs record and compute bounded utility delta
            for _ in range(6):
                self.assertTrue(store.record_outcome(requested_model="m1", served_model="m1", passed=True, verified=True, elapsed_s=8.0, decode_tps=180.0))
            snap = store.snapshot_for_model("m1")
            self.assertEqual(snap["n"], 6)
            self.assertGreater(snap["utility_delta"], 0.0)
            self.assertLessEqual(abs(snap["utility_delta"]), 0.15)
            # 3 consecutive upstream errors open circuit breaker
            store.record_upstream_error("m1")
            store.record_upstream_error("m1")
            self.assertFalse(store.is_circuit_open("m1"))
            store.record_upstream_error("m1")
            self.assertTrue(store.is_circuit_open("m1"))

    def test_checkpoint_fingerprint_invalidation(self) -> None:
        """Editing a task prompt/verify_cmd invalidates stale checkpoint hit on resume."""
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.jsonl"
            t1 = {"id": "t1", "task": "Write A=1", "verify_cmd": "true"}
            fp1 = solver._task_fingerprint(t1, td)
            ckpt.write_text(json.dumps({"task_id": "t1", "passed": True, "task_fingerprint": fp1}) + "\n", encoding="utf-8")

            ran = []
            def fake_solve(**kw):
                ran.append(kw["task"])
                return {"task_id": kw["task_id"], "passed": True, "primary_model": kw["slot_model_override"], "elapsed_s": 0.05}

            t1_edited = {"id": "t1", "task": "Write A=2 (edited!)", "verify_cmd": "true"}
            with mock.patch.object(solver, "solve_task", side_effect=fake_solve):
                res = solver.solve_batch(
                    tasks=[t1_edited],
                    preset="3080-only",
                    default_workdir=td,
                    checkpoint_file=str(ckpt),
                    cluster_override=_full_cluster(),
                )
            self.assertEqual(res["resumed_from_checkpoint"], 0)
            self.assertEqual(len(ran), 1)

    def test_wave_escalation_and_systemic_circuit_breaker(self) -> None:
        """Systemic >60% identical error burst halts wave escalation; selective failures escalate cross-family."""
        # Systemic burst (80% failed with identical ImportError) -> trips breaker
        sys_trip, reason = solver._should_abort_wave_escalation([
            {"passed": False, "verify": {"output": "ModuleNotFoundError: No module named foo"}} for _ in range(8)
        ] + [{"passed": True} for _ in range(2)])
        self.assertTrue(sys_trip, reason)
        # Selective 20% failure -> does NOT trip breaker
        sel_trip, _ = solver._should_abort_wave_escalation([
            {"passed": False, "verify": {"output": "AssertionError: edge case 1"}},
            {"passed": False, "verify": {"output": "AssertionError: edge case 2"}},
        ] + [{"passed": True} for _ in range(8)])
        self.assertFalse(sel_trip)

    def test_cross_repo_parity_and_static_zero_hardcode(self) -> None:
        """Verify routing_core.py == ha-jev-voice-pipeline/scripts/gvs5h_routing.py and catalog parity."""
        repo_local = Path(__file__).resolve().parents[1]
        repo_ha = repo_local.parent / "ha-jev-voice-pipeline"
        if not repo_ha.is_dir():
            self.skipTest("ha-jev-voice-pipeline sibling repo not present")
        local_rc = (repo_local / "gvs5h_local" / "routing_core.py").read_text(encoding="utf-8")
        ha_rc = (repo_ha / "scripts" / "gvs5h_routing.py").read_text(encoding="utf-8")
        self.assertEqual(local_rc, ha_rc, "routing_core.py and gvs5h_routing.py have drifted!")

        local_cat = json.loads((repo_local / "gvs5h_local" / "data" / "cluster_catalog.json").read_text(encoding="utf-8"))
        ha_cat = json.loads((repo_ha / "control-plane" / "cluster_catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(local_cat, ha_cat, "cluster_catalog.json drifted between repos!")

        # Zero hardcoded model IDs in routing_core.py control flow!
        for banned in ("mistral5-nano", "deepseek-v4.1-flash", "muse-glimmer-1.5", "qwen4-3080", "mistral5-3080"):
            self.assertNotIn(f'"{banned}"', local_rc, f"Hardcoded model ID {banned!r} found in routing_core.py!")

    def test_lease_keeper_heartbeat_and_release(self) -> None:
        """LeaseKeeper acquires short-TTL lease, heartbeats, and guarantees release on exit/exception."""
        calls: list[tuple[str, dict]] = []

        def fake_acq(node, profile, *, run_id="", ttl_s=90.0, **_kw):
            calls.append(("acquire", {"run_id": run_id, "node": node, "profile": profile, "ttl_s": ttl_s}))
            return "lease_123"

        def fake_rel(lease_id):
            calls.append(("release", {"lease_id": lease_id}))
            return True

        with mock.patch.object(gateway, "acquire_gateway_lease", side_effect=fake_acq), \
             mock.patch.object(gateway, "release_gateway_lease", side_effect=fake_rel):
            lk = gateway.LeaseKeeper("rtx4090", "mistral5-nano", run_id="run_hb", ttl_s=60.0)
            lk.renew_every_s = 0.05
            with self.assertRaises(RuntimeError):
                with lk:
                    self.assertEqual(lk.lease_id, "lease_123")
                    time.sleep(0.14)
                    raise RuntimeError("boom")

        acquires = [c for c in calls if c[0] == "acquire"]
        releases = [c for c in calls if c[0] == "release"]
        self.assertGreaterEqual(len(acquires), 2, f"Expected initial acquire + heartbeat renew, got {calls}")
        self.assertEqual(len(releases), 1, f"Expected guaranteed single release on exception, got {calls}")
        self.assertEqual(releases[0][1]["lease_id"], "lease_123")

    def test_catalog_tool_calling_flags_match_live_probes(self) -> None:
        """Proven tool-calling models report supports_tools=True; DeepSeek UD-IQ1_M stays gated off."""
        cat = presets.get_catalog()
        for mid in (
            "qwen4-35b-a3b",
            "qwen4-35b-a3b-batch",
            "muse-glimmer-1.5",
            "muse-glimmer-1.5-swarm",
            "mistral5-nano",
            "mistral5-nano-1m",
            "mistral5-nano-vision",
            "qwen4-3080",
            "mistral5-3080",
            "qwen4-m5-pro",
        ):
            self.assertTrue(cat.get(mid).get("supports_tools"), f"{mid} must have supports_tools=True")
        ds = cat.get("deepseek-v4.1-flash")
        self.assertFalse(ds.get("supports_tools"))
        self.assertFalse(ds.get("auto_selectable"))
        self.assertTrue(ds.get("overnight_only"))
        # A frontier tool-calling request must NOT route to supports_tools=False DeepSeek even when warm!
        fp_tools = inspect_request_media_and_tokens(
            [{"role": "user", "content": "Refactor this module"}],
            tools=[{"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}}],
        )
        cl_ds = _full_cluster(r4_model="deepseek-v4.1-flash", r4_slots_tot=1)
        dec_tools = select_route(RouteRequest(footprint=fp_tools, allow_apex=True, difficulty="frontier"), cat, cl_ds)
        self.assertNotEqual(dec_tools.model, "deepseek-v4.1-flash")
        self.assertTrue(cat.get(dec_tools.model).get("supports_tools"))
        # A video request when idle unleased mistral5-nano is warm on 4090 swaps to video-capable 4090 instead of unavailable!
        fp_vid = inspect_request_media_and_tokens([{
            "role": "user",
            "content": [{"type": "text", "text": "Analyze clip"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}],
        }])
        cl_nano = _full_cluster(r4_model="mistral5-nano", r4_slots_tot=1)
        dec_vid = select_route(RouteRequest(footprint=fp_vid, allow_apex=True, difficulty="standard"), cat, cl_nano)
        self.assertFalse(dec_vid.unavailable)
        self.assertTrue(cat.supports_modalities(dec_vid.model, {"video"}))


class TestCouncilRound3Blockers(unittest.TestCase):
    """Targeted regression tests for every Round 2 blocker raised by Gemini Neon, Opus 5.6, and Astra 6.3."""

    def test_deepseek_never_auto_selected_even_when_warm_or_overnight_keyword(self) -> None:
        """Opus #2 / Gemini A6 / Astra #3: Zero automatic path may ever select DeepSeek."""
        cat = presets.get_catalog()
        # "overnight" keyword in prompt must NOT trigger DeepSeek!
        exp_m, _kw = detect_explicit_model_request("Add a CI job that should run overnight", cat)
        self.assertIsNone(exp_m)

        # Warm DeepSeek on 4090 must NOT be reused by interactive frontier Auto turns (offloads to mistral5-3080!)
        cl_ds = _full_cluster(r4_model="deepseek-v4.1-flash", r4_slots_tot=1)
        fp = inspect_request_media_and_tokens([{"role": "user", "content": "Prove lock-free ABA safety"}])
        dec = select_route(RouteRequest(footprint=fp, allow_apex=True, difficulty="frontier"), cat, cl_ds)
        self.assertNotEqual(dec.model, "deepseek-v4.1-flash")
        self.assertEqual(dec.model, "mistral5-3080")

        # router.py must also never promote warm DeepSeek into gvs5h-overnight!
        r = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "wants_deepseek": False},
            cl_ds,
        )
        self.assertNotEqual(r["solve_preset"], "gvs5h-overnight")
        self.assertNotEqual(r["orchestrator_model"], "deepseek-v4.1-flash")

        # DeepSeek forces tool_mode="off" even when requested python tools!
        self.assertEqual(solver._worker_tool_mode(None, model="deepseek-v4.1-flash"), "off")

    def test_negation_curly_apostrophe_and_exact_id_directive_required(self) -> None:
        """Opus #3: Negated model mentions (including phone curly apostrophes) and bare mentions never select a model."""
        cat = presets.get_catalog()
        for txt in (
            "Don't use the mistral5-nano model",
            "Don\u2019t use mistral 5",
            "Why did mistral5-nano fail on this prompt?",
            "Compare muse-glimmer-1.5 vs qwen4-35b-a3b",
        ):
            m, _kw = detect_explicit_model_request(txt, cat)
            self.assertIsNone(m, f"False explicit match for {txt!r}: got {m}")
        # Genuine directive still works!
        m_ok, _ = detect_explicit_model_request("Please use mistral5-nano for this proof", cat)
        self.assertEqual(m_ok, "mistral5-nano")

    def test_post_promotion_same_profile_allow_apex_and_chained_vision_1m(self) -> None:
        """Gemini A2: Post-promotion eff_same_profile, gvs5h-daily never promotes to preserve_warm 1m, 450K+image chains to glimmer-1m."""
        cat = presets.get_catalog()
        # 1. 450K + image on mistral5-nano chains Step 1 (glimmer) -> Step 2 (glimmer-1m)!
        fp_450k_img = RequestFootprint(
            input_tokens=450000,
            media_tokens=1500,
            total_prompt_tokens=451500,
            output_allowance=16384,
            total_footprint_tokens=467884,
            modalities={"text", "image"},
            n_images=1,
        )
        prom, _why = resolve_context_promotion(cat, "mistral5-nano", fp_450k_img)
        self.assertEqual(prom, "muse-glimmer-1.5-1m")

        # 2. gvs5h-daily (allow_apex=False) must NEVER promote muse-glimmer-1.5 into preserve_warm muse-glimmer-1.5-1m!
        cl_gl = _full_cluster(r4_model="muse-glimmer-1.5", r4_slots_tot=8)
        dec_daily = select_route(RouteRequest(footprint=fp_450k_img, allow_apex=False, difficulty="standard"), cat, cl_gl)
        self.assertNotEqual(dec_daily.model, "muse-glimmer-1.5-1m")

        # 3. Warm mistral5-nano (512K) promoting to mistral5-nano-1m (different profile!) must NOT report warm=True / 0 swap!
        fp_450k = RequestFootprint(
            input_tokens=450000,
            media_tokens=0,
            total_prompt_tokens=450000,
            output_allowance=16384,
            total_footprint_tokens=466384,
            modalities={"text"},
        )
        cl_nano = _full_cluster(r4_model="mistral5-nano", r4_slots_tot=1)
        dec_prom = select_route(RouteRequest(footprint=fp_450k, allow_apex=True, difficulty="frontier"), cat, cl_nano)
        self.assertEqual(dec_prom.model, "mistral5-nano-1m")
        self.assertEqual(dec_prom.base_model, "mistral5-nano")
        self.assertIn("warm=0", dec_prom.reason)
        self.assertFalse(dec_prom.ranked_candidates[0]["warm"])
        self.assertGreater(dec_prom.ranked_candidates[0]["swap_s"], 0.0)

    def test_verify_timeout_escalates_and_loaded_slot_tps_tail_cutoff(self) -> None:
        """Opus #6, #7, #8: Verify timeout is GENUINE_ASSERTION (unless baseline timed out), tail_cutoff uses loaded slot speed, telemetry auto-isolates."""
        fk_loop = classify_failure_kind({"ran": True, "passed": False, "timed_out": True, "returncode": 124, "output": "TIMEOUT"})
        self.assertEqual(fk_loop, "GENUINE_ASSERTION")
        fk_base = classify_failure_kind(
            {"ran": True, "passed": False, "timed_out": True, "returncode": 124, "output": "TIMEOUT"},
            baseline_timed_out=True,
        )
        self.assertEqual(fk_base, "INFRA_FATAL")

        cat = presets.get_catalog()
        # Loaded per-slot speed for 4090 home (37 t/s) vs 3080 64k (83 t/s) keeps slow nodes working!
        tc = compute_dynamic_tail_cutoff(22, cat.batch_slot_tps_of("qwen4-35b-a3b"), cat.batch_slot_tps_of("qwen4-3080"))
        self.assertLessEqual(tc, 22)
        self.assertLess(tc, 15, f"Expected reasonable tail cutoff using loaded per-slot t/s, got {tc}")

        # Telemetry store auto-isolates under unittest (never writes to ~/.local/state/gvs5h-local/telemetry.db!)
        ts = telemetry.TelemetryStore()
        self.assertNotIn(".local/state/gvs5h-local", str(ts.db_path))

    def test_finalize_clears_confirmed_open_failures_after_repair(self) -> None:
        """Gemini B1 / Astra #1: If Round 1 fails auditor repro, Round 2 fails smoke, and Finalize fixes BOTH, return PASS."""
        with tempfile.TemporaryDirectory() as td:
            custom_preset = {
                "engine": "multiagent",
                "model": "mistral5-nano",
                "mgr_effort": "low",
                "wrk_effort": "low",
                "multi_max_iters": 2,
                "manager_decides_done": True,
                "auditor_model": "qwen4-3080-256k",
                "auditor_effort": "high",
                "auditor_max_tokens": 16384,
                "auditor_total_tokens": 16384,
                "auditor_max_rounds": 4,
                "max_tokens": 16384,
                "gate_model": None,
                "use_json_mgr": False,
            }
            state = {"w": 0}

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f\n### TASKS\n- [todo] f"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- f"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nFix f.py\n### TASKS\n- [todo] f"
                if "finalizer" in sys_txt.lower():
                    return "### FILE: f.py\n```python\ndef f(x): return x\n```\n### NOTES\nfixed in finalize\n"
                state["w"] += 1
                if state["w"] == 1:
                    # Passes smoke f(5)==5, fails auditor repro f(-3)==-3
                    return "### FILE: f.py\n```python\ndef f(x): return abs(x)\n```\n### STATUS\nsolved"
                # Round 2 fails smoke
                return "### FILE: f.py\n```python\ndef f(x): return 0\n```\n### STATUS\npartial"

            def fake_auditor(ws, **kw):
                return {
                    "answer": "Found negative-input bug",
                    "notes": "Found bug",
                    "files": {"_auditor_repro.py": "import f\nassert f.f(-3) == -3\n"},
                    "cancelled": False,
                }

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "get_preset", return_value=("ut-fin-clear", custom_preset)), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_auditor), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Implement identity f(x)",
                    workdir=td,
                    preset="ut-fin-clear",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=2,
                    cluster_override=_full_cluster(),
                    task_id="ut_fin_clear",
                )
            self.assertTrue(res["passed"], f"Clean finalize repair must return PASS, got: {res.get('verify')}")
            self.assertIn("return x", (Path(td) / "f.py").read_text(encoding="utf-8"))

    def test_cancelled_after_verify_and_concurrent_edit_protected(self) -> None:
        """Astra #2: Cancel right after verify returns cancelled=True, passed=False, writes nothing; failed attempt preserves concurrent edits."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.py"
            p.write_text("V = 0\n", encoding="utf-8")
            cancel_ev = threading.Event()

            def fake_chat_cancel(model, messages, **kwargs):
                # Cancel right as model finishes (before final publication)
                cancel_ev.set()
                return "### FILE: a.py\n```python\nV = 1\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat_cancel):
                res = solver.solve_task(
                    task="Set V=1",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["a.py"],
                    verify_cmd=f'{sys.executable} -c "import a; assert a.V == 1"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    cancel_event=cancel_ev,
                    task_id="ut_cancel_pub",
                )
            self.assertFalse(res["passed"])
            self.assertTrue(res["cancelled"])
            self.assertEqual(res["files_written"], [])
            self.assertEqual(p.read_text(encoding="utf-8"), "V = 0\n")

            # Concurrent external edit during a failed attempt must NOT be clobbered by rollback!
            def fake_chat_fail_concurrent(model, messages, **kwargs):
                p.write_text("V = 999  # user concurrent edit\n", encoding="utf-8")
                return "### FILE: a.py\n```python\nV = -1\n```\n### STATUS\npartial"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat_fail_concurrent):
                res2 = solver.solve_task(
                    task="Set V=1",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["a.py"],
                    verify_cmd=f'{sys.executable} -c "import a; assert a.V == 1"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_concurrent_edit",
                )
            self.assertFalse(res2["passed"])
            self.assertEqual(p.read_text(encoding="utf-8"), "V = 999  # user concurrent edit\n")

    def test_plan_fanout_precancelled_and_undeclared_wave0_rejected(self) -> None:
        """Astra #2: Pre-cancelled fanout writes nothing; undeclared wave0_files path is rejected."""
        with tempfile.TemporaryDirectory() as td:
            ev = threading.Event()
            ev.set()
            res = solver.solve_plan_fanout(
                task="Write a.py",
                workdir=td,
                output_files=["a.py"],
                wave0_contracts={"undeclared.py": "BAD = 1\n"},
                subtasks_override=[{"id": "t1", "owns_files": ["a.py"], "interfaces": "", "depends_on": [], "desc": "a"}],
                cancel_event=ev,
                cluster_override=_full_cluster(),
            )
            self.assertFalse(res["passed"])
            self.assertTrue(res["cancelled"])
            self.assertEqual(res["files_written"], [])
            self.assertFalse((Path(td) / "undeclared.py").exists())

    def test_acp_live_solver_presets_exclude_board_swarm_and_audit(self) -> None:
        """Astra #6 / Opus B4: Explicit board, swarm, and audit presets must NEVER be bypassed into the live solver."""
        from gvs5h_local import acp_bridge
        live = acp_bridge._live_solver_presets()
        self.assertIn("nano-solo", live)
        self.assertIn("glimmer-solo", live)
        for forbidden in ("gvs5h-nano-swarm32k", "gvs5h-nano-board", "gvs5h-nano-audit", "gvs5h-glimmer-board", "gvs5h-overnight"):
            self.assertNotIn(forbidden, live)

    def test_offline_m5_only_caps_concurrency_and_all_offline_fails_explicitly(self) -> None:
        """Astra #4 / B5 / B7: M5-only caps concurrency to 1; all-offline returns explicit per-item unavailable."""
        with tempfile.TemporaryDirectory() as td:
            cl_all_off = _full_cluster(r4_avail=False, r3_avail=False, m5_avail=False)
            res_off = solver.solve_batch(
                tasks=[{"id": "t1", "task": "a", "workdir": td}, {"id": "t2", "task": "b", "workdir": td}],
                preset="cascade-glimmer-8",
                default_workdir=td,
                cluster_override=cl_all_off,
            )
            self.assertTrue(res_off.get("unavailable"))
            self.assertEqual(res_off["passed"], 0)
            self.assertEqual(len(res_off["results"]), 2)
            self.assertTrue(all(r.get("unavailable") for r in res_off["results"]))

            cl_m5_only = _full_cluster(r4_avail=False, r3_avail=False, m5_avail=True)
            seen_conc: dict[str, int] = {}
            with mock.patch.object(solver, "solve_task", return_value={"task_id": "t1", "passed": True, "calls": 1, "completion_tokens": 10, "elapsed_s": 0.1}):
                res_m5 = solver.solve_batch(
                    tasks=[{"id": f"t{i}", "task": f"x{i}", "workdir": td} for i in range(4)],
                    preset="cascade-glimmer-8",
                    default_workdir=td,
                    cluster_override=cl_m5_only,
                )
            self.assertEqual(res_m5["concurrency"], 1, "M5-only fallback must cap concurrency to m5_max_lanes=1")

    def test_worker_history_trim_enforces_physical_32k_ctx_and_sandbox_isolates_unowned_fixtures(self) -> None:
        """Astra #2 & #5: Trimmed 32K prompt stays strictly <= 32768 tokens; unowned text fixture is copied, not symlinked."""
        from gvs5h_local import worker_agent
        sys_msg = {"role": "system", "content": "sys " * 500}
        huge_msgs = [
            {"role": "user", "content": "spec " * 25000},
            {"role": "assistant", "content": "working " * 5000},
            {"role": "user", "content": "continue " * 5000},
        ]
        trimmed = worker_agent._trim_worker_history("qwen4-3080-swarm", sys_msg, huge_msgs, max_tokens=4096)
        toks = gateway.est_prompt_tokens([sys_msg] + trimmed, tools=worker_agent.WORKER_TOOL_SPECS)
        self.assertLessEqual(toks, 32768, f"Trimmed prompt ({toks}) exceeded 32K ctx!")

        with tempfile.TemporaryDirectory() as td:
            fix = Path(td) / "fixture.txt"
            fix.write_text("ORIGINAL\n", encoding="utf-8")
            sbx = worker_agent.WorkerSandbox(td, output_files=["out.py"], tag="iso")
            try:
                # Subprocess writing to unowned fixture must NOT mutate real workdir!
                self.assertFalse((sbx.root / "fixture.txt").is_symlink())
                worker_agent._sbx_run_command(sbx, {"command": "echo MUTATED > fixture.txt"})
                self.assertEqual(fix.read_text(encoding="utf-8"), "ORIGINAL\n")
            finally:
                sbx.cleanup()

    def test_checkpoint_invalidates_on_context_edit_and_missing_output(self) -> None:
        """Astra #6: Editing a context_file or deleting a declared output_file invalidates checkpoint resume."""
        with tempfile.TemporaryDirectory() as td:
            ctx_f = Path(td) / "spec.txt"
            out_f = Path(td) / "ans.py"
            ctx_f.write_text("v1\n", encoding="utf-8")
            out_f.write_text("A = 1\n", encoding="utf-8")
            item = {"id": "t1", "task": "write ans.py", "context_files": ["spec.txt"], "output_files": ["ans.py"], "workdir": td}
            fp1 = solver._task_fingerprint(item, td)
            ctx_f.write_text("v2\n", encoding="utf-8")
            fp2 = solver._task_fingerprint(item, td)
            self.assertNotEqual(fp1, fp2, "Context file edit must invalidate task fingerprint")

            ckpt = Path(td) / "ckpt.jsonl"
            ckpt.write_text(json.dumps({"task_id": "t1", "passed": True, "task_fingerprint": fp2}) + "\n", encoding="utf-8")
            out_f.unlink()  # Delete declared output!
            ran = []
            with mock.patch.object(solver, "solve_task", side_effect=lambda **kw: (ran.append(kw["task_id"]), {"task_id": kw["task_id"], "passed": True, "calls": 1, "completion_tokens": 5, "elapsed_s": 0.1})[1]):
                res = solver.solve_batch(tasks=[item], preset="nano-solo", default_workdir=td, checkpoint_file=str(ckpt), cluster_override=_full_cluster())
            self.assertEqual(ran, ["t1"], "Missing declared output file must force re-run instead of trusting checkpoint")
            self.assertEqual(res["resumed_from_checkpoint"], 0)

    def test_repro_file_not_found_invalid_and_unittest_distinct_signatures(self) -> None:
        """Astra #6 & Opus non-blocking: FileNotFoundError in repro is INVALID_TEST; distinct unittest failures don't trip identical_error_burst."""
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "FileNotFoundError: missing fixture.json"}),
            "INVALID_TEST",
        )
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "AssertionError: expected 5 got 4"}),
            "PROVEN_ASSERTION_BUG",
        )
        # 6 distinct unittest failures all end with "FAILED (failures=1)" — must NOT falsely abort wave escalation!
        distinct_results = [
            {"task_id": f"t{i}", "passed": False, "cancelled": False, "verify": {"ran": True, "passed": False, "returncode": 1, "output": f"AssertionError: case_{i} mismatch\n\nRan 1 test in 0.01s\n\nFAILED (failures=1)"}}
            for i in range(6)
        ] + [{"task_id": f"ok{i}", "passed": True, "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "OK"}} for i in range(6)]
        abort, why = solver._should_abort_wave_escalation(distinct_results)
        self.assertFalse(abort, f"Distinct unittest failures falsely aborted wave escalation: {why}")

    def test_next_escalation_skips_toolless_deepseek_and_wave2_checks_64k_prompt_size(self) -> None:
        """Gemini B3 / Opus #2: next_escalation_model skips supports_tools=False when tools active; Wave 2 avoids 64K overflow."""
        cat = presets.get_catalog()
        fp_tools = inspect_request_media_and_tokens(
            [{"role": "user", "content": "fix bug"}],
            tools=[{"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}}],
        )
        nxt = next_escalation_model(cat, "mistral5-nano", {"qwen4", "muse-glimmer", "mistral5"}, fp_tools, _full_cluster(), allow_extreme=True)
        self.assertIsNone(nxt, "Tool-calling escalation must skip supports_tools=False DeepSeek even with allow_extreme=True")

    def test_single_router_honors_unified_select_route_across_busy_and_offload_states(self) -> None:
        """Opus 24/48 / Gemini A8 / Astra #3: router.resolve_session_route must consume unified_dec directly
        (never picking Nano while Glimmer has active slots!)."""
        cl_busy_glimmer = _full_cluster(r4_model="muse-glimmer-1.5", r4_slots_tot=8, r4_slots_act=4)
        r = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True},
            cl_busy_glimmer,
        )
        # Active 4090 Glimmer slots MUST NOT be evicted for Nano! unified_dec offloads frontier to mistral5-3080!
        self.assertEqual(r["unified_decision"]["model"], "mistral5-3080")
        self.assertEqual(r["orchestrator_model"], "mistral5-3080")
        self.assertIn(r["solve_preset"], ("gvs5h-offload-nano", "nano-3080-solo"))

    def test_wave2_skips_same_family_avoids_64k_overflow_and_preserves_stable_ids(self) -> None:
        """Gemini B3 / Astra #6: Wave 2 avoids 64K cascade-glimmer-22 for >56K prompts, skips already-tried Glimmer family,
        preserves original task IDs across wave retries, and accumulates calls/tokens."""
        with tempfile.TemporaryDirectory() as td:
            # 12 oversized tasks (>56K chars) with NO explicit id -> Wave 1 Qwen fails, Wave 2 must pick cascade-glimmer-8 (NOT 64K -22!)
            tasks = [
                {"task": f"Solve item {i} " + ("x" * 60000), "verify_cmd": "true", "workdir": td}
                for i in range(12)
            ]
            seen_presets: list[tuple[str, list[str]]] = []

            def fake_solve_task(**kw):
                tid = kw["task_id"]
                p = kw["preset"]
                # Pass first 4 in Wave 1 (so pass rate >= 15%, no systemic abort), fail remaining 8 -> wait, need >= 12 failed for -22 check!
                # Let's pass 3 out of 15 instead
                ok = (p != "cascade-fast-22") or (int(tid.split("_")[1]) <= 3)
                return {
                    "task_id": tid,
                    "passed": ok,
                    "primary_model": "qwen4-35b-a3b" if p == "cascade-fast-22" else "muse-glimmer-1.5",
                    "calls": 2,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "elapsed_s": 1.0,
                    "verify": {"ran": True, "passed": ok, "returncode": 0 if ok else 1, "output": "" if ok else f"AssertionError: unique_{tid}"},
                }

            tasks15 = [
                {"task": f"Solve item {i} " + ("x" * 60000), "verify_cmd": "true", "workdir": td}
                for i in range(15)
            ]
            with mock.patch.object(solver, "solve_task", side_effect=fake_solve_task):
                res = solver.solve_batch(
                    tasks=tasks15,
                    preset="cascade-fast-22",
                    default_workdir=td,
                    cluster_override=_full_cluster(),
                    wave_escalate=True,
                )
            self.assertEqual(res["passed"], 15)
            self.assertTrue(res["wave_history"])
            # 12 failed items > 56K chars MUST pick cascade-glimmer-8 (512K), NOT 64K cascade-glimmer-22!
            self.assertEqual(res["wave_history"][0]["preset"], "cascade-glimmer-8")
            # Merged Wave 1 + Wave 2 stats for escalated item task_4 (2+2=4 calls, 50+50=100 completion_tokens)!
            by_id = {r["task_id"]: r for r in res["results"]}
            self.assertEqual(set(by_id.keys()), {f"task_{i}" for i in range(1, 16)})
            self.assertEqual(by_id["task_4"]["calls"], 4)
            self.assertEqual(by_id["task_4"]["completion_tokens"], 100)

    def test_confirmed_repro_persists_across_escalation_and_blocks_identical_bad_candidate(self) -> None:
        """Astra #1: A proven reproducer from attempt 1 is replayed against attempt 2's escalation candidate,
        so escalating cannot accept the same broken abs(x) implementation."""
        with tempfile.TemporaryDirectory() as td:
            p1 = {
                "engine": "multiagent",
                "model": "muse-glimmer-1.5",
                "fallback_preset": "nano-solo",
                "mgr_effort": "low",
                "wrk_effort": "low",
                "multi_max_iters": 1,
                "manager_decides_done": True,
                "auditor_model": "mistral5-3080",
                "auditor_effort": "high",
                "auditor_max_tokens": 8192,
                "auditor_total_tokens": 8192,
                "auditor_max_rounds": 2,
                "max_tokens": 8192,
                "gate_model": None,
                "use_json_mgr": False,
            }
            p2 = {
                "engine": "single_retry",
                "model": "mistral5-nano",
                "wrk_effort": "low",
                "max_tokens": 8192,
                "gate_model": None,
            }

            def fake_get_preset(name):
                if name == "ut-glim":
                    return "ut-glim", p1
                return "nano-solo", p2

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f\n### TASKS\n- [todo] f"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- f"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ncontinue\n### NEXT\nWrite f.py\n### TASKS\n- [todo] f"
                # BOTH Glimmer AND escalated Nano return the SAME broken abs(x) that passes smoke f(5)==5!
                return "### FILE: f.py\n```python\ndef f(x): return abs(x)\n```\n### STATUS\nsolved"

            def fake_auditor(ws, **kw):
                return {
                    "answer": "Negative bug",
                    "notes": "Negative bug",
                    "files": {"_auditor_repro.py": "import f\nassert f.f(-3) == -3\n"},
                    "cancelled": False,
                }

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "get_preset", side_effect=fake_get_preset), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_auditor), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                # Multi-iters=2 so auditor runs on Round 1; Round 2 + finalize + nano-solo all emit broken abs(x)
                p1["multi_max_iters"] = 2
                res = solver.solve_task(
                    task="Implement identity f(x)",
                    workdir=td,
                    preset="ut-glim",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_repro_persist",
                )
            self.assertFalse(res["passed"], "Escalation must NOT accept identical broken candidate failing confirmed repro!")

    def test_frontier_auto_defaults_to_nano_solo_and_swarm_hard_effort_never_none(self) -> None:
        """Opus #9 & non-blocking: Frontier auto defaults to nano-solo (board opt-in / verify-fail fallback),
        and hard_coding effort on every swarm/micro profile never resolves to 'none'."""
        cat = presets.get_catalog()
        cl = _full_cluster()
        # Even when PS5 guesses board_mode=peer_board + needs_manager=True without explicit user request,
        # frontier auto defaults to nano-solo (with escalate_board_preset=gvs5h-nano-swarm32k).
        r = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "board_mode": "peer_board"},
            cl,
            has_verify_cmd=True,
        )
        self.assertEqual(r["solve_preset"], "nano-solo")
        self.assertFalse(r["board_policy"]["board_enabled"])
        self.assertEqual(r["board_policy"]["escalate_board_preset"], "gvs5h-nano-swarm32k")

        # Explicit user board opt-in still activates gvs5h-nano-swarm32k
        r_exp = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "board_explicit": "peer_board"},
            cl,
            has_verify_cmd=True,
        )
        self.assertEqual(r_exp["solve_preset"], "gvs5h-nano-swarm32k")
        self.assertTrue(r_exp["board_policy"]["board_enabled"])

        # Every swarm/micro profile in catalog must resolve hard_coding effort to high/xhigh/max, NEVER 'none'!
        from gvs5h_local.routing_core import _pick_effort
        for mid in (
            "qwen4-35b-a3b-swarm",
            "qwen4-35b-a3b-swarm-32k",
            "qwen4-35b-a3b-micro",
            "muse-glimmer-1.5-swarm",
            "qwen4-3080-swarm",
            "qwen4-3080-micro",
        ):
            eff_hard = _pick_effort(cat, mid, hard_coding=True)
            eff_def = _pick_effort(cat, mid, hard_coding=False)
            self.assertNotIn(eff_hard, ("", "none", "off"), f"{mid} hard effort resolved to {eff_hard!r}")
            self.assertNotIn(eff_def, ("", "none", "off"), f"{mid} default effort resolved to {eff_def!r}")

    def test_r4_static_undefined_names_and_auto_escalation_with_tools_on(self) -> None:
        """Opus B1 / Gemini #1: Zero undefined names in solver/router/worker/acp modules, and auto escalation works with tools ON."""
        import ast
        import builtins
        repo_pkg = Path(__file__).resolve().parents[1] / "gvs5h_local"
        # Specifically verify PYTHON_WORKER_TOOL_SPECS is imported in solver.py and scan for undefined names across package!
        self.assertTrue(hasattr(solver, "PYTHON_WORKER_TOOL_SPECS"))
        bi = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__"}
        undef_errs: list[str] = []
        for pyf in sorted(repo_pkg.glob("*.py")):
            tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
            defined = set(bi)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                    if hasattr(node, "args"):
                        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                            defined.add(a.arg)
                        if node.args.vararg:
                            defined.add(node.args.vararg.arg)
                        if node.args.kwarg:
                            defined.add(node.args.kwarg.arg)
                elif isinstance(node, ast.Lambda):
                    for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                        defined.add(a.arg)
                    if node.args.vararg:
                        defined.add(node.args.vararg.arg)
                    if node.args.kwarg:
                        defined.add(node.args.kwarg.arg)
                elif isinstance(node, ast.Import):
                    for al in node.names:
                        defined.add((al.asname or al.name).split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for al in node.names:
                        if al.name != "*":
                            defined.add(al.asname or al.name)
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    defined.add(node.name)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    defined.add(node.id)
                elif isinstance(node, (ast.Global, ast.Nonlocal)):
                    defined.update(node.names)
            def _visit(n: ast.AST, in_ann: bool = False) -> None:
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and not in_ann:
                    if n.id not in defined:
                        undef_errs.append(f"{pyf.name}:{n.lineno}:{n.id}")
                for field, val in ast.iter_fields(n):
                    nxt_ann = in_ann or field in ("annotation", "returns")
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, ast.AST):
                                _visit(item, nxt_ann)
                    elif isinstance(val, ast.AST):
                        _visit(val, nxt_ann)
            _visit(tree)
        self.assertEqual(undef_errs, [], f"Undefined names found: {undef_errs}")

        # Auto escalation with _worker_tools_enabled=True MUST NOT crash with NameError!
        with tempfile.TemporaryDirectory() as td:
            seen_models: list[str] = []

            def fake_tool_attempt(ws, **kw):
                m = kw["model"]
                seen_models.append(m)
                if m == "mistral5-nano":
                    return {
                        "files": {"f.py": "VAL = 42\n"},
                        "answer": "fixed",
                        "notes": "fixed",
                        "status": "solved",
                        "cancelled": False,
                        "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
                    }
                return {
                    "files": {"f.py": "VAL = 0\n"},
                    "answer": "wrong",
                    "notes": "wrong",
                    "status": "progress",
                    "cancelled": False,
                    "verify": {"ran": True, "passed": False, "returncode": 1, "output": "AssertionError"},
                }

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "_worker_tools_enabled", return_value=True), \
                 mock.patch.object(solver, "_worker_tool_mode", return_value="python"), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_tool_attempt), \
                 mock.patch.object(router, "classify_work_ps5", return_value={"work_type": "single_code", "needs_apex": False, "needs_manager": False}):
                res = solver.solve_task(
                    task="Write VAL = 42 in f.py",
                    workdir=td,
                    preset="auto",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.VAL == 42"',
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_r4_auto_tools_esc",
                )
            self.assertTrue(res["passed"])
            self.assertIn("mistral5-nano", seen_models)

    def test_r4_clause_negation_and_deepseek_prose_mentions(self) -> None:
        """Opus B2: Ordinary prose mentions and clause-wide negations never select DeepSeek or Mistral; 'use the X model' works."""
        cat = presets.get_catalog()
        for no_match in (
            "Add a retry when we call DeepSeek",
            "Fix the integration with DeepSeek in our API client",
            "don't try deepseek",
            "We can't use deepseek anymore",
            "I won't use mistral 5 again",
            "never ask deepseek for this",
        ):
            m, kw = detect_explicit_model_request(no_match, cat)
            self.assertIsNone(m, f"Unexpected match {m!r} (kw={kw!r}) for {no_match!r}")

        m_nano, _ = detect_explicit_model_request("Use the mistral5-nano model for this", cat)
        self.assertEqual(m_nano, "mistral5-nano")
        m_ds, _ = detect_explicit_model_request("Please run on deepseek-v4.1-flash for this proof", cat)
        self.assertEqual(m_ds, "deepseek-v4.1-flash")

    def test_r4_failure_and_repro_classification_precision(self) -> None:
        """Opus B5 / Astra #1: Strict assertion evidence for new repros; candidate runtime errors caught on confirmed regressions; stdout text never causes false INFRA_FATAL/CONTEXT_EXCEEDED."""
        # Standalone ValueError or TypeError with invented kwarg is NOT a proven assertion bug
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "Traceback (most recent call last):\n  File 'r.py', line 1\nValueError: day is out of range for month"}),
            "INVALID_TEST",
        )
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "Traceback (most recent call last):\nTypeError: f() got an unexpected keyword argument 'strict'"}),
            "INVALID_TEST",
        )
        # Real AssertionError IS proven
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "Traceback (most recent call last):\nAssertionError: expected -3"}),
            "PROVEN_ASSERTION_BUG",
        )
        # Already-confirmed regression test hitting a candidate NameError IS a real regression!
        self.assertEqual(
            classify_repro_outcome(
                {"ran": True, "passed": False, "returncode": 1, "output": 'Traceback (most recent call last):\n  File "f.py", line 2, in f\nNameError: name "oops" is not defined'},
                is_existing_regression=True,
                repro_filename="_auditor_repro.py",
            ),
            "PROVEN_ASSERTION_BUG",
        )
        # Candidate stdout mentioning "command not found" or "context length" or FileNotFoundError stays GENUINE_ASSERTION!
        for out_txt in (
            "Traceback (most recent call last):\nFileNotFoundError: missing.txt",
            "print('command not found')\nTraceback (most recent call last):\nAssertionError",
            "AssertionError: context length mismatch",
        ):
            self.assertEqual(
                classify_failure_kind({"ran": True, "passed": False, "returncode": 1, "output": out_txt}),
                "GENUINE_ASSERTION",
            )

    def test_r4_workspace_isolation_501_files_undeclared_helper_and_keep_failed(self) -> None:
        """Astra #2 / Gemini non-blocking: 501-file workspace never mutated during verify, undeclared helper rejected, keep_failed respects concurrent edit."""
        with tempfile.TemporaryDirectory() as td:
            p_td = Path(td)
            for i in range(505):
                (p_td / f"pad_{i}.txt").write_text("x", encoding="utf-8")
            target = p_td / "mod.py"
            target.write_text("V = 0\n", encoding="utf-8")
            # Failed verification on 505-file workspace MUST NOT touch mod.py!
            ver = solver._evaluate_candidate(
                td,
                {"mod.py": "V = 1\n"},
                f'{sys.executable} -c "import mod; assert mod.V == 2"',
                timeout_s=15,
                expected_files=["mod.py"],
            )
            self.assertFalse(ver["passed"])
            self.assertEqual(target.read_text(encoding="utf-8"), "V = 0\n")

            # Undeclared helper.py imported by mod.py MUST fail verification because only mod.py is publishable!
            ver_helper = solver._evaluate_candidate(
                td,
                {"mod.py": "import helper\nV = helper.VAL\n", "helper.py": "VAL = 2\n"},
                f'{sys.executable} -c "import mod; assert mod.V == 2"',
                timeout_s=15,
                expected_files=["mod.py"],
            )
            self.assertFalse(ver_helper["passed"])

            # Binary fixture in sandbox must be isolated from subprocess mutation!
            bin_fix = p_td / "fixture.bin"
            bin_fix.write_bytes(b"\x00\x01\x02ORIGINAL\xff")
            sbx = worker_agent.WorkerSandbox(td, output_files=["mod.py"], tag="ut_bin")
            try:
                (sbx.root / "fixture.bin").write_bytes(b"\x00MUTATED")
                self.assertEqual(bin_fix.read_bytes(), b"\x00\x01\x02ORIGINAL\xff")
            finally:
                sbx.cleanup()

        # keep_failed (apply_on_pass_only=False) must ALSO honor concurrent-edit SHA-256 guard and return files_written=[]!
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "b.py"
            fp.write_text("V = 0\n", encoding="utf-8")

            def fake_chat(model, messages, **kwargs):
                # External concurrent edit during solve!
                fp.write_text("USER_CONCURRENT_EDIT\n", encoding="utf-8")
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 10, "prompt_tokens": 20, "finish_reason": "stop"})
                return "### FILE: b.py\n```python\nV = 99\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Update b.py",
                    workdir=td,
                    preset="3080-only",
                    output_files=["b.py"],
                    verify_cmd=None,
                    apply_on_pass_only=False,
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    task_id="ut_r4_keep_failed_conflict",
                )
            self.assertEqual(fp.read_text(encoding="utf-8"), "USER_CONCURRENT_EDIT\n")
            self.assertTrue(res["concurrent_edit_conflict"])
            self.assertEqual(res["files_written"], [])

    def test_r4_batch_guard_acp_board_audit_topology_live_ctx_and_attribution(self) -> None:
        """Gemini #2/#4/#5/#6, Opus B3, Astra #3/#5/#6: Comprehensive Round 4 invariants."""
        cat = presets.get_catalog()
        cl = _full_cluster()

        # 1. Slim Basalt overlay with only video:true preserves text/image modalities!
        ov = cat.overlay_live_inventory(basalt_models=[{"id": "home", "basalt": {"video": True}}])
        self.assertTrue({"text", "image", "video"}.issubset(ov.modalities_of("qwen4-35b-a3b")))

        # 2. next_escalation_model skips mistral5-nano while Glimmer has 7 active slots on 4090!
        cl_glim_busy = _full_cluster(r4_model="muse-glimmer-1.5", r4_slots_tot=8, r4_slots_act=7)
        fp_plain = inspect_request_media_and_tokens([{"role": "user", "content": "hard bug"}])
        esc_m = next_escalation_model(cat, "qwen4-35b-a3b", {"qwen4"}, fp_plain, cl_glim_busy)
        self.assertNotEqual(esc_m, "mistral5-nano")

        # 3. router.py never defaults swarm tier to swarm-board-32k, and offloads batch when 4090 is busy!
        r_sw = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_apex": False, "needs_manager": False},
            _full_cluster(r4_model="qwen4-35b-a3b-batch"),
            has_verify_cmd=True,
            prompt_chars=4000,
        )
        self.assertNotEqual(r_sw["solve_preset"], "swarm-board-32k")
        r_busy_batch = router.resolve_session_route(
            "auto",
            {"work_type": "bulk_batch", "needs_apex": False, "needs_manager": False},
            _full_cluster(r4_model="deepseek-v4.1-flash", r4_slots_tot=1),
            task_count=12,
            prompt_chars=4000,
        )
        self.assertNotIn("cascade", r_busy_batch["batch_preset"])

        # 4. Gemini #4: ACP auto + explicit "Use the board." sets direct_solve=False and keeps gvs5h-nano-swarm32k!
        r_exp_b = router.resolve_session_route(
            "auto",
            {"work_type": "hard_reasoning", "needs_apex": True, "direct_solve": True, "board_explicit": "peer_board"},
            cl,
        )
        self.assertEqual(r_exp_b["solve_preset"], "gvs5h-nano-swarm32k")
        self.assertFalse(r_exp_b["direct_solve"])

        # 5. Gemini #5: pick_cross_family_auditor succeeds for mistral5-nano and gvs5h-nano-audit keeps all 4x 3080 swarm testers!
        aud_m = pick_cross_family_auditor(cat, "mistral5-nano", 4000, cl)
        self.assertEqual(aud_m, "qwen4-m5-pro")
        _, na_cfg = presets.get_preset("gvs5h-nano-audit")
        topo = plan_phase_topology(
            cat,
            lead_model="mistral5-nano",
            prompt_tokens=4000,
            cluster=cl,
            test_board_pool=list(na_cfg["test_board_pool"]),
            auditor_model=na_cfg["auditor_model"],
        )
        self.assertEqual(len(topo["test_board_pool"]), 4)
        self.assertEqual(topo["auditor_model"], "qwen4-m5-pro")

        # 6. Gemini #6: in_batch_worker=True MUST NOT run fallback_preset on verify failure!
        with tempfile.TemporaryDirectory() as td:
            calls_seen: list[str] = []

            def fake_chat(model, messages, **kwargs):
                calls_seen.append(model)
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 10, "prompt_tokens": 20, "finish_reason": "stop"})
                return "### FILE: a.py\n```python\nV = 0\n```\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res_bw = solver.solve_task(
                    task="Write V=1",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["a.py"],
                    verify_cmd=f'{sys.executable} -c "import a; assert a.V == 1"',
                    max_iters=1,
                    cluster_override=cl,
                    in_batch_worker=True,
                    task_id="ut_r4_batch_no_fb",
                )
            self.assertFalse(res_bw["passed"])
            self.assertIsNone(res_bw["escalated_chain"])

        # 7. Astra #5: live_ctx 16384 trims worker history strictly under 16384 tokens!
        big_msg = {"role": "user", "content": "word " * 25000}
        sys_m = {"role": "system", "content": "sys"}
        trimmed = worker_agent._trim_worker_history("qwen4-3080-swarm", sys_m, [big_msg], live_ctx=16384, max_tokens=2048)
        self.assertLessEqual(worker_agent.est_prompt_tokens([sys_m] + trimmed), 16384)

        # 8. Astra #6: Checkpoint validates output file SHA-256 content AND implicit IDs never collide with explicit task_2!
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.jsonl"
            out_f = Path(td) / "x.py"
            out_f.write_text("OK = True\n", encoding="utf-8")
            t_item = {"id": "task_2", "task": "Write OK=True", "output_files": ["x.py"], "verify_cmd": f'{sys.executable} -c "import x; assert x.OK"'}
            fp_item = solver._task_fingerprint(t_item, td)
            ckpt.write_text(json.dumps({
                "task_id": "task_2",
                "passed": True,
                "task_fingerprint": fp_item,
                "output_hashes": {"x.py": solver._file_sha256(out_f)},
            }) + "\n", encoding="utf-8")
            # Tamper with x.py on disk -> checkpoint MUST NOT resume as passed!
            out_f.write_text("OK = False\n", encoding="utf-8")
            ran_ids: list[str] = []

            def fake_solve(**kw):
                ran_ids.append(kw["task_id"])
                return {"task_id": kw["task_id"], "passed": True, "primary_model": "qwen4-3080", "elapsed_s": 0.05}

            with mock.patch.object(solver, "solve_task", side_effect=fake_solve):
                b_res = solver.solve_batch(
                    tasks=[t_item, {"task": "Second implicit item", "verify_cmd": "true"}],
                    preset="3080-only",
                    default_workdir=td,
                    checkpoint_file=str(ckpt),
                    cluster_override=cl,
                )
            self.assertEqual(b_res["resumed_from_checkpoint"], 0)
            self.assertEqual(len(b_res["results"]), 2)
            self.assertEqual(len({r["task_id"] for r in b_res["results"]}), 2)

    def test_r4_board_peer_handoff_cumulative_audit_budget_and_winner_attribution(self) -> None:
        """Opus B3/B4, Gemini #2, Astra #1/#5/#6:
        1. Unanimous >=2 assertion-proven swarm_board peer rejection populates peer_cross_test & blocks identical escalation.
        2. Missing-CSV peer scripts (FileNotFoundError) are marked invalid and never reject a correct candidate.
        3. Cumulative total_token_budget stops multi-round auditor once exhausted.
        4. Winning Nano candidate attribution is NOT overwritten by an ALL_CLEAR Qwen auditor call.
        """
        # 1. swarm_board peer_cross_test -> solve_required_repros handoff blocks identical broken abs(x) on escalation!
        with tempfile.TemporaryDirectory() as td:
            board_called = {"n": 0}

            def fake_board(*a, **kw):
                board_called["n"] += 1
                return (
                    False,
                    {"f.py": "def f(x): return abs(x)\n"},
                    "failed peers",
                    {"ran": True, "passed": False, "returncode": 1, "output": "AssertionError"},
                    {
                        "peer_cross_test": {
                            "confirmed_repro_scripts": {"_board_peer_t1.py": "import f\nassert f.f(-3) == -3\n"},
                        }
                    },
                )

            def fake_chat(model, messages, **kwargs):
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 10, "prompt_tokens": 20, "finish_reason": "stop"})
                # Escalated model returns the EXACT same broken abs(x) that passes smoke f(5)==5!
                return "### FILE: f.py\n```python\ndef f(x): return abs(x)\n```\n### STATUS\nsolved"

            cl_sw = _full_cluster(r4_model="qwen4-35b-a3b-swarm-32k")
            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "_run_swarm_board", side_effect=fake_board), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(router, "classify_work_ps5", return_value={"work_type": "single_code", "needs_apex": False, "needs_manager": False, "board_explicit": "peer_board"}):
                res = solver.solve_task(
                    task="Implement identity f(x)",
                    workdir=td,
                    preset="auto",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    max_iters=1,
                    cluster_override=cl_sw,
                    task_id="ut_r4_board_repro_handoff",
                )
            self.assertEqual(board_called["n"], 1)
            self.assertFalse(res["passed"])

        # 2. 4 peer tests opening a nonexistent CSV are marked invalid and never reject a correct candidate!
        with tempfile.TemporaryDirectory() as td:
            from gvs5h_local.board import SwarmBoard
            b = SwarmBoard(task_id="ut_csv", seats=["a1", "a2", "a3", "a4"], journal_path=Path(td) / "board_journal.jsonl")
            try:
                for idx in range(1, 5):
                    b.share_file(f"a{idx}", f"csv_test_{idx}.py", "import f\nopen('does_not_exist.csv').read()\nassert f.f(1) == 1\n")
                passing = [{"seat": "a1", "branch": 1, "model": "qwen4-35b-a3b", "files": {"f.py": "def f(x): return x\n"}}]
                xt = solver._evaluate_peer_cross_tests(td, b, passing, ["f.py"])
                self.assertEqual(xt["valid_scripts"], 0)
                self.assertEqual(passing[0]["peer_cross"]["total"], 0)
            finally:
                b.close("finished")

        # 3. Cumulative total_token_budget caps multi-round run_tool_worker strictly!
        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_bud")
            max_toks_seen: list[int] = []

            def fake_stream(model, msgs, **kw):
                max_toks_seen.append(int(kw.get("max_tokens") or 0))
                return {
                    "content": "inspecting",
                    "reasoning": "",
                    "tool_calls": [{"id": f"tc_{len(max_toks_seen)}", "type": "function", "function": {"name": "run_python", "arguments": '{"code":"print(1)"}'}}],
                    "finish_reason": "tool_calls",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20000},
                    "elapsed_s": 1.0,
                    "ttft_s": 0.1,
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream):
                    wres = worker_agent.run_tool_worker(
                        sbx=sbx,
                        model="qwen4-m5-pro",
                        system_prompt="audit",
                        user_prompt="check",
                        tool_mode="python",
                        max_tokens=32768,
                        max_rounds=5,
                        total_token_budget=32768,
                    )
                self.assertEqual(len(max_toks_seen), 2)
                self.assertEqual(max_toks_seen[0], 32768)
                self.assertEqual(max_toks_seen[1], 12768)
                self.assertEqual(wres["finish_reason"], "budget_exhausted")
            finally:
                sbx.cleanup()

        # 4. Winning Nano implementation + ALL_CLEAR Qwen audit attributes served_model & decode_tps to Nano, NOT Qwen!
        with tempfile.TemporaryDirectory() as td:
            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({
                        "completion_tokens": 20,
                        "prompt_tokens": 50,
                        "finish_reason": "stop",
                        "served_model": "mistral5-nano",
                        "decode_tps": 150.0,
                    })
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nWrite ok\n### TASKS\n- [todo] ok"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nn\n### NEXT\n- ok"
                if "primary manager" in sys_txt.lower():
                    return "### STATUS\ndone\n### NEXT\nDone\n### TASKS\n- [done] ok"
                return "### FILE: ok.py\n```python\nVAL = 1\n```\n### STATUS\nsolved"

            def fake_auditor(ws, **kw):
                ws.record_call({
                    "role": "adversarial_auditor",
                    "model": "qwen4-m5-pro",
                    "served_model": "qwen4-m5-pro",
                    "decode_tps": 40.0,
                    "completion_tokens": 30,
                    "prompt_tokens": 50,
                })
                return {"answer": "VERDICT: ALL_CLEAR", "notes": "VERDICT: ALL_CLEAR", "files": {}, "cancelled": False}

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=fake_auditor), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res_a = solver.solve_task(
                    task="Write VAL = 1",
                    workdir=td,
                    preset="gvs5h-nano-audit",
                    output_files=["ok.py"],
                    verify_cmd=f'{sys.executable} -c "import ok; assert ok.VAL == 1"',
                    max_iters=2,
                    cluster_override=_full_cluster(),
                    task_id="ut_r4_winner_attr",
                )
            self.assertTrue(res_a["passed"])
            self.assertEqual(res_a["served_model"], "mistral5-nano")
            self.assertEqual(res_a["decode_tps"], 150.0)

    def test_r5_all_council_r4_regressions(self) -> None:
        """Round 5 regression suite covering all Gemini Neon, Opus 5.6, and Astra 6.3 Round 4 findings."""
        cat = presets.get_catalog()

        # 1. Opus N4 + Astra #3: Instruction-anchored directives & clause-wide negations
        for no_match in (
            "Refactor the client to use DeepSeek instead of OpenAI",
            "Our backend services use deepseek, fix the timeout",
            "Add a settings button to switch to DeepSeek",
            "Why do we use DeepSeek for summarization?",
            "Explain how to use DeepSeek in Python",
            "We use DeepSeek for classification. Fix our API client.",
            "Please check whether we use DeepSeek in the client",
            "My game doesn't run on the 3080",
        ):
            m, kw = detect_explicit_model_request(no_match, cat)
            self.assertIsNone(m, f"Unexpected match {m!r} ({kw!r}) for {no_match!r}")
        self.assertEqual(detect_explicit_model_request("Use DeepSeek.", cat)[0], "deepseek-v4.1-flash")
        self.assertEqual(detect_explicit_model_request("Use DeepSeek for the next task", cat)[0], "deepseek-v4.1-flash")
        self.assertEqual(detect_explicit_model_request("Don't use nano, use glimmer", cat)[0], "muse-glimmer-1.5")
        cls_no_aud = router.classify_work_ps5("Don't run a white-box audit", decision_fn=lambda *a, **kw: {})
        self.assertFalse(cls_no_aud["wants_audit"])

        # 2. Opus N3: Auto mode never enables swarm-board-32k from PS5 peer_board guess (requires board_explicit)
        bp_guess = router.resolve_board_policy(
            "auto",
            {"work_type": "single_code", "board_mode": "peer_board", "board_explicit": None},
            _full_cluster(r4_model="qwen4-35b-a3b-swarm-32k"),
            chosen_tier="swarm",
            has_verify_cmd=True,
        )
        self.assertFalse(bp_guess["board_enabled"])

        # 3. Opus N6 + Astra #3: Idle Nano warm on 4090 does NOT offload 24-task batch; busy DeepSeek offloads 70K batch off 4090!
        cl_idle_nano = _full_cluster(r4_model="mistral5-nano", r4_slots_tot=1, r4_slots_act=0)
        p_idle, _ = router.resolve_batch_preset("auto", tasks=[{"task": "x" * 1000, "verify_cmd": "true"}] * 24, cluster=cl_idle_nano)
        self.assertNotIn("offload", p_idle)
        cl_busy_ds = _full_cluster(r4_model="deepseek-v4.1-flash", r4_slots_tot=1, r4_slots_act=1)
        p_busy70, _ = router.resolve_batch_preset("auto", tasks=[{"task": "x" * 70000, "verify_cmd": "true"}] * 12, cluster=cl_busy_ds)
        self.assertEqual(p_busy70, "offload-batch-64k")

        # 4. Opus N2: .venv, node_modules, and in-tree symlinks work in isolated snapshots & sandboxes without host mutation!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "lib").mkdir()
            (root / "lib" / "mod.py").write_text("VAL = 7\n", encoding="utf-8")
            os.symlink("lib/mod.py", str(root / "alias_mod.py"))
            venv_bin = root / ".venv" / "bin"
            venv_bin.mkdir(parents=True)
            os.symlink(sys.executable, str(venv_bin / "python"))
            nm = root / "node_modules" / "pkg"
            nm.mkdir(parents=True)
            (nm / "index.js").write_text("module.exports = 42;\n", encoding="utf-8")
            rv = solver._evaluate_candidate(
                td,
                {"f.py": "import alias_mod\nassert alias_mod.VAL == 7\n"},
                ".venv/bin/python f.py && test -f node_modules/pkg/index.js",
                30,
                ["f.py"],
            )
            self.assertTrue(rv["passed"], rv)
            sbx = worker_agent.WorkerSandbox(td, output_files=["f.py"], tag="ut_r5_env")
            try:
                self.assertTrue((sbx.root / ".venv" / "bin" / "python").exists())
                self.assertTrue((sbx.root / "node_modules" / "pkg" / "index.js").is_file())
                self.assertTrue((sbx.root / "alias_mod.py").is_symlink())
                self.assertTrue(os.path.realpath(str(sbx.root / "alias_mod.py")).startswith(os.path.realpath(str(sbx.root))))
            finally:
                sbx.cleanup()

        # 5. Astra #2: Untouched >4MB CSV is NOT collected as modified; user deletion during failed verify is NOT restored!
        with tempfile.TemporaryDirectory() as td:
            big_csv = Path(td) / "archive.csv"
            big_csv.write_bytes(b"a,b,c\n" * 750000)  # ~4.5 MB
            sbx = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_r5_csv")
            try:
                self.assertEqual(sbx.collect_modified_files(), {})
            finally:
                sbx.cleanup()
            p_del = Path(td) / "gone.py"
            p_del.write_text("V = 0\n", encoding="utf-8")
            orig_d = {"gone.py": solver._file_sha256(p_del)}
            p_del.unlink()
            solver._restore_originals(td, {"gone.py": "V = 0\n"}, originals_digest=orig_d)
            self.assertFalse(p_del.exists())

        # 6. Astra #5 + Gemini #5: live_ctx wired through _execute_tool_worker_attempt & budget stops before exceeding cap!
        with tempfile.TemporaryDirectory() as td:
            cl16 = _full_cluster(r3_model="qwen4-3080-swarm", r3_prof="swarm")
            cl16["rtx3080"].update(n_ctx=16384, slots_total=4)
            seen_est: list[tuple[int, int]] = []

            def fake_stream_ctx(model, messages, **kw):
                est_p = gateway.est_prompt_tokens(messages, tools=kw.get("tools"))
                seen_est.append((est_p, int(kw.get("max_tokens") or 0)))
                return {"content": "### FILE: f.py\n```python\nV = 1\n```\n### STATUS\nsolved", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "usage": {"prompt_tokens": est_p, "completion_tokens": 20}, "elapsed_s": 0.1, "ttft_s": 0.05}

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream_ctx):
                solver.solve_task(
                    task="word " * 25000,
                    workdir=td,
                    preset="nano-3080-solo",
                    slot_model_override="qwen4-3080-swarm",
                    max_iters=1,
                    output_files=["f.py"],
                    in_batch_worker=True,
                    cluster_override=cl16,
                    task_id="ut_r5_live_ctx",
                )
            self.assertTrue(seen_est)
            self.assertLessEqual(seen_est[0][0] + seen_est[0][1], 16384)

            sbx_b = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_r5_bud")
            try:
                b_calls = []
                def _b_stream(model, msgs, **kw):
                    b_calls.append(kw["max_tokens"])
                    return {"content": "x", "reasoning": "", "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "run_python", "arguments": '{"code":"print(1)"}'}}], "finish_reason": "tool_calls", "usage": {"prompt_tokens": 100, "completion_tokens": 32700}, "elapsed_s": 0.1, "ttft_s": 0.05}
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=_b_stream):
                    wb = worker_agent.run_tool_worker(sbx=sbx_b, model="qwen4-m5-pro", system_prompt="a", user_prompt="b", tool_mode="python", max_tokens=32768, max_rounds=4, total_token_budget=32768)
                self.assertEqual(len(b_calls), 1)
                self.assertEqual(wb["completion_tokens"], 32700)
                self.assertEqual(wb["finish_reason"], "budget_exhausted")
            finally:
                sbx_b.cleanup()

        # 7. Astra #4 / Gemini #4: 3080 pinned LeaseKeeper 409 returns structured lease_conflict without uncaught crash, and lease_lost blocks publication!
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(gateway, "acquire_gateway_lease", side_effect=lambda node, prof, **kw: (_ for _ in ()).throw(gateway.GatewayLeaseConflictError("409 3080")) if node == "rtx3080" else "ok-4090"), \
                 mock.patch.object(gateway, "release_gateway_lease"), \
                 mock.patch.object(solver, "_run_multiagent") as m_ma:
                r3080 = solver.solve_task(task="Write V=2", workdir=td, preset="gvs5h-overnight", output_files=["f.py"], verify_cmd="true", cluster_override=_full_cluster(), max_iters=1)
            self.assertFalse(r3080["passed"])
            self.assertTrue(r3080["lease_conflict"])
            self.assertEqual(m_ma.call_count, 0)

        # 8. Astra #6: Hashless legacy checkpoint is NOT blindly resumed; team/a and team_a remain distinct!
        with tempfile.TemporaryDirectory() as td:
            item = {"id": "task_1", "task": "Set OK=True", "output_files": ["x.py"], "verify_cmd": f'{sys.executable} -c "import x; assert x.OK"'}
            (Path(td) / "x.py").write_text("OK = False\n", encoding="utf-8")
            ck = Path(td) / "ckpt.jsonl"
            ck.write_text(json.dumps({"task_id": "task_1", "passed": True, "task_fingerprint": solver._task_fingerprint(item, td)}) + "\n", encoding="utf-8")
            with mock.patch.object(solver, "solve_task", return_value={"task_id": "task_1", "passed": False, "primary_model": "qwen4-3080", "elapsed_s": 0.1}) as m_st:
                out = solver.solve_batch(tasks=[item], preset="3080-only", default_workdir=td, cluster_override=_full_cluster(), checkpoint_file=str(ck))
            self.assertEqual(out["resumed_from_checkpoint"], 0)
            self.assertEqual(m_st.call_count, 1)

        # 9. Opus N5 + Astra #3: ACP strips tools for supports_tools=false DeepSeek and preserves video modality against sticky apex!
        from gvs5h_local import acp_bridge as acp
        r_vid_sticky = router.resolve_session_route(
            "auto",
            {"work_type": "single_code"},
            _full_cluster(),
            sticky_4090_tier="apex",
            needs_video=True,
        )
        self.assertIn("video", cat.modalities_of(r_vid_sticky["orchestrator_model"]))
        self.assertFalse(r_vid_sticky["direct_solve"])
        # AssertionError containing "killed" or "FileNotFoundError:" still classifies as PROVEN_ASSERTION_BUG!
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "Traceback (most recent call last):\nAssertionError: expected FileNotFoundError: missing or killed"}),
            "PROVEN_ASSERTION_BUG",
        )
        # OOM / VERIFY KILLED classifies as INFRA_FAILURE (Opus non-blocking)!
        self.assertEqual(
            classify_repro_outcome({"ran": True, "passed": False, "returncode": 1, "output": "VERIFY KILLED (oom)"}),
            "INFRA_FAILURE",
        )

    def test_r6_all_round5_council_blockers(self) -> None:
        """Round 6 regression suite covering every Gemini Neon, Opus 5.6, and Astra 6.3 Round 5 finding."""
        cat = presets.get_catalog()

        # 1. Opus B1 + Astra #2: Editable .venv, cd $WORKDIR, and absolute node_modules symlinks isolate candidate & block host mutation!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src" / "mypkg").mkdir(parents=True)
            (root / "src" / "mypkg" / "__init__.py").write_text("def ok(): return True\n", encoding="utf-8")
            (root / "test_ok.py").write_text("import mypkg\nassert mypkg.ok()\n", encoding="utf-8")
            # Editable .pth pointing to host root/src
            sp = root / ".venv" / "lib" / "python3.12" / "site-packages"
            sp.mkdir(parents=True)
            (sp / "mypkg.pth").write_text(str(root / "src") + "\n", encoding="utf-8")
            vbin = root / ".venv" / "bin"
            vbin.mkdir(parents=True)
            os.symlink(sys.executable, str(vbin / "python"))
            # Absolute symlink inside node_modules pointing into host root
            (root / "packages" / "p1").mkdir(parents=True)
            (root / "packages" / "p1" / "data.txt").write_text("HOST_ORIGINAL\n", encoding="utf-8")
            (root / "node_modules").mkdir()
            os.symlink(str(root / "packages" / "p1"), str(root / "node_modules" / "p1"))
            # Broken candidate MUST FAIL both editable .venv AND cd $WORKDIR!
            broken = {"src/mypkg/__init__.py": "def ok(): raise RuntimeError('broken')\n"}
            rv1 = solver._evaluate_candidate(td, broken, ".venv/bin/python test_ok.py", 30, ["src/mypkg/__init__.py"])
            self.assertFalse(rv1["passed"], f"Broken editable candidate falsely passed: {rv1}")
            rv2 = solver._evaluate_candidate(td, broken, f"cd {td} && {sys.executable} test_ok.py", 30, ["src/mypkg/__init__.py"])
            self.assertFalse(rv2["passed"], f"Broken cd $WORKDIR candidate falsely passed: {rv2}")
            # Verifier writing through node_modules/p1 MUST NOT mutate host file!
            solver._evaluate_candidate(td, broken, "echo MUTATED > node_modules/p1/data.txt && false", 30, ["src/mypkg/__init__.py"])
            self.assertEqual((root / "packages" / "p1" / "data.txt").read_text(encoding="utf-8"), "HOST_ORIGINAL\n")

        # 2. Gemini #1: Untouched external file symlink in workspace is NOT collected & does not crash solve_task!
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext_td:
            ext_f = Path(ext_td) / "shared_const.txt"
            ext_f.write_text("SHARED=1\n", encoding="utf-8")
            os.symlink(str(ext_f), str(Path(td) / "shared_const.txt"))
            sbx = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_r6_extsym")
            try:
                self.assertEqual(sbx.collect_modified_files(), {})
            finally:
                sbx.cleanup()

        # 3. Gemini #4 + Astra #2: Tools-off home-race with output_files=[] isolates verify_cmd from host workdir!
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "0", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "gateway_chat", return_value="### ANSWER\nok\n### STATUS\nsolved"):
                r_iso = solver.solve_task(
                    task="check",
                    workdir=td,
                    preset="home-race",
                    output_files=[],
                    verify_cmd="echo LEAK > leaked.txt && false",
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    in_batch_worker=True,
                )
            self.assertFalse(r_iso["passed"])
            self.assertFalse((Path(td) / "leaked.txt").exists())

        # 4. Gemini #2 + #3 + Astra #3: 4090-offline >56K & outlier batches use offload-batch-64k/32k (never daily-batch); Wave 3 skips protected/leased 4090!
        cl_off = _full_cluster(r4_avail=False)
        p_off70, _ = router.resolve_batch_preset("auto", tasks=[{"task": "x" * 70000, "verify_cmd": "true"}] * 12, cluster=cl_off)
        self.assertEqual(p_off70, "offload-batch-64k")
        p_outlier, _ = router.resolve_batch_preset("auto", tasks=[{"task": "x" * 5000, "verify_cmd": "true"}] * 19 + [{"task": "x" * 70000, "verify_cmd": "true"}], cluster=cl_off)
        self.assertEqual(p_outlier, "offload-batch-32k")
        self.assertTrue(solver._is_4090_busy_or_protected(_full_cluster(r4_model="deepseek-v4.1-flash", r4_slots_tot=1, r4_slots_act=1), cat, target_family="mistral"))
        cl_leased = _full_cluster(r4_model="qwen4-35b-a3b")
        cl_leased["rtx4090"]["leased"] = True
        self.assertTrue(solver._is_4090_busy_or_protected(cl_leased, cat, target_family="glimmer"))

        # 5. Astra #3 + Opus non-blocking: "No white-box audit", "No peer board", "Use DeepSeek API" rejected; "I'd like to use DeepSeek for this" accepted!
        self.assertFalse(router.classify_work_ps5("No white-box audit, just fix the typo", decision_fn=lambda *a, **kw: {})["wants_audit"])
        self.assertIsNone(router.classify_work_ps5("No peer board", decision_fn=lambda *a, **kw: {})["board_explicit"])
        self.assertIsNone(detect_explicit_model_request("Use DeepSeek API for embeddings in our service", cat)[0])
        self.assertEqual(detect_explicit_model_request("I'd like to use DeepSeek for this", cat)[0], "deepseek-v4.1-flash")

        # 6. Opus B2: LeaseKeeper tolerates a single transient heartbeat timeout without losing lease, and waits cleanly on brief 409!
        calls_hb = {"n": 0}
        def fake_acq(node, prof, **kw):
            calls_hb["n"] += 1
            if calls_hb["n"] == 1:
                raise gateway.GatewayLeaseConflictError("brief 409")
            return "lease-ok"
        with mock.patch.object(gateway, "acquire_gateway_lease", side_effect=fake_acq), \
             mock.patch.object(gateway, "release_gateway_lease"):
            lk = gateway.LeaseKeeper("rtx4090", "mistral5-nano", run_id="r6-wait", ttl_s=60.0, renew_every_s=30.0)
            lid = lk.start(max_wait_s=2.0, retry_delay_s=0.05)
            self.assertEqual(lid, "lease-ok")
            lk.stop()

        # 7. Opus B3 + Astra #3: ACP gvs5h-overnight uses tool-capable non-4090 orchestrator (can invoke gvs5h_solve!) and rejected video does NOT pollute history!
        from gvs5h_local import acp_bridge as acp
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(acp, "_notify"), \
             mock.patch.object(acp, "_persist_session"), \
             mock.patch.object(acp, "_poll_cluster_availability", return_value=_full_cluster()):
            s_ov = {"cwd": td, "preset": "gvs5h-overnight", "effort": "high", "messages": [], "sticky_4090_tier": None}
            orch_ov, rt_ov, _ = acp._triage_prompt_route("r6_ov", s_ov, "Fix f.py so V equals 2")
            self.assertTrue(cat.supports_tools(orch_ov))
            self.assertEqual(rt_ov["solve_preset"], "gvs5h-overnight")
            # Video on gvs5h-overnight marks unavailable=True
            _, rt_ov_vid, _ = acp._triage_prompt_route("r6_ov", s_ov, "Describe video", needs_video=True)
            self.assertTrue(rt_ov_vid["unavailable"])

        # 8. Astra #5: Missing SSE usage metadata still consumes estimated tokens against total_token_budget!
        with tempfile.TemporaryDirectory() as td:
            sbx_u = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_r6_usage")
            seen_u = []
            def _no_usage_stream(model, msgs, **kw):
                seen_u.append(kw["max_tokens"])
                return {"content": "x" * 98000, "reasoning": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "run_python", "arguments": '{"code":"print(1)"}'}}], "finish_reason": "tool_calls", "usage": {}, "elapsed_s": 0.1, "ttft_s": 0.05}
            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=_no_usage_stream):
                    wu = worker_agent.run_tool_worker(sbx=sbx_u, model="qwen4-m5-pro", system_prompt="a", user_prompt="b", tool_mode="python", max_tokens=32768, max_rounds=4, total_token_budget=32768)
                self.assertEqual(len(seen_u), 1)
                self.assertEqual(wu["finish_reason"], "budget_exhausted")
            finally:
                sbx_u.cleanup()

        # 9. Astra #6: Implicit output_files checkpoint hashes catch deleted source.py on resume!
        with tempfile.TemporaryDirectory() as td:
            item_imp = {"id": "imp_1", "task": "create source.py", "verify_cmd": f'{sys.executable} -c "import source; assert source.OK"'}
            ck = Path(td) / "ckpt_imp.jsonl"
            def _fake_solve_imp(**kw):
                (Path(td) / "source.py").write_text("OK = True\n", encoding="utf-8")
                return {"task_id": "imp_1", "passed": True, "primary_model": "qwen4-3080", "files_written": ["source.py"], "elapsed_s": 0.1}
            with mock.patch.object(solver, "solve_task", side_effect=_fake_solve_imp):
                out1 = solver.solve_batch(tasks=[item_imp], preset="3080-only", default_workdir=td, cluster_override=_full_cluster(), checkpoint_file=str(ck))
            self.assertEqual(out1["passed"], 1)
            (Path(td) / "source.py").unlink()
            with mock.patch.object(solver, "solve_task", side_effect=_fake_solve_imp) as m_re:
                out2 = solver.solve_batch(tasks=[item_imp], preset="3080-only", default_workdir=td, cluster_override=_full_cluster(), checkpoint_file=str(ck))
            self.assertEqual(out2["resumed_from_checkpoint"], 0)
            self.assertEqual(m_re.call_count, 1)

    def test_r7_all_round6_council_blockers(self) -> None:
        """Round 7 regression suite covering every Gemini Neon, Opus 5.6, and Astra 6.3 Round 6 finding."""
        cat = presets.get_catalog()

        # 1. Opus B1 + Gemini #3/#4 + Astra #2: Custom-named venv (pyvenv.cfg), bin script shebangs, activate,
        # whole-segment boundary (proj vs proj-fixtures), NO blanket PYTHONPATH, and $WORKDIR env rewriting!
        with tempfile.TemporaryDirectory() as outer:
            outer_p = Path(outer)
            proj = outer_p / "proj"
            proj.mkdir()
            fixtures = outer_p / "proj-fixtures"
            fixtures.mkdir()
            (fixtures / "ok.txt").write_text("OK\n", encoding="utf-8")
            (proj / "packages" / "core" / "src" / "corepkg").mkdir(parents=True)
            (proj / "packages" / "core" / "src" / "corepkg" / "__init__.py").write_text("def val(): return 1\n", encoding="utf-8")
            # Custom venv name .venv_custom with pyvenv.cfg + editable .pth + console script with host shebang
            vc = proj / ".venv_custom"
            sp = vc / "lib" / "python3.12" / "site-packages"
            sp.mkdir(parents=True)
            (vc / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            (sp / "core.pth").write_text(str(proj / "packages" / "core" / "src") + "\n", encoding="utf-8")
            vbin = vc / "bin"
            vbin.mkdir(parents=True)
            os.symlink(sys.executable, str(vbin / "python"))
            scr = vbin / "mycheck"
            scr.write_text(
                f"#!{vbin / 'python'}\nimport sys\nsys.path.insert(0, {str(proj / 'packages' / 'core' / 'src')!r})\nimport corepkg\nassert corepkg.val() == 1\n",
                encoding="utf-8",
            )
            os.chmod(scr, 0o755)
            # Broken candidate MUST FAIL console script with rewritten shebang AND cd "$WORKDIR"!
            broken = {"packages/core/src/corepkg/__init__.py": "def val(): raise RuntimeError('broken')\n"}
            rv_scr = solver._evaluate_candidate(str(proj), broken, ".venv_custom/bin/mycheck", 30, ["packages/core/src/corepkg/__init__.py"])
            self.assertFalse(rv_scr["passed"], rv_scr)
            with mock.patch.dict(os.environ, {"WORKDIR": str(proj)}):
                rv_env = solver._evaluate_candidate(
                    str(proj),
                    broken,
                    'cd "$WORKDIR" && .venv_custom/bin/mycheck',
                    30,
                    ["packages/core/src/corepkg/__init__.py"],
                )
            self.assertFalse(rv_env["passed"], rv_env)
            # Whole-segment path rewrite MUST NOT corrupt sibling proj-fixtures!
            rv_sib = solver._evaluate_candidate(
                str(proj),
                {"packages/core/src/corepkg/__init__.py": "def val(): return 1\n"},
                f"test -f {fixtures / 'ok.txt'}",
                30,
                ["packages/core/src/corepkg/__init__.py"],
            )
            self.assertTrue(rv_sib["passed"], rv_sib)
            # No blanket PYTHONPATH: a root random.py must NOT break stdlib random import!
            (proj / "random.py").write_text("raise RuntimeError('shadowed')\n", encoding="utf-8")
            rv_rand = solver._evaluate_candidate(
                str(proj),
                {"packages/core/src/corepkg/__init__.py": "def val(): return 1\n"},
                f'{sys.executable} -I -c "import random; assert hasattr(random, \'randint\')"',
                30,
                ["packages/core/src/corepkg/__init__.py"],
            )
            self.assertTrue(rv_rand["passed"], rv_rand)

        # 2. Gemini #1 + Astra #2: run_python ws.sh rewrites logical + resolved host workdir (no host leak)!
        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_r7_wssh")
            try:
                res_py = worker_agent._sbx_run_python(
                    sbx,
                    {"code": f"print(ws.sh('cd {td} && echo LEAK > leak.txt'))"},
                )
                self.assertEqual(res_py.get("returncode"), 0, res_py)
                self.assertFalse((Path(td) / "leak.txt").exists())
            finally:
                sbx.cleanup()

        # 3. Opus B2: Editing through an in-tree symlink with omitted output_files publishes cleanly (no false conflict)!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "shared").mkdir()
            (root / "shared" / "cfg.py").write_text("V = 1\n", encoding="utf-8")
            os.symlink("shared/cfg.py", str(root / "cfg.py"))
            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(
                     solver,
                     "_execute_tool_worker_attempt",
                     return_value={
                         "files": {"cfg.py": "V = 2\n"},
                         "answer": "ok",
                         "notes": "ok",
                         "status": "solved",
                         "cancelled": False,
                         "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
                     },
                 ):
                r_sym = solver.solve_task(
                    task="Update cfg.py",
                    workdir=td,
                    preset="3080-only",
                    output_files=[],
                    verify_cmd="true",
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    in_batch_worker=True,
                )
            self.assertTrue(r_sym["passed"], r_sym)
            self.assertFalse(r_sym["concurrent_edit_conflict"])

        # 4. Astra #3: normalize_cluster_state preserves leased; unknown loaded model is protected; ACP strips prior video when switching to 3080/M5; Auto DeepSeek 4090-only sets direct_solve=True!
        from gvs5h_local.routing_core import normalize_cluster_state
        cl_norm = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "leased": True, "active_model": "mistral5-nano", "loaded": True}}},
            catalog=cat,
        )
        self.assertTrue(cl_norm["rtx4090"]["leased"])
        self.assertTrue(solver._is_4090_busy_or_protected(_full_cluster(r4_model="custom-unknown-999b"), cat))
        from gvs5h_local import acp_bridge as acp
        msgs_vid = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}}, {"type": "text", "text": "describe"}]}]
        rendered_m5 = acp._render_messages_for_model(msgs_vid, allowed_modalities=cat.modalities_of("qwen4-m5-pro"))
        self.assertTrue(all(b.get("type") == "text" for b in rendered_m5[0]["content"]))
        cl_4090_only = _full_cluster(m5_avail=False, r3_avail=False)
        cls_ds = router.classify_work_ps5("Use DeepSeek for this. Fix the failing tests in foo.py.", decision_fn=lambda *a, **kw: {"work_type": "single_code", "direct_solve": False})
        r_ds_solo = router.resolve_session_route("auto", cls_ds, cl_4090_only, has_verify_cmd=True)
        self.assertTrue(r_ds_solo["direct_solve"])
        self.assertEqual(r_ds_solo["solve_preset"], "gvs5h-overnight")

        # 5. Astra #4: Expired lease renewal that returns a new lease ID marks lease_lost=True and releases the new ID!
        released_ids: list[str] = []
        seq = iter(["lease-1", "lease-2"])
        with mock.patch.object(gateway, "acquire_gateway_lease", side_effect=lambda *a, **kw: next(seq)), \
             mock.patch.object(gateway, "release_gateway_lease", side_effect=lambda lid, **kw: released_ids.append(str(lid))):
            lk = gateway.LeaseKeeper("rtx4090", "mistral5-nano", run_id="r7-exp", ttl_s=30.0, renew_every_s=5.0)
            lk.renew_every_s = 0.05  # fast test tick
            lk.start()
            time.sleep(0.15)
            lk.stop()
        self.assertTrue(lk.lease_lost)
        self.assertIn("lease-2", released_ids)

    def test_r8_all_round7_council_blockers(self):
        """Round 8 regression suite covering EVERY Gemini Neon, Opus 5.6, and Astra 6.3 Round 7 finding."""
        cat = presets.get_catalog()
        from gvs5h_local.routing_core import normalize_cluster_state, next_escalation_model, inspect_request_media_and_tokens

        # 1. Gemini #1 + Astra #2: Custom-named venv (.venv_custom) skipped by collect_modified_files() -> output_files=[] publishes cleanly!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("X = 1\n", encoding="utf-8")
            vc = root / ".venv_custom"
            (vc / "bin").mkdir(parents=True)
            (vc / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            (vc / "bin" / "activate").write_text(f'VIRTUAL_ENV="{td}/.venv_custom"\n', encoding="utf-8")
            sbx = worker_agent.WorkerSandbox(td, output_files=[], tag="ut_r8_venv_collect")
            try:
                (sbx.root / "app.py").write_text("X = 2\n", encoding="utf-8")
                sbx.touched_files.add("app.py")
                mod = sbx.collect_modified_files()
                self.assertEqual(list(mod.keys()), ["app.py"], mod)
            finally:
                sbx.cleanup()

        # 2. Opus B1: Flag-attached paths (-I/abs/proj), ~/$HOME spellings, external venv editable install (sitecustomize),
        # and simulated conda .venv without pyvenv.cfg!
        with tempfile.TemporaryDirectory() as outer:
            outer_p = Path(outer)
            proj = outer_p / "proj"
            (proj / "inc").mkdir(parents=True)
            (proj / "inc" / "v.h").write_text("#define VAL 1\n", encoding="utf-8")
            (proj / "pkg").mkdir(parents=True)
            (proj / "pkg" / "__init__.py").write_text("VAL = 1\n", encoding="utf-8")
            # Conda-style .venv without pyvenv.cfg
            conda_sp = proj / ".venv" / "lib" / "python3.12" / "site-packages"
            conda_sp.mkdir(parents=True)
            (proj / ".venv" / "conda-meta").mkdir(parents=True)
            (conda_sp / "pkg.pth").write_text(str(proj) + "\n", encoding="utf-8")
            # External venv outside proj with editable .pth pointing at host proj
            ext_sp = outer_p / "ext_venv" / "site"
            ext_sp.mkdir(parents=True)
            (ext_sp / "ext_pkg.pth").write_text(str(proj) + "\n", encoding="utf-8")
            broken_pkg = {"pkg/__init__.py": "raise RuntimeError('broken')\n"}
            # Flag-attached path rewriting preserves -I prefix and targets isolated root!
            rewritten = worker_agent._rewrite_isolated_paths_in_text(
                f"cc -I{proj}/inc -o{proj}/out file://{proj}/a.c", proj, outer_p / "iso"
            )
            iso_s = str((outer_p / "iso").resolve())
            self.assertIn(f"-I{iso_s}/inc", rewritten)
            self.assertIn(f"-o{iso_s}/out", rewritten)
            self.assertIn(f"file://{iso_s}/a.c", rewritten)
            # External venv editable install: broken candidate MUST FAIL via sitecustomize in-place sys.path remap!
            rv_ext = solver._evaluate_candidate(
                str(proj),
                broken_pkg,
                f'{sys.executable} -c "import site; site.addsitedir({str(ext_sp)!r}); import pkg; assert pkg.VAL == 1"',
                30,
                ["pkg/__init__.py"],
            )
            self.assertFalse(rv_ext["passed"], rv_ext)
            # ~/... and $HOME/... path rewriting!
            home_dir = Path(os.environ.get("HOME") or "")
            if home_dir.is_dir():
                fake_proj = home_dir / "gvs5h_ut_fake_proj_r8"
                r_home = worker_agent._rewrite_isolated_paths_in_text(
                    'cd ~/gvs5h_ut_fake_proj_r8 && echo "$HOME/gvs5h_ut_fake_proj_r8/x"',
                    fake_proj,
                    outer_p / "iso",
                )
                self.assertIn(f"cd {iso_s} ", r_home)
                self.assertIn(f'"{iso_s}/x"', r_home)

        # 3. Astra #2: Symlink retargeting during execution triggers concurrent_edit_conflict and protects new target!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "dev.txt").write_text("OLD DEV\n", encoding="utf-8")
            (root / "prod.txt").write_text("SAFE PROD\n", encoding="utf-8")
            os.symlink("dev.txt", str(root / "active.txt"))

            def _retarget_and_solve(*args, **kwargs):
                os.unlink(str(root / "active.txt"))
                os.symlink("prod.txt", str(root / "active.txt"))
                return {
                    "files": {"active.txt": "NEW DEV\n"},
                    "answer": "ok",
                    "notes": "ok",
                    "status": "solved",
                    "cancelled": False,
                    "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
                }

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_retarget_and_solve):
                r_rt = solver.solve_task(
                    task="Update active.txt",
                    workdir=td,
                    preset="3080-only",
                    output_files=[],
                    verify_cmd="true",
                    max_iters=1,
                    cluster_override=_full_cluster(),
                    in_batch_worker=True,
                )
            self.assertFalse(r_rt["passed"], r_rt)
            self.assertTrue(r_rt["concurrent_edit_conflict"], r_rt)
            self.assertEqual((root / "prod.txt").read_text(encoding="utf-8"), "SAFE PROD\n")

        # 4. Opus Blocker 2: Batch --keep-failed + sequential shared-file items advance baseline to own writes (no false conflict)!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "shared.py").write_text("V = 0\n", encoding="utf-8")
            step_n = {"n": 0}

            def _seq_worker(*args, **kwargs):
                step_n["n"] += 1
                v = step_n["n"]
                return {
                    "files": {"shared.py": f"V = {v}\n"},
                    "answer": "ok",
                    "notes": "ok",
                    "status": "solved",
                    "cancelled": False,
                    "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
                }

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_seq_worker):
                b_out = solver.solve_batch(
                    tasks=[
                        {"id": "b1", "task": "step 1", "output_files": ["shared.py"], "verify_cmd": "true"},
                        {"id": "b2", "task": "step 2", "output_files": ["shared.py"], "verify_cmd": "true"},
                    ],
                    preset="3080-only",
                    default_workdir=td,
                    max_parallel=1,
                    max_iters=1,
                    cluster_override=_full_cluster(),
                )
            self.assertEqual(b_out["passed"], 2, b_out)
            self.assertEqual((root / "shared.py").read_text(encoding="utf-8"), "V = 2\n")

        # 5. Gemini #4 + Astra #2: solve_plan_fanout rescue with output_files=[] publishes rescued file & isolates $WORKDIR!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "target.py").write_text("OK = True\n", encoding="utf-8")
            pf_calls = {"n": 0}

            def _fake_pf_solve_task(*args, **kwargs):
                pf_calls["n"] += 1
                wd_arg = kwargs["workdir"]
                if pf_calls["n"] == 1:
                    (Path(wd_arg) / "target.py").write_text("OK = False\n", encoding="utf-8")
                    return {"passed": True, "files_written": ["target.py"], "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}
                # Rescue writes FIXED into stage_dir and verifies $WORKDIR points to stage_dir, NOT host!
                (Path(wd_arg) / "target.py").write_text("OK = True  # FIXED\n", encoding="utf-8")
                rv = solver.run_verify_cmd(wd_arg, kwargs["verify_cmd"], timeout_s=30, host_workdir=wd_arg)
                return {"passed": bool(rv["passed"]), "files_written": ["target.py"], "verify": rv}

            with mock.patch.dict(os.environ, {"WORKDIR": td}), \
                 mock.patch.object(solver, "solve_task", side_effect=_fake_pf_solve_task):
                pf_res = solver.solve_plan_fanout(
                    task="Fix target.py",
                    workdir=td,
                    output_files=[],
                    verify_cmd='cd "$WORKDIR" && ' + sys.executable + ' -c "import target; assert target.OK"',
                    subtasks_override=[{"id": "s1", "owns_files": ["target.py"], "interfaces": "", "depends_on": [], "desc": "edit"}],
                    cluster_override=_full_cluster(),
                )
            self.assertTrue(pf_res["passed"], pf_res)
            self.assertIn("FIXED", (root / "target.py").read_text(encoding="utf-8"))

        # 6. Gemini #2 + Astra #3: Leased 4090 skipped by resolve_session_route, next_escalation_model & resolve_board_policy;
        # unknown live 4090 models NOT misidentified as known catalog profiles!
        cl_leased = normalize_cluster_state(
            {
                "nodes": {
                    "rtx4090": {"available": True, "leased": True, "lease_profile": "mistral5-nano", "lease_run_id": "other-run", "active_model": "mistral5-nano", "loaded": True, "slots_active": 0},
                    "rtx3080": {"available": True, "active_model": "qwen4-3080", "loaded": True, "slots_total": 2, "slots_active": 0},
                    "m5pro": {"ok": True, "ready": True, "active_model": "qwen4-m5-pro", "max_context": 1048576},
                },
                "leases": {"l1": {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "other-run"}},
            },
            catalog=cat,
        )
        cls_hard = router.classify_work_ps5("Implement a distributed Raft consensus state machine with snapshot compaction.", decision_fn=lambda *a, **kw: {"work_type": "hard_reasoning", "direct_solve": True})
        r_leased = router.resolve_session_route("auto", cls_hard, cl_leased, has_verify_cmd=True)
        self.assertNotEqual((r_leased.get("unified_decision") or {}).get("node"), "rtx4090", r_leased)
        self.assertNotEqual(cat.node_of(r_leased.get("orchestrator_model")), "rtx4090", r_leased)
        fp_cur = inspect_request_media_and_tokens([{"role": "user", "content": "fix bug"}])
        esc_leased = next_escalation_model(cat, "qwen4-3080", {"qwen4"}, fp_cur, cl_leased, leases=cl_leased.get("leases"))
        self.assertNotEqual(cat.node_of(esc_leased) if esc_leased else "", "rtx4090")
        cl_unk1 = normalize_cluster_state({"nodes": {"rtx4090": {"available": True, "active_model": "custom-qwen4-999b", "loaded": True}}}, catalog=cat)
        cl_unk2 = normalize_cluster_state({"nodes": {"rtx4090": {"available": True, "active_model": "mistral5-nano-trial", "loaded": True}}}, catalog=cat)
        self.assertEqual(cl_unk1["rtx4090"]["active_model"], "custom-qwen4-999b")
        self.assertEqual(cl_unk2["rtx4090"]["active_model"], "mistral5-nano-trial")
        self.assertTrue(solver._is_4090_busy_or_protected(cl_unk1, cat))
        self.assertTrue(solver._is_4090_busy_or_protected(cl_unk2, cat))

        # 7. Astra #4: Delayed replacement-ID release in LeaseKeeper NEVER races past solve_task publication guard!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "out.py").write_text("V = 0\n", encoding="utf-8")
            beat_seq = iter(["lease-old", "lease-new"])
            beat_hit = threading.Event()

            def _slow_release(lid, **kw):
                if lid == "lease-new":
                    time.sleep(0.35)

            def _fake_acq(*a, **kw):
                val = next(beat_seq)
                if val == "lease-new":
                    beat_hit.set()
                return val

            orig_lk_init = gateway.LeaseKeeper.__init__

            def _fast_lk_init(self_lk, *a, **kw):
                orig_lk_init(self_lk, *a, **kw)
                self_lk.renew_every_s = 0.03

            def _wait_then_pass(*a, **kw):
                beat_hit.wait(timeout=2.0)
                return {
                    "files": {"out.py": "V = 1\n"},
                    "answer": "ok",
                    "notes": "ok",
                    "status": "solved",
                    "cancelled": False,
                    "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
                }

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(gateway.LeaseKeeper, "__init__", _fast_lk_init), \
                 mock.patch.object(gateway, "acquire_gateway_lease", side_effect=_fake_acq), \
                 mock.patch.object(gateway, "release_gateway_lease", side_effect=_slow_release), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_wait_then_pass):
                r_race = solver.solve_task(
                    task="Update out.py",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["out.py"],
                    verify_cmd="true",
                    max_iters=1,
                    cluster_override=_full_cluster(),
                )
            self.assertFalse(r_race["passed"], r_race)
            self.assertTrue(r_race["lease_lost"], r_race)
            self.assertEqual(r_race["files_written"], [])
            self.assertEqual((root / "out.py").read_text(encoding="utf-8"), "V = 0\n")

    def test_r9_all_round8_council_blockers(self):
        """Round 9 regression suite covering EVERY Opus 5.6, Gemini Neon, and Astra 6.3 Round 8 finding."""
        import subprocess
        cat = presets.get_catalog()
        from gvs5h_local.routing_core import normalize_cluster_state

        # 1. Opus Blocker + Gemini #1 + Astra #2: External venv src-layout .pth survives inline PYTHONPATH= in
        # _evaluate_candidate, run_command, ws.sh, AND _run_isolated_repro_script, while preserving empty PYTHONPATH entries!
        with tempfile.TemporaryDirectory() as outer:
            outer_p = Path(outer).resolve()
            proj = outer_p / "proj"
            (proj / "src" / "mypkg").mkdir(parents=True)
            (proj / "tests" / "helpers").mkdir(parents=True)
            (proj / "src" / "mypkg" / "__init__.py").write_text("def f(): return 1\n", encoding="utf-8")
            (proj / "tests" / "helpers" / "h.py").write_text("Z = 1\n", encoding="utf-8")
            (proj / "tests" / "t2.py").write_text("import mypkg, h\nassert mypkg.f() == 2\n", encoding="utf-8")
            ext_v = outer_p / "ext_venv"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(ext_v)], check=True)
            sp_dir = next((ext_v / "lib").glob("python*")) / "site-packages"
            (sp_dir / "_mypkg.pth").write_text(str(proj / "src") + "\n", encoding="utf-8")
            ext_py = str(ext_v / "bin" / "python")
            good_cand = {"src/mypkg/__init__.py": "def f(): return 2\n"}
            bad_cand = {"src/mypkg/__init__.py": "def f(): raise RuntimeError('broken')\n"}
            for cmd_tpl in (
                f"PYTHONPATH=tests/helpers {ext_py} tests/t2.py",
                f"export PYTHONPATH=tests/helpers; {ext_py} tests/t2.py",
                f"env PYTHONPATH=tests/helpers {ext_py} tests/t2.py",
                f"bash -c 'PYTHONPATH=tests/helpers {ext_py} tests/t2.py'",
                f"PYTHONPATH= {ext_py} -c 'import mypkg; assert mypkg.f() == 2'",
            ):
                self.assertTrue(solver._evaluate_candidate(str(proj), good_cand, cmd_tpl, 30, ["src/mypkg/__init__.py"])["passed"], cmd_tpl)
                self.assertFalse(solver._evaluate_candidate(str(proj), bad_cand, cmd_tpl, 30, ["src/mypkg/__init__.py"])["passed"], cmd_tpl)
            # Empty entry in inherited PYTHONPATH=":/opt/x" still resolves cwd (matches host)!
            (proj / "rootmod.py").write_text("VAL = 1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"PYTHONPATH": ":/opt/nonexistent_gvs5h_x"}):
                rv_empty_ent = solver._evaluate_candidate(
                    str(proj),
                    {"rootmod.py": "VAL = 2\n"},
                    f"{ext_py} -c 'import rootmod; assert rootmod.VAL == 2'",
                    30,
                    ["rootmod.py"],
                )
            self.assertTrue(rv_empty_ent["passed"], rv_empty_ent)
            # _run_isolated_repro_script preserves pyshim despite PYTHONPATH=.!
            with mock.patch.object(solver.sys, "executable", ext_py):
                out_ok, _ = solver._run_isolated_repro_script(str(proj), good_cand, "repro_x.py", "import mypkg\nassert mypkg.f() == 2\n")
                out_bad, _ = solver._run_isolated_repro_script(str(proj), bad_cand, "repro_x.py", "import mypkg\nassert mypkg.f() == 2\n")
            self.assertEqual(out_ok, "PASSED")
            self.assertNotEqual(out_bad, "PASSED")
            # Worker run_command and ws.sh with PYTHONPATH=. see sandbox edit!
            sbx = worker_agent.WorkerSandbox(str(proj), output_files=["src/mypkg/__init__.py"], tag="ut_r9_pyshim")
            try:
                sbx.prepare_write("src/mypkg/__init__.py")[0].write_text("def f(): return 2\n", encoding="utf-8")
                py_cmd = f"PYTHONPATH=. {ext_py} -c 'import mypkg; print(\"SEES\", mypkg.f())'"
                self.assertIn("SEES 2", str(worker_agent._sbx_run_command(sbx, {"command": py_cmd})))
                self.assertIn("SEES 2", str(worker_agent._sbx_run_python(sbx, {"code": f"print(ws.sh({py_cmd!r}))"})))
            finally:
                sbx.cleanup()

        # 2. Astra #1: Split-quoted "$HOME"/project spelling rewritten in both _evaluate_candidate and ws.sh!
        home_dir = Path(os.environ.get("HOME") or "")
        if home_dir.is_dir():
            with tempfile.TemporaryDirectory(dir=str(home_dir), prefix=".gvs5h_ut_r9_") as td_h:
                rel_h = Path(td_h).name
                (Path(td_h) / "v.txt").write_text("HOST\n", encoding="utf-8")
                rv_sq = solver._evaluate_candidate(
                    td_h,
                    {"v.txt": "CAND\n"},
                    f'test "$(cat "$HOME"/{rel_h}/v.txt)" = "CAND" && echo X > "$HOME"/{rel_h}/leak.txt',
                    30,
                    ["v.txt"],
                )
                self.assertTrue(rv_sq["passed"], rv_sq)
                self.assertFalse((Path(td_h) / "leak.txt").exists())
                sbx_h = worker_agent.WorkerSandbox(td_h, output_files=[], tag="ut_r9_sq")
                try:
                    worker_agent._sbx_run_python(sbx_h, {"code": f"print(ws.sh('echo LEAK > \"$HOME\"/{rel_h}/leak2.txt'))"})
                    self.assertFalse((Path(td_h) / "leak2.txt").exists())
                finally:
                    sbx_h.cleanup()

        # 3. Astra #3 + Gemini non-blocking: Retargeting dir symlink for missing declared file AND retargeting nested
        # file symlink under a dir symlink BOTH trigger concurrent_edit_conflict and protect prod!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "dev").mkdir()
            (root / "prod").mkdir()
            os.symlink("dev", str(root / "cur"))

            def _retarget_missing(*a, **kw):
                os.unlink(str(root / "cur"))
                os.symlink("prod", str(root / "cur"))
                return {"files": {"cur/generated.py": "X = 1\n"}, "answer": "ok", "notes": "ok", "status": "solved", "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_retarget_missing):
                r_miss = solver.solve_task(task="create", workdir=td, preset="3080-only", output_files=["cur/generated.py"], verify_cmd="true", max_iters=1, cluster_override=_full_cluster(), in_batch_worker=True)
            self.assertFalse(r_miss["passed"], r_miss)
            self.assertTrue(r_miss["concurrent_edit_conflict"], r_miss)
            self.assertFalse((root / "prod" / "generated.py").exists())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "real_d").mkdir()
            (root / "dev.txt").write_text("DEV\n", encoding="utf-8")
            (root / "prod.txt").write_text("SAFE_PROD\n", encoding="utf-8")
            os.symlink("../dev.txt", str(root / "real_d" / "link.txt"))
            os.symlink("real_d", str(root / "d"))

            def _retarget_nested(*a, **kw):
                os.unlink(str(root / "real_d" / "link.txt"))
                os.symlink("../prod.txt", str(root / "real_d" / "link.txt"))
                return {"files": {"d/link.txt": "NEW_DEV\n"}, "answer": "ok", "notes": "ok", "status": "solved", "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_retarget_nested):
                r_nest = solver.solve_task(task="edit", workdir=td, preset="3080-only", output_files=[], verify_cmd="true", max_iters=1, cluster_override=_full_cluster(), in_batch_worker=True)
            self.assertFalse(r_nest["passed"], r_nest)
            self.assertTrue(r_nest["concurrent_edit_conflict"], r_nest)
            self.assertEqual((root / "prod.txt").read_text(encoding="utf-8"), "SAFE_PROD\n")

        # 4. Astra #4 + Opus non-blocking: Edit inside Item 1 completion callback AND external revert back to V=0 BOTH
        # conflict in Item 2, while aliased symlink cfg.txt -> active.txt advances cleanly!
        for mode_case in ("callback_edit", "external_revert"):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "shared.py").write_text("V = 0\n", encoding="utf-8")
                step = {"n": 0}

                def _w_cb(*a, **kw):
                    step["n"] += 1
                    return {"files": {"shared.py": f"V = {step['n']}\n"}, "answer": "ok", "notes": "ok", "status": "solved", "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

                def _prog(msg: str) -> None:
                    if "[b1] done: PASSED" in msg:
                        (root / "shared.py").write_text("V = 999\n" if mode_case == "callback_edit" else "V = 0\n", encoding="utf-8")

                with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                     mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_w_cb):
                    bout = solver.solve_batch(
                        tasks=[
                            {"id": "b1", "task": "s1", "output_files": ["shared.py"], "verify_cmd": "true"},
                            {"id": "b2", "task": "s2", "output_files": ["shared.py"], "verify_cmd": "true"},
                        ],
                        preset="3080-only",
                        default_workdir=td,
                        max_parallel=1,
                        max_iters=1,
                        on_progress=_prog,
                        cluster_override=_full_cluster(),
                    )
                res_map = {r["task_id"]: r for r in bout["results"]}
                self.assertTrue(res_map["b1"]["passed"], (mode_case, bout))
                self.assertFalse(res_map["b2"]["passed"], (mode_case, bout))
                self.assertTrue(res_map["b2"]["concurrent_edit_conflict"], (mode_case, bout))
                expected_disk = "V = 999\n" if mode_case == "callback_edit" else "V = 0\n"
                self.assertEqual((root / "shared.py").read_text(encoding="utf-8"), expected_disk)

        # 5. Gemini #2 + Astra #5: Leased 4090 board/daily offload, leased 3080 orchestrator picks M5, and
        # namespaced custom/mistral5-nano stays unknown/protected!
        cl_r4_leased = normalize_cluster_state(
            {
                "nodes": {
                    "rtx4090": {"available": True, "leased": True, "lease_profile": "mistral5-nano", "lease_run_id": "other", "active_model": "mistral5-nano", "loaded": True, "slots_active": 0},
                    "rtx3080": {"available": True, "active_model": "qwen4-3080", "loaded": True, "slots_total": 2, "slots_active": 0},
                    "m5pro": {"ok": True, "ready": True, "active_model": "qwen4-m5-pro", "max_context": 1048576},
                },
                "leases": {"l1": {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "other"}},
            },
            catalog=cat,
        )
        cls_board = router.classify_work_ps5("Fix foo.py. Use the board.", decision_fn=lambda *a, **kw: {"work_type": "single_code", "direct_solve": True})
        bp_leased = router.resolve_board_policy("auto", cls_board, cl_r4_leased)
        self.assertEqual(bp_leased["board_preset"], "gvs5h-offload", bp_leased)
        r_auto_board = router.resolve_session_route("auto", cls_board, cl_r4_leased, has_verify_cmd=True)
        self.assertEqual(r_auto_board["solve_preset"], "gvs5h-offload", r_auto_board)
        r_daily_leased = router.resolve_session_route("daily", cls_board, cl_r4_leased, has_verify_cmd=True)
        self.assertNotEqual(cat.node_of(r_daily_leased["orchestrator_model"]), "rtx4090", r_daily_leased)
        self.assertNotIn(r_daily_leased["solve_preset"], ("gvs5h-daily", "daily-board", "daily-race"), r_daily_leased)
        cl_3080_leased = normalize_cluster_state(
            {
                "nodes": {
                    "rtx4090": {"available": True, "active_model": "mistral5-nano", "loaded": True},
                    "rtx3080": {"available": True, "leased": True, "lease_profile": "mistral5", "lease_run_id": "other3", "active_model": "mistral5-3080", "loaded": True, "slots_total": 1},
                    "m5pro": {"ok": True, "ready": True, "active_model": "qwen4-m5-pro", "max_context": 1048576},
                },
                "leases": {"l3": {"node": "rtx3080", "profile": "mistral5", "run_id": "other3"}},
            },
            catalog=cat,
        )
        orch_r3l = router.pick_3080_orchestrator_model(cl_3080_leased, "nano-solo")
        self.assertEqual(cat.node_of(orch_r3l), "m5_pro", orch_r3l)
        self.assertIsNone(cat.resolve_id("custom/mistral5-nano"))
        self.assertEqual(cat.normalize_backend_model("rtx4090", "custom/mistral5-nano", exact_only=True), "custom/mistral5-nano")

        # 6. Astra #6 + Opus non-blocking: LeaseKeeper.stop() marks lease_lost when TTL expires between heartbeats!
        now_box = {"t": 1000.0}
        with mock.patch.object(gateway.time, "monotonic", side_effect=lambda: now_box["t"]), \
             mock.patch.object(gateway, "acquire_gateway_lease", return_value="lease-ttl"), \
             mock.patch.object(gateway, "release_gateway_lease"):
            lk_ttl = gateway.LeaseKeeper("rtx4090", "mistral5-nano", run_id="r9-ttl", ttl_s=90.0, renew_every_s=30.0)
            lk_ttl.start()
            now_box["t"] = 1091.0
            lk_ttl.stop()
        self.assertTrue(lk_ttl.lease_lost)

    def test_r10_all_round9_council_blockers(self):
        """Round 10 regression suite covering EVERY Opus 5.6, Gemini Neon, and Astra 6.3 Round 9 finding."""
        import subprocess
        from gvs5h_local.routing_core import normalize_cluster_state

        cat = presets.get_catalog()
        r3_up = {"available": True, "active_model": "qwen4-3080", "loaded": True, "slots_total": 2, "slots_active": 0}
        m5_up = {"ok": True, "ready": True, "active_model": "qwen4-m5-pro", "max_context": 1048576}
        r3_off, m5_off = {"available": False}, {"ok": False, "ready": False, "available": False}

        def _route(mode, text, model4, busy, r3, m5, *, leased=False, raw_leases=None, wt="single_code", **kw):
            r4 = {"available": True, "active_model": model4, "loaded": True, "slots_active": busy, "leased": leased}
            mon = {"nodes": {"rtx4090": r4, "rtx3080": r3, "m5pro": m5}}
            if raw_leases:
                mon["leases"] = raw_leases
            cl = normalize_cluster_state(mon, catalog=cat)
            cls = router.classify_work_ps5(text, decision_fn=lambda *a, **k: {"work_type": wt})
            return router.resolve_session_route(mode, cls, cl, has_verify_cmd=True, **kw)

        # 1. Opus Blocker + Gemini #1 + Astra #4: Offload routing NEVER dispatches a blocked 4090 or offline M5!
        for model4, busy in (("mistral5-nano", 1), ("deepseek-v4.1-flash", 0), ("custom/mistral5-nano", 0)):
            for m5 in (m5_up, m5_off):
                r = _route("daily", "What is in this screenshot?", model4, busy, r3_up, m5, needs_vision=True)
                self.assertEqual(cat.node_of(r["orchestrator_model"]), "rtx3080", (model4, r))
                self.assertFalse(router._preset_uses_4090(r["solve_preset"]), r)
            # Plain verified Daily task (no "Use the board.") MUST NOT pick daily-race!
            r_plain = _route("daily", "Fix the parser bug in parser.py", model4, busy, r3_up, m5_up)
            self.assertFalse(router._preset_uses_4090(r_plain["solve_preset"]), (model4, r_plain))
        # Daily with leased Nano & plain verified task -> NEVER daily-race!
        r_dleased = _route("daily", "Fix the parser bug in parser.py", "mistral5-nano", 0, r3_up, m5_up, leased=True)
        self.assertFalse(router._preset_uses_4090(r_dleased["solve_preset"]), r_dleased)
        # Daily with ONLY 4090 online waits for 4090 instead of dialing offline M5!
        r_4090only = _route("daily", "Fix foo.py", "mistral5-nano", 1, r3_off, m5_off)
        self.assertEqual(cat.node_of(r_4090only["orchestrator_model"]), "rtx4090", r_4090only)
        # Auto hard_reasoning + explicit board / whitebox audit over active 4090 Qwen/Glimmer -> NEVER 4090 preset!
        for model4 in ("qwen4-35b-a3b", "muse-glimmer-1.5"):
            r_aud = _route("auto", "Do a whitebox audit of foo.py", model4, 1, r3_up, m5_up, wt="hard_reasoning")
            self.assertFalse(router._preset_uses_4090(r_aud["solve_preset"]), (model4, r_aud))
            r_brd = _route("auto", "Refactor consensus.py. Use the board.", model4, 1, r3_up, m5_up, wt="hard_reasoning")
            self.assertFalse(router._preset_uses_4090(r_brd["solve_preset"]), (model4, r_brd))
        # Raw cluster["leases"] without rtx4090.leased=True is respected by batch/solver protection too!
        cl_raw_l = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "mistral5-nano", "loaded": True}, "rtx3080": r3_up, "m5pro": m5_up},
             "leases": {"l1": {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "other"}}},
            catalog=cat,
        )
        self.assertTrue(solver._is_4090_busy_or_protected(cl_raw_l, cat))
        # Prefix compatibility: home/ resolves, custom/ stays unknown!
        self.assertEqual(cat.resolve_id("home/qwen4-35b-a3b"), "qwen4-35b-a3b")
        self.assertIsNone(cat.resolve_id("custom/mistral5-nano"))

        # 2. Gemini #2 + Astra #2: Newly introduced symlinks when baseline is None trigger conflict!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "cur").mkdir()
            (root / "prod").mkdir()

            def _swap_dir_to_link(*a, **kw):
                (root / "cur").rmdir()
                os.symlink("prod", str(root / "cur"))
                return {"files": {"cur/generated.py": "X = 1\n"}, "answer": "ok", "notes": "ok", "status": "solved", "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_swap_dir_to_link):
                r_ns = solver.solve_task(task="create", workdir=td, preset="3080-only", output_files=["cur/generated.py"], verify_cmd="true", max_iters=1, cluster_override=_full_cluster(), in_batch_worker=True)
            self.assertFalse(r_ns["passed"], r_ns)
            self.assertTrue(r_ns["concurrent_edit_conflict"], r_ns)
            self.assertFalse((root / "prod" / "generated.py").exists())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _add_dangling(*a, **kw):
                os.symlink("prod.py", str(root / "out.py"))
                return {"files": {"out.py": "X = 1\n"}, "answer": "ok", "notes": "ok", "status": "solved", "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

            with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_add_dangling):
                r_dl = solver.solve_task(task="create", workdir=td, preset="3080-only", output_files=[], verify_cmd="true", max_iters=1, cluster_override=_full_cluster(), in_batch_worker=True)
            self.assertFalse(r_dl["passed"], r_dl)
            self.assertTrue(r_dl["concurrent_edit_conflict"], r_dl)
            self.assertFalse((root / "prod.py").exists())

        # 3. Opus NB + Astra #3: Alternating cfg.txt -> active.txt -> cfg.txt batch writes (untouched passes; revert to V=1 conflicts!)
        for revert_before_t3 in (False, True):
            seq = ["cfg.txt", "active.txt", "cfg.txt"]
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "active.txt").write_text("V = 0\n", encoding="utf-8")
                os.symlink("active.txt", os.path.join(td, "cfg.txt"))
                todo = list(seq)

                def _write_alt(*a, **kw):
                    f = todo.pop(0)
                    return {"files": {f: f"V = {len(seq) - len(todo)}\n"}, "answer": "ok", "notes": "ok", "status": "solved", "cancelled": False, "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"}}

                def _prog_alt(msg: str) -> None:
                    if revert_before_t3 and "[t1] done: PASSED" in msg:
                        (Path(td) / "active.txt").write_text("V = 1\n", encoding="utf-8")

                with mock.patch.dict(os.environ, {"GVS5H_WORKER_TOOLS": "python", "GVS5H_PRESETS_URL": "off"}), \
                     mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}), \
                     mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=_write_alt):
                    out_alt = solver.solve_batch(
                        tasks=[{"id": f"t{i}", "task": "edit", "output_files": [f], "verify_cmd": "true"} for i, f in enumerate(seq)],
                        preset="3080-only", default_workdir=td, max_parallel=1, max_iters=1, on_progress=_prog_alt, cluster_override=_full_cluster(),
                    )
                rmap = {x["task_id"]: x for x in out_alt["results"]}
                if not revert_before_t3:
                    self.assertTrue(all(x["passed"] for x in out_alt["results"]), out_alt)
                    self.assertEqual((Path(td) / "active.txt").read_text(encoding="utf-8"), "V = 3\n")
                else:
                    self.assertFalse(rmap["t2"]["passed"], out_alt)
                    self.assertTrue(rmap["t2"]["concurrent_edit_conflict"], out_alt)
                    self.assertEqual((Path(td) / "active.txt").read_text(encoding="utf-8"), "V = 1\n")

        # 4. Astra #1 + Gemini NB: Arbitrary split-quoted paths, env -i baked pyshim, literal 'PYTHONPATH=src', and ws.sh env PYTHONPATH!
        home_dir = Path(os.environ.get("HOME") or "")
        if home_dir.is_dir():
            with tempfile.TemporaryDirectory(dir=str(home_dir), prefix=".gvs5h_r10_parent_") as par_h:
                par_name = Path(par_h).name
                proj_sp = Path(par_h) / "My Project"
                proj_sp.mkdir()
                (proj_sp / "v.txt").write_text("HOST\n", encoding="utf-8")
                cmd_sq = f'test "$(cat "$HOME/{par_name}"/"My Project"/v.txt)" = "CAND" && echo L > "$HOME/{par_name}"/"My Project"/leak.txt'
                rv_sq2 = solver._evaluate_candidate(str(proj_sp), {"v.txt": "CAND\n"}, cmd_sq, 30, ["v.txt"])
                self.assertTrue(rv_sq2["passed"], rv_sq2)
                self.assertFalse((proj_sp / "leak.txt").exists())
                # Literal 'PYTHONPATH=src' argument MUST NOT be rewritten with shim dir!
                rv_lit = solver._evaluate_candidate(
                    str(proj_sp),
                    {"v.txt": "CAND\n"},
                    """printf '%s\\n' 'PYTHONPATH=src' > x.txt && test "$(cat x.txt)" = "PYTHONPATH=src" """,
                    30,
                    ["v.txt"],
                )
                self.assertTrue(rv_lit["passed"], rv_lit)
                sbx_sp = worker_agent.WorkerSandbox(str(proj_sp), output_files=[], tag="ut_r10_sq")
                try:
                    worker_agent._sbx_run_python(sbx_sp, {"code": f'print(ws.sh(\'echo L > "$HOME/{par_name}"/"My Project"/leak2.txt\'))'})
                    self.assertFalse((proj_sp / "leak2.txt").exists())
                finally:
                    sbx_sp.cleanup()

        with tempfile.TemporaryDirectory() as outer:
            outer_p = Path(outer).resolve()
            proj = outer_p / "proj"
            (proj / "src" / "epkg").mkdir(parents=True)
            (proj / "src" / "epkg" / "__init__.py").write_text("def f(): return 1\n", encoding="utf-8")
            ext_v = outer_p / "ext_v"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(ext_v)], check=True)
            (next((ext_v / "lib").glob("python*")) / "site-packages" / "_epkg.pth").write_text(str(proj / "src") + "\n", encoding="utf-8")
            ext_py = str(ext_v / "bin" / "python")
            # env -i MUST still remap host .pth via baked DEFAULT_MAP inside sitecustomize.py!
            rv_envi_bad = solver._evaluate_candidate(
                str(proj),
                {"src/epkg/__init__.py": "def f(): raise ValueError('broken')\n"},
                f"env -i PYTHONPATH=. {ext_py} -c 'import epkg; assert epkg.f() == 1'",
                30,
                ["src/epkg/__init__.py"],
            )
            self.assertFalse(rv_envi_bad["passed"], rv_envi_bad)
            # ws.sh after os.environ["PYTHONPATH"] = "." still preserves shim!
            sbx_e = worker_agent.WorkerSandbox(str(proj), output_files=["src/epkg/__init__.py"], tag="ut_r10_envpp")
            try:
                sbx_e.prepare_write("src/epkg/__init__.py")[0].write_text("def f(): return 2\n", encoding="utf-8")
                res_wssh = worker_agent._sbx_run_python(
                    sbx_e,
                    {"code": f'import os; os.environ["PYTHONPATH"] = "."; print(ws.sh("{ext_py} -c \'import epkg; print(\\\"SEES\\\", epkg.f())\'"))'},
                )
                self.assertIn("SEES 2", str(res_wssh), res_wssh)
            finally:
                sbx_e.cleanup()

        # 5. Opus NB: Slow 4s renewal succeeding during stop() keeps the lease (timeout=7.0)!
        calls_sem = threading.Semaphore(1)

        def _slow_renew(*a, **kw):
            if not calls_sem.acquire(blocking=False):
                time.sleep(0.25)
            return "lease-slow"

        with mock.patch.object(gateway, "acquire_gateway_lease", side_effect=_slow_renew), \
             mock.patch.object(gateway, "release_gateway_lease"):
            lk_s = gateway.LeaseKeeper("rtx4090", "mistral5-nano", run_id="r10-slow", ttl_s=90.0, renew_every_s=5.0)
            lk_s.renew_every_s = 0.05
            lk_s.start()
            time.sleep(0.08)
            lk_s.stop()
        self.assertFalse(lk_s.lease_lost)

    def test_r11_shell_rewrite_keeps_candidate_visible(self):
        """However a command spells PYTHONPATH= or the project path, it must check the candidate and never the host copy."""
        import subprocess

        home = Path(os.environ["HOME"]).resolve()
        with tempfile.TemporaryDirectory(dir=str(home), prefix=".gvs5h_r11_") as td:
            base = Path(td).resolve()
            proj = base / "proj"
            (proj / "src" / "epkg").mkdir(parents=True)
            (proj / "src" / "epkg" / "__init__.py").write_text("OK = True\n", encoding="utf-8")
            (proj / "v.txt").write_text("HOST\n", encoding="utf-8")
            (proj / "t.py").write_text("import epkg, sys\nsys.exit(not epkg.OK)\n", encoding="utf-8")
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(base / "ext")], check=True)
            (next((base / "ext" / "lib").glob("python*")) / "site-packages" / "_e.pth").write_text(f"{proj / 'src'}\n", encoding="utf-8")
            run = f"PYTHONPATH=. {base / 'ext' / 'bin' / 'python'} t.py"
            split = f'"$HOME/{base.name}"/proj'

            def _both(files, cmd):
                """Outcome of `cmd` as verify_cmd and through ws.sh()."""
                sbx = worker_agent.WorkerSandbox(str(proj), output_files=list(files), tag="ut_r11")
                try:
                    for f, text in files.items():
                        sbx.prepare_write(f)[0].write_text(text, encoding="utf-8")
                    w = worker_agent._sbx_run_python(sbx, {"code": f"print('RC', ws.sh({cmd!r})['returncode'])"})
                finally:
                    sbx.cleanup()
                return solver._evaluate_candidate(str(proj), files, cmd, 30, list(files))["passed"], "RC 0" in str(w)

            # The host package works, so a broken candidate passes only if the command lost the shim
            for cmd in (
                f"bash -euo pipefail -c '{run}'",
                f"if {run}; then true; else exit 1; fi",
                f"nice env {run}",
                f"# don't use the installed copy\n{run}",
                f"cat > n.txt <<'EOF'\nit's\nEOF\n{run}",
                f'test "`{run} && echo ok`" = ok',
                f"cat <<'EOF' | bash\n{run}\nEOF",
                f'env -i "PYTHONPATH=." {base / "ext" / "bin" / "python"} t.py',
                f"export 'PYTHONPATH=.' && {base / 'ext' / 'bin' / 'python'} t.py",
                f"env -i {base / 'ext' / 'bin' / 'python'} t.py",
                f"env -i -u FOO {run}",
                f"env -u PYTHONPATH {base / 'ext' / 'bin' / 'python'} t.py",
                f"unset FOO\nexport PYTHONPATH=.; unset PYTHONPATH FOO\n{base / 'ext' / 'bin' / 'python'} t.py",
                f"env -i -- {base / 'ext' / 'bin' / 'python'} t.py",
                f"env -i -- PYTHONPATH=. {base / 'ext' / 'bin' / 'python'} t.py",
                f"env -i -u PYTHONHOME PYTHONPATH=. {base / 'ext' / 'bin' / 'python'} t.py",
                f"env -u test PYTHONPATH=. {base / 'ext' / 'bin' / 'python'} t.py",
                f"PYTHON='{base / 'ext' / 'bin' / 'python'}' PYTHONPATH=. {base / 'ext' / 'bin' / 'python'} t.py",
                f"GIT=/usr/bin/git PYTHONPATH=. {base / 'ext' / 'bin' / 'python'} t.py",
                f'env "PYTHON=/My Env/bin/python" PYTHONPATH=. {base / "ext" / "bin" / "python"} t.py',
                f"command unset PYTHONPATH; {base / 'ext' / 'bin' / 'python'} t.py",
                f'"/usr/bin/env" -i {base / "ext" / "bin" / "python"} t.py',
                f'"env" -i {base / "ext" / "bin" / "python"} t.py',
                f"env -i -u SamVar {base / 'ext' / 'bin' / 'python'} t.py",
            ):
                self.assertEqual(_both({"src/epkg/__init__.py": "OK = False\n"}, cmd), (False, False), cmd)
                self.assertEqual(_both({"src/epkg/__init__.py": "OK = 1\n"}, cmd), (True, True), cmd)
            # Split-quoted project paths reach the candidate and what follows them still expands; plain text is untouched
            for cmd in (
                f'for f in {split}/v*.txt; do grep -q CAND "$f" || exit 1; done',
                f'f=v.txt; grep -q CAND {split}/"$f"',
                f"grep -q CAND {split}/$(echo v.txt)",
                f"bash -euo pipefail -c 'grep -q CAND {split}/v.txt'",
                f"echo x >{split}/leak.txt; test -f leak.txt",
                f"echo x >>{split}/leak.txt; test -f leak.txt",
                f'test "$(cat <{split}/v.txt)" = CAND',
                "echo 'PYTHONPATH=src' > x.txt; grep -Eq 'foo|PYTHONPATH=src' x.txt",
                "x='PYTHONPATH=src'; test \"$x\" = 'PYTHONPATH=src'",
                "cat > x.sh <<'EOF'\n# don't\nPYTHONPATH=src python x\nEOF\ntest $(wc -c < x.sh) -eq 32",
                "echo 'APP=dev' > cfg.txt; ! env -i grep -Fq 'PYTHONPATH=src' cfg.txt",
                "echo 'APP=dev' > cfg.txt; ! env - grep -Fq 'PYTHONPATH=src' cfg.txt",
                'echo \'APP=dev\' > cfg.txt; ! env -i "grep" -Fq \'PYTHONPATH=src\' cfg.txt',
                "out=$(false && unset PYTHONPATH && echo LEAKED); test -z \"$out\"",
            ):
                self.assertEqual(_both({"v.txt": "CAND\n"}, cmd), (True, True), cmd)
            self.assertFalse((proj / "leak.txt").exists())

        # Gemini #1 + Astra #3 (Round 11): 4090-only never emits offline mbp-1m; Daily vision picks qwen4-3080 (not
        # heavy mistral5-3080); missing eligible vision returns unavailable=True; active multi-slot 4090 never swaps
        # for gvs5h-nano-audit or gvs5h-nano-swarm32k even when dec_node == "rtx4090"!
        from gvs5h_local.routing_core import normalize_cluster_state

        cat = presets.get_catalog()
        r3_up = {"available": True, "active_model": "qwen4-3080", "loaded": True, "slots_total": 2, "slots_active": 0}
        m5_up = {"ok": True, "ready": True, "vision": False, "active_model": "qwen4-m5-pro", "max_context": 1048576}
        r3_off, m5_off = {"available": False}, {"ok": False, "ready": False, "available": False}

        # 1. 4090-only cluster with blocked 4090 + explicit board -> NEVER offline mbp-1m!
        cl_4090_only_busy = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "mistral5-nano", "loaded": True, "slots_active": 1}, "rtx3080": r3_off, "m5pro": m5_off}},
            catalog=cat,
        )
        cls_b = router.classify_work_ps5("Fix foo.py. Use the board.", decision_fn=lambda *a, **k: {"work_type": "hard_reasoning"})
        r_d4090 = router.resolve_session_route("daily", cls_b, cl_4090_only_busy, has_verify_cmd=True)
        r_a4090 = router.resolve_session_route("auto", cls_b, cl_4090_only_busy, has_verify_cmd=True)
        self.assertNotEqual(r_d4090["solve_preset"], "mbp-1m", r_d4090)
        self.assertNotEqual(r_a4090["solve_preset"], "mbp-1m", r_a4090)

        # 2. Daily vision with blocked 4090 + 3080 online -> qwen4-3080 (NOT heavy mistral5-3080)!
        cl_dvis = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "deepseek-v4.1-flash", "loaded": True}, "rtx3080": r3_up, "m5pro": m5_up}},
            catalog=cat,
        )
        r_dvis = router.resolve_session_route("daily", {"work_type": "quick_chat"}, cl_dvis, needs_vision=True)
        self.assertEqual(r_dvis["orchestrator_model"], "qwen4-3080", r_dvis)
        self.assertFalse(r_dvis.get("unavailable"), r_dvis)

        # 3. No eligible vision node (3080 offline, M5 text-only, 4090 leased/protected/offline) -> unavailable=True!
        for mode_v, r4_spec, l_spec in (
            ("daily", {"available": True, "active_model": "mistral5-nano", "loaded": True}, {"l": {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "other"}}),
            ("daily", {"available": True, "active_model": "deepseek-v4.1-flash", "loaded": True}, None),
            ("daily", {"available": False}, None),
            ("auto", {"available": False}, None),
        ):
            mon_v = {"nodes": {"rtx4090": r4_spec, "rtx3080": r3_off, "m5pro": m5_up}}
            if l_spec:
                mon_v["leases"] = l_spec
            cl_v = normalize_cluster_state(mon_v, catalog=cat)
            rv_un = router.resolve_session_route(mode_v, {"work_type": "quick_chat"}, cl_v, needs_vision=True)
            self.assertEqual(rv_un.get("unavailable"), True, (mode_v, r4_spec, rv_un))

        # Round 12 (Opus blocker): A big screenshot costs ~1500 tokens, not its base64 length!
        big = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4_000_000}}]}]
        r3_only = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": r3_up, "m5pro": m5_up}}, catalog=cat)
        for mode_i in ("daily", "auto"):
            with mock.patch.object(acp_bridge, "_poll_cluster_availability", return_value=r3_only), mock.patch.object(acp_bridge, "_notify"):
                m_i, r_i, _ = acp_bridge._triage_prompt_route("r12-img", {"preset": mode_i, "messages": list(big)}, "What is this?", needs_vision=True)
            self.assertEqual((m_i, bool(r_i.get("unavailable"))), ("qwen4-3080", False), mode_i)

        # Round 12 (Astra #1): Folder names containing literal quotes never leak writes to the host!
        with tempfile.TemporaryDirectory(dir=os.environ["HOME"], prefix="gvs5h_r12q_") as qd:
            qbase = Path(qd).resolve()
            for qname in ("Sam's Project", 'My "New" Project'):
                qroot = qbase / qname
                qroot.mkdir(parents=True)
                (qroot / "report.txt").write_text("ORIGINAL\n", encoding="utf-8")
                (qroot / "status.txt").write_text("READY\n", encoding="utf-8")
                qfolder = f'"$HOME/{qbase.name}"/"' + qname.replace('"', r'\"') + '"'
                qcmd = f"grep -x READY {qfolder}/status.txt >{qfolder}/report.txt"
                qres = solver._evaluate_candidate(str(qroot), {"status.txt": "BROKEN\n"}, qcmd, 30, ["status.txt"])
                self.assertFalse(qres["passed"], (qname, qres))
                self.assertEqual((qroot / "report.txt").read_text(encoding="utf-8"), "ORIGINAL\n", qname)
            # Round 13 (Opus #2 + Astra #1 + Gemini #1): POSIX '\'', shlex.quote '"'"', backslashes, bash -c, and Cash$x
            for qname in ("Sam's Project", 'My "New" Project', "Cash$x"):
                qroot = qbase / qname
                qroot.mkdir(exist_ok=True)
                qs = str(qroot)
                for qf in (
                    shlex.quote(qs),
                    "'" + qs.replace("'", "'\\''") + "'",
                    re.sub(r"([^\w/.-])", r"\\\1", qs),
                    '"' + re.sub(r'(["$])', r"\\\1", qs) + '"',
                ):
                    qcmd = f"grep -x READY {qf}/status.txt > {qf}/report.txt"
                    for qc in (qcmd, "bash -c " + shlex.quote(qcmd)):
                        (qroot / "report.txt").write_text("ORIGINAL\n", encoding="utf-8")
                        for host_v, cand_v, want in (("NOPE\n", "READY\n", True), ("READY\n", "BROKEN\n", False)):
                            (qroot / "status.txt").write_text(host_v, encoding="utf-8")
                            qres = solver._evaluate_candidate(str(qroot), {"status.txt": cand_v}, qc, 30, ["status.txt"])
                            self.assertEqual(bool(qres["passed"]), want, (qc, qres))
                            self.assertEqual((qroot / "report.txt").read_text(encoding="utf-8"), "ORIGINAL\n", qc)

        # Round 13 (Gemini #3): env flag containing capital S preserves shim; unset PYTHONPATH preserves && / || precedence
        self.assertIn("PYTHONPATH=/SHIM", worker_agent._keep_pyshim_in_cmd("env -i --chdir=/Users/Sam/proj python3 t.py", "/SHIM"))
        self.assertIn("{ unset PYTHONPATH; export PYTHONPATH=/SHIM; }", worker_agent._keep_pyshim_in_cmd("false && unset PYTHONPATH && echo LEAKED", "/SHIM"))

        # Round 13 (Gemini #4 + Opus NB): live 3080 overlay never clobbers qwen4-3080 1M ctx; long Nano keeps 1M 3080
        for ov_slots, ov_ctx, want_ctx in ((8, 16384, 1048576), (4, 32768, 1048576), (1, 262144, 1048576), (2, 65536, 1048576)):
            cat_ov = cat.with_live_overlay(strata_3080_status={"loaded": True, "model": "qwen4-3080", "concurrency": {"serving": ov_slots}, "context": {"native": ov_ctx}})
            self.assertEqual(cat_ov.ctx_of("qwen4-3080"), want_ctx, (ov_slots, ov_ctx))
        r3_1m = {"rtx3080": {"available": True, "active_model": "qwen4-3080"}, "m5_pro": {"available": False}}
        for qchars in (100, 121000, 900000):
            self.assertEqual(router.pick_3080_orchestrator_model(r3_1m, "nano-solo", prompt_chars=qchars), "qwen4-3080", qchars)
        self.assertEqual(router.pick_3080_orchestrator_model(r3_1m, "gvs5h-nano-board", prompt_chars=200000), "qwen4-3080-256k")
        self.assertEqual(router.pick_3080_orchestrator_model(r3_1m, "gvs5h-nano-board", prompt_chars=900000), "qwen4-3080")

        # Round 14 (Opus #2): image + audit/Nano board never lands on offline 3080 or 16K/32K busy 3080; busy 3080 never evicts DeepSeek
        r4_h = {"available": True, "active_model": "qwen4-35b-a3b", "loaded": True}
        for r3x in (r3_off, {"available": True, "active_model": "qwen4-3080-micro", "profile": "micro", "loaded": True, "slots_active": 8, "vision": True}):
            cl_v2 = normalize_cluster_state({"nodes": {"rtx4090": r4_h, "rtx3080": r3x, "m5pro": m5_off}}, catalog=cat)
            for sp in ("gvs5h-nano-audit", "gvs5h-nano-board"):
                self.assertEqual(router.pick_3080_orchestrator_model(cl_v2, sp, prompt_chars=150000, needs_vision=True), "mistral5-nano-vision", (sp, r3x))
        cl_ds3 = normalize_cluster_state({"nodes": {"rtx4090": {"available": True, "active_model": "deepseek-v4.1-flash", "loaded": True, "slots_active": 1}, "rtx3080": r3x, "m5pro": m5_off}}, catalog=cat)
        self.assertEqual(router.pick_3080_orchestrator_model(cl_ds3, "gvs5h-overnight", prompt_chars=150000), "qwen4-3080")

        # Round 15 (Opus #1 + Gemini #3/#4 + Astra #3/#4/#5): 3080 catalogued busy queues/reuses; legacy/leased refuses;
        # normalize_backend_model rejects unknown profile="64k" even with n_ctx=0,slots=0; Daily shared home lease allows vision & board!
        self.assertIsNone(cat.normalize_backend_model("rtx3080", "qwen4-3080", profile="64k"))
        r3_only_base = {"rtx4090": {"available": False}, "m5pro": m5_off}
        for m3 in ("qwen4-3080", "qwen4-3080-256k", "qwen4-3080-swarm", "qwen4-3080-micro", "mistral5-3080"):
            n3 = {"available": True, "loaded": True, "active_model": m3, "profile": cat.profile_of(m3), "slots_active": 1}
            cl_q = normalize_cluster_state({"nodes": dict(r3_only_base, rtx3080=n3)}, catalog=cat)
            for md, wt in (("auto", "quick_chat"), ("auto", "single_code"), ("auto", "hard_reasoning"), ("auto", "bulk_batch"), ("daily", "single_code")):
                self.assertFalse(router.resolve_session_route(md, {"work_type": wt}, cl_q, prompt_chars=3000)["unavailable"], (m3, md, wt))
        n3_leg = {"available": True, "loaded": True, "active_model": "qwen4-3080", "profile": "64k", "n_ctx": 65536, "slots_total": 2, "slots_active": 1}
        cl_qleg = normalize_cluster_state({"nodes": dict(r3_only_base, rtx3080=n3_leg)}, catalog=cat)
        self.assertTrue(router.resolve_session_route("auto", {"work_type": "single_code"}, cl_qleg, prompt_chars=3000)["unavailable"])
        self.assertFalse(router._cluster_can_accept_mode("auto", cl_qleg))
        cl_d_home_lease = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "qwen4-35b-a3b"}, "rtx3080": r3_off, "m5pro": m5_up}, "leases": {"l1": {"node": "rtx4090", "profile": "home", "run_id": "other"}}},
            catalog=cat,
        )
        r_dv_hl = router.resolve_session_route("daily", {"work_type": "quick_chat"}, cl_d_home_lease, needs_vision=True)
        self.assertEqual((r_dv_hl["unavailable"], r_dv_hl["orchestrator_model"]), (False, "qwen4-35b-a3b"), r_dv_hl)
        r_db_hl = router.resolve_session_route("daily", {"work_type": "single_code", "board_explicit": "peer_board"}, cl_d_home_lease, has_verify_cmd=True)
        self.assertEqual((r_db_hl["unavailable"], r_db_hl["solve_preset"]), (False, "daily-board"), r_db_hl)

        # Round 16 (Opus/Gemini/Astra R15 blockers): env -S & quoted -C/--chdir=; idle foreign 3080 protection;
        # M5 leases & idle shared 3080 leases; missing-profile legacy 3080; context-aware warm 3080 reuse; explain_route PS5 skip!
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -i -C "sub dir" python3 t.py', "/SHIM"),
            'env -i -C "sub dir" PYTHONPATH=/SHIM python3 t.py',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -i --chdir="sub dir" python3 t.py', "/SHIM"),
            'env -i --chdir="sub dir" PYTHONPATH=/SHIM python3 t.py',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -iS "python3 t.py"', "/SHIM"),
            'env -iS "PYTHONPATH=/SHIM python3 t.py"',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -i -S"python3 t.py"', "/SHIM"),
            'env -i -S"PYTHONPATH=/SHIM python3 t.py"',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -S "-i python3 t.py"', "/SHIM"),
            'env -S "-i PYTHONPATH=/SHIM python3 t.py"',
        )
        self.assertEqual(cat.normalize_backend_model("rtx3080", "qwen4-3080-64k", profile=None, n_ctx=65536, slots=2), "qwen4-3080-64k")
        cl_for3 = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "custom-70b", "slots_active": 0}, "m5pro": m5_off}}, catalog=cat)
        self.assertFalse(router._cluster_can_accept_mode("auto", cl_for3))
        self.assertTrue(router.resolve_session_route("auto", {"work_type": "single_code"}, cl_for3)["unavailable"])
        cl_m5l = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": r3_off, "m5pro": m5_up}, "leases": {"lm5": {"node": "m5_pro", "profile": "1m", "run_id": "other"}}}, catalog=cat)
        self.assertFalse(router._cluster_can_accept_mode("auto", cl_m5l))
        self.assertTrue(router.resolve_session_route("auto", {"work_type": "single_code"}, cl_m5l)["unavailable"])
        cl_r3sh = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-swarm", "profile": "swarm", "slots_total": 4, "slots_active": 0}, "m5pro": m5_off}, "leases": {"l3": {"node": "rtx3080", "profile": "swarm", "run_id": "other"}}}, catalog=cat)
        r_sh = router.resolve_session_route("auto", {"work_type": "single_code"}, cl_r3sh, prompt_chars=3000)
        self.assertEqual((r_sh["unavailable"], r_sh["orchestrator_model"]), (False, "qwen4-3080-swarm"), r_sh)
        # Warm 16K micro / 32K swarm never accepts overflowing prompt_chars (queues for 1M instead)
        cl_mic = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-micro", "profile": "micro", "slots_total": 8, "slots_active": 1}, "m5pro": m5_off}}, catalog=cat)
        self.assertEqual(router.resolve_session_route("auto", {"work_type": "single_code"}, cl_mic, prompt_chars=46080)["orchestrator_model"], "qwen4-3080")
        cl_swm = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-swarm", "profile": "swarm", "slots_total": 4, "slots_active": 1}, "m5pro": m5_off}}, catalog=cat)
        self.assertEqual(router.resolve_session_route("auto", {"work_type": "quick_chat"}, cl_swm, prompt_chars=91000)["orchestrator_model"], "qwen4-3080")
        # explain_route skips PS5 when PS5 is offline
        cl_ps5_off = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": r3_up, "m5pro": m5_off, "ps5": {"ok": False}}}, catalog=cat)
        with mock.patch.object(router, "gateway_decision", side_effect=AssertionError("should not call PS5")):
            router.explain_route("Write V=1", mode="auto", cluster=cl_ps5_off)

        # Round 17 (Opus/Gemini/Astra R16 blockers): 4090 online+blocked queues on busy 3080; env -S quoted/spaces & -u "PYTHONPATH";
        # protected 4090 + shared 3080 lease batch never evicts 4090; warm 3080 sizing matches 2.2x packing budget; vision rejects foreign 3080 & oversized swarm!
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -i -S \'"/My Env/bin/python" t.py\'', "/SHIM"),
            'env -i -S \'PYTHONPATH=/SHIM "/My Env/bin/python" t.py\'',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -i -S "  python3 t.py"', "/SHIM"),
            'env -i -S "  PYTHONPATH=/SHIM python3 t.py"',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -u "PYTHONPATH" "/My Env/bin/python" t.py', "/SHIM"),
            'env -u "PYTHONPATH" PYTHONPATH=/SHIM "/My Env/bin/python" t.py',
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd('env -S \'-i --chdir="sub dir" python3 t.py\'', "/SHIM"),
            'env -S \'-i --chdir="sub dir" PYTHONPATH=/SHIM python3 t.py\'',
        )
        # Opus R16 Blocker: 4090 online & busy on DeepSeek + M5 offline + 3080 busy on micro/swarm + large context queues for 1M!
        for act3, prof3, pchars in (("qwen4-3080-micro", "micro", 61440), ("qwen4-3080-swarm", "swarm", 307200)):
            cl_q4090 = normalize_cluster_state(
                {"nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "deepseek-v4.1-flash", "slots_active": 1}, "rtx3080": {"available": True, "loaded": True, "active_model": act3, "profile": prof3, "slots_active": 1}, "m5pro": m5_off}},
                catalog=cat,
            )
            r_q4090 = router.resolve_session_route("auto", {"work_type": "single_code"}, cl_q4090, prompt_chars=pchars, has_verify_cmd=True)
            self.assertEqual((r_q4090["unavailable"], r_q4090["orchestrator_model"], r_q4090["solve_preset"]), (False, "qwen4-3080", "3080-only"), (act3, r_q4090))
        # Astra R16 #4: 79K CSV skips 32K swarm; 650K CSV skips 256K -> both queue for 1M!
        self.assertEqual(router.resolve_session_route("auto", {"work_type": "single_code"}, cl_swm, prompt_chars=79000)["orchestrator_model"], "qwen4-3080")
        cl_256 = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-256k", "profile": "256k", "slots_total": 1, "slots_active": 1}, "m5pro": m5_off}}, catalog=cat)
        self.assertEqual(router.resolve_session_route("auto", {"work_type": "single_code"}, cl_256, prompt_chars=650000)["orchestrator_model"], "qwen4-3080")
        # Gemini R16 #1 + Astra R16 #3a: protected 4090 DeepSeek + shared 3080 swarm lease picks 3080-swarm (never 3080-micro or 4090!)
        cl_ds_sh = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "deepseek-v4.1-flash"}, "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-swarm", "profile": "swarm", "slots_total": 4, "slots_active": 0}, "m5pro": m5_off}, "leases": {"l3": {"node": "rtx3080", "profile": "swarm", "run_id": "other"}}},
            catalog=cat,
        )
        r_dssh = router.resolve_session_route("auto", {"work_type": "bulk_batch"}, cl_ds_sh, prompt_chars=3000, task_count=3, worker_tools_off=True)
        self.assertEqual((r_dssh["unavailable"], r_dssh["batch_preset"]), (False, "3080-swarm"), r_dssh)
        # Gemini R16 #2 + Astra R16 #5: foreign 3080 and oversized swarm lease reject vision preflight with 0 PS5 calls
        cl_for3_v = normalize_cluster_state({"nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "custom-70b", "slots_active": 0, "vision": True}, "m5pro": m5_off, "ps5": {"ok": True}}}, catalog=cat)
        self.assertFalse(router._cluster_can_accept_mode("auto", cl_for3_v, needs_vision=True, prompt_chars=100))
        self.assertFalse(router._cluster_can_accept_mode("auto", cl_r3sh, needs_vision=True, prompt_chars=120000))

        # Round 14 (Gemini #1): resolve_board_policy respects active Auto 4090 profile on both single verified rescue and explicit board!
        cl_gsw_h = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "muse-glimmer-1.5-swarm", "profile": "muse-glimmer-1.5-swarm", "slots_total": 22, "slots_active": 1}, "rtx3080": r3_up, "m5pro": m5_up}},
            catalog=cat,
        )
        r_gsw1 = router.resolve_session_route("auto", {"work_type": "single_code", "wants_glimmer": True}, cl_gsw_h, has_verify_cmd=True, task_count=1)
        self.assertEqual(r_gsw1["board_policy"]["escalate_board_preset"], "gvs5h-offload", r_gsw1)
        r_gsw2 = router.resolve_session_route("auto", {"work_type": "single_code", "wants_glimmer": True, "board_explicit": "peer_board"}, cl_gsw_h, has_verify_cmd=True, task_count=1)
        self.assertEqual(r_gsw2["board_policy"]["board_preset"], "gvs5h-offload", r_gsw2)

        # Round 13 (Gemini #2 + Astra #3/#4): Daily vision offload over active Glimmer excludes 4090 (picks 3080, not offline mbp-1m);
        # Daily 4090-only leased/DeepSeek -> unavailable=True; Auto 4090-only busy-Nano bulk_batch -> nano-solo (no home swap)!
        cl_dvis_glim = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "muse-glimmer-1.5", "loaded": True, "slots_active": 1}, "rtx3080": dict(r3_up, vision=True), "m5pro": m5_off}},
            catalog=cat,
        )
        r_dvg = router.resolve_session_route("daily", {"work_type": "quick_chat"}, cl_dvis_glim, needs_vision=True)
        self.assertEqual((r_dvg["orchestrator_model"], r_dvg["solve_preset"], bool(r_dvg.get("unavailable"))), ("qwen4-3080", "3080-only", False), r_dvg)
        cl_d4090_ds = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "deepseek-v4.1-flash", "loaded": True}, "rtx3080": r3_off, "m5pro": m5_off}},
            catalog=cat,
        )
        self.assertTrue(router.resolve_session_route("daily", {"work_type": "single_code"}, cl_d4090_ds, has_verify_cmd=True).get("unavailable"))
        cl_a4090_nano = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "mistral5-nano", "loaded": True, "slots_active": 1}, "rtx3080": r3_off, "m5pro": m5_off}},
            catalog=cat,
        )
        r_ab_nano = router.resolve_session_route("auto", {"work_type": "bulk_batch"}, cl_a4090_nano, task_count=5)
        self.assertEqual(router._preset_4090_profile(r_ab_nano["batch_preset"]), "mistral5-nano", r_ab_nano)

        # Round 12 (Gemini #1 + Astra #3): Active multi-slot 4090 sub-profiles (home-batch, muse-glimmer-1.5-swarm)
        # NEVER swap to home/glimmer; Daily offloads over active non-home 4090 & refuses video on blocked 4090-only;
        # Vision respects active slots_active > 0 profiles on 4090 and 3080!
        for m4_act in ("qwen4-35b-a3b-batch", "muse-glimmer-1.5-swarm", "muse-glimmer-1.5"):
            cl_act = normalize_cluster_state(
                {"nodes": {"rtx4090": {"available": True, "active_model": m4_act, "loaded": True, "slots_active": 1, "profile": cat.profile_of(m4_act)}, "rtx3080": r3_off, "m5pro": m5_off}},
                catalog=cat,
            )
            for p_act in ("Do a whitebox audit of foo.py", "Use mistral 5 nano to fix foo.py. Use the board."):
                cl_p = router.classify_work_ps5(p_act, decision_fn=lambda *a, **k: {"work_type": "hard_reasoning"})
                rt_act = router.resolve_session_route("auto", cl_p, cl_act, has_verify_cmd=True)
                if not rt_act.get("unavailable"):
                    self.assertIn(router._preset_4090_profile(rt_act["solve_preset"]), (None, cat.profile_of(m4_act)), (m4_act, rt_act))
        cl_d_glim_busy = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "muse-glimmer-1.5", "loaded": True, "slots_active": 1}, "rtx3080": r3_up, "m5pro": m5_up}},
            catalog=cat,
        )
        r_d_glim = router.resolve_session_route("daily", {"work_type": "single_code"}, cl_d_glim_busy, has_verify_cmd=True)
        self.assertIsNone(router._preset_4090_profile(r_d_glim["solve_preset"]), r_d_glim)
        r_d_vid_blk = router.resolve_session_route("daily", {"work_type": "quick_chat"}, cl_4090_only_busy, needs_video=True)
        self.assertTrue(r_d_vid_blk.get("unavailable"), r_d_vid_blk)
        for m4_v, m3_v, v_chars, want_unavail in (
            ("qwen4-35b-a3b-batch", None, 100, True),
            ("muse-glimmer-1.5-swarm", None, 100, True),
            (None, "qwen4-3080-swarm", 100, False),
            (None, "qwen4-3080-swarm", 120000, True),
        ):
            def _gpu(mid):
                return {"available": bool(mid), "loaded": bool(mid), "active_model": mid, "slots_active": int(bool(mid)), "profile": cat.profile_of(mid) if mid else None}
            cl_vp = normalize_cluster_state(
                {"nodes": {"rtx4090": _gpu(m4_v), "rtx3080": dict(_gpu(m3_v), vision=bool(m3_v)), "m5pro": m5_off}},
                catalog=cat,
            )
            for mv in ("daily", "auto"):
                rvp = router.resolve_session_route(mv, {"work_type": "quick_chat"}, cl_vp, prompt_chars=v_chars, needs_vision=True)
                self.assertEqual(bool(rvp.get("unavailable")), want_unavail, (mv, m4_v, m3_v, v_chars, rvp))
                if not want_unavail:
                    self.assertEqual(cat.profile_of(rvp["orchestrator_model"]), "swarm", (mv, rvp))

        # 4. Active multi-slot 4090 (Glimmer/Qwen4 with slots_active=1) NEVER swapped for gvs5h-nano-audit or gvs5h-nano-swarm32k!
        cl_glim_busy = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "muse-glimmer-1.5", "loaded": True, "slots_active": 1}, "rtx3080": r3_off, "m5pro": m5_up}},
            catalog=cat,
        )
        cls_aud = router.classify_work_ps5("Do a whitebox audit of foo.py", decision_fn=lambda *a, **k: {"work_type": "hard_reasoning"})
        r_aud_g = router.resolve_session_route("auto", cls_aud, cl_glim_busy, has_verify_cmd=True)
        self.assertNotEqual(r_aud_g["solve_preset"], "gvs5h-nano-audit", r_aud_g)
        cl_qwen_busy_r3l = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "active_model": "qwen4-35b-a3b", "loaded": True, "slots_active": 1}, "rtx3080": {"available": True, "leased": True, "lease_profile": "64k", "active_model": "qwen4-3080", "loaded": True}, "m5pro": m5_up}},
            catalog=cat,
        )
        cls_nb = router.classify_work_ps5("Use mistral 5 nano to fix foo.py. Use the board.", decision_fn=lambda *a, **k: {"work_type": "hard_reasoning"})
        r_nb_q = router.resolve_session_route("auto", cls_nb, cl_qwen_busy_r3l, has_verify_cmd=True)
        self.assertNotEqual(r_nb_q["solve_preset"], "gvs5h-nano-swarm32k", r_nb_q)

        # Round 18 (Single-source-of-truth eligibility consolidation: Gemini R17 #1-#4 + Astra R17 #1-#6):
        # 1. Unused batch_preset failure never poisons single-turn route_unavailable; batch offload moves orch off DeepSeek!
        cl_ds_r3sw = normalize_cluster_state(
            {
                "nodes": {
                    "rtx4090": {"available": True, "loaded": True, "active_model": "deepseek-v4.1-flash", "slots_active": 0},
                    "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-swarm", "profile": "swarm", "n_ctx": 32768, "slots_total": 4, "slots_active": 0, "vision": True},
                    "m5pro": m5_off,
                },
                "leases": {"l3": {"node": "rtx3080", "profile": "swarm", "run_id": "other"}},
            },
            catalog=cat,
        )
        r_vis_single = router.resolve_session_route("auto", {"work_type": "quick_chat"}, cl_ds_r3sw, prompt_chars=75000, needs_vision=True)
        self.assertEqual((r_vis_single["unavailable"], r_vis_single["orchestrator_model"]), (False, "qwen4-3080-swarm"), r_vis_single)
        # Auto explicit peer_board on shared swarm lease must NOT emit conflicting micro-board-16k!
        r_brd_sw = router.resolve_session_route("auto", {"work_type": "single_code", "board_explicit": "peer_board"}, cl_ds_r3sw, prompt_chars=2000)
        self.assertNotEqual(r_brd_sw["solve_preset"], "micro-board-16k", r_brd_sw)
        # Batch with warm DeepSeek keeps DeepSeek protected in select_route and moves batch orch off 4090!
        cl_ds_r3_free = normalize_cluster_state(
            {"nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "deepseek-v4.1-flash", "slots_active": 0}, "rtx3080": r3_up, "m5pro": m5_off}},
            catalog=cat,
        )
        r_ds_batch = router.resolve_session_route("auto", {"work_type": "bulk_batch"}, cl_ds_r3_free, prompt_chars=4000, task_count=4)
        self.assertEqual((r_ds_batch["unavailable"], r_ds_batch["batch_preset"], cat.node_of(r_ds_batch["orchestrator_model"])), (False, "3080-swarm", "rtx3080"), r_ds_batch)
        # 2. pick_cross_family_auditor and plan_phase_topology respect 3080/M5 leases and clear rtx3080_profile when 3080 unusable!
        cl_ov_r3l = normalize_cluster_state(
            {
                "nodes": {
                    "rtx4090": {"available": True, "loaded": True, "active_model": "deepseek-v4.1-flash", "slots_active": 0},
                    "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080", "profile": "1m", "slots_total": 1, "slots_active": 0},
                    "m5pro": m5_up,
                },
                "leases": {"l3": {"node": "rtx3080", "profile": "1m", "run_id": "other"}},
            },
            catalog=cat,
        )
        aud = pick_cross_family_auditor(cat, "deepseek-v4.1-flash", 2000, cl_ov_r3l)
        self.assertEqual(aud, "qwen4-m5-pro", aud)
        topo = plan_phase_topology(
            cat,
            lead_model="deepseek-v4.1-flash",
            prompt_tokens=2000,
            cluster=cl_ov_r3l,
            worker_pool=["qwen4-m5-pro", "mistral5-3080"],
            test_board_pool=["qwen4-m5-pro"],
            auditor_model=aud,
            pin_3080_profile="mistral5",
        )
        self.assertIsNone(topo["rtx3080_profile"], topo)
        self.assertEqual(topo["worker_pool"], ["qwen4-m5-pro"], topo)
        # 3. _effective_pool filters 4090 lease-blocked models!
        cl_4090_gl = normalize_cluster_state(
            {
                "nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "muse-glimmer-1.5", "slots_active": 0}, "rtx3080": r3_off, "m5pro": m5_off},
                "leases": {"l4": {"node": "rtx4090", "profile": "muse-glimmer-1.5", "run_id": "other"}},
            },
            catalog=cat,
        )
        ep, _ = solver._effective_pool({"pool_models": ["qwen4-35b-a3b", "muse-glimmer-1.5"]}, cluster=cl_4090_gl)
        self.assertEqual(ep, ["muse-glimmer-1.5"], ep)
        # 4. Foreign 3080 model IDs (including namespaces, arbitrary suffixes, stems, and cross-node 4090 IDs) are strictly rejected!
        from gvs5h_local.routing_core import is_known_managed_3080_model_id
        for bad_mid, bad_arch in (
            ("custom-70b", "qwen3_moe"),
            ("custom-70b-1m", ""),
            ("mistral-small-24b", ""),
            ("experimental-qwen4-72b", ""),
            ("custom/qwen4-3080", ""),
            ("qwen4-3080-custom-72b", ""),
            ("mistral5-3080-finetune", ""),
            ("my-nemochonk-nano-finetune", "nemochonk"),
            ("mistral5-nano", ""),
        ):
            self.assertFalse(is_known_managed_3080_model_id(cat, bad_mid, bad_arch), (bad_mid, bad_arch))
            self.assertEqual(cat.normalize_backend_model("rtx3080", bad_mid, n_ctx=1048576, slots=1), bad_mid)
        for good_mid in ("qwen4-3080", "mistral5-3080", "qwen4-3080-64k", "qwen4-3080-legacy-2x65536"):
            self.assertTrue(is_known_managed_3080_model_id(cat, good_mid, ""), good_mid)
        # Wrong-node 3080 overlay (`mistral5-nano` reported on 3080) MUST NOT overwrite 4090 catalog entry!
        ov_wrong = cat.with_live_overlay(strata_3080_status={"loaded": True, "model": "mistral5-nano", "concurrency": {"serving": 4}, "context": {"native": 32768}})
        self.assertEqual((ov_wrong.ctx_of("mistral5-nano"), ov_wrong.slots_of("mistral5-nano")), (cat.ctx_of("mistral5-nano"), cat.slots_of("mistral5-nano")))
        # 5. Text prompt size pre-check in _cluster_can_accept_mode rejects oversized prompt on swarm-leased 3080-only cluster
        cl_r3sw_only = normalize_cluster_state(
            {
                "nodes": {"rtx4090": {"available": False}, "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-swarm", "profile": "swarm", "n_ctx": 32768, "slots_total": 4}, "m5pro": m5_off},
                "leases": {"l3": {"node": "rtx3080", "profile": "swarm", "run_id": "other"}},
            },
            catalog=cat,
        )
        self.assertFalse(router._cluster_can_accept_mode("auto", cl_r3sw_only, prompt_chars=200000))
        # 6. Opus R17 B2: Leased 4090 frontier lead is preserved by _pick_live_model so LeaseKeeper waits instead of downgrading!
        cl_4090_nano_leased = normalize_cluster_state(
            {
                "nodes": {"rtx4090": {"available": True, "loaded": True, "active_model": "mistral5-nano", "slots_active": 1}, "rtx3080": r3_up, "m5pro": m5_up},
                "leases": {"l4": {"node": "rtx4090", "profile": "mistral5-nano", "run_id": "other"}},
            },
            catalog=cat,
        )
        self.assertEqual(solver._pick_live_model("mistral5-nano", cl_4090_nano_leased), "mistral5-nano")
        self.assertEqual(solver._pick_live_model("deepseek-v4.1-flash", cl_4090_nano_leased), "deepseek-v4.1-flash")
        # 7. Opus R17 B3 / R18 N3: Oversized text solve with busy 4090 mistral5-nano-1m + shared 3080 swarm lease + M5 off is refused!
        cl_nano_r3sw = normalize_cluster_state(
            {
                "nodes": {
                    "rtx4090": {"available": True, "loaded": True, "active_model": "mistral5-nano-1m", "profile": "mistral5-nano-1m", "slots_active": 1},
                    "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-swarm", "profile": "swarm", "n_ctx": 32768, "slots_total": 4, "slots_active": 0},
                    "m5pro": m5_off,
                },
                "leases": {"l3": {"node": "rtx3080", "profile": "swarm", "run_id": "other"}},
            },
            catalog=cat,
        )
        r_ov_sw = router.resolve_session_route("auto", {"work_type": "single_code"}, cl_nano_r3sw, prompt_chars=110000)
        self.assertTrue(r_ov_sw.get("unavailable"), r_ov_sw)
        # 8. Paragraph-level thinking loop detection (Opus R19 B1 + Gemini R19 #3 + Astra R19 #7):
        # reasoning-only, >= 4 consecutive verbatim copies AND >= 2000 chars; answers (CSV / 0xFF padding) never truncated!
        para = "Wait, let me double check the RFC 5545 BYSETPOS interaction with BYWEEKNO when WKST is Sunday and COUNT is set.\n"
        self.assertIsNotNone(gateway.detect_repetition_loop("Intro thinking.\n" + para * 20, long_period=True))
        pad = "    " + ", ".join(["0xFF"] * 16) + ",\n"
        self.assertIsNone(gateway.detect_repetition_loop("const uint8_t pad[64] = {\n" + pad * 4, long_period=True))
        self.assertIsNone(gateway.detect_repetition_loop("const uint8_t pad[512] = {\n" + pad * 32))
        csv_row = ",ERROR,Connection to upstream service timed out before the response headers were received.\n"
        self.assertIsNone(gateway.detect_repetition_loop("east" + csv_row + "west" + csv_row + "north" + csv_row + "north" + csv_row, long_period=True))
        # 9. Opus R21 Blocker: discovered uncatalogued 4090 model keeps turn-2 session affinity and busy-slot explicit reuse!
        from gvs5h_local.routing_core import RouteRequest, inspect_request_media_and_tokens, select_route

        live_cat = cat.with_live_overlay(
            basalt_models=[{"id": "llama-4-scout-109b", "status": {"value": "loaded"}, "meta": {"n_ctx": 131072, "slots": 4}}]
        )
        fp_u = inspect_request_media_and_tokens([{"role": "user", "content": "now make it rhyme"}])
        for helpers_up in (True, False):
            cl_u_idle = normalize_cluster_state(
                {
                    "nodes": {
                        "rtx4090": {"available": True, "loaded": True, "active_model": "llama-4-scout-109b", "slots_total": 4, "slots_active": 0},
                        "rtx3080": r3_up if helpers_up else r3_off,
                        "m5pro": m5_up if helpers_up else m5_off,
                    }
                },
                catalog=live_cat,
            )
            dec_t2 = select_route(RouteRequest(footprint=fp_u, user_text="now make it rhyme", session_model="llama-4-scout-109b", allow_apex=True), live_cat, cl_u_idle)
            self.assertEqual(dec_t2.model, "llama-4-scout-109b", (helpers_up, dec_t2))
            cl_u_busy = normalize_cluster_state(
                {
                    "nodes": {
                        "rtx4090": {"available": True, "loaded": True, "active_model": "llama-4-scout-109b", "slots_total": 4, "slots_active": 1},
                        "rtx3080": r3_up if helpers_up else r3_off,
                        "m5pro": m5_up if helpers_up else m5_off,
                    }
                },
                catalog=live_cat,
            )
            dec_exp = select_route(RouteRequest(footprint=fp_u, user_text="Use llama-4-scout-109b to summarize", allow_apex=True), live_cat, cl_u_busy)
            self.assertEqual(dec_exp.model, "llama-4-scout-109b", (helpers_up, dec_exp))
        # 10. Gemini R21 #2 + Astra R21 #1 + Opus NB3: single-token -S, compound assignments, split -u, and --split-string='PYTHONPATH=...'
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd("""env -S'python' -c 'print("PYTHONPATH=foo")'""", "/SHIM"),
            """env -S'python' -c 'print("PYTHONPATH=foo")'""",
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd("""env -S'PYTHONPATH="src:vendor packages" python' -c 'print("unset PYTHONPATH")'""", "/SHIM"),
            """env -S'PYTHONPATH=/SHIM:"src:vendor packages" python' -c 'print("unset PYTHONPATH")'""",
        )
        self.assertEqual(
            worker_agent._keep_pyshim_in_cmd("""env --split-string='PYTHONPATH="a:b c" python -c "print(1)"'""", "/SHIM"),
            """env --split-string='PYTHONPATH=/SHIM:"a:b c" python -c "print(1)"'""",
        )
        # 11. Gemini R21 #1: promoted 1M batch outlier stays on qwen4-3080 across unverified runs and verified retries!
        with tempfile.TemporaryDirectory(prefix="gvs5h_r21_promo_") as ptd:
            (Path(ptd) / "out.py").write_text("x = 0\n", encoding="utf-8")
            cl_g3080 = normalize_cluster_state(
                {
                    "nodes": {
                        "rtx4090": {"available": False, "state": "gaming"},
                        "rtx3080": {"available": True, "loaded": True, "active_model": "qwen4-3080-micro", "profile": "micro", "n_ctx": 16384, "slots_total": 8, "slots_active": 0, "vision": True},
                        "m5pro": m5_off,
                    }
                },
                catalog=cat,
            )
            seen_m = []
            def _fake_retry_chat(model, msgs, **kw):
                seen_m.append(model)
                return "### FILE: out.py\n```python\nx = %d\n```\n### STATUS\nsolved" % (1 if len(seen_m) >= 2 else 0)
            with mock.patch.object(solver, "gateway_chat", side_effect=_fake_retry_chat), \
                 mock.patch.object(solver, "acquire_gateway_lease", return_value=None):
                solver.solve_task(
                    task="Solve: " + ("A" * 100006),
                    output_files=["out.py"],
                    workdir=ptd,
                    verify_cmd="grep -q 'x = 1' out.py",
                    preset="cascade-batch-32",
                    max_iters=2,
                    cluster_override=cl_g3080,
                    slot_model_override="qwen4-3080",
                )
            self.assertEqual(seen_m, ["qwen4-3080", "qwen4-3080"])
        # 12. Opus R22 Blocker: 300K item on an M5 swarm slot promotes to qwen4-m5-pro at 100% (0 silent truncation)!
        with tempfile.TemporaryDirectory(prefix="gvs5h_r22_m5_") as mtd:
            big_ctx = Path(mtd) / "big.txt"
            big_body = ("ROW_" + "X" * 95 + "\n") * 3000 + "TAIL_SENTINEL_R22\n"
            big_ctx.write_text(big_body, encoding="utf-8")
            (Path(mtd) / "out.py").write_text("x = 0\n", encoding="utf-8")
            cl_m5_sw = normalize_cluster_state(
                {
                    "nodes": {
                        "rtx4090": {"available": False, "state": "gaming"},
                        "rtx3080": r3_up,
                        "m5pro": m5_up,
                    }
                },
                catalog=cat,
            )
            seen_m5 = []
            def _capture_m5_chat(model, msgs, **kw):
                joined = "\n".join(str(m.get("content") or "") for m in msgs)
                seen_m5.append((model, "TAIL_SENTINEL_R22" in joined, len(joined)))
                return "### FILE: out.py\n```python\nx = 1\n```\n### STATUS\nsolved"
            with mock.patch.object(solver, "gateway_chat", side_effect=_capture_m5_chat), \
                 mock.patch.object(solver, "acquire_gateway_lease", return_value=None):
                bres = solver.solve_batch(
                    tasks=[{"task_id": "big300k", "task": "Read big.txt and update out.py", "context_files": ["big.txt"], "output_files": ["out.py"], "workdir": mtd}],
                    preset="offload-batch-32k",
                    max_parallel=1,
                    max_iters=1,
                    cluster_override=cl_m5_sw,
                )
            self.assertTrue(seen_m5 and seen_m5[0][1], f"300K item lost TAIL_SENTINEL_R22: {seen_m5} / {bres}")
            self.assertEqual(seen_m5[0][0], "qwen4-m5-pro", seen_m5)
        # 13. Astra R22/R23 #1 + Opus R22 NB3 / R23 blocker: open `-S` data (incl. escaped `\"`) and plain var literals stay untouched,
        # while stored executable commands (`make RUN="..."`, `eval "$C"`, `sh -c "$check"`, `env -S "$check"`) DO keep the shim!
        for lit_cmd in (
            """! env -S '-i grep -Fq PYTHONPATH=src config.txt'""",
            r"""! env -S "-i APP_NAME=\"My Project\" grep -Fq \"PYTHONPATH=src\" config.txt" """,
            r"""! env -S "-i APP_NAME=\"My Project\" grep -Fq \"unset PYTHONPATH\" config.txt" """,
            """x="PYTHONPATH=vendor packages"; ! grep -Fq "$x" config.txt""",
            """pattern="PYTHONPATH=. python -m pytest"; ! grep -Fq "$pattern" config.txt""",
            """pattern="PYTHONPATH=src"; ! env LC_ALL=C grep -Fq "$pattern" config.txt""",
            """pattern="PYTHONPATH=src"; ! env -i grep -Fq "$pattern" config.txt""",
            """pattern="PYTHONPATH=src"; ! env -S "grep -Fq" "$pattern" config.txt""",
            """pattern="PYTHONPATH=. python -m pytest"; ! env LC_ALL=C grep -Fq "$pattern" config.txt""",
            """pattern="PYTHONPATH=. python -m pytest"; ! env -S "grep -Fq" "$pattern" config.txt""",
            """pattern="PYTHONPATH=. python -m pytest"; ! LC_ALL=C grep -Fq "$pattern" config.txt""",
            """pattern="PYTHONPATH=. python -m pytest"; { grep -Fq "$pattern" config.txt; }""",
            """pattern="PYTHONPATH=. python -m pytest"; /usr/bin/grep -Fq "$pattern" config.txt""",
            """bash -c 'env -S "-i grep -Fq PYTHONPATH=src config.txt"'""",
            """bash -c "env -S '-i grep -Fq PYTHONPATH=src config.txt'" """,
            r"""sh -c '! env -S "-i APP_NAME=\"My Project\" grep -Fq \"unset PYTHONPATH\" config.txt"'""",
            """bash -c 'rg -S "foo|PYTHONPATH=src"'""",
            'rg -S "foo|PYTHONPATH=src" config.txt',
            "rg -S 'foo|PYTHONPATH=src' config.txt",
            'grep -E -S "(PYTHONPATH=src)" config.txt',
            'git log -S "foo|PYTHONPATH=src"',
            'rg -S "foo; unset PYTHONPATH" config.txt',
            """export check="PYTHONPATH=src"; check_cmd='! grep -Fq "$check" config.txt'; sh -c "$check_cmd" """,
            """bash -c 'x="PYTHONPATH=src"'""",
            """x+="PYTHONPATH=src" """,
            """a[0]="PYTHONPATH=src" """,
        ):
            got_lit = worker_agent._keep_pyshim_in_cmd(lit_cmd, "/SHIM")
            self.assertNotIn("PYTHONPATH=/SHIM:", got_lit, (lit_cmd, got_lit))
            self.assertNotIn("export PYTHONPATH=/SHIM", got_lit, (lit_cmd, got_lit))
        for exec_cmd in (
            'make test RUN="PYTHONPATH=. python tests/check.py"',
            'make test RUN="PYTHONPATH=. ./check"',
            'make test RUN="PYTHONPATH=. pytest; echo done"',
            r'make test RUN="PYTHONPATH=\"src:vendor\" python3 tests/check.py"',
            r'make test RUN="PYTHONPATH=. \"python3\" -c \"import app\""',
            'C="PYTHONPATH=. python tests/check.py"; eval "$C"',
            'C="PYTHONPATH=. ./check"; bash -euo pipefail -c "$C"',
            'C="PYTHONPATH=. ./check"; bash -lc "$C"',
            'C="PYTHONPATH=. ./check"; sh -c -- "$C"',
            'C="PYTHONPATH=. python tests/check.py"; bash -c "set -e; $C"',
            'C="PYTHONPATH=. python tests/check.py"; eval "cd / && $C"',
            'C="PYTHONPATH=. python tests/check.py"; echo "+ $C" && make test RUN="$C"',
            'C="PYTHONPATH=. python tests/check.py"; echo "$C" | sh',
            'C="PYTHONPATH=. python tests/check.py"; [ -n "$C" ] && bash -c "cd . && $C"',
            'export RUN="PYTHONPATH=. python tests/check.py"; [ -n "$RUN" ] && make test',
            'export RUN="PYTHONPATH=. python tests/check.py"; echo "Running: $RUN"; make test',
            'CMD="PYTHONPATH=. python t.py"; $CMD',
            'P="PYTHONPATH=."; env $P python tests/check.py',
            'P="PYTHONPATH=."; env -u FOO BAR=1 "$P" python tests/check.py',
            """P="PYTHONPATH=."; env LC_ALL="C D" "$P" python tests/check.py""",
            'P="PYTHONPATH=."; export "$P"; python tests/check.py',
            'P="PYTHONPATH=."; declare -x "$P"; python tests/check.py',
            'setting="PYTHONPATH=src"; env "$setting" printenv PYTHONPATH',
            """bash -c 'env -S "-i PYTHONPATH=. python t.py"'""",
            'check="PYTHONPATH=tests /venv/bin/python tests/test_ok.py"; sh -c "$check"',
            """check='PYTHONPATH=tests /venv/bin/python tests/test_ok.py'; env -S "$check" """,
            'echo "Checking Model-S" && PYTHONPATH=. python tests/check.py',
            'grep -q "Model-S" README.md && PYTHONPATH=other python tests/check.py',
            'echo "testing --split-string" && env -i python tests/check.py',
            'rg "-S" pat src/ && unset PYTHONPATH && python tests/check.py',
        ):
            got_ex = worker_agent._keep_pyshim_in_cmd(exec_cmd, "/SHIM")
            self.assertIn("/SHIM", got_ex, (exec_cmd, got_ex))


if __name__ == "__main__":
    unittest.main()
