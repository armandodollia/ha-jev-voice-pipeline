"""Unit tests for in-process SwarmBoard, wake-up loop, and swarm_board solver strategy."""

from __future__ import annotations

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import acp_bridge, board, presets, solver, worker_agent


class TestSwarmBoardPrimitives(unittest.TestCase):
    def test_post_read_cursor_redaction_mentions_and_journal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "board_journal.jsonl"
            b = board.SwarmBoard(
                task_id="t1",
                seats=["agent-1", "agent-2", "agent-3"],
                journal_path=jpath,
                max_posts_per_seat=3,
            )
            r1 = b.post_message(
                "agent-1",
                "Plan: check edge case. Secret sk-ant-1234567890abcdefghij and ghp_1234567890abcdefghij",
                kind="plan",
            )
            self.assertEqual(r1["id"], "m1")
            self.assertEqual(r1["posts_left"], 2)

            # agent-2 reads unread messages and replies mentioning @agent-1
            rd2 = b.read_messages("agent-2")
            self.assertEqual(rd2["count"], 1)
            self.assertIn("[redacted:api-key]", rd2["messages"][0]["text"])
            self.assertIn("[redacted:github-token]", rd2["messages"][0]["text"])
            self.assertNotIn("sk-ant-1234567890", rd2["messages"][0]["text"])

            # Second unread read returns 0; explicit since=0 returns full history
            self.assertEqual(b.read_messages("agent-2")["count"], 0)
            self.assertEqual(b.read_messages("agent-2", since=0)["count"], 1)

            r2 = b.post_message("agent-2", "@agent-1 tested n=0, fails division", kind="challenge", reply_to="m1")
            self.assertEqual(r2["mentions"], ["agent-1"])

            # agent-1 reads and replies
            rd1 = b.read_messages("agent-1")
            self.assertEqual(rd1["count"], 1)
            self.assertEqual(rd1["messages"][0]["seat"], "agent-2")
            b.post_message("agent-1", "@agent-2 confirmed, fixed guard for n=0", kind="check", reply_to="m2")

            m = b.metrics()
            self.assertEqual(m["total_messages"], 3)
            self.assertEqual(m["silent_agents"], 1)  # agent-3 never posted
            self.assertEqual(m["mentions_total"], 2)
            self.assertEqual(m["mentions_replied"], 1)
            self.assertGreaterEqual(m["cross_interactions"], 2)

            b.close("solved", winner="agent-1")
            events = board.read_board_journal(jpath)
            self.assertEqual(events[0]["type"], "open")
            self.assertEqual(events[-1]["type"], "close")
            self.assertEqual(events[-1]["winner"], "agent-1")

    def test_wait_for_message_wakes_on_peer_post(self) -> None:
        b = board.SwarmBoard(task_id="t_wait", seats=["agent-1", "agent-2"])

        def _delayed_post() -> None:
            time.sleep(0.12)
            b.post_message("agent-2", "Found off-by-one at line 14", kind="finding")

        t = threading.Thread(target=_delayed_post)
        t.start()
        try:
            res = b.wait_for_message("agent-1", timeout_s=2.0)
        finally:
            t.join(timeout=2.0)
            b.close("finished")

        self.assertTrue(res["woke"])
        self.assertEqual(res["reason"], "new_message")
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["messages"][0]["seat"], "agent-2")

    def test_smolswarm_3_axis_trajectory_filter(self) -> None:
        metrics = {"room_id": "r1", "cross_interactions": 2}
        good_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "ok"},
            {"role": "tool", "name": "post_message", "content": '{"id":"m1"}'},
        ]
        good = board.evaluate_smolswarm_trajectory(
            seat="agent-1",
            model="qwen4-35b-a3b",
            task_id="t1",
            messages=good_msgs,
            agent_passed=True,
            team_passed=True,
            board_metrics=metrics,
            seat_posts=2,
            saw_teammates=True,
            finish_reason="stop",
        )
        self.assertTrue(good["filter"]["keep"])

        # Silent agent fails collaboration axis even if correct
        silent = board.evaluate_smolswarm_trajectory(
            seat="agent-2",
            model="qwen4-35b-a3b",
            task_id="t1",
            messages=good_msgs,
            agent_passed=True,
            team_passed=True,
            board_metrics=metrics,
            seat_posts=0,
            saw_teammates=False,
            finish_reason="stop",
        )
        self.assertFalse(silent["filter"]["collaboration"])
        self.assertFalse(silent["filter"]["keep"])

        # Broken tool call fails quality axis
        bad_tool = board.evaluate_smolswarm_trajectory(
            seat="agent-3",
            model="qwen4-35b-a3b",
            task_id="t1",
            messages=good_msgs + [{"role": "tool", "name": "oops", "content": '{"error": "Unknown tool: oops"}'}],
            agent_passed=True,
            team_passed=True,
            board_metrics=metrics,
            seat_posts=1,
            saw_teammates=True,
            finish_reason="stop",
        )
        self.assertFalse(bad_tool["filter"]["quality"])
        self.assertFalse(bad_tool["filter"]["keep"])


class TestSwarmBoardWorkerAndSolver(unittest.TestCase):
    def test_worker_wake_prompt_fires_when_silent_and_attaches_board_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, tag="wake")
            b = board.SwarmBoard(task_id="twake", seats=["agent-1", "agent-2"])
            b.post_message("agent-2", "Plan: brute force", kind="plan")
            calls = {"n": 0}
            seen_tools: list[str] = []

            def fake_stream(model, messages, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    seen_tools.extend(t["function"]["name"] for t in (kwargs.get("tools") or []))
                    # Worker tries to finish silently on turn 1
                    return {
                        "content": "Done without talking.",
                        "tool_calls": [],
                        "finish_reason": "stop",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 40, "completion_tokens": 10},
                    }
                if calls["n"] == 2:
                    # Wake prompt must have been appended
                    self.assertIn("not posted", messages[-1]["content"].lower())
                    return {
                        "content": "",
                        "tool_calls": [
                            {"id": "tc1", "type": "function", "function": {"name": "read_messages", "arguments": "{}"}},
                            {
                                "id": "tc2",
                                "type": "function",
                                "function": {
                                    "name": "post_message",
                                    "arguments": json.dumps({"text": "@agent-2 verified!", "kind": "result"}),
                                },
                            },
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 60, "completion_tokens": 20},
                    }
                return {
                    "content": "Verified with teammate.",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 70, "completion_tokens": 12},
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream):
                    res = worker_agent.run_tool_worker(
                        sbx=sbx,
                        model="qwen4-35b-a3b",
                        system_prompt="sys",
                        user_prompt="solve",
                        tool_mode="python",
                        board=b,
                        seat="agent-1",
                        wake_prompt=solver.SWARM_BOARD_WAKE_PROMPT,
                        max_wakes=1,
                        capture_messages=True,
                    )
            finally:
                b.close("finished")
                sbx.cleanup()

            self.assertIn("run_python", seen_tools)
            self.assertIn("post_message", seen_tools)
            self.assertIn("read_messages", seen_tools)
            self.assertIn("wait_for_message", seen_tools)
            self.assertEqual(res["wakes_used"], 1)
            self.assertTrue(b.has_posted("agent-1"))
            self.assertGreaterEqual(len(res["messages"]), 5)

    def test_solve_task_home_board_collect_all_exports_journal_and_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            seat_turn: dict[str, int] = {}
            lock = threading.Lock()

            def fake_stream(model, messages, **kwargs):
                flow = (kwargs.get("headers") or {}).get("x-llm-flow-id", "")
                # flow format: gvs5h-<tid>:board:1.agent-N:rK
                seat = "agent-1"
                for tok in flow.split("."):
                    if tok.startswith("agent-"):
                        seat = tok.split(":")[0]
                        break
                with lock:
                    seat_turn[seat] = seat_turn.get(seat, 0) + 1
                    turn = seat_turn[seat]

                if turn == 1:
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"{seat}_1",
                                "type": "function",
                                "function": {
                                    "name": "post_message",
                                    "arguments": json.dumps({"text": f"{seat} plan: implement fib(n)", "kind": "plan"}),
                                },
                            },
                            {"id": f"{seat}_2", "type": "function", "function": {"name": "read_messages", "arguments": "{}"}},
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 100, "completion_tokens": 30},
                    }
                if turn == 2:
                    # agent-1 writes buggy code; agent-2/3/4 write passing code and mention @agent-1
                    code = "def fib(n):\n    return 0\n" if seat == "agent-1" else (
                        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
                    )
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"{seat}_3",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({"path": "fib.py", "content": code})},
                            },
                            {"id": f"{seat}_4", "type": "function", "function": {"name": "read_messages", "arguments": "{}"}},
                            {
                                "id": f"{seat}_5",
                                "type": "function",
                                "function": {
                                    "name": "post_message",
                                    "arguments": json.dumps({"text": f"@agent-1 wrote fib.py in {seat}", "kind": "result"}),
                                },
                            },
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 140, "completion_tokens": 45},
                    }
                return {
                    "content": f"{seat} finished.",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 160, "completion_tokens": 15},
                }

            cluster = {
                "rtx4090": {"available": True, "state": "idle_unloaded"},
                "rtx3080": {"available": True, "state": "idle_unloaded"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 55, "splash_safe_lanes": 1},
                "ps5": {"available": True, "state": "available"},
            }
            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_SWARM_BOARD_COLLECT_ALL": "1"}), \
                 mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream):
                res = solver.solve_task(
                    task="Implement fib(n) in fib.py",
                    workdir=td,
                    preset="daily-board",
                    output_files=["fib.py"],
                    verify_cmd=f'{sys.executable} -c "import fib; assert fib.fib(10) == 55"',
                    max_iters=1,
                    task_id="ut_board",
                    cluster_override=cluster,
                    tool_mode="standard",
                )

            self.assertTrue(res["passed"])
            self.assertEqual(res["files_written"], ["fib.py"])
            self.assertIn("board", res)
            binfo = res["board"]
            self.assertEqual(binfo["team_size"], 4)
            self.assertEqual(binfo["agents_passed"], 3)
            self.assertEqual(binfo["silent_agents"], 0)
            self.assertGreaterEqual(binfo["total_messages"], 8)
            self.assertTrue(Path(binfo["journal_path"]).exists())
            self.assertTrue(Path(binfo["trajectories_path"]).exists())
            traj_lines = [json.loads(ln) for ln in Path(binfo["trajectories_path"]).read_text().splitlines() if ln.strip()]
            self.assertEqual(len(traj_lines), 4)
            self.assertGreaterEqual(binfo["trajectories_kept"], 2)

    def test_board_presets_registered_and_acp_model_mapping(self) -> None:
        with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}):
            all_p = presets.list_presets()
            for name in ("daily-board", "swarm-board-32k", "micro-board-16k"):
                self.assertIn(name, all_p)
                self.assertEqual(all_p[name]["engine"], "swarm_board")
            self.assertEqual(acp_bridge.orchestrator_model_for_preset("daily-board"), "qwen4-35b-a3b")
            self.assertEqual(acp_bridge.orchestrator_model_for_preset("swarm-board-32k"), "qwen4-35b-a3b-swarm-32k")
            self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-swarm32k"), "qwen4-3080-swarm")
            self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-audit"), "qwen4-3080-swarm")
            self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-daily"), "qwen4-35b-a3b")
            self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-offload"), "qwen4-m5-pro")
            route = presets.build_role_route("qwen4-35b-a3b", "xhigh", "worker", 40960)
            self.assertEqual(route["reasoning_effort"], "xhigh")
            self.assertEqual(route["reasoning_budget_tokens"], 24576)
            self.assertEqual(route["max_tokens"], 40960)

    def test_shared_file_shelf_save_as_round_ledger_and_ps5_coach(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "board_journal.jsonl"
            b = board.SwarmBoard(task_id="tshelf", seats=["agent-1", "agent-2"], journal_path=jpath)
            try:
                sh = b.share_file("agent-2", "edge_tests.py", "assert 1 + 1 == 2\n", note="edge cases")
                self.assertEqual(sh["ref"], "agent-2/edge_tests.py")
                self.assertEqual(b.list_shared_files()["count"], 1)

                # Worker agent-1 pulls agent-2's shared test into its own sandbox via read_shared_file(save_as=...)
                sbx = worker_agent.WorkerSandbox(td, tag="sh1")
                calls = {"n": 0}

                def fake_stream(model, messages, **kwargs):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "sh_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_shared_file",
                                        "arguments": json.dumps({"ref": "agent-2/edge_tests.py", "save_as": "_peer_tests.py"}),
                                    },
                                }
                            ],
                            "finish_reason": "tool_calls",
                            "cancelled": False,
                            "usage": {"prompt_tokens": 30, "completion_tokens": 10},
                        }
                    return {
                        "content": "Pulled and checked peer test.",
                        "tool_calls": [],
                        "finish_reason": "stop",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 40, "completion_tokens": 10},
                    }

                try:
                    with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream):
                        worker_agent.run_tool_worker(
                            sbx=sbx,
                            model="qwen4-35b-a3b",
                            system_prompt="sys",
                            user_prompt="check shared",
                            tool_mode="standard",
                            board=b,
                            seat="agent-1",
                            max_wakes=0,
                        )
                    self.assertTrue((sbx.root / "_peer_tests.py").exists())
                    self.assertIn("assert 1 + 1 == 2", (sbx.root / "_peer_tests.py").read_text(encoding="utf-8"))
                finally:
                    sbx.cleanup()

                # Round snapshot + GVS5H ledger handoff
                refs = b.snapshot_round(
                    1,
                    [{"seat": "agent-1", "model": "qwen4-35b-a3b", "files": {"sol.py": "X = 1\n"}, "verify": {"passed": False, "returncode": 1, "output": "AssertionError"}}],
                )
                self.assertEqual(refs, ["round_1/agent-1/sol.py"])
                ledger = b.build_round_ledger(
                    1,
                    [{"seat": "agent-1", "model": "qwen4-35b-a3b", "files": {"sol.py": "X = 1\n"}, "verify": {"passed": False, "returncode": 1, "output": "AssertionError"}}],
                )
                self.assertIn("round_1/agent-1/sol.py", ledger)

                # PS5 jev-decision mid-run coach uses pure-enum schema and posts directive onto board
                ws = solver.LedgerWorkspace(Path(td) / "ws", "tcoach")
                seen_schemas: list[dict] = []

                def fake_decision(instructions, contexts, schema, **kwargs):
                    seen_schemas.append(schema)
                    if "winner_seat" in schema.get("properties", {}):
                        return {"winner_seat": "agent-2"}
                    return {"action": "diversify_and_test", "target_seat": "agent-2"}

                with mock.patch.object(solver, "gateway_decision", side_effect=fake_decision):
                    ev = solver._coach_board_with_decision(ws, b, ["agent-1", "agent-2"], trigger="initial_plans")
                    picked = solver._pick_board_winner_with_decision(
                        ws,
                        b,
                        [
                            {"seat": "agent-1", "model": "mistral5-nano", "files": {"sol.py": "X = 1\n"}, "notes": "passed smoke"},
                            {"seat": "agent-2", "model": "qwen4-m5-pro", "files": {"sol.py": "X = 2\n"}, "notes": "ran shared edge tests"},
                        ],
                    )
                self.assertEqual(ev["action"], "diversify_and_test")
                self.assertIn("share_file", b.compact_digest())
                self.assertEqual(picked, "agent-2")
                # Every property sent to PS5LM /v1/decision must declare an enum (no free-text strings)
                self.assertEqual(len(seen_schemas), 2)
                for sch in seen_schemas:
                    for prop in sch["properties"].values():
                        self.assertIn("enum", prop)
            finally:
                b.close("finished")

    def test_peer_cross_tests_catch_hard_and_soft_failures_and_rank_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "board_journal.jsonl"
            b = board.SwarmBoard(task_id="tcross", seats=["agent-1", "agent-2", "agent-3"], journal_path=jpath)
            try:
                # Peer 1 shares an assertion-based test (exit != 0 on bug)
                b.share_file(
                    "agent-2",
                    "edge_tests.py",
                    "import calc\nassert calc.add(2, 3) == 5\nassert calc.add(-1, 1) == 0\n",
                )
                # Peer 2 shares a soft-FAIL script that prints FAILS: 1 and exits 0 (like real LLM scripts)
                b.share_file(
                    "agent-3",
                    "spec_check.py",
                    "import calc\nfails = 0 if calc.add(0, 0) == 0 and calc.add(10, -3) == 7 else 1\n"
                    "if fails:\n    print('FAILS: 1')\nelse:\n    print('FAILS: 0')\n",
                )
                # Non-test output file and broken syntax script should both be ignored
                b.share_file("agent-1", "calc.py", "def add(a, b): return a + b\n")
                b.share_file("agent-3", "broken_test.py", "def oops(:\n")

                passing = [
                    {
                        "seat": "agent-1",
                        "branch": 1,
                        "model": "qwen4-35b-a3b",
                        "files": {"calc.py": "def add(a, b):\n    return abs(a) + abs(b)\n"},
                    },
                    {
                        "seat": "agent-2",
                        "branch": 2,
                        "model": "qwen4-35b-a3b",
                        "files": {"calc.py": "def add(a, b):\n    return a + b\n"},
                    },
                ]
                xt = solver._evaluate_peer_cross_tests(td, b, passing, ["calc.py"])
                self.assertEqual(xt["valid_scripts"], 2)
                self.assertEqual(passing[0]["peer_cross"]["passed"], 0)
                self.assertEqual(len(passing[0]["peer_cross"]["failed_refs"]), 2)
                self.assertEqual(passing[1]["peer_cross"]["passed"], 2)
                self.assertEqual(passing[1]["peer_cross"]["failed_refs"], [])
            finally:
                b.close("finished")

    def test_faithful_gvs5h_manager_decides_done_audits_after_smoke_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr_calls = {"n": 0}
            wrk_calls = {"n": 0}

            def fake_chat(model, messages, **kwargs):
                sys_txt = messages[0]["content"] if messages else ""
                if "write a tight strategy" in sys_txt.lower():
                    return "### PLAN\nImplement f(x) then audit edge cases.\n### TASKS\n- [todo] implement\n- [todo] audit edge cases"
                if "first worker" in sys_txt.lower():
                    return "### NOTES\nWatch negative inputs.\n### NEXT\n- implement\n- test negatives"
                if "primary manager coordinating" in sys_txt.lower():
                    mgr_calls["n"] += 1
                    if mgr_calls["n"] == 1:
                        return "### STATUS\ncontinue\n### NEXT\nImplement f.py\n### TASKS\n- [todo] implement\n- [todo] audit"
                    if mgr_calls["n"] == 2:
                        return "### STATUS\ncontinue\n### NEXT\nAudit negative inputs and fix f.py\n### TASKS\n- [done] implement\n- [todo] audit"
                    return "### STATUS\ndone\n### NEXT\n\n### TASKS\n- [done] implement\n- [done] audit"
                wrk_calls["n"] += 1
                code = "def f(x): return abs(x)\n" if wrk_calls["n"] == 1 else "def f(x): return x\n"
                return f"### FILE: f.py\n```python\n{code}```\n### NOTES\nRound {wrk_calls['n']}\n### STATUS\nsolved"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "tight_2", "focus_mode": "edge_cases", "verdict": "accept_lead"}), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", return_value={"answer": "done", "files": {}, "notes": "", "cancelled": False}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Implement identity f(x) in f.py",
                    workdir=td,
                    preset="gvs5h-daily",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 5"',
                    task_id="ut_gvs5h_faithful",
                )
            self.assertTrue(res["passed"])
            self.assertEqual(mgr_calls["n"], 2)
            self.assertEqual(wrk_calls["n"], 2)
            # Round 2 audit fixed the bug that Round 1 smoke missed!
            self.assertIn("return x", (Path(td) / "f.py").read_text(encoding="utf-8"))

    def test_hybrid_test_board_ps5_config_and_triage_pure_enum_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = solver.LedgerWorkspace(Path(td) / "ws", "thybrid")
            seen_schemas: list[dict] = []

            def fake_dec(instructions, contexts, schema, **kwargs):
                seen_schemas.append(schema)
                if "fanout_tier" in schema.get("properties", {}):
                    return {"fanout_tier": "wide_4", "focus_mode": "spec_slices"}
                return {"verdict": "audit_with_lead"}

            with mock.patch.object(solver, "gateway_decision", side_effect=fake_dec):
                cfg = solver._configure_test_board_with_decision(ws, "Implement RFC 9535 JSONPath", 5)
                verdict = solver._triage_test_board_with_decision(ws, 3, 4, ["[tester-1/parser_syntax_tests.py] AssertionError"])
            self.assertEqual(cfg["active_peers"], 4)
            self.assertEqual(verdict, "audit_with_lead")
            self.assertEqual(len(seen_schemas), 2)
            for sch in seen_schemas:
                for prop in sch["properties"].values():
                    self.assertIn("enum", prop)
            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}):
                all_p = presets.list_presets()
                self.assertEqual(len(all_p["gvs5h-nano-board"]["test_board_pool"]), 2)
                self.assertEqual(len(all_p["gvs5h-nano-swarm32k"]["test_board_pool"]), 5)

    def test_lead_only_winners_blocks_35b_preempting_frontier_lead(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def fake_stream(model, messages, **kwargs):
                flow = (kwargs.get("headers") or {}).get("x-llm-flow-id", "")
                seat = "agent-1"
                for tok in flow.split("."):
                    if tok.startswith("agent-"):
                        seat = tok.split(":")[0]
                        break
                # 35B seat writes weak smoke-only code; frontier lead writes exact code
                code = "def f(x): return 10\n" if seat in ("agent-2", "agent-3") else "def f(x): return x * 2\n"
                if len(messages) <= 2:
                    return {
                        "content": "",
                        "tool_calls": [
                            {"id": f"{seat}_w", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "f.py", "content": code})}},
                            {"id": f"{seat}_m", "type": "function", "function": {"name": "post_message", "arguments": json.dumps({"text": f"{seat} done", "kind": "result"})}},
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    }
                return {"content": "done", "tool_calls": [], "finish_reason": "stop", "cancelled": False, "usage": {"prompt_tokens": 50, "completion_tokens": 10}}

            cluster = {
                "rtx4090": {"available": True, "state": "available"},
                "rtx3080": {"available": True, "state": "available"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 55, "splash_safe_lanes": 1},
                "ps5": {"available": True, "state": "available"},
            }
            custom_board = {
                "slot_4090": "mistral5-nano",
                "engine": "swarm_board",
                "pool_models": ["mistral5-nano", "qwen4-m5-pro", "qwen4-3080-256k"],
                "lead_only_winners": True,
                "max_parallel": 1,
                "parallel_workers": 3,
                "gate_model": None,
                "coach_model": "jev-decision",
                "decision_model": "jev-decision",
                "require_peer_check": True,
                "peer_check_grace_s": 5,
                "collect_tail_grace_s": 5,
                "lead_effort": "xhigh",
                "wrk_effort": "high",
                "max_tool_rounds": 0,
                "max_wakes": 1,
                "board_max_iters": 1,
                "cutoff_model": "mistral5-nano",
                "uses_m5": True,
                "max_tokens": 40960,
            }
            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_SWARM_BOARD_COLLECT_ALL": "1"}), \
                 mock.patch.object(solver, "get_preset", return_value=("custom-nano-board", custom_board)), \
                 mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(solver, "gateway_decision", return_value={"winner_seat": "agent-1"}):
                res = solver.solve_task(
                    task="Implement f(x) = x * 2 in f.py",
                    workdir=td,
                    preset="custom-nano-board",
                    output_files=["f.py"],
                    verify_cmd=f'{sys.executable} -c "import f; assert f.f(5) == 10"',
                    max_iters=1,
                    task_id="ut_lead_only",
                    cluster_override=cluster,
                    tool_mode="standard",
                )
            self.assertTrue(res["passed"])
            self.assertEqual(res["board"]["winner_seat"], "agent-1")
            self.assertIn("x * 2", (Path(td) / "f.py").read_text(encoding="utf-8"))

    def test_frontier_long_context_presets_and_nano_routing(self) -> None:
        from gvs5h_local import acp_bridge, router

        self.assertTrue(router.is_4090_model("mistral5-nano"))
        self.assertTrue(router.is_4090_model("mistral5-nano-vision"))
        self.assertEqual(router.tier_for_4090_model("mistral5-nano"), "apex")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-swarm32k"), "qwen4-3080-swarm")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-audit"), "qwen4-3080-swarm")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-qwen4-256k-board"), "qwen4-35b-a3b")
        with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}):
            cfg = presets.load_config()
            self.assertEqual(cfg["model_ctx"]["mistral5-nano"], 524288)
            self.assertEqual(cfg["model_ctx"]["mistral5-nano-1m"], 1048576)
            self.assertEqual(cfg["model_ctx"]["mistral5-nano-vision"], 262144)
            all_p = cfg["presets"]
            na = all_p["gvs5h-nano-audit"]
            self.assertEqual(na["engine"], "multiagent")
            self.assertEqual(na["model"], "mistral5-nano")
            self.assertEqual(na["auditor_model"], "qwen4-m5-pro")
            q256 = all_p["gvs5h-qwen4-256k-board"]
            self.assertEqual(q256["engine"], "multiagent")
            self.assertTrue(q256["manager_decides_done"])
            self.assertEqual(q256["test_board_pool"], ["qwen4-35b-a3b", "qwen4-m5-pro", "qwen4-3080-256k"])


if __name__ == "__main__":
    unittest.main()
