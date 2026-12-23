"""Unit tests for gvs5h_local (parser, path safety, verify loop, cascade gate, batch pool, MCP server)."""

from __future__ import annotations

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import presets, solver


class TestParsingAndSafety(unittest.TestCase):
    def test_parse_multi_file_blocks(self) -> None:
        reply = """<think>planning...</think>
### FILE: rebuild/module_b/gap.S
```asm
.syntax unified
nop
```
### FILE: scripts/verify_gap.py
```python
print("ok")
```
### NOTES
Matched stock bytes.
### STATUS
solved
"""
        files = solver.parse_file_blocks(reply, ["rebuild/module_b/gap.S", "scripts/verify_gap.py"])
        self.assertEqual(sorted(files.keys()), ["rebuild/module_b/gap.S", "scripts/verify_gap.py"])
        self.assertIn(".syntax unified", files["rebuild/module_b/gap.S"])
        self.assertIn('print("ok")', files["scripts/verify_gap.py"])

    def test_parse_single_file_code_fallback(self) -> None:
        reply = "### CODE\n```python\ndef add(a, b):\n    return a + b\n```\n### STATUS\nsolved\n"
        files = solver.parse_file_blocks(reply, ["math_util.py"])
        self.assertEqual(list(files.keys()), ["math_util.py"])
        self.assertIn("return a + b", files["math_util.py"])

    def test_reject_path_traversal_and_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                solver.validate_target_path(td, "../escape.py")
            with self.assertRaises(ValueError):
                solver.validate_target_path(td, ".git/config")
            ok = solver.validate_target_path(td, "sub/ok.py")
            self.assertTrue(str(ok).endswith("sub/ok.py"))


class TestSolverLoops(unittest.TestCase):
    def test_multiagent_retry_until_verify_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            responses = [
                # primary_plan
                "### PLAN\nWrite add(a,b).\n### TASKS\n- Write add.py",
                # ideation
                "### NOTES\nHandle negative numbers.\n### NEXT\n- Implement add",
                # primary_manage iter 1
                json.dumps({"status": "continue", "next": "Write add.py", "tasks": [{"status": "todo", "desc": "Write add.py"}]}),
                # worker 1 (buggy on purpose)
                "### FILE: add.py\n```python\ndef add(a, b):\n    return a - b\n```\n### NOTES\nFirst try\n### STATUS\nprogress",
                # primary_manage iter 2
                json.dumps({"status": "continue", "next": "Fix subtraction to addition", "tasks": [{"status": "todo", "desc": "Fix add.py"}]}),
                # worker 2 (fixed)
                "### FILE: add.py\n```python\ndef add(a, b):\n    return a + b\n```\n### NOTES\nFixed bug\n### STATUS\nsolved",
            ]
            call_iter = iter(responses)

            def fake_chat(*args, **kwargs):
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 50, "prompt_tokens": 100, "finish_reason": "stop", "elapsed_s": 0.1})
                return next(call_iter)

            with mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "multiagent_standard"}), \
                 mock.patch.object(solver, "check_mac_resources", return_value=(True, {"free_pct": 60})):
                res = solver.solve_task(
                    task="Implement add(a, b) in add.py",
                    workdir=td,
                    preset="apex-multi",
                    output_files=["add.py"],
                    verify_cmd=f'{sys.executable} -c "import add; assert add.add(2, 3) == 5"',
                    max_iters=3,
                    task_id="ut_retry",
                )
            self.assertTrue(res["passed"])
            self.assertEqual(res["files_written"], ["add.py"])
            self.assertIn("a + b", (Path(td) / "add.py").read_text())

    def test_failed_run_restores_original_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mod.py"
            p.write_text("ORIG = 1\n")

            def fake_chat(*args, **kwargs):
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 20, "prompt_tokens": 40, "finish_reason": "stop"})
                return "### FILE: mod.py\n```python\nORIG = 999\n```\n### STATUS\nprogress"

            with mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "multiagent_standard"}):
                res = solver.solve_task(
                    task="Set ORIG = 2",
                    workdir=td,
                    preset="mbp-1m",
                    output_files=["mod.py"],
                    verify_cmd=f'{sys.executable} -c "import mod; assert mod.ORIG == 2"',
                    max_iters=1,
                    apply_on_pass_only=True,
                    task_id="ut_rollback",
                    cluster_override={"m5_pro": {"available": True, "state": "available"}, "rtx4090": {"available": False}, "rtx3080": {"available": False}, "ps5": {"available": False}},
                )
            self.assertFalse(res["passed"])
            self.assertEqual(p.read_text(), "ORIG = 1\n")
            self.assertEqual(res["files_written"], [])
            # Best candidate still archived in artifact_dir
            cand = Path(res["artifact_dir"]) / "best_candidate" / "mod.py"
            self.assertTrue(cand.exists())

    def test_cascade_batch_with_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "batch.jsonl")

            def fake_decision(*args, **kwargs):
                return {"decisions": [{"tier": "fast_single"}]}

            def fake_chat(model, messages, **kwargs):
                user_msg = messages[-1]["content"]
                val = "10" if "a.py" in user_msg else "20"
                fname = "a.py" if "a.py" in user_msg else "b.py"
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 30, "prompt_tokens": 60, "finish_reason": "stop"})
                return f"### FILE: {fname}\n```python\nVAL = {val}\n```\n### STATUS\nsolved"

            tasks = [
                {
                    "id": "t1",
                    "task": "Write VAL=10 in a.py",
                    "output_files": ["a.py"],
                    "verify_cmd": f'{sys.executable} -c "import a; assert a.VAL == 10"',
                },
                {
                    "id": "t2",
                    "task": "Write VAL=20 in b.py",
                    "output_files": ["b.py"],
                    "verify_cmd": f'{sys.executable} -c "import b; assert b.VAL == 20"',
                },
            ]

            with mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", side_effect=fake_decision), \
                 mock.patch.object(solver, "check_mac_resources", return_value=(True, {"free_pct": 60})):
                res1 = solver.solve_batch(tasks=tasks, preset="cascade-8", default_workdir=td, checkpoint_file=ckpt)
                self.assertEqual(res1["passed"], 2)
                self.assertEqual(res1["resumed_from_checkpoint"], 0)
                # Second run should resume both from checkpoint with zero LLM calls
                res2 = solver.solve_batch(tasks=tasks, preset="cascade-8", default_workdir=td, checkpoint_file=ckpt)
                self.assertEqual(res2["passed"], 2)
                self.assertEqual(res2["resumed_from_checkpoint"], 2)

    def test_all_presets_valid(self) -> None:
        all_p = presets.list_presets()
        expected = (
            "nano-solo",
            "gvs5h-nano-swarm32k",
            "gvs5h-nano-board",
            "gvs5h-nano-audit",
            "gvs5h-overnight",
            "glimmer-solo",
            "gvs5h-glimmer-board",
            "cascade-glimmer-8",
            "cascade-glimmer-22",
            "home-race",
            "apex-multi",
            "gvs5h-qwen4-256k-board",
            "swarm-board-32k",
            "cascade-fast-22",
            "cascade-batch-32",
            "cascade-32",
            "cascade-28-32k",
            "cascade-8",
            "daily",
            "daily-batch",
            "daily-race",
            "gvs5h-daily",
            "gvs5h-daily-256k",
            "daily-board",
            "gvs5h-offload",
            "gvs5h-offload-nano",
            "nano-3080-solo",
            "offload-batch-16k",
            "offload-batch-32k",
            "offload-batch-64k",
            "3080-micro",
            "3080-swarm",
            "3080-only",
            "micro-board-16k",
            "mbp-1m",
        )
        self.assertEqual(set(all_p.keys()), set(expected))
        self.assertEqual(all_p["cascade-fast-22"]["max_parallel"], 31)
        self.assertEqual(all_p["cascade-28-32k"]["max_parallel"], 27)
        self.assertEqual(all_p["cascade-8"]["max_parallel"], 7)
        self.assertEqual(all_p["nano-solo"]["fallback_preset"], "gvs5h-nano-swarm32k")
        self.assertEqual(all_p["gvs5h-nano-audit"]["auditor_model"], "qwen4-m5-pro")
        self.assertEqual(all_p["gvs5h-nano-audit"]["auditor_policy"], "cross_family")
        self.assertEqual(all_p["3080-only"]["max_parallel"], 2)
        self.assertEqual(all_p["3080-only"]["pool_models"], ["qwen4-3080", "qwen4-3080"])
        self.assertEqual(all_p["3080-swarm"]["max_parallel"], 4)
        self.assertEqual(all_p["3080-swarm"]["pool_models"], ["qwen4-3080-swarm"] * 4)
        self.assertEqual(all_p["3080-swarm"]["cutoff_model"], "qwen4-3080-swarm")

    def test_filter_pool_for_prompt_3080_profiles(self) -> None:
        models = ["qwen4-m5-pro", "qwen4-m5-pro-swarm", "qwen4-m5-pro-micro", "qwen4-3080", "qwen4-3080-256k", "qwen4-3080-swarm"]
        lanes = {"splash_safe_lanes": 3}  # context filtering only, not the M5 lane cap
        # 70K chars: exceeds 32K threshold (56K -> drops 3080-swarm and m5-pro-micro), fits 64K/256K/1M
        mid = solver._filter_pool_for_prompt(models, "x" * 70000, lanes, "qwen4-m5-pro")
        self.assertEqual(mid, ["qwen4-m5-pro", "qwen4-m5-pro-swarm", "qwen4-3080", "qwen4-3080-256k"])
        # 120K chars: exceeds 64K and 32K profiles, keeps 1M and 256K profiles
        big = solver._filter_pool_for_prompt(models, "x" * 120000, lanes, "qwen4-m5-pro")
        self.assertEqual(big, ["qwen4-m5-pro", "qwen4-3080", "qwen4-3080-256k"])
        # 600K chars: exceeds 256K too, keeps only 1M models (qwen4-m5-pro and qwen4-3080 1M)
        huge = solver._filter_pool_for_prompt(models, "x" * 600000, lanes, "qwen4-m5-pro")
        self.assertEqual(huge, ["qwen4-m5-pro", "qwen4-3080"])
        # 40K chars: fits all
        small = solver._filter_pool_for_prompt(models, "x" * 40000, lanes, "qwen4-m5-pro")
        self.assertEqual(small, models)

    def test_effective_pool_caps_m5_lanes_from_splash_governor(self) -> None:
        cfg = {
            "uses_m5": True,
            "pool_models": [
                "qwen4-35b-a3b-swarm-32k",
                "qwen4-35b-a3b-swarm-32k",
                "qwen4-m5-pro-micro",
                "qwen4-m5-pro-micro",
                "qwen4-m5-pro-micro",
                "qwen4-m5-pro-micro",
                "qwen4-3080-micro",
            ],
        }
        cluster = {
            "rtx4090": {"available": True, "state": "available"},
            "rtx3080": {"available": True, "state": "available"},
            "m5_pro": {"available": True, "state": "available", "free_pct": 25, "splash_safe_lanes": 1},
            "ps5": {"available": True, "state": "available"},
        }
        pool, mac_info = solver._effective_pool(cfg, cluster=cluster)
        self.assertEqual(pool.count("qwen4-m5-pro-micro"), 1)
        self.assertEqual(pool.count("qwen4-35b-a3b-swarm-32k"), 2)
        self.assertEqual(pool.count("qwen4-3080-micro"), 1)
        self.assertEqual(mac_info.get("m5_capped_lanes"), 1)

    def test_cascade_pool_3080_failure_escalates_to_4090(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            seen_models: list[str] = []

            def fake_chat(model, messages, **kwargs):
                seen_models.append(model)
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 25, "prompt_tokens": 50, "finish_reason": "stop"})
                # First call on 3080 produces wrong value; escalated 4090 calls fix it
                if model == "qwen4-3080-micro":
                    return "### FILE: out.py\n```python\nVAL = 0\n```\n### STATUS\nsolved"
                if "### PLAN" in str(messages[0].get("content", "")) or "plan" in str(messages[0].get("content", "")).lower():
                    return "### PLAN\nFix VAL=7\n### TASKS\n- Write out.py"
                if "json" in str(kwargs.get("response_format") or "").lower():
                    return json.dumps({"status": "continue", "next": "Write VAL=7", "tasks": [{"status": "todo", "desc": "Write out.py"}]})
                return "### FILE: out.py\n```python\nVAL = 7\n```\n### STATUS\nsolved"

            cluster = {
                "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b-swarm-32k"},
                "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-micro"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60},
                "ps5": {"available": True, "state": "available"},
            }
            with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}):
                res = solver.solve_task(
                    task="Write VAL = 7 in out.py",
                    workdir=td,
                    preset="cascade-32",
                    output_files=["out.py"],
                    verify_cmd=f'{sys.executable} -c "import out; assert out.VAL == 7"',
                    max_iters=2,
                    slot_model_override="qwen4-3080-micro",
                    cluster_override=cluster,
                )
            self.assertTrue(res["passed"])
            self.assertEqual(seen_models[0], "qwen4-3080-micro")
            self.assertIn("qwen4-35b-a3b-swarm-32k", seen_models[1:])
            self.assertNotIn("qwen4-3080-micro", seen_models[1:])

    def test_solve_batch_slow_node_wave_tail_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assigned: list[tuple[str, str]] = []

            def fake_solve_task(**kwargs):
                tid = kwargs["task_id"]
                sm = kwargs["slot_model_override"]
                assigned.append((tid, sm))
                return {
                    "task_id": tid,
                    "passed": True,
                    "cancelled": False,
                    "primary_model": sm,
                    "elapsed_s": 0.01,
                    "completion_tokens": 10,
                }

            cluster = {
                "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b-swarm-32k"},
                "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-micro"},
                "m5_pro": {"available": False, "state": "low_ram", "free_pct": 10},
                "ps5": {"available": True, "state": "available"},
            }
            # 6 tasks on cascade-32 (22x 4090 + 8x 3080): all 6 <= fast_4090_slots (22), so 3080 retires cleanly
            tasks = [{"id": f"t{i}", "task": f"task {i}"} for i in range(6)]
            with mock.patch.object(solver, "solve_task", side_effect=fake_solve_task):
                res = solver.solve_batch(tasks=tasks, preset="cascade-32", default_workdir=td, cluster_override=cluster)
            self.assertEqual(res["passed"], 6)
            self.assertTrue(all(m == "qwen4-35b-a3b-swarm-32k" for _, m in assigned), assigned)

    def test_mcp_stdio_handshake_and_tools_list(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-m", "gvs5h_local.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin and proc.stdout
        try:
            init_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "unit-test", "version": "0.1"},
                },
            }
            proc.stdin.write(json.dumps(init_req) + "\n")
            proc.stdin.flush()
            init_resp = json.loads(proc.stdout.readline())
            self.assertEqual(init_resp["id"], 1)
            self.assertIn("result", init_resp)

            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
            proc.stdin.flush()
            list_resp = json.loads(proc.stdout.readline())
            names = [t["name"] for t in list_resp["result"]["tools"]]
            self.assertEqual(sorted(names), ["gvs5h_batch", "gvs5h_presets", "gvs5h_solve"])

            call_req = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "gvs5h_presets", "arguments": {"check_health": False}},
            }
            proc.stdin.write(json.dumps(call_req) + "\n")
            proc.stdin.flush()
            call_resp = json.loads(proc.stdout.readline())
            self.assertFalse(call_resp["result"].get("isError", False))
            self.assertIn("gvs5h-nano-swarm32k", json.dumps(call_resp["result"]))
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    def test_cascade_fast_22_raises_max_tokens_after_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            solve_calls: list[tuple[str | None, int | None]] = []

            def fake_chat(model, messages, **kwargs):
                meta = kwargs.get("meta")
                sys_txt = str(messages[0].get("content") or "") if messages else ""
                if "cutoff" in sys_txt.lower() or "summar" in sys_txt.lower():
                    if meta is not None:
                        meta.update({"completion_tokens": 10, "prompt_tokens": 10, "finish_reason": "stop"})
                    return "summary"
                mt = kwargs.get("max_tokens")
                solve_calls.append((kwargs.get("reasoning_effort"), mt))
                if (mt or 0) < 24576:
                    if meta is not None:
                        meta.update({"completion_tokens": mt or 0, "prompt_tokens": 50, "finish_reason": "length"})
                    return "### FILE: out.py\n```python\nVAL = "
                if meta is not None:
                    meta.update({"completion_tokens": 20, "prompt_tokens": 50, "finish_reason": "stop"})
                return "### FILE: out.py\n```python\nVAL = 7\n```\n### STATUS\nsolved"

            cluster = {
                "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b-swarm-32k"},
                "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-micro"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60},
                "ps5": {"available": True, "state": "available"},
            }
            with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "0", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Write VAL = 7 in out.py",
                    workdir=td,
                    preset="cascade-fast-22",
                    output_files=["out.py"],
                    verify_cmd=f'{sys.executable} -c "import out; assert out.VAL == 7"',
                    max_iters=3,
                    slot_model_override="qwen4-35b-a3b-swarm-32k",
                    cluster_override=cluster,
                )
            self.assertTrue(res["passed"], solve_calls)
            # minimal fast attempt is cut off, so the low-effort heavy attempt starts at the raised cap
            self.assertEqual(solve_calls[0][0], "minimal")
            self.assertEqual(solve_calls[1], ("low", 24576))
            self.assertEqual(len(solve_calls), 2, solve_calls)

    def test_cascade_fast_22_skips_multiagent_and_retries_low_effort(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            calls_seen: list[tuple[str, str | None, int | None]] = []

            def fake_chat(model, messages, **kwargs):
                calls_seen.append((model, kwargs.get("reasoning_effort"), kwargs.get("reasoning_budget_tokens")))
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 20, "prompt_tokens": 50, "finish_reason": "stop"})
                # Always fail verify so we prove heavy_single_iters=2 stops without multiagent
                return "### FILE: out.py\n```python\nVAL = 0\n```\n### STATUS\nsolved"

            cluster = {
                "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b-swarm-32k"},
                "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-micro"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60},
                "ps5": {"available": True, "state": "available"},
            }
            with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "0", "GVS5H_PRESETS_URL": "off"}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Write VAL = 7 in out.py",
                    workdir=td,
                    preset="cascade-fast-22",
                    output_files=["out.py"],
                    verify_cmd=f'{sys.executable} -c "import out; assert out.VAL == 7"',
                    max_iters=3,
                    slot_model_override="qwen4-35b-a3b-swarm-32k",
                    cluster_override=cluster,
                )
            self.assertFalse(res["passed"])
            # 1 fast minimal attempt + 2 heavy_single low attempts = 3 calls total (no multiagent!)
            self.assertEqual(len(calls_seen), 3, calls_seen)
            self.assertEqual(calls_seen[0][1], "minimal")
            self.assertEqual(calls_seen[1][1], "low")
            self.assertEqual(calls_seen[1][2], 4096)
            self.assertEqual(calls_seen[2][1], "low")

    def test_solve_batch_m5_standby_recovers_after_startup_low_ram(self) -> None:
        m4090 = "qwen4-35b-a3b-swarm-32k"
        m5 = "qwen4-m5-pro-micro"
        preset_cfg = {
            "engine": "cascade_pool",
            "pool_models": [m4090, m5],
            "max_parallel": 2,
            "slot_4090": m4090,
            "uses_m5": True,
            "slow_tail_cutoff": 0,
        }
        calls = {"mac": 0}
        m5_seen: list[tuple[str, bool]] = []

        def fake_check_mac(_min_free=None):
            calls["mac"] += 1
            if calls["mac"] == 1:
                return False, {"free_pct": 13, "min_free_pct": 15, "splash_ready": True}
            return True, {"free_pct": 68, "min_free_pct": 15, "splash_ready": True}

        def fake_solve_task(**kw):
            sm = kw["slot_model_override"]
            if sm == m5:
                m5_ok = bool((kw.get("cluster_override") or {}).get("m5_pro", {}).get("available"))
                m5_seen.append((kw["task_id"], m5_ok))
                time.sleep(0.02)
            else:
                time.sleep(0.08)
            return {
                "task_id": kw["task_id"],
                "passed": True,
                "cancelled": False,
                "primary_model": sm,
                "elapsed_s": 0.05,
                "completion_tokens": 50,
            }

        tasks = [{"id": f"t{i}", "task": f"task {i}", "verify_cmd": "true"} for i in range(6)]
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "_M5_REPROBE_INTERVAL_S", 0.03), \
             mock.patch.object(solver, "check_mac_resources", side_effect=fake_check_mac), \
             mock.patch.object(solver, "fetch_monitor_state", return_value=None), \
             mock.patch.object(solver, "solve_task", side_effect=fake_solve_task), \
             mock.patch.object(solver, "get_preset", return_value=("test-m5-reprobe", dict(preset_cfg))):
            res = solver.solve_batch(tasks=tasks, preset="test-m5-reprobe", default_workdir=td)

        self.assertEqual(res["passed"], 6)
        self.assertGreaterEqual(len(m5_seen), 1, "M5 standby slot did not recover mid-batch")
        self.assertTrue(all(ok for _, ok in m5_seen), m5_seen)
        self.assertTrue((res.get("mac_guard") or {}).get("m5_resumed_mid_batch"))

    def test_solve_batch_m5_standby_stays_paused_and_exits_cleanly(self) -> None:
        m4090 = "qwen4-35b-a3b-swarm-32k"
        m5 = "qwen4-m5-pro-micro"
        preset_cfg = {
            "engine": "cascade_pool",
            "pool_models": [m4090, m5],
            "max_parallel": 2,
            "slot_4090": m4090,
            "uses_m5": True,
            "slow_tail_cutoff": 0,
        }
        seen_models: list[str] = []

        def fake_solve_task(**kw):
            sm = kw["slot_model_override"]
            seen_models.append(sm)
            time.sleep(0.02)
            return {
                "task_id": kw["task_id"],
                "passed": True,
                "cancelled": False,
                "primary_model": sm,
                "elapsed_s": 0.02,
                "completion_tokens": 20,
            }

        tasks = [{"id": f"t{i}", "task": f"task {i}", "verify_cmd": "true"} for i in range(4)]
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "_M5_REPROBE_INTERVAL_S", 0.03), \
             mock.patch.object(
                 solver,
                 "check_mac_resources",
                 return_value=(False, {"free_pct": 10, "min_free_pct": 15, "splash_ready": True}),
             ), \
             mock.patch.object(solver, "fetch_monitor_state", return_value=None), \
             mock.patch.object(solver, "solve_task", side_effect=fake_solve_task), \
             mock.patch.object(solver, "get_preset", return_value=("test-m5-stay-paused", dict(preset_cfg))):
            res = solver.solve_batch(tasks=tasks, preset="test-m5-stay-paused", default_workdir=td)

        self.assertEqual(res["passed"], 4)
        self.assertEqual(seen_models, [m4090] * 4)


class TestRepetitionGuardAndSampling(unittest.TestCase):
    def test_detect_and_trim_lt_loop(self) -> None:
        from gvs5h_local.gateway import detect_repetition_loop, trim_repetition_tail

        prefix = "Let me write /tmp/mcp_call.py compactly (~700 chars)."
        looped = prefix + ("\n\n<" * 20)
        hit = detect_repetition_loop(looped)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], 3)
        self.assertEqual(trim_repetition_tail(looped, hit[0]), prefix)

    def test_detect_phrase_loop(self) -> None:
        from gvs5h_local.gateway import detect_repetition_loop

        phrase = "Let me retry this step.\n"
        self.assertIsNone(detect_repetition_loop(phrase * 4))
        hit = detect_repetition_loop("Start.\n" + phrase * 12)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], len(phrase))

    def test_no_false_positive_on_markdown_dividers_or_hex(self) -> None:
        from gvs5h_local.gateway import detect_repetition_loop

        self.assertIsNone(detect_repetition_loop("Header\n" + "-" * 120 + "\nBody"))
        self.assertIsNone(detect_repetition_loop("00 " * 120))
        self.assertIsNotNone(detect_repetition_loop("-" * 650))

    def test_deepseek_v41_sampling_defaults(self) -> None:
        from gvs5h_local.gateway import _apply_model_sampling_defaults

        b_ds: dict = {}
        _apply_model_sampling_defaults(b_ds, "deepseek-v4.1-flash", temperature=0.2)
        self.assertEqual(b_ds["temperature"], 1.0)
        self.assertEqual(b_ds["top_p"], 0.95)
        self.assertEqual(b_ds["presence_penalty"], 0.15)

        b_greedy: dict = {}
        _apply_model_sampling_defaults(b_greedy, "deepseek-v4.1-flash", temperature=0.0)
        self.assertEqual(b_greedy["temperature"], 0.0)

        b_qwen: dict = {}
        _apply_model_sampling_defaults(b_qwen, "qwen4-35b-a3b", temperature=0.2)
        self.assertEqual(b_qwen, {"temperature": 0.2})


if __name__ == "__main__":
    unittest.main()
