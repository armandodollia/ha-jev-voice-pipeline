"""Unit tests for full tool-calling workers, copy-on-write WorkerSandbox, and gateway tool_calls retry."""

from __future__ import annotations

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import gateway, solver, worker_agent


class _FakeSSEResp:
    def __init__(self, lines: list[str]) -> None:
        self._buf = io.BytesIO("".join(lines).encode("utf-8"))
        self.headers = {"Content-Type": "text/event-stream"}

    def readline(self) -> bytes:
        return self._buf.readline()

    def close(self) -> None:
        pass


class TestWorkerSandboxAndTools(unittest.TestCase):
    def test_a_linked_node_modules_works_in_checks_and_stays_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as other:
            tool = Path(other) / "node_modules" / ".bin" / "tool"
            tool.parent.mkdir(parents=True)
            tool.write_text("#!/bin/sh\necho found\n", encoding="utf-8")
            tool.chmod(0o755)
            inside = Path(td) / "app" / "deps"
            inside.mkdir(parents=True)
            (inside / "mark").write_text("inside", encoding="utf-8")
            (Path(td) / "node_modules").symlink_to(Path(other) / "node_modules")
            (Path(td) / "app" / "node_modules").symlink_to("deps")
            check = "node_modules/.bin/tool && test -f app/node_modules/mark && echo changed > node_modules/.bin/tool"

            verdict = solver._evaluate_candidate(td, {"f.txt": "x"}, check, 30, ["f.txt"])
            self.assertTrue(verdict["passed"], verdict)

            sbx = worker_agent.WorkerSandbox(td, output_files=["f.txt"], tag="linked")
            try:
                subprocess.run(check, shell=True, cwd=sbx.root, check=True)
                self.assertTrue((sbx.root / "app" / "node_modules" / "mark").is_file())
                self.assertEqual(sbx.collect_modified_files(), {})
            finally:
                sbx.cleanup()
            self.assertIn("echo found", tool.read_text(encoding="utf-8"))

    def test_cow_sandbox_isolates_writes_edits_shell_redirection_and_hides_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (root / "tools").mkdir()
            (root / "tools" / "existing.py").write_text("VAL = 1\n", encoding="utf-8")
            (root / "big.bin").write_bytes(b"\x00\x01\x02\x03" * 16)

            sbx1 = worker_agent.WorkerSandbox(td, output_files=["tools/existing.py"], tag="b1")
            sbx2 = worker_agent.WorkerSandbox(td, output_files=["tools/existing.py"], tag="b2")
            try:
                # .git is never exposed inside sandbox
                self.assertFalse((sbx1.root / ".git").exists())
                # Binary fixture is isolated privately (never a writable host symlink)
                self.assertTrue((sbx1.root / "big.bin").is_file())
                self.assertFalse((sbx1.root / "big.bin").is_symlink())

                # Both sandboxes edit the exact same file concurrently without touching real workdir or each other
                r1 = sbx1.edit_file("tools/existing.py", "VAL = 1", "VAL = 100")
                r2 = sbx2.edit_file("tools/existing.py", "VAL = 1", "VAL = 200")
                self.assertEqual(r1["replacements"], 1)
                self.assertEqual(r2["replacements"], 1)
                self.assertEqual((root / "tools" / "existing.py").read_text(encoding="utf-8"), "VAL = 1\n")
                self.assertEqual(sbx1.collect_modified_files()["tools/existing.py"], "VAL = 100\n")
                self.assertEqual(sbx2.collect_modified_files()["tools/existing.py"], "VAL = 200\n")

                # Shell redirection into pre-materialized tools/ dir also stays isolated in sandbox
                cmd_out = worker_agent._sbx_run_command(sbx1, {"command": "echo 'shell_made' > tools/from_shell.txt"})
                self.assertEqual(cmd_out["returncode"], 0)
                self.assertFalse((root / "tools" / "from_shell.txt").exists())
                self.assertTrue((sbx1.root / "tools" / "from_shell.txt").exists())
            finally:
                sbx1.cleanup()
                sbx2.cleanup()

    def test_full_tool_calling_worker_solves_even_when_output_files_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tools").mkdir()
            (root / "tools" / "spec.txt").write_text("MAGIC = 777\n", encoding="utf-8")

            step = {"n": 0}

            def fake_stream(model, messages, **kwargs):
                step["n"] += 1
                self.assertTrue(kwargs.get("tools"), "Worker must receive full tool specs")
                if step["n"] == 1:
                    # Step 1: read_file to inspect spec
                    return {
                        "content": "",
                        "reasoning": "Reading spec",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "tools/spec.txt"})},
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    }
                if step["n"] == 2:
                    # Step 2: write_file (buggy first draft)
                    return {
                        "content": "",
                        "reasoning": "Writing first draft",
                        "tool_calls": [
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "tools/gen.py", "content": "MAGIC = 1\n"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 80, "completion_tokens": 25},
                    }
                if step["n"] == 3:
                    # Step 3: run_command to verify (will fail)
                    return {
                        "content": "",
                        "reasoning": "Testing draft",
                        "tool_calls": [
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {
                                    "name": "run_command",
                                    "arguments": json.dumps({"command": f"{sys.executable} -c 'import tools.gen as g; assert g.MAGIC == 777'"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 100, "completion_tokens": 25},
                    }
                if step["n"] == 4:
                    # Step 4: edit_file to fix
                    return {
                        "content": "",
                        "reasoning": "Fixing MAGIC to 777",
                        "tool_calls": [
                            {
                                "id": "c4",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "tools/gen.py", "target": "MAGIC = 1", "replacement": "MAGIC = 777"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 120, "completion_tokens": 25},
                    }
                return {
                    "content": "Created and verified tools/gen.py with MAGIC = 777.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 130, "completion_tokens": 15},
                }

            fake_cluster = {
                "rtx4090": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "qwen4-35b-a3b"},
                "rtx3080": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "qwen4-3080"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60, "splash_ready": True},
                "ps5": {"available": True, "state": "available"},
                "monitor_ok": True,
            }
            with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}):
                # Deliberately omit output_files (None) — full tool worker should STILL write & pass!
                res = solver.solve_task(
                    task="Read tools/spec.txt and write tools/gen.py defining MAGIC",
                    workdir=td,
                    preset="nano-solo",
                    output_files=None,
                    verify_cmd=f'{sys.executable} -c "import sys; sys.path.insert(0, \'tools\'); import gen; assert gen.MAGIC == 777"',
                    max_iters=2,
                    cluster_override=fake_cluster,
                )

            self.assertTrue(res["passed"])
            self.assertEqual(res["files_written"], ["tools/gen.py"])
            self.assertEqual((root / "tools" / "gen.py").read_text(encoding="utf-8"), "MAGIC = 777\n")

    def test_gateway_chat_retries_on_hallucinated_tool_calls(self) -> None:
        resp1 = _FakeSSEResp([
            'data: {"choices":[{"index":0,"delta":{"reasoning_content":"I will call a tool."}}]}\n',
            'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n',
            "data: [DONE]\n",
        ])
        resp2 = _FakeSSEResp([
            'data: {"choices":[{"index":0,"delta":{"content":"{\\"status\\":\\"continue\\",\\"next\\":\\"do it\\",\\"tasks\\":[]}"},"finish_reason":"stop"}]}\n',
            "data: [DONE]\n",
        ])
        calls = iter([resp1, resp2])
        meta: dict = {}
        with mock.patch.object(gateway, "gateway_api_key", return_value="k"), \
             mock.patch("urllib.request.urlopen", side_effect=lambda *a, **kw: next(calls)):
            out = gateway.gateway_chat("qwen4-35b-a3b-swarm", [{"role": "user", "content": "plan"}], attempts=2, meta=meta)
        self.assertIn('"status":"continue"', out)
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(meta["discarded"][0]["why"], "hallucinated_tool_calls_without_tools")

    def test_python_tool_mode_cow_isolation_and_single_round_solve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "cfg.py").write_text("FACTOR = 6\nOFFSET = 5\n", encoding="utf-8")
            (root / "data.bin").write_bytes(b"\x01\x02\x03\x04")

            # Verify direct _sbx_run_python COW isolation (both bare ws and `import ws`)
            sbx = worker_agent.WorkerSandbox(td, tag="pycow")
            try:
                out = worker_agent._sbx_run_python(
                    sbx,
                    {
                        "code": (
                            "import ws\n"
                            "assert '.git/HEAD' not in ws.files()\n"
                            "raw = ws.read_bytes('data.bin')\n"
                            "ws.edit('src/cfg.py', 'OFFSET = 5', 'OFFSET = 9')\n"
                            "ws.write('nested/out.txt', str(sum(raw)))\n"
                            "print('OK', sum(raw))\n"
                        )
                    },
                )
                self.assertEqual(out["returncode"], 0, out)
                self.assertIn("OK 10", out["output"])
                self.assertEqual(sorted(out["touched"]), ["nested/out.txt", "src/cfg.py"])
                # Real workdir must remain completely untouched
                self.assertIn("OFFSET = 5", (root / "src" / "cfg.py").read_text(encoding="utf-8"))
                self.assertFalse((root / "nested").exists())
                # Modified files must be collected cleanly
                mod = sbx.collect_modified_files()
                self.assertIn("OFFSET = 9", mod["src/cfg.py"])
                self.assertEqual(mod["nested/out.txt"], "10")
            finally:
                sbx.cleanup()

            # Verify end-to-end solver with GVS5H_WORKER_TOOLS=python
            step = {"n": 0}

            def fake_stream(model, messages, **kwargs):
                step["n"] += 1
                tools = kwargs.get("tools") or []
                self.assertEqual([t["function"]["name"] for t in tools], ["run_python", "write_file", "edit_file"])
                if step["n"] == 1:
                    code = (
                        "txt = ws.read('src/cfg.py')\n"
                        "ns = {}\n"
                        "exec(txt, ns)\n"
                        "ws.write('src/answer.py', f'RESULT = {ns[\"FACTOR\"] * 7 + ns[\"OFFSET\"]}\\n')\n"
                        "r = ws.sh(\"python3 -c 'import src.answer as a; assert a.RESULT == 47; print(a.RESULT)'\")\n"
                        "print('VERIFY:', r['returncode'], r['output'])\n"
                    )
                    return {
                        "content": "",
                        "reasoning": "Batch read, write, and verify in one Python script",
                        "tool_calls": [
                            {
                                "id": "p1",
                                "type": "function",
                                "function": {"name": "run_python", "arguments": json.dumps({"code": code})},
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 220, "completion_tokens": 90},
                    }
                return {
                    "content": "Wrote and verified src/answer.py (RESULT = 47).",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 310, "completion_tokens": 18},
                }

            fake_cluster = {
                "rtx4090": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "qwen4-35b-a3b"},
                "rtx3080": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "qwen4-3080"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60, "splash_ready": True},
                "ps5": {"available": True, "state": "available"},
                "monitor_ok": True,
            }
            with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "python"}), \
                 mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}):
                res = solver.solve_task(
                    task="Compute FACTOR*7 + OFFSET from src/cfg.py and write src/answer.py",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["src/answer.py"],
                    verify_cmd=f'{sys.executable} -c "import src.answer as a; assert a.RESULT == 47"',
                    max_iters=2,
                    cluster_override=fake_cluster,
                )

            self.assertTrue(res["passed"])
            self.assertEqual((root / "src" / "answer.py").read_text(encoding="utf-8"), "RESULT = 47\n")
            self.assertEqual(step["n"], 2)

    def test_ps5_tool_mode_routing_m5_auto_downgrade_and_readonly_python(self) -> None:
        from gvs5h_local import router

        # Unified auto policy across all 3 short-think Qwen4 nodes (4090 ThinkingCap, 3080 ThinkingCap,
        # M5 Pro Splash ShortThink-CodeAgent): python wins on both workspace coding and high-fanout work.
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-35b-a3b-swarm-32k", env_override="auto"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-3080-swarm", env_override="auto"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-m5-pro-swarm", env_override="auto", work_type="single_code"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-m5-pro-micro", env_override="auto", work_type="single_code"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-m5-pro-swarm", env_override="auto", work_type="research"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-m5-pro-swarm", env_override="auto", tooling_domain="web_api"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("none", model="qwen4-35b-a3b-swarm-32k", env_override="auto"), "off")
        self.assertEqual(router.resolve_worker_tool_mode("standard", model="qwen4-35b-a3b-swarm-32k", env_override="auto"), "standard")
        # Explicit env override wins
        self.assertEqual(router.resolve_worker_tool_mode("none", model="qwen4-m5-pro-swarm", env_override="python"), "python")
        self.assertEqual(router.resolve_worker_tool_mode("python", model="qwen4-35b-a3b-swarm-32k", env_override="0"), "off")

        # PS5 tool_mode='none' automatically unlocks cascade-28 for <=20K compact batches without GVS5H_WORKER_TOOLS=0
        fake_cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "qwen4-35b-a3b-swarm-32k"},
            "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-micro"},
            "m5_pro": {"available": True, "state": "available", "free_pct": 60},
            "ps5": {"available": True, "state": "available"},
        }
        with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "auto"}):
            r_none = router.resolve_session_route(
                "auto",
                {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False, "tooling_domain": "binary_re", "tool_mode": "none"},
                fake_cluster,
                prompt_chars=9000,
                task_count=20,
            )
            self.assertEqual(r_none["batch_preset"], "cascade-32")
            self.assertEqual(r_none["tool_mode"], "none")

            r_py = router.resolve_session_route(
                "auto",
                {"work_type": "bulk_batch", "needs_125b": False, "needs_manager": False, "tooling_domain": "binary_re", "tool_mode": "python"},
                fake_cluster,
                prompt_chars=9000,
                task_count=20,
            )
            self.assertEqual(r_py["batch_preset"], "cascade-28-32k")
            self.assertEqual(r_py["tool_mode"], "python")

        # Read-only python sandbox blocks writes/edits
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("hello\n", encoding="utf-8")
            sbx = worker_agent.WorkerSandbox(td, tag="rocheck")
            try:
                out = worker_agent._sbx_run_python(sbx, {"code": "ws.write('a.txt', 'bad')"}, readonly=True)
                self.assertNotEqual(out["returncode"], 0)
                self.assertIn("PermissionError", out["output"])
                self.assertEqual((Path(td) / "a.txt").read_text(encoding="utf-8"), "hello\n")
            finally:
                sbx.cleanup()

    def test_m5_splash_reasoning_effort_and_budget_translation(self) -> None:
        from gvs5h_local import gateway

        # M5 Pro Splash: medium -> low (avoids Splash medium->high upcast) + thinking_token_budget
        b_m5: dict = {}
        gateway._apply_reasoning_params(b_m5, "qwen4-m5-pro", "medium", 4096)
        self.assertEqual(b_m5["reasoning_effort"], "low")
        self.assertEqual(b_m5["reasoning_budget_tokens"], 4096)
        self.assertEqual(b_m5["thinking_token_budget"], 4096)

        b_m5_swarm: dict = {}
        gateway._apply_reasoning_params(b_m5_swarm, "qwen4-m5-pro-swarm", "high", 8192)
        self.assertEqual(b_m5_swarm["reasoning_effort"], "high")
        self.assertEqual(b_m5_swarm["thinking_token_budget"], 8192)

        b_m5_512k: dict = {}
        gateway._apply_reasoning_params(b_m5_512k, "qwen4-m5-pro-512k", "medium", 6144)
        self.assertEqual(b_m5_512k["reasoning_effort"], "low")
        self.assertEqual(b_m5_512k["thinking_token_budget"], 6144)

        b_m5_1m: dict = {}
        gateway._apply_reasoning_params(b_m5_1m, "qwen4-m5-pro-1m", "medium", 8192)
        self.assertEqual(b_m5_1m["reasoning_effort"], "low")
        self.assertEqual(b_m5_1m["thinking_token_budget"], 8192)

        b_m5_micro: dict = {}
        gateway._apply_reasoning_params(b_m5_micro, "qwen4-m5-pro-micro", "medium", 4096)
        self.assertEqual(b_m5_micro["reasoning_effort"], "low")
        self.assertEqual(b_m5_micro["thinking_token_budget"], 4096)

        # M5 Pro Splash 1.8.1: minimal/none/off -> none (true zero-think, omit thinking budgets)
        for eff in ("minimal", "none", "off"):
            b_zero: dict = {}
            gateway._apply_reasoning_params(b_zero, "qwen4-m5-pro-micro", eff, 2048)
            self.assertEqual(b_zero["reasoning_effort"], "none")
            self.assertNotIn("reasoning_budget_tokens", b_zero)
            self.assertNotIn("thinking_token_budget", b_zero)

        # Non-M5 minimal keeps reasoning_effort=minimal + budget
        b_4090_min: dict = {}
        gateway._apply_reasoning_params(b_4090_min, "qwen4-35b-a3b-swarm-32k", "minimal", 2048)
        self.assertEqual(b_4090_min["reasoning_effort"], "minimal")
        self.assertEqual(b_4090_min["reasoning_budget_tokens"], 2048)
        self.assertNotIn("thinking_token_budget", b_4090_min)

    def test_m5_splash_memory_governor_hysteresis_lane_cap(self) -> None:
        from gvs5h_local import gateway

        gateway.reset_splash_hysteresis()
        lane_b = 141950976  # ~135.4 MiB
        per_lane = lane_b + 135 * 1024 * 1024  # ~270.4 MiB

        def _status(growth: bool, waiting: int, pressure: str, headroom: int, max_w: int = 5, active: int = 0) -> dict:
            return {
                "memory_governor": {
                    "growth_allowed": growth,
                    "system_pressure": pressure,
                    "host_headroom_bytes": headroom,
                },
                "admission": {"waiting_memory": waiting},
                "memory_plan": {"budget": {"lane_state_bytes": lane_b, "maximum_batch_width": max_w}},
                "state": {"active_lanes": active},
            }

        # Under warning pressure or growth_allowed=False -> immediate cap to 1 lane
        lanes, meta = gateway.compute_splash_safe_lanes(_status(False, 1, "warning", per_lane * 4), now_s=100.0)
        self.assertEqual(lanes, 1)
        self.assertEqual(meta["splash_safe_lanes"], 1)

        # First healthy reading starts 60s hysteresis timer -> still 1 lane
        lanes, meta = gateway.compute_splash_safe_lanes(_status(True, 0, "normal", per_lane * 3), now_s=110.0)
        self.assertEqual(lanes, 1)
        self.assertEqual(meta["splash_growth_held_s"], 0.0)

        # 30s later -> still 1 lane (prevents flapping)
        lanes, meta = gateway.compute_splash_safe_lanes(_status(True, 0, "normal", per_lane * 3), now_s=140.0)
        self.assertEqual(lanes, 1)

        # >=60s continuous healthy headroom -> scales to active_lanes + headroom // per_lane, clamped to max_lanes
        lanes, meta = gateway.compute_splash_safe_lanes(
            _status(True, 0, "normal", per_lane * 3 + 1024), now_s=171.0, max_lanes=5
        )
        self.assertEqual(lanes, 3)
        # 3 active lanes + ~1 lane of remaining headroom -> stays at 4 instead of oscillating down to 1
        lanes_active, _ = gateway.compute_splash_safe_lanes(
            _status(True, 0, "normal", per_lane + 1024, active=3), now_s=175.0, max_lanes=5
        )
        self.assertEqual(lanes_active, 4)
        lanes_max, _ = gateway.compute_splash_safe_lanes(
            _status(True, 0, "normal", per_lane * 9, max_w=5), now_s=180.0, max_lanes=5
        )
        self.assertEqual(lanes_max, 5)
        # The config cap (m5_max_lanes) holds the M5 at its lane cap even with large headroom
        lanes_capped, meta_cap = gateway.compute_splash_safe_lanes(
            _status(True, 0, "normal", per_lane * 9, max_w=5), now_s=185.0, max_lanes=2
        )
        self.assertEqual(lanes_capped, 2)
        self.assertEqual(meta_cap["m5_max_lanes_cap"], 2)

        # Any waiting_memory > 0 immediately drops back to 1 and resets hysteresis timer
        lanes, _ = gateway.compute_splash_safe_lanes(_status(True, 1, "normal", per_lane * 4), now_s=190.0, max_lanes=5)
        self.assertEqual(lanes, 1)
        lanes, _ = gateway.compute_splash_safe_lanes(_status(True, 0, "normal", per_lane * 4), now_s=200.0, max_lanes=5)
        self.assertEqual(lanes, 1)
        gateway.reset_splash_hysteresis()

    def test_offline_direct_splash_and_mbp_1m_vision_routing(self) -> None:
        from gvs5h_local import acp_bridge, gateway, router

        cluster = gateway.parse_cluster_availability(
            None,
            True,
            {"free_pct": 55, "min_free_pct": 15, "splash_ready": True},
            gateway_offline=True,
        )
        self.assertFalse(cluster["rtx4090"]["available"])
        self.assertFalse(cluster["rtx3080"]["available"])
        self.assertFalse(cluster["ps5"]["available"])
        self.assertTrue(cluster["m5_pro"]["available"])
        self.assertTrue(cluster["direct_local_splash"])

        # Normal single_code offline -> 1x M5 Pro 1M (mbp-1m, canonical qwen4-m5-pro)
        r_std = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": False, "tooling_domain": "none", "tool_mode": "python"},
            cluster,
            prompt_chars=5000,
        )
        self.assertEqual(r_std["orchestrator_model"], "qwen4-m5-pro")
        self.assertEqual(r_std["solve_preset"], "mbp-1m")

        # Large-context (>240K) offline -> 1x full-ctx mbp-1m
        r_big = router.resolve_session_route(
            "auto",
            {"work_type": "single_code", "needs_125b": False, "needs_manager": False, "tooling_domain": "none", "tool_mode": "python"},
            cluster,
            prompt_chars=300000,
        )
        self.assertEqual(r_big["orchestrator_model"], "qwen4-m5-pro")
        self.assertEqual(r_big["solve_preset"], "mbp-1m")

        # Image prompt offline -> sole live node fallback (mbp-1m; M5 Splash is text-only when online)
        r_vis = router.resolve_session_route(
            "auto",
            {"work_type": "quick_chat", "needs_125b": False, "needs_manager": False, "tooling_domain": "none", "tool_mode": "none"},
            cluster,
            prompt_chars=200,
            needs_vision=True,
        )
        self.assertEqual(r_vis["orchestrator_model"], "qwen4-m5-pro")
        self.assertEqual(r_vis["solve_preset"], "mbp-1m")

        # Direct local Splash endpoint resolution switches profile and targets 127.0.0.1:8095
        switched: list[str] = []
        with (
            mock.patch.dict("os.environ", {"GVS5H_DIRECT_SPLASH": "1"}),
            mock.patch.object(gateway, "local_splash_api_key", return_value="local-key"),
            mock.patch.object(gateway, "_ensure_local_splash_profile", side_effect=lambda m: switched.append(m)),
        ):
            url, key, req_model, is_direct = gateway._resolve_chat_endpoint("qwen4-m5-pro-1m")
        self.assertEqual(url, "http://127.0.0.1:8095/v1/chat/completions")
        self.assertEqual(key, "local-key")
        self.assertEqual(req_model, "qwen4-m5-pro")
        self.assertTrue(is_direct)
        self.assertEqual(switched, ["qwen4-m5-pro-1m"])

        # Offline direct Splash short-circuits gateway_decision without remote PS5 stall
        with (
            mock.patch.dict("os.environ", {"GVS5H_DIRECT_SPLASH": "1"}),
            mock.patch.object(gateway, "local_splash_api_key", return_value="local-key"),
            mock.patch("urllib.request.urlopen", side_effect=AssertionError("should not call remote gateway")),
        ):
            with self.assertRaises(RuntimeError):
                gateway.gateway_decision("classify", {"type": "object"}, ["hi"])

        # ACP preset mapping covers active M5 Pro & offload presets
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("mbp-1m"), "qwen4-m5-pro-1m")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-offload"), "qwen4-m5-pro")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("offload-batch-16k"), "qwen4-m5-pro")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("offload-batch-32k"), "qwen4-m5-pro")

        # ACP image prompt extraction
        txt, imgs = acp_bridge._extract_prompt_parts([
            {"type": "text", "text": "describe this"},
            {"type": "image", "mimeType": "image/png", "data": "AAAA"},
        ])
        self.assertEqual(txt, "describe this")
        self.assertEqual(len(imgs), 1)
        self.assertEqual(imgs[0]["image_url"]["url"], "data:image/png;base64,AAAA")

        # Non-M5 nodes (4090 Basalt / 3080 Strata): unchanged
        b_4090: dict = {}
        gateway._apply_reasoning_params(b_4090, "qwen4-35b-a3b-swarm-32k", "medium", 8192)
        self.assertEqual(b_4090["reasoning_effort"], "medium")
        self.assertEqual(b_4090["reasoning_budget_tokens"], 8192)
        self.assertNotIn("thinking_token_budget", b_4090)

    def test_check_mac_resources_uses_splash_governor_with_advisory_free_pct(self) -> None:
        from gvs5h_local import gateway

        class _Resp:
            def __init__(self, payload: dict) -> None:
                self.status = 200
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _probe(pressure: str, waiting_mem: int, free_pct: int, explicit_min: int | None = None):
            payload = {
                "memory_governor": {"growth_allowed": False, "system_pressure": pressure, "host_headroom_bytes": 0},
                "admission": {"waiting_memory": waiting_mem},
                "memory_plan": {"budget": {"lane_state_bytes": 141950976, "maximum_batch_width": 1}},
                "state": {"active_lanes": 0},
            }
            with mock.patch.object(gateway.sys, "platform", "darwin"), \
                 mock.patch.object(gateway.subprocess, "check_output", return_value=f"System-wide memory free percentage: {free_pct}%\n"), \
                 mock.patch.object(gateway, "local_splash_api_key", return_value="k"), \
                 mock.patch.object(gateway.urllib.request, "urlopen", return_value=_Resp(payload)):
                return gateway.check_mac_resources(explicit_min)

        # Low macOS free_pct (13%) is advisory when Splash governor is healthy (normal/warning, waiting_memory=0)
        ok, info = _probe("normal", 0, 13)
        self.assertTrue(ok, info)
        self.assertTrue(info.get("free_pct_advisory"))
        self.assertEqual(info.get("free_pct"), 13)

        ok_warn, _ = _probe("warning", 0, 13)
        self.assertTrue(ok_warn)

        # Splash critical pressure or waiting_memory > 0 blocks M5 and maps to low_ram
        ok_crit, info_crit = _probe("critical", 0, 60)
        self.assertFalse(ok_crit)
        cl_crit = gateway.parse_cluster_availability(None, ok_crit, info_crit)
        self.assertEqual(cl_crit["m5_pro"]["state"], "low_ram")

        ok_wait, info_wait = _probe("normal", 1, 60)
        self.assertFalse(ok_wait)
        cl_wait = gateway.parse_cluster_availability(None, ok_wait, info_wait)
        self.assertEqual(cl_wait["m5_pro"]["state"], "low_ram")

        # Explicit caller min_free_pct still enforces the threshold
        ok_exp, _ = _probe("normal", 0, 13, explicit_min=15)
        self.assertFalse(ok_exp)

    def test_seed_files_and_nano_worker_max_rounds_in_python_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seen_rounds: list[int] = []

            def fake_stream(model, messages, **kwargs):
                tools = kwargs.get("tools") or []
                self.assertEqual([t["function"]["name"] for t in tools], ["run_python", "write_file", "edit_file"])
                seen_rounds.append(1)
                if len(seen_rounds) == 1:
                    # Attempt 1 writes a buggy candidate via write_file directly
                    return {
                        "content": "",
                        "reasoning": "Writing initial candidate",
                        "tool_calls": [
                            {
                                "id": "w1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "mod.py", "content": "VAL = 1\n"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    }
                if len(seen_rounds) == 2:
                    return {
                        "content": "Wrote initial mod.py",
                        "reasoning": "",
                        "tool_calls": [],
                        "finish_reason": "stop",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 60, "completion_tokens": 10},
                    }
                if len(seen_rounds) == 3:
                    # Attempt 2 must see mod.py ALREADY seeded on disk in the fresh sandbox, so edit_file works in 1 call!
                    self.assertIn("ALREADY present on disk", messages[0]["content"])
                    return {
                        "content": "",
                        "reasoning": "Patching seeded candidate in place",
                        "tool_calls": [
                            {
                                "id": "e2",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "mod.py", "target": "VAL = 1", "replacement": "VAL = 42"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                    }
                return {
                    "content": "Patched mod.py to VAL = 42",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 90, "completion_tokens": 10},
                }

            fake_cluster = {
                "rtx4090": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "mistral5-nano"},
                "rtx3080": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "qwen4-3080"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60, "splash_ready": True},
                "ps5": {"available": True, "state": "available"},
                "monitor_ok": True,
            }
            captured_max_rounds: list[int | None] = []
            orig_run_tool_worker = solver.run_tool_worker

            def spy_run_tool_worker(*args, **kwargs):
                captured_max_rounds.append(kwargs.get("max_rounds"))
                return orig_run_tool_worker(*args, **kwargs)

            with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "python"}), \
                 mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(solver, "run_tool_worker", side_effect=spy_run_tool_worker):
                res = solver.solve_task(
                    task="Create mod.py with VAL = 42",
                    workdir=td,
                    preset="nano-solo",
                    output_files=["mod.py"],
                    verify_cmd=f'{sys.executable} -c "import mod; assert mod.VAL == 42"',
                    max_iters=2,
                    cluster_override=fake_cluster,
                )

            self.assertTrue(res["passed"])
            self.assertEqual((root / "mod.py").read_text(encoding="utf-8"), "VAL = 42\n")
            self.assertEqual(captured_max_rounds, [0, 0])

    def test_worker_unlimited_while_advancing_and_stops_on_stall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Advancing past 15 rounds succeeds when max_rounds=0 (file mutates each round)
            sbx = worker_agent.WorkerSandbox(td, output_files=["counter.txt"], tag="adv")
            step = {"n": 0}

            def advancing_stream(model, messages, **kwargs):
                step["n"] += 1
                if step["n"] <= 15:
                    return {
                        "content": "",
                        "reasoning": f"step {step['n']}",
                        "tool_calls": [
                            {
                                "id": f"a{step['n']}",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "counter.txt", "content": f"step={step['n']}\n"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    }
                return {
                    "content": "Finished 15 advancing steps.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=advancing_stream):
                    res = worker_agent.run_tool_worker(
                        sbx=sbx,
                        model="mistral5-nano",
                        system_prompt="sys",
                        user_prompt="go",
                        tool_mode="python",
                        max_rounds=0,
                        stall_rounds=4,
                    )
                self.assertFalse(res["stalled"])
                self.assertEqual(res["rounds_ran"], 16)
                self.assertEqual(res["files"]["counter.txt"], "step=15\n")
            finally:
                sbx.cleanup()

            # 2) Repeating identical no-progress calls stops automatically after stall_rounds
            sbx2 = worker_agent.WorkerSandbox(td, tag="stall")
            sbx2.seed_readonly_file("_peer_audit/t1.py", "assert True\n")
            stall_calls = {"n": 0}

            def stalled_stream(model, messages, **kwargs):
                stall_calls["n"] += 1
                return {
                    "content": "",
                    "reasoning": "repeating same failing read",
                    "tool_calls": [
                        {
                            "id": f"s{stall_calls['n']}",
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": "print(ws.read('_peer_audit/t1.py').strip())"}),
                            },
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=stalled_stream):
                    res2 = worker_agent.run_tool_worker(
                        sbx=sbx2,
                        model="qwen4-35b-a3b",
                        system_prompt="sys",
                        user_prompt="go",
                        tool_mode="python",
                        max_rounds=0,
                        stall_rounds=3,
                    )
                self.assertTrue(res2["stalled"])
                self.assertEqual(res2["finish_reason"], "stalled")
                # Round 1 is novel, then rounds 2, 3, 4 are 3 consecutive stalled repeats -> stops at round 4
                self.assertEqual(res2["rounds_ran"], 4)
                # Read-only peer audit file is readable in sandbox but never leaks into collected modified files
                self.assertNotIn("_peer_audit/t1.py", res2["files"])
            finally:
                sbx2.cleanup()

    def test_frontier_whitebox_auditor_stages_verified_repro_for_round2(self) -> None:
        from gvs5h_local import acp_bridge, presets

        # Verify preset registration and ACP orchestrator mapping
        _, p = presets.get_preset("gvs5h-nano-audit")
        self.assertEqual(p["slot_4090"], "mistral5-nano")
        self.assertEqual(p["auditor_model"], "qwen4-m5-pro")
        self.assertEqual(p["auditor_max_rounds"], 6)
        self.assertEqual(len(p["test_board_pool"]), 4)
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-audit"), "qwen4-3080-swarm")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seen_roles: list[str] = []

            mgr_calls = {"n": 0}

            def fake_chat(model, messages, **kwargs):
                flow = (kwargs.get("headers") or {}).get("x-llm-flow-id", "")
                if flow.endswith(":primary_plan"):
                    return "### PLAN\nImplement calc.py\n### TASKS\n1. Write calc.py"
                if flow.endswith(":ideation"):
                    return "### NOTES\nWatch negative inputs.\n### NEXT\n- Implement f(x)"
                mgr_calls["n"] += 1
                if mgr_calls["n"] == 1:
                    return "### NOTES\nRound 1 start.\n### NEXT\nImplement calc.py cleanly.\n### STATUS\ncontinue"
                return "### NOTES\nAudit round 1.\n### NEXT\nFix the negative-input bug in _peer_audit/auditor_repro.py.\n### STATUS\ncontinue"

            def fake_stream(model, messages, **kwargs):
                hdrs = kwargs.get("headers") or {}
                flow = hdrs.get("x-llm-flow-id", "")
                req_id = hdrs.get("x-client-request-id", "")
                self.assertNotIn(":r", flow)
                role = flow.split(":")[1] if ":" in flow else ""
                seen_roles.append(flow)
                if req_id.endswith(":r1") and role == "worker":
                    # Distinguish Round 1 vs Round 2 by presence of verified auditor repro in prompt
                    user_txt = messages[1]["content"]
                    if "auditor_repro.py" in user_txt:
                        # Round 2 patches the subtle negative bug proven by the frontier auditor!
                        return {
                            "content": "",
                            "reasoning": "Fixing negative bug proven by frontier auditor",
                            "tool_calls": [
                                {
                                    "id": "r2e1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps({
                                            "path": "calc.py",
                                            "target": "return x * 2",
                                            "replacement": "return abs(x) * 2",
                                        }),
                                    },
                                }
                            ],
                            "finish_reason": "tool_calls",
                            "cancelled": False,
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                        }
                    # Round 1 writes a solution that passes smoke (x=3) but fails negative edge case (x=-3)
                    return {
                        "content": "",
                        "reasoning": "Writing initial calc.py",
                        "tool_calls": [
                            {
                                "id": "r1w1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "calc.py", "content": "def f(x):\n    return x * 2\n"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    }
                if req_id.endswith(":r1") and role == "adversarial_auditor":
                    # White-box frontier auditor writes a reproducer proving f(-3) != 6
                    return {
                        "content": "",
                        "reasoning": "Writing reproducer for negative input bug",
                        "tool_calls": [
                            {
                                "id": "aud1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({
                                        "path": "_auditor_repro.py",
                                        "content": "import calc\nassert calc.f(-3) == 6, f'got {calc.f(-3)}'\n",
                                    }),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 60, "completion_tokens": 25},
                    }
                return {
                    "content": "Done.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10},
                }

            fake_cluster = {
                "rtx4090": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "mistral5-nano"},
                "rtx3080": {"available": True, "gaming": False, "state": "available", "wakeable": False, "active_model": "qwen4-3080-swarm"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60, "splash_ready": True},
                "ps5": {"available": True, "state": "available"},
                "monitor_ok": True,
            }
            with mock.patch.dict("os.environ", {"GVS5H_WORKER_TOOLS": "python"}), \
                 mock.patch.object(solver, "_worker_tool_mode", return_value="python"), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "single_peer", "focus_mode": "balanced"}):
                res = solver.solve_task(
                    task="Implement calc.py with f(x) returning abs(x) * 2",
                    workdir=td,
                    preset="gvs5h-nano-audit",
                    output_files=["calc.py"],
                    verify_cmd=f'{sys.executable} -c "import calc; assert calc.f(3) == 6"',
                    max_iters=2,
                    cluster_override=fake_cluster,
                )

            self.assertTrue(res["passed"])
            # Round 2 must have fixed the bug caught by the frontier white-box auditor!
            self.assertIn("abs(x) * 2", (root / "calc.py").read_text(encoding="utf-8"))
            self.assertTrue(any("adversarial_auditor" in r for r in seen_roles), seen_roles)

    def test_worker_stall_detector_uses_exact_call_output_pairs_and_resets_on_mutation(self):
        """Different calls with identical output or re-running a check after mutation must not falsely stall,
        while repeating the exact same (call, output) pair stall_rounds times must still stall."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.txt").write_text("same\n", encoding="utf-8")
            (root / "b.txt").write_text("same\n", encoding="utf-8")
            (root / "c.txt").write_text("same\n", encoding="utf-8")
            (root / "app.py").write_text("X = 1\n", encoding="utf-8")

            # Case 1: 3 different search_text calls returning empty matches (identical out_sig),
            # then mutate app.py, then re-read app.py (same call_sig, new output) -> must NOT stall.
            sbx1 = worker_agent.WorkerSandbox(td, tag="stall-ok")
            seq1 = [
                ("search_text", {"pattern": "NO_MATCH_1"}),
                ("search_text", {"pattern": "NO_MATCH_2"}),
                ("search_text", {"pattern": "NO_MATCH_3"}),
                ("read_file", {"path": "app.py"}),
                ("edit_file", {"path": "app.py", "target": "X = 1", "replacement": "X = 2"}),
                ("read_file", {"path": "app.py"}),
                ("read_file", {"path": "a.txt"}),
            ]
            idx1 = {"i": 0}

            def fake_stream_ok(model, messages, **kwargs):
                i = idx1["i"]
                idx1["i"] += 1
                if i < len(seq1):
                    tname, targs = seq1[i]
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"c{i}",
                                "type": "function",
                                "function": {"name": tname, "arguments": json.dumps(targs)},
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    }
                return {
                    "content": "Finished cleanly.",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream_ok):
                    res1 = worker_agent.run_tool_worker(
                        sbx=sbx1,
                        model="mistral5-nano",
                        system_prompt="sys",
                        user_prompt="check",
                        tool_mode="standard",
                        stall_rounds=2,
                        max_rounds=0,
                    )
                self.assertFalse(res1["stalled"], res1)
                self.assertEqual(res1["content"], "Finished cleanly.")
            finally:
                sbx1.cleanup()

            # Case 2: exact same (read_file a.txt, same output) repeated stall_rounds+1 times MUST stall.
            sbx2 = worker_agent.WorkerSandbox(td, tag="stall-hit")

            def fake_stream_loop(model, messages, **kwargs):
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "loop",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream_loop):
                    res2 = worker_agent.run_tool_worker(
                        sbx=sbx2,
                        model="mistral5-nano",
                        system_prompt="sys",
                        user_prompt="loop",
                        tool_mode="standard",
                        stall_rounds=2,
                        max_rounds=0,
                    )
                self.assertTrue(res2["stalled"], res2)
                self.assertEqual(res2["finish_reason"], "stalled")
                self.assertEqual(res2["rounds_ran"], 3)  # 1 novel + 2 stalled repeats
            finally:
                sbx2.cleanup()

    def test_worker_sandbox_blocks_recursive_gvs5h_solve_and_batch(self):
        """Workers inside a sandbox must never recursively spawn gvs5h-solve/gvs5h-batch
        (which steals the parent's GPU slot and bypasses COW isolation)."""
        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, tag="no-recurse")
            try:
                cmd_out = worker_agent._sbx_run_command(
                    sbx,
                    {"command": "gvs5h-solve --task 'nested' --workdir ."},
                )
                self.assertIn("error", cmd_out)
                self.assertIn("recursive", cmd_out["error"].lower())

                py_out = worker_agent._sbx_run_python(
                    sbx,
                    {
                        "code": (
                            "import os\n"
                            "assert os.environ.get('GVS5H_IN_WORKER_SANDBOX') == '1'\n"
                            "from gvs5h_local.solver import solve_task\n"
                            "try:\n"
                            "    solve_task(task='nested', workdir='.')\n"
                            "    raise AssertionError('should have raised')\n"
                            "except RuntimeError as e:\n"
                            "    assert 'recursive' in str(e).lower()\n"
                            "    print('GUARD_OK')\n"
                        )
                    },
                )
                self.assertEqual(py_out["returncode"], 0, py_out)
                self.assertIn("GUARD_OK", py_out["output"])
            finally:
                sbx.cleanup()

    def test_worker_micro_stepping_template_triggers_inline_batch_hint(self):
        """Consecutive near-identical parameterized tool calls must emit an inline [harness:batch] hint
        without tripping hard stall termination, and distinct commands must produce distinct templates."""
        sig1 = worker_agent.tool_template_signature("run_command", {"command": "python3 -c 'print(0x1000, 99)'"})
        sig2 = worker_agent.tool_template_signature("run_command", {"command": "python3 -c 'print(0x1400, 100)'"})
        sig3 = worker_agent.tool_template_signature("run_command", {"command": "git status"})
        self.assertEqual(sig1, sig2)
        self.assertNotEqual(sig1, sig3)

        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, tag="batch-hint")
            seen_msgs: list[list[dict]] = []
            step = {"i": 0}

            def fake_stream(model, messages, **kwargs):
                seen_msgs.append([dict(m) for m in messages])
                i = step["i"]
                step["i"] += 1
                if i < 6:
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"p{i}",
                                "type": "function",
                                "function": {
                                    "name": "run_python",
                                    "arguments": json.dumps({"code": f"print(hex({0x1000 + i * 0x400}))"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    }
                return {
                    "content": "Batched remaining work.",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }

            try:
                with mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_stream):
                    res = worker_agent.run_tool_worker(
                        sbx=sbx,
                        model="mistral5-nano",
                        system_prompt="sys",
                        user_prompt="probe",
                        tool_mode="python",
                        stall_rounds=4,
                        max_rounds=0,
                    )
                self.assertFalse(res["stalled"], res)
                self.assertEqual(res["content"], "Batched remaining work.")
                # Round 7 (index 6) must see the [harness:batch] inline hint on the 6th tool result
                last_tool_msg = seen_msgs[-1][-1]
                self.assertEqual(last_tool_msg["role"], "tool")
                self.assertIn("[harness:batch]", last_tool_msg["content"])
                # Earlier rounds (<6) must NOT have emitted [harness:batch]
                for earlier in seen_msgs[:6]:
                    self.assertFalse(any("[harness:batch]" in str(m.get("content") or "") for m in earlier))
            finally:
                sbx.cleanup()


if __name__ == "__main__":
    unittest.main()
