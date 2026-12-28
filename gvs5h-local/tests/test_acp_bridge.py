"""Unit tests for GVS5H Local ACP bridge, streaming gateway helper, and solver progress callbacks."""

from __future__ import annotations

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import acp_bridge, gateway, presets, solver


class _FakeSSEResponse:
    def __init__(self, lines: list[str], content_type: str = "text/event-stream") -> None:
        self._buf = io.BytesIO("".join(lines).encode("utf-8"))
        self.headers = {"Content-Type": content_type}
        self.closed = False

    def readline(self) -> bytes:
        return self._buf.readline()

    def read(self) -> bytes:
        return self._buf.read()

    def close(self) -> None:
        self.closed = True


class TestSolverProgress(unittest.TestCase):
    def test_cascade_progress_emits_milestones(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            def fake_chat(model, messages, **kwargs):
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 25, "prompt_tokens": 50, "finish_reason": "stop"})
                sys_txt = messages[0].get("content", "") if messages else ""
                if "senior software engineer" in sys_txt or "FRESH-CONTEXT WORKER" not in sys_txt and "PRIMARY manager" not in sys_txt and "FIRST WORKER" not in sys_txt:
                    return "### FILE: calc.py\n```python\ndef mul(a, b):\n    return a + b\n```\n### STATUS\nprogress"
                if "Write a tight strategy" in sys_txt:
                    return "### PLAN\nFix mul.\n### TASKS\n- Fix mul"
                if "FIRST WORKER" in sys_txt:
                    return "### NOTES\nMultiply instead of add.\n### NEXT\n- Fix calc.py"
                if "PRIMARY manager coordinating" in sys_txt:
                    return "### STATUS\ncontinue\n### NEXT\nFix mul to return a * b\n### TASKS\n- [todo] Fix mul"
                return "### FILE: calc.py\n```python\ndef mul(a, b):\n    return a * b\n```\n### NOTES\nFixed\n### STATUS\nsolved"

            with mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"decisions": [{"tier": "fast_single"}]}), \
                 mock.patch.object(solver, "fetch_monitor_state", return_value=None), \
                 mock.patch.object(solver, "check_mac_resources", return_value=(True, {"free_pct": 65})):
                res = solver.solve_task(
                    task="Fix mul(a, b) in calc.py",
                    workdir=td,
                    preset="apex-multi",
                    output_files=["calc.py"],
                    verify_cmd=f'{sys.executable} -c "import calc; assert calc.mul(3, 4) == 12"',
                    max_iters=2,
                    task_id="ut_prog",
                    on_progress=events.append,
                )

            self.assertTrue(res["passed"])
            joined = "\n".join(events)
            self.assertIn("triage (jev-decision) -> tier=fast_single", joined)
            self.assertIn("round 1/2", joined)
            self.assertIn("verify PASSED", joined)

    def test_batch_progress_emits_completion(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            def fake_chat(model, messages, **kwargs):
                meta = kwargs.get("meta")
                if meta is not None:
                    meta.update({"completion_tokens": 10, "prompt_tokens": 20, "finish_reason": "stop"})
                return "### FILE: x.py\n```python\nX = 1\n```\n### STATUS\nsolved"

            tasks = [
                {
                    "id": "b1",
                    "task": "Write X=1",
                    "output_files": ["x.py"],
                    "verify_cmd": f'{sys.executable} -c "import x; assert x.X == 1"',
                }
            ]
            with mock.patch.object(solver, "gateway_chat", side_effect=fake_chat), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}), \
                 mock.patch.object(solver, "check_mac_resources", return_value=(True, {"free_pct": 60})):
                res = solver.solve_batch(
                    tasks=tasks,
                    preset="cascade-28-32k",
                    default_workdir=td,
                    on_progress=events.append,
                )
            self.assertEqual(res["passed"], 1)
            joined = "\n".join(events)
            self.assertIn("[batch] starting 1 task(s)", joined)
            self.assertIn("[batch] [1/1] b1 PASSED", joined)
            self.assertIn("[batch] complete: 1/1 passed", joined)


class TestGatewayStream(unittest.TestCase):
    def test_sse_stream_accumulates_reasoning_content_and_tool_calls(self) -> None:
        sse_lines = [
            'data: {"choices":[{"index":0,"delta":{"reasoning_content":"Think "}}]}\n',
            'data: {"choices":[{"index":0,"delta":{"reasoning_content":"step."}}]}\n',
            'data: {"choices":[{"index":0,"delta":{"content":"Checking "}}]}\n',
            'data: {"choices":[{"index":0,"delta":{"content":"file."}}]}\n',
            'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n',
            'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]}}]}\n',
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":42,"completion_tokens":18}}\n',
            "data: [DONE]\n",
        ]
        content_chunks: list[str] = []
        thought_chunks: list[str] = []

        with mock.patch.object(gateway, "gateway_api_key", return_value="test-key"), \
             mock.patch("urllib.request.urlopen", return_value=_FakeSSEResponse(sse_lines)):
            res = gateway.gateway_chat_stream(
                "mistral5-nano",
                [{"role": "user", "content": "read a.py"}],
                tools=acp_bridge.TOOL_SPECS,
                reasoning_effort="medium",
                on_content_delta=content_chunks.append,
                on_reasoning_delta=thought_chunks.append,
            )

        self.assertEqual("".join(thought_chunks), "Think step.")
        self.assertEqual("".join(content_chunks), "Checking file.")
        self.assertEqual(res["finish_reason"], "tool_calls")
        self.assertEqual(len(res["tool_calls"]), 1)
        self.assertEqual(res["tool_calls"][0]["id"], "call_1")
        self.assertEqual(res["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(res["tool_calls"][0]["function"]["arguments"]), {"path": "a.py"})


class TestAcpBridgeLogic(unittest.TestCase):
    def test_preset_ordering_and_zero_swap_mapping(self) -> None:
        opts = acp_bridge.preset_options()
        keys = [k for k, _ in opts]
        # Dropdown shows Auto, Daily, and 4090-only DeepSeek; legacy presets remain valid aliases
        self.assertEqual(keys, ["auto", "daily", "gvs5h-overnight", "gvs5h-relay"])
        all_valid = acp_bridge.valid_preset_names()
        self.assertTrue(set(presets.list_presets().keys()).issubset(all_valid))
        self.assertIn("auto", all_valid)
        self.assertIn("daily", all_valid)
        self.assertIn("gvs5h-overnight", all_valid)

        # Verify zero-swap mapping across all active preset families
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-overnight"), "deepseek-v4.1-flash")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("auto"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("daily"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("daily-race"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-daily"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-daily-256k"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("apex-multi"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-qwen4-256k-board"), "qwen4-35b-a3b")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("nano-solo"), "qwen4-3080")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-swarm32k"), "qwen4-3080-swarm")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-board"), "qwen4-3080-256k")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-nano-audit"), "qwen4-3080-swarm")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("cascade-fast-22"), "qwen4-35b-a3b-swarm-32k")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("cascade-28-32k"), "qwen4-35b-a3b-swarm-32k")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("cascade-8"), "qwen4-35b-a3b-swarm")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-offload"), "qwen4-m5-pro")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("mbp-1m"), "qwen4-m5-pro-1m")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("3080-only"), "qwen4-3080")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("3080-swarm"), "qwen4-3080-swarm")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("3080-micro"), "qwen4-3080-micro")

    def test_parse_tool_arguments_and_xml_fallback(self) -> None:
        self.assertEqual(acp_bridge.parse_tool_arguments('{"path": "foo.py",}'), {"path": "foo.py"})
        self.assertEqual(acp_bridge.parse_tool_arguments('```json\n{"a": 1}\n```'), {"a": 1})
        cleaned, calls = acp_bridge.extract_fallback_tool_calls(
            'Inspecting.\n<tool_call>{"name": "read_file", "arguments": {"path": "x.py"}}</tool_call>'
        )
        self.assertEqual(cleaned, "Inspecting.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")

    def test_workspace_tools_and_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "src").mkdir()
            (Path(td) / "src" / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
            (Path(td) / ".git").mkdir()
            (Path(td) / ".git" / "config").write_text("secret", encoding="utf-8")

            listed = acp_bridge._tool_list_files(td, {})
            self.assertEqual(listed["files"], ["src/app.py"])

            found = acp_bridge._tool_search_text(td, {"pattern": "greet"})
            self.assertEqual(found["count"], 1)
            self.assertIn("src/app.py:1:", found["matches"][0])

            read_res = acp_bridge._tool_read_file(td, {"path": "src/app.py", "start_line": 1, "end_line": 10})
            self.assertIn("1: def greet():", read_res["content"])

            with self.assertRaises(ValueError):
                acp_bridge._tool_read_file(td, {"path": "../etc/passwd"})

    def test_full_acp_prompt_and_session_persistence(self) -> None:
        sent_messages: list[dict] = []
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            (Path(workdir) / "buggy.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

            def fake_stream(model, messages, **kwargs):
                # Round 1: call read_file; Round 2: call gvs5h_solve; Round 3: final answer
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                on_r = kwargs.get("on_reasoning_delta")
                on_c = kwargs.get("on_content_delta")
                if len(tool_msgs) == 0:
                    if on_r:
                        on_r("Reading buggy.py first.")
                    return {
                        "content": "",
                        "reasoning": "Reading buggy.py first.",
                        "tool_calls": [
                            {
                                "id": "call_read",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "buggy.py"})},
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                if len(tool_msgs) == 1:
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {
                                "id": "call_solve",
                                "type": "function",
                                "function": {
                                    "name": "gvs5h_solve",
                                    "arguments": json.dumps(
                                        {
                                            "task": "Fix add(a, b) to return a + b",
                                            "output_files": ["buggy.py"],
                                            "context_files": ["buggy.py"],
                                            "verify_cmd": "pytest",
                                        }
                                    ),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                if on_c:
                    on_c("Fixed buggy.py and verified.")
                return {
                    "content": "Fixed buggy.py and verified.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {},
                }

            def fake_solve_task(**kwargs):
                cb = kwargs.get("on_progress")
                if cb:
                    cb("[t1] triage (jev-decision) -> tier=fast_single")
                    cb("[t1] fast-first PASSED on qwen4-m5-pro")
                return {
                    "task_id": "t1",
                    "passed": True,
                    "preset": kwargs["preset"],
                    "primary_model": "qwen4-m5-pro",
                    "gate_tier": "fast_single",
                    "elapsed_s": 1.2,
                    "calls": 2,
                    "files_written": ["buggy.py"],
                    "verify": {"ran": True, "passed": True, "returncode": 0, "output": "1 passed"},
                    "notes_tail": "Fixed add",
                    "final_text": "",
                    "artifact_dir": "/tmp/fake",
                }

            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "_send", side_effect=sent_messages.append), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "solve_task", side_effect=fake_solve_task):
                acp_bridge._SESSIONS.clear()

                acp_bridge.handle_message({"id": 1, "method": "initialize", "params": {}})
                init_resp = sent_messages[-1]["result"]
                self.assertEqual(init_resp["agentInfo"]["name"], "gvs5h-local-acp")
                self.assertTrue(init_resp["agentCapabilities"]["loadSession"])

                acp_bridge.handle_message({"id": 2, "method": "session/new", "params": {"cwd": workdir}})
                new_resp = sent_messages[-1]["result"]
                sid = new_resp["sessionId"]
                self.assertEqual(new_resp["configOptions"][0]["currentValue"], "auto")
                self.assertEqual([o["value"] for o in new_resp["configOptions"][0]["options"]], ["auto", "daily", "gvs5h-overnight", "gvs5h-relay"])

                acp_bridge.handle_message(
                    {
                        "id": 3,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Fix add in buggy.py"}]},
                    }
                )
                prompt_resp = sent_messages[-1]["result"]
                self.assertEqual(prompt_resp["stopReason"], "end_turn")

                updates = [m["params"]["update"] for m in sent_messages if m.get("method") == "session/update"]
                update_kinds = {u["sessionUpdate"] for u in updates}
                self.assertIn("agent_thought_chunk", update_kinds)
                self.assertIn("tool_call", update_kinds)
                self.assertIn("tool_call_update", update_kinds)
                self.assertIn("agent_message_chunk", update_kinds)
                # Ensure live solver progress streamed into agent_thought_chunk
                thoughts = "".join(
                    u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_thought_chunk"
                )
                self.assertIn("triage (jev-decision)", thoughts)
                self.assertIn("fast-first PASSED", thoughts)

                # Simulate process restart: clear memory cache and session/load
                acp_bridge._SESSIONS.clear()
                sent_messages.clear()
                acp_bridge.handle_message({"id": 4, "method": "session/load", "params": {"sessionId": sid}})
                replay_updates = [m["params"]["update"] for m in sent_messages if m.get("method") == "session/update"]
                self.assertTrue(any(u["sessionUpdate"] == "user_message_chunk" for u in replay_updates))
                self.assertTrue(any(u["sessionUpdate"] == "agent_message_chunk" for u in replay_updates))

                # Verify cancellation returns stopReason="cancelled"
                def fake_cancel_stream(model, messages, **kwargs):
                    ev = kwargs.get("cancel_event")
                    assert ev is not None
                    ev.set()
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [],
                        "finish_reason": "cancelled",
                        "cancelled": True,
                        "usage": {},
                    }

                sent_messages.clear()
                with mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_cancel_stream):
                    acp_bridge.handle_message(
                        {
                            "id": 5,
                            "method": "session/prompt",
                            "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Cancel me"}]},
                        }
                    )
                self.assertEqual(sent_messages[-1]["result"]["stopReason"], "cancelled")

    def test_stdio_subprocess_handshake(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            env = dict(os.environ)
            env["GVS5H_ACP_STATE_DIR"] = state_dir
            proc = subprocess.Popen(
                [sys.executable, "-m", "gvs5h_local.acp_bridge"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin and proc.stdout
            try:
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n")
                proc.stdin.flush()
                r1 = json.loads(proc.stdout.readline())
                self.assertEqual(r1["result"]["agentInfo"]["name"], "gvs5h-local-acp")

                proc.stdin.write(
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": workdir}}) + "\n"
                )
                proc.stdin.flush()
                r2 = json.loads(proc.stdout.readline())
                sid = r2["result"]["sessionId"]
                self.assertEqual(r2["result"]["configOptions"][0]["currentValue"], "auto")
                self.assertEqual([o["value"] for o in r2["result"]["configOptions"][0]["options"]], ["auto", "daily", "gvs5h-overnight", "gvs5h-relay"])

                proc.stdin.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "session/set_config_option",
                            "params": {"sessionId": sid, "configId": "model", "value": "cascade-28-32k"},
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
                r3 = json.loads(proc.stdout.readline())
                self.assertEqual(r3["result"]["configOptions"][0]["currentValue"], "cascade-28-32k")

                proc.stdin.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "session/set_config_option",
                            "params": {"sessionId": sid, "configId": "reasoning_effort", "value": "high"},
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
                r4 = json.loads(proc.stdout.readline())
                self.assertEqual(r4["result"]["configOptions"][1]["currentValue"], "high")
            finally:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        stream.close()
                proc.terminate()
                proc.wait(timeout=5)

    def test_trim_history_preserves_initial_goal_and_compacts_old_tools(self) -> None:
        sys_msg = {"role": "system", "content": "sys"}
        msgs = [{"role": "user", "content": "ORIGINAL GOAL"}]
        for i in range(18):
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"step {i}",
                    "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "name": "read_file", "content": "X" * 8000})
        trimmed = acp_bridge._trim_history_for_model("qwen4-3080-swarm", sys_msg, msgs)
        self.assertEqual(trimmed[0]["content"], "ORIGINAL GOAL")
        self.assertTrue(
            any("compacted" in str(m.get("content", "")) for m in trimmed if m.get("role") == "tool")
            or len(trimmed) < len(msgs)
        )

    def test_unlimited_tool_rounds_by_default_and_optional_cap(self) -> None:
        self.assertEqual(acp_bridge.MAX_TOOL_ROUNDS, 0)
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            # 1) Unlimited default runs past the old 24-round cap until model stops naturally
            sent_messages: list[dict] = []
            for idx in range(1, 31):
                (Path(workdir) / f"step_{idx}.txt").write_text(f"unique step {idx}\n", encoding="utf-8")
            call_count = {"n": 0}

            def fake_long_stream(model, messages, **kwargs):
                call_count["n"] += 1
                if call_count["n"] <= 30:
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {
                                "id": f"tc_{call_count['n']}",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": f"step_{call_count['n']}.txt"})},
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                cb = kwargs.get("on_content_delta")
                if cb:
                    cb("Finished after 30 tool rounds.")
                return {
                    "content": "Finished after 30 tool rounds.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {},
                }

            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "_send", side_effect=sent_messages.append), \
                 mock.patch.object(acp_bridge, "evaluate_turn_progress_ps5", return_value={"action": "continue", "reason": "making_progress", "elapsed_s": 0.1, "source": "ps5"}), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_long_stream):
                acp_bridge._SESSIONS.clear()
                acp_bridge.handle_message({"id": 1, "method": "session/new", "params": {"cwd": workdir}})
                sid = sent_messages[-1]["result"]["sessionId"]
                acp_bridge.handle_message(
                    {
                        "id": 2,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Keep going"}]},
                    }
                )
                self.assertEqual(call_count["n"], 31)
                self.assertEqual(sent_messages[-1]["result"]["stopReason"], "end_turn")

            # 2) If user explicitly sets MAX_TOOL_ROUNDS > 0, it emits a clean wrap-up summary
            sent_messages.clear()
            call_count["n"] = 0

            def fake_capped_stream(model, messages, **kwargs):
                call_count["n"] += 1
                if kwargs.get("tools") is None:
                    cb = kwargs.get("on_content_delta")
                    if cb:
                        cb("Summary of findings so far.")
                    return {"content": "Summary of findings so far.", "reasoning": "", "tool_calls": [], "cancelled": False, "usage": {}}
                return {
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [
                        {"id": f"tc_{call_count['n']}", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
                    ],
                    "finish_reason": "tool_calls",
                    "cancelled": False,
                    "usage": {},
                }

            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "MAX_TOOL_ROUNDS", 2), \
                 mock.patch.object(acp_bridge, "_send", side_effect=sent_messages.append), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_capped_stream):
                acp_bridge._SESSIONS.clear()
                acp_bridge.handle_message({"id": 1, "method": "session/new", "params": {"cwd": workdir}})
                sid = sent_messages[-1]["result"]["sessionId"]
                acp_bridge.handle_message(
                    {
                        "id": 2,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Explore"}]},
                    }
                )
                self.assertEqual(call_count["n"], 3)
                self.assertEqual(sent_messages[-1]["result"]["stopReason"], "end_turn")
                chunks = [
                    m["params"]["update"]["content"]["text"]
                    for m in sent_messages
                    if m.get("method") == "session/update"
                    and m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
                ]
                self.assertTrue(any("Summary of findings so far." in c for c in chunks))

    def test_run_command_blocks_large_inline_script_write(self) -> None:
        with tempfile.TemporaryDirectory() as workdir:
            s = {"cwd": workdir, "cancel_event": threading.Event(), "active_proc": None}
            short_res = acp_bridge._tool_run_command(s, {"command": f'"{sys.executable}" -c "print(123)"'})
            self.assertEqual(short_res.get("returncode"), 0)
            self.assertEqual(short_res.get("output"), "123")

            big_heredoc = "cat << 'EOF' > solve.py\n" + ("x = 1\n" * 200) + "EOF\n"
            blocked = acp_bridge._tool_run_command(s, {"command": big_heredoc})
            self.assertIn("error", blocked)
            self.assertIn("gvs5h_solve", blocked["error"])

    def test_swarm_explore_fans_out_across_m5_and_3080(self) -> None:
        with tempfile.TemporaryDirectory() as workdir:
            Path(workdir, "info.txt").write_text("SECRET_TOKEN=42\n", encoding="utf-8")
            seen_models: list[str] = []
            notified: list[dict] = []
            per_call: dict[str, int] = {}

            def fake_stream(model, messages, **kwargs):
                seen_models.append(model)
                fid = (kwargs.get("headers") or {}).get("x-session-id", model)
                per_call[fid] = per_call.get(fid, 0) + 1
                if per_call[fid] == 1 and kwargs.get("tools"):
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {
                                "id": f"tc_{fid}",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"info.txt"}'},
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                return {
                    "content": f"Finding from {model}: saw SECRET_TOKEN=42",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {},
                }

            s = {"id": "sess-1", "cwd": workdir, "preset": "apex-cascade", "cancel_event": threading.Event()}
            with mock.patch.object(acp_bridge, "check_mac_resources", return_value=(True, {"free_pct": 40})), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "_notify", side_effect=lambda sid, u: notified.append(u)):
                res = acp_bridge._tool_swarm_explore(
                    "sess-1",
                    s,
                    "tc-exp",
                    {
                        "tasks": [
                            {"id": "h1", "prompt": "Check info.txt angle 1"},
                            {"id": "h2", "prompt": "Check info.txt angle 2"},
                            {"id": "h3", "prompt": "Check info.txt angle 3"},
                            {"id": "h4", "prompt": "Check info.txt angle 4"},
                        ]
                    },
                )
            self.assertEqual(res["total"], 4)
            self.assertEqual(res["succeeded"], 4)
            self.assertIn("qwen4-m5-pro", seen_models)
            self.assertIn("qwen4-3080", seen_models)
            self.assertTrue(all(r.get("tool_calls") == 1 for r in res["results"]))
            self.assertGreaterEqual(len(notified), 4)

    def test_solve_allows_tmp_scratch_paths_and_blocks_etc(self) -> None:
        with tempfile.TemporaryDirectory() as workdir:
            tmp_dir = Path(tempfile.gettempdir()) / f"gvs5h_ut_scratch_{os.getpid()}"
            try:
                w, outs = acp_bridge._normalize_solve_paths(workdir, None, [str(tmp_dir / "bench.swift")])
                self.assertEqual(os.path.realpath(w), os.path.realpath(str(tmp_dir)))
                self.assertEqual(outs, ["bench.swift"])
                self.assertTrue(tmp_dir.is_dir())
                with self.assertRaises(ValueError):
                    acp_bridge._resolve_solve_workdir(workdir, "/etc")
            finally:
                if tmp_dir.exists():
                    tmp_dir.rmdir()

    def test_auto_compaction_and_t3_instructions_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            # 1) Verify identical <t3_code_instructions> strips the LATER duplicate to preserve KV prefix cache
            same_msgs = [
                {"role": "user", "content": "<t3_code_instructions>SAME_BLK</t3_code_instructions>\nTurn 1"},
                {"role": "assistant", "content": "Ack 1"},
                {"role": "user", "content": "<t3_code_instructions>SAME_BLK</t3_code_instructions>\nTurn 2"},
            ]
            acp_bridge._strip_duplicate_t3_instructions(same_msgs)
            self.assertIn("SAME_BLK", same_msgs[0]["content"])
            self.assertNotIn("SAME_BLK", same_msgs[2]["content"])
            self.assertEqual(same_msgs[2]["content"], "Turn 2")

            # 2) Verify 1M model (mistral5-nano) does NOT prematurely compact at ~70K tokens
            medium_msgs: list[dict] = [
                {"role": "user", "content": "<t3_code_instructions>OLD_DUP</t3_code_instructions>\nOriginal task"},
            ]
            for i in range(26):
                medium_msgs.append(
                    {
                        "role": "assistant",
                        "content": f"Step {i} " + ("detail " * 800),
                        "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
                    }
                )
                medium_msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "name": "read_file", "content": "R" * 4000})
            medium_msgs.append({"role": "user", "content": "<t3_code_instructions>NEW_ONE</t3_code_instructions>\nContinue"})

            s_med = {
                "id": "compact-ut-med",
                "cwd": workdir,
                "preset": "apex-cascade",
                "effort": "low",
                "messages": list(medium_msgs),
                "lock": threading.Lock(),
                "cancel_event": threading.Event(),
                "active_proc": None,
            }
            comp_models: list[str] = []

            def fake_compact(model, messages, **kwargs):
                comp_models.append(model)
                return "- Verified key finding A\n- Ruled out dead end B"

            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "check_mac_resources", return_value=(True, {"free_pct": 50})), \
                 mock.patch.object(acp_bridge, "gateway_chat", side_effect=fake_compact), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._maybe_compact_session("compact-ut-med", s_med, "mistral5-nano", {"role": "system", "content": "sys"})
            self.assertEqual(comp_models, [])
            # Changed <t3_code_instructions> still strips stale OLD_DUP and keeps NEW_ONE
            self.assertNotIn("OLD_DUP", s_med["messages"][0]["content"])
            self.assertIn("NEW_ONE", s_med["messages"][-1]["content"])

            # 3) Verify 1M model does NOT compact at ~190K tokens and DOES compact once past 750K tokens without thrashing
            big_msgs: list[dict] = [
                {"role": "user", "content": "<t3_code_instructions>OLD_DUP</t3_code_instructions>\nOriginal task"},
            ]
            for i in range(42):
                big_msgs.append(
                    {
                        "role": "assistant",
                        "content": f"Step {i} " + ("detail " * 1200),
                        "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
                    }
                )
                big_msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "name": "read_file", "content": "R" * 8000})
            big_msgs.append({"role": "user", "content": "<t3_code_instructions>NEW_ONE</t3_code_instructions>\nContinue"})

            s_under = {
                "id": "compact-ut-under750",
                "cwd": workdir,
                "preset": "apex-cascade",
                "effort": "low",
                "messages": list(big_msgs),
                "lock": threading.Lock(),
                "cancel_event": threading.Event(),
                "active_proc": None,
            }
            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "check_mac_resources", return_value=(True, {"free_pct": 50})), \
                 mock.patch.object(acp_bridge, "gateway_chat", side_effect=fake_compact), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._maybe_compact_session("compact-ut-under750", s_under, "mistral5-nano", {"role": "system", "content": "sys"})
            # ~200K tokens must NOT trigger compaction on a 1M model (threshold is 750K)
            self.assertEqual(comp_models, [])

            # Push past 750K tokens -> must compact cleanly and not re-trigger
            huge_msgs: list[dict] = [
                {"role": "user", "content": "<t3_code_instructions>OLD_DUP</t3_code_instructions>\nOriginal task"},
            ]
            for i in range(60):
                huge_msgs.append(
                    {
                        "role": "assistant",
                        "content": f"Step {i} " + ("detail " * 3000),
                        "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
                    }
                )
                huge_msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "name": "read_file", "content": "R" * 24000})
            huge_msgs.append({"role": "user", "content": "<t3_code_instructions>NEW_ONE</t3_code_instructions>\nContinue"})

            s = {
                "id": "compact-ut",
                "cwd": workdir,
                "preset": "apex-cascade",
                "effort": "low",
                "messages": huge_msgs,
                "lock": threading.Lock(),
                "cancel_event": threading.Event(),
                "active_proc": None,
            }
            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "check_mac_resources", return_value=(True, {"free_pct": 50})), \
                 mock.patch.object(acp_bridge, "gateway_chat", side_effect=fake_compact), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._maybe_compact_session("compact-ut", s, "mistral5-nano", {"role": "system", "content": "sys"})
                # Immediate second call must NOT re-compact (anti-thrash)
                acp_bridge._maybe_compact_session("compact-ut", s, "mistral5-nano", {"role": "system", "content": "sys"})

            self.assertEqual(comp_models, ["qwen4-m5-pro"])
            self.assertNotIn("OLD_DUP", s["messages"][0]["content"])
            self.assertIn("Original task", s["messages"][0]["content"])
            self.assertIn("NEW_ONE", s["messages"][-1]["content"])
            self.assertLess(len(s["messages"]), 32)
            self.assertIn("Compacted", s["messages"][1]["content"])

    def test_swarm_explore_enforces_single_m5_lane_and_stable_flow_headers(self) -> None:
        with tempfile.TemporaryDirectory() as workdir:
            m5_inflight = 0
            m5_peak = 0
            lock = threading.Lock()
            seen_headers: list[dict[str, str]] = []
            per_call: dict[str, int] = {}

            def fake_stream(model, messages, **kwargs):
                nonlocal m5_inflight, m5_peak
                hdrs = dict(kwargs.get("headers") or {})
                with lock:
                    seen_headers.append(hdrs)
                    if model == "qwen4-m5-pro":
                        m5_inflight += 1
                        m5_peak = max(m5_peak, m5_inflight)
                    sid = hdrs.get("x-session-id", model)
                    per_call[sid] = per_call.get(sid, 0) + 1
                    n = per_call[sid]
                try:
                    time.sleep(0.03)
                    if n == 1 and kwargs.get("tools"):
                        return {
                            "content": "",
                            "reasoning": "",
                            "tool_calls": [
                                {"id": f"tc_{sid}", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
                            ],
                            "finish_reason": "tool_calls",
                            "cancelled": False,
                            "usage": {},
                        }
                    return {"content": f"ok {model}", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "cancelled": False, "usage": {}}
                finally:
                    if model == "qwen4-m5-pro":
                        with lock:
                            m5_inflight -= 1

            s = {"id": "sess-m5-gate", "cwd": workdir, "preset": "auto", "cancel_event": threading.Event()}
            with mock.patch.object(acp_bridge, "check_mac_resources", return_value=(True, {"free_pct": 50})), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "_notify"):
                res = acp_bridge._tool_swarm_explore(
                    "sess-m5-gate",
                    s,
                    "tc-gate",
                    {"tasks": [{"id": f"a{i}", "prompt": f"Check angle {i}"} for i in range(5)]},
                )
            self.assertEqual(res["total"], 5)
            self.assertEqual(res["succeeded"], 5)
            self.assertEqual(m5_peak, 1, f"Expected max 1 concurrent M5 Pro request, saw {m5_peak}")
            for h in seen_headers:
                self.assertEqual(h.get("x-llm-flow-id"), h.get("x-session-id"))
                self.assertIn(":r", h.get("x-client-request-id", ""))

    def test_acp_multiturn_keeps_stable_sys_msg_and_basalt_session_headers(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            seen_sys: list[str] = []
            seen_flow: list[str] = []
            seen_req: list[str] = []
            routes = [
                ("mistral5-nano", {"solve_preset": "gvs5h-nano-swarm32k", "batch_preset": "gvs5h-nano-swarm32k", "work_type": "research", "tooling_domain": "binary_re", "excluded": []}, "Hint research"),
                ("mistral5-nano", {"solve_preset": "nano-solo", "batch_preset": "gvs5h-nano-swarm32k", "work_type": "quick_chat", "tooling_domain": "none", "excluded": []}, "Hint chat"),
            ]
            route_iter = iter(routes)

            def fake_stream(model, messages, **kwargs):
                seen_sys.append(messages[0]["content"])
                hdrs = kwargs.get("headers") or {}
                seen_flow.append(hdrs.get("x-llm-flow-id", ""))
                seen_req.append(hdrs.get("x-client-request-id", ""))
                # Ensure internal _turn_note never leaks as a dict key in OpenAI messages
                for m in messages:
                    self.assertFalse(any(k.startswith("_") for k in m.keys()))
                return {"content": "Reply ok", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "cancelled": False, "usage": {}}

            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "_triage_prompt_route", side_effect=lambda *a, **kw: next(route_iter)), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "_notify"):
                s = acp_bridge._load_or_create_session("stable-pfx", cwd=workdir)
                s["preset"] = "auto"
                acp_bridge._handle_prompt("stable-pfx", {"prompt": [{"type": "text", "text": "Inspect firmware"}]})
                acp_bridge._handle_prompt("stable-pfx", {"prompt": [{"type": "text", "text": "Summarize"}]})

            self.assertEqual(len(seen_sys), 2)
            self.assertEqual(seen_sys[0], seen_sys[1])
            self.assertEqual(seen_flow, ["acp-stable-pfx", "acp-stable-pfx"])
            self.assertEqual(seen_req, ["acp-stable-pfx:r1", "acp-stable-pfx:r1"])

    def test_nano_solo_auto_escalates_to_swarm32k_on_verify_fail(self) -> None:
        from gvs5h_local import solver

        with tempfile.TemporaryDirectory() as workdir:
            Path(workdir, "ok.py").write_text("VAL = 0\n", encoding="utf-8")
            progress_lines: list[str] = []
            calls = {"n": 0}

            def fake_chat(model, messages, **kwargs):
                calls["n"] += 1
                sys_txt = messages[0].get("content", "") if messages else ""
                # First call (nano-solo single_retry) fails verify -> triggers auto-escalation to gvs5h-nano-swarm32k
                if calls["n"] == 1:
                    return "### FILE: ok.py\n```python\nVAL = 1\n```\n### NOTES\nwrong\n"
                if "Write a tight strategy" in sys_txt:
                    return "### PLAN\nSet VAL=42\n### TASKS\n- [todo] Set VAL=42"
                if "FIRST WORKER" in sys_txt:
                    return "### NOTES\nNeed VAL=42\n### NEXT\n- update ok.py"
                if "PRIMARY manager" in sys_txt:
                    return "### STATUS\ncontinue\n### NEXT\nSet VAL=42\n### TASKS\n- [todo] Set VAL=42"
                return "### FILE: ok.py\n```python\nVAL = 42\n```\n### STATUS\nsolved\n### NOTES\nfixed\n"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "check_mac_resources", return_value=(True, {"free_pct": 40})), \
                 mock.patch.object(solver, "gateway_decision", return_value={"fanout_tier": "tight_2", "focus_mode": "edge_cases", "verdict": "accept_lead"}), \
                 mock.patch.object(solver, "fetch_monitor_state", return_value=None), \
                 mock.patch.object(solver, "_execute_tool_worker_attempt", return_value={"answer": "done", "files": {}, "notes": "", "cancelled": False}), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_chat):
                res = solver.solve_task(
                    task="Set VAL to 42 in ok.py",
                    workdir=workdir,
                    preset="nano-solo",
                    output_files=["ok.py"],
                    verify_cmd=f'{sys.executable} -c "import ok; assert ok.VAL == 42"',
                    max_iters=1,
                    on_progress=progress_lines.append,
                )
            self.assertTrue(res["passed"])
            self.assertEqual(res["preset"], "gvs5h-nano-swarm32k")
            self.assertTrue(any("auto-escalating nano-solo to gvs5h-nano-swarm32k" in p for p in progress_lines))

    def test_home_race_managerless_and_gvs5h_offload_dynamic_3080_tiers(self) -> None:
        from gvs5h_local import solver

        with tempfile.TemporaryDirectory() as workdir:
            Path(workdir, "x.py").write_text("X = 0\n", encoding="utf-8")
            seen_models: list[str] = []
            progress: list[str] = []

            def fake_race_chat(model, messages, **kwargs):
                seen_models.append(model)
                if len(seen_models) <= 2:
                    return "### FILE: x.py\n```python\nX = 1\n```\n### NOTES\nwrong\n"
                return "### FILE: x.py\n```python\nX = 7\n```\n### NOTES\nfixed\n"

            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
                 mock.patch.object(solver, "check_mac_resources", return_value=(True, {"free_pct": 50})), \
                 mock.patch.object(solver, "gateway_decision", return_value={"tier": "fast_single"}), \
                 mock.patch.object(solver, "fetch_monitor_state", return_value=None), \
                 mock.patch.object(solver, "gateway_chat", side_effect=fake_race_chat):
                res = solver.solve_task(
                    task="Set X = 7 in x.py",
                    workdir=workdir,
                    preset="home-race",
                    output_files=["x.py"],
                    verify_cmd=f'{sys.executable} -c "import x; assert x.X == 7"',
                    max_iters=2,
                    on_progress=progress.append,
                )
            self.assertTrue(res["passed"])
            self.assertIn("qwen4-35b-a3b", seen_models)
            self.assertIn("qwen4-m5-pro", seen_models)
            self.assertTrue(any("managerless" in p for p in progress))
            self.assertFalse(any("planning via" in p for p in progress))

            # Verify gvs5h-offload carries size-tiered 3080 test board pools (32K / 64K / 256K)
            with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}):
                _, off_cfg = presets.get_preset("gvs5h-offload")
            by_sz = off_cfg["test_board_pool_by_size"]
            self.assertEqual(len(by_sz["compact_32k"]), 4)
            self.assertEqual(by_sz["compact_32k"][0], "qwen4-3080-swarm")
            self.assertEqual(by_sz["mid_64k"], ["qwen4-3080", "qwen4-3080"])
            self.assertEqual(by_sz["large_256k"], ["qwen4-3080-256k"])

    def test_compact_tool_wire_format_slashes_cluster_status_and_avoids_json_escaping(self) -> None:
        raw_cluster = {
            "active_session": {
                "session_id": "gvs5h-123",
                "cwd": "/work",
                "preset": "auto",
                "sticky_4090_tier": "apex",
                "orchestrator_model": "mistral5-nano",
                "reasoning_effort": "high",
            },
            "gateway_healthy": True,
            "gateway_base": "https://example.ts.net/v1",
            "machines": {
                "rtx_4090_basalt": {"models": ["mistral5-nano"], "available": True, "active_model": "mistral5-nano"},
                "apple_m5_pro_splash": {"models": ["qwen4-m5-pro"], "available": True, "free_pct": 52},
                "rtx_3080_strata": {"models": ["qwen4-3080"], "available": True, "active_model": "qwen4-3080"},
                "ps5_ps5lm": {"models": ["jev-decision"], "available": True},
            },
            "presets": {f"preset-{i}": {"desc": "Long verbose description " * 6, "engine": "home", "max_parallel": 4} for i in range(20)},
        }
        compact_cluster = acp_bridge.format_tool_result_compact("cluster_status", raw_cluster)
        self.assertLess(len(compact_cluster), 180)
        self.assertIn("4090=avail:mistral5-nano", compact_cluster)
        self.assertIn("m5=avail:52%", compact_cluster)
        self.assertNotIn("Long verbose description", compact_cluster)

        raw_read = {"path": "a.py", "total_lines": 2, "start_line": 1, "end_line": 2, "content": '1: x = "hi"\n2: y = 2'}
        compact_read = acp_bridge.format_tool_result_compact("read_file", raw_read)
        self.assertTrue(compact_read.startswith("a.py 1-2/2\n"))
        self.assertIn('1: x = "hi"\n2: y = 2', compact_read)
        self.assertNotIn('\\"', compact_read)

        raw_err = {"error": "boom"}
        self.assertEqual(acp_bridge.format_tool_result_compact("run_command", raw_err), "ERR:boom")

        raw_solve = {
            "passed": False,
            "preset": "gvs5h-nano-swarm32k",
            "primary_model": "mistral5-nano",
            "elapsed_s": 120.5,
            "calls": 8,
            "files_written": [],
            "verify": {"ran": True, "passed": False, "returncode": 2, "output": "pytest: error"},
            "artifact_dir": "/tmp/runs/20261220_abc",
        }
        compact_solve = acp_bridge.format_tool_result_compact("gvs5h_solve", raw_solve)
        self.assertIn("pass=0", compact_solve)
        self.assertIn("rc=2", compact_solve)
        self.assertIn("art=/tmp/runs/20261220_abc", compact_solve)

        # Verify _resolve_readable_path allows reading inside DEFAULT_ARTIFACT_ROOT
        art_file = acp_bridge.DEFAULT_ARTIFACT_ROOT / "ut_check_notes.md"
        resolved = acp_bridge._resolve_readable_path("/tmp", str(art_file))
        self.assertEqual(str(resolved), os.path.realpath(str(art_file)))

    def test_ps5_watchdog_nudges_then_wraps_spinning_loop_without_hard_cap(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            (Path(workdir) / "note.txt").write_text("hello world\n", encoding="utf-8")
            wd_calls: list[dict] = []
            seen_tool_contents: list[str] = []
            stream_calls = {"n": 0}

            def fake_wd(goal_text, **kwargs):
                wd_calls.append(dict(kwargs))
                if kwargs.get("nudges_sent", 0) == 0:
                    return {"action": "nudge_synthesize", "reason": "repeating_tools", "elapsed_s": 0.12, "source": "ps5"}
                return {"action": "force_wrap", "reason": "repeating_tools", "elapsed_s": 0.11, "source": "ps5"}

            def fake_stream(model, messages, **kwargs):
                stream_calls["n"] += 1
                if kwargs.get("tools") is None:
                    self.assertIn("PS5 progress watchdog", messages[-1]["content"])
                    self.assertNotIn("max_tokens", kwargs)
                    self.assertEqual(kwargs.get("reasoning_effort"), "low")
                    return {"content": "Wrapped up findings cleanly.", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "cancelled": False, "usage": {}}
                for m in messages:
                    if m.get("role") == "tool":
                        seen_tool_contents.append(str(m.get("content") or ""))
                # Intentionally repeat the exact same read_file call every round
                return {
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [
                        {
                            "id": f"tc_dup_{stream_calls['n']}",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "cancelled": False,
                    "usage": {},
                }

            fake_route = ("mistral5-nano", {"solve_preset": "nano-solo", "batch_preset": "gvs5h-nano-swarm32k", "work_type": "research", "tooling_domain": "none", "excluded": [], "cluster": {"ps5": {"available": True}}}, "")
            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "MAX_TOOL_ROUNDS", 0), \
                 mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=fake_route), \
                 mock.patch.object(acp_bridge, "evaluate_turn_progress_ps5", side_effect=fake_wd), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "_notify"):
                s = acp_bridge._load_or_create_session("wd-spin", cwd=workdir)
                s["preset"] = "auto"
                res = acp_bridge._handle_prompt("wd-spin", {"prompt": [{"type": "text", "text": "Check note.txt"}]})

            self.assertEqual(res["stopReason"], "end_turn")
            self.assertEqual(len(wd_calls), 2)
            self.assertTrue(any("[watchdog:nudge reason=repeating_tools]" in c for c in seen_tool_contents))
            self.assertEqual(s["messages"][-1]["content"], "Wrapped up findings cleanly.")

    def test_gvs5h_solve_does_not_inherit_stale_chat_turn_tool_mode(self) -> None:
        with tempfile.TemporaryDirectory() as workdir:
            seen_kwargs: dict = {}

            def fake_solve(**kwargs):
                seen_kwargs.update(kwargs)
                return {
                    "task_id": "t1",
                    "passed": True,
                    "preset": kwargs["preset"],
                    "primary_model": "mistral5-nano",
                    "slot_4090": "mistral5-nano",
                    "verify": {"ran": True, "passed": True, "returncode": 0, "output": "ok"},
                }

            s = {
                "id": "solve-tm",
                "cwd": workdir,
                "preset": "auto",
                "sticky_4090_tier": "apex",
                "cancel_event": threading.Event(),
                # Stale chat-turn route from a short user follow-up ("continue")
                "_turn_route": {"tool_mode": "standard", "tooling_domain": "web_api", "cluster": {}},
            }
            with mock.patch.object(acp_bridge, "solve_task", side_effect=fake_solve), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._tool_gvs5h_solve(
                    "solve-tm",
                    s,
                    "tc-solve",
                    {
                        "task": "Implement multi-file local shim",
                        "preset": "gvs5h-nano-swarm32k",
                        "output_files": ["a.py", "b.py"],
                        "verify_cmd": "pytest",
                    },
                )
            self.assertIsNone(seen_kwargs.get("tool_mode"))
            self.assertEqual(seen_kwargs.get("tooling_domain"), "web_api")

    def test_triage_task_uses_ps5lm_strict_enum_schema(self) -> None:
        captured: dict = {}

        def fake_decision(instructions, contexts, schema, **kwargs):
            captured["schema"] = schema
            return {
                "decisions": [
                    {
                        "fields": {
                            "tier": {"value": "multiagent_standard"},
                            "reason": {"value": "iterative_verification"},
                        }
                    }
                ]
            }

        with mock.patch.object(acp_bridge, "gateway_decision", side_effect=fake_decision):
            out = acp_bridge._tool_triage_task({"task": "Build and verify multi-file service"})
        self.assertEqual(out["tier"], "multiagent_standard")
        self.assertEqual(out["reason"], "iterative_verification")
        props = (captured.get("schema") or {}).get("properties") or {}
        for field_name, spec in props.items():
            if spec.get("type") == "string":
                self.assertIn("enum", spec, f"PS5LM rejects free-text string field {field_name!r}")

    def test_premature_mid_turn_narration_auto_continues_and_distinct_cmds_not_dup(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            (Path(workdir) / "f.txt").write_text("v1\n", encoding="utf-8")
            wd_calls: list[dict] = []
            step = {"n": 0}

            def fake_stream(model, messages, **kwargs):
                step["n"] += 1
                if step["n"] == 1:
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"f.txt"}'}}
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                if step["n"] == 2:
                    # Simulate model narrating next step without emitting tool_calls
                    return {
                        "content": "I'll now run the verification check on f.txt.",
                        "reasoning": "",
                        "tool_calls": [],
                        "finish_reason": "stop",
                        "cancelled": False,
                        "usage": {},
                    }
                if step["n"] == 3:
                    # After auto-continue, file changed -> same read_file now returns NEW output (must NOT trip dup)
                    (Path(workdir) / "f.txt").write_text("v2 updated\n", encoding="utf-8")
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"f.txt"}'}}
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                return {
                    "content": "Verified f.txt updated to v2.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {},
                }

            fake_route = ("mistral5-nano", {"solve_preset": "nano-solo", "batch_preset": "gvs5h-nano-swarm32k", "work_type": "single_code", "tooling_domain": "none", "excluded": [], "cluster": {"ps5": {"available": True}}}, "")
            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "MAX_TOOL_ROUNDS", 0), \
                 mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=fake_route), \
                 mock.patch.object(acp_bridge, "evaluate_turn_progress_ps5", side_effect=lambda *a, **kw: wd_calls.append(kw) or {"action": "continue", "reason": "making_progress", "source": "ps5"}), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "_notify"):
                s = acp_bridge._load_or_create_session("cont-ut", cwd=workdir)
                s["preset"] = "auto"
                res = acp_bridge._handle_prompt("cont-ut", {"prompt": [{"type": "text", "text": "Update and verify f.txt"}]})

            self.assertEqual(res["stopReason"], "end_turn")
            self.assertEqual(step["n"], 4)
            self.assertEqual(wd_calls, [])
            self.assertEqual(s["messages"][-1]["content"], "Verified f.txt updated to v2.")

    def test_sticky_apex_blocks_accidental_35b_downgrade_and_prompts_advertise_nano_1m(self):
        """When already sticky on Mistral 5 Nano 1M in auto mode, unasked 35B overrides upgrade to Nano 1M."""
        solve_spec = next(t for t in acp_bridge.TOOL_SPECS if t["function"]["name"] == "gvs5h_solve")
        desc = solve_spec["function"]["description"]
        self.assertIn("gvs5h-nano-board", desc)
        self.assertIn("1M", desc)

        s = {"preset": "auto", "cwd": "/tmp", "sticky_4090_tier": "apex", "_last_user_text": "Implement the full feature end to end"}
        sys_p = acp_bridge._system_prompt(s, orch_model="mistral5-nano")
        self.assertIn("gvs5h-nano-board", sys_p)
        self.assertIn("1M", sys_p)

        # Unasked 35B preset override in auto+apex mode upgrades to Mistral 5 Nano 1M equivalents
        self.assertEqual(acp_bridge._guard_sticky_apex_preset(s, "gvs5h-qwen4-256k-board"), "gvs5h-nano-board")
        self.assertEqual(acp_bridge._guard_sticky_apex_preset(s, "apex-multi"), "nano-solo")
        self.assertEqual(acp_bridge._guard_sticky_apex_preset(s, "home-race"), "nano-solo")
        # Explicit user request for qwen4/35B is honored
        s_explicit = dict(s, _last_user_text="Please run this on gvs5h-qwen4-256k-board")
        self.assertEqual(acp_bridge._guard_sticky_apex_preset(s_explicit, "gvs5h-qwen4-256k-board"), "gvs5h-qwen4-256k-board")
        # Non-apex or daily mode leaves preset untouched
        s_daily = {"preset": "daily", "cwd": "/tmp", "sticky_4090_tier": "home", "_last_user_text": "fix it"}
        self.assertEqual(acp_bridge._guard_sticky_apex_preset(s_daily, "gvs5h-qwen4-256k-board"), "gvs5h-qwen4-256k-board")

    def test_compaction_pins_user_constraints_verbatim_and_forwards_to_solve(self):
        """Mid-thread user rejections ('I do not want custom firmware') must survive repeated
        compactions verbatim and be forwarded into fresh-context gvs5h_solve prompts."""
        with tempfile.TemporaryDirectory() as td:
            s: dict = {
                "id": "pin-ut",
                "cwd": td,
                "preset": "auto",
                "messages": [
                    {"role": "user", "content": "Investigate camera local boot flow"},
                ],
                "_turn_route": {"cluster": {"m5_pro": {"available": True}, "rtx3080": {"available": True}}},
            }
            # Add mid-thread user constraint + bulky tool outputs to exceed compaction trigger
            for i in range(8):
                s["messages"].append({"role": "assistant", "content": f"Step {i}", "tool_calls": [{"id": f"tc{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
                s["messages"].append({"role": "tool", "tool_call_id": f"tc{i}", "name": "read_file", "content": "X" * 35000})
                if i == 2:
                    s["messages"].append({"role": "user", "content": "<t3_code_instructions>ignored</t3_code_instructions>\nI do not want custom firmware or Thingino. Stock firmware only."})
                    s["messages"].append({"role": "user", "_internal": True, "content": "Continue autonomously: execute next step"})
            for i in range(6):
                s["messages"].append({"role": "assistant", "content": f"Tail {i}"})
                s["messages"].append({"role": "user", "_internal": True, "content": "Continue autonomously: keep going"})

            sys_msg = {"role": "system", "content": "sys"}
            captured_comp_prompts: list[str] = []

            def fake_gateway_chat(model, messages, **kwargs):
                captured_comp_prompts.append(messages[1]["content"])
                return "Technical handoff summary (without repeating constraints)."

            with mock.patch.object(acp_bridge, "gateway_chat", side_effect=fake_gateway_chat), \
                 mock.patch.object(acp_bridge, "_persist_session"), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._maybe_compact_session("pin-ut", s, "qwen4-3080-swarm", sys_msg)

            self.assertEqual(len(captured_comp_prompts), 1)
            self.assertIn("I do not want custom firmware or Thingino. Stock firmware only.", captured_comp_prompts[0])
            comp_msg = s["messages"][1]["content"]
            self.assertIn("Pinned User Instructions & Hard Constraints", comp_msg)
            self.assertIn("I do not want custom firmware or Thingino. Stock firmware only.", comp_msg)
            self.assertNotIn("Continue autonomously", comp_msg)
            self.assertNotIn("<t3_code_instructions>", comp_msg)

            # Verify _tool_gvs5h_solve automatically forwards the session's hard constraint into solve_task
            captured_solve_task: dict = {}

            def fake_solve(**kwargs):
                captured_solve_task.update(kwargs)
                return {"passed": True, "preset": "nano-solo", "primary_model": "mistral5-nano", "verify": {}}

            with mock.patch.object(acp_bridge, "solve_task", side_effect=fake_solve), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._tool_gvs5h_solve("pin-ut", s, "tc_s", {"task": "Update registry and stream generator"})

            self.assertIn("I do not want custom firmware or Thingino. Stock firmware only.", captured_solve_task["task"])
            self.assertIn("override any repo docs", captured_solve_task["task"])

            # Verify user_directives persist across ACP process restarts
            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": td}):
                s["effort"] = None
                acp_bridge._persist_session(s)
                acp_bridge._SESSIONS.clear()
                reloaded = acp_bridge._load_or_create_session("pin-ut", cwd=td)
                self.assertIn("I do not want custom firmware or Thingino. Stock firmware only.", reloaded["user_directives"])

    def test_deferred_solve_promises_trigger_dispatch_nudge_and_compaction_tracks_inspected_files(self):
        """Promising to dispatch gvs5h-nano-board twice while only calling read_file must inject an inline
        [harness:dispatch] nudge and notify the watchdog with deferred_solves=2."""
        with tempfile.TemporaryDirectory() as td:
            state_dir = str(Path(td) / "state")
            workdir = str(Path(td) / "work")
            Path(workdir).mkdir()
            (Path(workdir) / "a.py").write_text("A = 1\n", encoding="utf-8")
            (Path(workdir) / "b.py").write_text("B = 2\n", encoding="utf-8")

            step = {"n": 0}
            wd_seen: list[dict] = []

            def fake_stream(model, messages, **kwargs):
                step["n"] += 1
                if step["n"] == 1:
                    return {
                        "content": "I am dispatching the implementation to gvs5h-nano-board now.",
                        "reasoning": "",
                        "tool_calls": [
                            {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                if step["n"] == 2:
                    return {
                        "content": "I'm reviewing the routes, then I'll dispatch the code change with gvs5h-nano-board.",
                        "reasoning": "",
                        "tool_calls": [
                            {"id": "r2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}}
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                return {
                    "content": "Done.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {},
                }

            fake_route = (
                "mistral5-nano",
                {
                    "solve_preset": "gvs5h-nano-board",
                    "batch_preset": "cascade-8",
                    "work_type": "hard_reasoning",
                    "tooling_domain": "none",
                    "excluded": [],
                    "cluster": {"ps5": {"available": True}},
                },
                "",
            )
            with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                 mock.patch.object(acp_bridge, "MAX_TOOL_ROUNDS", 0), \
                 mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=fake_route), \
                 mock.patch.object(
                     acp_bridge,
                     "evaluate_turn_progress_ps5",
                     side_effect=lambda *a, **kw: wd_seen.append(kw) or {"action": "continue", "reason": "making_progress", "source": "ps5"},
                 ), \
                 mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._SESSIONS.clear()
                s = acp_bridge._load_or_create_session("def-ut", cwd=workdir)
                s["preset"] = "auto"
                res = acp_bridge._handle_prompt("def-ut", {"prompt": [{"type": "text", "text": "Fix the shim"}]})

            self.assertEqual(res["stopReason"], "end_turn")
            self.assertEqual(len(wd_seen), 1)
            self.assertEqual(wd_seen[0]["deferred_solves"], 2)
            self.assertEqual(wd_seen[0]["inspect_since_solve"], 2)
            tool_msgs = [m["content"] for m in s["messages"] if m.get("role") == "tool"]
            self.assertTrue(any("[harness:dispatch]" in t for t in tool_msgs), tool_msgs)
            self.assertEqual(s["inspected_files"], ["a.py", "b.py"])


class TestPs5lmWatchTool(unittest.TestCase):
    def _run(self, args, stdout='{"paused": true}', rc=0, local=False):
        done = subprocess.CompletedProcess([], rc, stdout=stdout, stderr="boom" if rc else "")
        with mock.patch.object(acp_bridge.os.path, "exists", return_value=local), \
             mock.patch.object(acp_bridge.subprocess, "run", return_value=done) as run:
            out = acp_bridge._tool_ps5lm_watch(args)
        return out, (run.call_args[0][0] if run.called else None)

    def test_pause_goes_over_ssh_with_hours(self):
        out, cmd = self._run({"action": "pause", "hours": 2.5})
        self.assertEqual(out, {"paused": True})
        self.assertEqual(cmd[0], "ssh")
        self.assertEqual(cmd[-2:], ["pause", "2.5"])

    def test_runs_locally_on_control_plane(self):
        _, cmd = self._run({"action": "status"}, local=True)
        self.assertNotEqual(cmd[0], "ssh")
        self.assertEqual(cmd[-1], "status")

    def test_rejects_bad_input_without_running(self):
        for args in ({"action": "pause", "hours": 48}, {"action": "pause", "hours": -1}, {"action": "kill"}):
            out, cmd = self._run(args)
            self.assertIn("error", out)
            self.assertIsNone(cmd)

    def test_command_failure_is_an_error(self):
        out, _ = self._run({"action": "resume"}, stdout="", rc=255)
        self.assertIn("error", out)

    def test_tool_is_registered(self):
        names = [t["function"]["name"] for t in acp_bridge.TOOL_SPECS]
        self.assertIn("ps5lm_watch", names)
        self.assertEqual(acp_bridge.TOOL_KINDS["ps5lm_watch"], "other")


class TestGvs5hOvernightPreset(unittest.TestCase):
    def test_preset_config_matches_strongest_nano_with_max_ctx_helpers(self) -> None:
        with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}):
            all_p = presets.list_presets()
            cfg = presets.load_config()
        self.assertIn("gvs5h-overnight", all_p)
        ds = all_p["gvs5h-overnight"]
        nano = all_p["gvs5h-nano-audit"]
        self.assertEqual(ds["slot_4090"], "deepseek-v4.1-flash")
        self.assertEqual(ds["model"], "deepseek-v4.1-flash")
        self.assertEqual(ds["auditor_model"], "mistral5-3080")
        self.assertEqual(ds["cutoff_model"], "qwen4-m5-pro")
        self.assertEqual(ds["engine"], "lead_fleet")
        self.assertEqual(ds["pin_3080_profile"], "mistral5")
        self.assertEqual(ds["mgr_effort"], nano["mgr_effort"])
        self.assertEqual(ds["plan_effort"], "xhigh")
        self.assertEqual(ds["wrk_effort"], "high")
        self.assertEqual(ds["multi_max_iters"], nano["multi_max_iters"])
        self.assertEqual(ds["auditor_effort"], nano["auditor_effort"])
        self.assertTrue(ds["uses_m5"])
        # Zero-swap helper pool: M5 Pro 1M + pinned mistral5-3080 (zero 3080 swap ping-pong!)
        self.assertEqual(ds["test_board_pool"], ["qwen4-m5-pro", "mistral5-3080"])
        self.assertEqual(ds["test_board_decision_model"], "jev-decision")
        self.assertEqual(cfg["model_ctx"]["deepseek-v4.1-flash"], 1048576)
        self.assertEqual(cfg["model_ctx"]["qwen4-m5-pro"], 1048576)
        self.assertEqual(cfg["model_ctx"]["qwen4-3080-256k"], 262144)
        self.assertEqual(cfg["model_hard_max_tokens"]["deepseek-v4.1-flash"], 240000)

    def test_deepseek_image_turn_and_followup_use_native_vision(self) -> None:
        cluster = {node: {"available": True} for node in ("rtx4090", "rtx3080", "m5_pro")}
        with mock.patch.object(acp_bridge, "_poll_cluster_availability", return_value=cluster), mock.patch.object(acp_bridge, "_notify"):
            for preset in ("gvs5h-overnight", "gvs5h-relay"):
                session = {"preset": preset, "messages": []}
                for attach in (True, False):
                    model, route, _ = acp_bridge._triage_prompt_route("img", session, "Read it", needs_vision=attach)
                    self.assertEqual(model, "deepseek-v4.1-flash")
                    self.assertFalse(route["unavailable"])
                    self.assertFalse(route["direct_solve"])
                    session["messages"].append({"role": "user", "content": [{"type": "image_url"}]})
                _, route, _ = acp_bridge._triage_prompt_route("vid", session, "Watch it", needs_video=True)
                self.assertTrue(route["unavailable"])

    def test_triage_swarm_explore_and_solves_use_max_ctx_helpers_and_lock_4090_to_deepseek(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s = {
                "id": "ds-test",
                "cwd": td,
                "preset": "gvs5h-overnight",
                "effort": "high",
                "messages": [],
                "user_directives": [],
                "inspected_files": [],
                "cancel_event": threading.Event(),
            }
            full_cluster = {
                "rtx4090": {"available": True, "state": "idle"},
                "m5_pro": {"available": True},
                "rtx3080": {"available": True},
                "ps5": {"available": True},
            }
            with mock.patch.object(acp_bridge, "_poll_cluster_availability", return_value=full_cluster), \
                 mock.patch.object(acp_bridge, "_notify"):
                model, route, hint = acp_bridge._triage_prompt_route("ds-test", s, "Solve this hard bug")
            # Opus B3: DeepSeek has supports_tools=false, so ACP orchestrates from a tool-capable non-4090 helper
            # (keeping DeepSeek warm on the 4090 with zero KV eviction while enabling read_file/gvs5h_solve!).
            cat_ds = presets.get_catalog()
            self.assertTrue(cat_ds.supports_tools(model))
            self.assertNotEqual(cat_ds.node_of(model), "rtx4090")
            self.assertEqual(route["solve_preset"], "gvs5h-overnight")
            self.assertEqual(route["batch_preset"], "auto")
            self.assertEqual(hint, "")

            # Full toolset enabled including swarm_explore
            tool_names = [t["function"]["name"] for t in acp_bridge._tool_specs_for_preset("gvs5h-overnight")]
            self.assertIn("swarm_explore", tool_names)
            self.assertIn("gvs5h_solve", tool_names)
            self.assertIn("gvs5h_batch", tool_names)

            # swarm_explore uses max-ctx M5 Pro (1M) + 3080 (256K), never 64K qwen4-3080
            s["_turn_route"] = route
            explore_models: list[str] = []
            def fake_explore_chat(m: str, *a: Any, **kw: Any) -> dict[str, Any]:
                explore_models.append(m)
                return {"content": "done", "tool_calls": []}

            with mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_explore_chat), \
                 mock.patch.object(acp_bridge, "gateway_chat", side_effect=lambda m, *a, **kw: (explore_models.append(m), "done")[1]), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._tool_swarm_explore(
                    "ds-test",
                    s,
                    "tc-exp",
                    {"tasks": [{"id": "a", "prompt": "check a"}, {"id": "b", "prompt": "check b"}]},
                )
            self.assertTrue(explore_models)
            self.assertTrue(set(explore_models).issubset({"qwen4-m5-pro", "qwen4-3080-256k"}), explore_models)
            self.assertNotIn("qwen4-3080", explore_models)

            # gvs5h_solve stays locked to gvs5h-overnight on the 4090
            captured: dict[str, Any] = {}
            def fake_solve(**kwargs: Any) -> dict[str, Any]:
                captured.update(kwargs)
                return {"passed": True, "preset": kwargs["preset"], "primary_model": "deepseek-v4.1-flash"}

            with mock.patch.object(acp_bridge, "solve_task", side_effect=fake_solve), \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._tool_gvs5h_solve("ds-test", s, "tc1", {"task": "Edit x.py", "preset": "gvs5h-nano-board"})
            self.assertEqual(captured["preset"], "gvs5h-overnight")

    def test_acp_micro_stepping_emits_batch_hint_and_escalates_to_ps5_watchdog(self) -> None:
        """Consecutive near-identical parameterized run_command calls must emit an inline [harness:batch] hint
        at streak 6 and alert the PS5 progress watchdog at streak 10."""
        from gvs5h_local import router

        # PS5 fallback recognizes template_streak >= 10 as repeating_tools
        wd = router.evaluate_turn_progress_ps5(
            "Inspect binary offsets",
            round_idx=10,
            tool_counts={"run_command": 10},
            recent_rounds=[f"r{i}:run_command(ok,1014c)" for i in range(1, 11)],
            template_streak=10,
            decision_fn=lambda *a, **kw: {},
        )
        self.assertEqual(wd["action"], "nudge_synthesize")
        self.assertEqual(wd["reason"], "repeating_tools")

        with tempfile.TemporaryDirectory() as td:
            state_dir = os.path.join(td, "state")
            workdir = os.path.join(td, "work")
            os.makedirs(workdir, exist_ok=True)
            sid = "batch-hint-test"
            step = {"i": 0}
            seen_wd_streaks: list[int] = []
            seen_batch_hints: list[int] = []

            def fake_stream(model, messages, **kwargs):
                i = step["i"]
                step["i"] += 1
                if messages and "[harness:batch]" in str(messages[-1].get("content") or ""):
                    seen_batch_hints.append(i)
                if i < 10:
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {
                                "id": f"tc{i}",
                                "type": "function",
                                "function": {
                                    "name": "run_command",
                                    "arguments": json.dumps({"command": f"echo offset={0x1000 + i * 0x100}"}),
                                },
                            }
                        ],
                        "finish_reason": "tool_calls",
                        "cancelled": False,
                        "usage": {},
                    }
                return {
                    "content": "Finished with batched summary.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {},
                }

            def fake_wd(*args, **kwargs):
                seen_wd_streaks.append(int(kwargs.get("template_streak", 0)))
                return {"action": "continue", "reason": "making_progress", "source": "ps5", "elapsed_s": 0.1}

            fake_route = (
                "deepseek-v4.1-flash",
                {
                    "solve_preset": "gvs5h-overnight",
                    "batch_preset": "gvs5h-overnight",
                    "work_type": "research",
                    "tooling_domain": "none",
                    "excluded": [],
                    "cluster": {
                        "rtx4090": {"available": True},
                        "rtx3080": {"available": True},
                        "m5_pro": {"available": True},
                        "ps5": {"available": True},
                    },
                },
                "",
            )
            try:
                with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                     mock.patch.object(acp_bridge, "MAX_TOOL_ROUNDS", 0), \
                     mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=fake_route), \
                     mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                     mock.patch.object(acp_bridge, "evaluate_turn_progress_ps5", side_effect=fake_wd), \
                     mock.patch.object(acp_bridge, "_notify"):
                    s = acp_bridge._load_or_create_session(sid, cwd=workdir)
                    s["preset"] = "gvs5h-overnight"
                    out = acp_bridge._handle_prompt(sid, {"prompt": [{"type": "text", "text": "Sweep offsets"}]})
                self.assertEqual(out["stopReason"], "end_turn")
                # Inline [harness:batch] hint fired after rounds 6 and 10 (seen on rounds 7 and 11 -> indices 6 and 10)
                self.assertEqual(seen_batch_hints, [6, 10])
                # PS5 watchdog alerted at template_streak == 10
                self.assertIn(10, seen_wd_streaks)
            finally:
                acp_bridge._SESSIONS.pop(sid, None)

    def test_loop_detected_retries_cleanly_without_poisoning_history(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir:
            sid = "test-loop-recover"
            calls: list[dict] = []

            def fake_stream(model, messages, **kwargs):
                calls.append({
                    "model": model,
                    "temp": kwargs.get("temperature"),
                    "top_p": kwargs.get("top_p"),
                    "presence_penalty": kwargs.get("presence_penalty"),
                    "last_user": messages[-1].get("content"),
                })
                if len(calls) == 1:
                    return {
                        "content": "Partial text before loop",
                        "reasoning": "",
                        "tool_calls": [],
                        "finish_reason": "repetition_loop",
                        "cancelled": False,
                        "loop_detected": True,
                        "loop_detail": "content period=3 run=48c",
                        "usage": {},
                    }
                return {
                    "content": "Clean final answer.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "loop_detected": False,
                    "loop_detail": "",
                    "usage": {},
                }

            fake_route = (
                "deepseek-v4.1-flash",
                {"solve_preset": "gvs5h-overnight", "batch_preset": "gvs5h-overnight", "work_type": "hard_reasoning", "tooling_domain": "none", "excluded": [], "cluster": {}},
                "",
            )
            try:
                with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                     mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=fake_route), \
                     mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=fake_stream), \
                     mock.patch.object(acp_bridge, "_notify"):
                    s = acp_bridge._load_or_create_session(sid, cwd=workdir)
                    s["preset"] = "gvs5h-overnight"
                    out = acp_bridge._handle_prompt(sid, {"prompt": [{"type": "text", "text": "Fix camera"}]})
                self.assertEqual(out["stopReason"], "end_turn")
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[1]["temp"], 1.0)
                self.assertEqual(calls[1]["top_p"], 0.95)
                self.assertEqual(calls[1]["presence_penalty"], 0.5)
                self.assertIn("degenerate repetition loop", str(calls[1]["last_user"]))
                # Persisted history must not contain the aborted partial text or transient nudge
                persisted = [m.get("content") for m in s["messages"]]
                self.assertNotIn("Partial text before loop", persisted)
                self.assertEqual(s["messages"][-1]["content"], "Clean final answer.")
            finally:
                acp_bridge._SESSIONS.pop(sid, None)

    def test_a_turn_is_judged_until_the_first_yes(self) -> None:
        """A second one would end the turn."""
        reply = {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "cancelled": False, "loop_detected": False, "usage": {}}
        call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        replies = [{**reply, "tool_calls": [call]}, {**reply, "loop_detected": True, "loop_detail": "reasoning_judge circles=2x"},
                   {**reply, "tool_calls": [call]}, {**reply, "content": "Done."}]
        route = ("deepseek-v4.1-flash", {"solve_preset": "gvs5h-overnight", "batch_preset": "gvs5h-overnight", "work_type": "hard_reasoning",
                                         "tooling_domain": "none", "excluded": [], "cluster": {}}, "")
        sid = "judged-once"
        self.addCleanup(acp_bridge._SESSIONS.pop, sid, None)
        with tempfile.TemporaryDirectory() as state_dir, tempfile.TemporaryDirectory() as workdir, \
             mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
             mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=route), \
             mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=replies) as asked, \
             mock.patch.object(acp_bridge, "_notify"):
            acp_bridge._load_or_create_session(sid, cwd=workdir)["preset"] = "gvs5h-overnight"
            acp_bridge._handle_prompt(sid, {"prompt": [{"type": "text", "text": "Fix camera"}]})
        self.assertEqual([c.kwargs.get("judge") for c in asked.call_args_list], [None, None, False, False])

    def test_persistent_live_mistral_solver_reuses_warm_history_and_resets_at_750k(self) -> None:
        """Consecutive gvs5h_solve calls on Mistral 5 Nano must reuse the exact same system prompt,
        session_id, and prior conversation history on Basalt 4090, and reset once est_tokens >= 750K."""
        from gvs5h_local import worker_agent

        with tempfile.TemporaryDirectory() as td:
            state_dir = os.path.join(td, "state")
            workdir = os.path.join(td, "work")
            os.makedirs(workdir, exist_ok=True)
            sid = "live-mistral-ut"
            calls_seen: list[dict[str, Any]] = []

            def fake_worker_stream(model, messages, **kwargs):
                calls_seen.append({
                    "model": model,
                    "sys": messages[0]["content"],
                    "msg_count": len(messages),
                    "flow": (kwargs.get("headers") or {}).get("x-llm-flow-id", ""),
                    "sid": (kwargs.get("headers") or {}).get("x-session-id", ""),
                })
                return {
                    "content": f"Done turn {len(calls_seen)}",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 500, "completion_tokens": 20},
                }

            fake_cluster = {
                "rtx4090": {"available": True, "state": "available", "active_model": "mistral5-nano"},
                "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-256k"},
                "m5_pro": {"available": True, "state": "available", "free_pct": 60},
                "ps5": {"available": True, "state": "available"},
            }
            try:
                with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                     mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_worker_stream), \
                     mock.patch.object(acp_bridge, "_notify"):
                    s = acp_bridge._load_or_create_session(sid, cwd=workdir)
                    # Astra #6: Persistent live solver applies strictly to solo presets (never bypasses board/swarm/audit!)
                    s["preset"] = "nano-solo"
                    s["_turn_route"] = {"cluster": fake_cluster, "orchestrator_model": "qwen4-3080-256k"}

                    # Turn 1: starts live solver session on mistral5-nano
                    r1 = acp_bridge._tool_gvs5h_solve(sid, s, "tc1", {"task": "Inspect protocol step 1"})
                    self.assertTrue(r1["passed"])
                    self.assertEqual(calls_seen[0]["model"], "mistral5-nano")
                    self.assertEqual(calls_seen[0]["msg_count"], 2)
                    self.assertIsInstance(s.get("live_solver"), dict)
                    self.assertEqual(s["live_solver"]["turns"], 1)

                    # Turn 2: continues warm solver with byte-identical system prompt, flow_id, and appended history
                    r2 = acp_bridge._tool_gvs5h_solve(sid, s, "tc2", {"task": "Implement protocol step 2"})
                    self.assertTrue(r2["passed"])
                    self.assertEqual(calls_seen[1]["model"], "mistral5-nano")
                    self.assertEqual(calls_seen[1]["sys"], calls_seen[0]["sys"])
                    self.assertEqual(calls_seen[1]["flow"], calls_seen[0]["flow"])
                    self.assertEqual(calls_seen[1]["sid"], calls_seen[0]["sid"])
                    self.assertGreater(calls_seen[1]["msg_count"], calls_seen[0]["msg_count"])
                    self.assertEqual(s["live_solver"]["turns"], 2)

                    # Turn 3: once live_solver reaches 750K tokens, it resets cleanly to a fresh solver context
                    s["live_solver"]["est_tokens"] = 750000
                    r3 = acp_bridge._tool_gvs5h_solve(sid, s, "tc3", {"task": "Fresh task after 750k"})
                    self.assertTrue(r3["passed"])
                    self.assertEqual(calls_seen[2]["msg_count"], 2)
                    self.assertEqual(s["live_solver"]["turns"], 1)
            finally:
                acp_bridge._SESSIONS.pop(sid, None)

    def test_ps5_direct_solve_kickoff_bypasses_outer_orchestrator_and_keeps_3080_free(self) -> None:
        """When PS5 sets direct_solve=True on a Mistral coding turn, _handle_prompt must dispatch
        straight to the live 4090 solver with zero outer orchestrator gateway_chat_stream calls."""
        from gvs5h_local import router, worker_agent

        # 1) Router sets direct_solve=True for coding/RE and False for quick_chat / swarm_explore
        c_code = router.classify_work_ps5(
            "Implement AES key recovery in recover.py",
            decision_fn=lambda *a, **kw: {"work_type": "hard_reasoning", "needs_apex": True, "needs_manager": True, "direct_solve": True},
        )
        self.assertTrue(c_code["direct_solve"])
        c_exp = router.classify_work_ps5(
            "Use swarm_explore to check logs in parallel",
            decision_fn=lambda *a, **kw: {"work_type": "hard_reasoning", "needs_apex": True, "direct_solve": True},
        )
        self.assertFalse(c_exp["direct_solve"])
        c_chat = router.classify_work_ps5(
            "What is the cluster status?",
            decision_fn=lambda *a, **kw: {"work_type": "quick_chat", "needs_apex": False, "direct_solve": True},
        )
        self.assertFalse(c_chat["direct_solve"])

        # 2) End-to-end _handle_prompt bypasses outer orchestrator completely
        with tempfile.TemporaryDirectory() as td:
            state_dir = os.path.join(td, "state")
            workdir = os.path.join(td, "work")
            os.makedirs(workdir, exist_ok=True)
            sid = "ps5-kickoff-ut"
            worker_models: list[str] = []

            def fake_worker_stream(model, messages, **kwargs):
                worker_models.append(model)
                return {
                    "content": "Implemented fix directly on live 4090 solver.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "cancelled": False,
                    "usage": {"prompt_tokens": 400, "completion_tokens": 25},
                }

            fake_route = (
                "qwen4-3080-swarm",
                {
                    "mode": "auto",
                    "orchestrator_model": "qwen4-3080",
                    "solve_preset": "nano-solo",
                    "batch_preset": "cascade-28-32k",
                    "sticky_4090_tier": "apex",
                    "work_type": "hard_reasoning",
                    "direct_solve": True,
                    "tooling_domain": "none",
                    "tool_mode": "python",
                    "excluded": [],
                    "cluster": {
                        "rtx4090": {"available": True, "state": "available", "active_model": "mistral5-nano"},
                        "rtx3080": {"available": True, "state": "available"},
                        "m5_pro": {"available": True, "state": "available", "free_pct": 60},
                        "ps5": {"available": True, "state": "available"},
                    },
                },
                "",
            )
            try:
                with mock.patch.dict(os.environ, {"GVS5H_ACP_STATE_DIR": state_dir}), \
                     mock.patch.object(acp_bridge, "_triage_prompt_route", return_value=fake_route), \
                     mock.patch.object(acp_bridge, "gateway_chat_stream", side_effect=AssertionError("outer orchestrator must not run")), \
                     mock.patch.object(worker_agent, "gateway_chat_stream", side_effect=fake_worker_stream), \
                     mock.patch.object(acp_bridge, "_notify"):
                    s = acp_bridge._load_or_create_session(sid, cwd=workdir)
                    s["preset"] = "auto"
                    out = acp_bridge._handle_prompt(sid, {"prompt": [{"type": "text", "text": "Fix protocol parser bug"}]})
                self.assertEqual(out["stopReason"], "end_turn")
                self.assertEqual(worker_models, ["mistral5-nano"])
                self.assertEqual(s["messages"][-1]["role"], "assistant")
                self.assertIn("live 4090 solver", s["messages"][-1]["content"])
                self.assertEqual(s["live_solver"]["turns"], 1)
            finally:
                acp_bridge._SESSIONS.pop(sid, None)

    def test_cluster_status_separates_4090_muse_glimmer_and_3080_mistral5(self) -> None:
        fake_gw = {
            "healthy": True,
            "gateway_base": "https://example.ts.net/v1",
            "health": {"tier_4090": "strata"},
            "models": [
                "qwen4-35b-a3b",
                "mistral5-nano",
                "mistral5-nano-1m",
                "mistral5-nano-vision",
                "muse-glimmer-1.5",
                "muse-glimmer-1.5-1m",
                "muse-glimmer-1.5-swarm",
                "deepseek-v4.1-flash",
                "qwen4-m5-pro",
                "qwen4-3080",
                "mistral5-3080",
                "jev-decision",
            ],
        }
        fake_cluster = {
            "rtx4090": {"available": True, "state": "available", "active_model": "muse-glimmer-1.5"},
            "rtx3080": {"available": True, "state": "available", "active_model": "mistral5-3080"},
            "m5_pro": {"available": True, "state": "available", "free_pct": 55},
            "ps5": {"available": True, "state": "available"},
        }
        s = {"id": "cs-test", "cwd": "/tmp", "preset": "auto", "effort": "medium", "sticky_4090_tier": "glimmer"}
        with mock.patch.object(acp_bridge, "check_gateway_health", return_value=fake_gw), \
             mock.patch.object(acp_bridge, "_poll_cluster_availability", return_value=fake_cluster):
            out = acp_bridge._tool_cluster_status(s)
        m4090 = out["machines"]["rtx_4090_basalt"]["models"]
        m3080 = out["machines"]["rtx_3080_strata"]["models"]
        self.assertIn("muse-glimmer-1.5", m4090)
        self.assertIn("muse-glimmer-1.5-1m", m4090)
        self.assertIn("muse-glimmer-1.5-swarm", m4090)
        self.assertIn("mistral5-nano-1m", m4090)
        self.assertNotIn("mistral5-3080", m4090)
        self.assertIn("mistral5-3080", m3080)
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("glimmer-solo"), "muse-glimmer-1.5")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("gvs5h-glimmer-board"), "muse-glimmer-1.5")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("cascade-glimmer-8"), "muse-glimmer-1.5")
        self.assertEqual(acp_bridge.orchestrator_model_for_preset("cascade-glimmer-22"), "muse-glimmer-1.5-swarm")

    def test_config_options_expose_max_and_persist_across_reload(self) -> None:
        sid = "acp-max-persist-test"
        sent: list[dict] = []
        with tempfile.TemporaryDirectory() as td:
            try:
                with mock.patch.object(acp_bridge, "_state_dir", return_value=Path(td)), \
                     mock.patch.object(acp_bridge, "_send", side_effect=sent.append):
                    opts = acp_bridge.config_options(sid)
                    eff_opt = next(o for o in opts if o["id"] == "reasoning_effort")
                    self.assertEqual([o["value"] for o in eff_opt["options"]], ["none", "low", "medium", "high", "max"])

                    acp_bridge.handle_message({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "session/set_config_option",
                        "params": {"sessionId": sid, "configId": "reasoning_effort", "value": "max"},
                    })
                    self.assertEqual(len(sent), 1)
                    self.assertNotIn("error", sent[0])
                    self.assertEqual(acp_bridge._SESSIONS[sid]["effort"], "max")

                    # Reload from disk preserves "max" without clamping to "high".
                    acp_bridge._SESSIONS.pop(sid, None)
                    reloaded = acp_bridge._load_or_create_session(sid, cwd=td)
                    self.assertEqual(reloaded["effort"], "max")
            finally:
                acp_bridge._SESSIONS.pop(sid, None)

    def test_set_config_option_normalizes_legacy_xhigh_to_max(self) -> None:
        sid = "acp-xhigh-alias-test"
        sent: list[dict] = []
        with tempfile.TemporaryDirectory() as td:
            try:
                with mock.patch.object(acp_bridge, "_state_dir", return_value=Path(td)), \
                     mock.patch.object(acp_bridge, "_send", side_effect=sent.append):
                    # Start from "low" so a rejected "xhigh" RPC can never falsely pass.
                    acp_bridge.handle_message({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "session/set_config_option",
                        "params": {"sessionId": sid, "configId": "reasoning_effort", "value": "low"},
                    })
                    self.assertEqual(acp_bridge._SESSIONS[sid]["effort"], "low")

                    acp_bridge.handle_message({
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "session/set_config_option",
                        "params": {"sessionId": sid, "configId": "reasoning_effort", "value": "xhigh"},
                    })
                    self.assertEqual(len(sent), 2)
                    self.assertNotIn("error", sent[1])
                    eff_opt = next(o for o in sent[1]["result"]["configOptions"] if o["id"] == "reasoning_effort")
                    self.assertEqual(eff_opt["currentValue"], "max")
                    self.assertEqual(acp_bridge._SESSIONS[sid]["effort"], "max")
            finally:
                acp_bridge._SESSIONS.pop(sid, None)

    def test_tool_solve_and_batch_forward_session_effort_and_handle_blank_arg(self) -> None:
        sid = "acp-effort-forward-test"
        with tempfile.TemporaryDirectory() as td:
            try:
                with mock.patch.object(acp_bridge, "_state_dir", return_value=Path(td)):
                    s = acp_bridge._load_or_create_session(sid, cwd=td)
                    s["preset"] = "gvs5h-overnight"
                    s["effort"] = "max"

                    captured_solve: dict = {}

                    def fake_solve(**kw):
                        captured_solve.update(kw)
                        return {"passed": True, "preset": kw["preset"], "primary_model": "deepseek-v4.1-flash", "files_written": []}

                    with mock.patch.object(acp_bridge, "solve_task", side_effect=fake_solve), \
                         mock.patch.object(acp_bridge, "_notify"):
                        # Whitespace-only tool arg falls back cleanly to session effort ("max").
                        acp_bridge._tool_gvs5h_solve(sid, s, "tc1", {"task": "fix bug", "reasoning_effort": "   "})
                    self.assertEqual(captured_solve["reasoning_effort"], "max")

                    # Unset session effort passes None so preset-native defaults stay intact.
                    s["effort"] = None
                    captured_solve.clear()
                    with mock.patch.object(acp_bridge, "solve_task", side_effect=fake_solve), \
                         mock.patch.object(acp_bridge, "_notify"):
                        acp_bridge._tool_gvs5h_solve(sid, s, "tc2", {"task": "fix bug"})
                    self.assertIsNone(captured_solve["reasoning_effort"])

                    captured_batch: dict = {}

                    def fake_batch(**kw):
                        captured_batch.update(kw)
                        return {"results": [], "passed": 0, "total": 0}

                    s["effort"] = "low"
                    with mock.patch.object(acp_bridge, "solve_batch", side_effect=fake_batch), \
                         mock.patch.object(acp_bridge, "_notify"):
                        acp_bridge._tool_gvs5h_batch(
                            sid,
                            s,
                            "tc3",
                            {"tasks": [{"id": "a", "task": "do a"}], "reasoning_effort": "  "},
                        )
                    self.assertEqual(captured_batch["reasoning_effort"], "low")
            finally:
                acp_bridge._SESSIONS.pop(sid, None)


if __name__ == "__main__":
    unittest.main()
