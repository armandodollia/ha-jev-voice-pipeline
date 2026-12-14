"""Unit tests for full tool-calling workers, copy-on-write WorkerSandbox, and gateway tool_calls retry."""

from __future__ import annotations

import io
import json
import os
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
                # Big binary stays a zero-copy symlink (or NTFS hardlink on Windows without symlink privs)
                self.assertTrue(
                    (sbx1.root / "big.bin").is_symlink()
                    or os.path.samefile(sbx1.root / "big.bin", root / "big.bin")
                )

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
                    preset="apex-single",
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


if __name__ == "__main__":
    unittest.main()
