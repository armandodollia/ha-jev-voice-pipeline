"""Unit test for Gvs5hHarborAgent (mocked gateway + real temp-dir command execution)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext

import gvs5h_harbor_agent as gha


class _FakeEnv:
    def __init__(self, root: Path) -> None:
        self.root = root

    async def exec(self, command: str, cwd: str | None = None, env=None, timeout_sec: int | None = None, user=None) -> ExecResult:
        proc = subprocess.run(
            ["bash", "-lc", command],
            cwd=str(cwd or self.root),
            capture_output=True,
            text=True,
            timeout=timeout_sec or 30,
        )
        return ExecResult(stdout=proc.stdout, stderr=proc.stderr, return_code=proc.returncode)


class TestGvs5hHarborAgent(unittest.TestCase):
    def test_full_gvs5h_pipeline_plan_peers_r1_auditor_r2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            logs_dir = root / "_logs"
            env = _FakeEnv(root)
            seen_flows: list[str] = []

            def fake_chat(**kwargs):
                flow = kwargs.get("flow_id") or ""
                seen_flows.append(flow)
                if flow == "tb41:plan":
                    return {"content": "Plan: write answer.txt with 42", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 20}
                if flow.startswith("tb41:peer:"):
                    return {
                        "content": "```bash\ngrep -qx '42' answer.txt\n```",
                        "reasoning": "",
                        "tool_calls": [],
                        "finish_reason": "stop",
                        "prompt_tokens": 40,
                        "completion_tokens": 15,
                    }
                if flow == "tb41:lead_r1:r1":
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "answer.txt", "content": "41\n"})}}
                        ],
                        "finish_reason": "tool_calls",
                        "prompt_tokens": 60,
                        "completion_tokens": 20,
                    }
                if flow == "tb41:whitebox_auditor:r1":
                    return {
                        "content": "VERDICT: NEEDS_FIX\nanswer.txt contains 41 instead of 42.",
                        "reasoning": "",
                        "tool_calls": [],
                        "finish_reason": "stop",
                        "prompt_tokens": 70,
                        "completion_tokens": 25,
                    }
                if flow == "tb41:lead_r2:r1":
                    return {
                        "content": "",
                        "reasoning": "",
                        "tool_calls": [
                            {"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "answer.txt", "target": "41", "replacement": "42"})}}
                        ],
                        "finish_reason": "tool_calls",
                        "prompt_tokens": 80,
                        "completion_tokens": 20,
                    }
                return {"content": "Done.", "reasoning": "", "tool_calls": [], "finish_reason": "stop", "prompt_tokens": 30, "completion_tokens": 10}

            agent = gha.Gvs5hHarborAgent(logs_dir=logs_dir, preset="gvs5h-nano-2x-audit")
            ctx = AgentContext()
            with mock.patch.object(gha, "_chat_completion", side_effect=fake_chat):
                asyncio.run(agent.run("Write 42 to answer.txt", env, ctx))

            self.assertEqual((root / "answer.txt").read_text(encoding="utf-8").strip(), "42")
            self.assertTrue(ctx.metadata["ran_round2"])
            self.assertEqual(ctx.metadata["peer_total"], 5)
            self.assertEqual(ctx.metadata["peer_passed"], 0)
            self.assertIn("tb41:whitebox_auditor:r1", seen_flows)
            self.assertTrue((logs_dir / "gvs5h_trace.json").exists())


if __name__ == "__main__":
    unittest.main()
