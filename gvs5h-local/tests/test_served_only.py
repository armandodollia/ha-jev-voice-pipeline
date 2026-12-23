"""With a gateway that found its own models, only those models and that gateway are ever used."""

from __future__ import annotations

import json
import tempfile
import unittest

from tests.served import FAST, LEAD, ServedGateway, empty_config, run_against, served_config

SOLVE = """
import tempfile
from gvs5h_local.solver import solve_task
res = solve_task(task="Write out.py", workdir=tempfile.mkdtemp(), preset={preset!r}, output_files=["out.py"],
                 verify_cmd="python3 -c 'assert False'", max_iters=2, timeout_s=20)
print(json.dumps({{"passed": res["passed"], "unavailable": bool(res.get("unavailable")), "calls": res["calls"],
                   "preset": res["preset"]}}))
"""
BATCH = """
import tempfile
from pathlib import Path
from gvs5h_local.solver import solve_batch
tasks = []
for i in range(3):
    wd = tempfile.mkdtemp()
    tasks.append(dict(id=f"t{{i}}", task="Write out.py", workdir=wd, output_files=["out.py"],
                      verify_cmd="python3 -c 'assert False'"))
big = Path(tasks[2]["workdir"], "big.txt")
big.write_text("word " * {words})
tasks[2]["context_files"] = ["big.txt"]
res = solve_batch(tasks=tasks, preset="auto", max_iters=1, timeout_s=20, wave_escalate=True)
print(json.dumps({{"preset": res["preset"], "unavailable": bool(res.get("unavailable")),
                   "models": {{r["task_id"]: r.get("primary_model") for r in res["results"]}},
                   "calls": sum(r["calls"] for r in res["results"])}}))
"""


class TestServedOnly(unittest.TestCase):
    def run_solver(self, code, config=None):
        gateway = ServedGateway(config or served_config())
        self.addCleanup(gateway.close)
        proc, elsewhere = run_against(gateway, code)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        return gateway, json.loads(proc.stdout.strip().splitlines()[-1]), elsewhere

    def assert_only_served(self, gateway, elsewhere):
        self.assertLessEqual(set(gateway.models), {LEAD, FAST})
        self.assertEqual(elsewhere, [])
        self.assertEqual({p for p in gateway.paths if p.startswith("/monitor") or "decision" in p}, set())

    def test_one_task(self):
        for preset in ("auto", "daily", "solo", "team"):
            with self.subTest(preset=preset):
                gateway, res, elsewhere = self.run_solver(SOLVE.format(preset=preset))
                self.assertGreater(res["calls"], 0, res)
                self.assertFalse(res["unavailable"])
                self.assertIn(LEAD, gateway.models)
                self.assert_only_served(gateway, elsewhere)

    def test_batch_moves_a_big_item_to_a_served_model_with_room(self):
        gateway, res, elsewhere = self.run_solver(BATCH.format(words=20000))
        self.assertEqual(res["preset"], "batch")
        self.assertEqual(res["models"]["t2"], FAST)
        self.assertFalse(res["unavailable"])
        self.assertGreater(res["calls"], 0)
        self.assert_only_served(gateway, elsewhere)

    def test_dry_run_shows_the_served_route(self):
        gateway, res, elsewhere = self.run_solver("""
from gvs5h_local.router import explain_route
print(json.dumps(explain_route("Fix the parser", has_verify_cmd=True)))
""")
        self.assertEqual((res["route"]["solve_preset"], res["route"]["batch_preset"]), ("solo", "batch"))
        self.assertEqual(res["route"]["orchestrator_model"], LEAD)
        self.assertEqual({n for n, v in res["route"]["cluster"].items() if v["available"]}, {"studio", "laptop"})
        self.assert_only_served(gateway, elsewhere)

    def test_chat(self):
        gateway = ServedGateway(served_config())
        self.addCleanup(gateway.close)
        task = {"task": "Write out.py", "output_files": ["out.py"], "verify_cmd": "python3 -c 'assert False'"}
        gateway.tool_calls = [
            ("cluster_status", {}),
            ("swarm_explore", {"tasks": [{"id": "a", "prompt": "Look"}, {"id": "b", "prompt": "word " * 20000}], "max_rounds": 1}),
            ("gvs5h_solve", {**task, "max_iters": 1}),
            ("gvs5h_batch", {"tasks": [{**task, "id": "x"}], "max_iters": 1}),
        ]
        proc, elsewhere = run_against(gateway, """
from gvs5h_local import acp_bridge as b
b._send = lambda msg: None
s = b._load_or_create_session("s1", cwd=os.getcwd())
s["preset"] = "gvs5h-overnight"
b._handle_prompt("s1", {"prompt": [{"type": "text", "text": "Fix the parser in out.py"}]})
tools = {m["tool_call_id"]: m["content"] for m in s["messages"] if m["role"] == "tool"}
print(json.dumps({"preset": s["preset"], "options": [k for k, _ in b.preset_options()], "tools": tools,
                  "route": {k: s["_turn_route"][k] for k in ("solve_preset", "batch_preset", "orchestrator_model")}}))
""")
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(res["preset"], "auto")
        self.assertEqual(res["options"], ["auto", "solo", "batch", "team"])
        self.assertEqual(res["route"], {"solve_preset": "solo", "batch_preset": "batch", "orchestrator_model": LEAD})
        self.assertIn(f"studio=avail:{LEAD}", res["tools"]["call_0"])
        self.assertIn("ok=2/2", res["tools"]["call_1"])
        self.assertIn("preset=solo", res["tools"]["call_2"])
        self.assertIn("x fail", res["tools"]["call_3"])
        self.assert_only_served(gateway, elsewhere)
        said = json.dumps(gateway.requests[0]).lower()
        for name in ("4090", "3080", "m5 pro", "ps5", "nano-", "glimmer", "cascade", "qwen4", "mistral"):
            self.assertNotIn(name, said)

    def test_presets_command(self):
        gateway = ServedGateway(served_config())
        self.addCleanup(gateway.close)
        proc, elsewhere = run_against(gateway, "from gvs5h_local.cli import main_presets\nmain_presets([])\n")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("solo", proc.stdout)
        self.assertNotIn("Mac M5", proc.stdout)
        self.assertEqual(elsewhere, [])

    def test_no_model_yet_says_so_and_recovers(self):
        gateway = ServedGateway(empty_config())
        self.addCleanup(gateway.close)
        gateway_later = served_config()
        with tempfile.TemporaryDirectory() as home:
            proc, elsewhere = run_against(gateway, SOLVE.format(preset="auto"), home=home)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("no models", proc.stderr.lower())
            self.assertEqual((gateway.models, elsewhere), ([], []))
            gateway.config = gateway_later
            proc, _ = run_against(gateway, SOLVE.format(preset="auto"), home=home)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            gateway.config = empty_config()
            proc, _ = run_against(gateway, SOLVE.format(preset="auto"), home=home)
            self.assertIn("no models", proc.stderr.lower(), "old presets were used although the models are gone")


if __name__ == "__main__":
    unittest.main()
