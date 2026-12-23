"""With a gateway that found its own models, only those models and that gateway are ever used."""

from __future__ import annotations

import json
import tempfile
import unittest

from gvs5h_local import served
from tests.served import FAST, LEAD, ServedGateway, empty_config, renamed, run_against, served_config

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

    def test_an_unknown_preset_is_named_with_the_ones_there_are(self):
        _, message, _ = self.run_solver("""
import json
from gvs5h_local.router import explain_route
try:
    explain_route("fix it", mode="bogus")
except ValueError as e:
    print(json.dumps(str(e)))
""")
        self.assertIn("Unknown preset 'bogus'. Valid presets: ", message)

    def test_a_dry_run_reads_the_settings_once(self):
        _, first, _ = self.run_solver("""
import json
from gvs5h_local import presets, router, served
cfg, read = presets.load_config(), []
router.load_config = lambda: read.append(1) or cfg
router.get_catalog = lambda *a: read.append(1) or served.catalog(cfg)
router.explain_route("fix it")
print(json.dumps(len(read)))
""")
        self.assertEqual(first, 1)

    def test_a_chat_whose_preset_is_gone_uses_what_the_gateway_picks(self):
        route = served.route(served_config(), "gone", {})
        self.assertEqual((route["solve_preset"], route["batch_preset"], route["orchestrator_model"]), ("solo", "batch", LEAD))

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

    PICTURE = """
from gvs5h_local import acp_bridge as b
said = []
b._send = lambda msg: said.append(json.dumps(msg))
s = b._load_or_create_session("s1", cwd=os.getcwd())
s["preset"] = {preset!r}
b._handle_prompt("s1", {{"prompt": [{{"type": "text", "text": "What is this?"}},
                                  {{"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="}}]}})
print(json.dumps({{"route": s.get("_turn_route"), "said": " ".join(said)}}))
"""

    def test_chat_with_a_picture(self):
        sees = served_config()
        sees["catalog"]["models"][FAST]["modalities"] = ["text", "image"]
        for preset, solve in (("auto", "solo"), ("solo", "solo"), ("team", "team"), ("batch", "batch")):
            with self.subTest(preset=preset):
                gateway, res, elsewhere = self.run_solver(self.PICTURE.format(preset=preset))
                self.assertEqual((gateway.requests, elsewhere), ([], []))
                self.assertIn("No online cluster model currently supports image", res["said"])
                gateway, res, elsewhere = self.run_solver(self.PICTURE.format(preset=preset), sees)
                self.assertEqual((gateway.models, elsewhere), ([FAST], []))
                self.assertEqual((res["route"]["solve_preset"], res["route"]["orchestrator_model"]), (solve, FAST))
                self.assertIn("iVBORw0KGgo=", json.dumps(gateway.requests))
                self.assertNotIn("PS5", json.dumps(gateway.requests))

    def test_chat_when_machines_are_named_like_those_of_the_home_cluster(self):
        for names in ({"studio": "m5_pro", "laptop": "ps5"}, {"studio": "rtx3080", "laptop": "rtx4090"}):
            with self.subTest(names=names):
                gateway = ServedGateway(renamed(served_config(), names))
                self.addCleanup(gateway.close)
                gateway.tool_calls = [("cluster_status", {}), ("swarm_explore", {
                    "tasks": [{"id": "a", "prompt": "Look"}, {"id": "b", "prompt": "word " * 20000}], "max_rounds": 1})]
                proc, elsewhere = run_against(gateway, """
from gvs5h_local import acp_bridge as b
b._send = lambda msg: None
s = b._load_or_create_session("s1", cwd=os.getcwd())
b._handle_prompt("s1", {"prompt": [{"type": "text", "text": "Look at out.py"}]})
print(json.dumps({m["tool_call_id"]: m["content"] for m in s["messages"] if m["role"] == "tool"}))
""")
                self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
                status = json.loads(proc.stdout.strip().splitlines()[-1])["call_0"]
                self.assertLessEqual(set(gateway.models), set(gateway.config["catalog"]["models"]))
                self.assertEqual((elsewhere, [p for p in gateway.paths if "decision" in p]), ([], []))
                for model in gateway.config["catalog"]["models"]:
                    self.assertIn(f"=avail:{model}", status)

    def test_a_gateway_that_goes_away_is_not_replaced(self):
        for ask in ("gateway_chat", "gateway_chat_stream"):
            with self.subTest(ask=ask):
                gateway = ServedGateway(served_config())
                self.addCleanup(gateway.close)
                gateway.answers = 1
                proc, elsewhere = run_against(gateway, f"""
from gvs5h_local import gateway as g
from gvs5h_local.presets import load_config
load_config()
try:
    print("got", g.{ask}({LEAD!r}, [{{"role": "user", "content": "hi"}}], attempts=2))
except Exception as e:
    print("got", e)
""")
                self.assertIn("got", proc.stdout, proc.stderr[-3000:])
                self.assertEqual((gateway.models, elsewhere), ([], []))

    def test_the_tools_are_described_for_the_gateway_at_hand(self):
        _, res, _ = self.run_solver("""
import asyncio
from gvs5h_local.mcp_server import mcp
print(json.dumps({t.name: t.description for t in asyncio.run(mcp.list_tools())}))
""")
        self.assertEqual(set(res), {"gvs5h_presets", "gvs5h_solve", "gvs5h_batch"})
        for name in ("overnight", "daily", "4090", "M5", "Hermes", "wave"):
            self.assertNotIn(name, " ".join(res.values()))

    def test_this_mac_is_not_looked_at(self):
        """Its Splash belongs to the home cluster."""
        gateway = ServedGateway(served_config())
        self.addCleanup(gateway.close)
        proc, elsewhere = run_against(gateway, """
from gvs5h_local import acp_bridge as b
from gvs5h_local.gateway import check_mac_resources
assert check_mac_resources()[0] is False
sys.argv = ["gvs5h-acp", "--check"]
b.main()
""")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual((elsewhere, set(json.loads(proc.stdout))), ([], {"gateway", "presets"}))

    def test_presets_command(self):
        gateway = ServedGateway(served_config())
        self.addCleanup(gateway.close)
        proc, elsewhere = run_against(gateway, "from gvs5h_local.cli import main_presets\nmain_presets([])\n")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("solo", proc.stdout)
        self.assertNotIn("Mac M5", proc.stdout)
        self.assertNotIn("4090", proc.stdout)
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
