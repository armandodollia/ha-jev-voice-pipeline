"""gvs5h-relay: DeepSeek plans and reviews, Glimmer writes on the same 4090, Mistral tests, audits and finishes."""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import acp_bridge, gateway, presets, solver
from gvs5h_local.routing_core import plan_phase_topology
from tests.test_council_invariants import _full_cluster

PRESET = "gvs5h-relay"
LEAD = "deepseek-v4.1-flash"
WRITER = "muse-glimmer-1.5"
HELPER = "qwen4-m5-pro"
AUDITOR = "mistral5-3080"
FINISHER = "mistral5-nano"
VERIFY = f'{sys.executable} -c "import f; assert f.X == 42"'


def _lead_loaded_cluster() -> dict:
    return _full_cluster(r4_model=LEAD, r4_slots_tot=1, r3_model=AUDITOR, r3_prof="mistral5")


class RelayRun:
    """Runs one solve with scripted models and records which model did which job, in order."""

    def __init__(self, *, write, review: str = "continue", pcfg: dict | None = None) -> None:
        self.write = write
        self.review = review
        self.pcfg = pcfg
        self.calls: list[tuple[str, str]] = []
        self.leases: list[tuple[str, str]] = []
        self.regain: set[bool] = set()
        self.run_id = ""
        self._lock = threading.Lock()

    def _log(self, job: str, model: str) -> int:
        with self._lock:
            self.calls.append((job, model))
            return sum(1 for j, m in self.calls if (j, m) == (job, model))

    def models(self, job: str) -> list[str]:
        return [m for j, m in self.calls if j == job]

    def _chat(self, model, messages, **kwargs):
        last = str(messages[-1].get("content") or "")
        text = "\n".join(str(m.get("content") or "") for m in messages)
        if "ROLE: PRIMARY PLAN" in last:
            self._log("plan", model)
            return "### PLAN\nImplement f\n### TASKS\n- [todo] f"
        if "PRIMARY MANAGER" in last:
            n = self._log("manage", model)
            status = self.review if n > 1 else "continue"
            return f"### STATUS\n{status}\n### NEXT\nstep {n}\n### TASKS\n- [todo] f"
        job = "finalize" if "You are the FINALIZER" in text else "write"
        value = self.write(job, model, self._log(job, model))
        return f"### FILE: f.py\n```python\nX = {value}\n```\n### STATUS\nsolved"

    def _tool_worker(self, ws, *, role, model, **kwargs):
        self._log("audit" if role == "adversarial_auditor" else "test", model)
        return {"files": {}, "answer": "VERDICT: ALL_CLEAR", "notes": "", "status": "solved", "verify": {"ran": False}}

    def solve(self, cluster: dict | None = None) -> dict:
        run = self

        class FakeLease:
            lease_id, lease_lost, lease_conflict = "lease", False, False

            def __init__(self, node, profile, *, run_id, regain=False, **_kw):
                self.node, self.profile = node, profile
                run.run_id = run_id
                run.regain.add(regain)

            def start(self, **_kw):
                run.leases.append((self.node, self.profile))
                return self.lease_id

            def settle_and_check(self, *_a, **_kw):
                return False, False

            def stop(self):
                pass

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off", "GVS5H_WORKER_TOOLS": "0"}), \
             mock.patch.object(solver, "LeaseKeeper", FakeLease), \
             mock.patch.object(solver, "gateway_decision", return_value={}), \
             mock.patch.object(solver, "_execute_tool_worker_attempt", side_effect=self._tool_worker), \
             mock.patch.object(solver, "gateway_chat", side_effect=self._chat):
            pcfg = self.pcfg or presets.get_preset(PRESET)[1]
            with mock.patch.object(solver, "get_preset", return_value=(PRESET, pcfg)):
                return solver.solve_task(
                    task="Write X = 42 in f.py", workdir=td, preset=PRESET, output_files=["f.py"],
                    verify_cmd=VERIFY, cluster_override=cluster or _lead_loaded_cluster(), task_id="ut_relay",
                )


class TestRelayFlow(unittest.TestCase):
    def test_lead_reviews_a_passing_draft_and_the_fix_is_audited(self) -> None:
        run = RelayRun(write=lambda job, model, n: 42)
        res = run.solve()
        self.assertTrue(res["passed"])
        self.assertEqual(run.models("plan"), [LEAD])
        self.assertEqual(run.models("manage"), [LEAD, LEAD])
        jobs = [j for j, _ in run.calls if j != "test"]
        last_review = len(jobs) - 1 - jobs[::-1].index("manage")
        self.assertEqual(jobs[last_review + 1:], ["write", "audit"])
        self.assertEqual(run.models("audit"), [AUDITOR])

    def test_first_round_has_two_writers_and_the_helper_then_only_the_writer_repairs(self) -> None:
        run = RelayRun(write=lambda job, model, n: 42 if (model == WRITER and n >= 3) else 0)
        res = run.solve()
        self.assertTrue(res["passed"])
        self.assertCountEqual(run.models("write"), [WRITER, WRITER, HELPER, WRITER])
        self.assertNotIn(LEAD, run.models("write"))

    def test_lead_done_ends_the_solve_without_another_draft(self) -> None:
        run = RelayRun(write=lambda job, model, n: 42, review="done")
        self.assertTrue(run.solve()["passed"])
        self.assertEqual(run.calls[-1], ("manage", LEAD))

    def test_finisher_takes_over_when_every_repair_fails(self) -> None:
        run = RelayRun(write=lambda job, model, n: 42 if job == "finalize" else 0)
        self.assertTrue(run.solve()["passed"])
        self.assertEqual(run.models("finalize"), [FINISHER])

    def test_lead_repairs_when_the_repair_model_cannot_run(self) -> None:
        def write(job, model, n):
            if model == WRITER:
                raise RuntimeError("cannot load")
            return 42 if model == LEAD else 0

        run = RelayRun(write=write)
        self.assertTrue(run.solve()["passed"])
        self.assertIn(LEAD, run.models("write"))

    def test_run_leases_every_4090_model_it_swaps_between(self) -> None:
        run = RelayRun(write=lambda job, model, n: 42)
        run.solve()
        self.assertEqual(sorted(p for n, p in run.leases if n == "rtx4090"), sorted([LEAD, WRITER, FINISHER]))

    def test_leases_of_a_run_that_just_ended_do_not_cost_the_solve_its_helpers(self) -> None:
        def leased_by(run_id: str) -> dict:
            cluster = _lead_loaded_cluster()
            cluster["rtx4090"].update({"leased": True, "lease_profile": LEAD, "lease_run_id": run_id})
            cluster["leases"] = {"l4": {"node": "rtx4090", "profile": LEAD, "run_id": run_id}}
            return cluster

        stale = leased_by("ended")
        stale["leases"]["l3"] = {"node": "rtx3080", "profile": "mistral5", "run_id": "ended"}
        run = RelayRun(write=lambda job, model, n: 42)
        with mock.patch.object(solver, "_cluster_availability", side_effect=lambda *_a: leased_by(run.run_id)):
            self.assertTrue(run.solve(stale)["passed"])
        self.assertEqual(run.models("write")[-1], WRITER)
        self.assertEqual(run.models("audit"), [AUDITOR])


class TestLeadNodeSwap(unittest.TestCase):
    def _workers(self, **kwargs) -> list[str]:
        cat = presets.get_catalog()
        return plan_phase_topology(
            cat, lead_model=LEAD, prompt_tokens=1000, cluster=_lead_loaded_cluster(),
            worker_pool=[WRITER, WRITER, HELPER], **kwargs,
        )["worker_pool"]

    def test_only_a_run_that_owns_the_lead_node_may_swap_it(self) -> None:
        self.assertEqual(self._workers(), [HELPER])
        self.assertEqual(self._workers(swap_lead_node=True), [WRITER, WRITER, HELPER])

    def test_another_runs_lease_still_blocks_the_swap(self) -> None:
        cluster = _lead_loaded_cluster()
        cluster["rtx4090"].update({"leased": True, "lease_profile": LEAD, "lease_run_id": "other"})
        cat = presets.get_catalog()
        topo = plan_phase_topology(
            cat, lead_model=LEAD, prompt_tokens=1000, cluster=cluster,
            worker_pool=[WRITER, HELPER], swap_lead_node=True,
        )
        self.assertEqual(topo["worker_pool"], [HELPER])


class TestLeaseRecovery(unittest.TestCase):
    """A relay solve keeps its models when the gateway drops out for longer than a lease lasts."""

    def _run_keeper(self, answers: list, *, regain: bool = True) -> tuple[gateway.LeaseKeeper, list[str]]:
        """Renew through the scripted answers (the last one repeats), with every failed renewal outlasting the lease."""
        clock = {"t": 1000.0}
        left = list(answers)
        released: list[str] = []
        used_up = threading.Event()

        def acquire(*_a, **_kw):
            answer = left.pop(0) if len(left) > 1 else left[0]
            if len(left) == 1:
                used_up.set()
            if answer is None:
                clock["t"] += 100.0
            if isinstance(answer, Exception):
                raise answer
            return answer

        fake_time = mock.Mock(wraps=time, monotonic=lambda: clock["t"])
        with mock.patch.object(gateway, "time", fake_time), \
             mock.patch.object(gateway, "acquire_gateway_lease", side_effect=acquire), \
             mock.patch.object(gateway, "release_gateway_lease", side_effect=lambda lid, **_kw: released.append(lid)):
            keeper = gateway.LeaseKeeper("rtx4090", "glimmer", run_id="r", regain=regain)
            keeper.renew_every_s = keeper.retry_every_s = 0.01
            keeper.start()
            used_up.wait(2.0)
            time.sleep(0.05)
            keeper.stop()
        return keeper, released

    def test_lease_is_taken_back_after_an_outage(self) -> None:
        keeper, released = self._run_keeper(["before", None, None, "after"])
        self.assertFalse(keeper.lease_lost)
        self.assertEqual(released, ["after"])

    def test_lease_is_taken_back_when_another_run_lets_go(self) -> None:
        keeper, released = self._run_keeper(["before", None, gateway.GatewayLeaseConflictError("409"), "after"])
        self.assertFalse(keeper.lease_lost)
        self.assertFalse(keeper.lease_conflict)
        self.assertEqual(released, ["after"])

    def test_lease_stays_lost_while_the_gateway_is_away(self) -> None:
        keeper, _ = self._run_keeper(["before", None])
        self.assertTrue(keeper.lease_lost)

    def test_other_presets_still_give_up_after_an_outage(self) -> None:
        keeper, _ = self._run_keeper(["before", None, "after"], regain=False)
        self.assertTrue(keeper.lease_lost)

    def test_only_the_relay_asks_for_recovery(self) -> None:
        for preset, regain in ((PRESET, True), ("gvs5h-overnight", False)):
            with self.subTest(preset=preset):
                run = RelayRun(write=lambda *_: 42, review="done", pcfg=presets.get_preset(preset)[1])
                run.solve()
                self.assertEqual(run.regain, {regain})


class TestRelayMode(unittest.TestCase):
    def _session(self, td: str) -> dict:
        return {"id": "relay", "cwd": td, "preset": PRESET, "effort": "high", "messages": [],
                "user_directives": [], "inspected_files": [], "cancel_event": threading.Event()}

    def test_mode_is_listed_and_solves_stay_on_it(self) -> None:
        self.assertIn(PRESET, [k for k, _ in acp_bridge.preset_options()])
        with tempfile.TemporaryDirectory() as td:
            s = self._session(td)
            with mock.patch.object(acp_bridge, "_poll_cluster_availability", return_value=_lead_loaded_cluster()), \
                 mock.patch.object(acp_bridge, "_notify"):
                model, route, _ = acp_bridge._triage_prompt_route("relay", s, "Solve this hard bug")
            self.assertNotEqual(presets.get_catalog().node_of(model), "rtx4090")
            self.assertEqual((route["mode"], route["solve_preset"], route["batch_preset"]), (PRESET, PRESET, "auto"))
            s["_turn_route"] = route
            with mock.patch.object(acp_bridge, "solve_task", return_value={"passed": True}) as solve, \
                 mock.patch.object(acp_bridge, "_notify"):
                acp_bridge._tool_gvs5h_solve("relay", s, "tc", {"task": "Edit x.py", "preset": "nano-solo"})
            self.assertEqual(solve.call_args.kwargs["preset"], PRESET)
            self.assertIn(PRESET, acp_bridge._system_prompt(s))


if __name__ == "__main__":
    unittest.main()
