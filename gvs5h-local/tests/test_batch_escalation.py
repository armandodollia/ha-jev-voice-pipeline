try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import tempfile
import threading
import time
import unittest
from unittest import mock

from gvs5h_local import gateway, solver

M4090 = "qwen4-35b-a3b-swarm-32k"
M5 = "qwen4-m5-pro-micro"
CLUSTER = {
    "rtx4090": {"available": True, "state": "available", "active_model": M4090},
    "rtx3080": {"available": True, "state": "available", "active_model": "qwen4-3080-micro"},
    "m5_pro": {"available": True, "state": "available"},
    "ps5": {"available": True, "state": "available"},
}
PRESET = {
    "engine": "cascade_pool",
    "pool_models": [M4090, M5],
    "max_parallel": 2,
    "slot_4090": M4090,
    "uses_m5": True,
    "slow_tail_cutoff": 0,
}


class TestSlowSlotEscalationHandoff(unittest.TestCase):
    def test_failed_m5_attempt_runs_on_4090_while_m5_keeps_working(self) -> None:
        calls: list[tuple[str, str, bool, bool]] = []
        lock = threading.Lock()
        m5_started_during_escalation = threading.Event()
        escalating = threading.Event()
        hard: list[str] = []

        def fake_solve_task(**kw):
            tid, sm = kw["task_id"], kw["slot_model_override"]
            with lock:
                calls.append((tid, sm, kw.get("defer_escalation", False), kw.get("skip_fast", False)))
            base = {"task_id": tid, "cancelled": False, "primary_model": sm, "elapsed_s": 1.0,
                    "completion_tokens": 100, "prompt_tokens": 1000, "calls": 1, "verify": {"ran": True, "passed": False, "output": "x"}}
            if sm == M5:
                if escalating.is_set():
                    m5_started_during_escalation.set()
                with lock:
                    first = not hard
                    if first:
                        hard.append(tid)
                if first:
                    return dict(base, passed=False, deferred_escalation=True)
                time.sleep(0.05)
                return dict(base, passed=True)
            if kw.get("skip_fast"):
                self.assertEqual(kw.get("prior_verify"), base["verify"])
                escalating.set()
                m5_started_during_escalation.wait(2.0)
                return dict(base, passed=True, completion_tokens=300)
            time.sleep(0.2)
            return dict(base, passed=True)

        tasks = [{"id": f"t{i}", "task": f"task {i}", "verify_cmd": "true"} for i in range(8)]
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "solve_task", side_effect=fake_solve_task), \
             mock.patch.object(solver, "get_preset", return_value=("test-pool", dict(PRESET))):
            res = solver.solve_batch(tasks=tasks, preset="test-pool", default_workdir=td, cluster_override=CLUSTER)

        self.assertEqual(res["total"], 8)
        self.assertEqual(res["passed"], 8)
        self.assertTrue(m5_started_during_escalation.is_set(), "the M5 slot idled while t0 escalated")
        t0 = next(r for r in res["results"] if r["task_id"] == hard[0])
        self.assertEqual(t0["primary_model"], M4090)
        self.assertEqual(t0["escalated_from"], M5)
        self.assertEqual(t0["completion_tokens"], 400)
        self.assertTrue(all(d for (_, sm, d, s) in calls if sm == M5 and not s))
        self.assertTrue(any(s and sm == M4090 for (tid, sm, d, s) in calls if tid == hard[0]))

    def test_no_handoff_without_4090_slots(self) -> None:
        seen: list[bool] = []

        def fake_solve_task(**kw):
            seen.append(kw.get("defer_escalation", False))
            return {"task_id": kw["task_id"], "passed": True, "cancelled": False,
                    "primary_model": kw["slot_model_override"], "elapsed_s": 0.0}

        preset = dict(PRESET, pool_models=[M5, M5])
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(solver, "solve_task", side_effect=fake_solve_task), \
             mock.patch.object(solver, "get_preset", return_value=("test-pool", preset)):
            res = solver.solve_batch(tasks=[{"id": "a", "task": "a"}, {"id": "b", "task": "b"}],
                                     preset="test-pool", default_workdir=td, cluster_override=CLUSTER)
        self.assertEqual(res["passed"], 2)
        self.assertFalse(any(seen))


class TestSplashFirstReading(unittest.TestCase):
    def test_fresh_process_healthy_reading_allows_full_lanes(self) -> None:
        gateway.reset_splash_hysteresis()
        lane_b = 141950976
        per_lane = lane_b + 135 * 1024 * 1024
        status = {
            "memory_governor": {"growth_allowed": True, "system_pressure": "normal", "host_headroom_bytes": per_lane * 4},
            "admission": {"waiting_memory": 0},
            "memory_plan": {"budget": {"lane_state_bytes": lane_b, "maximum_batch_width": 2}},
            "state": {"active_lanes": 0},
        }
        lanes, _ = gateway.compute_splash_safe_lanes(status, now_s=10.0, max_lanes=2)
        self.assertEqual(lanes, 2)
        gateway.reset_splash_hysteresis()


if __name__ == "__main__":
    unittest.main()
