"""The M5 gets at most its safe lane count in every pool, and managers run at the preset's mgr_effort."""

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import unittest
from unittest import mock

from gvs5h_local import presets, solver

M5 = "qwen4-m5-pro"
G3080 = "qwen4-3080"


class M5LaneCap(unittest.TestCase):
    def test_fast_and_worker_pools_keep_one_m5_by_default(self):
        with mock.patch.object(solver, "load_config", return_value={"m5_max_lanes": 1}):
            pool = solver._filter_pool_for_prompt([M5, G3080, M5, G3080], "short task", {}, M5)
        self.assertEqual(pool, [M5, G3080, G3080])

    def test_live_splash_lane_width_wins_over_config(self):
        with mock.patch.object(solver, "load_config", return_value={"m5_max_lanes": 1}):
            pool = solver._filter_pool_for_prompt([M5, G3080, M5], "short task", {"splash_safe_lanes": 2}, M5)
        self.assertEqual(pool, [M5, G3080, M5])

    def test_effective_pool_reports_the_cap(self):
        cfg = {"pool_models": [M5, M5, G3080], "uses_m5": True}
        cluster = {"m5_pro": {"available": True}, "rtx4090": {"available": True}, "rtx3080": {"available": True}}
        with mock.patch.object(solver, "load_config", return_value={"m5_max_lanes": 1}):
            pool, info = solver._effective_pool(cfg, cluster=cluster)
        self.assertEqual(pool, [M5, G3080])
        self.assertEqual(info.get("m5_capped_lanes"), 1)

    def test_shipped_presets_list_the_m5_at_most_once(self):
        cfg = presets.load_config()
        for name, p in cfg["presets"].items():
            for key in ("pool_models", "fast_pool", "worker_pool"):
                m5s = [m for m in p.get(key) or [] if "m5" in m]
                self.assertLessEqual(len(m5s), 1, f"{name}.{key}")


class ManagerEffort(unittest.TestCase):
    def test_heterogeneous_managers_use_mgr_effort(self):
        routes = presets.build_heterogeneous_routes(
            "qwen4-35b-a3b", M5, plan_effort="high", worker_effort="medium", mgr_effort="xhigh", max_tokens=32768
        )
        self.assertEqual(routes["primary_plan"]["reasoning_effort"], "xhigh")
        self.assertEqual(routes["primary_manage"]["reasoning_effort"], "xhigh")
        self.assertEqual(routes["ideation"]["reasoning_effort"], "high")
        self.assertEqual(routes["worker"]["reasoning_effort"], "medium")

    def test_xhigh_manager_budgets_leave_room_for_output(self):
        routes = presets.build_multiagent_routes("qwen4-35b-a3b", mgr_effort="xhigh", max_tokens=12288)
        for role in ("primary_plan", "primary_manage"):
            r = routes[role]
            self.assertEqual(r["reasoning_effort"], "xhigh")
            self.assertGreaterEqual(r["max_tokens"] - r["reasoning_budget_tokens"], 2048, role)

    def test_shipped_presets_run_managers_at_xhigh(self):
        cfg = presets.load_config()
        for name, p in cfg["presets"].items():
            if "mgr_effort" in p or p.get("engine") == "heterogeneous":
                self.assertEqual(p.get("mgr_effort"), "xhigh", name)


if __name__ == "__main__":
    unittest.main()
