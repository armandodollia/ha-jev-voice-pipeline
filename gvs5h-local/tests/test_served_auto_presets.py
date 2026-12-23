"""auto/daily follow the gateway's own choice when it serves one."""

from __future__ import annotations

import unittest
from unittest import mock

from tests import _test_env  # noqa: F401

from gvs5h_local import router, served

SERVED = {"presets": {"solo": {"model": "m@pc"}, "batch": {"pool_models": ["m@pc"]}},
          "auto_presets": {"task": "solo", "batch": "batch"}}


class TestServedAutoPresets(unittest.TestCase):
    def test_served_choice_skips_hardware_routing(self):
        with mock.patch.object(router, "load_config", return_value=SERVED), \
                mock.patch.object(router, "resolve_session_route", side_effect=AssertionError("hardware routing used")):
            for name in (None, "auto", "daily"):
                self.assertEqual(router.resolve_task_preset(name, task_text="x"), ("solo", None))
                self.assertEqual(router.resolve_batch_preset(name, tasks=[{"task": "x"}]), ("batch", None))
            self.assertEqual(router.resolve_task_preset("other"), ("other", None))

    def test_without_a_usable_served_choice_nothing_changes(self):
        for cfg in ({"presets": {"solo": {}}}, {"presets": {}, "auto_presets": {"task": "gone"}}):
            self.assertIsNone(served.auto_preset(cfg, "task"))

    def test_a_gateway_that_found_nothing_yet_is_an_error_with_a_reason(self):
        with self.assertRaisesRegex(ValueError, "no models right now"):
            served.auto_preset({"generated_by": "gvs5h-router", "presets": {}}, "task")


if __name__ == "__main__":
    unittest.main()
