import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

from gvs5h_local import presets, router


def _write(path: Path, cfg: dict) -> Path:
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


class TestSharedPresets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.local_cfg = {
            "default_preset": "daily",
            "default_gateway_base": "https://gw.example/v1",
            "default_gateway_key_file": str(d / "missing.key"),
            "m5_max_lanes": 4,
            "presets": {"local-only": {"engine": "cascade_pool"}},
        }
        self.remote_cfg = {
            "default_preset": "swarm-12",
            "default_gateway_base": "https://other/v1",
            "m5_max_lanes": 2,
            "presets": {"cascade-fast-22": {"engine": "cascade_pool"}, "cascade-8": {}},
        }
        self.local_path = _write(d / "presets.json", self.local_cfg)
        self.cache_path = d / "cache" / "presets.json"
        self.env = mock.patch.dict(
            os.environ,
            {"GVS5H_PRESETS_CACHE": str(self.cache_path), "GVS5H_PRESETS_TTL": "60"},
        )
        self.env.start()
        for k in ("GVS5H_PRESETS_FILE", "GVS5H_PRESETS_URL", "GVS5H_OFFLINE", "GVS5H_DIRECT_SPLASH", "GVS5H_GATEWAY_BASE", "ESCALATION_GATEWAY_BASE"):
            os.environ.pop(k, None)
        self.path_patch = mock.patch.object(presets, "presets_path", return_value=self.local_path)
        self.path_patch.start()
        presets._REMOTE.update(cfg=None, ts=0.0, fail_ts=0.0)

    def tearDown(self):
        self.path_patch.stop()
        self.env.stop()
        presets._REMOTE.update(cfg=None, ts=0.0, fail_ts=0.0)
        self.tmp.cleanup()

    def test_url_from_gateway_base(self):
        self.assertEqual(presets.remote_presets_url(self.local_cfg), "https://gw.example/v1/gvs5h/presets")
        self.assertEqual(presets.remote_presets_url({"default_gateway_base": "https://llm-api.your-tailnet.ts.net/v1"}), "")
        self.assertEqual(presets.remote_presets_url(dict(self.local_cfg, remote_presets=False)), "")
        with mock.patch.dict(os.environ, {"GVS5H_PRESETS_URL": "off"}):
            self.assertEqual(presets.remote_presets_url(self.local_cfg), "")
        with mock.patch.dict(os.environ, {"GVS5H_OFFLINE": "1"}):
            self.assertEqual(presets.remote_presets_url(self.local_cfg), "")

    def test_remote_wins_except_local_keys_and_is_cached(self):
        with mock.patch.object(presets, "_fetch_remote", return_value=self.remote_cfg) as fetch:
            cfg = presets.load_config()
            presets.load_config()
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(cfg["m5_max_lanes"], 2)
        self.assertIn("cascade-fast-22", cfg["presets"])
        self.assertEqual(cfg["default_preset"], "daily")
        self.assertEqual(cfg["default_gateway_base"], "https://gw.example/v1")
        self.assertTrue(self.cache_path.exists())

    def test_presets_file_env_skips_remote(self):
        with mock.patch.dict(os.environ, {"GVS5H_PRESETS_FILE": str(self.local_path)}), \
             mock.patch.object(presets, "_fetch_remote") as fetch:
            cfg = presets.load_config()
        fetch.assert_not_called()
        self.assertEqual(cfg["m5_max_lanes"], 4)

    def test_outage_uses_disk_cache_then_local(self):
        with mock.patch.object(presets, "_fetch_remote", return_value=None) as fetch:
            self.assertEqual(presets.load_config()["m5_max_lanes"], 4)
            presets.load_config()
        self.assertEqual(fetch.call_count, 1, "a failed fetch is not retried within the TTL")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        _write(self.cache_path, self.remote_cfg)
        presets._REMOTE.update(cfg=None, ts=0.0, fail_ts=0.0)
        with mock.patch.object(presets, "_fetch_remote", return_value=None):
            cfg = presets.load_config()
        self.assertEqual(cfg["m5_max_lanes"], 2)
        self.assertEqual(cfg["default_preset"], "daily")

    def test_a_gateway_that_found_no_models_yet_is_not_forgotten_in_an_outage(self):
        """Else the solver would use this package's own presets, which name other machines."""
        empty = {"generated_by": "gvs5h-router", "presets": {}, "_fetched_from_url": "https://gw.example/v1/gvs5h/presets"}
        later = {**empty, "presets": {"solo": {}}}
        now = mock.patch.object(presets.time, "monotonic", side_effect=lambda: clock[0])
        clock = [1000.0]
        with now, mock.patch.object(presets, "_fetch_remote", side_effect=[empty, None, later]) as fetch:
            self.assertEqual(presets.load_config()["presets"], {})
            self.assertEqual(presets.load_config()["presets"], {})
            self.assertEqual(fetch.call_count, 2, "it is asked every time")
            self.assertEqual(presets.load_config()["presets"], {})
            self.assertEqual(fetch.call_count, 2, "but not right after an outage")
            clock[0] += 10
            self.assertEqual(set(presets.load_config()["presets"]), {"solo"})
        presets._REMOTE.update(cfg=None, ts=0.0, fail_ts=0.0)
        _write(self.cache_path, empty)
        with mock.patch.object(presets, "_fetch_remote", return_value=None):
            self.assertEqual(presets.load_config()["presets"], {})


class TestAutoBatchTable(unittest.TestCase):
    def test_defaults_and_overrides(self):
        cfg = {
            "presets": {"cascade-fast-28": {}, "cascade-32": {}},
            "auto_batch": {"compact_chars": 12000, "compact_verified": "cascade-fast-28", "mid": "missing-preset"},
        }
        with mock.patch.object(router, "load_config", return_value=cfg):
            t = router.auto_batch_table()
        self.assertEqual(t["compact_chars"], 12000)
        self.assertEqual(t["compact_verified"], "cascade-fast-28")
        self.assertEqual(t["mid"], "cascade-28-32k")
        self.assertEqual(t["large"], "cascade-8")


class TestUnitTestIsolation(unittest.TestCase):
    def test_unit_tests_block_live_network_and_isolate_state_dirs(self):
        import urllib.error
        import urllib.request

        state_dir = os.environ.get("GVS5H_STATE_DIR", "")
        acp_dir = os.environ.get("GVS5H_ACP_STATE_DIR", "")
        self.assertTrue(state_dir, "GVS5H_STATE_DIR must be set to an isolated temp dir in unit tests")
        self.assertTrue(acp_dir, "GVS5H_ACP_STATE_DIR must be set to an isolated temp dir in unit tests")
        self.assertNotIn(os.path.expanduser("~/.local/state/gvs5h-local"), state_dir)
        self.assertNotIn(os.path.expanduser("~/.local/state/gvs5h-local"), acp_dir)
        with self.assertRaises(urllib.error.URLError) as cm:
            urllib.request.urlopen("https://example.invalid/v1/decision", timeout=1)
        self.assertIn("live network blocked in unit tests", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
