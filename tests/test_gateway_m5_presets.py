"""M5 Splash profile detection (512x2 / 1m) and the shared gvs5h presets endpoint."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
except ImportError as e:  # gateway needs aiohttp, which only the control plane venv has
    gateway = None
    SKIP = f"gateway not importable: {e}"
else:
    SKIP = ""


@unittest.skipIf(gateway is None, SKIP)
class M5Profiles(unittest.TestCase):
    def test_two_lanes_is_512x2(self):
        self.assertEqual(gateway._detect_m5_splash_profile({"max_concurrent_requests": 2, "maximum_context_tokens": 524288}), "512x2")

    def test_one_lane_is_1m(self):
        self.assertEqual(gateway._detect_m5_splash_profile({"max_concurrent_requests": 1, "maximum_context_tokens": 1048576}), "1m")

    def test_old_aliases_share_512x2(self):
        profiles = {mid: m["splash_profile"] for mid, m in gateway.MODELS.items() if m.get("splash_profile")}
        self.assertEqual(profiles.pop(gateway.QWEN4_M5_1M_MODEL), "1m")
        self.assertEqual(set(profiles.values()), {"512x2"})


@unittest.skipIf(gateway is None, SKIP)
class SharedPresets(unittest.TestCase):
    def test_serves_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "presets.json"
            p.write_text(json.dumps({"presets": {"cascade-8": {}}}), encoding="utf-8")
            with mock.patch.object(gateway, "GVS5H_PRESETS_SERVE", str(p)):
                r = asyncio.run(gateway.gvs5h_presets(None))
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(r.body)["presets"], {"cascade-8": {}})

    def test_missing_file_is_503(self):
        with mock.patch.object(gateway, "GVS5H_PRESETS_SERVE", "/nonexistent/presets.json"):
            r = asyncio.run(gateway.gvs5h_presets(None))
        self.assertEqual(r.status, 503)


if __name__ == "__main__":
    unittest.main()
