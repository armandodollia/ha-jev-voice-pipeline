"""Check that /monitor/state holds a node's last good state through a short probe failure."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
except ImportError as e:  # gateway needs aiohttp, which only the control plane venv has
    gateway = None
    SKIP = f"gateway not importable: {e}"
else:
    SKIP = ""


@unittest.skipIf(gateway is None, SKIP)
class ProbeGrace(unittest.TestCase):
    def setUp(self):
        self.cache = {}
        self.good = {"ok": True, "state": "loaded", "available": True}

    def poll(self, mono, node, key="m5pro", status_file=None):
        nodes = {key: dict(node)}
        gateway._apply_probe_grace(self.cache, nodes, mono, status_file)
        return nodes[key]

    def test_one_failed_poll_keeps_last_good_state(self):
        self.poll(100.0, self.good)
        held = self.poll(110.0, {"ok": False, "state": "offline"})
        self.assertTrue(held["ok"])
        self.assertTrue(held["stale"])
        self.assertEqual(held["stale_s"], 10.0)

    def test_offline_after_grace(self):
        self.poll(100.0, self.good)
        node = self.poll(100.0 + gateway.NODE_PROBE_GRACE_SEC + 1, {"ok": False, "state": "offline"})
        self.assertFalse(node["ok"])
        self.assertNotIn("stale", node)

    def test_gaming_shows_right_away(self):
        self.poll(100.0, self.good)
        node = self.poll(101.0, {"ok": False, "state": "gaming"})
        self.assertEqual(node["state"], "gaming")
        self.assertNotIn("stale", node)

    def test_never_good_stays_offline(self):
        node = self.poll(100.0, {"ok": False, "state": "offline"})
        self.assertFalse(node["ok"])

    def test_basalt_gets_longer_grace_while_active_tier(self):
        self.poll(100.0, self.good, key="rtx4090")
        late = 100.0 + gateway.NODE_PROBE_GRACE_SEC + 10
        held = self.poll(late, {"ok": False, "state": "offline"}, key="rtx4090", status_file={"tier": "strata"})
        self.assertTrue(held["stale"])
        self.cache.clear()
        self.poll(100.0, self.good, key="rtx4090")
        node = self.poll(late, {"ok": False, "state": "offline"}, key="rtx4090", status_file={"tier": "max"})
        self.assertFalse(node["ok"])


if __name__ == "__main__":
    unittest.main()
