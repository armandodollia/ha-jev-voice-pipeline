"""Check the PS5LM watcher's relaunch decisions and pause file without touching a PS5."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "control-plane" / "ps5lm-watch"))
import ps5lm_watch as w

NOW = 100000.0
FAILS = w.FAILS_BEFORE_ACTION


class Decide(unittest.TestCase):
    def decide(self, apps, fails, launches=(), protected=()):
        w.foreground_apps = lambda: apps
        return w.decide(fails, list(launches), NOW, set(protected))

    def test_waits_for_enough_failed_checks(self):
        self.assertEqual(self.decide([], FAILS - 1)[0], "wait")

    def test_ps5_off_does_nothing(self):
        self.assertEqual(self.decide(None, FAILS)[0], "wait")

    def test_crashed_ps5lm_is_relaunched(self):
        self.assertEqual(self.decide([], FAILS)[::2], ("launch", []))

    def test_hung_ps5lm_gets_longer_before_kill(self):
        self.assertEqual(self.decide([281], FAILS)[0], "wait")
        self.assertEqual(self.decide([281], 2 * FAILS)[::2], ("launch", [281]))

    def test_launch_rate_limit(self):
        recent = [NOW - 100] * w.MAX_LAUNCHES_PER_HOUR
        self.assertEqual(self.decide([], FAILS, recent)[0], "wait")
        old = [NOW - 4000] * w.MAX_LAUNCHES_PER_HOUR
        self.assertEqual(self.decide([], FAILS, old)[0], "launch")

    def test_game_from_a_pause_is_never_killed(self):
        self.assertEqual(self.decide([500], 2 * FAILS, protected=[500])[0], "wait")
        self.assertEqual(self.decide([], FAILS, protected=[500])[0], "launch")


class Pause(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.old = w.PAUSE_FILE
        w.PAUSE_FILE = str(Path(self.dir.name) / "pause_until")

    def tearDown(self):
        w.PAUSE_FILE = self.old
        self.dir.cleanup()

    def test_pause_resume_and_cap(self):
        self.assertEqual(w.paused_until(), 0)
        w.set_pause(2)
        self.assertAlmostEqual(w.paused_until() - time.time(), 7200, delta=5)
        w.set_pause(100)
        self.assertLessEqual(w.paused_until() - time.time(), w.MAX_PAUSE_HOURS * 3600 + 1)
        w.set_pause(0)
        self.assertEqual(w.paused_until(), 0)

    def test_expired_pause_is_ignored(self):
        Path(w.PAUSE_FILE).write_text(f"{time.time() - 10:.0f}\n")
        self.assertEqual(w.paused_until(), 0)


if __name__ == "__main__":
    unittest.main()
