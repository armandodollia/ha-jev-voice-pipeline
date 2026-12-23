"""Check that the monitor forgets the text of old requests but keeps their numbers."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "monitor"))
import app

DAY = 86400
NOW = 1_000 * DAY
LIMIT = NOW - 7 * DAY
TEXT = {"prompt_preview": "what I asked", "response_preview": "what it said", "error": "cannot read what I asked"}
GONE = dict.fromkeys(TEXT, "")


def request(req_id, finished_at, **text):
    return {"id": req_id, "finished_at": finished_at, "model": "home", "ok": False, "status_code": 400,
            "prompt_tokens": 12, "completion_tokens": 34, **(text or TEXT)}


class MonitorTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        clock = mock.patch.object(app.time, "time", return_value=NOW)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.path = Path(folder.name) / "usage.db"
        self.store = self.open()

    def open(self):
        store = app.UsageStore(self.path)
        self.addCleanup(store._conn.close)
        return store

    def text(self, req_id, store=None):
        row = (store or self.store)._conn.execute("SELECT * FROM requests WHERE id = ?", (req_id,)).fetchone()
        return {column: row[column] or "" for column in TEXT}

    def files(self):
        return b"".join(file.read_bytes() for file in self.path.parent.iterdir())


class OldText(MonitorTest):
    def test_goes_after_seven_days_and_not_before(self):
        self.store.record_requests([request("old", LIMIT - 1), request("recent", LIMIT)])
        self.store.record_sample({"ts": NOW})
        self.assertEqual(self.text("old"), GONE)
        self.assertEqual(self.text("recent"), TEXT)

    def test_each_kind_of_text_goes_on_its_own(self):
        for column, value in TEXT.items():
            self.store.record_requests([request(column, LIMIT - 1, **{column: value})])
        self.store.record_sample({"ts": NOW})
        for column in TEXT:
            with self.subTest(column):
                self.assertEqual(self.text(column), GONE)

    def test_the_numbers_stay(self):
        self.store.record_requests([request("old", LIMIT - 1)])
        self.store.record_sample({"ts": NOW})
        usage = self.store.get_usage("all")
        self.assertEqual([usage[k] for k in ("requests", "errors", "prompt_tokens", "completion_tokens")], [1, 1, 12, 34])
        self.assertEqual(usage["recent"][0]["status_code"], 400)

    def test_goes_when_the_monitor_starts(self):
        self.store.record_requests([request("old", LIMIT - 1)])
        self.assertEqual(self.text("old", self.open()), GONE)

    def test_old_alerts_go(self):
        for when in (LIMIT - 1, LIMIT):
            self.clock.return_value = when
            self.store.record_alert_event("error_burst", "warn", "Errors", f"seen at {when}")
        self.store.record_sample({"ts": NOW})
        self.assertEqual([alert["body"] for alert in self.store.get_recent_alerts()], [f"seen at {LIMIT}"])

    def test_is_gone_from_the_files(self):
        polled = [request(f"old-{n}", LIMIT - n, prompt_preview=f"private question {n}".ljust(190, "?"),
                          response_preview=f"private answer {n}".ljust(190, "!")) for n in range(1, 201)]
        self.store.record_requests(polled)
        self.assertTrue(b"private" in self.files())
        self.store.record_sample({"ts": NOW})
        self.assertFalse(b"private" in self.files(), "text still in the files")

    def read_while_text_expires(self):
        self.store.record_requests([request("old", LIMIT - 1)])
        reader = sqlite3.connect(self.path)
        self.addCleanup(reader.close)
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM requests").fetchall()
        started = time.monotonic()
        self.store.record_sample({"ts": NOW})
        self.assertLess(time.monotonic() - started, 1, "the dashboard waited for the other reader")
        self.assertTrue(b"what I asked" in self.files())
        reader.rollback()

    def test_is_gone_from_the_files_once_another_reader_is_done(self):
        self.read_while_text_expires()
        self.store.record_sample({"ts": NOW + 10})
        self.assertFalse(b"what I asked" in self.files(), "text still in the files")

    def test_is_gone_from_the_files_after_a_restart(self):
        self.read_while_text_expires()
        self.open()
        self.assertFalse(b"what I asked" in self.files(), "text still in the files")

    def test_other_writes_still_wait_for_each_other(self):
        self.store.record_sample({"ts": NOW})
        self.assertGreaterEqual(self.store._conn.execute("PRAGMA busy_timeout").fetchone()[0], 5000)


class ErrorAlert(MonitorTest):
    def test_names_the_failure_without_quoting_it(self):
        self.store.record_requests([request(f"failed-{n}", NOW) for n in range(3)])
        sent = []
        alerts = app.AlertEngine(self.store, mock.Mock(send_async=lambda title, body, **_: sent.append(body)))
        for now in (1_000, 1_010):
            with mock.patch.object(app.time, "monotonic", return_value=alerts._started_at + now):
                alerts.evaluate({"telemetry_mode": "full"})
        bodies = [body for body in sent if "Latest failure" in body]
        self.assertEqual(bodies, ["Latest failure on home: HTTP 400. The monitor shows the message."])
        shown = str(alerts.active_alerts()) + str(self.store.get_recent_alerts())
        self.assertIn(bodies[0], shown)
        self.assertNotIn("what I asked", shown)


class GatewaySendsItAgain(MonitorTest):
    def poll(self, *requests):
        hub = app.MonitorHub(self.store)
        hub._last_sample_ts = NOW  # Most polls come between two samples, so no cleanup follows them.
        state = {"ts": NOW, "nodes": {"m5pro": {"ok": True}, "ps5": {"ok": True}}, "recent": list(requests)}
        with mock.patch.object(app, "http_get_json", return_value=(200, state, None)):
            hub.poll_once()
        return hub.get_snapshot("all")

    def test_old_text_is_neither_stored_nor_shown(self):
        shown = self.poll(request("old", LIMIT - 1), request("recent", LIMIT))
        self.assertEqual(self.text("old"), GONE)
        self.assertEqual(self.text("recent"), TEXT)
        for listed in (shown["recent"], shown["usage"]["recent"]):
            self.assertEqual({r["id"]: {column: r[column] for column in TEXT} for r in listed}, {"old": GONE, "recent": TEXT})

    def test_the_same_request_is_written_once(self):
        # Every rewrite could leave a copy of the text in the file.
        polled = [request("recent", LIMIT)]
        self.store.record_requests(polled)
        written = self.store._conn.total_changes
        self.store.record_requests(polled)
        self.assertEqual(self.store._conn.total_changes, written)

    def test_a_cleared_request_stays_cleared(self):
        self.store.record_requests([request("old", LIMIT - 1)])
        self.store.record_sample({"ts": NOW})
        self.poll(request("old", LIMIT - 1))
        self.assertEqual(self.text("old"), GONE)


if __name__ == "__main__":
    unittest.main()
