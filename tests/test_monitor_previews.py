"""Check that the monitor forgets what was said in old requests but keeps their numbers."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "monitor"))
import app

DAY = 86400
NOW = 1_000 * DAY
OLD, RECENT = NOW - 8 * DAY, NOW - 6 * DAY


def request(req_id, finished_at, prompt="what I asked", response="what it said"):
    return {"id": req_id, "finished_at": finished_at, "prompt_tokens": 12, "completion_tokens": 34,
            "prompt_preview": prompt, "response_preview": response}


class OldPreviews(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = app.UsageStore(Path(folder.name) / "usage.db")
        self.addCleanup(self.store._conn.close)

    def row(self, req_id):
        return dict(self.store._conn.execute("SELECT * FROM requests WHERE id = ?", (req_id,)).fetchone())

    def previews(self, req_id):
        row = self.row(req_id)
        return row["prompt_preview"], row["response_preview"]

    def test_old_previews_go_and_the_numbers_stay(self):
        self.store.record_requests([request("old", OLD)])
        self.store.record_sample({"ts": NOW})
        self.assertEqual(self.previews("old"), ("", ""))
        self.assertEqual((self.row("old")["prompt_tokens"], self.row("old")["completion_tokens"]), (12, 34))

    def test_an_old_request_with_only_a_reply_is_cleared_too(self):
        self.store.record_requests([request("reply", OLD, prompt="")])
        self.store.record_sample({"ts": NOW})
        self.assertEqual(self.previews("reply"), ("", ""))

    def test_recent_previews_stay(self):
        self.store.record_requests([request("recent", RECENT)])
        self.store.record_sample({"ts": NOW})
        self.assertEqual(self.previews("recent"), ("what I asked", "what it said"))

    def test_an_old_request_the_gateway_sends_again_is_cleared_again(self):
        for _ in range(2):
            self.store.record_requests([request("old", OLD)])
            self.store.record_sample({"ts": NOW})
        self.assertEqual(self.previews("old"), ("", ""))

    def test_the_text_is_gone_from_the_file(self):
        self.store.record_requests([request(f"old-{n}", OLD, prompt="a very private question") for n in range(100)])
        self.store.record_sample({"ts": NOW})
        self.store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.assertFalse(b"a very private question" in self.store.db_path.read_bytes(), "text still in the file")


if __name__ == "__main__":
    unittest.main()
