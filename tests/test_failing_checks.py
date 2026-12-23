"""The same check that fails again and again within one job."""
import json
import sys
from pathlib import Path
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import failing_checks

FAILED = {"output": "1 failed, 3 passed", "exit_code": 1, "error": None}
PASSED = {"output": "4 passed", "exit_code": 0, "error": None}
EDIT = ("write_file", {"path": "a.py", "content": "x"}, {"bytes_written": 1})


def run(command, result):
    return "terminal", {"command": command}, result


def messages(*calls):
    out = []
    for number, (name, args, result) in enumerate(calls):
        out += [{"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"c{number}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": f"c{number}", "content": result if isinstance(result, str) else json.dumps(result)}]
    return out


class FailingChecks(unittest.TestCase):
    def most(self, *calls):
        return failing_checks.most(messages(*calls))

    def test_the_same_check_that_fails_after_each_edit_counts(self):
        self.assertEqual(self.most(run("pytest -q", FAILED), EDIT, run("pytest -q", FAILED), EDIT, run("pytest -q", FAILED)), 3)

    def test_a_pass_starts_over(self):
        self.assertEqual(self.most(run("pytest -q", FAILED), run("pytest -q", FAILED), run("pytest -q", PASSED), run("pytest -q", FAILED)), 1)

    def test_different_commands_that_fail_do_not_add_up(self):
        """Looking around makes many commands fail once. That is no sign of trouble."""
        self.assertEqual(self.most(run("ls /a", FAILED), run("which magick", FAILED), run("git status", FAILED)), 1)

    def test_a_check_counts_as_the_same_from_another_folder_or_through_tail(self):
        self.assertEqual(self.most(run("cd /repo && pytest -q 2>&1 | tail -20", FAILED), run("pytest  -q", FAILED),
                                   run("pytest -q | tail -5", FAILED)), 3)

    def test_other_tests_are_another_check(self):
        self.assertEqual(self.most(run("pytest tests/a.py", FAILED), run("pytest tests/b.py", FAILED)), 1)

    def test_output_without_an_exit_code_is_read(self):
        """OpenCode sends only the text that a command printed."""
        for text in ("=== 2 failed, 5 passed in 0.3s ===", "FAILED tests/a.py::test_x - AssertionError",
                     "Traceback (most recent call last):\n  File", "src/a.ts(1,5): error TS2349: not callable", "npm error code 1",
                     "error[E0308]: mismatched types", "--- FAIL: TestX (0.00s)", "Exit code: 1\nno output"):
            self.assertEqual(self.most(run("check", text), run("check", text)), 2, text)
        for text in ("5 passed in 0.3s", "0 failed, 5 passed", "0 errors", "no error found", "Exit code: 0", ""):
            self.assertEqual(self.most(run("check", text)), 0, text)

    def test_a_pipe_hides_the_exit_code_so_the_output_is_read(self):
        hidden = {"output": "2 failed, 5 passed", "exit_code": 0}
        self.assertEqual(self.most(run("pytest -q | tail -3", hidden), run("pytest -q | tail -3", hidden)), 2)
        self.assertEqual(self.most(run("grep -c failed log.txt", hidden)), 0)

    def test_checks_that_ran_less_often_are_not_read(self):
        calls = messages(*[run(f"run {n}", FAILED) for n in range(50)], run("pytest", FAILED), run("pytest", FAILED))
        with mock.patch.object(failing_checks, "_failed", return_value=True) as failed:
            self.assertEqual(failing_checks.most(calls, 2), 2)
        self.assertEqual(failed.call_count, 2)

    def test_only_commands_count(self):
        """A file may contain any text, and an edit that did not match is not a check."""
        self.assertEqual(self.most(("read_file", {"path": "log"}, "Traceback (most recent call last):"),
                                   ("patch", {"path": "a"}, {"success": False, "error": "no match"})), 0)

    def test_messages_of_any_shape_are_fine(self):
        odd = [None, "x", {"role": "tool"}, {"role": "tool", "tool_call_id": ["a"], "content": 5}, {"role": "assistant", "tool_calls": "no"},
               {"role": "assistant", "tool_calls": [None, {"id": "a"}, {"id": "b", "function": {"name": "t", "arguments": "{broken"}},
                                                    {"id": "c", "function": {"arguments": '{"command": ["pytest", "-q"]}'}}]},
               {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "Exit code: 1"}]}]
        self.assertEqual(failing_checks.most(odd), 1)
        self.assertEqual(failing_checks.most(None), 0)


if __name__ == "__main__":
    unittest.main()
