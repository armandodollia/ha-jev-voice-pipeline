"""The same check that fails again and again within one job."""
import json
import sys
import time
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

    def test_how_much_of_the_output_is_shown_makes_no_difference(self):
        self.assertEqual(self.most(run("pytest -q 2>&1 | tail -20", FAILED), run("pytest -q", FAILED), run("pytest -q | head -n 5", FAILED)), 3)

    def test_the_folder_and_the_spaces_tell_checks_apart(self):
        self.assertEqual(self.most(run("cd /a && pytest", FAILED), run("cd /b && pytest", FAILED)), 1)
        self.assertEqual(self.most(run("grep 'a  b' x", FAILED), run("grep 'a b' x", FAILED)), 1)
        self.assertEqual(self.most(run(["test", "a b"], FAILED), run(["test", "a", "b"], FAILED)), 1)
        for name in ("workdir", "cwd"):
            self.assertEqual(self.most(*[("bash", {"command": "pytest", name: folder}, FAILED) for folder in ("/a", "/b")]), 1)

    def test_only_a_real_pipe_at_the_end_is_left_out(self):
        for one, other in (("echo 'a | tail -1'", "echo 'a | tail -2'"), ("false || tail -1", "false || tail -2"),
                           ("a | tail -1\nb", "a | tail -1\nc"), ("ls | grep x", "ls | grep y")):
            self.assertEqual(self.most(run(one, FAILED), run(other, FAILED)), 1, one)

    def test_head_and_tail_by_themselves_are_commands(self):
        for command in ("head -n 1 Makefile", ["tail", "-n", "10", "LOG"], "tail -5"):
            self.assertEqual(self.most(run(command, FAILED), run(command, FAILED)), 2, command)
        self.assertEqual(self.most(run("make | tail -5 one", FAILED), run("make | tail -5 two", FAILED)), 1)   # reads a file, not make

    def test_every_way_to_show_a_part_is_known(self):
        hidden = {"output": "1 failed", "exit_code": 0}
        for end in ("head", "tail -5", "tail  -n 5", "head -c100", "head -c 2k", "tail -n +3", "tail +3", "tail -qn 5", "head -n -2", "tail --lines=3 -q",
                    "tail --lines 20", "head --bytes 20", "head --bytes=1K", "tail --quiet -n 5"):
            self.assertEqual(self.most(run("make", FAILED), run(f"make | {end}", hidden)), 2, end)
            self.assertEqual(self.most(run("make", FAILED), run(f"make | {end}", PASSED), run("make", FAILED)), 1, end)

    def test_an_empty_command_is_no_check(self):
        self.assertEqual(self.most(run("  ", FAILED), run(" | tail -3", FAILED)), 0)

    def test_a_long_command_takes_no_time(self):
        for command in ("echo " + " " * 50_000 + "done", "a | tail" + " -1" * 20_000 + "!", *(f"a | tail{option * 23} log" for option in
                        (" -1234", " -n 20", " -qn+20k", " -qv", " --lines 100", " --bytes=100k", " --quiet", "  -n  20"))):
            started = time.perf_counter()
            self.most(run(command, FAILED))
            self.assertLess(time.perf_counter() - started, 1)

    def test_other_tests_are_another_check(self):
        self.assertEqual(self.most(run("pytest tests/a.py", FAILED), run("pytest tests/b.py", FAILED)), 1)

    def test_output_without_an_exit_code_is_read(self):
        """OpenCode sends only the text that a command printed."""
        for text in ("=== 2 failed, 5 passed in 0.3s ===", "FAILED tests/a.py::test_x - AssertionError",
                     "Traceback (most recent call last):\n  File", "src/a.ts(1,5): error TS2349: not callable", "npm error code 1",
                     "error[E0308]: mismatched types", "exit status 1", "Process exited with code 2",
                     "expected exit code 0, got 1\n1 failed\nExit code: 1", "FAIL: a\nAssertionError: 1 != 0 : Exit code: 0\nFAILED (failures=1)", "--- FAIL: TestX (0.00s)", "Exit code: 1\nno output"):
            self.assertEqual(self.most(run("check", text), run("check", text)), 2, text)
        for text in ("5 passed in 0.3s", "0 failed, 5 passed", "0 errors", "no error found", "test_exit (wants exit code 1) PASSED\nExit code: 0", "checked 'exit 1'\n10 passed", "Exit code: 0", ""):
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
        without_id = {"role": "assistant", "tool_calls": [{"function": {"arguments": '{"command": "pytest"}'}}]}
        self.assertEqual(failing_checks.most([without_id, {"role": "tool", "content": "Exit code: 1"}]), 0)

    def test_output_in_json_without_a_usable_exit_code_is_read(self):
        for result in ({"output": "Exit code: 1"}, {"output": "FAILED tests/a.py", "exit_code": False}, {"output": "2 failed", "exit_code": None}):
            self.assertEqual(self.most(run("check", result)), 1, result)
        for result in ({"output": "5 passed"}, {"output": None}, {"output": "Exit code: 0"}):
            self.assertEqual(self.most(run("check", result)), 0, result)

    def test_absurd_output_is_fine(self):
        for text in ("Exit code: " + "9" * 5000, '{"exit_code": ' + "9" * 5000 + "}", "[" * 100_000):
            self.assertEqual(self.most(run("check", text)), 0)


if __name__ == "__main__":
    unittest.main()
