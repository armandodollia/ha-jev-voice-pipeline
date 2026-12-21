"""Unit tests for sandbox process-group isolation, hard timeouts, memory watchdog, and orphan cleanup."""

from __future__ import annotations

try:
    from tests import _test_env  # noqa: F401
except ImportError:
    import _test_env  # noqa: F401

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_local import proc_guard, solver, worker_agent


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return True
        time.sleep(0.05)
    return not _pid_exists(pid)


@unittest.skipIf(os.name == "nt", "POSIX process-group and footprint tests")
class TestProcGuard(unittest.TestCase):
    def test_verify_cmd_timeout_kills_piped_shell_process_group(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gvs5h_sbx_testpipe_") as td:
            pid_file = Path(td) / "child.pid"
            # Exact failure pattern: shell pipeline (`| tail -60`) keeping python child alive
            cmd = (
                f"{sys.executable} -c "
                f"\"import os, time; open('child.pid', 'w').write(str(os.getpid())); "
                f"print('started', flush=True); time.sleep(60)\" 2>&1 | tail -60"
            )
            t0 = time.monotonic()
            ver = solver.run_verify_cmd(td, cmd, timeout_s=1)
            elapsed = time.monotonic() - t0

            self.assertFalse(ver["passed"])
            self.assertTrue(ver.get("timed_out"))
            self.assertIn("VERIFY TIMED OUT", ver["output"])
            self.assertLess(elapsed, 6.0)
            self.assertTrue(pid_file.exists(), "child script did not start before timeout")
            child_pid = int(pid_file.read_text().strip())
            self.assertTrue(_wait_pid_dead(child_pid), f"piped child PID {child_pid} survived timeout")

    def test_run_python_ws_sh_timeout_kills_piped_grandchild(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, tag="test_ws_sh")
            try:
                pid_file = sbx.root / "grandchild.pid"
                code = (
                    "import sys\n"
                    f"cmd = '{sys.executable} -c \"import os, time; "
                    "open(\\'grandchild.pid\\', \\'w\\').write(str(os.getpid())); "
                    "print(1, flush=True); time.sleep(60)\" 2>&1 | tail -60'\n"
                    "r = ws.sh(cmd, timeout=1)\n"
                    "print('WS_SH_RES', r.get('timed_out'), r.get('returncode'))\n"
                )
                out = worker_agent._sbx_run_python(sbx, {"code": code, "timeout_s": 10})
                self.assertIn("WS_SH_RES True -1", out["output"])
                self.assertTrue(pid_file.exists())
                gpid = int(pid_file.read_text().strip())
                self.assertTrue(_wait_pid_dead(gpid), f"ws.sh grandchild PID {gpid} survived timeout")
            finally:
                sbx.cleanup()

    def test_memory_watchdog_kills_runaway_allocator_in_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gvs5h_sbx_testoom_") as td:
            pid_file = Path(td) / "alloc.pid"
            # Allocate & dirty ~160 MiB inside a `| tail -60` pipeline while cap is 64 MB
            cmd = (
                f"{sys.executable} -c "
                "\"import os, time; open('alloc.pid', 'w').write(str(os.getpid())); "
                "b = bytearray(160 * 1024 * 1024); "
                "b[::4096] = bytes([1]) * ((len(b) + 4095) // 4096); "
                "print('allocated', len(b), flush=True); time.sleep(30)\" 2>&1 | tail -60"
            )
            t0 = time.monotonic()
            ver = solver.run_verify_cmd(td, cmd, timeout_s=30, max_mem_mb=64)
            elapsed = time.monotonic() - t0

            self.assertFalse(ver["passed"])
            self.assertTrue(ver.get("oom_killed"), f"expected oom_killed, got: {ver}")
            self.assertIn("memory footprint", ver["output"].lower())
            self.assertGreaterEqual(float(ver.get("peak_mem_mb", 0)), 64.0)
            self.assertLess(elapsed, 8.0)
            self.assertTrue(pid_file.exists())
            alloc_pid = int(pid_file.read_text().strip())
            self.assertTrue(_wait_pid_dead(alloc_pid), f"runaway allocator PID {alloc_pid} survived OOM kill")

    def test_sandbox_cleanup_kills_escaped_process_in_sandbox_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sbx = worker_agent.WorkerSandbox(td, tag="test_escape")
            # Simulate an escaped process in a new session whose cwd is inside sbx.root
            escaped = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=str(sbx.root),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            sbx._had_subprocesses = True
            try:
                self.assertIsNone(escaped.poll())
                sbx.cleanup()
                rc = escaped.wait(timeout=3)
                self.assertLess(rc, 0, f"expected signal termination for escaped PID {escaped.pid}, got rc={rc}")
                self.assertFalse(sbx.root.exists())
            finally:
                try:
                    os.kill(escaped.pid, 9)
                except OSError:
                    pass
                try:
                    escaped.wait(timeout=1)
                except Exception:
                    pass

    def test_batch_end_orphan_cleanup_kills_reparented_dead_dir_orphan_only(self) -> None:
        orphan_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="gvs5h_sbx_orphan_")))
        live_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="gvs5h_sbx_liveother_")))
        orphan_pid = 0
        live_proc = None
        try:
            # Double-fork a true ppid==1 orphan inside orphan_dir, then remove orphan_dir
            pid_file = orphan_dir / "orphan.pid"
            spawn_code = (
                "import os, subprocess, sys; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
                "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                "open('orphan.pid', 'w').write(str(p.pid))"
            )
            subprocess.run([sys.executable, "-c", spawn_code], cwd=str(orphan_dir), check=True, timeout=5)
            orphan_pid = int(pid_file.read_text().strip())
            # Wait briefly so intermediate parent exits and orphan is reparented to PID 1
            time.sleep(0.2)
            shutil.rmtree(orphan_dir, ignore_errors=True)

            # Start a live sandbox child owned by us (ppid != 1, existing dir) simulating a concurrent batch
            live_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=str(live_dir),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            self.assertTrue(_pid_exists(orphan_pid))
            self.assertTrue(_pid_exists(live_proc.pid))

            killed_n = proc_guard.cleanup_orphaned_sandbox_processes()
            self.assertGreaterEqual(killed_n, 1)
            self.assertTrue(_wait_pid_dead(orphan_pid), f"reparented orphan PID {orphan_pid} was not killed")
            self.assertTrue(_pid_exists(live_proc.pid), "live concurrent sandbox process should not be killed")
        finally:
            if orphan_pid > 0:
                try:
                    os.kill(orphan_pid, 9)
                except OSError:
                    pass
            if live_proc is not None:
                proc_guard.kill_process_tree(live_proc, pgid=live_proc.pid, grace_s=0.0)
                try:
                    live_proc.wait(timeout=2)
                except Exception:
                    pass
            shutil.rmtree(orphan_dir, ignore_errors=True)
            shutil.rmtree(live_dir, ignore_errors=True)

    def test_solve_batch_runs_orphan_cleanup_on_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(solver, "cleanup_orphaned_sandbox_processes", return_value=0) as mock_clean, \
                 mock.patch.object(solver, "check_mac_resources", return_value=(False, {"free_pct": 5, "splash_ready": False})), \
                 mock.patch.object(solver, "fetch_monitor_state", return_value={}), \
                 mock.patch.object(solver, "solve_task", return_value={"task_id": "t1", "passed": True, "primary_model": "qwen4-3080", "elapsed_s": 0.1, "completion_tokens": 10}):
                res = solver.solve_batch(
                    tasks=[{"id": "t1", "task": "noop", "verify_cmd": "true"}],
                    preset="3080-only",
                    default_workdir=td,
                )
            self.assertEqual(res["passed"], 1)
            mock_clean.assert_called_once()


if __name__ == "__main__":
    unittest.main()
