"""Process-group isolation, wall-clock timeout, memory watchdog, and orphan cleanup for sandbox commands.

Prevents generated solutions or test commands (especially shell pipelines such as
`PYTHONPATH=. python3 tests.py 2>&1 | tail -60`) from surviving timeouts or exhausting
host memory/swap on macOS (where RLIMIT_AS is not enforced) and Linux/Windows.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

# Hard defaults (overridable via environment variables)
DEFAULT_SANDBOX_TIMEOUT_S = 120
DEFAULT_SANDBOX_MAX_MEM_MB = 2560  # 2.5 GiB per sandbox command process group
MEM_POLL_INTERVAL_S = 0.25
_MAX_STREAM_HEAD_CHARS = 128_000
_MAX_STREAM_TAIL_CHARS = 128_000

_IS_WINDOWS = os.name == "nt"
_IS_DARWIN = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")

# Active process registry for cleanup on batch end / interpreter exit
_ACTIVE_LOCK = threading.Lock()
# Maps proc_pid -> {"pgid": int, "sandbox_root": str | None, "batch_token": str | None}
_ACTIVE_PROCS: dict[int, dict[str, Any]] = {}
_RETIRED_SANDBOX_ROOTS: deque[str] = deque(maxlen=512)


# ---------------------------------------------------------------------------
# macOS libproc phys_footprint support (exact dirty + compressed + swapped)
# ---------------------------------------------------------------------------

_RUSAGE_INFO_V2 = 2


class _RusageInfoV2(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
    ]


_LIBPROC_INIT = False
_LIBPROC: Any = None


def _get_libproc() -> Any:
    global _LIBPROC_INIT, _LIBPROC
    if _LIBPROC_INIT:
        return _LIBPROC
    _LIBPROC_INIT = True
    if not _IS_DARWIN:
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        _LIBPROC = lib
    except Exception:
        _LIBPROC = None
    return _LIBPROC


def _macos_pid_footprint_bytes(pid: int) -> int:
    """Return max(ri_phys_footprint, ri_resident_size) in bytes on macOS, or 0 on error."""
    lib = _get_libproc()
    if lib is None or pid <= 0:
        return 0
    try:
        info = _RusageInfoV2()
        rc = lib.proc_pid_rusage(int(pid), _RUSAGE_INFO_V2, ctypes.byref(info))
        if rc == 0:
            return int(max(info.ri_phys_footprint, info.ri_resident_size))
    except Exception:
        pass
    return 0


def _linux_pid_footprint_bytes(pid: int) -> int:
    """Return (VmRSS + VmSwap) in bytes from /proc/<pid>/status on Linux, or 0 on error."""
    if not _IS_LINUX or pid <= 0:
        return 0
    try:
        rss_kb = 0
        swap_kb = 0
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kb = int(parts[1])
                elif line.startswith("VmSwap:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        swap_kb = int(parts[1])
        return (rss_kb + swap_kb) * 1024
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# POSIX process table helpers
# ---------------------------------------------------------------------------


def _parse_etime_seconds(etime: str) -> int:
    """Parse `ps -o etime=` strings (`MM:SS`, `HH:MM:SS`, `D-HH:MM:SS`) into seconds."""
    s = (etime or "").strip()
    if not s:
        return 0
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        try:
            days = int(d_part)
        except ValueError:
            days = 0
    parts = s.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return 0
    if len(nums) == 2:
        return days * 86400 + nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return days * 86400 + nums[0] * 3600 + nums[1] * 60 + nums[2]
    return 0


def _snapshot_posix_procs() -> dict[int, tuple[int, int, int]]:
    """Return {pid: (ppid, pgid, rss_kb)} via `ps` on POSIX, or {} on Windows/error."""
    if _IS_WINDOWS:
        return {}
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,pgid=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return {}
    table: dict[int, tuple[int, int, int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            pgid = int(parts[2])
            rss_kb = int(parts[3])
            table[pid] = (ppid, pgid, rss_kb)
        except ValueError:
            continue
    return table


def _protected_pids(table: dict[int, tuple[int, int, int]] | None = None) -> set[int]:
    """Never kill our own process or any of its ancestor processes."""
    me = os.getpid()
    prot = {0, 1, me}
    if table is None:
        return prot
    cur = me
    for _ in range(64):
        row = table.get(cur)
        if not row:
            break
        ppid = row[0]
        if ppid <= 1 or ppid in prot:
            break
        prot.add(ppid)
        cur = ppid
    return prot


def _collect_group_and_descendant_pids(
    root_pid: int,
    pgid: int | None = None,
    table: dict[int, tuple[int, int, int]] | None = None,
) -> tuple[list[int], dict[int, tuple[int, int, int]]]:
    """Collect every PID in `pgid` plus all ppid-tree descendants of `root_pid` / `pgid`."""
    if table is None:
        table = _snapshot_posix_procs()
    target_pgid = pgid if pgid is not None else root_pid
    children: dict[int, list[int]] = {}
    seeds: set[int] = set()
    if root_pid in table:
        seeds.add(root_pid)
    for pid, (ppid, p_pgid, _rss) in table.items():
        children.setdefault(ppid, []).append(pid)
        if target_pgid > 0 and p_pgid == target_pgid:
            seeds.add(pid)
    matched: set[int] = set()
    stack = list(seeds)
    while stack:
        p = stack.pop()
        if p in matched:
            continue
        matched.add(p)
        for ch in children.get(p, ()):
            if ch not in matched:
                stack.append(ch)
    prot = _protected_pids(table)
    matched -= prot
    return sorted(matched), table


def get_process_group_footprint_bytes(
    root_pid: int,
    pgid: int | None = None,
) -> tuple[int, list[int]]:
    """Measure combined memory footprint (bytes) for a process group and all its descendants.

    On macOS, uses `max(ri_phys_footprint, ri_resident_size, ps rss)` per PID so swapped or
    compressed memory is caught immediately even when RSS stays small.
    On Linux, uses `max(VmRSS + VmSwap, ps rss)` per PID.
    """
    if _IS_WINDOWS or root_pid <= 0:
        return 0, [root_pid] if root_pid > 0 else []
    pids, table = _collect_group_and_descendant_pids(root_pid, pgid=pgid)
    total = 0
    for pid in pids:
        rss_bytes = table.get(pid, (0, 0, 0))[2] * 1024
        if _IS_DARWIN:
            fp = _macos_pid_footprint_bytes(pid)
            total += max(fp, rss_bytes)
        elif _IS_LINUX:
            fp = _linux_pid_footprint_bytes(pid)
            total += max(fp, rss_bytes)
        else:
            total += rss_bytes
    return total, pids


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def kill_process_tree(
    proc_or_pid: subprocess.Popen[Any] | int,
    *,
    pgid: int | None = None,
    extra_pids: list[int] | set[int] | None = None,
    grace_s: float = 0.5,
) -> None:
    """Terminate and then SIGKILL an entire process group plus any escaped descendants."""
    proc = proc_or_pid if isinstance(proc_or_pid, subprocess.Popen) else None
    root_pid = int(proc.pid if proc is not None else proc_or_pid)
    if root_pid <= 0:
        return

    if _IS_WINDOWS:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(root_pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
        return

    target_pgid = pgid if pgid is not None else root_pid
    table = _snapshot_posix_procs()
    prot = _protected_pids(table)
    descendants, _ = _collect_group_and_descendant_pids(root_pid, pgid=target_pgid, table=table)
    targets = (set(descendants) | set(extra_pids or ())) - prot

    # Never signal our own process group
    try:
        my_pgid = os.getpgrp()
    except OSError:
        my_pgid = -1
    can_killpg = target_pgid > 1 and target_pgid != my_pgid and target_pgid not in prot

    if grace_s > 0:
        if can_killpg:
            try:
                os.killpg(target_pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        for pid in targets:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                if not any(_pid_alive(p) for p in targets):
                    break
            elif not any(_pid_alive(p) for p in targets) and not _pid_alive(root_pid):
                break
            time.sleep(0.05)

    # Re-scan briefly right before SIGKILL to catch late-forked children
    late_descendants, late_table = _collect_group_and_descendant_pids(root_pid, pgid=target_pgid)
    late_prot = _protected_pids(late_table)
    all_targets = (targets | set(late_descendants)) - late_prot

    if can_killpg:
        try:
            os.killpg(target_pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for pid in all_targets:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Bounded pipe reader (prevents 64 KB pipe deadlocks and stdout OOM floods)
# ---------------------------------------------------------------------------


def _drain_stream_bounded(pipe: Any, dst: list[str]) -> None:
    """Read a text pipe to EOF while capping retained memory (head + tail)."""
    if pipe is None:
        return
    head_parts: list[str] = []
    head_len = 0
    tail_chunks: deque[str] = deque()
    tail_len = 0
    omitted = 0
    try:
        while True:
            chunk = pipe.read(65536)
            if not chunk:
                break
            if head_len < _MAX_STREAM_HEAD_CHARS:
                rem = _MAX_STREAM_HEAD_CHARS - head_len
                take = chunk[:rem]
                head_parts.append(take)
                head_len += len(take)
                overflow = chunk[rem:]
            else:
                overflow = chunk
            if overflow:
                tail_chunks.append(overflow)
                tail_len += len(overflow)
                while tail_len > _MAX_STREAM_TAIL_CHARS and tail_chunks:
                    dropped = tail_chunks.popleft()
                    tail_len -= len(dropped)
                    omitted += len(dropped)
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass
    head_text = "".join(head_parts)
    if not tail_chunks:
        dst.append(head_text)
    else:
        tail_text = "".join(tail_chunks)
        if omitted > 0:
            dst.append(head_text + f"\n...[{omitted} chars omitted]...\n" + tail_text)
        else:
            dst.append(head_text + tail_text)


# ---------------------------------------------------------------------------
# Guarded subprocess runner
# ---------------------------------------------------------------------------


def _resolve_max_mem_mb(max_mem_mb: int | None) -> int:
    if max_mem_mb is not None:
        return max(0, int(max_mem_mb))
    raw = os.environ.get("GVS5H_SANDBOX_MAX_MEM_MB")
    if raw is not None and str(raw).strip() != "":
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_SANDBOX_MAX_MEM_MB


def run_guarded_command(
    cmd: str | list[str],
    *,
    cwd: str,
    shell: bool = False,
    env: dict[str, str] | None = None,
    timeout_s: float | None = None,
    max_mem_mb: int | None = None,
    cancel_event: threading.Event | None = None,
    sandbox_root: str | None = None,
    batch_token: str | None = None,
    mem_poll_interval_s: float = MEM_POLL_INTERVAL_S,
) -> dict[str, Any]:
    """Run a command in its own process group with hard timeout, memory watchdog, and group cleanup."""
    eff_timeout = max(1.0, float(timeout_s if timeout_s is not None else DEFAULT_SANDBOX_TIMEOUT_S))
    eff_mem_mb = _resolve_max_mem_mb(max_mem_mb)
    eff_mem_bytes = eff_mem_mb * 1024 * 1024 if eff_mem_mb > 0 else 0
    poll_mem_every = max(0.05, float(mem_poll_interval_s or MEM_POLL_INTERVAL_S))

    t0 = time.monotonic()
    if cancel_event is not None and cancel_event.is_set():
        return {
            "returncode": -1,
            "stdout": "",
            "stderr": "",
            "elapsed_s": 0.0,
            "timed_out": False,
            "cancelled": True,
            "oom_killed": False,
            "peak_mem_mb": 0.0,
            "memory_limit_mb": eff_mem_mb,
        }

    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
        "shell": shell,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
        "env": env,
    }
    if _IS_WINDOWS:
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    pgid = proc.pid
    norm_root = os.path.realpath(sandbox_root) if sandbox_root else None
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS[proc.pid] = {
            "pgid": pgid,
            "sandbox_root": norm_root,
            "batch_token": batch_token,
        }

    stdout_buf: list[str] = []
    stderr_buf: list[str] = []
    t_out = threading.Thread(target=_drain_stream_bounded, args=(proc.stdout, stdout_buf), daemon=True)
    t_err = threading.Thread(target=_drain_stream_bounded, args=(proc.stderr, stderr_buf), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    cancelled = False
    oom_killed = False
    peak_mem_bytes = 0
    last_mem_check = t0
    seen_pids: set[int] = {proc.pid}

    try:
        while proc.poll() is None:
            now = time.monotonic()
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if now - t0 > eff_timeout:
                timed_out = True
                break
            if eff_mem_bytes > 0 and (now - last_mem_check) >= poll_mem_every:
                last_mem_check = now
                cur_bytes, gpids = get_process_group_footprint_bytes(proc.pid, pgid=pgid)
                seen_pids.update(gpids)
                if cur_bytes > peak_mem_bytes:
                    peak_mem_bytes = cur_bytes
                if cur_bytes > eff_mem_bytes:
                    oom_killed = True
                    break
            time.sleep(0.05)
    finally:
        if oom_killed:
            kill_process_tree(proc, pgid=pgid, extra_pids=seen_pids, grace_s=0.1)
        elif timed_out or cancelled:
            kill_process_tree(proc, pgid=pgid, extra_pids=seen_pids, grace_s=0.4)
        else:
            # Sweep any lingering pipeline/background child in the session even after normal exit
            kill_process_tree(proc, pgid=pgid, extra_pids=seen_pids, grace_s=0.0)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc, pgid=pgid, extra_pids=seen_pids, grace_s=0.0)
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.pop(proc.pid, None)

    elapsed = round(time.monotonic() - t0, 3)
    rc = proc.returncode if proc.returncode is not None else -1
    if timed_out or cancelled or oom_killed:
        rc = -1
    return {
        "returncode": rc,
        "stdout": "".join(stdout_buf),
        "stderr": "".join(stderr_buf),
        "elapsed_s": elapsed,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "oom_killed": oom_killed,
        "peak_mem_mb": round(peak_mem_bytes / (1024 * 1024), 1),
        "memory_limit_mb": eff_mem_mb,
    }


# ---------------------------------------------------------------------------
# Sandbox and batch-end orphan sweeps
# ---------------------------------------------------------------------------


def record_retired_sandbox(sandbox_root: str) -> None:
    if not sandbox_root:
        return
    norm = os.path.realpath(sandbox_root)
    with _ACTIVE_LOCK:
        _RETIRED_SANDBOX_ROOTS.append(norm)


def _list_user_process_cwds() -> dict[int, str]:
    """Return {pid: cwd_path} for current-UID processes on macOS/Linux."""
    if _IS_WINDOWS:
        return {}
    cwds: dict[int, str] = {}
    if _IS_LINUX:
        uid = os.getuid()
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                pid = int(name)
                try:
                    st = os.stat(f"/proc/{pid}")
                    if st.st_uid != uid:
                        continue
                    cwds[pid] = os.readlink(f"/proc/{pid}/cwd")
                except OSError:
                    continue
        except OSError:
            pass
        return cwds

    # macOS / BSD: `lsof -a -u <uid> -d cwd -Fn`
    try:
        out = subprocess.check_output(
            ["lsof", "-a", "-u", str(os.getuid()), "-d", "cwd", "-Fn"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return {}
    cur_pid: int | None = None
    for line in out.splitlines():
        if line.startswith("p"):
            try:
                cur_pid = int(line[1:])
            except ValueError:
                cur_pid = None
        elif line.startswith("n") and cur_pid is not None:
            cwds[cur_pid] = line[1:]
    return cwds


def _snapshot_posix_meta() -> dict[int, tuple[int, int, int, str]]:
    """Return {pid: (ppid, pgid, etime_s, command)} via `ps` on POSIX."""
    if _IS_WINDOWS:
        return {}
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,pgid=,etime=,command="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return {}
    meta: dict[int, tuple[int, int, int, str]] = {}
    for line in out.splitlines():
        parts = line.strip().split(None, 4)
        if len(parts) < 5:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            pgid = int(parts[2])
            etime_s = _parse_etime_seconds(parts[3])
            cmd = parts[4]
            meta[pid] = (ppid, pgid, etime_s, cmd)
        except ValueError:
            continue
    return meta


def _clean_cwd_path(path_str: str) -> str:
    p = (path_str or "").strip()
    if p.endswith(" (deleted)"):
        p = p[: -len(" (deleted)")]
    return p


def _path_matches_root(path_str: str, root_real: str) -> bool:
    p = _clean_cwd_path(path_str)
    if not p or not root_real:
        return False
    if p == root_real or p.startswith(root_real + os.sep):
        return True
    try:
        real_p = os.path.realpath(p)
        return real_p == root_real or real_p.startswith(root_real + os.sep)
    except OSError:
        return False


def cleanup_sandbox_processes(sandbox_root: str) -> int:
    """Kill any process still attached to a specific `gvs5h_sbx_*` directory."""
    if not sandbox_root:
        return 0
    root_real = os.path.realpath(sandbox_root)
    killed: set[int] = set()

    # 1. Kill any tracked active processes registered to this sandbox
    with _ACTIVE_LOCK:
        active_hits = [
            (pid, info["pgid"])
            for pid, info in _ACTIVE_PROCS.items()
            if info.get("sandbox_root") == root_real
        ]
    for pid, pgid in active_hits:
        kill_process_tree(pid, pgid=pgid, grace_s=0.1)
        killed.add(pid)

    if _IS_WINDOWS:
        return len(killed)

    # 2. Sweep any escaped/orphaned process whose cwd or command references this unique sandbox dir
    table = _snapshot_posix_procs()
    prot = _protected_pids(table)
    cwds = _list_user_process_cwds()
    meta = _snapshot_posix_meta()
    for pid, (ppid, pgid, _etime_s, cmd) in meta.items():
        if pid in prot or pid in killed:
            continue
        cwd = cwds.get(pid, "")
        if _path_matches_root(cwd, root_real) or (root_real in cmd):
            kill_process_tree(pid, pgid=pgid if pgid == pid else 0, grace_s=0.1)
            killed.add(pid)
    return len(killed)


def cleanup_orphaned_sandbox_processes(
    *,
    batch_token: str | None = None,
    known_roots: list[str] | set[str] | None = None,
    stale_orphan_age_s: int = 300,
) -> int:
    """Sweep orphaned `gvs5h_sbx_*` processes when a batch ends.

    Safe with concurrent batches:
    - Always kills processes registered to `batch_token` or running in `known_roots` / retired roots.
    - Kills reparented orphans (`ppid == 1`) whose cwd or command references `gvs5h_sbx_`
      when the sandbox directory no longer exists OR the orphan is older than `stale_orphan_age_s`.
    - Never touches live sandboxes owned by other concurrent gvs5h processes.
    """
    killed: set[int] = set()
    roots: set[str] = set()
    if known_roots:
        for r in known_roots:
            if r:
                roots.add(os.path.realpath(r))
    with _ACTIVE_LOCK:
        roots.update(_RETIRED_SANDBOX_ROOTS)
        active_hits = [
            (pid, info["pgid"])
            for pid, info in _ACTIVE_PROCS.items()
            if batch_token is not None and info.get("batch_token") == batch_token
        ]
    for pid, pgid in active_hits:
        kill_process_tree(pid, pgid=pgid, grace_s=0.1)
        killed.add(pid)

    if _IS_WINDOWS:
        return len(killed)

    table = _snapshot_posix_procs()
    prot = _protected_pids(table)
    cwds = _list_user_process_cwds()
    meta = _snapshot_posix_meta()

    for pid, (ppid, pgid, etime_s, cmd) in meta.items():
        if pid in prot or pid in killed:
            continue
        cwd = cwds.get(pid, "")
        cwd_clean = _clean_cwd_path(cwd)
        # Match sandboxes retired/owned by this process
        owned_hit = any(_path_matches_root(cwd, r) or (r in cmd) for r in roots)
        if owned_hit:
            kill_process_tree(pid, pgid=pgid if pgid == pid else 0, grace_s=0.1)
            killed.add(pid)
            continue
        # Match reparented orphans (`ppid == 1`) inside any `gvs5h_sbx_*` directory
        if ppid == 1 and "gvs5h_sbx_" in cwd_clean:
            if (not os.path.exists(cwd_clean)) or etime_s >= stale_orphan_age_s:
                kill_process_tree(pid, pgid=pgid if pgid == pid else 0, grace_s=0.1)
                killed.add(pid)
    return len(killed)


def _atexit_cleanup() -> None:
    with _ACTIVE_LOCK:
        items = [(pid, info["pgid"]) for pid, info in _ACTIVE_PROCS.items()]
    for pid, pgid in items:
        try:
            kill_process_tree(pid, pgid=pgid, grace_s=0.0)
        except Exception:
            pass


atexit.register(_atexit_cleanup)
