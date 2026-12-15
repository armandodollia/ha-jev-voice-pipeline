#!/usr/bin/env python3
"""Relaunch PS5LM on the PS5 when it dies.

PS5LM runs as the PS5's foreground app (eboot.bin). The PS5 isn't used for
games, so when :8081 has failed several checks in a row and Payload Manager
(:8084) answers, any eboot.bin is a hung PS5LM: it is killed, then PS5LM is
relaunched through Payload Manager.

Pause it while gaming: `ps5lm_watch.py pause 3` (hours), `resume`, `status`.
While paused it does nothing. Any eboot.bin seen while paused and PS5LM is down
is the game: it is never killed, even after the pause ends, and PS5LM is
relaunched once it exits.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

PS5 = os.environ.get("PS5LM_HOST", "192.168.1.30")
HEALTH_URL = f"http://{PS5}:8081/health"
PROCS_URL = f"http://{PS5}:8084/processes_list"
LAUNCH_URL = f"http://{PS5}:8084/loadpayload:/data/pldmgr/payloads/launch-PPSA99575.elf"
KILL_URL = f"http://{PS5}:8084/process_kill?pid="

CHECK_EVERY_SEC = 20
HEALTH_TIMEOUT_SEC = 10
FAILS_BEFORE_ACTION = 3
BOOT_WAIT_SEC = 150
MAX_LAUNCHES_PER_HOUR = 3
PAUSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pause_until")
MAX_PAUSE_HOURS = 24


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def healthy():
    try:
        status, body = get(HEALTH_URL, HEALTH_TIMEOUT_SEC)
        return status == 200 and '"ok"' in body
    except Exception:
        return False


def foreground_apps():
    """eboot.bin pids, or None when Payload Manager is unreachable (PS5 off/rest)."""
    try:
        _, body = get(PROCS_URL, 10)
        procs = json.loads(body).get("processes", [])
    except Exception:
        return None
    return [p.get("pid") for p in procs if p.get("name") == "eboot.bin"]


def kill(pids):
    for pid in pids:
        try:
            _, body = get(f"{KILL_URL}{pid}", 10)
            log(f"killed hung eboot.bin pid {pid}: {body.strip()[:60]}")
        except Exception as e:
            log(f"kill pid {pid} failed: {e}")
    time.sleep(5)


def launch():
    try:
        _, body = get(LAUNCH_URL, 20)
        log(f"launch request sent: {body.strip()[:80]}")
    except Exception as e:
        log(f"launch request failed: {e}")
        return False
    deadline = time.time() + BOOT_WAIT_SEC
    while time.time() < deadline:
        time.sleep(5)
        if healthy():
            log(f"PS5LM healthy after {int(BOOT_WAIT_SEC - (deadline - time.time()))}s")
            return True
    log("PS5LM did not come up after launch")
    return False


def paused_until():
    try:
        with open(PAUSE_FILE, encoding="utf-8") as f:
            until = float(f.read().strip())
    except (OSError, ValueError):
        return 0.0
    return until if until > time.time() else 0.0


def set_pause(hours):
    if hours <= 0:
        try:
            os.remove(PAUSE_FILE)
        except FileNotFoundError:
            pass
        return 0.0
    until = time.time() + min(hours, MAX_PAUSE_HOURS) * 3600
    with open(PAUSE_FILE, "w", encoding="utf-8") as f:
        f.write(f"{until:.0f}\n")
    return until


def status_json():
    until = paused_until()
    return json.dumps({
        "paused": bool(until),
        "paused_until": time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(until)) if until else None,
        "minutes_left": round((until - time.time()) / 60) if until else 0,
        "ps5lm_healthy": healthy(),
    })


def decide(fails, launches, now, protected=()):
    """Return (action, reason, pids). action is 'wait' or 'launch'."""
    if fails < FAILS_BEFORE_ACTION:
        return "wait", f"{fails}/{FAILS_BEFORE_ACTION} failed checks", []
    apps = foreground_apps()
    if apps is None:
        return "wait", "Payload Manager unreachable (PS5 off or in rest mode)", []
    recent = [t for t in launches if now - t < 3600]
    if len(recent) >= MAX_LAUNCHES_PER_HOUR:
        return "wait", f"{len(recent)} launches in the last hour, backing off", []
    games = [p for p in apps if p in protected]
    if games:
        return "wait", f"app from the pause still running (eboot.bin pid {games}), relaunch after it exits", []
    if apps and fails < 2 * FAILS_BEFORE_ACTION:
        return "wait", f"eboot.bin pid {apps} alive but API dead ({fails} checks), giving it time", []
    if apps:
        return "launch", f"PS5LM hung (eboot.bin pid {apps} alive, API dead)", apps
    return "launch", "PS5LM not running", []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", choices=["watch", "pause", "resume", "status"], default="watch")
    ap.add_argument("hours", nargs="?", type=float, default=3.0, help="pause length in hours (max 24)")
    ap.add_argument("--once", action="store_true", help="evaluate once and exit")
    ap.add_argument("--dry-run", action="store_true", help="never send the launch request")
    args = ap.parse_args()

    if args.command == "pause":
        set_pause(args.hours)
        print(status_json())
        return 0
    if args.command == "resume":
        set_pause(0)
        print(status_json())
        return 0
    if args.command == "status":
        print(status_json())
        return 0

    fails, launches, last_reason, protected, was_paused = 0, [], None, set(), False
    log("ps5lm-watch started")
    while True:
        now = time.time()
        until = paused_until()
        if until:
            if not was_paused:
                log(f"paused until {time.strftime('%H:%M', time.localtime(until))}")
                was_paused = True
            if not healthy():
                apps = foreground_apps() or []
                new = set(apps) - protected
                if new:
                    log(f"paused: protecting eboot.bin pid {sorted(new)} (game)")
                protected |= new
            fails, last_reason = 0, None
            time.sleep(CHECK_EVERY_SEC)
            continue
        if was_paused:
            log("pause over, watching again")
            was_paused = False
        if healthy():
            if fails >= FAILS_BEFORE_ACTION:
                log("PS5LM healthy again")
            fails, last_reason = 0, None
        else:
            fails += 1
            if args.once:
                fails = 2 * FAILS_BEFORE_ACTION
            action, reason, pids = decide(fails, launches, now, protected)
            if reason != last_reason and fails >= FAILS_BEFORE_ACTION:
                log(f"PS5LM down: {reason}")
                last_reason = reason
            if action == "launch":
                if args.dry_run:
                    log(f"dry run: would {'kill ' + str(pids) + ' and ' if pids else ''}launch PS5LM now")
                else:
                    launches.append(now)
                    if pids:
                        kill(pids)
                    if launch():
                        fails, last_reason = 0, None
        if protected:
            alive = foreground_apps()
            if alive is not None:
                protected &= set(alive)
        if args.once:
            log("once: PS5LM healthy" if fails == 0 else "once: done")
            return 0
        time.sleep(CHECK_EVERY_SEC)


if __name__ == "__main__":
    sys.exit(main())
