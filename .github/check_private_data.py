"""Fail when a tracked file holds a real tailnet name, a Tailscale address or a personal home folder."""

import re
import subprocess
import sys

PLACEHOLDER_TAILNETS = {"your-tailnet", "example-tailnet", "example"}
PLACEHOLDER_USERS = {"user", "you", "someone", "me", "username", "yourname", "sam"}
CHECKS = [
    (re.compile(r"([a-z0-9-]+)\.ts\.net\b", re.I), PLACEHOLDER_TAILNETS),
    (re.compile(r"\b(100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+)\.\d+\b"), {"100.64.0"}),
    (re.compile(r"(?:/Users|/home|[A-Z]:\\+Users)[/\\]+([A-Za-z0-9._-]+)"), PLACEHOLDER_USERS),
]

bad = 0
for name in subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0"):
    try:
        text = open(name, encoding="utf-8").read() if name else ""
    except (UnicodeDecodeError, OSError):
        continue
    for number, line in enumerate(text.splitlines(), 1):
        if any(m.group(1).lower() not in allowed for pattern, allowed in CHECKS for m in pattern.finditer(line)):
            print(f"{name}:{number}: looks like private data")
            bad += 1
sys.exit(1 if bad else 0)
