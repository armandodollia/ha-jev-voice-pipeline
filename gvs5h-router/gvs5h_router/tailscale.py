"""Find the user's own machines on their tailnet. Reads the local Tailscale client only."""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import slug

# Every Tailscale address is in one of these.
TAILNET_RANGES = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
DESKTOP_OS = {"macos", "linux", "windows"}


@dataclass
class Peer:
    name: str
    host: str                             # MagicDNS name, or an IP when MagicDNS is off
    ips: list[str]
    os: str
    online: bool
    same_user: bool
    tagged: bool


def find_cli() -> str | None:
    candidates = [
        shutil.which("tailscale"),
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"),
    ]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def status() -> dict[str, Any] | None:
    """Parsed `tailscale status --json`, or None when Tailscale is missing or stopped."""
    cli = find_cli()
    if not cli:
        return None
    try:
        out = subprocess.run([cli, "status", "--json"], capture_output=True, timeout=10, check=False).stdout
        data = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("BackendState") == "Running" else None


def own_ip(data: dict[str, Any] | None) -> str | None:
    ips = ((data or {}).get("Self") or {}).get("TailscaleIPs") or []
    return next((ip for ip in ips if "." in ip), None)


def own_name(data: dict[str, Any] | None) -> str:
    """This machine's full Tailscale name, or its address when MagicDNS is off."""
    name = str(((data or {}).get("Self") or {}).get("DNSName") or "").rstrip(".").lower()
    return name or own_ip(data) or ""


def is_tagged(data: dict[str, Any] | None) -> bool:
    return bool(((data or {}).get("Self") or {}).get("Tags"))


def peers(data: dict[str, Any] | None) -> list[Peer]:
    data = data or {}
    me = (data.get("Self") or {}).get("UserID")
    out = []
    for p in (data.get("Peer") or {}).values():
        ips = [str(ip) for ip in p.get("TailscaleIPs") or []]
        dns = str(p.get("DNSName") or "").rstrip(".")
        if not (dns or ips):
            continue
        # HostName can be "localhost" or repeat across machines. The DNS label is unique.
        out.append(Peer(slug(dns.split(".")[0] or str(p.get("HostName") or ips[0])), dns or ips[0], ips,
                        str(p.get("OS") or "").lower(), bool(p.get("Online")),
                        me is not None and p.get("UserID") == me and not p.get("ShareeNode"), bool(p.get("Tags"))))
    return sorted(out, key=lambda x: x.name)


def find_peer(all_peers: list[Peer], target: str) -> Peer | None:
    t = target.strip().rstrip(".").lower()
    return next((p for p in all_peers if t in (p.name, p.host.lower(), *p.ips)), None)


def addresses(host: str) -> list[str]:
    """IP addresses of a name. Looks the name up without contacting the machine."""
    try:
        return list(dict.fromkeys(str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)))
    except (OSError, UnicodeError):
        return []


def on_tailnet(host: str, ips: list[str]) -> bool:
    if host.strip().rstrip(".").lower().endswith(".ts.net"):
        return True
    return any(ipaddress.ip_address(ip.split("%")[0]) in net for ip in ips for net in TAILNET_RANGES)


def is_blocked(peer_or_host: Peer | str, never: list[str]) -> bool:
    """True when a machine is on the user's never-contact list, by any of its names."""
    if isinstance(peer_or_host, Peer):
        names = {peer_or_host.name, peer_or_host.host.lower(), *peer_or_host.ips}
    else:
        h = peer_or_host.strip().rstrip(".").lower()
        names = {h, slug(h.split(".")[0])} if not h.replace(".", "").isdigit() else {h}
    return any(str(n).strip().rstrip(".").lower() in names or slug(str(n)) in names for n in never)


def scannable(all_peers: list[Peer], never: list[str]) -> list[Peer]:
    """Online computers of the same Tailscale user. Phones, servers with tags and other people's machines are out."""
    return [p for p in all_peers
            if p.online and p.same_user and not p.tagged and p.os in DESKTOP_OS and not is_blocked(p, never)]


def foreign(nodes: dict[str, Any]) -> list[str]:
    """Names of machines that are set up as the user's own, but that Tailscale says belong to somebody else."""
    own = {n: e for n, e in nodes.items() if isinstance(e, dict) and e.get("owner", "own") == "own"}
    known = peers(status()) if own else []
    found = {n: find_peer(known, str(e.get("host") or "")) for n, e in own.items()}
    return [n for n, p in found.items() if p and not p.same_user and not p.tagged]
