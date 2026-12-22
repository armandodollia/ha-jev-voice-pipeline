"""Command line: set up, find machines, and run the router or an agent."""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

from . import __version__, config, discovery, engines, tailscale
from .config import AGENT_PORT, GATEWAY_PORT, ConfigError
from .registry import Registry
from .server import agent_app, router_app, serve


def _table(rows: list[tuple[str, ...]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


async def _registry(cfg: dict[str, Any]) -> Registry:
    async with aiohttp.ClientSession() as session:
        registry = Registry(cfg, config.load_key(), session)
        await registry.refresh()
        return registry


def _print_models(registry: Registry) -> None:
    for node in registry.nodes.values():
        state = "online" if node.online else "offline"
        print(f"\n{node.name}: {node.error or state}")
        for eng in node.engines:
            extra = f" ({eng.note})" if eng.note else ""
            print(f"  {eng.engine} {eng.version}".rstrip() + (f", {eng.state}" if eng.state != "ready" else "") + extra)
    if not registry.endpoints:
        print("\nNo models found. Start a model server, or add a machine with `gvs5h-router nodes add`.")
        return
    print()
    rows = [("MODEL", "KIND", "CONTEXT", "SLOTS", "LOADED", "TOOLS", "TIER")]
    words = {True: "yes", False: "no", None: "?"}
    for e in sorted(registry.endpoints.values(), key=lambda e: e.id):
        rows.append((e.id, e.model.kind, str(e.model.context or f"? (using {e.context})"), str(e.model.slots or "?"),
                     words[e.model.loaded], words[e.model.tools], str(e.tier or "-")))
    _table(rows)
    if any(e.engine == "ollama" and not e.model.context for e in registry.endpoints.values()):
        print("\nOllama only reports its context size while a model is loaded. Set OLLAMA_CONTEXT_LENGTH on that "
              "machine for longer prompts.")


def cmd_init(args: argparse.Namespace) -> int:
    cfg = config.load()
    key = Path(args.key_file).expanduser().read_text(encoding="utf-8") if args.key_file else None
    config.ensure_key(key)
    config.save(cfg)
    print(f"Settings: {config.config_path()}\nCluster key: {config.key_path()}")
    _print_models(asyncio.run(_registry(cfg)))
    print(f"\nNext: gvs5h-router serve\nThen point clients at http://127.0.0.1:{GATEWAY_PORT}/v1 with the cluster key.")
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    _print_models(asyncio.run(_registry(config.load())))
    return 0


async def _look(host: str, cfg: dict[str, Any], key: str, agent_port: int) -> tuple[dict[str, Any], list[Any], str]:
    ports = [*config.DEFAULT_PORTS, *(cfg.get("ports") or [])]
    async with aiohttp.ClientSession() as session:
        try:
            facts, found = await discovery.scan_node(session, host, ports, key, agent_port=agent_port)
        except discovery.AgentError as e:
            return {}, [], str(e)
    return facts, found, ""


def _describe(facts: dict[str, Any], found: list[Any]) -> str:
    listed = ", ".join(f"{e.engine} ({len(e.models)} models)" if e.state == "ready" else f"{e.engine} ({e.state})"
                       for e in found)
    return f"{'agent, ' if facts.get('agent') else ''}{listed or 'no model servers'}"


def cmd_scan(args: argparse.Namespace) -> int:
    """List own Tailscale machines. Nothing is contacted until the user names it or passes --probe."""
    cfg = config.load()
    data = tailscale.status()
    if data is None:
        print("Tailscale is not running on this machine. Add machines by address: gvs5h-router nodes add <host>")
        return 1
    peers = tailscale.scannable(tailscale.peers(data), cfg["never"])
    known = {str(n.get("host", "")).lower() for n in cfg["nodes"].values()}
    if not peers:
        print("No other computers of yours are online on Tailscale.")
        return 0
    if not args.probe:
        print("Your computers on Tailscale (not contacted yet):\n")
        _table([("NAME", "OS", "STATUS"), *((p.name, p.os, "added" if p.host.lower() in known else "") for p in peers)])
        print("\nAdd one:              gvs5h-router nodes add <name>"
              "\nCheck all for models: gvs5h-router scan --probe"
              "\nNever contact one:    gvs5h-router nodes never <name>")
        return 0

    async def check(p: tailscale.Peer) -> str:
        async with aiohttp.ClientSession() as session:
            url = discovery.base_url(p.host, AGENT_PORT)
            has_agent = (await discovery.port_open(p.host, AGENT_PORT, 2.0)
                         and await engines.agent_health(session, url) is not None)
            found = await discovery.scan_ports(session, p.host, list(config.DEFAULT_PORTS))
        return _describe({"agent": has_agent}, found) if (has_agent or found) else ""

    async def check_all() -> list[str]:
        return await asyncio.gather(*(check(p) for p in peers))

    results = asyncio.run(check_all())
    _table([("NAME", "OS", "FOUND"), *((p.name, p.os, r or "-") for p, r in zip(peers, results))])
    print("\nAdd one: gvs5h-router nodes add <name>")
    return 0


def cmd_nodes(args: argparse.Namespace) -> int:
    cfg = config.load()
    if args.action == "list":
        rows = [("NAME", "HOST"), *((n, str(e.get("host", ""))) for n, e in cfg["nodes"].items())]
        _table(rows)
        if cfg["never"]:
            print("\nNever contacted: " + ", ".join(cfg["never"]))
        return 0
    target = str(args.target or "").strip()
    if not target:
        print("Give a machine name or address.", file=sys.stderr)
        return 2
    if args.action == "remove":
        if cfg["nodes"].pop(config.slug(target), None) is None:
            print(f"No machine called {target}.", file=sys.stderr)
            return 1
        config.save(cfg)
        print(f"Removed {target}.")
        return 0
    peer = tailscale.find_peer(tailscale.peers(tailscale.status()), target)
    if args.action == "never":
        name = peer.name if peer else target.lower()
        if name not in cfg["never"]:
            cfg["never"].append(name)
        for n in [n for n, e in cfg["nodes"].items() if n == name or (peer and str(e.get("host")) in (peer.host, *peer.ips))]:
            del cfg["nodes"][n]
        config.save(cfg)
        print(f"{name} will never be contacted.")
        return 0
    if tailscale.is_blocked(peer or target, cfg["never"]):
        print(f"{target} is on your never-contact list. Remove it from {config.config_path()} first.", file=sys.stderr)
        return 1
    if peer and not peer.same_user and not args.other_user:
        print(f"{peer.name} belongs to a different Tailscale user, who could read every prompt sent to it.\n"
              "Add --other-user if you trust that machine with everything.", file=sys.stderr)
        return 1
    if args.key_file and not config.load_key():
        config.ensure_key(Path(args.key_file).expanduser().read_text(encoding="utf-8"))
    host = peer.host if peer else target
    name = config.slug(args.name or (peer.name if peer else (target if target[0].isdigit() else target.split(".")[0])))
    facts, found, problem = asyncio.run(_look(host, cfg, config.load_key(), args.agent_port))
    if problem:
        print(f"{name}: {problem}. Copy {config.key_path()} from this machine to that one.", file=sys.stderr)
        return 1
    if not found and not facts and not args.force:
        print(f"Nothing answered on {host}. Model servers usually listen only on their own machine, so run the agent "
              "there:\n  gvs5h-router agent\nUse --force to add it anyway.", file=sys.stderr)
        return 1
    entry: dict[str, Any] = {**cfg["nodes"].get(name, {}), "host": host}
    if args.agent_port != AGENT_PORT:
        entry["agent_port"] = args.agent_port
    cfg["nodes"][name] = entry
    config.save(cfg)
    print(f"Added {name}: {_describe(facts, found)}\nNew models on it will show up by themselves. "
          "Restart the router if it is running.")
    return 0


def _wait_for_tailscale(seconds: float = 60.0) -> str | None:
    """This machine's Tailscale address. At login the agent can start before Tailscale is connected."""
    deadline = time.monotonic() + seconds
    while not (ip := tailscale.own_ip(tailscale.status())):
        if not tailscale.find_cli() or time.monotonic() >= deadline:
            return None
        time.sleep(2)
    return ip


def _bind(value: str | None, *, agent: bool) -> list[str]:
    """Addresses to listen on. Never every interface unless the user asks for it by address."""
    if value and value != "tailscale":
        return [value]
    ip = _wait_for_tailscale() if (agent or value == "tailscale") else None
    if ip:
        return ["127.0.0.1", ip]
    if value == "tailscale":
        raise ConfigError("Tailscale is not running on this machine")
    return ["127.0.0.1"]


def cmd_serve(args: argparse.Namespace) -> int:
    agent = args.command == "agent"
    if agent:
        config.ensure_key(Path(args.key_file).expanduser().read_text(encoding="utf-8") if args.key_file else None)
    make, port = (agent_app, args.port or AGENT_PORT) if agent else (router_app, args.port or GATEWAY_PORT)
    app = make(config.load(), config.load_key())
    hosts = _bind(args.host, agent=agent)
    print(f"{'Agent' if agent else 'Router'} on " + ", ".join(discovery.base_url(h, port) for h in hosts), flush=True)
    if agent and hosts == ["127.0.0.1"]:
        print("Only this machine can reach it. Start Tailscale, or pass --host <this machine's address>.", flush=True)
    try:
        asyncio.run(serve(app, hosts, port))
    except KeyboardInterrupt:
        pass
    except OSError as e:
        print(f"Cannot listen on port {port}: {e}", file=sys.stderr)
        return 1
    return 0


def service_text(role: str, exe: str, platform: str) -> str:
    """Definition that starts the router or agent at login, plus how to turn it on. No admin rights needed."""
    if platform == "darwin":
        label = f"local.gvs5h-router.{role}"
        path = f"~/Library/LaunchAgents/{label}.plist"
        return (f'<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict>\n'
                f"  <key>Label</key><string>{label}</string>\n"
                f"  <key>ProgramArguments</key><array><string>{exe}</string><string>{role}</string></array>\n"
                f"  <key>RunAtLoad</key><true/>\n  <key>KeepAlive</key><true/>\n</dict></plist>\n\n"
                f"Save as {path}, then run:\n  launchctl bootstrap gui/$(id -u) {path}\n")
    if platform == "win32":
        return ("Run in PowerShell:\n"
                f"  $a = New-ScheduledTaskAction -Execute '{exe}' -Argument '{role}'\n"
                "  $t = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME\n"
                "  $s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 3 "
                "-RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries\n"
                f"  Register-ScheduledTask -TaskName 'gvs5h-router-{role}' -Action $a -Trigger $t -Settings $s\n"
                f"  Start-ScheduledTask -TaskName 'gvs5h-router-{role}'\n")
    unit = f"gvs5h-router-{role}.service"
    return (f"[Unit]\nDescription=gvs5h-router {role}\n\n[Service]\nExecStart={exe} {role}\n"
            f"Restart=always\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n\n"
            f"Save as ~/.config/systemd/user/{unit}, then run:\n  systemctl --user enable --now {unit}\n"
            "  loginctl enable-linger   # keep it running when you are logged out\n")


def cmd_service(args: argparse.Namespace) -> int:
    print(service_text(args.role, shutil.which("gvs5h-router") or str(Path(sys.argv[0]).resolve()), sys.platform))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gvs5h-router", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("init", help="create the settings and key, and list this machine's models")
    s.add_argument("--key-file", help="use the cluster key from another machine")
    s.set_defaults(run=cmd_init)
    sub.add_parser("models", help="list every model found on every machine").set_defaults(run=cmd_models)
    s = sub.add_parser("scan", help="list your other computers on Tailscale")
    s.add_argument("--probe", action="store_true", help="contact each one and look for models")
    s.set_defaults(run=cmd_scan)
    s = sub.add_parser("nodes", help="add or remove machines")
    s.add_argument("action", choices=["list", "add", "remove", "never"])
    s.add_argument("target", nargs="?", help="Tailscale name or address")
    s.add_argument("--name", help="short name used in model ids")
    s.add_argument("--agent-port", type=int, default=AGENT_PORT)
    s.add_argument("--key-file", help="cluster key, if this machine has none yet")
    s.add_argument("--other-user", action="store_true", help="allow a machine of another Tailscale user")
    s.add_argument("--force", action="store_true", help="add it even if nothing answers")
    s.set_defaults(run=cmd_nodes)
    for name, text in (("serve", "run the router"), ("agent", "share this machine's model servers with your router")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--host", help="address to listen on, or 'tailscale'")
        s.add_argument("--port", type=int)
        s.set_defaults(run=cmd_serve, key_file=None)
        if name == "agent":
            s.add_argument("--key-file", help="cluster key copied from the router's machine")
    s = sub.add_parser("service", help="show how to start the router or agent at login")
    s.add_argument("role", choices=["serve", "agent"])
    s.set_defaults(run=cmd_service)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    try:
        return args.run(args)
    except (ConfigError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
