"""Command line: set up, find machines, and run the router or an agent."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import secrets
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

from . import __version__, config, discovery, engines, pairing, tailscale, untrusted
from .config import AGENT_PORT, GATEWAY_PORT, ConfigError
from .pairing import JoinCode
from .registry import Endpoint, Registry, fetch_friend, friend_session, friend_url
from .server import agent_app, router_app, serve


def _table(rows: list[tuple[str, ...]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


async def _registry(cfg: dict[str, Any]) -> Registry:
    async with aiohttp.ClientSession() as session, friend_session() as to_friends:
        registry = Registry(cfg, config.load_key(), session, to_friends)
        await registry.refresh()
        return registry


def _print_models(registry: Registry) -> None:
    for node in registry.nodes.values():
        state = "online" if node.online else "offline"
        print(f"\n{node.name}{' (friend)' if node.friend else ''}: {node.error or state}")
        for eng in node.engines:
            extra = f" ({eng.note})" if eng.note else ""
            print(f"  {eng.engine} {eng.version}".rstrip() + (f", {eng.state}" if eng.state != "ready" else "") + extra)
    everything = [*registry.endpoints.values(), *registry.friends.values()]
    if not everything:
        print("\nNo models found. Start a model server, or add a machine with `gvs5h-router nodes add`.")
        return
    print()
    rows = [("MODEL", "KIND", "CONTEXT", "SLOTS", "LOADED", "TOOLS", "TIER")]
    words = {True: "yes", False: "no", None: "?"}
    for e in sorted(everything, key=lambda e: (e.friend, e.id)):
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
    _print_models(asyncio.run(_registry(_own_only(config.load()))))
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


def _find_peer(target: str) -> tuple[tailscale.Peer | None, list[str]]:
    """The Tailscale machine behind any name or address, or None plus the addresses the name has."""
    known = tailscale.peers(tailscale.status())
    peer = tailscale.find_peer(known, target)
    if peer:
        return peer, peer.ips
    ips = tailscale.addresses(target)     # another name for a machine on the list?
    return next((p for p in known if set(ips) & set(p.ips)), None), ips


def _find_machine(target: str) -> tuple[tailscale.Peer | None, str]:
    """The Tailscale machine behind `target`, and why it must not get the cluster key ("" when it may)."""
    peer, ips = _find_peer(target)
    if peer is None:
        return None, (f"{target} is a Tailscale address, but Tailscale does not list it here, so its owner is unknown."
                      if tailscale.on_tailnet(target, ips) else "")
    if peer.same_user:
        return peer, ""
    if peer.tagged:
        return peer, f"{peer.name} is a tagged machine, and Tailscale does not say who owns those."
    return peer, f"{peer.name} belongs to somebody else."


PAIR_INSTEAD = ("It was not contacted. For a friend's machine, ask them to run `gvs5h-router share new` there "
                "and use the join code they get:\n  gvs5h-router nodes add <join code>")


def _own_only(cfg: dict[str, Any]) -> dict[str, Any]:
    """Leave out machines listed as own that Tailscale says belong to somebody else: they would get the cluster key."""
    known = tailscale.peers(tailscale.status()) if cfg["nodes"] else []
    kept = {}
    for name, entry in cfg["nodes"].items():
        own = isinstance(entry, dict) and entry.get("owner", "own") == "own"
        peer = tailscale.find_peer(known, str(entry.get("host") or "")) if own else None
        if peer and not peer.same_user and not peer.tagged:
            print(f"{name} belongs to somebody else, so it is not used. Remove it and pair with it instead:\n"
                  f"  gvs5h-router nodes remove {name}", file=sys.stderr)
            continue
        kept[name] = entry
    return {**cfg, "nodes": kept}


def _confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _list_nodes(cfg: dict[str, Any]) -> int:
    _table([("NAME", "HOST", "OWNER"), *((n, str(e.get("host", "")), str(e.get("owner", "own")))
                                         for n, e in cfg["nodes"].items())])
    if cfg["never"]:
        print("\nNever contacted: " + ", ".join(cfg["never"]))
    return 0


def _forget(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """Drop a machine from the settings, and a friend's key with it. A running router stops using the key at once."""
    entry = cfg["nodes"].pop(name)
    pairing.forget_key(str(entry.get("pairing") or "") if isinstance(entry, dict) else "")
    return entry


async def _friend_call(method: str, url: str, **kw: Any) -> dict[str, Any]:
    async with friend_session() as session, session.request(
            method, url, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=15), **kw) as r:
        if r.status == 401 and method == "DELETE":
            return {}                     # already removed on the other side
        if r.status != 200:
            raise untrusted.BadReply({403: "refused the join code. It is wrong, expired or already used, so ask for a "
                                      "new one"}.get(r.status, f"answered {r.status}"))
        return await untrusted.read_json(r.content, untrusted.MAX_LISTING)


def _unpair(url: str, key: str) -> bool:
    """Tell a friend's agent that the pairing is over. False when it could not be told."""
    try:
        asyncio.run(_friend_call("DELETE", url + "/v1/pairing", headers={"Authorization": f"Bearer {key}"}))
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, untrusted.BadReply):
        return False
    return True


def _remove_node(cfg: dict[str, Any], name: str) -> int:
    if name not in cfg["nodes"]:
        print(f"No machine called {name}.", file=sys.stderr)
        return 1
    entry = cfg["nodes"][name]
    key = pairing.load_key(str(entry.get("pairing") or ""))
    _forget(cfg, name)
    config.save(cfg)
    print(f"Removed {name}.")
    if key and not _unpair(friend_url(str(entry["host"]), int(entry.get("agent_port") or AGENT_PORT)), key):
        print("Its agent could not be told. The key is deleted here, so nothing is sent there any more. "
              "Your friend can clean up with `gvs5h-router share remove`.")
    return 0


def _never_contact(cfg: dict[str, Any], target: str) -> int:
    peer = tailscale.find_peer(tailscale.peers(tailscale.status()), target)
    name = peer.name if peer else target.lower()
    if name not in cfg["never"]:
        cfg["never"].append(name)
    for n in [n for n, e in cfg["nodes"].items()
              if n == name or (peer and str(e.get("host")) in (peer.host, *peer.ips))]:
        _forget(cfg, n)
    config.save(cfg)
    print(f"{name} will never be contacted.")
    return 0


def _blocked(cfg: dict[str, Any], target: str, peer: tailscale.Peer | None) -> bool:
    if not tailscale.is_blocked(peer or target, cfg["never"]):
        return False
    print(f"{target} is on your never-contact list. Remove it from {config.config_path()} first.", file=sys.stderr)
    return True


def _add_own(args: argparse.Namespace, cfg: dict[str, Any], target: str) -> int:
    peer, foreign = _find_machine(target)
    if _blocked(cfg, target, peer):
        return 1
    if foreign:
        print(f"{foreign} {PAIR_INSTEAD}", file=sys.stderr)
        return 1
    if args.key_file and not config.load_key():
        config.ensure_key(Path(args.key_file).expanduser().read_text(encoding="utf-8"))
    host = peer.host if peer else target
    name = config.slug(args.name or (peer.name if peer else (target if target[0].isdigit() else target.split(".")[0])))
    before = cfg["nodes"].get(name, {})
    if before.get("owner", "own") != "own":
        print(f"{name} is a friend's machine. Remove it first, or pick another --name.", file=sys.stderr)
        return 1
    facts, found, problem = asyncio.run(_look(host, cfg, config.load_key(), args.agent_port))
    if problem:
        print(f"{name}: {problem}. Copy {config.key_path()} from this machine to that one.", file=sys.stderr)
        return 1
    if not found and not facts and not args.force:
        print(f"Nothing answered on {host}. Model servers usually listen only on their own machine, so run the agent "
              "there:\n  gvs5h-router agent\nUse --force to add it anyway.", file=sys.stderr)
        return 1
    entry: dict[str, Any] = {**before, "host": host}
    if args.agent_port != AGENT_PORT:
        entry["agent_port"] = args.agent_port
    cfg["nodes"][name] = entry
    config.save(cfg)
    print(f"Added {name}: {_describe(facts, found)}\nNew models on it will show up by themselves. "
          "Restart the router if it is running.")
    return 0


def _friend_host(cfg: dict[str, Any], code: JoinCode, outside_tailscale: bool) -> list[str]:
    """Every address of the machine in a join code, the one to use first. Empty after saying why it cannot be used.

    A friend wrote the code, so its address only counts when Tailscale lists it.
    """
    data = tailscale.status()
    peer = tailscale.find_peer(tailscale.peers(data), code.host)
    ips: list[str] = []
    if peer is None and outside_tailscale:
        peer, ips = _find_peer(code.host)
    if _blocked(cfg, code.host, peer):
        return []
    if peer:
        return [peer.host, *peer.ips]
    if outside_tailscale:
        return [code.host, *ips]
    if data is None:
        print("Tailscale is not running on this machine.", file=sys.stderr)
    elif tailscale.is_tagged(data):
        print("This machine is tagged in Tailscale, and tagged machines cannot reach shared ones. Run the router on a "
              "machine you are signed in to as yourself.", file=sys.stderr)
    else:
        print(f"Tailscale does not list {code.host} here. Accept your friend's share link first, then try again. "
              "The join code was not used.", file=sys.stderr)
    return []


def _add_friend(args: argparse.Namespace, cfg: dict[str, Any], text: str) -> int:
    code = JoinCode.decode(text)
    addresses = _friend_host(cfg, code, args.outside_tailscale)
    if not addresses:
        return 1
    host = addresses[0]
    name = config.slug(args.name or (host if host[0].isdigit() else host.split(".")[0]))
    taken = {config.slug(n) for n in cfg["nodes"]} | {config.slug(str(cfg.get("name") or config.local_node_name()))}
    if name in taken:
        print(f"You already have a machine called {name}. Pick another name with --name. The join code was not used.",
              file=sys.stderr)
        return 1
    had_cluster_key = [n for n, e in cfg["nodes"].items()
                       if e.get("owner", "own") == "own" and str(e.get("host") or "").lower() in map(str.lower, addresses)]
    if had_cluster_key:
        print(f"{host} is already added as your own machine {had_cluster_key[0]}, so it has seen your cluster key. "
              f"Remove it first, then delete {config.key_path()} and run `gvs5h-router init` for a new key. "
              "The join code was not used.", file=sys.stderr)
        return 1
    url = friend_url(host, code.port)
    key, approved = "", False
    try:
        reply = asyncio.run(_friend_call("POST", url + "/v1/pair", json={"id": code.id, "secret": code.secret}))
        key = reply.get("key") if pairing.valid_secret(reply.get("key")) else ""
        if not key:
            raise untrusted.BadReply("sent a malformed key")
        found, unusable = asyncio.run(_friend_listing(url, key))
        print(f"{name} ({host}) shares:")
        for m in found.models:
            print(f"  {m.backend_id}  {m.kind}, context {m.context or '?'}")
        if not found.models:
            print("  nothing right now")
        if unusable:
            print(f"  and {unusable} that cannot be used")
        print("\nTheir owner can read everything you send there. Requests stay on your own machines unless you mark them.")
        approved = args.yes or _confirm("Add this machine?")
    except untrusted.BadReply as e:
        print(f"{name}: the agent {e}.", file=sys.stderr)
        return 1
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
        print(f"{name}: not reachable ({type(e).__name__}). Is `gvs5h-router agent` running there?", file=sys.stderr)
        return 1
    finally:
        if key and not approved:
            _unpair(url, key)
    if not approved:
        print("Not added. The pairing was ended, so a new try needs a new join code.")
        return 1
    entry = {"owner": "friend", "host": host, "pairing": pairing.save_key(key)}
    if code.port != AGENT_PORT:
        entry["agent_port"] = code.port
    cfg["nodes"][name] = entry
    config.save(cfg)
    print(f"Added {name}. Restart the router if it is running.")
    return 0


async def _friend_listing(url: str, key: str) -> tuple[engines.EngineInfo, int]:
    async with friend_session() as session:
        return await fetch_friend(session, url, key)


def cmd_nodes(args: argparse.Namespace) -> int:
    cfg = config.load()
    if args.action == "list":
        return _list_nodes(cfg)
    target = str(args.target or "").strip()
    if not target:
        print("Give a machine name, an address or a join code.", file=sys.stderr)
        return 2
    if args.action == "remove":
        return _remove_node(cfg, config.slug(target))
    if args.action == "never":
        return _never_contact(cfg, target)
    return _add_friend(args, cfg, target) if target.startswith(pairing.CODE_PREFIX) else _add_own(args, cfg, target)


# --- sharing this machine with a friend, and keys for apps ----------------------------------------


def _pick_models(wanted: str | None) -> list[dict[str, str]]:
    """Ask which local models to share. Returns the name a friend sees and what it stands for."""
    registry = asyncio.run(_registry({**config.load(), "nodes": {}, "scan_local": True}))
    offered = sorted((e for e in registry.endpoints.values() if e.model.kind in ("chat", "embedding")), key=lambda e: e.id)
    if not offered:
        raise ConfigError("no models found on this machine. Start a model server first")
    if wanted is None:
        _table([("", "MODEL", "KIND", "SERVER"),
                *((str(i), e.name, e.model.kind, e.engine) for i, e in enumerate(offered, 1))])
        try:
            wanted = input("\nNumbers of the models to share, for example 1,3: ")
        except EOFError:
            wanted = ""
    chosen: dict[str, Endpoint] = {}
    for word in filter(None, (w.strip() for w in wanted.split(","))):
        matches = [offered[int(word) - 1]] if word.isdecimal() and 0 < int(word) <= len(offered) else [
            e for e in offered if word.lower() in (e.id.lower(), e.name.lower())]
        if len(matches) != 1:
            raise ConfigError(f"'{word}' matches {len(matches)} models. Use a number from the list" if matches
                              else f"there is no model '{word}' here")
        chosen[matches[0].id] = matches[0]
    if not chosen:
        raise ConfigError("no models picked, so nothing is shared")
    out: dict[str, dict[str, str]] = {}
    for ep in chosen.values():
        base = untrusted.safe_id(re.sub(r"[^A-Za-z0-9._:+-]+", "-", ep.name).strip("-._:+")[:90]) or "model"
        name, n = base, 2
        while name.lower() in out:
            name, n = f"{base}-{n}", n + 1
        out[name.lower()] = {"id": name, "url": ep.url, "backend_id": ep.model.backend_id}
    return list(out.values())


def _share_new(args: argparse.Namespace) -> int:
    data = tailscale.status()
    host = (args.host or tailscale.own_name(data)).lower()
    if not host:
        print("Tailscale is not running on this machine. Start it first.", file=sys.stderr)
        return 1
    models = _pick_models(args.models)
    code = pairing.create_code(host, args.port or AGENT_PORT, args.name or args.target or "friend", models)
    JoinCode.decode(code.encode())        # a host we would refuse ourselves is an error here, not at the friend's
    print("\nThis code shares: " + ", ".join(m["id"] for m in models) + f"""

1. Keep the agent running here:  gvs5h-router agent
2. Share this machine in Tailscale: https://login.tailscale.com/admin/machines
   Open the menu of {host.split('.')[0]}, pick Share, and send the link to your friend.
3. Send your friend this join code. It works once and expires in 24 hours. Treat it like a password:

{code.encode()}
""")
    return 0


def _share_list() -> int:
    limits = pairing.limits()
    print(f"Sharing is {'paused' if limits.paused else 'on'}, at most {limits.max_requests} request(s) at once.")
    rows = [(str(r["id"]), str(r.get("name") or ""), state, ", ".join(m["id"] for m in pairing.shared_models(r)))
            for state, records in (("paired", pairing.pairings()), ("code not used yet", pairing.open_codes())) for r in records]
    if rows:
        print()
        _table([("ID", "NAME", "STATE", "MODELS"), *rows])
    else:
        print("Nobody is paired with this machine. Make a join code: gvs5h-router share new")
    return 0


def cmd_share(args: argparse.Namespace) -> int:
    if args.action == "new":
        return _share_new(args)
    if args.action == "list":
        return _share_list()
    limits = pairing.limits()
    if args.action in ("pause", "resume"):
        pairing.set_limits(pairing.Limits(limits.max_requests, args.action == "pause"))
        print("Paused. Running requests finish, new ones are refused." if args.action == "pause" else "Sharing is on.")
        return 0
    target = str(args.target or "").strip()
    if args.action == "limit":
        if not target.isdecimal() or int(target) < 1:
            print("Give the number of requests friends may run at once, 1 or more.", file=sys.stderr)
            return 2
        pairing.set_limits(pairing.Limits(int(target), limits.paused))
        print(f"Friends can run {int(target)} request(s) at once.")
        return 0
    if not target:
        print("Give the id or name from `gvs5h-router share list`.", file=sys.stderr)
        return 2
    changed = pairing.end(target) if args.action == "remove" else pairing.update_models(target, _pick_models(args.models))
    if not changed:
        print(f"No pairing called {target}.", file=sys.stderr)
        return 1
    print("Removed. The key no longer works." if args.action == "remove" else "Changed what they can use.")
    return 0


def cmd_clients(args: argparse.Namespace) -> int:
    clients = config.load_clients()
    name = config.slug(args.name) if args.name else ""
    if args.action == "list":
        _table([("NAME", "MAY USE FRIENDS' MACHINES"),
                *((n, "yes, for everything it sends" if c.get("share_with_friends") is True else "no") for n, c in clients.items())])
        return 0
    if not name:
        print("Give the app a name.", file=sys.stderr)
        return 2
    if args.action == "remove":
        if clients.pop(name, None) is None:
            print(f"No key called {name}.", file=sys.stderr)
            return 1
        config.save_clients(clients)
        print(f"Removed {name}. Its key no longer works.")
        return 0
    if name in clients:
        print(f"There is already a key called {name}. Remove it first.", file=sys.stderr)
        return 1
    key = secrets.token_urlsafe(32)
    clients[name] = {"key_sha256": config.digest(key), "share_with_friends": bool(args.share_with_friends)}
    config.save_clients(clients)
    print(f"Key for {name}, shown only now:\n\n{key}\n")
    if args.share_with_friends:
        print("Everything sent with this key may go to a friend's machine.")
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
    app = make(config.load() if agent else _own_only(config.load()), config.load_key())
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
    s.add_argument("target", nargs="?", help="Tailscale name, address, or a friend's join code")
    s.add_argument("--name", help="short name used in model ids")
    s.add_argument("--agent-port", type=int, default=AGENT_PORT)
    s.add_argument("--key-file", help="cluster key, if this machine has none yet")
    s.add_argument("--yes", action="store_true", help="join code: add it without asking")
    s.add_argument("--outside-tailscale", action="store_true",
                   help="join code: accept an address that is not on Tailscale. Traffic to it is not encrypted")
    s.add_argument("--force", action="store_true", help="add it even if nothing answers")
    s.set_defaults(run=cmd_nodes)
    s = sub.add_parser("share", help="let a friend's router use models on this machine")
    s.add_argument("action", choices=["new", "list", "models", "limit", "pause", "resume", "remove"])
    s.add_argument("target", nargs="?", help="id or name of a pairing, or the number for `limit`")
    s.add_argument("--name", help="who the join code is for")
    s.add_argument("--models", help="models to share, separated by commas, instead of asking")
    s.add_argument("--host", help="address your friend reaches this machine at, if not its Tailscale name")
    s.add_argument("--port", type=int, help="port of the agent")
    s.set_defaults(run=cmd_share)
    s = sub.add_parser("clients", help="keys for apps that use the router")
    s.add_argument("action", choices=["list", "add", "remove"])
    s.add_argument("name", nargs="?")
    s.add_argument("--share-with-friends", action="store_true", help="everything sent with this key may go to a friend's machine")
    s.set_defaults(run=cmd_clients)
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
