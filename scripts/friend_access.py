"""Friends' keys: they may use a machine only while its owner is not using it.

A key in secrets/friends/<name>.txt belongs to a friend. Every other key is the owner's. For friends:
  - a machine is free once the owner has sent it nothing and held no lease on it for `friend_idle_minutes` (10);
  - when the owner sends a request to a machine, friends' requests on it are stopped first;
  - the MacBook must also have been untouched that long. When it does not say so, it counts as in use;
  - the gateway protects a loaded overnight model from other requests, but not one that a friend loaded;
  - nothing they send is held in a queue, reserves a machine, or shows up as text in the monitor.
That setting goes in config.json, and `not_for_friends` can list machines to keep out, e.g. ["m5"]. Delete a friend's key file to cut them off (read at each request).

Handlers call `await enter(request, machine)` before they use a machine and return what it gives them, if anything.
"""
import asyncio
import json
import time

from aiohttp import web

NODES = {"4090": "rtx4090", "3080": "rtx3080", "m5": "m5_pro", "ps5": "ps5"}
MONITOR_NODES = {**NODES, "m5": "m5pro"}
PATHS = {"/v1/models", "/v1/chat/completions", "/v1/decision", "/v1/gvs5h/presets", "/v1/gvs5h/catalog",
         "/v1/gvs5h/route", "/v1/gvs5h/lease", "/monitor/state"}
LEAVE_TIMEOUT_SEC = 20.0
GOODBYE_TIMEOUT_SEC = 5.0
WATCH_EVERY_SEC = 10.0
WATCH_STALE_SEC = 45.0


def refuse(message, status=503):
    return web.json_response({"error": {"message": message, "type": "owner_first", "code": status}}, status=status,
                             headers={"Retry-After": "300"} if status == 503 else None)


class FriendAccess:
    def __init__(self, key_dir, live_leases, state_file, *, idle_minutes=10.0, closed=()):
        self.key_dir = key_dir
        self.live_leases = live_leases            # callable(app) -> {id: {"node": ...}}, the owner's only
        self.idle_sec = float(idle_minutes) * 60.0
        self.closed = frozenset(closed)
        self.touched = {"m5": None}               # machine -> (when we heard, when its owner last used it by hand)
        self.owner = {}                           # machine -> owner requests on it right now
        self.last_used = {}                       # machine -> when the owner's last one ended
        self.friends = {}                         # machine -> {task: friend's request}
        self.state_file = state_file
        try:                                      # {machine: profiles that a friend loaded and the owner did not use since}
            self.loaded = {m: set(p) for m, p in json.loads(state_file.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError, TypeError, AttributeError):
            self.loaded = {}
        self.started = time.monotonic()           # after a restart nobody knows, so that counts as use

    def label(self, key):
        """`friend-<name>` for a friend's key, else None."""
        if key and self.key_dir.is_dir():
            for f in self.key_dir.glob("*.txt"):
                if f.read_text(encoding="utf-8").strip() == key:
                    return f"friend-{f.stem}"
        return None

    # --- who may use what -------------------------------------------------------------------------

    def in_use(self, app, machine):
        """The owner is using this machine, or did so a moment ago."""
        if self.owner.get(machine):
            return True
        node = NODES.get(machine, machine)
        if any(rec.get("node") == node for rec in self.live_leases(app).values()):
            self.last_used[machine] = time.monotonic()
            return True
        if machine in self.touched:
            heard, touched = self.touched[machine] or (0.0, 0.0)
            now = time.monotonic()
            if now - heard > WATCH_STALE_SEC or now - touched < self.idle_sec:
                return True
        # Decisions take a fraction of a second, so the PS5 needs no quiet period.
        quiet = 0.0 if machine == "ps5" else self.idle_sec
        return time.monotonic() - self.last_used.get(machine, self.started) < quiet

    def open_to_friends(self, app, machine):
        return machine not in self.closed and not self.in_use(app, machine)

    async def enter(self, request, machine):
        """Take a place on a machine. Returns the reply to send when a friend has to wait, else None."""
        entered = request.setdefault("machines_entered", set()) if hasattr(request, "setdefault") else set()
        if machine in entered:
            return None
        if is_friend(request):
            if machine in self.closed:
                return refuse(f"the {machine} is not shared", 403)
            if self.in_use(request.app, machine):
                return refuse(f"the owner is using the {machine}. Try again later")
            entered.add(machine)
            self.friends.setdefault(machine, {})[asyncio.current_task()] = request
            return None
        entered.add(machine)
        self.owner[machine] = self.owner.get(machine, 0) + 1      # before any await, so no friend can slip in
        await self.clear(machine)
        return None

    def sending(self, request, machine, profile, already_loaded=False):
        """Call right before a request goes to a machine with this profile, to remember who had it loaded. The machine may
        fail to load it and keep what it had, so what is known about other profiles stays."""
        profiles = self.loaded.setdefault(machine, set())
        before = set(profiles)
        if not is_friend(request):
            profiles.discard(profile)             # the owner's
        elif not already_loaded:
            profiles.add(profile)
        if profiles != before:
            try:
                self.state_file.write_text(json.dumps({m: sorted(p) for m, p in self.loaded.items()}), encoding="utf-8")
            except OSError:
                pass                              # only matters if the gateway restarts now

    def loaded_by_friend(self, machine, profile):
        return profile in self.loaded.get(machine, ())

    async def clear(self, machine):
        """Stop friends' requests on a machine and wait until they are gone."""
        running = dict(self.friends.get(machine) or {})
        for task, request in running.items():
            request["stopped_for_owner"] = True
            task.cancel()
        until = time.monotonic() + LEAVE_TIMEOUT_SEC
        while any(t in (self.friends.get(machine) or {}) for t in running) and time.monotonic() < until:
            await asyncio.sleep(0.01)

    async def watch(self, app, machine, read):
        """Keep asking a machine whether somebody sits at it, and stop friends there when its owner comes back.
        `read` returns {"user_idle_s": seconds, "slots_active": requests} or raises."""
        while True:
            if self.key_dir.is_dir() and machine not in self.closed:
                try:
                    said = await read(app)
                    idle = float(said["user_idle_s"])
                    if int(said.get("slots_active") or 0) > self.owner.get(machine, 0) + len(self.friends.get(machine) or {}):
                        idle = 0.0                # a program on the machine itself is using the model
                    now = time.monotonic()
                    self.touched[machine] = (now, now - idle)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass                          # no answer: it counts as in use soon
                if self.friends.get(machine) and self.in_use(app, machine):
                    await self.clear(machine)
            await asyncio.sleep(WATCH_EVERY_SEC)

    def _leave(self, request):
        for machine in request.pop("machines_entered", ()):
            if is_friend(request):
                self.friends.get(machine, {}).pop(asyncio.current_task(), None)
                if machine == "4090":
                    self._forget_4090_use(request.app)
            else:
                self.owner[machine] = max(0, self.owner.get(machine, 0) - 1)
                self.last_used[machine] = time.monotonic()

    @staticmethod
    def _forget_4090_use(app):
        """Else the gateway would send the owner's next request elsewhere because the 4090 looks busy."""
        app["alt_basalt_last_ts"] = 0.0
        node = ((app.get("monitor_cache") or {}).get("nodes") or {}).get("rtx4090") or {}
        if isinstance(node.get("live"), dict):
            node["live"]["active_slots"] = max(0, int(node["live"].get("active_slots") or 0) - 1)

    # --- what friends see -------------------------------------------------------------------------

    def hide_busy(self, request, cluster, profile_of):
        """For automatic routing: a friend sees only free machines, and the owner sees nothing of the friends."""
        for machine, node in NODES.items():
            rec = cluster.get(node)
            if not isinstance(rec, dict):
                continue
            if is_friend(request):
                if not self.open_to_friends(request.app, machine):
                    rec.update(available=False, state="offline")
                continue
            rec["slots_active"] = max(0, int(rec.get("slots_active") or 0) - len(self.friends.get(machine) or {}))
            if self.loaded_by_friend(machine, profile_of(rec.get("active_model"))):
                rec.update(active_model=None, loaded=False)      # like an empty machine: free to swap
        return cluster

    def owner_view(self, state, profile_of):
        """The monitor for the owner's solver, which avoids machines that are busy or hold an overnight model."""
        for machine, node in MONITOR_NODES.items():
            rec = state["nodes"].get(node)
            if not isinstance(rec, dict):
                continue
            running = len(self.friends.get(machine) or {})
            if running:
                rec["friend_requests"] = running
                if rec.get("slots_active"):
                    rec["slots_active"] = max(0, int(rec["slots_active"]) - running)
                if isinstance(rec.get("live"), dict):
                    rec["live"] = {**rec["live"], "active_slots": max(0, int(rec["live"].get("active_slots") or 0) - running)}
            model = rec.get("active_model") or rec.get("loaded_model") or rec.get("model")
            if self.loaded_by_friend(machine, profile_of(model)):
                rec.update(active_model=None, loaded_model=None, model=None, loaded=False, loaded_by_friend=model)
        return state

    def monitor_view(self, app, state):
        """The monitor without the owner's requests, leases and activity. The solver uses it to pick machines."""
        nodes = {}
        for machine, node in MONITOR_NODES.items():
            rec = state["nodes"].get(node)
            if isinstance(rec, dict):
                free = self.open_to_friends(app, machine)
                nodes[node] = rec if free else {"ok": False, "online": False, "available": False, "state": "offline"}
        return {"ts": state["ts"], "nodes": nodes, "leases": {}, "inflight": [], "recent": [],
                "gateway": {"tier_4090": state["gateway"].get("tier_4090")}}

    # --- around every request ---------------------------------------------------------------------

    @web.middleware
    async def middleware(self, request, handler):
        if is_friend(request) and request.path not in PATHS and not request.path.startswith("/v1/gvs5h/lease/"):
            return refuse("not available with this key", 403)
        try:
            return await handler(request)
        except asyncio.CancelledError:
            if not request.get("stopped_for_owner"):
                raise                             # the client left
            asyncio.current_task().uncancel()
            self._leave(request)                  # the engine is free, and the owner must not wait for a slow friend
            started = request.get("reply_started")
            if started is None:
                return refuse("stopped, because the owner needs this machine. Try again later")
            if started.content_type == "text/event-stream":
                try:
                    async with asyncio.timeout(GOODBYE_TIMEOUT_SEC):
                        await started.write(b'\n\ndata: {"error": {"message": "stopped, because the owner needs this machine",'
                                            b' "type": "owner_first", "code": 503}}\n\n')
                        await started.write_eof()
                except (TimeoutError, OSError):
                    if request.transport is not None:
                        request.transport.abort()
            elif request.transport is not None:
                request.transport.abort()
            return started
        finally:
            self._leave(request)

    @staticmethod
    async def note_reply_started(request, response):
        """For app.on_response_prepare: whether a stopped request can still get a normal error."""
        request["reply_started"] = response


def is_friend(request):
    return request is not None and hasattr(request, "get") and str(request.get("client") or "").startswith("friend-")
