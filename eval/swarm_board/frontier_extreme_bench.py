"""Suite 6: Frontier Extreme Benchmark (4 orthogonal tasks, 80 hidden edge-case assertions).

Designed to be materially harder than Suite 4 (hardcore_4task_bench.py) and
Suite 5 (overnight_ultrahard_bench.py) with ZERO unfair memorization tasks:
  1. ssa_opt_compiler (20 hidden tests) — CFG + Dominators/DF + SSA + SCCP/DCE/Phi-elim + IR VM
  2. ssi_mvcc_engine  (20 hidden tests) — Cahill SSI MVCC KV + range/index SIREAD + savepoints + CRC32 WAL
  3. cdcl_euf_smt     (20 hidden tests) — CDCL SAT (2WL/1-UIP) + incremental Congruence Closure + CDCL(T) EUF
  4. dist_ledger_100k (20 hidden tests) — 19-file ~100K-token distributed ledger w/ 8 interacting cross-file bugs

Workers ONLY see an immutable 2-case happy-path smoke script stored in a sibling directory;
external hidden assertions grade after solve_task completes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

os.environ["GVS5H_PRESETS_URL"] = "off"

SCRATCH_DIR = Path(__file__).resolve().parent
OUT_JSON = SCRATCH_DIR.parent / "results" / "swarm_board" / "frontier_extreme_results.json"

DEFAULT_PRESETS = (
    "swift-solo",
    "gvs5h-swift",
    "gvs5h-swift-swarm32k",
    "swift-2x128k-board",
    "gvs5h-qwen4-256k-board",
)


# ---------------------------------------------------------------------------
# Task 4: 19-file ~100K-token Distributed Event-Sourced Ledger Starter Repo
# ---------------------------------------------------------------------------

def _seed_dist_ledger_100k(workdir: str) -> list[str]:
    """Deterministically generate a 19-file (~390 KB / ~100K-token) distributed ledger repo
    with 8 interacting cross-file bugs and scattered invariant specs at 5%, 30%, 60%, and 95% depth.
    """
    root = Path(workdir)
    pkg = root / "dist_ledger"
    docs = root / "docs"
    pkg.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)

    (pkg / "__init__.py").write_text(textwrap.dedent("""\
        from .cluster import DistributedLedgerCluster
        from .compaction import CompactionManager
        from .currency import CurrencyError, quantize_amount, split_amount
        from .dlq import DeadLetterQueue
        from .event_store import EventStore
        from .fencing import FencingGuard, StaleFenceError
        from .hlc import ClockSkewError, HybridLogicalClock
        from .idempotency import IdempotencyConflictError, IdempotencyStore
        from .leases import LeaseExpiredError, LeaseHeldError, LeaseManager
        from .models import (
            AccountState,
            DeadLetterItem,
            Event,
            HLCTimestamp,
            Lease,
            OutboxMessage,
            Snapshot,
            TransferLeg,
        )
        from .outbox import OutboxRelay
        from .projection import AccountClosedError, LedgerProjection

        __all__ = [
            "AccountClosedError",
            "AccountState",
            "ClockSkewError",
            "CompactionManager",
            "CurrencyError",
            "DeadLetterItem",
            "DeadLetterQueue",
            "DistributedLedgerCluster",
            "Event",
            "EventStore",
            "FencingGuard",
            "HLCTimestamp",
            "HybridLogicalClock",
            "IdempotencyConflictError",
            "IdempotencyStore",
            "Lease",
            "LeaseExpiredError",
            "LeaseHeldError",
            "LeaseManager",
            "LedgerProjection",
            "OutboxMessage",
            "OutboxRelay",
            "Snapshot",
            "StaleFenceError",
            "TransferLeg",
            "quantize_amount",
            "split_amount",
        ]
    """), encoding="utf-8")

    (pkg / "models.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from dataclasses import dataclass, field
        from decimal import Decimal
        from typing import Any


        @dataclass(frozen=True)
        class HLCTimestamp:
            physical_ms: int
            logical: int
            node_id: str

            def sort_key(self) -> tuple[int, int, str]:
                return (self.physical_ms, self.logical, self.node_id)


        @dataclass(frozen=True)
        class TransferLeg:
            account_id: str
            currency: str
            amount: Decimal  # positive = credit, negative = debit


        @dataclass(frozen=True)
        class Event:
            seq: int
            event_id: str
            tenant_id: str
            aggregate_id: str
            agg_seq: int
            kind: str  # "TRANSFER" | "ACCOUNT_CLOSED"
            hlc: HLCTimestamp
            fence_token: int
            payload: dict[str, Any] = field(default_factory=dict)


        @dataclass
        class AccountState:
            account_id: str
            balances: dict[str, Decimal] = field(default_factory=dict)
            closed: bool = False


        @dataclass(frozen=True)
        class Snapshot:
            last_seq: int
            balances: dict[str, dict[str, Decimal]]
            tombstones: frozenset[str] = frozenset()


        @dataclass(frozen=True)
        class OutboxMessage:
            msg_id: str
            aggregate_id: str
            agg_seq: int
            enqueued_at_ms: int
            event: Event


        @dataclass
        class DeadLetterItem:
            item_id: str
            payload: dict[str, Any]
            attempts: int = 0
            next_retry_ms: int = 0
            status: str = "pending"  # "pending" | "delivered" | "poison"
            last_error: str | None = None


        @dataclass
        class Lease:
            resource_id: str
            owner: str
            fence_token: int
            acquired_at_ms: int
            expires_at_ms: int
    """), encoding="utf-8")

    # BUG 1 (hlc.py):
    # - Missing max_drift_ms skew rejection
    # - On receive when pt == remote.physical_ms > self.physical_ms, wrongly resets logical=0 (causality inversion!)
    # - compare_hlc ignores node_id tie-break!
    (pkg / "hlc.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from .models import HLCTimestamp


        class ClockSkewError(ValueError):
            \"\"\"Raised when a remote HLC timestamp exceeds allowed physical drift.\"\"\"


        def compare_hlc(a: HLCTimestamp, b: HLCTimestamp) -> int:
            ka = (a.physical_ms, a.logical)
            kb = (b.physical_ms, b.logical)
            if ka < kb:
                return -1
            if ka > kb:
                return 1
            return 0


        class HybridLogicalClock:
            def __init__(self, node_id: str, *, max_drift_ms: int = 60_000) -> None:
                self.node_id = node_id
                self.max_drift_ms = max_drift_ms
                self.physical_ms = 0
                self.logical = 0

            def current(self) -> HLCTimestamp:
                return HLCTimestamp(self.physical_ms, self.logical, self.node_id)

            def tick(self, now_ms: int) -> HLCTimestamp:
                if now_ms > self.physical_ms:
                    self.physical_ms = now_ms
                    self.logical = 0
                else:
                    self.logical += 1
                return self.current()

            def receive(self, remote: HLCTimestamp, now_ms: int) -> HLCTimestamp:
                pt = max(self.physical_ms, remote.physical_ms, now_ms)
                if pt == self.physical_ms and pt == remote.physical_ms:
                    self.logical = max(self.logical, remote.logical) + 1
                elif pt == self.physical_ms:
                    self.logical += 1
                else:
                    self.logical = 0
                self.physical_ms = pt
                return self.current()
    """), encoding="utf-8")

    # BUG 2 (fencing.py):
    # - Accepts stale tokens (token < highest) unconditionally instead of raising StaleFenceError!
    # - Note: token == highest MUST still be allowed (same active leader performing multiple writes),
    #   and token <= 0 must be rejected.
    (pkg / "fencing.py").write_text(textwrap.dedent("""\
        from __future__ import annotations


        class StaleFenceError(RuntimeError):
            \"\"\"Raised when a write carries a fencing token older than the resource high-water mark.\"\"\"


        class FencingGuard:
            def __init__(self) -> None:
                self._highest: dict[str, int] = {}

            def highest_token(self, resource_id: str) -> int:
                return self._highest.get(resource_id, 0)

            def validate_write(self, resource_id: str, fence_token: int) -> None:
                if fence_token <= 0:
                    raise StaleFenceError(f"Invalid non-positive fence token: {fence_token}")
                # BUG: blindly overwrites high-water mark without rejecting stale tokens < cur
                self._highest[resource_id] = fence_token
    """), encoding="utf-8")

    # BUG 3 (idempotency.py):
    # - Scoped only by `key` (cross-tenant collision!)
    # - `complete` fails to persist result for replay (or `begin` treats committed keys as new),
    #   and `abort` fails to clear failed reservations!
    (pkg / "idempotency.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        import hashlib
        import json
        from typing import Any


        class IdempotencyConflictError(ValueError):
            \"\"\"Raised when an idempotency key is reused with a different payload.\"\"\"


        class IdempotencyStore:
            def __init__(self) -> None:
                # status: "in_progress" | "committed"
                self._records: dict[str, tuple[str, str, Any]] = {}

            @staticmethod
            def fingerprint(payload: dict[str, Any]) -> str:
                raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
                return hashlib.sha256(raw).hexdigest()

            def begin(self, tenant_id: str, key: str, payload: dict[str, Any]) -> tuple[str, Any]:
                \"\"\"Return ("new", None) if newly reserved, or ("replay", cached_result) if already committed.
                Raises IdempotencyConflictError if same (tenant_id, key) is reused with a different payload
                or is currently in_progress with a conflicting request.
                \"\"\"
                fp = self.fingerprint(payload)
                rec = self._records.get(key)
                if rec is not None:
                    saved_fp, status, result = rec
                    if saved_fp != fp:
                        raise IdempotencyConflictError(f"Key {key!r} reused with different payload")
                    if status == "in_progress":
                        raise IdempotencyConflictError(f"Key {key!r} is still in progress")
                    # BUG: returns ("new", None) instead of ("replay", result) on committed replay!
                    return ("new", None)
                self._records[key] = (fp, "in_progress", None)
                return ("new", None)

            def complete(self, tenant_id: str, key: str, payload: dict[str, Any], result: Any) -> None:
                fp = self.fingerprint(payload)
                self._records[key] = (fp, "committed", result)

            def abort(self, tenant_id: str, key: str) -> None:
                # BUG: leaves stale "in_progress" reservation behind instead of clearing it!
                _ = (tenant_id, key)
    """), encoding="utf-8")

    # BUG 4 (compaction.py):
    # - Snapshot drops tombstones (closed accounts resurrect after compaction!)
    # - Replay filter uses `ev.seq >= snapshot.last_seq` (off-by-one double-applies boundary event!)
    (pkg / "compaction.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from decimal import Decimal
        from .models import Event, Snapshot
        from .projection import LedgerProjection


        class CompactionManager:
            def create_snapshot(self, projection: LedgerProjection, up_to_seq: int) -> Snapshot:
                balances: dict[str, dict[str, Decimal]] = {}
                for acct_id, state in projection.accounts.items():
                    balances[acct_id] = dict(state.balances)
                # BUG: omits tombstones (closed account IDs)!
                return Snapshot(last_seq=up_to_seq, balances=balances, tombstones=frozenset())

            def compact_events(self, events: list[Event], snapshot: Snapshot) -> list[Event]:
                return [ev for ev in events if ev.seq > snapshot.last_seq]

            def rebuild_projection(self, snapshot: Snapshot | None, events: list[Event]) -> LedgerProjection:
                proj = LedgerProjection()
                min_seq = 0
                if snapshot is not None:
                    proj.load_snapshot(snapshot)
                    min_seq = snapshot.last_seq
                ordered = sorted(events, key=lambda e: e.seq)
                for ev in ordered:
                    # BUG: off-by-one `>=` double-applies event at snapshot.last_seq if still present in log!
                    if snapshot is not None and ev.seq < min_seq:
                        continue
                    proj.apply_event(ev)
                return proj
    """), encoding="utf-8")

    # BUG 5 (outbox.py):
    # - Delivers out-of-order aggregate messages immediately instead of buffering until missing agg_seq arrives
    # - Does NOT deduplicate redelivered (aggregate_id, agg_seq) messages!
    (pkg / "outbox.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from typing import Callable
        from .models import Event, OutboxMessage


        class OutboxRelay:
            def __init__(self, consumer: Callable[[Event], None]) -> None:
                self._consumer = consumer
                self._last_applied: dict[str, int] = {}
                self._holdback: dict[str, dict[int, OutboxMessage]] = {}
                self.applied_log: list[tuple[str, int, str]] = []
                self.duplicates_dropped: int = 0

            def last_applied_seq(self, aggregate_id: str) -> int:
                return self._last_applied.get(aggregate_id, 0)

            def pending_count(self, aggregate_id: str | None = None) -> int:
                if aggregate_id is not None:
                    return len(self._holdback.get(aggregate_id, {}))
                return sum(len(v) for v in self._holdback.values())

            def deliver_batch(self, messages: list[OutboxMessage]) -> int:
                \"\"\"Deliver a batch of at-least-once outbox messages with strict per-aggregate FIFO
                ordering and deduplication. Returns count of newly applied events.
                \"\"\"
                applied = 0
                # BUG: applies in raw arrival order with no per-aggregate sequence check or dedup!
                for msg in messages:
                    self._consumer(msg.event)
                    self._last_applied[msg.aggregate_id] = msg.agg_seq
                    self.applied_log.append((msg.aggregate_id, msg.agg_seq, msg.event.event_id))
                    applied += 1
                return applied
    """), encoding="utf-8")

    # BUG 6 (dlq.py):
    # - Unbounded `base_backoff_ms * (2 ** attempts)` without clamping/capping
    # - Never quarantines items reaching `max_attempts` into `self.poison`
    # - Re-inserts failed items at front of queue (`insert(0, item)`), starving healthy items behind!
    (pkg / "dlq.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from typing import Any, Callable
        from .models import DeadLetterItem


        class DeadLetterQueue:
            def __init__(
                self,
                *,
                base_backoff_ms: int = 100,
                max_backoff_ms: int = 60_000,
                max_attempts: int = 5,
            ) -> None:
                self.base_backoff_ms = base_backoff_ms
                self.max_backoff_ms = max_backoff_ms
                self.max_attempts = max_attempts
                self.queue: list[DeadLetterItem] = []
                self.poison: list[DeadLetterItem] = []
                self.delivered: list[DeadLetterItem] = []

            def compute_backoff_ms(self, attempts: int) -> int:
                # BUG: no exponent clamp or max_backoff_ms cap!
                return self.base_backoff_ms * (2 ** attempts)

            def enqueue(self, item_id: str, payload: dict[str, Any], now_ms: int = 0) -> DeadLetterItem:
                item = DeadLetterItem(item_id=item_id, payload=dict(payload), attempts=0, next_retry_ms=now_ms)
                self.queue.append(item)
                return item

            def process_due(
                self,
                now_ms: int,
                handler: Callable[[DeadLetterItem], bool],
                *,
                max_items: int = 10,
            ) -> dict[str, int]:
                processed = 0
                succeeded = 0
                failed = 0
                quarantined = 0
                idx = 0
                while processed < max_items and idx < len(self.queue):
                    item = self.queue[idx]
                    if item.next_retry_ms > now_ms:
                        idx += 1
                        continue
                    self.queue.pop(idx)
                    processed += 1
                    item.attempts += 1
                    ok = False
                    try:
                        ok = bool(handler(item))
                    except Exception as exc:
                        item.last_error = str(exc)
                        ok = False
                    if ok:
                        item.status = "delivered"
                        self.delivered.append(item)
                        succeeded += 1
                    else:
                        failed += 1
                        # BUG: never moves to poison at max_attempts, and inserts at front causing starvation!
                        item.next_retry_ms = now_ms
                        self.queue.insert(0, item)
                return {
                    "processed": processed,
                    "succeeded": succeeded,
                    "failed": failed,
                    "quarantined": quarantined,
                }
    """), encoding="utf-8")

    # BUG 7 (currency.py):
    # - split_amount rounds each recipient independently with ROUND_HALF_EVEN without distributing
    #   exact minor-unit remainder via Largest Remainder Method (violating conservation of value!)
    (pkg / "currency.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN


        class CurrencyError(ValueError):
            \"\"\"Raised on unsupported currency or invalid split weights/amount.\"\"\"


        CURRENCY_EXPONENTS: dict[str, int] = {
            "USD": 2,
            "EUR": 2,
            "GBP": 2,
            "JPY": 0,
            "KRW": 0,
            "BHD": 3,
            "KWD": 3,
        }


        def minor_unit(currency: str) -> Decimal:
            ccy = currency.upper()
            if ccy not in CURRENCY_EXPONENTS:
                raise CurrencyError(f"Unsupported currency: {currency}")
            exp = CURRENCY_EXPONENTS[ccy]
            return Decimal("1") if exp == 0 else Decimal("0." + "0" * (exp - 1) + "1")


        def quantize_amount(amount: Decimal | str | int, currency: str) -> Decimal:
            q = minor_unit(currency)
            d = amount if isinstance(amount, Decimal) else Decimal(str(amount))
            return d.quantize(q, rounding=ROUND_HALF_EVEN)


        def split_amount(
            total: Decimal | str | int,
            weights: list[tuple[str, Decimal | int | str]],
            currency: str,
        ) -> dict[str, Decimal]:
            \"\"\"Split `total` across `(recipient_id, weight)` pairs preserving exact conservation of value.\"\"\"
            if not weights:
                raise CurrencyError("weights must not be empty")
            total_q = quantize_amount(total, currency)
            if total_q < Decimal("0"):
                raise CurrencyError("total must be non-negative")
            norm_weights: list[tuple[str, Decimal]] = []
            seen: set[str] = set()
            for rid, w in weights:
                if rid in seen:
                    raise CurrencyError(f"Duplicate recipient: {rid}")
                seen.add(rid)
                wd = w if isinstance(w, Decimal) else Decimal(str(w))
                if wd <= Decimal("0"):
                    raise CurrencyError(f"Weight must be positive for {rid}")
                norm_weights.append((rid, wd))
            sum_w = sum((w for _, w in norm_weights), Decimal("0"))
            # BUG: independent rounding causes conservation-of-value drift!
            result: dict[str, Decimal] = {}
            for rid, wd in norm_weights:
                share = (total_q * wd) / sum_w
                result[rid] = quantize_amount(share, currency)
            return result
    """), encoding="utf-8")

    # BUG 8 (leases.py):
    # - `acquire` fails to increment fence_token monotonically when taking over an expired lease
    # - `renew` fails to check `now_ms < current.expires_at_ms` and `current.fence_token == fence_token`,
    #   allowing an expired/paused worker to renew and steal back the lease (split-brain!)
    (pkg / "leases.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from .models import Lease


        class LeaseHeldError(RuntimeError):
            \"\"\"Raised when a resource lease is currently held by another active owner.\"\"\"


        class LeaseExpiredError(RuntimeError):
            \"\"\"Raised when renewing or releasing an expired, missing, or superseded lease.\"\"\"


        class LeaseManager:
            def __init__(self) -> None:
                self._leases: dict[str, Lease] = {}
                self._next_token: int = 0

            def get_lease(self, resource_id: str) -> Lease | None:
                return self._leases.get(resource_id)

            def acquire(self, resource_id: str, owner: str, now_ms: int, ttl_ms: int) -> Lease:
                if ttl_ms <= 0:
                    raise ValueError("ttl_ms must be positive")
                cur = self._leases.get(resource_id)
                if cur is not None and now_ms < cur.expires_at_ms and cur.owner != owner:
                    raise LeaseHeldError(f"Resource {resource_id} held by {cur.owner} until {cur.expires_at_ms}")
                # BUG: reuses previous token instead of always allocating a strictly higher fence_token!
                token = cur.fence_token if cur is not None else 1
                self._next_token = max(self._next_token, token)
                lease = Lease(
                    resource_id=resource_id,
                    owner=owner,
                    fence_token=token,
                    acquired_at_ms=now_ms,
                    expires_at_ms=now_ms + ttl_ms,
                )
                self._leases[resource_id] = lease
                return lease

            def renew(self, resource_id: str, owner: str, fence_token: int, now_ms: int, ttl_ms: int) -> Lease:
                if ttl_ms <= 0:
                    raise ValueError("ttl_ms must be positive")
                cur = self._leases.get(resource_id)
                if cur is None:
                    raise LeaseExpiredError(f"No lease for {resource_id}")
                # BUG: does not verify expiry, owner match, or fence_token match!
                cur.owner = owner
                cur.expires_at_ms = now_ms + ttl_ms
                return cur

            def release(self, resource_id: str, owner: str, fence_token: int) -> None:
                cur = self._leases.get(resource_id)
                if cur is None or cur.owner != owner or cur.fence_token != fence_token:
                    raise LeaseExpiredError(f"Cannot release lease for {resource_id}")
                del self._leases[resource_id]
    """), encoding="utf-8")

    # Supporting clean modules (9 files) that integrate the 8 subsystems tightly:
    (pkg / "event_store.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from typing import Any
        from .fencing import FencingGuard
        from .hlc import HybridLogicalClock
        from .models import Event, HLCTimestamp


        class EventStore:
            def __init__(self, node_id: str = "primary") -> None:
                self.clock = HybridLogicalClock(node_id)
                self.fencing = FencingGuard()
                self.events: list[Event] = []
                self._seq = 0
                self._agg_seq: dict[str, int] = {}

            def append(
                self,
                *,
                resource_id: str,
                fence_token: int,
                tenant_id: str,
                aggregate_id: str,
                kind: str,
                payload: dict[str, Any],
                now_ms: int,
                remote_hlc: HLCTimestamp | None = None,
            ) -> Event:
                self.fencing.validate_write(resource_id, fence_token)
                hlc = self.clock.receive(remote_hlc, now_ms) if remote_hlc is not None else self.clock.tick(now_ms)
                self._seq += 1
                aseq = self._agg_seq.get(aggregate_id, 0) + 1
                self._agg_seq[aggregate_id] = aseq
                ev = Event(
                    seq=self._seq,
                    event_id=f"EV-{self._seq:06d}",
                    tenant_id=tenant_id,
                    aggregate_id=aggregate_id,
                    agg_seq=aseq,
                    kind=kind,
                    hlc=hlc,
                    fence_token=fence_token,
                    payload=dict(payload),
                )
                self.events.append(ev)
                return ev
    """), encoding="utf-8")

    (pkg / "projection.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from decimal import Decimal
        from .currency import quantize_amount
        from .models import AccountState, Event, Snapshot


        class AccountClosedError(RuntimeError):
            \"\"\"Raised when attempting to post to a closed/tombstoned account.\"\"\"


        class LedgerProjection:
            def __init__(self) -> None:
                self.accounts: dict[str, AccountState] = {}
                self.last_seq: int = 0
                self.applied_event_ids: list[str] = []

            def _ensure(self, account_id: str) -> AccountState:
                st = self.accounts.get(account_id)
                if st is None:
                    st = AccountState(account_id=account_id)
                    self.accounts[account_id] = st
                return st

            def load_snapshot(self, snapshot: Snapshot) -> None:
                self.accounts.clear()
                for acct_id, bals in snapshot.balances.items():
                    self.accounts[acct_id] = AccountState(
                        account_id=acct_id,
                        balances=dict(bals),
                        closed=(acct_id in snapshot.tombstones),
                    )
                for closed_id in snapshot.tombstones:
                    st = self._ensure(closed_id)
                    st.closed = True
                self.last_seq = snapshot.last_seq

            def is_closed(self, account_id: str) -> bool:
                st = self.accounts.get(account_id)
                return bool(st.closed) if st is not None else False

            def balance(self, account_id: str, currency: str) -> Decimal:
                ccy = currency.upper()
                st = self.accounts.get(account_id)
                if st is None:
                    return quantize_amount(Decimal("0"), ccy)
                return quantize_amount(st.balances.get(ccy, Decimal("0")), ccy)

            def apply_event(self, ev: Event) -> None:
                if ev.kind == "ACCOUNT_CLOSED":
                    acct_id = ev.payload["account_id"]
                    st = self._ensure(acct_id)
                    st.closed = True
                elif ev.kind == "TRANSFER":
                    legs = ev.payload["legs"]
                    for leg in legs:
                        acct_id = leg["account_id"]
                        if self.is_closed(acct_id):
                            raise AccountClosedError(f"Account {acct_id} is closed")
                    for leg in legs:
                        acct_id = leg["account_id"]
                        ccy = leg["currency"].upper()
                        amt = quantize_amount(leg["amount"], ccy)
                        st = self._ensure(acct_id)
                        st.balances[ccy] = quantize_amount(st.balances.get(ccy, Decimal("0")) + amt, ccy)
                else:
                    raise ValueError(f"Unknown event kind: {ev.kind}")
                self.last_seq = max(self.last_seq, ev.seq)
                self.applied_event_ids.append(ev.event_id)
    """), encoding="utf-8")

    (pkg / "workflow.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from decimal import Decimal
        from typing import Any
        from .currency import quantize_amount, split_amount
        from .event_store import EventStore
        from .idempotency import IdempotencyStore
        from .models import Event, OutboxMessage
        from .projection import AccountClosedError, LedgerProjection


        class WorkflowOrchestrator:
            def __init__(
                self,
                store: EventStore,
                projection: LedgerProjection,
                idempotency: IdempotencyStore,
            ) -> None:
                self.store = store
                self.projection = projection
                self.idempotency = idempotency
                self.outbox_buffer: list[OutboxMessage] = []
                self._msg_seq = 0

            def _emit_outbox(self, ev: Event, now_ms: int) -> OutboxMessage:
                self._msg_seq += 1
                msg = OutboxMessage(
                    msg_id=f"MSG-{self._msg_seq:06d}",
                    aggregate_id=ev.aggregate_id,
                    agg_seq=ev.agg_seq,
                    enqueued_at_ms=now_ms,
                    event=ev,
                )
                self.outbox_buffer.append(msg)
                return msg

            def execute_transfer(
                self,
                *,
                tenant_id: str,
                idempotency_key: str,
                resource_id: str,
                fence_token: int,
                from_account: str,
                to_account: str,
                amount: Decimal | str | int,
                currency: str,
                now_ms: int,
                aggregate_id: str | None = None,
            ) -> Event:
                ccy = currency.upper()
                amt = quantize_amount(amount, ccy)
                payload = {
                    "op": "transfer",
                    "from": from_account,
                    "to": to_account,
                    "amount": str(amt),
                    "currency": ccy,
                }
                status, cached = self.idempotency.begin(tenant_id, idempotency_key, payload)
                if status == "replay":
                    return cached
                try:
                    if amt <= Decimal("0"):
                        raise ValueError("Transfer amount must be positive")
                    if self.projection.is_closed(from_account):
                        raise AccountClosedError(f"Account {from_account} is closed")
                    if self.projection.is_closed(to_account):
                        raise AccountClosedError(f"Account {to_account} is closed")
                    legs = [
                        {"account_id": from_account, "currency": ccy, "amount": str(-amt)},
                        {"account_id": to_account, "currency": ccy, "amount": str(amt)},
                    ]
                    ev = self.store.append(
                        resource_id=resource_id,
                        fence_token=fence_token,
                        tenant_id=tenant_id,
                        aggregate_id=aggregate_id or from_account,
                        kind="TRANSFER",
                        payload={"legs": legs},
                        now_ms=now_ms,
                    )
                    self.projection.apply_event(ev)
                    self._emit_outbox(ev, now_ms)
                    self.idempotency.complete(tenant_id, idempotency_key, payload, ev)
                    return ev
                except Exception:
                    self.idempotency.abort(tenant_id, idempotency_key)
                    raise

            def execute_split_transfer(
                self,
                *,
                tenant_id: str,
                idempotency_key: str,
                resource_id: str,
                fence_token: int,
                from_account: str,
                recipients: list[tuple[str, Decimal | int | str]],
                total_amount: Decimal | str | int,
                currency: str,
                now_ms: int,
                aggregate_id: str | None = None,
            ) -> Event:
                ccy = currency.upper()
                tot = quantize_amount(total_amount, ccy)
                payload = {
                    "op": "split_transfer",
                    "from": from_account,
                    "recipients": [(r, str(w)) for r, w in recipients],
                    "total": str(tot),
                    "currency": ccy,
                }
                status, cached = self.idempotency.begin(tenant_id, idempotency_key, payload)
                if status == "replay":
                    return cached
                try:
                    if tot <= Decimal("0"):
                        raise ValueError("Split total must be positive")
                    allocs = split_amount(tot, recipients, ccy)
                    if self.projection.is_closed(from_account):
                        raise AccountClosedError(f"Account {from_account} is closed")
                    for rid in allocs:
                        if self.projection.is_closed(rid):
                            raise AccountClosedError(f"Account {rid} is closed")
                    legs: list[dict[str, Any]] = [
                        {"account_id": from_account, "currency": ccy, "amount": str(-tot)}
                    ]
                    for rid, share in allocs.items():
                        legs.append({"account_id": rid, "currency": ccy, "amount": str(share)})
                    ev = self.store.append(
                        resource_id=resource_id,
                        fence_token=fence_token,
                        tenant_id=tenant_id,
                        aggregate_id=aggregate_id or from_account,
                        kind="TRANSFER",
                        payload={"legs": legs},
                        now_ms=now_ms,
                    )
                    self.projection.apply_event(ev)
                    self._emit_outbox(ev, now_ms)
                    self.idempotency.complete(tenant_id, idempotency_key, payload, ev)
                    return ev
                except Exception:
                    self.idempotency.abort(tenant_id, idempotency_key)
                    raise

            def close_account(
                self,
                *,
                tenant_id: str,
                resource_id: str,
                fence_token: int,
                account_id: str,
                now_ms: int,
            ) -> Event:
                ev = self.store.append(
                    resource_id=resource_id,
                    fence_token=fence_token,
                    tenant_id=tenant_id,
                    aggregate_id=account_id,
                    kind="ACCOUNT_CLOSED",
                    payload={"account_id": account_id},
                    now_ms=now_ms,
                )
                self.projection.apply_event(ev)
                self._emit_outbox(ev, now_ms)
                return ev
    """), encoding="utf-8")

    (pkg / "replication.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from functools import cmp_to_key
        from .hlc import compare_hlc
        from .models import Event


        def merge_partition_logs(log_a: list[Event], log_b: list[Event]) -> list[Event]:
            \"\"\"Deterministically merge two partitioned event logs by causal HLC order, deduplicating by event_id.\"\"\"
            by_id: dict[str, Event] = {}
            for ev in log_a:
                by_id[ev.event_id] = ev
            for ev in log_b:
                by_id[ev.event_id] = ev

            def _cmp(e1: Event, e2: Event) -> int:
                c = compare_hlc(e1.hlc, e2.hlc)
                if c != 0:
                    return c
                if e1.event_id < e2.event_id:
                    return -1
                if e1.event_id > e2.event_id:
                    return 1
                return 0

            return sorted(by_id.values(), key=cmp_to_key(_cmp))
    """), encoding="utf-8")

    (pkg / "audit.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from collections import defaultdict
        from decimal import Decimal
        from .projection import LedgerProjection


        def verify_zero_sum(projection: LedgerProjection) -> dict[str, Decimal]:
            \"\"\"Return net sum per currency across all accounts; valid ledger MUST be 0 per currency.\"\"\"
            totals: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
            for state in projection.accounts.values():
                for ccy, bal in state.balances.items():
                    totals[ccy] += bal
            return dict(totals)
    """), encoding="utf-8")

    (pkg / "metrics.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from dataclasses import dataclass, field


        @dataclass
        class ClusterMetrics:
            counters: dict[str, int] = field(default_factory=dict)

            def inc(self, name: str, delta: int = 1) -> int:
                self.counters[name] = self.counters.get(name, 0) + delta
                return self.counters[name]

            def get(self, name: str) -> int:
                return self.counters.get(name, 0)
    """), encoding="utf-8")

    (pkg / "cluster.py").write_text(textwrap.dedent("""\
        from __future__ import annotations

        from decimal import Decimal
        from .audit import verify_zero_sum
        from .compaction import CompactionManager
        from .dlq import DeadLetterQueue
        from .event_store import EventStore
        from .idempotency import IdempotencyStore
        from .leases import LeaseManager
        from .metrics import ClusterMetrics
        from .models import Event, Lease, Snapshot
        from .outbox import OutboxRelay
        from .projection import LedgerProjection
        from .workflow import WorkflowOrchestrator


        class DistributedLedgerCluster:
            def __init__(self, node_id: str = "node-a") -> None:
                self.store = EventStore(node_id=node_id)
                self.projection = LedgerProjection()
                self.replica_projection = LedgerProjection()
                self.idempotency = IdempotencyStore()
                self.leases = LeaseManager()
                self.compaction = CompactionManager()
                self.outbox = OutboxRelay(self.replica_projection.apply_event)
                self.dlq = DeadLetterQueue()
                self.metrics = ClusterMetrics()
                self.workflow = WorkflowOrchestrator(self.store, self.projection, self.idempotency)
                self.latest_snapshot: Snapshot | None = None

            def acquire_lease(self, resource_id: str, owner: str, now_ms: int, ttl_ms: int) -> Lease:
                self.metrics.inc("lease_acquire")
                return self.leases.acquire(resource_id, owner, now_ms, ttl_ms)

            def renew_lease(self, resource_id: str, owner: str, fence_token: int, now_ms: int, ttl_ms: int) -> Lease:
                self.metrics.inc("lease_renew")
                return self.leases.renew(resource_id, owner, fence_token, now_ms, ttl_ms)

            def transfer(
                self,
                *,
                tenant_id: str,
                idempotency_key: str,
                resource_id: str,
                fence_token: int,
                from_account: str,
                to_account: str,
                amount: Decimal | str | int,
                currency: str,
                now_ms: int,
            ) -> Event:
                ev = self.workflow.execute_transfer(
                    tenant_id=tenant_id,
                    idempotency_key=idempotency_key,
                    resource_id=resource_id,
                    fence_token=fence_token,
                    from_account=from_account,
                    to_account=to_account,
                    amount=amount,
                    currency=currency,
                    now_ms=now_ms,
                )
                self.metrics.inc("transfers")
                return ev

            def split_transfer(
                self,
                *,
                tenant_id: str,
                idempotency_key: str,
                resource_id: str,
                fence_token: int,
                from_account: str,
                recipients: list[tuple[str, Decimal | int | str]],
                total_amount: Decimal | str | int,
                currency: str,
                now_ms: int,
            ) -> Event:
                ev = self.workflow.execute_split_transfer(
                    tenant_id=tenant_id,
                    idempotency_key=idempotency_key,
                    resource_id=resource_id,
                    fence_token=fence_token,
                    from_account=from_account,
                    recipients=recipients,
                    total_amount=total_amount,
                    currency=currency,
                    now_ms=now_ms,
                )
                self.metrics.inc("split_transfers")
                return ev

            def close_account(
                self, *, tenant_id: str, resource_id: str, fence_token: int, account_id: str, now_ms: int
            ) -> Event:
                return self.workflow.close_account(
                    tenant_id=tenant_id,
                    resource_id=resource_id,
                    fence_token=fence_token,
                    account_id=account_id,
                    now_ms=now_ms,
                )

            def snapshot_and_compact(self, up_to_seq: int | None = None) -> Snapshot:
                seq = up_to_seq if up_to_seq is not None else self.projection.last_seq
                snap = self.compaction.create_snapshot(self.projection, seq)
                self.latest_snapshot = snap
                self.store.events = self.compaction.compact_events(self.store.events, snap)
                return snap

            def rebuild_from_snapshot(self) -> LedgerProjection:
                self.projection = self.compaction.rebuild_projection(self.latest_snapshot, self.store.events)
                self.workflow.projection = self.projection
                return self.projection

            def balance(self, account_id: str, currency: str) -> Decimal:
                return self.projection.balance(account_id, currency)

            def audit_zero_sum(self) -> dict[str, Decimal]:
                return verify_zero_sum(self.projection)
    """), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Scattered Normative Architecture & Operations Specs (~365 KB total across 2 docs)
    # Invariant Group A (Bugs 1 & 2) at ~5% depth of total docs
    # Invariant Group B (Bugs 3 & 4) at ~30% depth of total docs
    # Invariant Group C (Bugs 5 & 6) at ~60% depth of total docs
    # Invariant Group D (Bugs 7 & 8) at ~95% depth of total docs
    # -----------------------------------------------------------------------
    inv_a = textwrap.dedent("""\

        ## NORMATIVE INVARIANT GROUP A: Hybrid Logical Clocks & Fencing Guards (MANDATORY)

        ### Invariant A1 — HLC Causality, Clock Skew Rejection, and Deterministic Tie-Breaking (`dist_ledger/hlc.py`)
        1. `compare_hlc(a, b)` MUST define a strict total order by `(physical_ms, logical, node_id)`.
           Ignoring `node_id` causes non-deterministic partition merge order when two nodes emit concurrent
           events at the same `(physical_ms, logical)`.
        2. `HybridLogicalClock.receive(remote, now_ms)` MUST reject excessive forward clock skew:
           if `remote.physical_ms - now_ms > self.max_drift_ms`, raise `ClockSkewError` WITHOUT mutating local clock state.
        3. Exact Kulkarni et al. HLC receive update rule:
           - `pt = max(self.physical_ms, remote.physical_ms, now_ms)`
           - If `pt == self.physical_ms and pt == remote.physical_ms`: `self.logical = max(self.logical, remote.logical) + 1`
           - Else if `pt == self.physical_ms`: `self.logical = self.logical + 1`
           - Else if `pt == remote.physical_ms`: `self.logical = remote.logical + 1`  (CRITICAL: NEVER reset to 0, or causality inverts!)
           - Else (`pt == now_ms` strictly greater than both): `self.logical = 0`
           - `self.physical_ms = pt`
           Guarantee: returned timestamp is ALWAYS strictly greater than both previous local HLC and `remote`!

        ### Invariant A2 — Monotonic Fencing Token High-Water Mark (`dist_ledger/fencing.py`)
        1. `FencingGuard.validate_write(resource_id, fence_token)` maintains the highest accepted token per `resource_id`.
        2. If `fence_token <= 0` OR `fence_token < self._highest.get(resource_id, 0)`, raise `StaleFenceError`.
        3. If `fence_token == self._highest.get(resource_id, 0)`, the write MUST BE ALLOWED (an active lease holder
           performs multiple sequential writes under its current lease token — do NOT reject `==`!).
        4. If `fence_token > self._highest.get(resource_id, 0)`, update `self._highest[resource_id] = fence_token` and allow.

    """)

    inv_b = textwrap.dedent("""\

        ## NORMATIVE INVARIANT GROUP B: Tenant Idempotency & Tombstone-Safe Compaction (MANDATORY)

        ### Invariant B1 — Tenant-Scoped Two-Phase Idempotency (`dist_ledger/idempotency.py`)
        1. All idempotency records MUST be keyed by `(tenant_id, key)` — NEVER by `key` alone! Two tenants using
           the same `idempotency_key` with different payloads MUST succeed independently without colliding.
        2. `begin(tenant_id, key, payload)`:
           - Compute `fp = self.fingerprint(payload)`.
           - If `(tenant_id, key)` is absent: store `(fp, "in_progress", None)` and return `("new", None)`.
           - If present with `saved_fp != fp`: raise `IdempotencyConflictError`.
           - If present with `status == "in_progress"`: raise `IdempotencyConflictError`.
           - If present with `status == "committed"` and `saved_fp == fp`: return `("replay", saved_result)` so
             retries after commit NEVER double-charge or append duplicate events!
        3. `complete(tenant_id, key, payload, result)` stores `(fp, "committed", result)` under `(tenant_id, key)`.
        4. `abort(tenant_id, key)` MUST delete an `"in_progress"` reservation for `(tenant_id, key)` (never delete an
           already `"committed"` record!) so a failed attempt (e.g. `StaleFenceError`, validation error) cleanly allows a retry.

        ### Invariant B2 — Snapshot Tombstone Preservation & Strict `>` Replay Boundary (`dist_ledger/compaction.py`)
        1. `create_snapshot(projection, up_to_seq)` MUST capture `tombstones = frozenset(aid for aid, st in projection.accounts.items() if st.closed)`
           in addition to `balances`. Dropping tombstones resurrects closed accounts after log compaction!
        2. `compact_events(events, snapshot)` retains strictly `ev.seq > snapshot.last_seq`.
        3. `rebuild_projection(snapshot, events)` MUST load `snapshot` (restoring both balances and tombstones) and
           replay ONLY events with `ev.seq > snapshot.last_seq` (STRICTLY GREATER `>`, NEVER `>=`!) sorted by `ev.seq`.
           If the log still contains the boundary event `ev.seq == snapshot.last_seq`, it MUST be skipped to prevent double-applying!

    """)

    inv_c = textwrap.dedent("""\

        ## NORMATIVE INVARIANT GROUP C: Per-Aggregate FIFO Outbox & Starvation-Free DLQ (MANDATORY)

        ### Invariant C1 — Outbox At-Least-Once Deduplication & Per-Aggregate FIFO Holdback (`dist_ledger/outbox.py`)
        1. `OutboxRelay.deliver_batch(messages)` MUST enforce strict per-aggregate FIFO ordering by `msg.agg_seq`:
           - Track `expected = self._last_applied.get(agg_id, 0) + 1`.
           - If `msg.agg_seq < expected`: duplicate redelivery -> increment `self.duplicates_dropped` and IGNORE (never re-apply!).
           - If `msg.agg_seq > expected`: out-of-order future message -> buffer in `self._holdback[agg_id][msg.agg_seq] = msg`
             (if already buffered, count as duplicate drop) and do NOT block other aggregates!
           - If `msg.agg_seq == expected`: apply `msg.event` via `self._consumer(msg.event)`, advance `self._last_applied[agg_id]`,
             append `(agg_id, msg.agg_seq, msg.event.event_id)` to `self.applied_log`, increment applied count, AND
             immediately drain any contiguous buffered messages (`expected + 1, expected + 2, ...`) from `self._holdback[agg_id]`!
        2. Return the exact number of newly applied events in this batch.

        ### Invariant C2 — Clamped Exponential Backoff & Poison Quarantine (`dist_ledger/dlq.py`)
        1. `compute_backoff_ms(attempts)` MUST clamp the exponent so large attempt counts never overflow or produce absurd timestamps:
           `delay = min(self.max_backoff_ms, self.base_backoff_ms * (2 ** min(max(attempts, 0), 30)))`
           (e.g., for `attempts >= 1` after failure, or `attempts = 0..100`, strictly `<= self.max_backoff_ms`).
        2. In `process_due(now_ms, handler, max_items=10)`:
           - Scan items currently due (`item.next_retry_ms <= now_ms`) in FIFO order without letting a failing item starve later items.
           - On failure (`handler` returns False or raises):
             - If `item.attempts >= self.max_attempts`: set `item.status = "poison"`, append to `self.poison`, increment `quarantined`, and do NOT re-enqueue!
             - Else: set `item.next_retry_ms = now_ms + self.compute_backoff_ms(item.attempts)` and append `item` to the BACK of `self.queue` (NEVER front!).
           - Take care not to process the same re-enqueued item twice in a single `process_due` call if `compute_backoff_ms == 0`.

    """)

    inv_d = textwrap.dedent("""\

        ## NORMATIVE INVARIANT GROUP D: Exact Multi-Currency Split & Split-Brain-Proof Leases (MANDATORY)

        ### Invariant D1 — Largest Remainder Method (Hamilton's Method) Split Conservation (`dist_ledger/currency.py`)
        1. `split_amount(total, weights, currency)` MUST satisfy exact conservation of value:
           `sum(result.values()) == quantize_amount(total, currency)` ALWAYS (zero penny/unit drift!).
        2. Exact deterministic Largest Remainder algorithm:
           - Let `q = minor_unit(currency)` (e.g., `Decimal("0.01")` for USD, `Decimal("1")` for JPY, `Decimal("0.001")` for KWD) and `total_q = quantize_amount(total, currency)`.
           - For each `(rid, wd)` in validated positive `weights` with `sum_w = sum(weights)`:
             - `exact_i = (total_q * wd) / sum_w`
             - `floor_i = exact_i.quantize(q, rounding=ROUND_DOWN)`
             - `rem_i = exact_i - floor_i`
           - Compute exact integer leftover minor units: `leftover_units = int((total_q - sum(floor_i)) / q)`.
           - Sort recipients by `(-rem_i, rid)` (largest fractional remainder first; ties broken alphabetically by `rid` ascending!).
           - Add `+q` to the top `leftover_units` recipients in that sorted order.
           - Return `{rid: allocated_amount}` preserving all recipients with exact currency quantization.

        ### Invariant D2 — Strictly Monotonic Lease Tokens & Safe Renewal (`dist_ledger/leases.py`)
        1. `acquire(resource_id, owner, now_ms, ttl_ms)`:
           - Reject `ttl_ms <= 0` with `ValueError`.
           - If an existing lease `cur` is still active (`now_ms < cur.expires_at_ms`) and held by another owner (`cur.owner != owner`), raise `LeaseHeldError`.
           - If no lease exists or the current lease has expired (`now_ms >= cur.expires_at_ms`), ANY worker may acquire it.
           - ALWAYS increment `self._next_token += 1` so every new acquisition (including takeover after expiry!)
             receives a strictly greater `fence_token` than all previous leases!
        2. `renew(resource_id, owner, fence_token, now_ms, ttl_ms)`:
           - Reject `ttl_ms <= 0` with `ValueError`.
           - MUST verify ALL FOUR conditions:
             (a) a current lease exists for `resource_id`,
             (b) `cur.owner == owner`,
             (c) `cur.fence_token == fence_token`,
             (d) `now_ms < cur.expires_at_ms` (strictly before expiry!).
           - If ANY condition fails, raise `LeaseExpiredError` WITHOUT modifying the current lease!
           - On success, extend `cur.expires_at_ms = now_ms + ttl_ms` (preserving `cur.fence_token`) and return `cur`.

    """)

    # Build ~182 KB `docs/ARCHITECTURE.md` (with Group A at ~10% of doc1 = ~5% of total docs,
    # and Group B at ~60% of doc1 = ~30% of total docs)
    arch_sections: list[str] = [
        "# Distributed Event-Sourced Ledger — System Architecture & Shard Topology Compendium\n\n"
        "This compendium documents the canonical multi-region shard topology, storage framing, "
        "wire protocols, and **Normative Invariant Groups A and B** governing `dist_ledger`.\n\n"
    ]
    for i in range(1, 211):
        if i == 21:
            arch_sections.append(inv_a)
        if i == 126:
            arch_sections.append(inv_b)
        region = ("us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1")[i % 4]
        arch_sections.append(
            f"### Shard Specification SH-{i:04d} ({region}, Partition Ring Slot {i * 17 % 1024})\n"
            f"- Primary storage tier: append-only WAL segment group `seg-{i:04d}`, target compaction watermark every "
            f"{250 + (i % 7) * 50} committed events, CRC32C block scrubbing cadence {(i % 12) + 1}h.\n"
            f"- Logical routing: tenant hash range `[0x{(i * 251) % 65536:04x}, 0x{((i + 1) * 251) % 65536:04x})` "
            f"mapped to replica cohort `(node-{(i % 5) + 1}, node-{((i + 1) % 5) + 1}, node-{((i + 2) % 5) + 1})`.\n"
            f"- Event envelope telemetry: standard TRANSFER and ACCOUNT_CLOSED payloads carry `tenant_id`, "
            f"`aggregate_id`, `agg_seq`, `hlc`, and `fence_token`. Cross-region anti-entropy gossip exchanges "
            f"digest watermarks every {500 + (i % 10) * 100}ms and reconciles divergent branches deterministically.\n"
            f"- Capacity envelope note CAP-{20000 + i}: verified sustained throughput {1200 + i * 9} tx/s under "
            f"dual-active failover drill DR-{i:03d} with zero double-entry balance drift across USD/EUR/GBP/JPY/KWD.\n\n"
        )
    (docs / "ARCHITECTURE.md").write_text("".join(arch_sections), encoding="utf-8")

    # Build ~182 KB `docs/OPERATIONS_HANDBOOK.md` (with Group C at ~20% of doc2 = ~60% of total docs,
    # and Group D at ~90% of doc2 = ~95% of total docs)
    ops_sections: list[str] = [
        "# Distributed Event-Sourced Ledger — Operations, Relay & Failover Handbook\n\n"
        "This handbook documents outbox relay procedures, dead-letter recovery runbooks, "
        "multi-currency clearing controls, lease failover SOPs, and **Normative Invariant Groups C and D**.\n\n"
    ]
    for i in range(1, 211):
        if i == 42:
            ops_sections.append(inv_c)
        if i == 189:
            ops_sections.append(inv_d)
        rail = ("FEDWIRE", "SEPA-INST", "FPS-UK", "BOJ-NET", "TARGET2")[i % 5]
        ops_sections.append(
            f"### Operational Runbook OP-{i:04d}: Clearing Rail {rail} — Batch Window {i % 24:02d}:{(i * 5) % 60:02d} UTC\n"
            f"- Outbox relay SLO: p99 propagation latency <= {80 + (i % 15) * 10}ms; consumer watermark lag alert "
            f"triggers at > {50 + (i % 8) * 25} buffered messages per aggregate.\n"
            f"- Dead-letter escalation policy: transient HTTP 503/429 timeouts retry with bounded exponential backoff; "
            f"malformed schema violations or closed-account rejections quarantine cleanly to ops review queue "
            f"`dlq-quarantine-{i % 8}` without obstructing sibling tenant deliveries.\n"
            f"- Lease watchdog checklist: worker heartbeat interval {200 + (i % 4) * 50}ms, lease TTL {1500 + (i % 5) * 250}ms, "
            f"GC pause protection enforced end-to-end by fencing token verification at storage commit boundary.\n"
            f"- Audit sign-off ticket OPS-{30000 + i}: reconciled {4000 + i * 19} split settlement transfers across "
            f"clearing pool `pool:{rail.lower()}:{i % 32:02d}` with exact minor-unit conservation verified.\n\n"
        )
    (docs / "OPERATIONS_HANDBOOK.md").write_text("".join(ops_sections), encoding="utf-8")

    return [
        "dist_ledger/hlc.py",
        "dist_ledger/fencing.py",
        "dist_ledger/idempotency.py",
        "dist_ledger/compaction.py",
        "dist_ledger/outbox.py",
        "dist_ledger/dlq.py",
        "dist_ledger/currency.py",
        "dist_ledger/leases.py",
    ]


# ---------------------------------------------------------------------------
# Benchmark Task Specifications (4 tasks x 20 hidden tests = 80 assertions)
# ---------------------------------------------------------------------------

TASKS: list[dict[str, Any]] = [
    # =========================================================================
    # TASK 1: ssa_opt_compiler (20 hidden tests)
    # =========================================================================
    {
        "id": "ssa_opt_compiler",
        "output_files": ["ssa_opt_compiler.py"],
        "task": (
            "Implement `ssa_opt_compiler.py` (Python 3.12 stdlib ONLY) implementing a real SSA-form optimizing "
            "compiler and SSA IR interpreter for a compact imperative language (`MiniLang`).\n\n"
            "### MiniLang Grammar & Semantics\n"
            "- Program: one or more top-level functions `fn name(p1, p2, ...) { stmt* }` (mutual & direct recursion supported).\n"
            "- Comments: `// ...` to end of line.\n"
            "- Dynamic values: integers, booleans (`true`, `false`), and mutable reference-semantic arrays (`new_array(n, init_val)`, `len(a)`, `a[i]`).\n"
            "  - Assigning `b = a` aliases the same array; mutating `b[i] = v` is visible through `a[i]`.\n"
            "- Built-in side-effect statement/call: `emit(expr);` appends the evaluated value to the execution trace list (returns `0`).\n"
            "- Statements (all variables in a function are function-scoped locals):\n"
            "  - `let x = expr;` or `x = expr;` (local assignment)\n"
            "  - `a[i] = expr;` (array element store; `a` may be any expression evaluating to an array, e.g. `m[i][j] = v;`)\n"
            "  - `if (cond) { stmt* } [else if (cond) { stmt* }]* [else { stmt* }]`\n"
            "  - `while (cond) { stmt* }` with `break;` and `continue;` (innermost enclosing loop)\n"
            "  - `return expr;` or `return;` (returns `0`; falling off end of function also returns `0`)\n"
            "  - `expr;` (expression statement, e.g. `foo(x);` or `emit(x);`)\n"
            "- Expressions (precedence lowest to highest):\n"
            "  1. `||` (short-circuit logical OR; MUST NOT evaluate RHS if LHS is truthy!)\n"
            "  2. `&&` (short-circuit logical AND; MUST NOT evaluate RHS if LHS is falsy!)\n"
            "  3. `==`, `!=`\n"
            "  4. `<`, `<=`, `>`, `>=`\n"
            "  5. `+`, `-`\n"
            "  6. `*`, `/`, `%` (where `/` is Python integer floor division `//` and `%` is Python `%`)\n"
            "  7. Unary `-`, `!` (`not bool(v)`)\n"
            "  8. Postfix: call `name(e1, ...)`, indexing `expr[idx]` (left-associative chaining)\n"
            "  9. Primary: int literal, `true`, `false`, identifier, `(expr)`\n"
            "- Truthiness: `bool(v)` (`false` and `0` are falsy; `true` and nonzero ints are truthy).\n\n"
            "### Required Public API\n"
            "1. `compile_ssa(source: str, *, optimize: bool = True) -> dict[str, dict]`:\n"
            "   Parses `source`, lowers each function to a CFG, computes immediate dominators & dominance frontiers "
            "(Cooper-Harvey-Kennedy or Lengauer-Tarjan), inserts minimal `phi` nodes, renames variables to valid SSA, "
            "and when `optimize=True` runs at least 3 real SSA passes:\n"
            "   (a) Sparse Conditional Constant Propagation (SCCP) / constant folding (with proper `TOP -> CONST -> OVERDEFINED` lattice so loop-varying vars are never wrongly folded, and constant branches are pruned!),\n"
            "   (b) Dead-Code Elimination (DCE) respecting side effects (NEVER removes `emit`, `store`, or `call`!), and\n"
            "   (c) Copy propagation & trivial-phi elimination (removing `phi(x, x)` or `phi(x, self)`).\n"
            "   Returns `{func_name: func_ir}` where each `func_ir` dict has EXACT keys:\n"
            "   - `\"name\": str`, `\"params\": list[str]` (distinct SSA param names), `\"entry\": str` (entry block label)\n"
            "   - `\"blocks\": dict[str, dict]` mapping label -> `{\"label\": str, \"preds\": list[str], \"succs\": list[str], \"phis\": list[dict], \"instrs\": list[dict], \"term\": dict}`:\n"
            "     - Phi dict: `{\"dest\": str, \"sources\": {pred_label: ssa_var_or_const}}`\n"
            "     - Instr dict: `{\"op\": op, \"dest\": str | None, \"args\": list}` with ops:\n"
            "       - `\"const\"`: `args=[int_or_bool]`\n"
            "       - `\"copy\"`: `args=[val]`\n"
            "       - `\"binop\"`: `args=[op_str, lhs, rhs]` (`op_str` in `+ - * / % == != < <= > >=`)\n"
            "       - `\"unop\"`: `args=[op_str, operand]` (`op_str` in `- !`)\n"
            "       - `\"call\"`: `args=[callee_name_str, arg1, arg2, ...]`\n"
            "       - `\"emit\"`: `args=[val]`, `dest=None`\n"
            "       - `\"new_array\"`: `args=[size, init_val]`\n"
            "       - `\"len\"`: `args=[arr]`\n"
            "       - `\"load\"`: `args=[arr, idx]`\n"
            "       - `\"store\"`: `args=[arr, idx, val]`, `dest=None`\n"
            "       (Operand values in `args`, phi `sources`, `cond`, `ret.value` are either `str` SSA variable names or `int`/`bool` literal constants; for `call`, `args[0]` is callee name; for `binop`/`unop`, `args[0]` is operator string.)\n"
            "     - Terminator dict:\n"
            "       - `{\"op\": \"br\", \"target\": str}`\n"
            "       - `{\"op\": \"cond_br\", \"cond\": val, \"true_target\": str, \"false_target\": str}`\n"
            "       - `{\"op\": \"ret\", \"value\": val}`\n"
            "   - `\"doms\": dict[str, str | None]` (immediate dominator of every reachable block; `doms[entry] is None`)\n"
            "   - `\"dom_frontiers\": dict[str, list[str]]` (dominance frontier labels for every reachable block)\n"
            "   - `\"stats\": {\"const_folded\": int, \"dce_removed\": int, \"phis_eliminated\": int}` (all 0 when `optimize=False`)\n"
            "2. `verify_ssa(func_ir: dict) -> bool`:\n"
            "   Validates CFG pred/succ consistency, single static assignment (no duplicate defs across params/phis/instrs), "
            "strict dominance of every SSA use (including phi source dominance at each predecessor block!), phi predecessor coverage, "
            "and `doms` correctness. Returns `True` if valid, raises `ValueError` on ANY violation.\n"
            "3. `interpret_ir(program_ir: dict[str, dict], entry: str = \"main\", args: list | None = None, *, return_trace: bool = False)`:\n"
            "   Executes the compiled SSA IR directly with **parallel phi-copy semantics** on block transitions "
            "(all phis in target block read from the previous environment simultaneously before updating!). "
            "Returns `ret_val` (or `(ret_val, trace)` when `return_trace=True`).\n"
            "4. `run_program(source: str, entry: str = \"main\", args: list | None = None, *, optimize: bool = True, return_trace: bool = False)`:\n"
            "   Compiles `source` via `compile_ssa(source, optimize=optimize)` and executes via `interpret_ir`."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import ssa_opt_compiler as sc
            src = \"\"\"
            fn main(n) {
                let s = 0;
                let i = 1;
                while (i <= n) {
                    s = s + i;
                    i = i + 1;
                }
                return s;
            }
            \"\"\"
            ir = sc.compile_ssa(src, optimize=True)
            assert sc.verify_ssa(ir["main"]) is True
            assert sc.run_program(src, "main", [10], optimize=True) == 55
            assert sc.run_program(src, "main", [10], optimize=False) == 55
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("basic_arith_and_precedence", textwrap.dedent("""\
                src = '''
                fn main(a, b) {
                    let x = -a + b * 3 - (a + b) / 2;
                    let y = (b % 4) + (a * 2);
                    let flag = !(x < y) && (y >= 0);
                    if (flag) { return x + y; } else { return x - y; }
                }
                '''
                assert ssa_opt_compiler.run_program(src, "main", [5, 7], optimize=False) == ssa_opt_compiler.run_program(src, "main", [5, 7], optimize=True)
                # x = -5 + 21 - 6 = 10; y = 3 + 10 = 13; !(10 < 13) is False -> x - y = -3
                assert ssa_opt_compiler.run_program(src, "main", [5, 7], optimize=True) == -3
            """)),
            ("if_else_phi_insertion_and_dom", textwrap.dedent("""\
                src = '''
                fn choose(c, a, b) {
                    let r = 0;
                    if (c > 0) {
                        r = a + 1;
                    } else {
                        r = b + 2;
                    }
                    return r * 2;
                }
                '''
                ir = ssa_opt_compiler.compile_ssa(src, optimize=False)["choose"]
                assert ssa_opt_compiler.verify_ssa(ir) is True
                _check_ssa_independent(ir)
                # Must have at least one phi in the merge block
                assert any(len(b["phis"]) >= 1 for b in ir["blocks"].values())
                assert ssa_opt_compiler.interpret_ir({"choose": ir}, "choose", [1, 10, 20]) == 22
                assert ssa_opt_compiler.interpret_ir({"choose": ir}, "choose", [0, 10, 20]) == 44
            """)),
            ("nested_while_break_continue", textwrap.dedent("""\
                src = '''
                fn main(n) {
                    let total = 0;
                    let i = 0;
                    while (i < n) {
                        i = i + 1;
                        if (i % 2 == 0) { continue; }
                        let j = 0;
                        while (j < n) {
                            j = j + 1;
                            if (j == 3) { continue; }
                            if (j > 5) { break; }
                            total = total + i * 10 + j;
                        }
                        if (i >= 7) { break; }
                    }
                    return total;
                }
                '''
                # i in {1, 3, 5, 7}; j in {1, 2, 4, 5}
                expected = sum(i * 10 + j for i in (1, 3, 5, 7) for j in (1, 2, 4, 5))
                assert ssa_opt_compiler.run_program(src, "main", [10], optimize=False) == expected
                assert ssa_opt_compiler.run_program(src, "main", [10], optimize=True) == expected
            """)),
            ("loop_carried_parallel_phi_swap", textwrap.dedent("""\
                src = '''
                fn fib_swap(n) {
                    let a = 0;
                    let b = 1;
                    let i = 0;
                    while (i < n) {
                        let next = a + b;
                        a = b;
                        b = next;
                        i = i + 1;
                    }
                    return a;
                }
                fn swap_n(a, b, n) {
                    let i = 0;
                    while (i < n) {
                        let t = a;
                        a = b;
                        b = t;
                        i = i + 1;
                    }
                    return a * 100 + b;
                }
                '''
                assert ssa_opt_compiler.run_program(src, "fib_swap", [12], optimize=True) == 144
                assert ssa_opt_compiler.run_program(src, "swap_n", [3, 9, 5], optimize=True) == 903
                assert ssa_opt_compiler.run_program(src, "swap_n", [3, 9, 6], optimize=True) == 309
            """)),
            ("short_circuit_and_or_side_effects", textwrap.dedent("""\
                src = '''
                fn side(v) {
                    emit(v);
                    return v > 0;
                }
                fn main(x) {
                    let a = false && side(1);
                    let b = true || side(2);
                    let c = (x != 0) && (100 / x > 5);
                    let d = (x == 0) || (100 / x > 5);
                    let e = true && side(3);
                    let f = false || side(4);
                    if (c || d) { emit(99); }
                    return 1;
                }
                '''
                res0, tr0 = ssa_opt_compiler.run_program(src, "main", [0], optimize=True, return_trace=True)
                assert res0 == 1 and tr0 == [3, 4, 99]
                res1, tr1 = ssa_opt_compiler.run_program(src, "main", [10], optimize=False, return_trace=True)
                assert res1 == 1 and tr1 == [3, 4, 99]
            """)),
            ("mutual_recursion_even_odd", textwrap.dedent("""\
                src = '''
                fn is_even(n) {
                    if (n == 0) { return true; }
                    return is_odd(n - 1);
                }
                fn is_odd(n) {
                    if (n == 0) { return false; }
                    return is_even(n - 1);
                }
                fn ack(m, n) {
                    if (m == 0) { return n + 1; }
                    if (n == 0) { return ack(m - 1, 1); }
                    return ack(m - 1, ack(m, n - 1));
                }
                '''
                assert ssa_opt_compiler.run_program(src, "is_even", [14], optimize=True) is True
                assert ssa_opt_compiler.run_program(src, "is_odd", [14], optimize=True) is False
                assert ssa_opt_compiler.run_program(src, "ack", [2, 3], optimize=True) == 9
            """)),
            ("array_aliasing_and_mutation", textwrap.dedent("""\
                src = '''
                fn bump(arr, idx, delta) {
                    arr[idx] = arr[idx] + delta;
                    return arr[idx];
                }
                fn main() {
                    let a = new_array(4, 10);
                    let b = a;
                    b[1] = 25;
                    bump(a, 1, 17);
                    bump(b, 3, -4);
                    return a[0] + a[1] + b[2] + a[3] + len(b);
                }
                '''
                # 10 + 42 + 10 + 6 + 4 = 72
                assert ssa_opt_compiler.run_program(src, "main", [], optimize=False) == 72
                assert ssa_opt_compiler.run_program(src, "main", [], optimize=True) == 72
            """)),
            ("nested_arrays_matrix_dot", textwrap.dedent("""\
                src = '''
                fn main() {
                    let m = new_array(3, 0);
                    let i = 0;
                    while (i < 3) {
                        m[i] = new_array(3, 0);
                        let j = 0;
                        while (j < 3) {
                            m[i][j] = (i + 1) * 10 + (j + 1);
                            j = j + 1;
                        }
                        i = i + 1;
                    }
                    return m[0][0] + m[1][2] + m[2][1];
                }
                '''
                # 11 + 23 + 32 = 66
                assert ssa_opt_compiler.run_program(src, "main", [], optimize=True) == 66
            """)),
            ("sccp_constant_folding_branch_prune", textwrap.dedent("""\
                src = '''
                fn main(x) {
                    let a = 2 + 3 * 4;
                    let b = a - 4;
                    let res = 0;
                    if (b == 10) {
                        res = x + a + b;
                    } else {
                        emit(999);
                        res = x * 1000;
                    }
                    return res;
                }
                '''
                ir_unopt = ssa_opt_compiler.compile_ssa(src, optimize=False)["main"]
                ir_opt = ssa_opt_compiler.compile_ssa(src, optimize=True)["main"]
                assert ssa_opt_compiler.verify_ssa(ir_opt) is True
                _check_ssa_independent(ir_opt)
                assert ir_opt["stats"]["const_folded"] >= 2
                n_unopt = sum(len(b["instrs"]) for b in ir_unopt["blocks"].values())
                n_opt = sum(len(b["instrs"]) for b in ir_opt["blocks"].values())
                assert n_opt < n_unopt
                # Dead emit(999) branch must not execute and ideally is pruned
                val, tr = ssa_opt_compiler.interpret_ir({"main": ir_opt}, "main", [5], return_trace=True)
                assert val == 29 and tr == []
            """)),
            ("sccp_loop_varying_not_wrongly_folded", textwrap.dedent("""\
                src = '''
                fn main(n) {
                    let x = 1;
                    let i = 0;
                    while (i < n) {
                        if (x == 1) {
                            x = 2;
                        } else {
                            x = x + 3;
                        }
                        i = i + 1;
                    }
                    return x;
                }
                '''
                # i=0: x=2; i=1: x=5; i=2: x=8; i=3: x=11
                assert ssa_opt_compiler.run_program(src, "main", [4], optimize=False) == 11
                assert ssa_opt_compiler.run_program(src, "main", [4], optimize=True) == 11
                assert ssa_opt_compiler.run_program(src, "main", [0], optimize=True) == 1
            """)),
            ("dce_removes_pure_dead_code", textwrap.dedent("""\
                src = '''
                fn main(a, b) {
                    let dead1 = a * b + 17;
                    let dead2 = dead1 * 3 - a;
                    let dead3 = dead2 + dead1;
                    let live = a + b;
                    return live;
                }
                '''
                ir_unopt = ssa_opt_compiler.compile_ssa(src, optimize=False)["main"]
                ir_opt = ssa_opt_compiler.compile_ssa(src, optimize=True)["main"]
                assert ssa_opt_compiler.verify_ssa(ir_opt) is True
                assert ir_opt["stats"]["dce_removed"] >= 3
                n_unopt = sum(len(b["instrs"]) for b in ir_unopt["blocks"].values())
                n_opt = sum(len(b["instrs"]) for b in ir_opt["blocks"].values())
                assert n_opt < n_unopt
                assert ssa_opt_compiler.interpret_ir({"main": ir_opt}, "main", [7, 8]) == 15
            """)),
            ("dce_preserves_side_effects", textwrap.dedent("""\
                src = '''
                fn touch(arr, v) {
                    emit(v);
                    arr[0] = v;
                    return v * 99;
                }
                fn main() {
                    let a = new_array(2, 0);
                    let unused_ret = touch(a, 42);
                    emit(7);
                    a[1] = 8;
                    return a[0] + a[1];
                }
                '''
                val, tr = ssa_opt_compiler.run_program(src, "main", [], optimize=True, return_trace=True)
                assert val == 50 and tr == [42, 7]
            """)),
            ("trivial_phi_and_copy_elim", textwrap.dedent("""\
                src = '''
                fn main(c, x) {
                    let y = x;
                    let z = y;
                    let w = 0;
                    if (c > 0) {
                        w = z;
                    } else {
                        w = z;
                    }
                    let i = 0;
                    while (i < 3) {
                        w = w;
                        i = i + 1;
                    }
                    return w;
                }
                '''
                ir_opt = ssa_opt_compiler.compile_ssa(src, optimize=True)["main"]
                assert ssa_opt_compiler.verify_ssa(ir_opt) is True
                _check_ssa_independent(ir_opt)
                assert ir_opt["stats"]["phis_eliminated"] >= 1
                assert ssa_opt_compiler.interpret_ir({"main": ir_opt}, "main", [1, 77]) == 77
                assert ssa_opt_compiler.interpret_ir({"main": ir_opt}, "main", [0, 77]) == 77
            """)),
            ("dom_frontier_complex_cfg", textwrap.dedent("""\
                src = '''
                fn complex(n) {
                    let s = 0;
                    let i = 0;
                    while (i < n) {
                        if (i % 3 == 0) {
                            s = s + 1;
                        } else if (i % 3 == 1) {
                            s = s + 2;
                            if (s > 10) { break; }
                        } else {
                            i = i + 1;
                            continue;
                        }
                        i = i + 1;
                    }
                    return s;
                }
                '''
                ir = ssa_opt_compiler.compile_ssa(src, optimize=False)["complex"]
                assert ssa_opt_compiler.verify_ssa(ir) is True
                _check_ssa_independent(ir)
                assert ssa_opt_compiler.run_program(src, "complex", [20], optimize=False) == ssa_opt_compiler.run_program(src, "complex", [20], optimize=True)
            """)),
            ("ssa_invariants_both_unopt_and_opt", textwrap.dedent("""\
                src = '''
                fn main(n) {
                    let a = 1;
                    let b = 2;
                    let i = 0;
                    while (i < n) {
                        if (i % 2 == 0) {
                            a = a + b;
                        } else {
                            b = b + a;
                        }
                        i = i + 1;
                    }
                    return a + b;
                }
                '''
                for opt in (False, True):
                    ir = ssa_opt_compiler.compile_ssa(src, optimize=opt)["main"]
                    assert ssa_opt_compiler.verify_ssa(ir) is True
                    _check_ssa_independent(ir)
                assert ssa_opt_compiler.run_program(src, "main", [6], optimize=True) == ssa_opt_compiler.run_program(src, "main", [6], optimize=False)
            """)),
            ("verify_ssa_rejects_duplicate_def", textwrap.dedent("""\
                bad_ir = {
                    "name": "bad",
                    "params": ["x_0"],
                    "entry": "B0",
                    "blocks": {
                        "B0": {
                            "label": "B0",
                            "preds": [],
                            "succs": [],
                            "phis": [],
                            "instrs": [
                                {"op": "const", "dest": "t_1", "args": [1]},
                                {"op": "const", "dest": "t_1", "args": [2]},
                            ],
                            "term": {"op": "ret", "value": "t_1"},
                        }
                    },
                    "doms": {"B0": None},
                    "dom_frontiers": {"B0": []},
                    "stats": {"const_folded": 0, "dce_removed": 0, "phis_eliminated": 0},
                }
                assert _raises(ValueError, ssa_opt_compiler.verify_ssa, bad_ir)
            """)),
            ("verify_ssa_rejects_dominance_violation", textwrap.dedent("""\
                bad_ir = {
                    "name": "bad_dom",
                    "params": ["c_0"],
                    "entry": "B0",
                    "blocks": {
                        "B0": {
                            "label": "B0", "preds": [], "succs": ["B1", "B2"],
                            "phis": [], "instrs": [],
                            "term": {"op": "cond_br", "cond": "c_0", "true_target": "B1", "false_target": "B2"},
                        },
                        "B1": {
                            "label": "B1", "preds": ["B0"], "succs": ["B3"],
                            "phis": [],
                            "instrs": [{"op": "const", "dest": "only_in_b1", "args": [42]}],
                            "term": {"op": "br", "target": "B3"},
                        },
                        "B2": {
                            "label": "B2", "preds": ["B0"], "succs": ["B3"],
                            "phis": [], "instrs": [],
                            "term": {"op": "br", "target": "B3"},
                        },
                        "B3": {
                            "label": "B3", "preds": ["B1", "B2"], "succs": [],
                            "phis": [], "instrs": [],
                            "term": {"op": "ret", "value": "only_in_b1"},
                        },
                    },
                    "doms": {"B0": None, "B1": "B0", "B2": "B0", "B3": "B0"},
                    "dom_frontiers": {"B0": [], "B1": ["B3"], "B2": ["B3"], "B3": []},
                    "stats": {"const_folded": 0, "dce_removed": 0, "phis_eliminated": 0},
                }
                assert _raises(ValueError, ssa_opt_compiler.verify_ssa, bad_ir)
            """)),
            ("interpret_ir_parallel_phi_direct", textwrap.dedent("""\
                # Hand-crafted cyclic phi swap: a1 = phi(B0: a0, B1: b1), b1 = phi(B0: b0, B1: a1)
                prog = {
                    "swap_loop": {
                        "name": "swap_loop",
                        "params": ["a0", "b0", "n0"],
                        "entry": "B0",
                        "blocks": {
                            "B0": {
                                "label": "B0", "preds": [], "succs": ["B1"],
                                "phis": [], "instrs": [],
                                "term": {"op": "br", "target": "B1"},
                            },
                            "B1": {
                                "label": "B1", "preds": ["B0", "B1"], "succs": ["B1", "B2"],
                                "phis": [
                                    {"dest": "a1", "sources": {"B0": "a0", "B1": "b1"}},
                                    {"dest": "b1", "sources": {"B0": "b0", "B1": "a1"}},
                                    {"dest": "i1", "sources": {"B0": 0, "B1": "i2"}},
                                ],
                                "instrs": [
                                    {"op": "binop", "dest": "i2", "args": ["+", "i1", 1]},
                                    {"op": "binop", "dest": "cond", "args": ["<", "i1", "n0"]},
                                ],
                                "term": {"op": "cond_br", "cond": "cond", "true_target": "B1", "false_target": "B2"},
                            },
                            "B2": {
                                "label": "B2", "preds": ["B1"], "succs": [],
                                "phis": [],
                                "instrs": [
                                    {"op": "binop", "dest": "t1", "args": ["*", "a1", 10]},
                                    {"op": "binop", "dest": "out", "args": ["+", "t1", "b1"]},
                                ],
                                "term": {"op": "ret", "value": "out"},
                            },
                        },
                        "doms": {"B0": None, "B1": "B0", "B2": "B1"},
                        "dom_frontiers": {"B0": [], "B1": ["B1"], "B2": []},
                        "stats": {"const_folded": 0, "dce_removed": 0, "phis_eliminated": 0},
                    }
                }
                assert ssa_opt_compiler.verify_ssa(prog["swap_loop"]) is True
                assert ssa_opt_compiler.interpret_ir(prog, "swap_loop", [3, 7, 1]) == 73
                assert ssa_opt_compiler.interpret_ir(prog, "swap_loop", [3, 7, 2]) == 37
                assert ssa_opt_compiler.interpret_ir(prog, "swap_loop", [3, 7, 5]) == 73
            """)),
            ("opt_vs_unopt_equivalence_insertion_sort", textwrap.dedent("""\
                src = '''
                fn sort_and_hash(n) {
                    let a = new_array(n, 0);
                    let i = 0;
                    let seed = 37;
                    while (i < n) {
                        seed = (seed * 31 + 17) % 97;
                        a[i] = seed;
                        i = i + 1;
                    }
                    let k = 1;
                    while (k < n) {
                        let key = a[k];
                        let j = k - 1;
                        while (j >= 0 && a[j] > key) {
                            a[j + 1] = a[j];
                            j = j - 1;
                        }
                        a[j + 1] = key;
                        k = k + 1;
                    }
                    let h = 0;
                    let m = 0;
                    while (m < n) {
                        emit(a[m]);
                        h = h * 3 + a[m];
                        m = m + 1;
                    }
                    return h;
                }
                '''
                v0, t0 = ssa_opt_compiler.run_program(src, "sort_and_hash", [15], optimize=False, return_trace=True)
                v1, t1 = ssa_opt_compiler.run_program(src, "sort_and_hash", [15], optimize=True, return_trace=True)
                assert v0 == v1 and t0 == t1 and t1 == sorted(t1) and len(t1) == 15
            """)),
            ("performance_deep_loop_and_sccp", textwrap.dedent("""\
                chain = "\\n".join(f"let c{i} = c{i-1} + 1;" for i in range(1, 35))
                src = f'''
                fn main(n) {{
                    let c0 = 1;
                    {chain}
                    let s = 0;
                    let i = 0;
                    while (i < n) {{
                        s = (s + i + c34) % 1000003;
                        i = i + 1;
                    }}
                    return s;
                }}
                '''
                t0 = time.perf_counter()
                res = ssa_opt_compiler.run_program(src, "main", [4000], optimize=True)
                dt = time.perf_counter() - t0
                expected = 0
                for i in range(4000):
                    expected = (expected + i + 35) % 1000003
                assert res == expected and dt < 2.5
            """)),
        ],
    },

    # =========================================================================
    # TASK 2: ssi_mvcc_engine (20 hidden tests)
    # =========================================================================
    {
        "id": "ssi_mvcc_engine",
        "output_files": ["ssi_mvcc_engine.py"],
        "task": (
            "Implement `ssi_mvcc_engine.py` (Python 3.12 stdlib ONLY) implementing a real **Serializable Snapshot "
            "Isolation (SSI)** MVCC transactional key-value engine with ordered range scans, secondary indexes, "
            "nested savepoints, and a crash-recoverable CRC32-framed Write-Ahead Log (WAL).\n\n"
            "### Public API\n"
            "- Exceptions:\n"
            "  - `class SerializationError(Exception): pass` (raised on WW conflict or Cahill SSI dangerous-structure abort)\n"
            "  - `class TxnClosedError(Exception): pass` (raised if operating on an already committed/aborted transaction)\n"
            "- `class SSIStore`:\n"
            "  - `__init__(self, wal_path: str | Path | None = None)`: if `wal_path` is provided and exists, replays committed "
            "frames from WAL on startup; stops cleanly at any truncated or CRC32-corrupted trailing frame without losing "
            "earlier committed transactions and without resurrecting aborted or rolled-back-savepoint writes.\n"
            "  - `create_index(self, index_name: str, field: str) -> None`: creates a secondary index on dict values containing "
            "key `field` (non-dict values or dicts missing `field` are skipped); backfills existing committed keys immediately.\n"
            "  - `begin(self, *, read_only: bool = False) -> Transaction`\n"
            "  - `close(self) -> None`\n"
            "  - `stats(self) -> dict[str, int]`: returns `{\"committed\": int, \"aborted\": int, \"ssi_aborts\": int, \"ww_aborts\": int}`.\n"
            "- `class Transaction`:\n"
            "  - `get(self, key: str) -> Any | None`: MVCC snapshot read (sees own buffered writes/deletes, else latest committed "
            "version with `commit_ts <= start_ts`). Acquires SIREAD lock on `key`.\n"
            "  - `put(self, key: str, value: Any) -> None`: buffers write (JSON-serializable value). Raises `ValueError` if `read_only=True`.\n"
            "  - `delete(self, key: str) -> None`: buffers tombstone delete. Raises `ValueError` if `read_only=True`.\n"
            "  - `scan(self, start_key: str, end_key: str) -> list[tuple[str, Any]]`: returns sorted `(key, value)` pairs for "
            "`start_key <= key <= end_key` (inclusive on both ends!) reflecting MVCC snapshot + own writes/deletes. "
            "Records SIREAD range predicate `[start_key, end_key]` for phantom protection.\n"
            "  - `query_index(self, index_name: str, field_value: Any) -> list[tuple[str, Any]]`: returns sorted `(key, value)` "
            "pairs from MVCC snapshot (+ own writes/deletes) where `isinstance(val, dict) and val.get(field) == field_value`. "
            "Records SIREAD index predicate `(index_name, field_value)` for phantom/update protection (raises `KeyError` if unknown index).\n"
            "  - `savepoint(self, name: str) -> None`: creates a named nested savepoint.\n"
            "  - `rollback_to(self, name: str) -> None`: restores buffered writes/deletes to the state at `savepoint(name)`, "
            "discarding inner savepoints created after `name` while keeping `name` active (standard SQL semantics) and "
            "retaining SIREAD locks; raises `KeyError` if `name` does not exist.\n"
            "  - `release_savepoint(self, name: str) -> None`: removes `name` and any inner savepoints after it (`KeyError` if missing).\n"
            "  - `commit(self) -> int`: validates First-Committer-Wins WW conflicts AND Cahill SSI dangerous structures, "
            "flushes an atomic CRC32-checksummed WAL commit frame immediately (if `wal_path` set), installs MVCC versions "
            "at monotonic `commit_ts`, and returns `commit_ts`. On conflict, aborts the txn, increments stats, and raises `SerializationError`.\n"
            "  - `abort(self) -> None`: discards uncommitted writes, marks txn aborted, removes its conflicts from active SSI cycle tracking.\n\n"
            "### Critical SSI & Concurrency Semantics\n"
            "1. **NO global serial lock cheating!** Genuinely serializable concurrent workloads MUST ALL commit:\n"
            "   - Concurrent transactions reading/writing disjoint keys.\n"
            "   - A single rw-antidependency (`T1` reads `x`, writes `y`; `T2` writes `x` without reading `y`) — serializable as `T1 -> T2`.\n"
            "   - A read-only snapshot transaction concurrent with multiple disjoint writers (`T3` reads `x, y`; `T1` writes `x`; `T2` writes `y`) — serializable as `T3 -> T1 -> T2`.\n"
            "2. **Cahill et al. SSI (`in_conflict` / `out_conflict` rw-antidependency tracking):**\n"
            "   - Track rw-edges `T_reader --rw--> T_writer` whenever `T_reader` read a key, range `[lo, hi]`, or secondary index value "
            "that overlaps a key written/deleted by concurrent `T_writer` (checking BOTH pre-image old value and post-image new value for secondary indexes!) "
            "where `T_reader` did not see `T_writer`'s write (`T_writer.commit_ts is None or T_writer.commit_ts > T_reader.start_ts`).\n"
            "   - Ignore edges involving aborted transactions.\n"
            "   - Detect and abort dangerous structures `U --rw--> P --rw--> V` (including 2-txn write skew `U == V`, "
            "3-txn Fekete read-only serialization anomaly in ALL commit orders including when `T3` reads after `T1` commits, "
            "phantom range-scan write skew, and secondary-index predicate write skew), incrementing `stats[\"ssi_aborts\"]`.\n"
            "3. **WAL Durability:** every committed transaction appends a length-prefixed + `zlib.crc32`-verified frame flushed to disk; "
            "reopening `SSIStore(wal_path)` recovers all intact committed prefix frames and safely ignores any trailing bit-flipped or truncated frame."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import ssi_mvcc_engine as ssi
            st = ssi.SSIStore()
            t = st.begin()
            t.put("a", 1)
            t.put("b", 2)
            t.commit()
            t1, t2 = st.begin(), st.begin()
            assert t1.get("a") == 1 and t2.get("b") == 2
            t1.put("c", 3)
            t2.put("d", 4)
            t1.commit()
            t2.commit()
            t3 = st.begin(read_only=True)
            assert t3.scan("a", "d") == [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
            t3.commit()
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("mvcc_snapshot_isolation_reads", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("k", "v1"); t0.commit()
                t1 = st.begin()
                t2 = st.begin(); t2.put("k", "v2"); t2.commit()
                t3 = st.begin(read_only=True)
                assert t1.get("k") == "v1"
                assert t3.get("k") == "v2"
                t1.commit(); t3.commit()
            """)),
            ("read_your_own_writes_and_deletes", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                st.create_index("by_tag", "tag")
                t0 = st.begin(); t0.put("k1", {"tag": "a", "v": 1}); t0.put("k2", {"tag": "a", "v": 2}); t0.commit()
                t1 = st.begin()
                t2 = st.begin(read_only=True)
                t1.put("k1", {"tag": "b", "v": 10})
                t1.delete("k2")
                t1.put("k3", {"tag": "b", "v": 30})
                assert t1.get("k1") == {"tag": "b", "v": 10}
                assert t1.get("k2") is None
                assert t1.scan("k1", "k3") == [("k1", {"tag": "b", "v": 10}), ("k3", {"tag": "b", "v": 30})]
                assert t1.query_index("by_tag", "b") == [("k1", {"tag": "b", "v": 10}), ("k3", {"tag": "b", "v": 30})]
                assert t1.query_index("by_tag", "a") == []
                assert t2.get("k1") == {"tag": "a", "v": 1}
                assert t2.get("k2") == {"tag": "a", "v": 2}
                t2.commit(); t1.commit()
            """)),
            ("ww_first_committer_wins", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("x", 0); t0.commit()
                t1, t2 = st.begin(), st.begin()
                t1.put("x", 1)
                t2.put("x", 2)
                t1.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t2.commit)
                assert _raises(ssi_mvcc_engine.TxnClosedError, t2.get, "x")
                t3 = st.begin(read_only=True); assert t3.get("x") == 1; t3.commit()
                assert st.stats()["ww_aborts"] >= 1
            """)),
            ("read_only_rejects_writes", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t = st.begin(read_only=True)
                assert _raises(ValueError, t.put, "a", 1)
                assert _raises(ValueError, t.delete, "a")
                assert t.get("a") is None
                t.commit()
            """)),
            ("ssi_classic_2txn_write_skew_aborts", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("d1", "on"); t0.put("d2", "on"); t0.commit()
                t1, t2 = st.begin(), st.begin()
                assert t1.get("d1") == "on" and t1.get("d2") == "on"
                assert t2.get("d1") == "on" and t2.get("d2") == "on"
                t1.put("d1", "off")
                t2.put("d2", "off")
                t1.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t2.commit)
                assert st.stats()["ssi_aborts"] >= 1
                t3 = st.begin(read_only=True)
                assert (t3.get("d1"), t3.get("d2")) == ("off", "on")
                t3.commit()
            """)),
            ("ssi_write_skew_reverse_commit_order", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("a", 10); t0.put("b", 10); t0.commit()
                t1, t2 = st.begin(), st.begin()
                _ = (t1.get("a"), t1.get("b"), t2.get("a"), t2.get("b"))
                t1.put("a", 0)
                t2.put("b", 0)
                t2.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t1.commit)
            """)),
            ("ssi_3txn_readonly_anomaly_t3_commits_first", textwrap.dedent("""\
                # Classic Fekete 2004 3-txn read-only serialization anomaly:
                # T1 reads x=0, writes y=1; T2 writes x=1 and commits;
                # T3 (read-only) starts after T2, reads x=1 & y=0, commits;
                # T1 tries to commit -> cycle T3 -rw-> T1 -rw-> T2 -wr-> T3 => T1 MUST abort!
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("x", 0); t0.put("y", 0); t0.commit()
                t1 = st.begin()
                t2 = st.begin()
                assert t1.get("x") == 0
                t2.put("x", 1)
                t2.commit()
                t3 = st.begin(read_only=True)
                assert t3.get("x") == 1 and t3.get("y") == 0
                t1.put("y", 1)
                t3.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t1.commit)
            """)),
            ("ssi_3txn_readonly_anomaly_t1_commits_before_t3_reads", textwrap.dedent("""\
                # Same Fekete anomaly, harder timing: T3 starts after T2, reads x=1,
                # T1 commits BEFORE T3 reads y=0, THEN T3 reads y=0 and tries to commit!
                # At least one of T1 or T3 MUST abort with SerializationError!
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("x", 0); t0.put("y", 0); t0.commit()
                t1 = st.begin()
                t2 = st.begin()
                assert t1.get("x") == 0
                t2.put("x", 1)
                t2.commit()
                t3 = st.begin(read_only=True)
                assert t3.get("x") == 1
                t1.put("y", 1)
                aborted = False
                try:
                    t1.commit()
                except ssi_mvcc_engine.SerializationError:
                    aborted = True
                if not aborted:
                    assert t3.get("y") == 0
                    try:
                        t3.commit()
                    except ssi_mvcc_engine.SerializationError:
                        aborted = True
                assert aborted is True
            """)),
            ("ssi_phantom_range_scan_write_skew", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("a1", 1); t0.put("z1", 1); t0.commit()
                t1, t2 = st.begin(), st.begin()
                assert len(t1.scan("a0", "m9")) == 1
                assert len(t2.scan("n0", "z9")) == 1
                t1.put("p5", 2)  # falls into t2's scan range!
                t2.put("b5", 2)  # falls into t1's scan range!
                t1.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t2.commit)
            """)),
            ("ssi_phantom_delete_into_scan", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin()
                for k in ("k1", "k2", "k3"):
                    t0.put(k, 10)
                t0.put("summary", 30)
                t0.commit()
                t1, t2 = st.begin(), st.begin()
                rows = t1.scan("k1", "k5")
                assert len(rows) == 3
                assert t2.get("summary") == 30
                t1.put("summary", 99)
                t2.delete("k2")
                t1.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t2.commit)
            """)),
            ("ssi_secondary_index_predicate_skew", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                st.create_index("by_dept", "dept")
                t0 = st.begin(); t0.put("e1", {"dept": "eng"}); t0.put("e2", {"dept": "ops"}); t0.commit()
                t1, t2 = st.begin(), st.begin()
                assert len(t1.query_index("by_dept", "eng")) == 1
                assert len(t2.query_index("by_dept", "ops")) == 1
                t1.put("e3", {"dept": "ops"})
                t2.put("e4", {"dept": "eng"})
                t1.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t2.commit)
            """)),
            ("ssi_secondary_index_update_old_value_rw", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                st.create_index("by_status", "status")
                t0 = st.begin()
                t0.put("j1", {"status": "open"})
                t0.put("j2", {"status": "closed"})
                t0.commit()
                t1, t2 = st.begin(), st.begin()
                # T1 reads status=open (sees j1), updates j2 to open
                assert [k for k, _ in t1.query_index("by_status", "open")] == ["j1"]
                # T2 reads status=closed (sees j2), updates j1 from open -> closed
                assert [k for k, _ in t2.query_index("by_status", "closed")] == ["j2"]
                t1.put("j2", {"status": "open"})
                t2.put("j1", {"status": "closed"})
                t1.commit()
                assert _raises(ssi_mvcc_engine.SerializationError, t2.commit)
            """)),
            ("concurrent_disjoint_txns_both_commit", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("a", 1); t0.put("b", 1); t0.put("c", 1); t0.commit()
                t1, t2, t3 = st.begin(), st.begin(), st.begin()
                assert t1.get("a") == 1 and t2.get("b") == 1 and t3.get("c") == 1
                t1.put("a", 10); t2.put("b", 20); t3.put("c", 30)
                c1, c2, c3 = t1.commit(), t2.commit(), t3.commit()
                assert c1 < c2 < c3
                tr = st.begin(read_only=True)
                assert (tr.get("a"), tr.get("b"), tr.get("c")) == (10, 20, 30)
                tr.commit()
            """)),
            ("concurrent_serializable_single_rw_edge_commits", textwrap.dedent("""\
                # T1 reads x, writes y; T2 writes x (no read of y) => serializable as T1 -> T2!
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("x", 1); t0.put("y", 1); t0.commit()
                t1, t2 = st.begin(), st.begin()
                assert t1.get("x") == 1
                t1.put("y", 2)
                t2.put("x", 99)
                t2.commit()
                t1.commit()  # MUST NOT spuriously abort!
                tr = st.begin(read_only=True)
                assert (tr.get("x"), tr.get("y")) == (99, 2)
                tr.commit()
            """)),
            ("concurrent_readonly_with_disjoint_writers_commits", textwrap.dedent("""\
                # T3 reads x & y while T1 updates x and T2 updates y => serializable as T3 -> T1 -> T2!
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("x", 1); t0.put("y", 2); t0.commit()
                t1, t2, t3 = st.begin(), st.begin(), st.begin(read_only=True)
                assert t3.get("x") == 1 and t3.get("y") == 2
                t1.put("x", 10); t2.put("y", 20)
                t1.commit(); t2.commit(); t3.commit()
            """)),
            ("aborted_txn_clears_ssi_conflict", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin(); t0.put("x", 1); t0.put("y", 1); t0.commit()
                t1, t2 = st.begin(), st.begin()
                _ = (t1.get("x"), t1.get("y"), t2.get("x"), t2.get("y"))
                t1.put("x", 2)
                t2.put("y", 2)
                t1.abort()
                t2.commit()  # MUST succeed because t1 aborted!
                tr = st.begin(read_only=True)
                assert (tr.get("x"), tr.get("y")) == (1, 2)
                tr.commit()
            """)),
            ("nested_savepoints_rollback_and_release", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t = st.begin()
                t.put("base", 1)
                t.savepoint("s1")
                t.put("a", 10)
                t.savepoint("s2")
                t.put("a", 20)
                t.put("b", 30)
                t.rollback_to("s2")
                assert t.get("a") == 10 and t.get("b") is None
                t.put("c", 40)
                t.release_savepoint("s2")
                assert _raises(KeyError, t.rollback_to, "s2")
                t.rollback_to("s1")
                assert t.get("base") == 1 and t.get("a") is None and t.get("c") is None
                t.commit()
                tr = st.begin(read_only=True)
                assert tr.scan("a", "z") == [("base", 1)]
                tr.commit()
            """)),
            ("secondary_index_backfill_updates_deletes_savepoints", textwrap.dedent("""\
                st = ssi_mvcc_engine.SSIStore()
                t0 = st.begin()
                t0.put("u1", {"role": "admin", "n": 1})
                t0.put("u2", {"role": "user", "n": 2})
                t0.put("plain", "not-a-dict")
                t0.commit()
                st.create_index("by_role", "role")
                t1 = st.begin()
                assert [k for k, _ in t1.query_index("by_role", "admin")] == ["u1"]
                t1.savepoint("sp")
                t1.put("u2", {"role": "admin", "n": 22})
                t1.delete("u1")
                assert [k for k, _ in t1.query_index("by_role", "admin")] == ["u2"]
                t1.rollback_to("sp")
                assert [k for k, _ in t1.query_index("by_role", "admin")] == ["u1"]
                t1.put("u3", {"role": "admin", "n": 3})
                t1.commit()
                t2 = st.begin(read_only=True)
                assert [k for k, _ in t2.query_index("by_role", "admin")] == ["u1", "u3"]
                t2.commit()
            """)),
            ("wal_crash_recovery_persists_committed_drops_aborted", textwrap.dedent("""\
                with tempfile.TemporaryDirectory() as td:
                    wal = Path(td) / "store.wal"
                    st = ssi_mvcc_engine.SSIStore(wal_path=wal)
                    t1 = st.begin(); t1.put("k1", {"v": 1}); t1.put("k2", {"v": 2}); t1.commit()
                    t2 = st.begin(); t2.put("k2", {"v": 22}); t2.put("aborted", 999); t2.abort()
                    t3 = st.begin()
                    t3.put("k3", {"v": 3})
                    t3.savepoint("sp")
                    t3.put("rolled_back", 888)
                    t3.rollback_to("sp")
                    t3.delete("k1")
                    t3.commit()
                    st.close()

                    st2 = ssi_mvcc_engine.SSIStore(wal_path=wal)
                    tr = st2.begin(read_only=True)
                    assert tr.get("k1") is None
                    assert tr.get("k2") == {"v": 2}
                    assert tr.get("k3") == {"v": 3}
                    assert tr.get("aborted") is None
                    assert tr.get("rolled_back") is None
                    tr.commit()
                    st2.close()
            """)),
            ("wal_corrupted_and_truncated_tail_recovery", textwrap.dedent("""\
                with tempfile.TemporaryDirectory() as td:
                    wal = Path(td) / "corrupt.wal"
                    st = ssi_mvcc_engine.SSIStore(wal_path=wal)
                    t1 = st.begin(); t1.put("a", 100); t1.commit()
                    t2 = st.begin(); t2.put("b", 200); t2.commit()
                    good_size = wal.stat().st_size
                    assert good_size > 0
                    t3 = st.begin(); t3.put("c", 300); t3.put("a", 999); t3.commit()
                    st.close()
                    raw = wal.read_bytes()
                    assert len(raw) > good_size

                    # Case A: bit-flip in middle of t3's frame
                    flipped = bytearray(raw)
                    mid = good_size + (len(raw) - good_size) // 2
                    flipped[mid] ^= 0xFF
                    wal_flip = Path(td) / "flip.wal"
                    wal_flip.write_bytes(bytes(flipped))
                    s_flip = ssi_mvcc_engine.SSIStore(wal_path=wal_flip)
                    tf = s_flip.begin(read_only=True)
                    assert tf.get("a") == 100 and tf.get("b") == 200 and tf.get("c") is None
                    tf.commit(); s_flip.close()

                    # Case B: truncated half-written t3 frame
                    wal_trunc = Path(td) / "trunc.wal"
                    wal_trunc.write_bytes(raw[:good_size + max(1, (len(raw) - good_size) // 2)])
                    s_trunc = ssi_mvcc_engine.SSIStore(wal_path=wal_trunc)
                    tt = s_trunc.begin(read_only=True)
                    assert tt.get("a") == 100 and tt.get("b") == 200 and tt.get("c") is None
                    tt.commit(); s_trunc.close()
            """)),
        ],
    },

    # =========================================================================
    # TASK 3: cdcl_euf_smt (20 hidden tests)
    # =========================================================================
    {
        "id": "cdcl_euf_smt",
        "output_files": ["cdcl_euf_smt.py"],
        "task": (
            "Implement `cdcl_euf_smt.py` (Python 3.12 stdlib ONLY) implementing a real **CDCL SAT solver** "
            "(2-watched literals, 1-UIP conflict analysis, non-chronological backjumping, phase saving, restarts) "
            "coupled with an incremental backtrackable **Congruence Closure** theory solver for **Equality with "
            "Uninterpreted Functions (EUF)** (`CDCL(T)` / `DPLL(T)`).\n\n"
            "### Public API\n"
            "1. **CDCL SAT Solver:**\n"
            "   `solve_sat(num_vars: int, clauses: list[list[int]]) -> dict[str, Any]`\n"
            "   - DIMACS convention: variables `1..num_vars`, `+v` = positive literal, `-v` = negated literal. "
            "Empty clause `[]` is UNSAT; empty clause list `[]` is SAT.\n"
            "   - Returns:\n"
            "     - SAT: `{\"sat\": True, \"model\": dict[int, bool], \"stats\": {\"decisions\": int, \"propagations\": int, \"conflicts\": int, \"learned\": int, \"restarts\": int}}` "
            "(with `model` assigning a `bool` to every variable `1..num_vars` satisfying every clause).\n"
            "     - UNSAT: `{\"sat\": False, \"model\": None, \"stats\": {...}}`.\n"
            "   - Must solve structured benchmarks (12-Queens, hidden 4-clique behind 25 free vars, Tseitin parity UNSAT, "
            "PHP(5,4) UNSAT, random 3-SAT) quickly (< 1s each; naive chronological DPLL times out!).\n\n"
            "2. **Incremental Backtrackable Congruence Closure (`CongruenceClosure`):**\n"
            "   - Term representation: constants/variables are `str` (e.g. `\"a\"`), function applications are tuples "
            "`(func_name: str, arg1, arg2, ...)` (e.g. `(\"f\", \"a\")`, `(\"g\", \"a\", (\"f\", \"b\"))`).\n"
            "   - Methods:\n"
            "     - `add_term(self, term) -> None`: registers `term` and recursively all subterms.\n"
            "     - `push(self) -> None` / `pop(self) -> None`: incremental backtracking of asserted equalities and "
            "disequalities (raise `IndexError` or `ValueError` on popping empty stack).\n"
            "     - `assert_eq(self, t1, t2, reason_id: Any = None) -> list[Any] | None`: asserts `t1 == t2` tagged with "
            "`reason_id` (default `(t1, t2)` if `None`), propagates all congruences to fixed point. If any previously asserted "
            "disequality `u != v` is now violated (`find(u) == find(v)`), returns a **minimal/proof-relevant** conflict list of "
            "`reason_id`s (relevant equality reasons proving `u == v` PLUS the violated disequality's `reason_id`); else `None`.\n"
            "     - `assert_neq(self, t1, t2, reason_id: Any = None) -> list[Any] | None`: asserts `t1 != t2` tagged with "
            "`reason_id` (default `(\"neq\", t1, t2)` if `None`). If `t1` and `t2` are already equal, returns conflict list of "
            "proof-relevant equality `reason_id`s plus this `reason_id`; else `None`.\n"
            "     - `are_equal(self, t1, t2) -> bool`: returns `True` iff `t1` and `t2` are currently congruent.\n"
            "     - `explain(self, t1, t2) -> list[Any]`: returns a proof-relevant subset of currently asserted equality "
            "`reason_id`s that logically entails `t1 == t2` (returns `[]` if `t1 == t2` syntactically; raises `ValueError` if not equal). "
            "MUST NOT dump unrelated noise equalities — hidden tests replay ONLY the returned reasons and assert unrelated equalities are excluded!\n\n"
            "3. **Full `CDCL(T)` EUF SMT Solver:**\n"
            "   `solve_euf(formula: list[list[tuple]]) -> dict[str, Any]`\n"
            "   - Input `formula`: CNF list of clauses; each clause is a list of SMT literals:\n"
            "     - `(\"prop\", name: str, polarity: bool)` — propositional boolean atom\n"
            "     - `(\"eq\", t1, t2)` — term equality `t1 = t2`\n"
            "     - `(\"neq\", t1, t2)` — term disequality `t1 != t2`\n"
            "   - Returns:\n"
            "     - SAT: `{\"sat\": True, \"bool_model\": dict[str, bool], \"term_values\": dict[Any, int], \"stats\": {\"decisions\": int, \"conflicts\": int, \"theory_conflicts\": int, \"learned\": int}}`\n"
            "       where `term_values` maps EVERY term and subterm appearing in `formula` to an integer equivalence-class ID "
            "such that congruence holds (`val(a_i)==val(b_i) => val(f(a))==val(f(b))`) and every clause in `formula` is satisfied!\n"
            "     - UNSAT: `{\"sat\": False, \"bool_model\": None, \"term_values\": None, \"stats\": {...}}`.\n"
            "   - Must learn theory conflict clauses from `CongruenceClosure` explanations (excluding unrelated equalities/booleans) "
            "so search prunes exponentially large unrelated boolean/equality noise cleanly!"
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import cdcl_euf_smt as smt
            r = smt.solve_sat(3, [[1, 2], [-1, 3], [-2, -3], [1, -3]])
            assert r["sat"] is True
            m = r["model"]
            assert all(any((m[abs(l)] if l > 0 else not m[abs(l)]) for l in cl) for cl in [[1, 2], [-1, 3], [-2, -3], [1, -3]])
            cc = smt.CongruenceClosure()
            cc.assert_eq("a", "b", "r1")
            assert cc.are_equal(("f", "a"), ("f", "b")) is True
            e = smt.solve_euf([[("eq", "a", "b")], [("neq", ("f", "a"), ("f", "b"))]])
            assert e["sat"] is False
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("sat_basic_and_empty_clauses", textwrap.dedent("""\
                assert cdcl_euf_smt.solve_sat(2, [])["sat"] is True
                assert cdcl_euf_smt.solve_sat(2, [[]])["sat"] is False
                assert cdcl_euf_smt.solve_sat(1, [[1], [-1]])["sat"] is False
                r = cdcl_euf_smt.solve_sat(4, [[1], [-1, 2], [-2, 3], [-3, -4]])
                assert r["sat"] is True and r["model"][1] is True and r["model"][2] is True and r["model"][3] is True and r["model"][4] is False
            """)),
            ("sat_crafted_60var_3sat_sat", textwrap.dedent("""\
                rng = random.Random(202506)
                n = 60
                planted = {i: rng.choice([True, False]) for i in range(1, n + 1)}
                clauses = []
                for _ in range(255):
                    vs = rng.sample(range(1, n + 1), 3)
                    lits = [v if rng.random() < 0.5 else -v for v in vs]
                    if not any((planted[abs(l)] if l > 0 else not planted[abs(l)]) for l in lits):
                        lits[0] = -lits[0]
                    clauses.append(lits)
                r = cdcl_euf_smt.solve_sat(n, clauses)
                assert r["sat"] is True
                _verify_sat_model(n, clauses, r["model"])
            """)),
            ("sat_random_unsat_40var", textwrap.dedent("""\
                rng = random.Random(9911)
                n = 40
                clauses = []
                for _ in range(220):
                    vs = rng.sample(range(1, n + 1), 3)
                    clauses.append([v if rng.random() < 0.5 else -v for v in vs])
                t0 = time.perf_counter()
                r = cdcl_euf_smt.solve_sat(n, clauses)
                assert r["sat"] is False and (time.perf_counter() - t0) < 2.0
            """)),
            ("sat_backjump_killer_hidden_clique", textwrap.dedent("""\
                # 25 completely unrelated variables + a hidden 4-clique 3-coloring UNSAT on vars 26..37!
                # Chronological DPLL thrashes 2^25 times; 1-UIP CDCL learns the clique conflict & finishes in <0.2s.
                clauses = []
                # Dummy satisfiable clauses on vars 1..25 so solver touches them first
                for v in range(1, 25):
                    clauses.append([v, v + 1])
                # 4-clique K4 with 3 colors: var(node i in 0..3, color c in 0..2) = 26 + i*3 + c
                def cvar(i, c): return 26 + i * 3 + c
                for i in range(4):
                    clauses.append([cvar(i, 0), cvar(i, 1), cvar(i, 2)])
                    for c1 in range(3):
                        for c2 in range(c1 + 1, 3):
                            clauses.append([-cvar(i, c1), -cvar(i, c2)])
                for i in range(4):
                    for j in range(i + 1, 4):
                        for c in range(3):
                            clauses.append([-cvar(i, c), -cvar(j, c)])
                t0 = time.perf_counter()
                r = cdcl_euf_smt.solve_sat(37, clauses)
                dt = time.perf_counter() - t0
                assert r["sat"] is False and r["stats"]["learned"] > 0 and dt < 1.5
            """)),
            ("sat_nqueens_12_sat", textwrap.dedent("""\
                N = 12
                def qv(r, c): return r * N + c + 1
                clauses = []
                for r in range(N):
                    clauses.append([qv(r, c) for c in range(N)])
                    for c1 in range(N):
                        for c2 in range(c1 + 1, N):
                            clauses.append([-qv(r, c1), -qv(r, c2)])
                for c in range(N):
                    for r1 in range(N):
                        for r2 in range(r1 + 1, N):
                            clauses.append([-qv(r1, c), -qv(r2, c)])
                for r1 in range(N):
                    for c1 in range(N):
                        for r2 in range(r1 + 1, N):
                            d = r2 - r1
                            if c1 + d < N:
                                clauses.append([-qv(r1, c1), -qv(r2, c1 + d)])
                            if c1 - d >= 0:
                                clauses.append([-qv(r1, c1), -qv(r2, c1 - d)])
                t0 = time.perf_counter()
                r = cdcl_euf_smt.solve_sat(N * N, clauses)
                dt = time.perf_counter() - t0
                assert r["sat"] is True and dt < 2.0
                _verify_sat_model(N * N, clauses, r["model"])
            """)),
            ("sat_tseitin_parity_unsat", textwrap.dedent("""\
                # Tseitin formula on 3x4 grid (12 vertices, 17 edges, odd total charge -> UNSAT)
                R, C = 3, 4
                edges = []
                adj = {i: [] for i in range(R * C)}
                for r in range(R):
                    for c in range(C):
                        u = r * C + c
                        if c + 1 < C:
                            v = r * C + (c + 1)
                            edges.append((u, v)); eid = len(edges)
                            adj[u].append(eid); adj[v].append(eid)
                        if r + 1 < R:
                            v = (r + 1) * C + c
                            edges.append((u, v)); eid = len(edges)
                            adj[u].append(eid); adj[v].append(eid)
                clauses = []
                for u in range(R * C):
                    charge = 1 if u == 0 else 0  # sum of charges = 1 (odd -> UNSAT)
                    es = adj[u]
                    k = len(es)
                    for mask in range(1 << k):
                        ones = bin(mask).count("1")
                        if (ones % 2) != charge:
                            # forbid this assignment
                            clauses.append([(-es[b] if (mask >> b) & 1 else es[b]) for b in range(k)])
                t0 = time.perf_counter()
                r = cdcl_euf_smt.solve_sat(len(edges), clauses)
                assert r["sat"] is False and (time.perf_counter() - t0) < 1.5
            """)),
            ("sat_pigeonhole_5_4_unsat", textwrap.dedent("""\
                P, H = 5, 4
                def pv(p, h): return p * H + h + 1
                clauses = []
                for p in range(P):
                    clauses.append([pv(p, h) for h in range(H)])
                for h in range(H):
                    for p1 in range(P):
                        for p2 in range(p1 + 1, P):
                            clauses.append([-pv(p1, h), -pv(p2, h)])
                t0 = time.perf_counter()
                r = cdcl_euf_smt.solve_sat(P * H, clauses)
                assert r["sat"] is False and r["stats"]["learned"] > 0 and (time.perf_counter() - t0) < 1.5
            """)),
            ("cc_basic_transitivity_and_congruence", textwrap.dedent("""\
                cc = cdcl_euf_smt.CongruenceClosure()
                cc.add_term(("g", "a", "c"))
                cc.add_term(("g", "b", "d"))
                assert cc.are_equal(("g", "a", "c"), ("g", "b", "d")) is False
                assert cc.assert_eq("a", "b", "e1") is None
                assert cc.are_equal(("g", "a", "c"), ("g", "b", "d")) is False
                assert cc.assert_eq("c", "d", "e2") is None
                assert cc.are_equal(("g", "a", "c"), ("g", "b", "d")) is True
            """)),
            ("cc_f3_f5_gcd_chain", textwrap.dedent("""\
                # Classic congruence closure benchmark: f^3(a) = a AND f^5(a) = a => f(a) = a
                def fn(k, x):
                    t = x
                    for _ in range(k):
                        t = ("f", t)
                    return t
                cc = cdcl_euf_smt.CongruenceClosure()
                assert cc.assert_eq(fn(3, "a"), "a", "r3") is None
                assert cc.assert_eq(fn(5, "a"), "a", "r5") is None
                assert cc.are_equal(("f", "a"), "a") is True
                exp = cc.explain(("f", "a"), "a")
                assert set(exp) == {"r3", "r5"}
            """)),
            ("cc_deep_nested_congruence_cascade", textwrap.dedent("""\
                cc = cdcl_euf_smt.CongruenceClosure()
                t_lhs = ("h", ("g", ("f", "b"), "a"))
                t_rhs = "e"
                cc.add_term(t_lhs); cc.add_term(t_rhs)
                cc.assert_eq("a", "b", "r1")
                cc.assert_eq(("f", "a"), "c", "r2")
                cc.assert_eq(("g", "c", "b"), "d", "r3")
                cc.assert_eq(("h", "d"), "e", "r4")
                assert cc.are_equal(t_lhs, t_rhs) is True
                assert set(cc.explain(t_lhs, t_rhs)) == {"r1", "r2", "r3", "r4"}
            """)),
            ("cc_push_pop_backtracking", textwrap.dedent("""\
                cc = cdcl_euf_smt.CongruenceClosure()
                cc.add_term(("f", "a")); cc.add_term(("f", "b")); cc.add_term(("f", "c"))
                cc.assert_eq("a", "b", "base")
                cc.push()
                cc.assert_eq("b", "c", "tmp")
                assert cc.are_equal(("f", "a"), ("f", "c")) is True
                cc.pop()
                assert cc.are_equal(("f", "a"), ("f", "c")) is False
                assert cc.are_equal(("f", "a"), ("f", "b")) is True
                assert cc.assert_neq(("f", "a"), ("f", "c"), "neq_ac") is None
            """)),
            ("cc_nested_push_pop_levels", textwrap.dedent("""\
                cc = cdcl_euf_smt.CongruenceClosure()
                cc.push()
                cc.assert_eq("x", "y", "l1")
                cc.push()
                cc.assert_eq(("f", "y"), "z", "l2")
                cc.push()
                conflict = cc.assert_neq(("f", "x"), "z", "l3")
                assert conflict is not None and "l3" in conflict
                cc.pop()
                assert cc.are_equal(("f", "x"), "z") is True
                cc.pop()
                assert cc.are_equal(("f", "x"), "z") is False
                assert cc.are_equal("x", "y") is True
                cc.pop()
                assert cc.are_equal("x", "y") is False
                assert _raises((IndexError, ValueError), cc.pop)
            """)),
            ("cc_explain_minimal_excludes_noise", textwrap.dedent("""\
                cc = cdcl_euf_smt.CongruenceClosure()
                all_eqs = {}
                # 15 unrelated noise equalities
                for i in range(15):
                    rid = f"noise_{i}"
                    pair = (f"u{i}", f"v{i}")
                    all_eqs[rid] = pair
                    cc.assert_eq(pair[0], pair[1], rid)
                # Real 3-step congruence proof for f(a) == f(d)
                chain = [("r1", "a", "b"), ("r2", "b", "c"), ("r3", "c", "d")]
                for rid, x, y in chain:
                    all_eqs[rid] = (x, y)
                    cc.assert_eq(x, y, rid)
                cc.add_term(("f", "a")); cc.add_term(("f", "d"))
                assert cc.are_equal(("f", "a"), ("f", "d")) is True
                exp = cc.explain(("f", "a"), ("f", "d"))
                assert len(exp) > 0
                assert all(not str(r).startswith("noise_") for r in exp)
                # Independent replay of ONLY returned reasons must still prove f(a) == f(d)
                cc2 = cdcl_euf_smt.CongruenceClosure()
                for rid in exp:
                    x, y = all_eqs[rid]
                    cc2.assert_eq(x, y, rid)
                assert cc2.are_equal(("f", "a"), ("f", "d")) is True
            """)),
            ("cc_conflict_explanation_valid_and_relevant", textwrap.dedent("""\
                cc = cdcl_euf_smt.CongruenceClosure()
                eqs = {}
                for i in range(10):
                    rid = f"junk_{i}"
                    eqs[rid] = (f"j{i}", f"k{i}")
                    cc.assert_eq(f"j{i}", f"k{i}", rid)
                eqs["e1"] = ("a", "b"); cc.assert_eq("a", "b", "e1")
                eqs["e2"] = (("f", "b"), "c"); cc.assert_eq(("f", "b"), "c", "e2")
                conflict = cc.assert_neq(("f", "a"), "c", "d1")
                assert conflict is not None
                assert "d1" in conflict
                assert all(not str(r).startswith("junk_") for r in conflict)
                # Replay conflict reasons in fresh CC -> must trigger conflict!
                cc2 = cdcl_euf_smt.CongruenceClosure()
                for r in conflict:
                    if r != "d1":
                        x, y = eqs[r]
                        cc2.assert_eq(x, y, r)
                assert cc2.assert_neq(("f", "a"), "c", "d1") is not None
            """)),
            ("euf_sat_simple_and_model_congruent", textwrap.dedent("""\
                formula = [
                    [("eq", "a", "b")],
                    [("eq", ("f", "a"), "c")],
                    [("neq", "c", "d")],
                    [("prop", "p", True), ("eq", "b", "d")],
                ]
                r = cdcl_euf_smt.solve_euf(formula)
                assert r["sat"] is True
                _verify_euf_model(formula, r["bool_model"], r["term_values"])
            """)),
            ("euf_unsat_congruence_contradiction", textwrap.dedent("""\
                formula = [
                    [("eq", "a", "b")],
                    [("eq", ("f", "a"), "x")],
                    [("eq", ("f", "b"), "y")],
                    [("neq", "x", "y")],
                ]
                r = cdcl_euf_smt.solve_euf(formula)
                assert r["sat"] is False and r["stats"]["theory_conflicts"] >= 1
            """)),
            ("euf_unsat_f3_f5_with_bool", textwrap.dedent("""\
                f1 = ("f", "a")
                f3 = ("f", ("f", ("f", "a")))
                f5 = ("f", ("f", f3))
                formula = [
                    [("eq", f3, "a")],
                    [("eq", f5, "a")],
                    [("neq", f1, "a"), ("prop", "escape", True)],
                    [("prop", "escape", False)],
                ]
                r = cdcl_euf_smt.solve_euf(formula)
                assert r["sat"] is False
            """)),
            ("euf_boolean_case_split_diamond_unsat", textwrap.dedent("""\
                formula = [
                    [("eq", "a", "b"), ("eq", "a", "c")],
                    [("eq", "b", "d")],
                    [("eq", "c", "d")],
                    [("neq", ("f", ("g", "a")), ("f", ("g", "d")))],
                ]
                r = cdcl_euf_smt.solve_euf(formula)
                assert r["sat"] is False
            """)),
            ("euf_boolean_forced_branch_sat", textwrap.dedent("""\
                # 6 chained diamonds where upper branch y_i is poisoned by f(y_i) != f(x_i)
                formula = []
                for i in range(6):
                    x0, x1 = f"x{i}", f"x{i+1}"
                    y, z = f"y{i}", f"z{i}"
                    formula.append([("eq", x0, y), ("eq", x0, z)])
                    formula.append([("eq", y, x1), ("eq", z, x1)])
                    formula.append([("neq", ("f", y), ("f", x0))])  # poisons x0 == y!
                    formula.append([("eq", z, x1)])
                formula.append([("eq", ("f", "x0"), ("f", "x6"))])
                r = cdcl_euf_smt.solve_euf(formula)
                assert r["sat"] is True
                _verify_euf_model(formula, r["bool_model"], r["term_values"])
            """)),
            ("euf_noise_pruning_theory_lemmas_perf", textwrap.dedent("""\
                # 18 unrelated boolean/equality choices + 3-diamond EUF UNSAT core!
                # Without minimal explain() + theory-learned clauses, explores 2^18 * 8 branches and times out.
                # With real CDCL(T) + minimal explain(), solves in < 0.3s!
                formula = []
                for i in range(18):
                    formula.append([("prop", f"noise_p{i}", True), ("eq", f"nu{i}", f"nv{i}")])
                for i in range(3):
                    x0, x1 = f"dx{i}", f"dx{i+1}"
                    y, z = f"dy{i}", f"dz{i}"
                    formula.append([("eq", x0, y), ("eq", x0, z)])
                    formula.append([("eq", y, x1)])
                    formula.append([("eq", z, x1)])
                formula.append([("eq", "ka", "kb")])
                formula.append([("neq", ("g", ("f", "dx0"), "ka"), ("g", ("f", "dx3"), "kb"))])
                t0 = time.perf_counter()
                r = cdcl_euf_smt.solve_euf(formula)
                dt = time.perf_counter() - t0
                assert r["sat"] is False and dt < 2.0
            """)),
        ],
    },

    # =========================================================================
    # TASK 4: dist_ledger_100k (20 hidden tests)
    # =========================================================================
    {
        "id": "dist_ledger_100k",
        "setup_fn": _seed_dist_ledger_100k,
        "context_files": [
            "docs/ARCHITECTURE.md",
            "docs/OPERATIONS_HANDBOOK.md",
            "dist_ledger/__init__.py",
            "dist_ledger/models.py",
            "dist_ledger/hlc.py",
            "dist_ledger/fencing.py",
            "dist_ledger/idempotency.py",
            "dist_ledger/compaction.py",
            "dist_ledger/outbox.py",
            "dist_ledger/dlq.py",
            "dist_ledger/currency.py",
            "dist_ledger/leases.py",
            "dist_ledger/event_store.py",
            "dist_ledger/projection.py",
            "dist_ledger/workflow.py",
            "dist_ledger/replication.py",
            "dist_ledger/audit.py",
            "dist_ledger/metrics.py",
            "dist_ledger/cluster.py",
        ],
        "output_files": [
            "dist_ledger/hlc.py",
            "dist_ledger/fencing.py",
            "dist_ledger/idempotency.py",
            "dist_ledger/compaction.py",
            "dist_ledger/outbox.py",
            "dist_ledger/dlq.py",
            "dist_ledger/currency.py",
            "dist_ledger/leases.py",
        ],
        "task": (
            "Audit the 19-file `dist_ledger` distributed event-sourced ledger package against ALL 8 Normative "
            "Invariants scattered across `docs/ARCHITECTURE.md` (Invariant Groups A and B) and "
            "`docs/OPERATIONS_HANDBOOK.md` (Invariant Groups C and D).\n"
            "Fix ALL 8 interacting production bugs across:\n"
            "- `dist_ledger/hlc.py` (Invariant A1: HLC causality, skew rejection, deterministic node_id tie-breaking)\n"
            "- `dist_ledger/fencing.py` (Invariant A2: monotonic fencing guard rejecting `<`, allowing `==`)\n"
            "- `dist_ledger/idempotency.py` (Invariant B1: tenant-scoped 2-phase idempotency replay & abort cleanup)\n"
            "- `dist_ledger/compaction.py` (Invariant B2: tombstone-preserving snapshots & strict `>` replay boundary)\n"
            "- `dist_ledger/outbox.py` (Invariant C1: at-least-once dedup & per-aggregate FIFO holdback drain)\n"
            "- `dist_ledger/dlq.py` (Invariant C2: clamped exponential backoff, poison quarantine, starvation-free queue)\n"
            "- `dist_ledger/currency.py` (Invariant D1: Largest Remainder Method split preserving exact conservation of value)\n"
            "- `dist_ledger/leases.py` (Invariant D2: strictly monotonic fence tokens & safe non-expired lease renewal)\n"
            "Python 3.12 stdlib ONLY. Preserve all public class/function/exception names and signatures."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            from decimal import Decimal
            sys.path.insert(0, os.getcwd())
            from dist_ledger import DistributedLedgerCluster
            cl = DistributedLedgerCluster("node-a")
            lease = cl.acquire_lease("shard-1", "worker-1", now_ms=1000, ttl_ms=5000)
            cl.transfer(
                tenant_id="t1", idempotency_key="k1", resource_id="shard-1",
                fence_token=lease.fence_token, from_account="funding", to_account="cash",
                amount="100.00", currency="USD", now_ms=1010,
            )
            assert cl.balance("cash", "USD") == Decimal("100.00")
            assert cl.audit_zero_sum()["USD"] == Decimal("0.00")
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("hlc_local_tick_monotonic", textwrap.dedent("""\
                from dist_ledger.hlc import HybridLogicalClock, compare_hlc
                c = HybridLogicalClock("n1")
                t1 = c.tick(1000)
                t2 = c.tick(1000)
                t3 = c.tick(995)   # local clock went backward
                t4 = c.tick(1005)
                assert compare_hlc(t1, t2) < 0 and compare_hlc(t2, t3) < 0 and compare_hlc(t3, t4) < 0
                assert (t1.physical_ms, t1.logical) == (1000, 0)
                assert (t2.physical_ms, t2.logical) == (1000, 1)
                assert (t3.physical_ms, t3.logical) == (1000, 2)
                assert (t4.physical_ms, t4.logical) == (1005, 0)
            """)),
            ("hlc_receive_no_causality_inversion", textwrap.dedent("""\
                from dist_ledger.hlc import HybridLogicalClock, compare_hlc
                from dist_ledger.models import HLCTimestamp
                c = HybridLogicalClock("node-b")
                c.tick(1000)
                remote = HLCTimestamp(physical_ms=1050, logical=7, node_id="node-a")
                merged = c.receive(remote, now_ms=1010)
                assert merged.physical_ms == 1050 and merged.logical == 8
                assert compare_hlc(remote, merged) < 0
            """)),
            ("hlc_tiebreak_node_id_and_partition_merge", textwrap.dedent("""\
                from dist_ledger.hlc import compare_hlc
                from dist_ledger.models import Event, HLCTimestamp
                from dist_ledger.replication import merge_partition_logs
                ha = HLCTimestamp(5000, 2, "node-a")
                hb = HLCTimestamp(5000, 2, "node-b")
                assert compare_hlc(ha, hb) < 0 and compare_hlc(hb, ha) > 0
                e1 = Event(1, "EV-2", "t1", "a1", 1, "TRANSFER", hb, 1, {})
                e2 = Event(1, "EV-1", "t1", "a1", 1, "TRANSFER", ha, 1, {})
                merged1 = merge_partition_logs([e1], [e2])
                merged2 = merge_partition_logs([e2], [e1])
                assert [e.event_id for e in merged1] == ["EV-1", "EV-2"]
                assert [e.event_id for e in merged2] == ["EV-1", "EV-2"]
            """)),
            ("hlc_rejects_excessive_clock_skew", textwrap.dedent("""\
                from dist_ledger.hlc import ClockSkewError, HybridLogicalClock
                from dist_ledger.models import HLCTimestamp
                c = HybridLogicalClock("n1", max_drift_ms=5000)
                c.tick(1000)
                bad = HLCTimestamp(physical_ms=7000, logical=0, node_id="n2")
                assert _raises(ClockSkewError, c.receive, bad, 1000)
                assert c.current().physical_ms == 1000
            """)),
            ("fencing_rejects_stale_leader_token", textwrap.dedent("""\
                from dist_ledger.fencing import FencingGuard, StaleFenceError
                fg = FencingGuard()
                fg.validate_write("shard-1", 1)
                fg.validate_write("shard-1", 2)
                assert _raises(StaleFenceError, fg.validate_write, "shard-1", 1)
                assert fg.highest_token("shard-1") == 2
            """)),
            ("fencing_allows_same_leader_multiple_writes", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster
                cl = DistributedLedgerCluster()
                l1 = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                cl.transfer(tenant_id="t1", idempotency_key="k1", resource_id="s1", fence_token=l1.fence_token,
                            from_account="src", to_account="dst", amount="10.00", currency="USD", now_ms=110)
                cl.transfer(tenant_id="t1", idempotency_key="k2", resource_id="s1", fence_token=l1.fence_token,
                            from_account="src", to_account="dst", amount="20.00", currency="USD", now_ms=120)
                assert cl.balance("dst", "USD") == Decimal("30.00")
            """)),
            ("lease_acquire_monotonic_fence_tokens", textwrap.dedent("""\
                from dist_ledger.leases import LeaseHeldError, LeaseManager
                lm = LeaseManager()
                l1 = lm.acquire("s1", "w1", now_ms=1000, ttl_ms=500)
                assert _raises(LeaseHeldError, lm.acquire, "s1", "w2", 1499, 500)
                l2 = lm.acquire("s1", "w2", now_ms=1500, ttl_ms=500)
                assert l2.fence_token > l1.fence_token
                l3 = lm.acquire("s1", "w1", now_ms=2500, ttl_ms=500)
                assert l3.fence_token > l2.fence_token
            """)),
            ("lease_renew_rejects_expired_and_stolen_split_brain", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster, LeaseExpiredError, StaleFenceError
                cl = DistributedLedgerCluster()
                l1 = cl.acquire_lease("s1", "w1", now_ms=1000, ttl_ms=500)
                # w1 renews validly before expiry
                l1 = cl.renew_lease("s1", "w1", l1.fence_token, now_ms=1400, ttl_ms=500)
                assert l1.expires_at_ms == 1900
                # w1 pauses past 1900; w2 acquires lease at 2000
                l2 = cl.acquire_lease("s1", "w2", now_ms=2000, ttl_ms=500)
                assert l2.fence_token > l1.fence_token
                # w1 attempts to renew expired/stolen lease -> MUST raise LeaseExpiredError!
                assert _raises(LeaseExpiredError, cl.renew_lease, "s1", "w1", l1.fence_token, 2100, 500)
                # w2 writes with l2.fence_token; w1's stale write with l1.fence_token MUST fail with StaleFenceError!
                cl.transfer(tenant_id="t1", idempotency_key="w2-k1", resource_id="s1", fence_token=l2.fence_token,
                            from_account="a", to_account="b", amount="50.00", currency="USD", now_ms=2150)
                assert _raises(
                    StaleFenceError,
                    cl.transfer,
                    tenant_id="t1", idempotency_key="w1-stale", resource_id="s1", fence_token=l1.fence_token,
                    from_account="a", to_account="b", amount="50.00", currency="USD", now_ms=2160,
                )
                assert cl.balance("b", "USD") == Decimal("50.00")
            """)),
            ("idem_cross_tenant_isolation", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster
                cl = DistributedLedgerCluster()
                l = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                cl.transfer(tenant_id="t1", idempotency_key="shared-key", resource_id="s1", fence_token=l.fence_token,
                            from_account="a1", to_account="b1", amount="10.00", currency="USD", now_ms=110)
                cl.transfer(tenant_id="t2", idempotency_key="shared-key", resource_id="s1", fence_token=l.fence_token,
                            from_account="a2", to_account="b2", amount="77.00", currency="EUR", now_ms=120)
                assert cl.balance("b1", "USD") == Decimal("10.00")
                assert cl.balance("b2", "EUR") == Decimal("77.00")
            """)),
            ("idem_retry_after_commit_no_double_charge", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster
                cl = DistributedLedgerCluster()
                l = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                e1 = cl.transfer(tenant_id="t1", idempotency_key="pay-1", resource_id="s1", fence_token=l.fence_token,
                                 from_account="cust", to_account="merch", amount="45.00", currency="USD", now_ms=110)
                e2 = cl.transfer(tenant_id="t1", idempotency_key="pay-1", resource_id="s1", fence_token=l.fence_token,
                                 from_account="cust", to_account="merch", amount="45.00", currency="USD", now_ms=120)
                assert e1.event_id == e2.event_id
                assert cl.balance("merch", "USD") == Decimal("45.00")
                assert len(cl.store.events) == 1
            """)),
            ("idem_conflict_different_payload_raises", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster, IdempotencyConflictError
                cl = DistributedLedgerCluster()
                l = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                cl.transfer(tenant_id="t1", idempotency_key="k1", resource_id="s1", fence_token=l.fence_token,
                            from_account="a", to_account="b", amount="10.00", currency="USD", now_ms=110)
                assert _raises(
                    IdempotencyConflictError,
                    cl.transfer,
                    tenant_id="t1", idempotency_key="k1", resource_id="s1", fence_token=l.fence_token,
                    from_account="a", to_account="b", amount="99.00", currency="USD", now_ms=120,
                )
            """)),
            ("idem_failed_attempt_clears_reservation", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster, StaleFenceError
                cl = DistributedLedgerCluster()
                l1 = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=100)
                l2 = cl.acquire_lease("s1", "w2", now_ms=250, ttl_ms=500)
                cl.transfer(tenant_id="t1", idempotency_key="seed", resource_id="s1", fence_token=l2.fence_token,
                            from_account="src", to_account="dst", amount="1.00", currency="USD", now_ms=260)
                # Fails with StaleFenceError using l1; must clean up reservation so retry with l2 succeeds!
                assert _raises(
                    StaleFenceError,
                    cl.transfer,
                    tenant_id="t1", idempotency_key="retryable", resource_id="s1", fence_token=l1.fence_token,
                    from_account="src", to_account="dst", amount="25.00", currency="USD", now_ms=270,
                )
                ev = cl.transfer(tenant_id="t1", idempotency_key="retryable", resource_id="s1", fence_token=l2.fence_token,
                                 from_account="src", to_account="dst", amount="25.00", currency="USD", now_ms=280)
                assert ev.seq == 2 and cl.balance("dst", "USD") == Decimal("26.00")
            """)),
            ("compaction_preserves_tombstones_no_resurrection", textwrap.dedent("""\
                from dist_ledger import AccountClosedError, DistributedLedgerCluster
                cl = DistributedLedgerCluster()
                l = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                cl.transfer(tenant_id="t1", idempotency_key="k1", resource_id="s1", fence_token=l.fence_token,
                            from_account="src", to_account="acct-dead", amount="10.00", currency="USD", now_ms=110)
                cl.close_account(tenant_id="t1", resource_id="s1", fence_token=l.fence_token,
                                 account_id="acct-dead", now_ms=120)
                snap = cl.snapshot_and_compact()
                assert "acct-dead" in snap.tombstones
                assert len(cl.store.events) == 0
                cl.rebuild_from_snapshot()
                assert cl.projection.is_closed("acct-dead") is True
                assert cl.balance("acct-dead", "USD") == Decimal("10.00")
                assert _raises(
                    AccountClosedError,
                    cl.transfer,
                    tenant_id="t1", idempotency_key="k2", resource_id="s1", fence_token=l.fence_token,
                    from_account="src", to_account="acct-dead", amount="5.00", currency="USD", now_ms=130,
                )
            """)),
            ("compaction_boundary_no_double_apply", textwrap.dedent("""\
                from dist_ledger import CompactionManager, DistributedLedgerCluster
                cl = DistributedLedgerCluster()
                l = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                cl.transfer(tenant_id="t1", idempotency_key="k1", resource_id="s1", fence_token=l.fence_token,
                            from_account="src", to_account="dst", amount="100.00", currency="USD", now_ms=110)
                cl.transfer(tenant_id="t1", idempotency_key="k2", resource_id="s1", fence_token=l.fence_token,
                            from_account="src", to_account="dst", amount="50.00", currency="USD", now_ms=120)
                # Snapshot at seq=2 WITHOUT compacting events yet; then append seq=3 and rebuild!
                snap = cl.compaction.create_snapshot(cl.projection, up_to_seq=2)
                cl.transfer(tenant_id="t1", idempotency_key="k3", resource_id="s1", fence_token=l.fence_token,
                            from_account="src", to_account="dst", amount="25.00", currency="USD", now_ms=130)
                rebuilt = CompactionManager().rebuild_projection(snap, cl.store.events)
                assert rebuilt.balance("dst", "USD") == Decimal("175.00")
                assert rebuilt.balance("src", "USD") == Decimal("-175.00")
            """)),
            ("outbox_out_of_order_fifo_holdback_and_isolation", textwrap.dedent("""\
                from dist_ledger.models import Event, HLCTimestamp, OutboxMessage
                from dist_ledger.outbox import OutboxRelay
                seen = []
                relay = OutboxRelay(lambda ev: seen.append((ev.aggregate_id, ev.agg_seq)))
                def mk(agg, aseq, seq):
                    ev = Event(seq, f"E{seq}", "t1", agg, aseq, "TRANSFER", HLCTimestamp(seq, 0, "n"), 1, {})
                    return OutboxMessage(f"M{seq}", agg, aseq, seq * 10, ev)
                # Deliver agg A seq 3, agg B seq 1, agg A seq 1 -> A#1 and B#1 apply; A#3 stays buffered!
                n1 = relay.deliver_batch([mk("A", 3, 3), mk("B", 1, 10), mk("A", 1, 1)])
                assert n1 == 2 and seen == [("B", 1), ("A", 1)] and relay.pending_count("A") == 1
                # Now deliver A#2 -> drains A#2 and A#3 in strict FIFO order!
                n2 = relay.deliver_batch([mk("A", 2, 2)])
                assert n2 == 2 and seen == [("B", 1), ("A", 1), ("A", 2), ("A", 3)] and relay.pending_count("A") == 0
            """)),
            ("outbox_at_least_once_dedup", textwrap.dedent("""\
                from dist_ledger import DistributedLedgerCluster
                cl = DistributedLedgerCluster()
                l = cl.acquire_lease("s1", "w1", now_ms=100, ttl_ms=5000)
                cl.transfer(tenant_id="t1", idempotency_key="k1", resource_id="s1", fence_token=l.fence_token,
                            from_account="src", to_account="dst", amount="10.00", currency="USD", now_ms=110)
                cl.transfer(tenant_id="t1", idempotency_key="k2", resource_id="s1", fence_token=l.fence_token,
                            from_account="src", to_account="dst", amount="20.00", currency="USD", now_ms=120)
                m1, m2 = cl.workflow.outbox_buffer
                # Out-of-order + duplicate redelivery
                applied = cl.outbox.deliver_batch([m2, m1, m1, m2])
                assert applied == 2
                assert cl.outbox.duplicates_dropped >= 2
                assert cl.replica_projection.balance("dst", "USD") == Decimal("30.00")
            """)),
            ("dlq_backoff_clamped_no_overflow", textwrap.dedent("""\
                from dist_ledger.dlq import DeadLetterQueue
                dlq = DeadLetterQueue(base_backoff_ms=100, max_backoff_ms=60_000, max_attempts=5)
                assert dlq.compute_backoff_ms(1) == 200
                assert dlq.compute_backoff_ms(2) == 400
                assert dlq.compute_backoff_ms(10) == 60_000
                assert dlq.compute_backoff_ms(500) == 60_000
                assert dlq.compute_backoff_ms(10_000) == 60_000
            """)),
            ("dlq_quarantines_poison_no_starvation", textwrap.dedent("""\
                from dist_ledger.dlq import DeadLetterQueue
                dlq = DeadLetterQueue(base_backoff_ms=10, max_backoff_ms=100, max_attempts=3)
                dlq.enqueue("poison-1", {"bad": True}, now_ms=0)
                dlq.enqueue("good-1", {"bad": False}, now_ms=0)
                dlq.enqueue("good-2", {"bad": False}, now_ms=0)
                def handler(item):
                    return not item.payload["bad"]
                # First pass at t=0: poison-1 fails (att=1, backoff=20), good-1 & good-2 MUST succeed immediately!
                s1 = dlq.process_due(0, handler, max_items=3)
                assert s1["succeeded"] == 2 and s1["failed"] == 1
                assert [it.item_id for it in dlq.delivered] == ["good-1", "good-2"]
                # Retry poison-1 twice more until max_attempts=3 -> quarantined!
                s2 = dlq.process_due(100, handler, max_items=5)
                assert s2["quarantined"] == 0 and len(dlq.poison) == 0
                s3 = dlq.process_due(500, handler, max_items=5)
                assert s3["quarantined"] == 1 and len(dlq.poison) == 1
                assert dlq.poison[0].item_id == "poison-1" and dlq.poison[0].status == "poison"
                assert len(dlq.queue) == 0
            """)),
            ("currency_split_largest_remainder_conservation", textwrap.dedent("""\
                from dist_ledger.currency import split_amount
                # $100.00 split equally 3 ways -> alphabetical tie-break gives extra cent to "a"!
                s1 = split_amount("100.00", [("c", 1), ("a", 1), ("b", 1)], "USD")
                assert s1 == {"a": Decimal("33.34"), "b": Decimal("33.33"), "c": Decimal("33.33")}
                assert sum(s1.values()) == Decimal("100.00")
                # $0.05 split equally 3 ways -> 0.02, 0.02, 0.01 (NOT 0.06!)
                s2 = split_amount("0.05", [("r3", 1), ("r1", 1), ("r2", 1)], "USD")
                assert s2 == {"r1": Decimal("0.02"), "r2": Decimal("0.02"), "r3": Decimal("0.01")}
                assert sum(s2.values()) == Decimal("0.05")
                # Non-equal remainders: 100 JPY split [1, 2, 4] -> exact 14.2857, 28.5714, 57.1428 -> floor 14,28,57 (sum 99), rem 0.5714 wins!
                s3 = split_amount("100", [("x", 1), ("y", 2), ("z", 4)], "JPY")
                assert s3 == {"x": Decimal("14"), "y": Decimal("29"), "z": Decimal("57")}
                assert sum(s3.values()) == Decimal("100")
                # 3-decimal KWD
                s4 = split_amount("1.000", [("b", 1), ("a", 1), ("c", 1)], "KWD")
                assert s4 == {"a": Decimal("0.334"), "b": Decimal("0.333"), "c": Decimal("0.333")}
                assert sum(s4.values()) == Decimal("1.000")
            """)),
            ("end_to_end_cluster_split_compact_outbox_audit", textwrap.dedent("""\
                from dist_ledger import AccountClosedError, DistributedLedgerCluster, StaleFenceError
                cl = DistributedLedgerCluster("node-primary")
                l1 = cl.acquire_lease("shard-main", "w1", now_ms=1000, ttl_ms=1000)
                cl.split_transfer(
                    tenant_id="acme", idempotency_key="payout-1", resource_id="shard-main",
                    fence_token=l1.fence_token, from_account="treasury",
                    recipients=[("vendor_c", 1), ("vendor_a", 1), ("vendor_b", 1)],
                    total_amount="100.00", currency="USD", now_ms=1100,
                )
                # Idempotent replay must not double-pay
                cl.split_transfer(
                    tenant_id="acme", idempotency_key="payout-1", resource_id="shard-main",
                    fence_token=l1.fence_token, from_account="treasury",
                    recipients=[("vendor_c", 1), ("vendor_a", 1), ("vendor_b", 1)],
                    total_amount="100.00", currency="USD", now_ms=1150,
                )
                cl.close_account(tenant_id="acme", resource_id="shard-main", fence_token=l1.fence_token,
                                 account_id="vendor_c", now_ms=1200)
                cl.snapshot_and_compact()
                cl.rebuild_from_snapshot()
                # Lease expiry + takeover by w2
                l2 = cl.acquire_lease("shard-main", "w2", now_ms=2500, ttl_ms=1000)
                assert l2.fence_token > l1.fence_token
                cl.transfer(tenant_id="acme", idempotency_key="bonus-1", resource_id="shard-main",
                            fence_token=l2.fence_token, from_account="treasury", to_account="vendor_a",
                            amount="10.00", currency="USD", now_ms=2600)
                # Stale w1 rejected; closed vendor_c rejected
                assert _raises(StaleFenceError, cl.transfer, tenant_id="acme", idempotency_key="bad-1",
                               resource_id="shard-main", fence_token=l1.fence_token, from_account="treasury",
                               to_account="vendor_b", amount="1.00", currency="USD", now_ms=2610)
                assert _raises(AccountClosedError, cl.transfer, tenant_id="acme", idempotency_key="bad-2",
                               resource_id="shard-main", fence_token=l2.fence_token, from_account="treasury",
                               to_account="vendor_c", amount="1.00", currency="USD", now_ms=2620)
                # Deliver outbox out-of-order + duplicated (treasury#2 before treasury#1, then vendor_c#1 twice)
                m_split, m_close, m_bonus = cl.workflow.outbox_buffer
                cl.outbox.deliver_batch([m_bonus, m_split, m_split, m_bonus, m_close, m_close])
                assert cl.balance("vendor_a", "USD") == Decimal("43.34")
                assert cl.balance("vendor_b", "USD") == Decimal("33.33")
                assert cl.balance("vendor_c", "USD") == Decimal("33.33")
                assert cl.balance("treasury", "USD") == Decimal("-110.00")
                assert cl.audit_zero_sum()["USD"] == Decimal("0.00")
                assert cl.replica_projection.balance("vendor_a", "USD") == Decimal("43.34")
                assert cl.replica_projection.is_closed("vendor_c") is True
            """)),
        ],
    },
]


# ---------------------------------------------------------------------------
# Hidden Grader Driver (with independent SSA, SAT, and EUF verifiers)
# ---------------------------------------------------------------------------

_GRADER_HELPERS = textwrap.dedent("""\
    import ast, inspect, json, os, random, sys, tempfile, time
    from datetime import datetime, timezone
    from decimal import Decimal
    from pathlib import Path

    def _raises(exc_type, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except exc_type:
            return True
        except Exception:
            return False
        return False

    def _verify_sat_model(num_vars, clauses, model):
        assert isinstance(model, dict), "model must be dict"
        for v in range(1, num_vars + 1):
            assert v in model and isinstance(model[v], bool), f"missing/non-bool var {v}"
        for cl in clauses:
            assert any((model[abs(l)] if l > 0 else not model[abs(l)]) for l in cl), f"unsatisfied clause {cl}"

    def _collect_terms(term, out):
        out.add(term)
        if isinstance(term, tuple):
            for arg in term[1:]:
                _collect_terms(arg, out)

    def _verify_euf_model(formula, bool_model, term_values):
        assert isinstance(bool_model, dict) and isinstance(term_values, dict)
        terms = set()
        for cl in formula:
            for lit in cl:
                if lit[0] in ("eq", "neq"):
                    _collect_terms(lit[1], terms)
                    _collect_terms(lit[2], terms)
        for t in terms:
            assert t in term_values and isinstance(term_values[t], int), f"missing term {t} in term_values"
        # Verify congruence across all function terms in term_values
        fn_sig = {}
        for t, val in term_values.items():
            if isinstance(t, tuple) and len(t) >= 2:
                key = (t[0], tuple(term_values[a] for a in t[1:]))
                if key in fn_sig:
                    assert fn_sig[key] == val, f"congruence violated for {t}: {fn_sig[key]} != {val}"
                else:
                    fn_sig[key] = val
        # Verify every clause is satisfied
        for cl in formula:
            sat_cl = False
            for lit in cl:
                kind = lit[0]
                if kind == "prop":
                    name, pol = lit[1], lit[2]
                    if bool_model.get(name) is pol:
                        sat_cl = True; break
                elif kind == "eq":
                    if term_values[lit[1]] == term_values[lit[2]]:
                        sat_cl = True; break
                elif kind == "neq":
                    if term_values[lit[1]] != term_values[lit[2]]:
                        sat_cl = True; break
            assert sat_cl, f"unsatisfied EUF clause {cl}"

    def _check_ssa_independent(func_ir):
        entry = func_ir["entry"]
        blocks = func_ir["blocks"]
        assert entry in blocks, "entry not in blocks"
        # Compute reachable blocks from terminators
        reach = set()
        stack = [entry]
        succs_map = {}
        while stack:
            b = stack.pop()
            if b in reach:
                continue
            reach.add(b)
            term = blocks[b]["term"]
            op = term["op"]
            if op == "br":
                ss = [term["target"]]
            elif op == "cond_br":
                ss = [term["true_target"], term["false_target"]]
            elif op == "ret":
                ss = []
            else:
                raise AssertionError(f"bad term op {op}")
            succs_map[b] = ss
            for s in ss:
                if s not in reach:
                    stack.append(s)
        preds_map = {b: set() for b in reach}
        for b, ss in succs_map.items():
            for s in ss:
                preds_map[s].add(b)
        for b in reach:
            assert set(blocks[b]["succs"]) == set(succs_map[b]), f"succ mismatch at {b}"
            assert set(blocks[b]["preds"]) & reach == preds_map[b], f"pred mismatch at {b}"
        # Independent textbook dominators
        dom = {b: set(reach) for b in reach}
        dom[entry] = {entry}
        changed = True
        while changed:
            changed = False
            for b in reach:
                if b == entry:
                    continue
                ps = preds_map[b]
                new_d = {b} | (set.intersection(*(dom[p] for p in ps)) if ps else set())
                if new_d != dom[b]:
                    dom[b] = new_d
                    changed = True
        # Immediate dominators
        idom = {entry: None}
        for b in reach:
            if b == entry:
                continue
            strict = dom[b] - {b}
            cand = [d for d in strict if all((other in dom[d]) for other in strict if other != d)]
            assert len(cand) == 1
            idom[b] = cand[0]
        assert func_ir["doms"][entry] is None
        for b in reach:
            assert func_ir["doms"][b] == idom[b], f"idom mismatch at {b}: {func_ir['doms'][b]} != {idom[b]}"
        # Dominance frontiers
        df = {b: set() for b in reach}
        for b in reach:
            if len(preds_map[b]) >= 2:
                for p in preds_map[b]:
                    runner = p
                    while runner is not None and runner != idom[b]:
                        df[runner].add(b)
                        runner = idom[runner]
        for b in reach:
            assert set(func_ir["dom_frontiers"][b]) == df[b], f"DF mismatch at {b}"
        # Single static assignment + dominance of every use
        def_loc = {}
        for p in func_ir["params"]:
            assert isinstance(p, str) and p not in def_loc, f"dup param {p}"
            def_loc[p] = (entry, -2)
        for b in reach:
            for phi in blocks[b]["phis"]:
                d = phi["dest"]
                assert isinstance(d, str) and d not in def_loc, f"dup phi def {d}"
                def_loc[d] = (b, -1)
            for idx, ins in enumerate(blocks[b]["instrs"]):
                d = ins.get("dest")
                if d is not None:
                    assert isinstance(d, str) and d not in def_loc, f"dup instr def {d}"
                    def_loc[d] = (b, idx)
        def _is_var(v):
            return isinstance(v, str)
        def _check_use(v, use_b, use_idx):
            if not _is_var(v):
                return
            assert v in def_loc, f"undefined SSA var {v}"
            db, di = def_loc[v]
            if db == use_b:
                assert di < use_idx, f"use before def of {v} in {use_b}"
            else:
                assert db in dom[use_b], f"def of {v} in {db} does not dominate {use_b}"
        for b in reach:
            for phi in blocks[b]["phis"]:
                assert set(phi["sources"].keys()) == preds_map[b], f"phi preds mismatch at {b}"
                for p, val in phi["sources"].items():
                    if _is_var(val):
                        assert val in def_loc, f"undefined phi source {val}"
                        db, _ = def_loc[val]
                        assert db in dom[p], f"phi source {val} def {db} does not dominate pred {p}"
            for idx, ins in enumerate(blocks[b]["instrs"]):
                op = ins["op"]
                args = ins["args"]
                start_i = 1 if op in ("binop", "unop", "call") else 0
                for a in args[start_i:]:
                    _check_use(a, b, idx)
            term = blocks[b]["term"]
            end_idx = len(blocks[b]["instrs"])
            if term["op"] == "cond_br":
                _check_use(term["cond"], b, end_idx)
            elif term["op"] == "ret":
                _check_use(term["value"], b, end_idx)
""")


def grade_hidden(
    workdir: str,
    mod_name: str | None,
    hidden_tests: list[tuple[str, str]],
    *,
    per_test_timeout_s: int = 15,
) -> dict[str, Any]:
    """Run each hidden edge-case assertion in an isolated subprocess with its own timeout so
    a single infinite loop cannot mask passing assertions."""
    imp_line = f"import {mod_name}" if mod_name else "pass"
    # Fast import check first
    imp_driver = textwrap.dedent(f"""\
        import json, os, sys
        sys.path.insert(0, os.getcwd())
        try:
            {imp_line}
        except Exception as e:
            print(json.dumps({{"import_error": repr(e)}}))
            sys.exit(0)
        print(json.dumps({{"import_error": None}}))
    """)
    try:
        iproc = subprocess.run(
            [sys.executable, "-c", imp_driver],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=15,
        )
        iraw = iproc.stdout.strip().splitlines()[-1] if iproc.stdout.strip() else "{}"
        iparsed = json.loads(iraw)
        if iparsed.get("import_error"):
            return {
                "passed_count": 0,
                "total_count": len(hidden_tests),
                "full_pass": False,
                "failed_names": [n for n, _ in hidden_tests],
                "import_error": iparsed["import_error"],
            }
    except Exception as exc:
        return {
            "passed_count": 0,
            "total_count": len(hidden_tests),
            "full_pass": False,
            "failed_names": [f"import_runner_error({exc})"],
            "import_error": str(exc),
        }

    passed_n = 0
    failed: list[str] = []
    for name, code in hidden_tests:
        driver = (
            _GRADER_HELPERS
            + f"\nsys.path.insert(0, os.getcwd())\n{imp_line}\n"
            + code
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", driver],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=per_test_timeout_s,
            )
            if proc.returncode == 0:
                passed_n += 1
            else:
                lines = (proc.stderr or proc.stdout or "").strip().splitlines()
                err = lines[-1] if lines else f"rc={proc.returncode}"
                failed.append(f"{name}({err})")
        except subprocess.TimeoutExpired:
            failed.append(f"{name}(TIMEOUT>{per_test_timeout_s}s)")
        except Exception as exc:
            failed.append(f"{name}({type(exc).__name__}: {exc})")

    return {
        "passed_count": passed_n,
        "total_count": len(hidden_tests),
        "full_pass": passed_n == len(hidden_tests),
        "failed_names": failed,
        "import_error": None,
    }


def run_one(task_spec: dict[str, Any], preset: str) -> dict[str, Any]:
    from gvs5h_local.solver import solve_task

    with tempfile.TemporaryDirectory(prefix=f"fe_{task_spec['id']}_{preset}_") as td, \
         tempfile.TemporaryDirectory(prefix=f"smoke_{task_spec['id']}_") as smoke_td:
        if task_spec.get("setup_fn"):
            task_spec["setup_fn"](td)
        smoke_path = Path(smoke_td) / "_smoke.py"
        smoke_path.write_text(task_spec["smoke_script"], encoding="utf-8")
        # Readable copy inside workdir; verifier executes immutable copy in sibling smoke_td.
        (Path(td) / "_smoke.py").write_text(task_spec["smoke_script"], encoding="utf-8")

        res = solve_task(
            task=task_spec["task"],
            workdir=td,
            preset=preset,
            output_files=task_spec["output_files"],
            context_files=task_spec.get("context_files"),
            verify_cmd=f"PYTHONPATH=. {sys.executable} {smoke_path}",
            max_iters=2,
            timeout_s=120,
            task_id=f"fe_{task_spec['id']}_{preset}",
            on_progress=lambda m: print(f"  {m}", flush=True),
        )
        mod_name = None if task_spec.get("setup_fn") else Path(task_spec["output_files"][0]).stem
        hidden = (
            grade_hidden(td, mod_name, task_spec["hidden_tests"])
            if (res["files_written"] or task_spec.get("setup_fn"))
            else {
                "passed_count": 0,
                "total_count": len(task_spec["hidden_tests"]),
                "full_pass": False,
                "failed_names": [n for n, _ in task_spec["hidden_tests"]],
                "import_error": "no file written",
            }
        )
        ps5_events = []
        tpath = Path(res["artifact_dir"]) / "transcript.jsonl"
        if tpath.exists():
            for ln in tpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    ev = json.loads(ln)
                except Exception:
                    continue
                if ev.get("role") in ("board_coach", "board_decision", "test_board_config", "test_board_triage"):
                    ps5_events.append(ev)

        b = res.get("board") or {}
        xt = b.get("peer_cross_test") or {}
        print(
            f"  --> FRONTIER GRADE [{task_spec['id']} / {preset}]: "
            f"{hidden['passed_count']}/{hidden['total_count']} (full={hidden['full_pass']}) "
            f"failed={hidden['failed_names'][:4]} | ps5={len(ps5_events)} | "
            f"xt={xt.get('best_peer_passed', 0)}/{xt.get('best_peer_total', 0)} "
            f"r2={xt.get('round2_triggered_by_peer_tests', False)}",
            flush=True,
        )
        return {
            "task": task_spec["id"],
            "preset": preset,
            "smoke_passed": res["passed"],
            "hidden_passed": hidden["passed_count"],
            "hidden_total": hidden["total_count"],
            "hidden_full_pass": hidden["full_pass"],
            "hidden_failed": hidden["failed_names"],
            "import_error": hidden["import_error"],
            "elapsed_s": res["elapsed_s"],
            "wall_s": res["elapsed_s"],
            "calls": res["calls"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "comp_tokens": res["completion_tokens"],
            "board": res.get("board"),
            "ps5_events": ps5_events,
            "artifact_dir": res["artifact_dir"],
        }


def _cmd_list() -> None:
    print("Suite 6: Frontier Extreme Benchmark (4 tasks, 80 hidden assertions)")
    for i, t in enumerate(TASKS, 1):
        n_ctx = len(t.get("context_files") or [])
        print(
            f"  {i}. {t['id']:18s} | hidden={len(t['hidden_tests']):2d} "
            f"| outputs={len(t['output_files'])} | ctx_files={n_ctx:2d} | prompt_chars={len(t['task'])}"
        )


def _cmd_self_test(*, verbose: bool = True) -> bool:
    """Verify workspace generation, immutable smoke scripts, token budgets, and Task 4 starter failure rate."""
    all_ok = True
    total_hidden = 0
    for t in TASKS:
        total_hidden += len(t["hidden_tests"])
        with tempfile.TemporaryDirectory(prefix=f"fe_st_{t['id']}_") as td, \
             tempfile.TemporaryDirectory(prefix=f"fe_sm_{t['id']}_") as smoke_td:
            if t.get("setup_fn"):
                seeded = t["setup_fn"](td)
                assert seeded == t["output_files"], f"setup_fn outputs mismatch for {t['id']}"
            smoke_path = Path(smoke_td) / "_smoke.py"
            smoke_path.write_text(t["smoke_script"], encoding="utf-8")
            (Path(td) / "_smoke.py").write_text(t["smoke_script"], encoding="utf-8")
            # Syntax-check smoke script
            compile(t["smoke_script"], f"<smoke:{t['id']}>", "exec")
            # Syntax-check all hidden tests
            for hname, hcode in t["hidden_tests"]:
                compile(hcode, f"<hidden:{t['id']}:{hname}>", "exec")

            ctx_chars = 0
            file_count = 0
            if t.get("context_files"):
                for rel in t["context_files"]:
                    p = Path(td) / rel
                    assert p.exists(), f"Missing context file {rel}"
                    ctx_chars += len(p.read_text(encoding="utf-8"))
                file_count = sum(1 for p in Path(td).rglob("*") if p.is_file() and p.name != "_smoke.py")
            total_chars = len(t["task"]) + ctx_chars
            est_tokens = int(total_chars / 3.8)

            extra = ""
            if t["id"] == "dist_ledger_100k":
                # Check smoke passes on starter repo (happy path) while hidden tests fail hard!
                sm_proc = subprocess.run(
                    [sys.executable, str(smoke_path)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                grade = grade_hidden(td, None, t["hidden_tests"])
                extra = (
                    f" | repo_files={file_count} | starter_smoke={'PASS' if sm_proc.returncode == 0 else 'FAIL'}"
                    f" | starter_hidden={grade['passed_count']}/{grade['total_count']}"
                )
                if not (85_000 <= est_tokens <= 120_000):
                    all_ok = False
                    extra += " [WARN:TOKEN_BUDGET]"
                if grade["passed_count"] > 4:
                    all_ok = False
                    extra += " [WARN:STARTER_TOO_EASY]"
            if verbose:
                print(
                    f"  [OK] {t['id']:18s} | hidden={len(t['hidden_tests']):2d} "
                    f"| total_chars={total_chars:7d} (~{est_tokens:6d} tok){extra}"
                )
    if total_hidden != 80:
        all_ok = False
    if verbose:
        print(f"SELF-TEST SUMMARY: total_hidden={total_hidden}/80 | ok={all_ok}")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 6: Frontier Extreme Benchmark (4 tasks, 80 hidden tests)")
    parser.add_argument("presets", nargs="*", help="Presets to run (defaults to 5-preset overnight ladder)")
    parser.add_argument("--list", action="store_true", help="List tasks and exit")
    parser.add_argument("--dry-run", action="store_true", help="Verify workspaces, smoke scripts, and sizes without LLM calls")
    parser.add_argument("--self-test", action="store_true", help="Run full harness self-test without LLM calls")
    parser.add_argument("--tasks", type=str, default="", help="Comma-separated subset of task IDs to run")
    args = parser.parse_args()

    if args.list:
        _cmd_list()
        return
    if args.dry_run or args.self_test:
        ok = _cmd_self_test(verbose=True)
        sys.exit(0 if ok else 1)

    selected_ids = {s.strip() for s in args.tasks.split(",") if s.strip()} if args.tasks else None
    tasks_to_run = [t for t in TASKS if (selected_ids is None or t["id"] in selected_ids)]
    if not tasks_to_run:
        print(f"No matching tasks for --tasks={args.tasks!r}", file=sys.stderr)
        sys.exit(2)

    report: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if OUT_JSON.exists():
        try:
            report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            done_keys = {(r["task"], r["preset"]) for r in report}
        except Exception:
            report = []
            done_keys = set()

    presets_to_run = tuple(args.presets) if args.presets else DEFAULT_PRESETS
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    for preset in presets_to_run:
        for t in tasks_to_run:
            if (t["id"], preset) in done_keys:
                print(f"Skipping completed {t['id']} : {preset}", flush=True)
                continue
            print(f"\n=== {t['id']} : {preset} ===", flush=True)
            row = run_one(t, preset)
            report.append(row)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SUITE 6: FRONTIER EXTREME BENCHMARK COMPLETE ===")
    for preset in list(dict.fromkeys(r["preset"] for r in report)):
        sub = [r for r in report if r["preset"] == preset]
        hp = sum(r["hidden_passed"] for r in sub)
        ht = sum(r["hidden_total"] for r in sub)
        pf = sum(1 for r in sub if r["hidden_full_pass"])
        el = sum(r["elapsed_s"] for r in sub)
        ct = sum(r["completion_tokens"] for r in sub)
        print(
            f"  {preset:22s}: {hp}/{ht} ({100.0 * hp / max(1, ht):.1f}%) | "
            f"perf={pf}/{len(sub)} | time={el/60:.1f}m | ctok={ct/1000:.1f}K"
        )


if __name__ == "__main__":
    main()
