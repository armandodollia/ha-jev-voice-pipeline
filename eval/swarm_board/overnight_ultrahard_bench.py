"""Overnight Ultra-Hard + Long-Context Benchmark Suite (4 tasks, 80 hidden edge-case assertions).

Designed so even Swift 1.5 125B does NOT saturate at 100% and to separate:
  - 128K/256K/512K/1M large-context models vs 32K/64K small-context swarms
  - 1x 256K solo/GVS5H vs 2x 128K equal-peer 125B board vs 35B large-context GVS5H board

Tasks:
  1. repo_bugfix_70k  (20 hidden tests) — 14-file ~70K-token ledger codebase w/ 6 cross-file bugs
  2. hm_typecheck     (20 hidden tests) — Hindley-Milner Algorithm W + occurs check + ADT exhaustiveness
  3. http2_hpack      (20 hidden tests) — RFC 7541 HPACK static/dynamic table + Appendix B Huffman
  4. raft_consensus   (20 hidden tests) — Raft Figure 2 + Figure 8 commit safety + InstallSnapshot
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

os.environ["GVS5H_PRESETS_URL"] = "off"

from gvs5h_local.solver import solve_task

SCRATCH_DIR = Path(__file__).resolve().parent
OUT_JSON = SCRATCH_DIR / "overnight_ultrahard_results.json"


def _seed_repo_bugfix_70k(workdir: str) -> list[str]:
    """Create a realistic 14-file Python fintech ledger repo (~250 KB / ~68K tokens) with 6 cross-file bugs."""
    root = Path(workdir)
    pkg = root / "ledger_service"
    docs = root / "docs"
    pkg.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)

    (pkg / "__init__.py").write_text("from .api import LedgerService\n", encoding="utf-8")

    (pkg / "models.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from dataclasses import dataclass, field
        from datetime import datetime, timezone
        from decimal import Decimal
        from typing import Any

        @dataclass(frozen=True)
        class Posting:
            account_id: str
            currency: str
            amount: Decimal  # positive = debit, negative = credit

        @dataclass
        class JournalEntry:
            entry_id: str
            tenant_id: str
            idempotency_key: str
            created_at: datetime
            postings: list[Posting]
            reversed_of: str | None = None
            voided: bool = False
            metadata: dict[str, Any] = field(default_factory=dict)

        @dataclass
        class SettlementBatch:
            batch_id: str
            tenant_id: str
            account_id: str
            currency: str
            reserved_amount: Decimal
            status: str = "pending"  # pending | settled | rolled_back
    """), encoding="utf-8")

    # BUG 1: money.py uses ROUND_DOWN instead of ROUND_HALF_EVEN (Banker's rounding) required by INVARIANTS.md
    (pkg / "money.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN

        CURRENCY_EXPONENTS: dict[str, int] = {
            "USD": 2, "EUR": 2, "GBP": 2, "CAD": 2, "AUD": 2, "CHF": 2,
            "JPY": 0, "KRW": 0, "BHD": 3, "KWD": 3,
        }

        def quantize_money(amount: Decimal | str | int | float, currency: str) -> Decimal:
            ccy = currency.upper()
            if ccy not in CURRENCY_EXPONENTS:
                raise ValueError(f"Unsupported currency: {currency}")
            exp = CURRENCY_EXPONENTS[ccy]
            d = amount if isinstance(amount, Decimal) else Decimal(str(amount))
            q = Decimal("1") if exp == 0 else Decimal("1." + "0" * exp)
            return d.quantize(q, rounding=ROUND_DOWN)

        def is_zero_sum(amounts: list[Decimal]) -> bool:
            return sum(amounts, Decimal("0")) == Decimal("0")
    """), encoding="utf-8")

    # BUG 2: fx_rates.py checks `ts < quote_ts` instead of `ts <= quote_ts` (drops exact timestamp boundary)
    # and does not invert reverse pairs when only (base, quote) is stored.
    (pkg / "fx_rates.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from datetime import datetime, timezone
        from decimal import Decimal
        from .money import quantize_money

        class FXRateBook:
            def __init__(self) -> None:
                self._quotes: dict[tuple[str, str], list[tuple[datetime, Decimal]]] = {}

            def add_quote(self, base: str, quote: str, as_of: datetime, rate: Decimal | str) -> None:
                ts = as_of.astimezone(timezone.utc) if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
                key = (base.upper(), quote.upper())
                self._quotes.setdefault(key, []).append((ts, Decimal(str(rate))))
                self._quotes[key].sort(key=lambda x: x[0])

            def get_rate(self, base: str, quote: str, as_of: datetime) -> Decimal:
                b, q = base.upper(), quote.upper()
                if b == q:
                    return Decimal("1")
                ts = as_of.astimezone(timezone.utc) if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
                direct = self._quotes.get((b, q))
                if direct:
                    best = None
                    for qts, r in direct:
                        if qts < ts:
                            best = r
                    if best is not None:
                        return best
                raise KeyError(f"No FX rate for {b}/{q} at {ts.isoformat()}")

            def convert(self, amount: Decimal | str, base: str, quote: str, as_of: datetime) -> Decimal:
                rate = self.get_rate(base, quote, as_of)
                raw = Decimal(str(amount)) * rate
                return quantize_money(raw, quote)
    """), encoding="utf-8")

    # Tax rules module (interacts with money.py Banker's rounding)
    (pkg / "tax_rules.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from decimal import Decimal
        from .money import quantize_money

        TAX_RATES: dict[str, Decimal] = {
            "US-NY": Decimal("0.08875"),
            "US-CA": Decimal("0.0725"),
            "US-OR": Decimal("0.00"),
            "EU-DE": Decimal("0.19"),
            "UK-STD": Decimal("0.20"),
            "JP-STD": Decimal("0.10"),
        }

        def compute_tax(net_amount: Decimal | str, currency: str, jurisdiction: str) -> Decimal:
            if jurisdiction not in TAX_RATES:
                raise ValueError(f"Unknown jurisdiction: {jurisdiction}")
            net = quantize_money(net_amount, currency)
            return quantize_money(net * TAX_RATES[jurisdiction], currency)
    """), encoding="utf-8")

    # BUG 3: idempotency.py keys ONLY by `key`, ignoring `tenant_id` (cross-tenant collision!)
    (pkg / "idempotency.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        import hashlib
        import json
        from typing import Any

        class IdempotencyConflictError(ValueError):
            pass

        class IdempotencyStore:
            def __init__(self) -> None:
                self._records: dict[str, tuple[str, Any]] = {}

            @staticmethod
            def _fingerprint(payload: dict[str, Any]) -> str:
                raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
                return hashlib.sha256(raw).hexdigest()

            def check_or_get(self, tenant_id: str, key: str, payload: dict[str, Any]) -> tuple[bool, Any]:
                fp = self._fingerprint(payload)
                rec = self._records.get(key)
                if rec is None:
                    return False, None
                saved_fp, saved_result = rec
                if saved_fp != fp:
                    raise IdempotencyConflictError(f"Idempotency key {key!r} reused with different payload")
                return True, saved_result

            def save(self, tenant_id: str, key: str, payload: dict[str, Any], result: Any) -> None:
                fp = self._fingerprint(payload)
                self._records[key] = (fp, result)
    """), encoding="utf-8")

    # BUG 4: posting_engine.py reversal does NOT negate posting amounts (doubles instead of reversing!)
    # and does NOT reject reversing an already-voided entry!
    (pkg / "posting_engine.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from collections import defaultdict
        from datetime import datetime, timezone
        from decimal import Decimal
        from .models import JournalEntry, Posting
        from .money import quantize_money

        class UnbalancedEntryError(ValueError):
            pass

        class PostingEngine:
            def __init__(self) -> None:
                self.entries: dict[str, JournalEntry] = {}
                self._seq = 0

            def _next_id(self) -> str:
                self._seq += 1
                return f"JE-{self._seq:06d}"

            def post(
                self,
                tenant_id: str,
                idempotency_key: str,
                postings: list[Posting],
                created_at: datetime | None = None,
                reversed_of: str | None = None,
                metadata: dict | None = None,
            ) -> JournalEntry:
                if not postings:
                    raise UnbalancedEntryError("Journal entry must have at least one posting")
                by_ccy: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
                norm: list[Posting] = []
                for p in postings:
                    amt = quantize_money(p.amount, p.currency)
                    by_ccy[p.currency.upper()] += amt
                    norm.append(Posting(p.account_id, p.currency.upper(), amt))
                for ccy, tot in by_ccy.items():
                    if tot != Decimal("0"):
                        raise UnbalancedEntryError(f"Unbalanced {ccy} total: {tot}")
                ts = created_at or datetime.now(timezone.utc)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                else:
                    ts = ts.astimezone(timezone.utc)
                je = JournalEntry(
                    entry_id=self._next_id(),
                    tenant_id=tenant_id,
                    idempotency_key=idempotency_key,
                    created_at=ts,
                    postings=norm,
                    reversed_of=reversed_of,
                    metadata=dict(metadata or {}),
                )
                self.entries[je.entry_id] = je
                return je

            def reverse_entry(self, tenant_id: str, entry_id: str, idempotency_key: str, at: datetime | None = None) -> JournalEntry:
                orig = self.entries.get(entry_id)
                if orig is None or orig.tenant_id != tenant_id:
                    raise KeyError(f"Unknown entry {entry_id} for tenant {tenant_id}")
                orig.voided = True
                rev_postings = [Posting(p.account_id, p.currency, p.amount) for p in orig.postings]
                return self.post(tenant_id, idempotency_key, rev_postings, created_at=at, reversed_of=entry_id)

            def account_balance(self, tenant_id: str, account_id: str, currency: str) -> Decimal:
                ccy = currency.upper()
                total = Decimal("0")
                for je in self.entries.values():
                    if je.tenant_id != tenant_id:
                        continue
                    for p in je.postings:
                        if p.account_id == account_id and p.currency == ccy:
                            total += p.amount
                return quantize_money(total, ccy)
    """), encoding="utf-8")

    # BUG 5: reconciler.py compares local/naive dates without converting entry timestamps to UTC date
    (pkg / "reconciler.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from datetime import date, datetime, timezone
        from decimal import Decimal
        from .models import JournalEntry
        from .money import quantize_money

        def reconcile_statement(
            entries: list[JournalEntry],
            account_id: str,
            currency: str,
            external_items: list[dict],
        ) -> dict:
            \"\"\"Match ledger postings against bank statement items by (utc_date, quantized_amount).
            external_items: list of {'ref': str, 'ts': datetime, 'amount': Decimal|str}.
            \"\"\"
            ccy = currency.upper()
            ledger_pool: list[tuple[date, Decimal, str]] = []
            for je in entries:
                for p in je.postings:
                    if p.account_id == account_id and p.currency == ccy:
                        ledger_pool.append((je.created_at.astimezone(timezone.utc).date(), quantize_money(p.amount, ccy), je.entry_id))

            matched: list[tuple[str, str]] = []
            unmatched_ext: list[str] = []
            used = [False] * len(ledger_pool)

            for item in external_items:
                ets: datetime = item["ts"]
                edate = ets.date()
                eamt = quantize_money(item["amount"], ccy)
                found_idx = -1
                for i, (ldate, lamt, _eid) in enumerate(ledger_pool):
                    if not used[i] and ldate == edate and lamt == eamt:
                        found_idx = i
                        break
                if found_idx >= 0:
                    used[found_idx] = True
                    matched.append((item["ref"], ledger_pool[found_idx][2]))
                else:
                    unmatched_ext.append(item["ref"])

            unmatched_ledger = [ledger_pool[i][2] for i in range(len(ledger_pool)) if not used[i]]
            return {
                "matched": matched,
                "unmatched_external": unmatched_ext,
                "unmatched_ledger": unmatched_ledger,
            }
    """), encoding="utf-8")

    # BUG 6: settlement.py available_balance ignores pending reservations AND rollback does not restore availability cleanly
    (pkg / "settlement.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from decimal import Decimal
        from .models import SettlementBatch
        from .money import quantize_money
        from .posting_engine import PostingEngine

        class InsufficientFundsError(ValueError):
            pass

        class SettlementManager:
            def __init__(self, engine: PostingEngine) -> None:
                self.engine = engine
                self.batches: dict[str, SettlementBatch] = {}
                self._seq = 0

            def pending_reserved(self, tenant_id: str, account_id: str, currency: str) -> Decimal:
                ccy = currency.upper()
                tot = Decimal("0")
                for b in self.batches.values():
                    if b.tenant_id == tenant_id and b.account_id == account_id and b.currency == ccy and b.status == "pending":
                        tot += b.reserved_amount
                return quantize_money(tot, ccy)

            def available_balance(self, tenant_id: str, account_id: str, currency: str) -> Decimal:
                posted = self.engine.account_balance(tenant_id, account_id, currency)
                return posted

            def reserve(self, tenant_id: str, account_id: str, currency: str, amount: Decimal | str) -> SettlementBatch:
                ccy = currency.upper()
                amt = quantize_money(amount, ccy)
                if amt <= Decimal("0"):
                    raise ValueError("Reservation amount must be positive")
                avail = self.available_balance(tenant_id, account_id, ccy)
                if avail < amt:
                    raise InsufficientFundsError(f"Available {avail} < requested {amt}")
                self._seq += 1
                bid = f"SB-{self._seq:05d}"
                batch = SettlementBatch(bid, tenant_id, account_id, ccy, amt, status="pending")
                self.batches[bid] = batch
                return batch

            def rollback(self, tenant_id: str, batch_id: str) -> SettlementBatch:
                b = self.batches.get(batch_id)
                if b is None or b.tenant_id != tenant_id:
                    raise KeyError(f"Unknown batch {batch_id}")
                if b.status != "pending":
                    raise ValueError(f"Cannot rollback batch in status {b.status}")
                b.status = "rolled_back"
                return b

            def mark_settled(self, tenant_id: str, batch_id: str) -> SettlementBatch:
                b = self.batches.get(batch_id)
                if b is None or b.tenant_id != tenant_id:
                    raise KeyError(f"Unknown batch {batch_id}")
                if b.status != "pending":
                    raise ValueError(f"Cannot settle batch in status {b.status}")
                b.status = "settled"
                return b
    """), encoding="utf-8")

    # Supporting realistic modules + ~220 KB of domain architecture docs, reference audit schemas,
    # historical migration notes, and fixture catalogs (~68K tokens total context!) so 32K/64K slots overflow
    (pkg / "audit_log.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        import hashlib, json
        from dataclasses import dataclass
        from datetime import datetime, timezone

        @dataclass(frozen=True)
        class AuditRecord:
            seq: int
            ts: str
            actor: str
            action: str
            digest: str
            prev_digest: str

        class HashChainedAuditLog:
            def __init__(self) -> None:
                self.records: list[AuditRecord] = []

            def append(self, actor: str, action: str, details: dict) -> AuditRecord:
                prev = self.records[-1].digest if self.records else "0" * 64
                seq = len(self.records) + 1
                ts = datetime.now(timezone.utc).isoformat()
                body = json.dumps({"seq": seq, "ts": ts, "actor": actor, "action": action, "details": details, "prev": prev}, sort_keys=True)
                dig = hashlib.sha256(body.encode("utf-8")).hexdigest()
                rec = AuditRecord(seq, ts, actor, action, dig, prev)
                self.records.append(rec)
                return rec
    """), encoding="utf-8")

    (pkg / "permissions.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        ROLE_PERMS: dict[str, set[str]] = {
            "viewer": {"read_balance", "read_report"},
            "operator": {"read_balance", "read_report", "post_entry", "reserve_settlement"},
            "admin": {"read_balance", "read_report", "post_entry", "reverse_entry", "reserve_settlement", "rollback_settlement"},
        }
        def require_perm(role: str, perm: str) -> None:
            if perm not in ROLE_PERMS.get(role, set()):
                raise PermissionError(f"Role {role!r} lacks permission {perm!r}")
    """), encoding="utf-8")

    (pkg / "reporting.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from collections import defaultdict
        from decimal import Decimal
        from .posting_engine import PostingEngine
        from .money import quantize_money

        def trial_balance(engine: PostingEngine, tenant_id: str) -> dict[str, dict[str, Decimal]]:
            by_ccy: dict[str, dict[str, Decimal]] = defaultdict(lambda: defaultdict(lambda: Decimal("0")))
            for je in engine.entries.values():
                if je.tenant_id != tenant_id:
                    continue
                for p in je.postings:
                    by_ccy[p.currency][p.account_id] += p.amount
            return {
                ccy: {acc: quantize_money(val, ccy) for acc, val in accs.items()}
                for ccy, accs in by_ccy.items()
            }
    """), encoding="utf-8")

    (pkg / "snapshots.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from copy import deepcopy
        from .posting_engine import PostingEngine
        from .settlement import SettlementManager

        class SnapshotStore:
            def __init__(self) -> None:
                self._snaps: dict[str, tuple[dict, dict]] = {}

            def take(self, name: str, engine: PostingEngine, settlement: SettlementManager) -> None:
                self._snaps[name] = (deepcopy(engine.entries), deepcopy(settlement.batches))

            def restore(self, name: str, engine: PostingEngine, settlement: SettlementManager) -> None:
                if name not in self._snaps:
                    raise KeyError(f"Unknown snapshot {name}")
                e_copy, b_copy = deepcopy(self._snaps[name])
                engine.entries = e_copy
                settlement.batches = b_copy
    """), encoding="utf-8")

    (pkg / "api.py").write_text(textwrap.dedent("""\
        from __future__ import annotations
        from datetime import datetime
        from decimal import Decimal
        from .audit_log import HashChainedAuditLog
        from .fx_rates import FXRateBook
        from .idempotency import IdempotencyStore
        from .models import JournalEntry, Posting, SettlementBatch
        from .posting_engine import PostingEngine
        from .reconciler import reconcile_statement
        from .reporting import trial_balance
        from .settlement import SettlementManager
        from .snapshots import SnapshotStore
        from .tax_rules import compute_tax

        class LedgerService:
            def __init__(self) -> None:
                self.engine = PostingEngine()
                self.fx = FXRateBook()
                self.idem = IdempotencyStore()
                self.settlement = SettlementManager(self.engine)
                self.audit = HashChainedAuditLog()
                self.snapshots = SnapshotStore()

            def post_transfer(
                self,
                tenant_id: str,
                idempotency_key: str,
                from_account: str,
                to_account: str,
                amount: Decimal | str,
                currency: str,
                created_at: datetime | None = None,
            ) -> JournalEntry:
                payload = {
                    "op": "transfer", "from": from_account, "to": to_account,
                    "amount": str(amount), "currency": currency.upper(),
                }
                hit, cached = self.idem.check_or_get(tenant_id, idempotency_key, payload)
                if hit:
                    return cached
                d = Decimal(str(amount))
                if d <= Decimal("0"):
                    raise ValueError("Transfer amount must be positive")
                je = self.engine.post(
                    tenant_id,
                    idempotency_key,
                    [Posting(to_account, currency, d), Posting(from_account, currency, -d)],
                    created_at=created_at,
                )
                self.idem.save(tenant_id, idempotency_key, payload, je)
                self.audit.append(tenant_id, "post_transfer", {"entry_id": je.entry_id})
                return je

            def post_taxed_charge(
                self,
                tenant_id: str,
                idempotency_key: str,
                customer_account: str,
                revenue_account: str,
                tax_payable_account: str,
                net_amount: Decimal | str,
                currency: str,
                jurisdiction: str,
                created_at: datetime | None = None,
            ) -> JournalEntry:
                payload = {
                    "op": "taxed_charge", "cust": customer_account, "rev": revenue_account,
                    "tax": tax_payable_account, "net": str(net_amount),
                    "currency": currency.upper(), "jurisdiction": jurisdiction,
                }
                hit, cached = self.idem.check_or_get(tenant_id, idempotency_key, payload)
                if hit:
                    return cached
                tax = compute_tax(net_amount, currency, jurisdiction)
                net = Decimal(str(net_amount))
                gross = net + tax
                postings = [
                    Posting(customer_account, currency, -gross),
                    Posting(revenue_account, currency, net),
                    Posting(tax_payable_account, currency, tax),
                ]
                je = self.engine.post(tenant_id, idempotency_key, postings, created_at=created_at)
                self.idem.save(tenant_id, idempotency_key, payload, je)
                return je

            def reverse(self, tenant_id: str, entry_id: str, idempotency_key: str, at: datetime | None = None) -> JournalEntry:
                payload = {"op": "reverse", "entry_id": entry_id}
                hit, cached = self.idem.check_or_get(tenant_id, idempotency_key, payload)
                if hit:
                    return cached
                je = self.engine.reverse_entry(tenant_id, entry_id, idempotency_key, at=at)
                self.idem.save(tenant_id, idempotency_key, payload, je)
                return je

            def balance(self, tenant_id: str, account_id: str, currency: str) -> Decimal:
                return self.engine.account_balance(tenant_id, account_id, currency)

            def available_balance(self, tenant_id: str, account_id: str, currency: str) -> Decimal:
                return self.settlement.available_balance(tenant_id, account_id, currency)

            def reserve_settlement(self, tenant_id: str, account_id: str, currency: str, amount: Decimal | str) -> SettlementBatch:
                return self.settlement.reserve(tenant_id, account_id, currency, amount)

            def rollback_settlement(self, tenant_id: str, batch_id: str) -> SettlementBatch:
                return self.settlement.rollback(tenant_id, batch_id)

            def reconcile(self, tenant_id: str, account_id: str, currency: str, external_items: list[dict]) -> dict:
                t_entries = [je for je in self.engine.entries.values() if je.tenant_id == tenant_id]
                return reconcile_statement(t_entries, account_id, currency, external_items)

            def trial_balance(self, tenant_id: str) -> dict:
                return trial_balance(self.engine, tenant_id)
    """), encoding="utf-8")

    # Authoritative specification distributed across beginning, middle, and end of ~280 KB archive (~70K tokens)
    # so models truly must read/navigate long context (32K/64K truncation drops middle & tail invariants!)
    inv_part1 = textwrap.dedent("""\
        # Ledger Service Non-Negotiable Financial Invariants (Part 1 of 3)

        1. **Money Quantization (`money.py`):** ALL monetary rounding across the platform MUST use ISO/GAAP Banker's rounding (`decimal.ROUND_HALF_EVEN`), NEVER truncation (`ROUND_DOWN`). Halfway values round to the nearest even digit (e.g. `1.005 -> 1.00`, `1.015 -> 1.02`, `2.5 JPY -> 2`, `3.5 JPY -> 4`).
        2. **FX Quote Lookup (`fx_rates.py`):**
           - Quote effective timestamps are **inclusive** (`quote_ts <= as_of_ts`, both normalized to UTC).
           - If `(base, quote)` has no direct quote at or before `as_of`, look up the reverse pair `(quote, base)` and return `Decimal("1") / reverse_rate` (preferring direct if both exist; if both direct and reverse exist, pick the most recent effective timestamp <= `as_of`, preferring direct on timestamp tie).
    """)
    inv_part2 = textwrap.dedent("""\

        ## Non-Negotiable Financial Invariants (Part 2 of 3)

        3. **Tenant-Scoped Idempotency (`idempotency.py`):** Idempotency keys are strictly scoped to `(tenant_id, key)`. Two different tenants using the exact same `idempotency_key` with different payloads MUST succeed independently and never collide or return another tenant's entry. Reusing the same `(tenant_id, key)` with a different payload raises `IdempotencyConflictError`; identical payload returns the cached result.
        4. **Double-Entry Reversals (`posting_engine.py`):**
           - Reversing an entry MUST negate every posting amount (`-p.amount`) so the net balance change across original + reversal is strictly `0` for every account and currency.
           - Reversing an entry that is already `voided=True` MUST raise `ValueError` (double-reversal is forbidden).

    """)
    inv_part3 = textwrap.dedent("""\

        ## Non-Negotiable Financial Invariants (Part 3 of 3)

        5. **UTC Reconciliation (`reconciler.py`):** External bank statement timestamps (`item["ts"]`) MUST be normalized to UTC (`astimezone(timezone.utc)` when tz-aware, or assumed UTC when naive) BEFORE extracting `.date()` to match against UTC ledger dates. A transaction at `2025-03-10T22:00:00-04:00` is `2025-03-11` UTC!
        6. **Settlement Reservations (`settlement.py`):**
           - `available_balance(tenant_id, account_id, currency)` MUST return `posted_balance - pending_reserved` (so pending reservations lock funds immediately and prevent double-spending!).
           - Rolling back a pending batch releases the reservation immediately (`available_balance` returns to `posted_balance`).
    """)
    sections = [inv_part1, "\n## Historical Chart-of-Accounts & Operational Runbook Archive\n"]
    for i in range(1, 331):
        if i == 166:
            sections.append(inv_part2)
        sections.append(
            f"### Runbook RB-{i:04d}: Regional Clearing Window & Account Mapping Group {i}\n"
            f"- Settlement rail: ACH/SEPA/FPS clearing batch window {i % 24:02d}:00 UTC, cutoff grace {(i * 7) % 45} min.\n"
            f"- Control accounts: `acct:clearing:{i:04d}`, `acct:fees:{i:04d}`, `acct:suspense:{i:04d}`, `acct:fx_gain_loss:{i:04d}`.\n"
            f"- Reconciliation note: verify dual-currency legs sum to zero per currency code before posting to general ledger. "
            f"Audit hash chain sequence must remain monotonic across shard {i % 16}; snapshot checkpoints occur every {(i % 6) + 1} hours "
            f"and retain both journal entries and pending settlement batches for atomic disaster recovery.\n"
            f"- Historical audit ticket AUD-{10000 + i}: verified zero drift across {1000 + i * 13} test postings in sandbox staging "
            f"using currencies USD/EUR/GBP/JPY/KWD under jurisdictions US-NY, US-CA, EU-DE, UK-STD, JP-STD.\n\n"
        )
    sections.append(inv_part3)
    (docs / "INVARIANTS.md").write_text("".join(sections), encoding="utf-8")

    return [
        "ledger_service/money.py",
        "ledger_service/fx_rates.py",
        "ledger_service/idempotency.py",
        "ledger_service/posting_engine.py",
        "ledger_service/reconciler.py",
        "ledger_service/settlement.py",
    ]


TASKS = [
    {
        "id": "repo_bugfix_70k",
        "setup_fn": _seed_repo_bugfix_70k,
        "context_files": [
            "docs/INVARIANTS.md",
            "ledger_service/models.py",
            "ledger_service/money.py",
            "ledger_service/fx_rates.py",
            "ledger_service/tax_rules.py",
            "ledger_service/idempotency.py",
            "ledger_service/posting_engine.py",
            "ledger_service/reconciler.py",
            "ledger_service/settlement.py",
            "ledger_service/api.py",
        ],
        "output_files": [
            "ledger_service/money.py",
            "ledger_service/fx_rates.py",
            "ledger_service/idempotency.py",
            "ledger_service/posting_engine.py",
            "ledger_service/reconciler.py",
            "ledger_service/settlement.py",
        ],
        "task": (
            "Audit the `ledger_service` package in the workspace against ALL 6 financial invariants in `docs/INVARIANTS.md` "
            "and fix every bug across `money.py`, `fx_rates.py`, `idempotency.py`, `posting_engine.py`, `reconciler.py`, and `settlement.py` "
            "(Python stdlib only, preserve all public API signatures and class/exception names)."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            from decimal import Decimal
            sys.path.insert(0, os.getcwd())
            from ledger_service import LedgerService
            svc = LedgerService()
            svc.post_transfer("t1", "k1", "funding", "cash", "100.00", "USD")
            assert svc.balance("t1", "cash", "USD") == Decimal("100.00")
            assert svc.balance("t1", "funding", "USD") == Decimal("-100.00")
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("bankers_round_even_down", 'from ledger_service.money import quantize_money; quantize_money("1.005", "USD") == Decimal("1.00")'),
            ("bankers_round_even_up", 'from ledger_service.money import quantize_money; quantize_money("1.015", "USD") == Decimal("1.02")'),
            ("bankers_round_jpy_zero_exp", 'from ledger_service.money import quantize_money; quantize_money("2.5", "JPY") == Decimal("2") and quantize_money("3.5", "JPY") == Decimal("4")'),
            ("bankers_round_kwd_3_exp", 'from ledger_service.money import quantize_money; quantize_money("1.0025", "KWD") == Decimal("1.002") and quantize_money("1.0035", "KWD") == Decimal("1.004")'),
            ("tax_uses_bankers_rounding", 'from ledger_service.tax_rules import compute_tax; compute_tax("10.00", "USD", "US-NY") == Decimal("0.89") and compute_tax("2.00", "USD", "US-CA") == Decimal("0.14")'),
            ("fx_inclusive_exact_timestamp", '(lambda b: (b.add_quote("EUR", "USD", datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc), "1.10"), b.get_rate("EUR", "USD", datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)) == Decimal("1.10"))[1])(__import__("ledger_service.fx_rates", fromlist=["FXRateBook"]).FXRateBook())'),
            ("fx_inverse_pair_lookup", '(lambda b: (b.add_quote("EUR", "USD", datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc), "1.25"), b.convert("100.00", "USD", "EUR", datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)) == Decimal("80.00"))[1])(__import__("ledger_service.fx_rates", fromlist=["FXRateBook"]).FXRateBook())'),
            ("fx_tz_normalized_lookup", '(lambda b: (b.add_quote("EUR", "USD", datetime(2025, 1, 1, 15, 0, tzinfo=timezone.utc), "1.20"), b.get_rate("EUR", "USD", datetime(2025, 1, 1, 10, 0, tzinfo=ZoneInfo("America/New_York"))) == Decimal("1.20"))[1])(__import__("ledger_service.fx_rates", fromlist=["FXRateBook"]).FXRateBook())'),
            ("fx_rejects_future_only_quote", '(lambda b: (b.add_quote("EUR", "USD", datetime(2025, 1, 2, 0, 0, tzinfo=timezone.utc), "1.10"), _raises(KeyError, b.get_rate, "EUR", "USD", datetime(2025, 1, 1, 23, 59, tzinfo=timezone.utc)))[1])(__import__("ledger_service.fx_rates", fromlist=["FXRateBook"]).FXRateBook())'),
            ("idem_cross_tenant_no_collision", '(lambda s: (s.post_transfer("t1", "same-key", "a", "b", "10.00", "USD"), s.post_transfer("t2", "same-key", "x", "y", "99.00", "EUR"), s.balance("t1", "b", "USD") == Decimal("10.00") and s.balance("t2", "y", "EUR") == Decimal("99.00"))[2])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("idem_same_tenant_same_payload_cached", '(lambda s: (s.post_transfer("t1", "k1", "a", "b", "10.00", "USD").entry_id == s.post_transfer("t1", "k1", "a", "b", "10.00", "USD").entry_id) and s.balance("t1", "b", "USD") == Decimal("10.00"))(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("idem_same_tenant_diff_payload_conflict", '(lambda s: (s.post_transfer("t1", "k1", "a", "b", "10.00", "USD"), _raises(__import__("ledger_service.idempotency", fromlist=["IdempotencyConflictError"]).IdempotencyConflictError, s.post_transfer, "t1", "k1", "a", "b", "20.00", "USD"))[1])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("reversal_negates_postings_to_zero", '(lambda s: (lambda je: (s.reverse("t1", je.entry_id, "rk1"), s.balance("t1", "b", "USD") == Decimal("0.00") and s.balance("t1", "a", "USD") == Decimal("0.00"))[1])(s.post_transfer("t1", "k1", "a", "b", "42.50", "USD")))(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("reversal_blocks_double_void", '(lambda s: (lambda je: (s.reverse("t1", je.entry_id, "rk1"), _raises(ValueError, s.reverse, "t1", je.entry_id, "rk2"))[1])(s.post_transfer("t1", "k1", "a", "b", "42.50", "USD")))(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("reversal_preserves_trial_balance_zero", '(lambda s: (lambda je: (s.reverse("t1", je.entry_id, "rk1"), sum(s.trial_balance("t1")["USD"].values(), Decimal("0")) == Decimal("0"))[1])(s.post_taxed_charge("t1", "k1", "cust", "rev", "tax", "100.00", "USD", "US-NY")))(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("reconcile_utc_tz_day_rollover", '(lambda s: (s.post_transfer("t1", "k1", "src", "bank", "50.00", "USD", created_at=datetime(2025, 3, 11, 2, 0, tzinfo=timezone.utc)), len(s.reconcile("t1", "bank", "USD", [{"ref": "EXT1", "ts": datetime(2025, 3, 10, 22, 0, tzinfo=ZoneInfo("America/New_York")), "amount": "50.00"}])["matched"]) == 1)[1])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("reconcile_unmatched_reported", '(lambda s: (s.post_transfer("t1", "k1", "src", "bank", "50.00", "USD", created_at=datetime(2025, 3, 11, 2, 0, tzinfo=timezone.utc)), s.reconcile("t1", "bank", "USD", [{"ref": "EXT1", "ts": datetime(2025, 3, 11, 2, 0, tzinfo=timezone.utc), "amount": "51.00"}])["unmatched_external"] == ["EXT1"])[1])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("settlement_available_subtracts_pending", '(lambda s: (s.post_transfer("t1", "k1", "src", "acct", "100.00", "USD"), s.reserve_settlement("t1", "acct", "USD", "60.00"), s.available_balance("t1", "acct", "USD") == Decimal("40.00") and s.balance("t1", "acct", "USD") == Decimal("100.00"))[2])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("settlement_prevents_double_reserve", '(lambda s: (s.post_transfer("t1", "k1", "src", "acct", "100.00", "USD"), s.reserve_settlement("t1", "acct", "USD", "60.00"), _raises(__import__("ledger_service.settlement", fromlist=["InsufficientFundsError"]).InsufficientFundsError, s.reserve_settlement, "t1", "acct", "USD", "50.00"))[2])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
            ("settlement_rollback_restores_available", '(lambda s: (s.post_transfer("t1", "k1", "src", "acct", "100.00", "USD"), (lambda b: (s.rollback_settlement("t1", b.batch_id), s.available_balance("t1", "acct", "USD") == Decimal("100.00"))[1])(s.reserve_settlement("t1", "acct", "USD", "60.00")))[1])(__import__("ledger_service", fromlist=["LedgerService"]).LedgerService())'),
        ],
    },
    {
        "id": "hm_typecheck",
        "output_files": ["hm_typecheck.py"],
        "task": (
            "Implement `hm_typecheck.py` (Python stdlib ONLY) implementing a Hindley-Milner Algorithm W type inference engine "
            "with let-polymorphism, occurs check, records, and ADT exhaustiveness checking.\n"
            "Public API:\n"
            "- `class TypeCheckError(Exception): pass`\n"
            "- `infer_type(expr: str) -> str`: parses and infers the principal canonical type string of `expr` (raise `TypeCheckError` on type error, unbound variable, occurs-check failure, or non-exhaustive `match`; raise `ValueError` or `TypeCheckError` on syntax error).\n"
            "Language grammar:\n"
            "1. Literals: integers (`42`, `-3`) -> `Int`, booleans (`true`, `false`) -> `Bool`, strings (`\"hi\"`) -> `Str`, unit (`()`) -> `Unit`.\n"
            "2. Built-ins in initial env: `+`, `-`, `*` (`Int -> Int -> Int`), `==` (`a -> a -> Bool`), `<` (`Int -> Int -> Bool`), `&&`, `||` (`Bool -> Bool -> Bool`), `!` (`Bool -> Bool`), `cons` (`a -> List[a] -> List[a]`), `nil` (`List[a]`), `head` (`List[a] -> a`), `is_empty` (`List[a] -> Bool`), `Some` (`a -> Option[a]`), `None` (`Option[a]`), `Left` (`a -> Either[a, b]`), `Right` (`b -> Either[a, b]`).\n"
            "3. Expressions:\n"
            "   - Variables `x`, application `f x` (left-associative), parentheses `(e)`\n"
            "   - Lambdas: `fn x -> e` (monomorphic parameter `x`!)\n"
            "   - Let-binding (polymorphic generalization of free type vars NOT in outer env!): `let x = e1 in e2`\n"
            "   - Recursive let: `let rec f x = e1 in e2` (supports polymorphic generalization of `f` in `e2` after inferring `f`!)\n"
            "   - Conditionals: `if c then t else f` (`c: Bool`, `t` and `f` unified)\n"
            "   - Tuples: `(e1, e2)` -> `(T1, T2)`, `fst` (`(a, b) -> a`), `snd` (`(a, b) -> b`)\n"
            "   - Lists: `[e1, e2, ...]` -> `List[T]` (empty `[]` -> `List[a]`)\n"
            "   - Records: `{k1: e1, k2: e2}` -> `{k1: T1, k2: T2}` (fields canonically sorted alphabetically in output string!) and field projection `e.k` (strict closed record lookup; missing field raises `TypeCheckError`).\n"
            "   - Pattern matching with **exhaustiveness checking**:\n"
            "     `match e with | Pat1 -> e1 | Pat2 -> e2 ...` (leading `|` optional)\n"
            "     Patterns: `Some x`, `None`, `Left x`, `Right x`, `_` (wildcard), `x` (variable binding).\n"
            "     - All arm bodies unify to the same result type.\n"
            "     - Exhaustiveness: `Option[T]` requires both `Some` and `None` (or wildcard/var); `Either[L, R]` requires both `Left` and `Right` (or wildcard/var). Missing any constructor without wildcard raises `TypeCheckError`!\n"
            "4. Canonical type formatting:\n"
            "   - Normalize free type variables left-to-right in order of first appearance as `a`, `b`, `c`, ...\n"
            "   - Arrow is right-associative: `a -> b -> a`; parenthesize arrow on the left of an arrow: `(a -> b) -> List[a] -> List[b]`.\n"
            "   - Records sort fields alphabetically: `{a: Int, b: Bool}`."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import hm_typecheck as hm
            assert hm.infer_type("fn x -> x") == "a -> a"
            assert hm.infer_type("1 + 2") == "Int"
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("k_combinator", 'hm_typecheck.infer_type("fn x -> fn y -> x") == "a -> b -> a"'),
            ("compose_fn", 'hm_typecheck.infer_type("fn f -> fn g -> fn x -> f (g x)") == "(a -> b) -> (c -> a) -> c -> b"'),
            ("s_combinator", 'hm_typecheck.infer_type("fn x -> fn y -> fn z -> x z (y z)") == "(a -> b -> c) -> (a -> b) -> a -> c"'),
            ("let_polymorphism_two_types", 'hm_typecheck.infer_type("let id = fn x -> x in (id 1, id true)") == "(Int, Bool)"'),
            ("lambda_param_monomorphic_rejected", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn id -> (id 1, id true)")'),
            ("occurs_check_self_app", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn x -> x x")'),
            ("occurs_check_nested_list", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn x -> cons x x")'),
            ("no_generalize_env_var", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn x -> let y = x in (y + 1, !y)")'),
            ("let_rec_factorial", 'hm_typecheck.infer_type("let rec fact n = if n == 0 then 1 else n * fact (n - 1) in fact") == "Int -> Int"'),
            ("let_rec_poly_length", 'hm_typecheck.infer_type("let rec len xs = if is_empty xs then 0 else 1 in (len [1, 2], len [true])") == "(Int, Int)"'),
            ("list_polymorphic_empty", 'hm_typecheck.infer_type("[]") == "List[a]" and hm_typecheck.infer_type("cons 1 []") == "List[Int]"'),
            ("list_heterogeneous_rejected", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "[1, true]")'),
            ("record_sorted_and_projection", 'hm_typecheck.infer_type("{z: true, a: 1}") == "{a: Int, z: Bool}" and hm_typecheck.infer_type("({z: true, a: 1}).a") == "Int"'),
            ("record_missing_field_rejected", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "({a: 1}).b")'),
            ("match_option_exhaustive", 'hm_typecheck.infer_type("fn opt -> match opt with | Some x -> x + 1 | None -> 0") == "Option[Int] -> Int"'),
            ("match_option_nonexhaustive_rejected", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn opt -> match opt with | Some x -> x")'),
            ("match_option_wildcard_exhaustive", 'hm_typecheck.infer_type("fn opt -> match opt with | Some x -> x | _ -> 0") == "Option[Int] -> Int"'),
            ("match_either_exhaustive", 'hm_typecheck.infer_type("fn e -> match e with | Left a -> a + 1 | Right b -> if b then 1 else 0") == "Either[Int, Bool] -> Int"'),
            ("match_either_nonexhaustive_rejected", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn e -> match e with | Left a -> a")'),
            ("match_arm_type_mismatch_rejected", '_raises(hm_typecheck.TypeCheckError, hm_typecheck.infer_type, "fn opt -> match opt with | Some x -> x + 1 | None -> true")'),
        ],
    },
    {
        "id": "http2_hpack",
        "output_files": ["http2_hpack.py"],
        "task": (
            "Implement `http2_hpack.py` (Python stdlib ONLY) implementing RFC 7541 HTTP/2 HPACK header compression.\n"
            "Public API:\n"
            "- `huffman_encode(data: bytes) -> bytes` and `huffman_decode(data: bytes) -> bytes` using the EXACT RFC 7541 Appendix B Huffman code table (256 byte symbols + EOS 256).\n"
            "  - `huffman_encode`: pads final partial byte with most-significant bits of EOS (all 1s).\n"
            "  - `huffman_decode`: MUST raise `ValueError` if padding is > 7 bits, if padding contains any 0 bit, or if EOS symbol (256) appears in the stream.\n"
            "- `class HPACKEncoder`:\n"
            "  - `__init__(self, max_table_size: int = 4096, *, huffman: bool = True)`\n"
            "  - `set_max_table_size(self, new_size: int) -> None` (queues dynamic table size update(s) per RFC 7541 §4.2 & §6.3 and evicts entries immediately)\n"
            "  - `encode(self, headers: list[tuple[str, str]], *, never_index: set[str] | None = None, no_index: set[str] | None = None) -> bytes`\n"
            "  - `dynamic_table_size(self) -> int` and `dynamic_table_entries(self) -> list[tuple[str, str]]` (newest first)\n"
            "- `class HPACKDecoder`:\n"
            "  - `__init__(self, max_table_size: int = 4096)`\n"
            "  - `set_max_table_size(self, new_size: int) -> None` (updates protocol max limit; a dynamic table size update in stream exceeding this MUST raise `ValueError`)\n"
            "  - `decode(self, data: bytes) -> list[tuple[str, str]]`\n"
            "  - `dynamic_table_size(self) -> int` and `dynamic_table_entries(self) -> list[tuple[str, str]]` (newest first)\n"
            "Required RFC 7541 rules:\n"
            "1. Full 61-entry Static Table (RFC 7541 Appendix A, indices 1..61; dynamic table starts at index 62, newest at 62).\n"
            "2. Dynamic table entry size = `len(name.encode('utf-8')) + len(value.encode('utf-8')) + 32`. Inserting an entry larger than `max_table_size` empties the dynamic table without error (RFC 7541 §4.4).\n"
            "3. All 5 representation types: Indexed (`1xxxxxxx`, 7-bit prefix, index 0 invalid -> `ValueError`), Literal with Incremental Indexing (`01xxxxxx`, 6-bit prefix), Literal without Indexing (`0000xxxx`, 4-bit prefix), Literal Never Indexed (`0001xxxx`, 4-bit prefix), Dynamic Table Size Update (`001xxxxx`, 5-bit prefix; ONLY allowed at start of header block before any header field, else `ValueError`!).\n"
            "4. Exact RFC 7541 Appendix C test vectors must decode cleanly, and encode -> decode roundtrips must preserve header order, duplicates, empty values, and dynamic table state across multiple sequential header blocks."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import http2_hpack as hp
            enc = hp.HPACKEncoder()
            dec = hp.HPACKDecoder()
            hdrs = [(":method", "GET"), (":path", "/"), ("x-test", "ok")]
            assert dec.decode(enc.encode(hdrs)) == hdrs
            assert hp.huffman_decode(hp.huffman_encode(b"www.example.com")) == b"www.example.com"
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("huffman_rfc_c41_www_example", 'http2_hpack.huffman_encode(b"www.example.com") == bytes.fromhex("f1e3c2e5f23a6ba0ab90f4ff")'),
            ("huffman_rfc_c42_no_cache", 'http2_hpack.huffman_encode(b"no-cache") == bytes.fromhex("a8eb10649cbf")'),
            ("huffman_rfc_c43_custom_key_val", 'http2_hpack.huffman_encode(b"custom-key") == bytes.fromhex("25a849e95ba97d7f") and http2_hpack.huffman_encode(b"custom-value") == bytes.fromhex("25a849e95bb8e8b4bf")'),
            ("huffman_all_256_bytes_roundtrip", 'http2_hpack.huffman_decode(http2_hpack.huffman_encode(bytes(range(256)))) == bytes(range(256))'),
            ("huffman_reject_zero_bit_padding", '_raises(ValueError, http2_hpack.huffman_decode, bytes.fromhex("f1e3c2e5f23a6ba0ab90f4fe"))'),
            ("huffman_reject_overlong_padding", '_raises(ValueError, http2_hpack.huffman_decode, bytes.fromhex("f1e3c2e5f23a6ba0ab90f4ffff"))'),
            ("huffman_reject_eos_symbol", '_raises(ValueError, http2_hpack.huffman_decode, bytes.fromhex("ffffffff"))'),
            ("decode_rfc_c21_literal_indexing", 'http2_hpack.HPACKDecoder().decode(bytes.fromhex("400a637573746f6d2d6b65790d637573746f6d2d686561646572")) == [("custom-key", "custom-header")]'),
            ("decode_rfc_c22_literal_no_index", '(lambda d: (d.decode(bytes.fromhex("040c2f73616d706c652f70617468")) == [(":path", "/sample/path")] and d.dynamic_table_size() == 0))(http2_hpack.HPACKDecoder())'),
            ("decode_rfc_c23_literal_never_index", '(lambda d: (d.decode(bytes.fromhex("100870617373776f726406736563726574")) == [("password", "secret")] and d.dynamic_table_size() == 0))(http2_hpack.HPACKDecoder())'),
            ("decode_rfc_c24_indexed_static", 'http2_hpack.HPACKDecoder().decode(bytes.fromhex("82")) == [(":method", "GET")]'),
            ("decode_rfc_c4_stateful_3_requests", '(lambda d: (d.decode(bytes.fromhex("828684418cf1e3c2e5f23a6ba0ab90f4ff")) == [(":method","GET"),(":scheme","http"),(":path","/"),(":authority","www.example.com")] and d.decode(bytes.fromhex("828684be5886a8eb10649cbf")) == [(":method","GET"),(":scheme","http"),(":path","/"),(":authority","www.example.com"),("cache-control","no-cache")] and d.decode(bytes.fromhex("828785bf408825a849e95ba97d7f8925a849e95bb8e8b4bf")) == [(":method","GET"),(":scheme","https"),(":path","/index.html"),(":authority","www.example.com"),("custom-key","custom-value")] and d.dynamic_table_size() == 164))(http2_hpack.HPACKDecoder())'),
            ("eviction_fifo_order_and_size", '(lambda e, d: (d.decode(e.encode([("a"*10, "b"*10), ("c"*10, "d"*10), ("e"*10, "f"*10)])), d.dynamic_table_size() <= 110 and d.dynamic_table_entries()[0] == ("e"*10, "f"*10) and len(d.dynamic_table_entries()) == 2)[1])(http2_hpack.HPACKEncoder(max_table_size=110), http2_hpack.HPACKDecoder(max_table_size=110))'),
            ("oversized_entry_clears_dynamic_table", '(lambda e, d: (d.decode(e.encode([("k", "v")])), d.decode(e.encode([("big", "x"*200)])), d.dynamic_table_size() == 0 and d.dynamic_table_entries() == [])[2])(http2_hpack.HPACKEncoder(max_table_size=100), http2_hpack.HPACKDecoder(max_table_size=100))'),
            ("never_index_keeps_out_of_dyn_table", '(lambda e, d: (d.decode(e.encode([("authorization", "Bearer secret"), ("x-ok", "1")], never_index={"authorization"})) == [("authorization", "Bearer secret"), ("x-ok", "1")] and d.dynamic_table_entries() == [("x-ok", "1")]))(http2_hpack.HPACKEncoder(), http2_hpack.HPACKDecoder())'),
            ("dyn_size_update_propagated_and_evicts", '(lambda e, d: (d.decode(e.encode([("k1", "v"*30), ("k2", "v"*30)])), e.set_max_table_size(70), d.decode(e.encode([("k3", "v3")])), d.dynamic_table_size() <= 70)[3])(http2_hpack.HPACKEncoder(max_table_size=256), http2_hpack.HPACKDecoder(max_table_size=256))'),
            ("reject_dyn_size_update_above_max", '_raises(ValueError, http2_hpack.HPACKDecoder(max_table_size=64).decode, bytes.fromhex("3fe101"))'),
            ("reject_dyn_size_update_mid_block", '_raises(ValueError, http2_hpack.HPACKDecoder().decode, bytes.fromhex("8220"))'),
            ("reject_index_zero_and_oob", '_raises(ValueError, http2_hpack.HPACKDecoder().decode, bytes.fromhex("80")) and _raises(ValueError, http2_hpack.HPACKDecoder().decode, bytes.fromhex("ff00"))'),
            ("multi_block_duplicate_empty_headers", '(lambda e, d: (lambda h1, h2: d.decode(e.encode(h1)) == h1 and d.decode(e.encode(h2)) == h2)([("set-cookie", "a=1"), ("set-cookie", "b=2"), ("x-empty", "")], [("set-cookie", "a=1"), ("x-empty", ""), ("x-new", "val")]))(http2_hpack.HPACKEncoder(huffman=True), http2_hpack.HPACKDecoder())'),
        ],
    },
    {
        "id": "raft_consensus",
        "output_files": ["raft_consensus.py"],
        "task": (
            "Implement `raft_consensus.py` (Python stdlib ONLY) implementing a deterministic Raft consensus state machine "
            "per Ongaro & Ousterhout (Figure 2, Figure 8 commitment safety, and Section 7 log compaction / InstallSnapshot).\n"
            "Public API:\n"
            "- Data structures (dataclasses or dicts; support attribute access on `LogEntry(term: int, index: int, command: Any)`):\n"
            "- `class RaftNode`:\n"
            "  - `__init__(self, node_id: str, peers: list[str])` (1-based log indexing; initial `current_term=0`, `voted_for=None`, `role='follower'`, `commit_index=0`, `last_applied=0`, `snapshot_index=0`, `snapshot_term=0`, `snapshot_data=None`, `applied: list[Any] = []`)\n"
            "  - `last_log_index() -> int` and `last_log_term() -> int` (returns `snapshot_index`/`snapshot_term` if log empty after compaction)\n"
            "  - `start_election() -> list[tuple[str, dict]]`: increments `current_term`, becomes `'candidate'`, votes for self, returns list of `(peer_id, {'type': 'RequestVote', 'term': ..., 'candidate_id': ..., 'last_log_index': ..., 'last_log_term': ...})` (if 0 peers, immediately becomes `'leader'`).\n"
            "  - `handle_message(msg: dict) -> list[tuple[str, dict]]`: handles ALL 6 RPC message types (`RequestVote`, `RequestVoteReply`, `AppendEntries`, `AppendEntriesReply`, `InstallSnapshot`, `InstallSnapshotReply`), returning outgoing `(target_id, msg)` tuples.\n"
            "  - `propose(command: Any) -> tuple[bool, int, list[tuple[str, dict]]]`: if not `'leader'`, returns `(False, -1, [])`; else appends `LogEntry(current_term, next_index, command)` and returns `(True, entry.index, outgoing_append_or_snapshot_rpcs)` (for single-node cluster with 0 peers, commits and applies immediately!).\n"
            "  - `send_heartbeats() -> list[tuple[str, dict]]`: leader sends `AppendEntries` (or `InstallSnapshot` if `next_index[p] <= snapshot_index`) to all peers.\n"
            "  - `take_snapshot(index: int, state_data: Any) -> None`: compacts log entries up to `index` (must be `snapshot_index < index <= commit_index`, else `ValueError`), updating `snapshot_index`, `snapshot_term`, `snapshot_data` and trimming log prefix.\n"
            "- `class RaftCluster`:\n"
            "  - `__init__(self, node_ids: list[str])` creates `self.nodes: dict[str, RaftNode]` and `self.partitioned: set[tuple[str, str]]` (blocked directional links) + message queue.\n"
            "  - `partition(group_a: set[str], group_b: set[str]) -> None` and `heal() -> None`\n"
            "  - `elect(node_id: str) -> bool`: triggers `node_id.start_election()`, delivers all queued messages until quiescent (dropping partitioned links), returns `node.role == 'leader'`.\n"
            "  - `propose(leader_id: str, command: Any) -> tuple[bool, int]`: proposes on `leader_id` and delivers messages until quiescent.\n"
            "  - `heartbeat(leader_id: str) -> None`: sends heartbeats from `leader_id` and delivers messages until quiescent.\n"
            "  - `deliver_all(max_steps: int = 2000) -> int`: delivers pending RPCs until empty.\n"
            "Critical Raft invariants tested by hidden suite:\n"
            "1. Higher term in ANY RPC or reply forces immediate step-down to `'follower'`, updates `current_term`, resets `voted_for=None`.\n"
            "2. Election restriction: grant vote ONLY if `msg['term'] >= current_term`, (`voted_for is None or voted_for == candidate_id`), AND candidate log is at least as up-to-date (`(cand_last_term, cand_last_idx) >= (my_last_term, my_last_idx)`).\n"
            "3. Conflict truncation (§5.3): in `AppendEntries`, if an existing entry conflicts with a new one (same index, different term), delete the existing entry and ALL that follow it; NEVER truncate matching trailing entries when receiving a stale shorter `AppendEntries`!\n"
            "4. **Figure 8 safety rule (§5.4.2):** Leader ONLY advances `commit_index` to `N` when `N > commit_index`, a majority of nodes (including leader) have `match_index >= N`, AND `log[N].term == current_term`! An entry from an older term replicated on a majority MUST NOT be committed until a new entry from `current_term` is committed!\n"
            "5. Compaction & `InstallSnapshot`: when leader's `next_index[peer] <= snapshot_index`, leader sends `InstallSnapshot(term, leader_id, last_included_index, last_included_term, data)`. Follower discards conflicting/covered log, updates `snapshot_index`, `snapshot_term`, `snapshot_data`, advances `commit_index` and `last_applied` to at least `last_included_index`, and leader updates `next_index[peer] = last_included_index + 1` and `match_index[peer] = last_included_index`."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import raft_consensus as rc
            cl = rc.RaftCluster(["n1", "n2", "n3"])
            assert cl.elect("n1") is True
            ok, idx = cl.propose("n1", "set x=1")
            assert ok and idx == 1
            cl.heartbeat("n1")
            assert all(n.applied == ["set x=1"] for n in cl.nodes.values())
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("single_node_immediate_commit", '(lambda cl: (cl.elect("n1"), cl.propose("n1", "k=1"), cl.nodes["n1"].commit_index == 1 and cl.nodes["n1"].applied == ["k=1"])[2])(raft_consensus.RaftCluster(["n1"]))'),
            ("basic_3node_election_and_term", '(lambda cl: cl.elect("n2") and cl.nodes["n2"].role == "leader" and cl.nodes["n2"].current_term == 1 and cl.nodes["n1"].role == "follower" and cl.nodes["n3"].role == "follower")(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("follower_rejects_propose", '(lambda cl: (cl.elect("n1"), cl.propose("n2", "bad")[0] is False)[1])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("partitioned_minority_cannot_elect", '(lambda cl: (cl.partition({"n1"}, {"n2", "n3"}), cl.elect("n1") is False and cl.nodes["n1"].role != "leader")[1])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("majority_elects_and_commits_during_partition", '(lambda cl: (cl.partition({"n1"}, {"n2", "n3"}), cl.elect("n2") and cl.propose("n2", "a")[0] and cl.nodes["n2"].commit_index == 1 and cl.nodes["n1"].commit_index == 0)[1])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("stale_leader_steps_down_on_heal", '(lambda cl: (cl.elect("n1"), cl.partition({"n1"}, {"n2", "n3"}), cl.elect("n2"), cl.propose("n2", "v2"), cl.heal(), cl.heartbeat("n2"), cl.nodes["n1"].role == "follower" and cl.nodes["n1"].current_term == cl.nodes["n2"].current_term and cl.nodes["n1"].applied == ["v2"])[6])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("uncommitted_minority_entries_overwritten", '(lambda cl: (cl.elect("n1"), cl.partition({"n1"}, {"n2", "n3"}), cl.propose("n1", "ghost1"), cl.propose("n1", "ghost2"), cl.elect("n2"), cl.propose("n2", "real1"), cl.heal(), cl.heartbeat("n2"), cl.nodes["n1"].applied == ["real1"] and cl.nodes["n1"].last_log_index() == 1)[8])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("election_restriction_rejects_stale_log", '(lambda cl: (cl.elect("n1"), cl.propose("n1", "c1"), cl.propose("n1", "c2"), cl.partition({"n3"}, {"n1", "n2"}), cl.propose("n1", "c3"), cl.heal(), cl.elect("n3") is False)[6])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("election_restriction_higher_term_wins_over_longer", '(lambda cl: (cl.elect("n1"), cl.partition({"n1"}, {"n2", "n3"}), cl.propose("n1", "t1a"), cl.propose("n1", "t1b"), cl.elect("n2"), cl.propose("n2", "t2a"), cl.heal(), cl.elect("n1") is False and cl.elect("n2") is True)[7])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("one_vote_per_term_enforced", '(lambda n: (lambda r1, r2: r1[0][1]["vote_granted"] is True and r2[0][1]["vote_granted"] is False)(n.handle_message({"type": "RequestVote", "term": 2, "candidate_id": "n2", "last_log_index": 0, "last_log_term": 0}), n.handle_message({"type": "RequestVote", "term": 2, "candidate_id": "n3", "last_log_index": 0, "last_log_term": 0})))(raft_consensus.RaftNode("n1", ["n2", "n3"]))'),
            ("idempotent_vote_same_candidate", '(lambda n: (lambda r1, r2: r1[0][1]["vote_granted"] is True and r2[0][1]["vote_granted"] is True)(n.handle_message({"type": "RequestVote", "term": 2, "candidate_id": "n2", "last_log_index": 0, "last_log_term": 0}), n.handle_message({"type": "RequestVote", "term": 2, "candidate_id": "n2", "last_log_index": 0, "last_log_term": 0})))(raft_consensus.RaftNode("n1", ["n2", "n3"]))'),
            ("stale_shorter_append_does_not_truncate_matching_log", '(lambda cl: (cl.elect("n1"), cl.propose("n1", "c1"), cl.propose("n1", "c2"), cl.nodes["n2"].handle_message({"type": "AppendEntries", "term": cl.nodes["n1"].current_term, "leader_id": "n1", "prev_log_index": 0, "prev_log_term": 0, "entries": [raft_consensus.LogEntry(1, 1, "c1")], "leader_commit": 1}), cl.nodes["n2"].last_log_index() == 2)[4])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("figure8_old_term_entry_not_committed_directly", '(lambda cl: (cl.elect("n1"), cl.partition({"n1", "n2"}, {"n3", "n4", "n5"}), cl.propose("n1", "old_term_cmd"), cl.heal(), cl.partition({"n1", "n3", "n4"}, {"n2", "n5"}), cl.elect("n1"), cl.heartbeat("n1"), cl.nodes["n1"].commit_index == 0)[7])(raft_consensus.RaftCluster(["n1", "n2", "n3", "n4", "n5"]))'),
            ("figure8_old_term_commits_indirectly_with_current_term", '(lambda cl: (cl.elect("n1"), cl.partition({"n1", "n2"}, {"n3", "n4", "n5"}), cl.propose("n1", "old_term_cmd"), cl.heal(), cl.partition({"n1", "n3", "n4"}, {"n2", "n5"}), cl.elect("n1"), cl.propose("n1", "new_term_cmd"), cl.heartbeat("n1"), cl.nodes["n1"].commit_index == 2 and cl.nodes["n1"].applied == ["old_term_cmd", "new_term_cmd"])[8])(raft_consensus.RaftCluster(["n1", "n2", "n3", "n4", "n5"]))'),
            ("reject_stale_term_append_entries", '(lambda n: (n.handle_message({"type": "RequestVote", "term": 5, "candidate_id": "n2", "last_log_index": 0, "last_log_term": 0}), n.handle_message({"type": "AppendEntries", "term": 3, "leader_id": "n3", "prev_log_index": 0, "prev_log_term": 0, "entries": [], "leader_commit": 0})[0][1]["success"] is False)[1])(raft_consensus.RaftNode("n1", ["n2", "n3"]))'),
            ("snapshot_compaction_trims_and_rejects_uncommitted", '(lambda cl: (cl.elect("n1"), cl.propose("n1", "a"), cl.propose("n1", "b"), cl.propose("n1", "c"), cl.nodes["n1"].take_snapshot(2, {"k": "ab"}), _raises(ValueError, cl.nodes["n1"].take_snapshot, 5, {}) and cl.nodes["n1"].snapshot_index == 2 and cl.nodes["n1"].last_log_index() == 3)[5])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("install_snapshot_catches_up_lagging_follower", '(lambda cl: (cl.elect("n1"), cl.partition({"n3"}, {"n1", "n2"}), cl.propose("n1", "a"), cl.propose("n1", "b"), cl.propose("n1", "c"), cl.nodes["n1"].take_snapshot(2, {"state": "ab"}), cl.heal(), cl.heartbeat("n1"), cl.heartbeat("n1"), cl.nodes["n3"].snapshot_index == 2 and cl.nodes["n3"].snapshot_data == {"state": "ab"} and cl.nodes["n3"].commit_index == 3 and cl.nodes["n3"].last_log_index() == 3)[9])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("install_snapshot_preserves_subsequent_proposes", '(lambda cl: (cl.elect("n1"), cl.partition({"n3"}, {"n1", "n2"}), cl.propose("n1", "a"), cl.propose("n1", "b"), cl.nodes["n1"].take_snapshot(2, {"v": 2}), cl.heal(), cl.heartbeat("n1"), cl.propose("n1", "c"), cl.heartbeat("n1"), cl.nodes["n3"].snapshot_index == 2 and "c" in cl.nodes["n3"].applied and cl.nodes["n3"].commit_index == 3)[9])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
            ("five_node_quorum_survives_two_failures", '(lambda cl: (cl.elect("n1"), cl.partition({"n1", "n2", "n3"}, {"n4", "n5"}), cl.propose("n1", "x"), cl.propose("n1", "y"), cl.heartbeat("n1"), all(cl.nodes[k].applied == ["x", "y"] for k in ("n1", "n2", "n3")) and cl.nodes["n4"].applied == [])[5])(raft_consensus.RaftCluster(["n1", "n2", "n3", "n4", "n5"]))'),
            ("leader_commit_advances_followers_on_heartbeat", '(lambda cl: (cl.elect("n1"), cl.propose("n1", "m1"), cl.propose("n1", "m2"), cl.propose("n1", "m3"), cl.heartbeat("n1"), all(n.commit_index == 3 and n.applied == ["m1", "m2", "m3"] for n in cl.nodes.values()))[5])(raft_consensus.RaftCluster(["n1", "n2", "n3"]))'),
        ],
    },
]


def grade_hidden(workdir: str, mod_name: str | None, hidden_tests: list[tuple[str, str]]) -> dict:
    imp_line = f"import {mod_name}" if mod_name else "pass"
    driver = textwrap.dedent(f"""\
        import ast, inspect, json, os, sys
        from datetime import datetime, timezone
        from decimal import Decimal
        from zoneinfo import ZoneInfo
        sys.path.insert(0, os.getcwd())

        def _raises(exc_type, fn, *args, **kwargs):
            try:
                fn(*args, **kwargs)
            except exc_type:
                return True
            except Exception:
                return False
            return False

        try:
            {imp_line}
        except Exception as e:
            print(json.dumps({{"import_error": repr(e), "results": []}}))
            sys.exit(0)

        tests = {json.dumps(hidden_tests)}
        out = []
        for name, expr in tests:
            try:
                if ";" in expr and expr.lstrip().startswith("from "):
                    stmt, ev = expr.split(";", 1)
                    ns = dict(globals())
                    exec(stmt.strip(), ns)
                    ok = bool(eval(ev.strip(), ns))
                else:
                    ok = bool(eval(expr, globals()))
                out.append({{"name": name, "ok": ok, "err": None if ok else "AssertionFalse"}})
            except Exception as e:
                out.append({{"name": name, "ok": False, "err": f"{{type(e).__name__}}: {{e}}"}})
        print(json.dumps({{"import_error": None, "results": out}}))
    """)
    try:
        proc = subprocess.run([sys.executable, "-c", driver], cwd=workdir, capture_output=True, text=True, timeout=30)
        raw = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
        parsed = json.loads(raw)
        if parsed.get("import_error"):
            return {
                "passed_count": 0,
                "total_count": len(hidden_tests),
                "full_pass": False,
                "failed_names": [n for n, _ in hidden_tests],
                "import_error": parsed["import_error"],
            }
        results = parsed.get("results") or []
        passed_n = sum(1 for r in results if r.get("ok"))
        failed = [f"{r['name']}({r['err']})" for r in results if not r.get("ok")]
        return {
            "passed_count": passed_n,
            "total_count": len(hidden_tests),
            "full_pass": passed_n == len(hidden_tests),
            "failed_names": failed,
            "import_error": None,
        }
    except Exception as exc:
        return {
            "passed_count": 0,
            "total_count": len(hidden_tests),
            "full_pass": False,
            "failed_names": [f"runner_error({exc})"],
            "import_error": str(exc),
        }


def run_one(task_spec: dict, preset: str) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"uh_{task_spec['id']}_{preset}_") as td, \
         tempfile.TemporaryDirectory(prefix=f"smoke_{task_spec['id']}_") as smoke_td:
        if task_spec.get("setup_fn"):
            task_spec["setup_fn"](td)
        smoke_path = Path(smoke_td) / "_smoke.py"
        smoke_path.write_text(task_spec["smoke_script"], encoding="utf-8")
        (Path(td) / "_smoke.py").write_text(task_spec["smoke_script"], encoding="utf-8")

        res = solve_task(
            task=task_spec["task"],
            workdir=td,
            preset=preset,
            output_files=task_spec["output_files"],
            context_files=task_spec.get("context_files"),
            verify_cmd=f"PYTHONPATH=. {sys.executable} {smoke_path}",
            max_iters=2,
            timeout_s=90,
            task_id=f"uh_{task_spec['id']}_{preset}",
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

        print(
            f"  --> ULTRA-HARD GRADE [{task_spec['id']} / {preset}]: "
            f"{hidden['passed_count']}/{hidden['total_count']} (full={hidden['full_pass']}) "
            f"failed={hidden['failed_names'][:4]} | ps5={len(ps5_events)}",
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
            "calls": res["calls"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "board": res.get("board"),
            "ps5_events": ps5_events,
            "artifact_dir": res["artifact_dir"],
        }


def main() -> None:
    report: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if OUT_JSON.exists():
        try:
            report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            done_keys = {(r["task"], r["preset"]) for r in report}
        except Exception:
            report = []
            done_keys = set()

    # Default overnight order minimizes 4090 swaps (all 1x256K Swift -> 2x128K Swift -> Qwen4 35B)
    presets_to_run = tuple(sys.argv[1:]) if len(sys.argv) > 1 else (
        "swift-solo",
        "gvs5h-swift",
        "gvs5h-swift-swarm32k",
        "swift-2x128k-board",
        "gvs5h-qwen4-256k-board",
    )
    for preset in presets_to_run:
        for t in TASKS:
            if (t["id"], preset) in done_keys:
                print(f"Skipping completed {t['id']} : {preset}", flush=True)
                continue
            print(f"\n=== {t['id']} : {preset} ===", flush=True)
            row = run_one(t, preset)
            report.append(row)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== OVERNIGHT ULTRA-HARD SUITE COMPLETE ===")
    for preset in list(dict.fromkeys(r["preset"] for r in report)):
        sub = [r for r in report if r["preset"] == preset]
        hp = sum(r["hidden_passed"] for r in sub)
        ht = sum(r["hidden_total"] for r in sub)
        pf = sum(1 for r in sub if r["hidden_full_pass"])
        el = sum(r["elapsed_s"] for r in sub)
        ct = sum(r["completion_tokens"] for r in sub)
        print(f"  {preset:22s}: {hp}/{ht} ({100.0 * hp / max(1, ht):.1f}%) | perf={pf}/{len(sub)} | time={el/60:.1f}m | ctok={ct/1000:.1f}K")


if __name__ == "__main__":
    main()
