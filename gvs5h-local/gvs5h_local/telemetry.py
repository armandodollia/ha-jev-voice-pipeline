"""Bounded SQLite EWMA telemetry store for adaptive GVS5H routing and batch scheduling.

Records real verified outcomes and throughput observations by (model, profile, domain):
- Excludes unit-test mocks (<2s unless explicitly marked real), cancelled runs,
  infrastructure/transport failures, and unverified completions from pass-rate updates.
- Tracks EWMA decode tok/s, prefill tok/s, swap duration, Beta-smoothed pass rate,
  and a 5-minute rolling consecutive-error circuit breaker.
- Clamps routing utility adjustments to +/-15% with a minimum sample threshold (N >= 5)
  and 24-hour exponential decay back toward catalog priors.
"""

from __future__ import annotations

import math
import os
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


DEFAULT_DB_PATH = Path(
    os.path.expanduser(os.environ.get("GVS5H_TELEMETRY_DB", "~/.local/state/gvs5h-local/telemetry.db"))
)

MIN_SAMPLES_FOR_ADAPT = 5
MAX_UTILITY_DELTA = 0.15
DECAY_HALF_LIFE_S = 24.0 * 3600.0
CIRCUIT_BREAKER_WINDOW_S = 300.0
CIRCUIT_BREAKER_THRESHOLD = 3
EWMA_ALPHA = 0.25


class TelemetryStore:
    """Thread-safe SQLite-backed EWMA telemetry and error circuit breaker."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is not None:
            self.db_path = Path(os.path.expanduser(str(db_path)))
        else:
            env_db = os.environ.get("GVS5H_TELEMETRY_DB", "").strip()
            if env_db:
                self.db_path = Path(os.path.expanduser(env_db))
            elif "unittest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
                self.db_path = Path(tempfile.gettempdir()) / f"gvs5h_test_telemetry_{os.getpid()}.sqlite"
            else:
                self.db_path = DEFAULT_DB_PATH
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            try:
                conn = self._connect()
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS model_stats (
                            model TEXT NOT NULL,
                            profile TEXT NOT NULL,
                            domain TEXT NOT NULL,
                            ewma_decode_tps REAL,
                            ewma_prefill_tps REAL,
                            ewma_swap_s REAL,
                            pass_alpha REAL NOT NULL DEFAULT 2.0,
                            pass_beta REAL NOT NULL DEFAULT 1.0,
                            n_verified INTEGER NOT NULL DEFAULT 0,
                            n_speed INTEGER NOT NULL DEFAULT 0,
                            consecutive_errors INTEGER NOT NULL DEFAULT 0,
                            last_error_ts REAL NOT NULL DEFAULT 0.0,
                            updated_ts REAL NOT NULL DEFAULT 0.0,
                            PRIMARY KEY (model, profile, domain)
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS run_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            ts REAL NOT NULL,
                            run_id TEXT,
                            requested_model TEXT,
                            served_model TEXT,
                            profile TEXT,
                            domain TEXT,
                            outcome TEXT,
                            verified INTEGER NOT NULL DEFAULT 0,
                            passed INTEGER NOT NULL DEFAULT 0,
                            elapsed_s REAL,
                            decode_tps REAL,
                            prefill_tps REAL,
                            swap_s REAL,
                            is_mock INTEGER NOT NULL DEFAULT 0
                        )
                        """
                    )
                    conn.commit()
                finally:
                    conn.close()
            except Exception:
                pass

    def record_speed(
        self,
        model: str,
        *,
        profile: str = "",
        domain: str = "default",
        decode_tps: float | None = None,
        prefill_tps: float | None = None,
        swap_s: float | None = None,
        ok: bool = True,
        now_ts: float | None = None,
    ) -> None:
        """Record a live inference or swap timing observation (and error circuit breaker state)."""
        if not model:
            return
        ts = float(now_ts if now_ts is not None else time.time())
        prof = str(profile or model)
        dom = str(domain or "default")
        with self._lock:
            try:
                conn = self._connect()
                try:
                    row = conn.execute(
                        "SELECT * FROM model_stats WHERE model=? AND profile=? AND domain=?",
                        (model, prof, dom),
                    ).fetchone()
                    if row is None:
                        cur_dec = float(decode_tps) if (decode_tps and decode_tps > 0) else None
                        cur_pre = float(prefill_tps) if (prefill_tps and prefill_tps > 0) else None
                        cur_swp = float(swap_s) if (swap_s is not None and swap_s >= 0) else None
                        n_spd = 1 if (cur_dec is not None or cur_pre is not None) else 0
                        cerr = 0 if ok else 1
                        lerr = 0.0 if ok else ts
                        conn.execute(
                            """
                            INSERT INTO model_stats
                                (model, profile, domain, ewma_decode_tps, ewma_prefill_tps, ewma_swap_s,
                                 n_speed, consecutive_errors, last_error_ts, updated_ts)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (model, prof, dom, cur_dec, cur_pre, cur_swp, n_spd, cerr, lerr, ts),
                        )
                    else:
                        cur_dec = row["ewma_decode_tps"]
                        if decode_tps and decode_tps > 0:
                            cur_dec = float(decode_tps) if cur_dec is None else (
                                (1.0 - EWMA_ALPHA) * float(cur_dec) + EWMA_ALPHA * float(decode_tps)
                            )
                        cur_pre = row["ewma_prefill_tps"]
                        if prefill_tps and prefill_tps > 0:
                            cur_pre = float(prefill_tps) if cur_pre is None else (
                                (1.0 - EWMA_ALPHA) * float(cur_pre) + EWMA_ALPHA * float(prefill_tps)
                            )
                        cur_swp = row["ewma_swap_s"]
                        if swap_s is not None and swap_s >= 0:
                            cur_swp = float(swap_s) if cur_swp is None else (
                                (1.0 - EWMA_ALPHA) * float(cur_swp) + EWMA_ALPHA * float(swap_s)
                            )
                        n_spd = int(row["n_speed"] or 0) + (1 if (decode_tps or prefill_tps) else 0)
                        if ok:
                            cerr = 0
                            lerr = float(row["last_error_ts"] or 0.0)
                        else:
                            prev_err_ts = float(row["last_error_ts"] or 0.0)
                            if prev_err_ts and (ts - prev_err_ts) <= CIRCUIT_BREAKER_WINDOW_S:
                                cerr = int(row["consecutive_errors"] or 0) + 1
                            else:
                                cerr = 1
                            lerr = ts
                        conn.execute(
                            """
                            UPDATE model_stats
                            SET ewma_decode_tps=?, ewma_prefill_tps=?, ewma_swap_s=?,
                                n_speed=?, consecutive_errors=?, last_error_ts=?, updated_ts=?
                            WHERE model=? AND profile=? AND domain=?
                            """,
                            (cur_dec, cur_pre, cur_swp, n_spd, cerr, lerr, ts, model, prof, dom),
                        )
                    conn.commit()
                finally:
                    conn.close()
            except Exception:
                pass

    def record_outcome(
        self,
        *,
        requested_model: str,
        served_model: str | None = None,
        profile: str = "",
        domain: str = "default",
        passed: bool,
        verified: bool = True,
        cancelled: bool = False,
        infra_error: bool = False,
        elapsed_s: float = 0.0,
        decode_tps: float | None = None,
        prefill_tps: float | None = None,
        swap_s: float | None = None,
        run_id: str = "",
        allow_fast_real: bool = False,
        now_ts: float | None = None,
    ) -> bool:
        """Record a solver run outcome. Returns True if counted toward pass-rate learning.

        Excludes mock/synthetic sub-2s runs (unless allow_fast_real=True), cancelled runs,
        infrastructure failures, and unverified runs from pass-rate statistics.
        """
        actual_model = str(served_model or requested_model or "").strip()
        if not actual_model:
            return False
        ts = float(now_ts if now_ts is not None else time.time())
        prof = str(profile or actual_model)
        dom = str(domain or "default")
        is_mock = (not allow_fast_real) and (elapsed_s < 2.0)

        if cancelled:
            outcome = "cancelled"
        elif infra_error:
            outcome = "infra_error"
        elif not verified:
            outcome = "unverified"
        else:
            outcome = "passed" if passed else "failed"

        counted = bool(verified and not cancelled and not infra_error and not is_mock)

        with self._lock:
            try:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO run_events
                            (ts, run_id, requested_model, served_model, profile, domain,
                             outcome, verified, passed, elapsed_s, decode_tps, prefill_tps, swap_s, is_mock)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ts,
                            run_id,
                            requested_model,
                            actual_model,
                            prof,
                            dom,
                            outcome,
                            int(verified),
                            int(passed),
                            float(elapsed_s),
                            decode_tps,
                            prefill_tps,
                            swap_s,
                            int(is_mock),
                        ),
                    )
                    if counted:
                        row = conn.execute(
                            "SELECT * FROM model_stats WHERE model=? AND profile=? AND domain=?",
                            (actual_model, prof, dom),
                        ).fetchone()
                        if row is None:
                            pa = 3.0 if passed else 2.0
                            pb = 1.0 if passed else 2.0
                            conn.execute(
                                """
                                INSERT INTO model_stats
                                    (model, profile, domain, pass_alpha, pass_beta, n_verified, updated_ts)
                                VALUES (?, ?, ?, ?, ?, 1, ?)
                                """,
                                (actual_model, prof, dom, pa, pb, ts),
                            )
                        else:
                            pa = float(row["pass_alpha"] or 2.0) + (1.0 if passed else 0.0)
                            pb = float(row["pass_beta"] or 1.0) + (0.0 if passed else 1.0)
                            nv = int(row["n_verified"] or 0) + 1
                            conn.execute(
                                """
                                UPDATE model_stats
                                SET pass_alpha=?, pass_beta=?, n_verified=?, updated_ts=?
                                WHERE model=? AND profile=? AND domain=?
                                """,
                                (pa, pb, nv, ts, actual_model, prof, dom),
                            )
                    conn.commit()
                finally:
                    conn.close()
            except Exception:
                pass

        if infra_error:
            self.record_speed(actual_model, profile=prof, domain=dom, ok=False, now_ts=ts)
        elif not cancelled and not is_mock and (decode_tps or prefill_tps or swap_s is not None):
            self.record_speed(
                actual_model,
                profile=prof,
                domain=dom,
                decode_tps=decode_tps,
                prefill_tps=prefill_tps,
                swap_s=swap_s,
                ok=True,
                now_ts=ts,
            )
        return counted

    def get_model_stats(
        self,
        model: str,
        *,
        profile: str = "",
        domain: str = "default",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Return merged stats for (model, profile, domain) with decay and circuit breaker state."""
        ts = float(now_ts if now_ts is not None else time.time())
        prof = str(profile or model)
        dom = str(domain or "default")
        with self._lock:
            try:
                conn = self._connect()
                try:
                    row = conn.execute(
                        "SELECT * FROM model_stats WHERE model=? AND profile=? AND domain=?",
                        (model, prof, dom),
                    ).fetchone()
                    if row is None and dom != "default":
                        row = conn.execute(
                            "SELECT * FROM model_stats WHERE model=? AND profile=? AND domain='default'",
                            (model, prof),
                        ).fetchone()
                    if row is None:
                        row = conn.execute(
                            "SELECT * FROM model_stats WHERE model=? ORDER BY updated_ts DESC LIMIT 1",
                            (model,),
                        ).fetchone()
                finally:
                    conn.close()
            except Exception:
                row = None

        if row is None:
            return {
                "model": model,
                "ewma_decode_tps": None,
                "ewma_prefill_tps": None,
                "ewma_swap_s": None,
                "pass_rate": None,
                "n_verified": 0,
                "n_speed": 0,
                "circuit_open": False,
                "consecutive_errors": 0,
                "utility_delta": 0.0,
            }

        age_s = max(0.0, ts - float(row["updated_ts"] or 0.0))
        decay = math.pow(0.5, age_s / DECAY_HALF_LIFE_S) if age_s > 0 else 1.0
        n_ver = int(row["n_verified"] or 0)
        pa = float(row["pass_alpha"] or 2.0)
        pb = float(row["pass_beta"] or 1.0)
        raw_pass = pa / (pa + pb) if (pa + pb) > 0 else 0.67
        # Prior mean is 2/(2+1) = 0.6667; only apply delta when N >= MIN_SAMPLES_FOR_ADAPT
        if n_ver >= MIN_SAMPLES_FOR_ADAPT:
            delta = (raw_pass - 0.6667) * 0.45 * decay
            delta = max(-MAX_UTILITY_DELTA, min(MAX_UTILITY_DELTA, delta))
        else:
            delta = 0.0

        last_err_ts = float(row["last_error_ts"] or 0.0)
        cerr = int(row["consecutive_errors"] or 0)
        circuit_open = bool(
            cerr >= CIRCUIT_BREAKER_THRESHOLD
            and last_err_ts > 0
            and (ts - last_err_ts) <= CIRCUIT_BREAKER_WINDOW_S
        )

        return {
            "model": model,
            "ewma_decode_tps": row["ewma_decode_tps"],
            "ewma_prefill_tps": row["ewma_prefill_tps"],
            "ewma_swap_s": row["ewma_swap_s"],
            "pass_rate": round(raw_pass, 4) if n_ver > 0 else None,
            "n_verified": n_ver,
            "n_speed": int(row["n_speed"] or 0),
            "circuit_open": circuit_open,
            "consecutive_errors": cerr,
            "utility_delta": round(delta, 4),
            "decay": round(decay, 4),
        }

    def record_upstream_error(self, model: str, *, profile: str = "", domain: str = "default") -> None:
        self.record_speed(model=model, profile=profile, domain=domain, ok=False)

    def is_circuit_open(self, model: str, *, domain: str = "default") -> bool:
        return bool(self.get_model_stats(model, domain=domain).get("circuit_open"))

    def snapshot_for_model(self, model: str, *, domain: str = "default") -> dict[str, Any]:
        st = self.get_model_stats(model, domain=domain)
        st["n"] = st.get("n_verified", 0)
        return st

    def snapshot_all(self, now_ts: float | None = None) -> dict[str, dict[str, Any]]:
        """Return a per-model stats dict suitable for passing to select_route()."""
        ts = float(now_ts if now_ts is not None else time.time())
        models: set[str] = set()
        with self._lock:
            try:
                conn = self._connect()
                try:
                    for r in conn.execute("SELECT DISTINCT model FROM model_stats"):
                        if r["model"]:
                            models.add(str(r["model"]))
                finally:
                    conn.close()
            except Exception:
                return {}
        return {m: self.get_model_stats(m, now_ts=ts) for m in models}


def compute_dynamic_tail_cutoff(
    fast_slots: int,
    fast_slot_tps: float,
    slow_slot_tps: float,
) -> int:
    """Compute batch tail_cutoff dynamically from loaded per-slot decode tok/s ratios.

    Formula: ceil(fast_slots * (fast_slot_tps / slow_slot_tps)), clamped to [1, fast_slots].
    """
    fs = max(1, int(fast_slots))
    ft = max(1.0, float(fast_slot_tps or 1.0))
    st = max(1.0, float(slow_slot_tps or 1.0))
    raw = math.ceil(fs * (ft / st))
    return max(1, min(fs, raw))


_DEFAULT_STORE: TelemetryStore | None = None
_STORE_LOCK = threading.Lock()


def get_telemetry_store(db_path: str | Path | None = None) -> TelemetryStore:
    global _DEFAULT_STORE
    if db_path is not None:
        return TelemetryStore(db_path)
    with _STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = TelemetryStore()
        return _DEFAULT_STORE
