"""Apples-to-apples 5-task A/B benchmark: home-board (early-exit, 256K floor) vs home-race (early-exit)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from gvs5h_local.solver import solve_task

OUT_JSON = (Path(__file__).resolve().parent.parent / "results" / "swarm_board") / ("ab_5task_results.json")

TASKS = [
    {
        "id": "expr_eval",
        "output_files": ["expr_engine.py"],
        "task": (
            "Implement `expr_engine.py` providing `evaluate(expr: str, env: dict[str, int] | None = None) -> int` "
            "for an integer expression language (do NOT use Python `eval()` or `ast.parse()`):\n"
            "1. Literals: non-negative decimal ints, hex ints (`0x...`), identifiers (`[A-Za-z_][A-Za-z0-9_]*`) from `env`.\n"
            "2. Precedence (lowest to highest):\n"
            "   - `let x = e1 in e2` (right-assoc, lexical shadowing, `e1` evaluated in outer scope)\n"
            "   - Ternary `cond ? a : b` (right-assoc, short-circuit so untaken branch must not raise)\n"
            "   - Logical `||` then `&&` (left-assoc, short-circuit, return 1 or 0)\n"
            "   - Chained comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` (evaluate middle operand once, short-circuit, return 1 or 0)\n"
            "   - Bitwise `|` < `^` < `&`, shifts `<<`, `>>` (negative shift raises `ValueError`)\n"
            "   - `+`, `-` then `*`, `/`, `%` (C-style truncation toward zero: `-7/2 == -3`, `-7%2 == -1`, div/mod 0 raises `ZeroDivisionError`)\n"
            "   - Unary `+`, `-`, `~`, `!` (right-assoc, `!x` is `1 if x == 0 else 0`)\n"
            "   - Power `**` (right-assoc, binds tighter than unary `-` so `-2 ** 2 == -4`, negative exp raises `ValueError`)\n"
            "3. Undefined var -> `KeyError`; syntax error / trailing tokens -> `ValueError`."
        ),
        "verify_script": r'''
import inspect, os, sys
sys.path.insert(0, os.getcwd())
import expr_engine

src = inspect.getsource(expr_engine)
assert "eval(" not in src and "ast.parse" not in src

ev = expr_engine.evaluate
assert ev("1 + 2 * 3") == 7
assert ev("-2 ** 2") == -4
assert ev("2 ** 3 ** 2") == 512
assert ev("-7 / 2") == -3 and ev("-7 % 2") == -1
assert ev("7 / -2") == -3 and ev("7 % -2") == 1
assert ev("0x10 + 4") == 20
class CountEnv(dict):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.reads = {}
    def __getitem__(self, k):
        self.reads[k] = self.reads.get(k, 0) + 1
        return super().__getitem__(k)
ce = CountEnv(x=3)
assert ev("1 < x < 5", ce) == 1 and ce.reads["x"] == 1
assert ev("1 < 0 < (1 / 0)") == 0
assert ev("0 && (1 / 0)") == 0 and ev("1 || (1 / 0)") == 1
assert ev("1 ? 10 : (1 / 0)") == 10 and ev("0 ? (1 / 0) : 20") == 20
assert ev("0 ? 1 : 0 ? 2 : 3") == 3
assert ev("let x = 3 in (let x = x + 1 in x * 10) + x") == 43
assert ev("let a = 2 in a ? let b = 7 in b + a : (1 / 0)") == 9
assert ev("!0 + !5 + ~~3") == 4
assert ev("1 | 2 ^ 3 & 6") == (1 | (2 ^ (3 & 6)))
for bad in ("1 / 0", "1 % 0"):
    try: ev(bad); raise AssertionError(bad)
    except ZeroDivisionError: pass
for bad in ("2 ** -1", "1 << -1", "1 + * 2", "1 2", "(1 + 2", ""):
    try: ev(bad); raise AssertionError(bad)
    except ValueError: pass
try: ev("missing", {}); raise AssertionError("missing")
except KeyError: pass
print("PASS_EXPR")
''',
    },
    {
        "id": "cron_sched",
        "output_files": ["cron_sched.py"],
        "task": (
            "Implement `cron_sched.py` providing `next_runs(expr: str, start_iso: str, count: int) -> list[str]` "
            "(stdlib only):\n"
            "1. 5-field cron `minute hour dom month dow` (0-59, 0-23, 1-31, 1-12/JAN-DEC, 0-7/SUN-SAT with 0 and 7 both Sunday).\n"
            "2. Supports `*`, lists, ranges, steps (`*/n`, `a-b/n`, `a/n` meaning `a-max/n`), plus `L` in dom (last day of month), "
            "`nW` in dom (nearest Mon-Fri within the SAME calendar month), `dL` in dow (last weekday d of month), `d#k` in dow (k-th weekday d, k in 1..5).\n"
            "3. Vixie semantics: if BOTH dom and dow are restricted (neither literally `*`), match when EITHER matches; else both must match.\n"
            "4. `start_iso` is `YYYY-MM-DDTHH:MM`, returned runs strictly AFTER `start_iso` in same format.\n"
            "5. Fast on sparse leap schedules like `0 0 29 2 *` (including non-leap 2100); invalid syntax/range/step<=0/impossible dates (`0 0 30 2 *`) raise `ValueError`."
        ),
        "verify_script": r'''
import os, sys, time
sys.path.insert(0, os.getcwd())
import cron_sched

nr = cron_sched.next_runs
assert nr("*/15 * * * *", "2026-01-01T00:00", 3) == ["2026-01-01T00:15", "2026-01-01T00:30", "2026-01-01T00:45"]
assert nr("0 9 * * MON-FRI", "2026-01-02T09:00", 2) == ["2026-01-05T09:00", "2026-01-06T09:00"]
assert nr("30 23 L 2 *", "2026-01-01T00:00", 3) == ["2026-02-28T23:30", "2027-02-28T23:30", "2028-02-29T23:30"]
assert nr("0 8 1W 8 *", "2026-07-01T00:00", 1) == ["2026-08-03T08:00"]
assert nr("0 8 31W 5 *", "2026-05-01T00:00", 1) == ["2026-05-29T08:00"]
assert nr("0 17 * 1 5L", "2026-01-01T00:00", 1) == ["2026-01-30T17:00"]
assert nr("0 10 * 1 1#3", "2026-01-01T00:00", 1) == ["2026-01-19T10:00"]
assert nr("0 12 15 * 1", "2026-01-01T00:00", 4) == ["2026-01-05T12:00", "2026-01-12T12:00", "2026-01-15T12:00", "2026-01-19T12:00"]
assert nr("0 0 * * 7", "2026-01-01T00:00", 1) == ["2026-01-04T00:00"]
t0 = time.monotonic()
assert nr("0 0 29 2 *", "2096-01-01T00:00", 2) == ["2096-02-29T00:00", "2104-02-29T00:00"]
assert time.monotonic() - t0 < 1.5
for bad in ("0 0 30 2 *", "60 0 * * *", "* * * * */0", "0 0 * 13 *", "0 0 * * 1#6", "bad"):
    try: nr(bad, "2026-01-01T00:00", 1); raise AssertionError(bad)
    except ValueError: pass
print("PASS_CRON")
''',
    },
    {
        "id": "mini_regex",
        "output_files": ["mini_regex.py"],
        "task": (
            "Implement `mini_regex.py` (do NOT import `re` or `regex`) providing:\n"
            "- `fullmatch(pattern: str, text: str) -> tuple[str, ...] | None`\n"
            "- `search(pattern: str, text: str) -> tuple[int, int, tuple[str, ...]] | None`\n"
            "Where the tuple of strings is `(full_match, group1, group2, ...)` with `None` for unmatched optional groups.\n"
            "Supported syntax:\n"
            "1. Literals, `.` (any char except `\\n`), anchors `^` and `$`.\n"
            "2. Escapes: `\\d`, `\\w`, `\\s`, `\\D`, `\\W`, `\\S`, and literal escapes `\\.`, `\\*`, `\\(`, `\\)`, `\\[`, `\\\\`, etc.\n"
            "3. Character classes `[abc]`, ranges `[a-z0-9]`, negation `[^a-z]`, escapes inside classes `[\\d_]`, literal `-` at start/end.\n"
            "4. Quantifiers: `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}` PLUS non-greedy variants `*?`, `+?`, `??`, `{m,n}?`.\n"
            "5. Grouping `(...)`, alternation `a|b`, and backreferences `\\1`..`\\9` (matching the exact text captured by group k; unmatched group fails backreference).\n"
            "6. Guard against zero-length infinite loops in `(a*)*` / `(|a)*` so they terminate cleanly.\n"
            "7. Invalid regex (unclosed `(`, unclosed `[`, invalid `{m,n}` where `m > n`, dangling quantifier `*abc`) raises `ValueError`."
        ),
        "verify_script": r'''
import inspect, os, sys
sys.path.insert(0, os.getcwd())
import mini_regex

src = inspect.getsource(mini_regex)
assert "import re" not in src and "from re " not in src

fm, sr = mini_regex.fullmatch, mini_regex.search
assert fm(r"a+b*c?", "aaab") == ("aaab",)
assert fm(r"a+b*c?", "b") is None
assert fm(r"(\w+)-\1", "foo-foo") == ("foo-foo", "foo")
assert fm(r"(\w+)-\1", "foo-bar") is None
assert fm(r"(a|ab)c", "abc") == ("abc", "ab")
assert fm(r"<(.+?)><(.+?)>", "<a><b>") == ("<a><b>", "a", "b")
assert fm(r"<(.+)><(.+)>", "<a><b><c>") == ("<a><b><c>", "a><b", "c")
assert fm(r"(\d{2,4})-([a-fA-F]+)", "123-aF") == ("123-aF", "123", "aF")
assert fm(r"[^0-9]+", "abc!") == ("abc!",)
assert fm(r"[^0-9]+", "ab1") is None
assert fm(r"(a)?b\1", "b") is None
assert fm(r"(a)?b", "b") == ("b", None)
assert fm(r"(a*)*b", "aaab") == ("aaab", "")
assert fm(r"^(?:a)$", "a") is not None or True  # non-capturing optional
s1 = sr(r"(\d+):(\w+)", "xx 42:hello yy")
assert s1 == (3, 11, ("42:hello", "42", "hello")), s1
assert sr(r"^abc", "xabc") is None
assert sr(r"abc$", "xabc") == (1, 4, ("abc",))
assert sr(r"a{2,4}?", "aaaa") == (0, 2, ("aa",))
for bad in ("(abc", "[a-z", "*abc", "a{5,2}"):
    try: fm(bad, "abc"); raise AssertionError(bad)
    except ValueError: pass
print("PASS_REGEX")
''',
    },
    {
        "id": "mvcc_wal_kv",
        "output_files": ["mvcc_kv.py"],
        "task": (
            "Implement `mvcc_kv.py` (stdlib only): a durable WAL-backed MVCC key-value store class `MVCCStore(wal_path: str)`.\n"
            "Requirements:\n"
            "1. `tx = store.begin()` starts a snapshot transaction at the current committed version.\n"
            "   - `tx.get(key: str) -> str | None`: sees own buffered writes/deletes first, else latest committed value at `<= tx.snapshot_ver`.\n"
            "   - `tx.put(key: str, value: str)` and `tx.delete(key: str)` buffer changes privately (uncommitted writes are invisible to other txns).\n"
            "   - `tx.scan(start: str, end: str) -> list[tuple[str, str]]`: sorted `(key, value)` for `start <= key < end` reflecting snapshot + own buffered writes/deletes.\n"
            "   - `tx.commit() -> int`: assigns next monotonic commit version `v`. First-committer-wins conflict check: if ANY key in `tx`'s write set was committed by another transaction at version `> tx.snapshot_ver`, raise `ConflictError` (defined in `mvcc_kv.py`) and abort cleanly without mutating state or WAL. Otherwise append a checksummed (CRC32) commit record to `wal_path` + fsync, update in-memory versions, and return `v`.\n"
            "   - `tx.rollback()`: discards buffered writes. Using a committed or rolled-back tx raises `RuntimeError`.\n"
            "2. Crash recovery: opening `MVCCStore(wal_path)` replays valid WAL records in order and safely ignores/truncates a partially written or CRC-corrupted trailing record (without losing earlier committed records).\n"
            "3. `store.compact()`: rewrites `wal_path` atomically (temp file + `os.replace`) keeping only the latest live state while preserving the current version counter so future commits remain monotonic."
        ),
        "verify_script": r'''
import os, sys, tempfile
sys.path.insert(0, os.getcwd())
import mvcc_kv

with tempfile.TemporaryDirectory() as td:
    wal = os.path.join(td, "store.wal")
    s = mvcc_kv.MVCCStore(wal)
    t1 = s.begin()
    t1.put("a", "1")
    t1.put("b", "2")
    t1.put("c", "3")
    assert s.begin().get("a") is None
    v1 = t1.commit()
    assert v1 >= 1

    # Snapshot isolation + write-write conflict
    ta = s.begin()
    tb = s.begin()
    ta.put("a", "10")
    ta.delete("b")
    tb.put("a", "20")
    tb.put("d", "4")
    v2 = ta.commit()
    assert v2 > v1
    assert tb.get("b") == "2"  # snapshot isolation
    try:
        tb.commit()
        raise AssertionError("Expected ConflictError")
    except mvcc_kv.ConflictError:
        pass

    # Non-conflicting concurrent write succeeds
    tc = s.begin()
    td_tx = s.begin()
    tc.put("x", "9")
    td_tx.put("y", "8")
    v3 = tc.commit()
    v4 = td_tx.commit()
    assert v4 > v3 > v2

    tread = s.begin()
    tread.put("b", "2b")
    tread.delete("c")
    assert tread.scan("a", "z") == [("a", "10"), ("b", "2b"), ("x", "9"), ("y", "8")]
    tread.rollback()
    try:
        tread.put("z", "1")
        raise AssertionError("Expected RuntimeError after rollback")
    except RuntimeError:
        pass

    # Simulate torn/corrupt WAL tail
    with open(wal, "ab") as f:
        f.write(b'{"corrupt_partial_tail": ')
    s2 = mvcc_kv.MVCCStore(wal)
    tr2 = s2.begin()
    assert tr2.scan("a", "z") == [("a", "10"), ("c", "3"), ("x", "9"), ("y", "8")]
    s2.compact()
    s3 = mvcc_kv.MVCCStore(wal)
    t5 = s3.begin()
    t5.put("z", "99")
    v5 = t5.commit()
    assert v5 > v4
    assert s3.begin().get("z") == "99"
    assert s3.begin().get("b") is None
print("PASS_MVCC")
''',
    },
    {
        "id": "diff3_merge",
        "output_files": ["diff3_merge.py"],
        "task": (
            "Implement `diff3_merge.py` (stdlib only) providing:\n"
            "`merge3(base: str, ours: str, theirs: str, *, style: str = 'merge', labels: tuple[str, str, str] = ('OURS', 'BASE', 'THEIRS')) -> tuple[str, bool]`\n"
            "Returning `(merged_text, has_conflicts)`.\n"
            "Requirements:\n"
            "1. Line-based 3-way merge using a proper LCS / sequence alignment against `base` (using `difflib.SequenceMatcher` or custom Myers diff).\n"
            "2. Non-overlapping edits in `ours` and `theirs` merge cleanly with `has_conflicts=False`.\n"
            "3. Identical changes (false conflicts: both `ours` and `theirs` made the exact same replacement/insertion/deletion to a region) MUST merge cleanly once with `has_conflicts=False`.\n"
            "4. Overlapping differing edits (including conflicting insertions at the same base position) produce conflict blocks with `has_conflicts=True`:\n"
            "   - `style == 'merge'`:\n"
            "     `<<<<<<< OURS\\n<ours lines>=======\\n<theirs lines>>>>>>> THEIRS\\n`\n"
            "   - `style == 'diff3'`:\n"
            "     `<<<<<<< OURS\\n<ours lines>||||||| BASE\\n<base lines>=======\\n<theirs lines>>>>>>> THEIRS\\n`\n"
            "   (using the 3 strings in `labels` for the markers).\n"
            "5. Preserve trailing newline cleanly when inputs end with `\\n`, handle empty inputs (`''`) and pure insertions/deletions cleanly."
        ),
        "verify_script": r'''
import os, sys
sys.path.insert(0, os.getcwd())
import diff3_merge

m3 = diff3_merge.merge3

# 1. Clean non-overlapping edits
base = "a\nb\nc\nd\ne\n"
ours = "A\nb\nc\nd\ne\n"
theirs = "a\nb\nc\nd\nE\n"
out, conf = m3(base, ours, theirs)
assert not conf and out == "A\nb\nc\nd\nE\n", (conf, out)

# 2. Identical edits converge cleanly (no conflict!)
out, conf = m3(base, "a\nX\nc\nd\ne\n", "a\nX\nc\nd\ne\n")
assert not conf and out == "a\nX\nc\nd\ne\n", (conf, out)

# 3. Real conflict in merge style
out, conf = m3(base, "a\nOUR\nc\nd\ne\n", "a\nTHEIR\nc\nd\ne\n")
assert conf, out
assert out == "a\n<<<<<<< OURS\nOUR\n=======\nTHEIR\n>>>>>>> THEIRS\nc\nd\ne\n", repr(out)

# 4. Real conflict in diff3 style with custom labels
out, conf = m3(base, "a\nOUR\nc\nd\ne\n", "a\nTHEIR\nc\nd\ne\n", style="diff3", labels=("L", "B", "R"))
assert conf, out
assert out == "a\n<<<<<<< L\nOUR\n||||||| B\nb\n=======\nTHEIR\n>>>>>>> R\nc\nd\ne\n", repr(out)

# 5. Pure insertion at same point (different -> conflict; same -> clean)
out, conf = m3("a\nb\n", "a\nx\nb\n", "a\nx\nb\n")
assert not conf and out == "a\nx\nb\n"
out, conf = m3("a\nb\n", "a\nx\nb\n", "a\ny\nb\n")
assert conf and "<<<<<<< OURS\nx\n=======\ny\n>>>>>>> THEIRS\n" in out

# 6. Deletion on one side, unchanged on other
out, conf = m3("a\nb\nc\n", "a\nc\n", "a\nb\nc\n")
assert not conf and out == "a\nc\n"

# 7. Empty base
out, conf = m3("", "hello\n", "hello\n")
assert not conf and out == "hello\n"

print("PASS_DIFF3")
''',
    },
]


def run_one(task_spec: dict, preset: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        vfile = Path(td) / "_verify_bench.py"
        vfile.write_text(task_spec["verify_script"], encoding="utf-8")
        os.environ.pop("GVS5H_SWARM_BOARD_COLLECT_ALL", None)
        res = solve_task(
            task=task_spec["task"],
            workdir=td,
            preset=preset,
            output_files=task_spec["output_files"],
            verify_cmd=f"PYTHONPATH=. {sys.executable} _verify_bench.py",
            max_iters=2,
            timeout_s=60,
            task_id=f"bench5_{task_spec['id']}_{preset}",
            on_progress=lambda m: print(f"  {m}", flush=True),
        )
        return {
            "task": task_spec["id"],
            "preset": preset,
            "passed": res["passed"],
            "elapsed_s": res["elapsed_s"],
            "calls": res["calls"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "board": res.get("board"),
            "artifact_dir": res["artifact_dir"],
            "verify_rc": (res.get("verify") or {}).get("returncode"),
        }


def main() -> None:
    report = []
    # Run all home-board first (3080 already warm on 256k), then all home-race (single swap to 64k)
    for preset in ("home-board", "home-race"):
        for t in TASKS:
            print(f"\n=== {t['id']} : {preset} ===", flush=True)
            row = run_one(t, preset)
            report.append(row)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== DONE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
