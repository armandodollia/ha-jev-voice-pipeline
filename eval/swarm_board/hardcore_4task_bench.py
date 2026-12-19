"""Hardcore 4-Task Hidden-Grader Benchmark (76 hidden edge-case assertions):
  1. jsonpath_rfc9535 (20 hidden tests) — RFC 9535 JSONPath engine
  2. rrule_rfc5545    (18 hidden tests) — RFC 5545 RRULE + ZoneInfo DST + EXDATE
  3. sql_3vl          (20 hidden tests) — SQL 3-valued logic + LEFT JOIN + GROUP BY + subqueries
  4. unified_patch    (18 hidden tests) — Multi-file unified diff patch applier w/ fuzz, reverse, EOF, CRLF

Compares 3 presets head-to-head on all 4 tasks:
  - home-board (all-Qwen4: 2x 4090 512K + M5 Pro 1M + 3080 256K + live PS5 + auto peer cross-test)
  - home-race  (all-Qwen4 baseline)
  - apex-board (125B Swift lead + M5 Pro 1M + 2x 3080 64K + live PS5 + auto peer cross-test)

Workers ONLY see an immutable 2-case happy-path smoke test; external hidden tests grade after solve_task.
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
OUT_JSON = Path(__file__).resolve().parent.parent / "results" / "swarm_board" / "hardcore_4task_6way_results.json"

TASKS = [
    {
        "id": "jsonpath_rfc9535",
        "output_files": ["jsonpath_rfc9535.py"],
        "task": (
            "Implement `jsonpath_rfc9535.py` (Python stdlib ONLY) implementing an RFC 9535 JSONPath query engine.\n"
            "Public API:\n"
            "- `query(data: Any, expr: str) -> list[Any]`: returns matched values.\n"
            "- `query_paths(data: Any, expr: str) -> list[tuple[str, Any]]`: returns `(normalized_path, value)` pairs where normalized paths follow RFC 9535 Section 2.7 (`$['key'][0]`, single-quoted member names with `'`, `\\`, `\\n`, `\\r`, `\\t` escaped, integer indices).\n"
            "Required RFC 9535 semantics:\n"
            "1. Root `$`, current `@`, child `.name` / `['name']` / `[\"name\"]`, wildcard `*` / `[*]`, index `[i]` (negative indices wrap from end; out-of-range produces no match), slice `[start:end:step]` (negative step supported, `step == 0` produces empty match, default bounds follow RFC 9535 Section 2.3.4.2.2), union `[sel1, sel2, ...]`, recursive descent `..name` / `..*` / `..[...]`.\n"
            "2. Filter selectors `[?expr]`:\n"
            "   - Logical operators `&&`, `||`, `!`, and grouping `(...)`.\n"
            "   - Existence test `[?@.a]` tests whether the query produces a non-empty nodelist (so `@.a` with value `0`, `False`, `''`, or `None` IS truthy for existence!).\n"
            "   - Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` (only singular queries, literals, or ValueType functions allowed as comparison operands; raise `ValueError` if a non-singular query like `@.*` is used directly in a comparison).\n"
            "   - RFC 9535 equality/ordering: `1 == 1.0` is True; `True == 1` and `False == 0` are FALSE (bool is distinct from int!); `None == None` is True; two arrays/objects compare structurally for `==`/`!=`; `Nothing == Nothing` is True while `Nothing == None` is False; `<` is ONLY true for two numbers (not bool) or two strings; `a <= b` is `(a < b) or (a == b)` (so `Nothing <= Nothing` is True, `None <= None` is True, `True <= True` is True!); `a > b` is `b < a`; `a >= b` is `b <= a`.\n"
            "3. Built-in RFC 9535 function extensions:\n"
            "   - `length(v)`: returns len for `str`, `list`, `dict`, else `Nothing`.\n"
            "   - `count(nodes)`: returns integer count of nodes in a nodelist.\n"
            "   - `match(s, pattern)`: full-string regex match (`\\A(?:pattern)\\Z`, `.` excludes `\\r`/`\\n`), returns bool (False if `s` or `pattern` is not str).\n"
            "   - `search(s, pattern)`: substring regex search, returns bool (False if not str).\n"
            "   - `value(nodes)`: returns the single value if `len(nodes) == 1`, else `Nothing`.\n"
            "4. Raise `ValueError` on invalid syntax (missing leading `$`, unclosed bracket/quote, trailing garbage, non-singular query in comparison)."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import jsonpath_rfc9535 as jp
            doc = {"store": {"book": [{"title": "A", "price": 8}, {"title": "B", "price": 15}]}}
            assert jp.query(doc, "$.store.book[*].title") == ["A", "B"]
            assert jp.query_paths(doc, "$.store.book[0].price") == [("$['store']['book'][0]['price']", 8)]
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("norm_path_escaping", 'jsonpath_rfc9535.query_paths({"a\'b": {"c\\\\d": [42]}}, "$[\\"a\'b\\"][\'c\\\\\\\\d\'][0]") == [("$[\'a\\\\\'b\'][\'c\\\\\\\\d\'][0]", 42)]'),
            ("neg_index_and_oob", 'jsonpath_rfc9535.query([10, 20, 30], "$[-1]") == [30] and jsonpath_rfc9535.query([10, 20], "$[5]") == [] and jsonpath_rfc9535.query([10, 20], "$[-5]") == []'),
            ("slice_neg_step_default_bounds", 'jsonpath_rfc9535.query([0, 1, 2, 3, 4], "$[::-1]") == [4, 3, 2, 1, 0] and jsonpath_rfc9535.query([0, 1, 2, 3, 4], "$[3:1:-1]") == [3, 2]'),
            ("slice_step_zero_empty", 'jsonpath_rfc9535.query([0, 1, 2], "$[0:3:0]") == []'),
            ("union_preserves_order_and_dups", 'jsonpath_rfc9535.query(["a", "b", "c"], "$[2, 0, 2]") == ["c", "a", "c"]'),
            ("recursive_descent_order", 'jsonpath_rfc9535.query({"a": [{"b": 1}, {"b": 2}], "b": 0}, "$..b") == [0, 1, 2]'),
            ("existence_vs_falsy_values", 'jsonpath_rfc9535.query([{"a": 0}, {"a": False}, {"a": ""}, {"a": None}, {"b": 1}], "$[?@.a]") == [{"a": 0}, {"a": False}, {"a": ""}, {"a": None}]'),
            ("negated_existence", 'jsonpath_rfc9535.query([{"a": 0}, {"a": None}, {"b": 1}], "$[?!@.a]") == [{"b": 1}]'),
            ("bool_not_equal_int", 'jsonpath_rfc9535.query([True, 1, False, 0, 1.0], "$[?@ == 1]") == [1, 1.0] and jsonpath_rfc9535.query([True, 1, False, 0], "$[?@ == false]") == [False]'),
            ("nothing_eq_nothing_not_null", 'jsonpath_rfc9535.query([{"a": 1}, {"a": None}, {}], "$[?@.a == @.b]") == [{}] and jsonpath_rfc9535.query([{"a": None}, {}], "$[?@.a == null]") == [{"a": None}]'),
            ("nothing_lte_nothing_and_null", 'jsonpath_rfc9535.query([{"a": None}, {}], "$[?@.a <= @.b]") == [{}] and jsonpath_rfc9535.query([{"a": None}, {"a": 1}], "$[?@.a <= null]") == [{"a": None}]'),
            ("strict_lt_rejects_bool_and_mixed", 'jsonpath_rfc9535.query([False, True, 0, 1, "a", None], "$[?@ < 2]") == [0, 1] and jsonpath_rfc9535.query([1, "a", "b"], "$[?@ < \'b\']") == ["a"]'),
            ("structural_eq_array_obj", 'jsonpath_rfc9535.query([{"x": [1, 2]}, {"x": [1, 3]}], "$[?@.x == $.target]") == [] and jsonpath_rfc9535.query({"target": [1, 2], "items": [{"x": [1, 2]}, {"x": [1, 3]}]}, "$.items[?@.x == $.target]") == [{"x": [1, 2]}]'),
            ("filter_precedence_and_or_not", 'jsonpath_rfc9535.query([{"a": 1, "b": 2}, {"a": 1, "b": 9}, {"a": 5, "b": 2}], "$[?@.a == 5 || @.a == 1 && @.b == 2]") == [{"a": 1, "b": 2}, {"a": 5, "b": 2}]'),
            ("func_length", 'jsonpath_rfc9535.query(["hi", "hello", [1, 2, 3], {"a": 1, "b": 2}, 99], "$[?length(@) >= 3]") == ["hello", [1, 2, 3]]'),
            ("func_count", 'jsonpath_rfc9535.query([{"tags": ["a", "b"]}, {"tags": []}, {"tags": ["x"]}], "$[?count(@.tags[*]) >= 1]") == [{"tags": ["a", "b"]}, {"tags": ["x"]}]'),
            ("func_match_vs_search", 'jsonpath_rfc9535.query(["abc", "xabcy", "ab\\nc"], "$[?match(@, \'a.c\')]") == ["abc"] and jsonpath_rfc9535.query(["abc", "xabcy", "zzz"], "$[?search(@, \'abc\')]") == ["abc", "xabcy"]'),
            ("func_value_singular_only", 'jsonpath_rfc9535.query([{"v": [7]}, {"v": [7, 8]}, {"v": []}], "$[?value(@.v[*]) == 7]") == [{"v": [7]}]'),
            ("reject_nonsingular_in_cmp", '_raises(ValueError, jsonpath_rfc9535.query, [{"a": [1, 2]}], "$[?@.a[*] == 1]")'),
            ("reject_invalid_syntax", '_raises(ValueError, jsonpath_rfc9535.query, {}, "store.book") and _raises(ValueError, jsonpath_rfc9535.query, {}, "$[0")'),
        ],
    },
    {
        "id": "rrule_rfc5545",
        "output_files": ["rrule_rfc5545.py"],
        "task": (
            "Implement `rrule_rfc5545.py` (Python stdlib ONLY: `datetime`, `calendar`, `zoneinfo`, etc.) implementing an RFC 5545 `RRULE` recurrence expander.\n"
            "Public API:\n"
            "- `expand_rrule(dtstart: datetime, rrule: str, *, exdates: list[datetime] | None = None, limit: int = 50) -> list[datetime]`\n"
            "Required RFC 5545 semantics:\n"
            "1. Parse `rrule` (optional leading `RRULE:`), semicolon-separated `KEY=VAL` pairs (case-insensitive keys). Raise `ValueError` on missing/unknown `FREQ`, both `COUNT` and `UNTIL` present together, `INTERVAL <= 0`, or invalid part values.\n"
            "2. Supported parts: `FREQ` (`DAILY`, `WEEKLY`, `MONTHLY`, `YEARLY`), `INTERVAL` (default 1), `COUNT`, `UNTIL` (`YYYYMMDDTHHMMSSZ` UTC or naive `YYYYMMDDTHHMMSS` or date `YYYYMMDD`), `BYMONTH` (1..12), `BYMONTHDAY` (1..31 or -31..-1), `BYDAY` (`MO..SU` and optional signed ordinal like `2MO`, `-1FR`, `+1SU`), `BYSETPOS` (1-based positive or negative within each frequency period's candidate set BEFORE applying `dtstart` lower-bound filtering), `WKST` (default `MO`).\n"
            "3. Rules & edge cases:\n"
            "   - Output is sorted ascending, deduplicated, never returns datetimes strictly before `dtstart`, and stops at `limit` returned items (or `COUNT` / `UNTIL`).\n"
            "   - `COUNT` counts RRULE-generated occurrences BEFORE `exdates` subtraction (RFC 5545 §3.8.5.1). Compare `exdates` by UTC instant when timezone-aware (exact equality when naive).\n"
            "   - `UNTIL` is inclusive (`<=`). If `UNTIL` has `Z` and `dtstart` is tz-aware, compare instants in UTC; if `UNTIL` is date-only `YYYYMMDD`, treat end-of-day `23:59:59` in `dtstart`'s tz.\n"
            "   - Leap days & short months: `FREQ=YEARLY` from `2024-02-29` yields `2024-02-29, 2028-02-29, 2032-02-29`; `FREQ=MONTHLY;BYMONTHDAY=31` skips months with <31 days; `BYMONTHDAY=-1` yields last day of each month (28/29/30/31).\n"
            "   - `WKST` affects `FREQ=WEEKLY` with `INTERVAL > 1` and multiple `BYDAY` values (week boundaries start on `WKST`, e.g., `WKST=SU` vs `WKST=MO` puts Sunday in the next vs same week!).\n"
            "   - `FREQ=YEARLY` with ordinal `BYDAY` like `BYDAY=-1SU` (without `BYMONTH`) means last Sunday of the YEAR; with `BYMONTH=11;BYDAY=4TH` means 4th Thursday of November; plain `BYDAY=MO` with `BYMONTH=3` means every Monday in March.\n"
            "   - `ZoneInfo` DST handling: preserve `dtstart`'s local wall clock (`hour, minute, second, tzinfo=dtstart.tzinfo`). If a local wall time falls in a spring-forward gap (nonexistent wall time where round-tripping through UTC changes the wall clock), shift forward to the first valid instant after the gap by adding the DST gap delta (e.g. `2025-03-09 02:30 America/New_York` becomes `2025-03-09 03:30-04:00`). On fall-back ambiguous wall time, use `fold=0` (first occurrence)."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            from datetime import datetime
            sys.path.insert(0, os.getcwd())
            import rrule_rfc5545 as rr
            out = rr.expand_rrule(datetime(2025, 1, 1, 9, 0), "FREQ=DAILY;COUNT=3")
            assert out == [datetime(2025, 1, 1, 9, 0), datetime(2025, 1, 2, 9, 0), datetime(2025, 1, 3, 9, 0)]
            out2 = rr.expand_rrule(datetime(2025, 1, 1, 9, 0), "FREQ=MONTHLY;BYDAY=1MO;COUNT=2")
            assert out2 == [datetime(2025, 1, 6, 9, 0), datetime(2025, 2, 3, 9, 0)]
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("rrule_prefix_and_case", '[d.day for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 1, 8, 0), "RRULE:freq=daily;interval=2;count=3")] == [1, 3, 5]'),
            ("reject_count_and_until", '_raises(ValueError, rrule_rfc5545.expand_rrule, datetime(2025, 1, 1), "FREQ=DAILY;COUNT=3;UNTIL=20250110T000000")'),
            ("reject_bad_interval", '_raises(ValueError, rrule_rfc5545.expand_rrule, datetime(2025, 1, 1), "FREQ=DAILY;INTERVAL=0;COUNT=2")'),
            ("monthly_last_day_neg1", '[(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2024, 1, 31, 10, 0), "FREQ=MONTHLY;BYMONTHDAY=-1;COUNT=4")] == [(1, 31), (2, 29), (3, 31), (4, 30)]'),
            ("monthly_31_skips_short_months", '[(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 31, 10, 0), "FREQ=MONTHLY;BYMONTHDAY=31;COUNT=4")] == [(1, 31), (3, 31), (5, 31), (7, 31)]'),
            ("yearly_leap_feb29", '[(d.year, d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2024, 2, 29, 12, 0), "FREQ=YEARLY;COUNT=3")] == [(2024, 2, 29), (2028, 2, 29), (2032, 2, 29)]'),
            ("monthly_neg_ordinal_byday", '[(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 1, 17, 0), "FREQ=MONTHLY;BYDAY=-1FR;COUNT=3")] == [(1, 31), (2, 28), (3, 28)]'),
            ("monthly_bysetpos_last_weekday", '[(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2025, 5, 1, 9, 0), "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1;COUNT=3")] == [(5, 30), (6, 30), (7, 31)]'),
            ("bysetpos_before_dtstart_filter", '[(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 15, 9, 0), "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=1,-1;COUNT=3")] == [(1, 31), (2, 3), (2, 28)]'),
            ("wkst_su_vs_mo_biweekly", '[(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 6, 9, 0), "FREQ=WEEKLY;INTERVAL=2;WKST=SU;BYDAY=MO,SU;COUNT=4")] == [(1, 6), (1, 19), (1, 20), (2, 2)] and [(d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 6, 9, 0), "FREQ=WEEKLY;INTERVAL=2;WKST=MO;BYDAY=MO,SU;COUNT=4")] == [(1, 6), (1, 12), (1, 20), (1, 26)]'),
            ("yearly_thanksgiving_bymonth_ordinal", '[(d.year, d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2024, 1, 1, 12, 0), "FREQ=YEARLY;BYMONTH=11;BYDAY=4TH;COUNT=3")] == [(2024, 11, 28), (2025, 11, 27), (2026, 11, 26)]'),
            ("yearly_last_sunday_of_year", '[(d.year, d.month, d.day) for d in rrule_rfc5545.expand_rrule(datetime(2024, 1, 1, 12, 0), "FREQ=YEARLY;BYDAY=-1SU;COUNT=3")] == [(2024, 12, 29), (2025, 12, 28), (2026, 12, 27)]'),
            ("yearly_bymonth_all_mondays", 'len(rrule_rfc5545.expand_rrule(datetime(2025, 1, 1, 9, 0), "FREQ=YEARLY;BYMONTH=3;BYDAY=MO;UNTIL=20250401T000000")) == 5'),
            ("exdate_after_count", '[d.day for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 1, 9, 0), "FREQ=DAILY;COUNT=4", exdates=[datetime(2025, 1, 2, 9, 0)])] == [1, 3, 4]'),
            ("exdate_utc_instant_match", '[d.day for d in rrule_rfc5545.expand_rrule(datetime(2025, 1, 1, 9, 0, tzinfo=ZoneInfo("America/New_York")), "FREQ=DAILY;COUNT=3", exdates=[datetime(2025, 1, 2, 14, 0, tzinfo=timezone.utc)])] == [1, 3]'),
            ("until_utc_inclusive_tz", 'len(rrule_rfc5545.expand_rrule(datetime(2025, 3, 8, 9, 0, tzinfo=ZoneInfo("America/New_York")), "FREQ=DAILY;UNTIL=20250310T130000Z")) == 3'),
            ("dst_spring_forward_gap_shift", '[(d.day, d.hour, d.minute, int(d.utcoffset().total_seconds())) for d in rrule_rfc5545.expand_rrule(datetime(2025, 3, 8, 2, 30, tzinfo=ZoneInfo("America/New_York")), "FREQ=DAILY;COUNT=3")] == [(8, 2, 30, -18000), (9, 3, 30, -14400), (10, 2, 30, -14400)]'),
            ("dst_fall_back_fold0", '[(d.day, d.hour, d.minute, d.fold, int(d.utcoffset().total_seconds())) for d in rrule_rfc5545.expand_rrule(datetime(2025, 11, 1, 1, 30, tzinfo=ZoneInfo("America/New_York")), "FREQ=DAILY;COUNT=3")] == [(1, 1, 30, 0, -14400), (2, 1, 30, 0, -14400), (3, 1, 30, 0, -18000)]'),
        ],
    },
    {
        "id": "sql_3vl",
        "output_files": ["sql_3vl.py"],
        "task": (
            "Implement `sql_3vl.py` (Python stdlib ONLY, do NOT import `sqlite3`) implementing an in-memory SQL relational query engine with exact SQL three-valued logic (3VL).\n"
            "Public API:\n"
            "- `execute_sql(tables: dict[str, list[dict[str, Any]]], query: str) -> list[dict[str, Any]]`\n"
            "Required SQL grammar & semantics:\n"
            "1. `SELECT [DISTINCT] <select_item, ...> FROM <table [AS alias]> [(INNER | LEFT [OUTER]) JOIN <table [AS alias]> ON <cond>]* [WHERE <cond>] [GROUP BY <expr, ...>] [HAVING <cond>] [ORDER BY <expr [ASC|DESC] [NULLS FIRST|LAST]>, ...] [LIMIT n [OFFSET m]]`\n"
            "   - Keywords are case-insensitive; identifiers preserve column names (qualified `alias.col` or unqualified `col`; default output key is alias if `AS alias`, else unqualified column name, else normalized expr string).\n"
            "2. Strict SQL 3-valued logic (TRUE / FALSE / UNKNOWN for `None`):\n"
            "   - `AND`: FALSE wins over UNKNOWN (`False AND None -> False`); `OR`: TRUE wins over UNKNOWN (`True OR None -> True`); `NOT None -> None`.\n"
            "   - `WHERE`, `HAVING`, and `ON` keep ONLY rows where the condition evaluates to `True` (dropping both `False` and `None`).\n"
            "   - Comparisons `=`, `!=`/`<>`, `<`, `<=`, `>`, `>=` return `None` if either operand is `None`.\n"
            "   - `IS NULL`, `IS NOT NULL`, `IS DISTINCT FROM`, `IS NOT DISTINCT FROM` always return strict `True`/`False` (never `None`; `None IS NOT DISTINCT FROM None` is `True`).\n"
            "   - `x IN (v1, v2, ...)` and `x NOT IN (v1, v2, ...)` (and subquery variants `IN (SELECT ...)`, `NOT IN (SELECT ...)`) follow exact 3VL: `x IN (a, b)` is `(x = a) OR (x = b)`; `x NOT IN (a, b)` is `NOT (x IN (a, b))` — so `5 NOT IN (1, NULL)` evaluates to `UNKNOWN` (filtered out by `WHERE`!), while `1 NOT IN (1, NULL)` is `False`, and `5 NOT IN ()` (empty subquery) is `True`!\n"
            "   - `BETWEEN a AND b` (`>= a AND <= b`), `LIKE` (`%` any chars, `_` single char, case-sensitive), `COALESCE(...)`, `NULLIF(a, b)`, `CASE WHEN c THEN v ... [ELSE e] END`, arithmetic `+ - * /` (propagating `None`).\n"
            "3. Joins & Grouping:\n"
            "   - `LEFT [OUTER] JOIN` preserves unmatched left rows with `None` for all right-table columns.\n"
            "   - `GROUP BY` groups `None` values together into one group! Aggregates: `COUNT(*)`, `COUNT(expr)` (ignores `None`), `COUNT(DISTINCT expr)`, `SUM`, `AVG`, `MIN`, `MAX` (all ignore `None`).\n"
            "   - Empty-input aggregate rule: if `SELECT` has aggregates and NO `GROUP BY` and 0 input rows survive `WHERE`, return 1 row (`COUNT(*)=0`, `COUNT(x)=0`, `SUM/AVG/MIN/MAX=None`). If `GROUP BY` IS present and 0 rows survive `WHERE`, return 0 rows.\n"
            "4. Subqueries: support uncorrelated and correlated scalar subqueries (in `SELECT`, `WHERE`, `HAVING`; empty scalar subquery yields `None`), `IN (SELECT ...)`, `NOT IN (SELECT ...)`, `EXISTS (SELECT ...)`, `NOT EXISTS (SELECT ...)`.\n"
            "5. `ORDER BY` default null ordering: `ASC` puts `None` LAST (`NULLS LAST`), `DESC` puts `None` FIRST (`NULLS FIRST`), unless explicit `NULLS FIRST` or `NULLS LAST` is given."
        ),
        "smoke_script": textwrap.dedent("""\
            import ast, inspect, os, sys
            sys.path.insert(0, os.getcwd())
            import sql_3vl
            tree = ast.parse(inspect.getsource(sql_3vl))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(a.name != "sqlite3" and not a.name.startswith("sqlite3.") for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    assert (node.module or "") != "sqlite3" and not (node.module or "").startswith("sqlite3.")
            assert "sqlite3" not in sys.modules
            t = {"emp": [{"id": 1, "dept": "A", "sal": 100}, {"id": 2, "dept": "A", "sal": 200}]}
            res = sql_3vl.execute_sql(t, "SELECT dept, SUM(sal) AS tot FROM emp GROUP BY dept")
            assert res == [{"dept": "A", "tot": 300}]
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("no_sqlite3", '"sqlite3" not in sys.modules and all(not (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "sqlite3" for a in n.names)) and not (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "sqlite3") for n in ast.walk(ast.parse(inspect.getsource(sql_3vl))))'),
            ("3vl_not_in_with_null_drops_all", 'sql_3vl.execute_sql({"a": [{"x": 1}, {"x": 2}, {"x": None}]}, "SELECT x FROM a WHERE x NOT IN (1, NULL)") == []'),
            ("3vl_not_in_subquery_with_null", 'sql_3vl.execute_sql({"a": [{"x": 1}, {"x": 2}], "b": [{"y": 1}, {"y": None}]}, "SELECT x FROM a WHERE x NOT IN (SELECT y FROM b)") == []'),
            ("3vl_not_in_empty_subquery", 'sql_3vl.execute_sql({"a": [{"x": 1}, {"x": None}], "b": []}, "SELECT x FROM a WHERE x NOT IN (SELECT y FROM b) ORDER BY x ASC") == [{"x": 1}, {"x": None}]'),
            ("3vl_or_true_beats_unknown", 'sql_3vl.execute_sql({"a": [{"x": None, "y": 5}, {"x": None, "y": 1}]}, "SELECT y FROM a WHERE x = 1 OR y = 5") == [{"y": 5}]'),
            ("3vl_not_unknown_filtered", 'sql_3vl.execute_sql({"a": [{"x": None}, {"x": 1}, {"x": 2}]}, "SELECT x FROM a WHERE NOT (x = 1)") == [{"x": 2}]'),
            ("is_distinct_and_not_distinct", 'sql_3vl.execute_sql({"a": [{"id": 1, "x": None, "y": None}, {"id": 2, "x": None, "y": 1}, {"id": 3, "x": 1, "y": 1}]}, "SELECT id FROM a WHERE x IS NOT DISTINCT FROM y ORDER BY id") == [{"id": 1}, {"id": 3}] and sql_3vl.execute_sql({"a": [{"id": 1, "x": None, "y": None}, {"id": 2, "x": None, "y": 1}]}, "SELECT id FROM a WHERE x IS DISTINCT FROM y") == [{"id": 2}]'),
            ("left_join_preserves_unmatched_nulls", 'sql_3vl.execute_sql({"u": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}], "o": [{"uid": 1, "amt": 50}]}, "SELECT u.name AS name, o.amt AS amt FROM u LEFT JOIN o ON u.id = o.uid ORDER BY u.id") == [{"name": "A", "amt": 50}, {"name": "B", "amt": None}]'),
            ("left_join_count_star_vs_col", 'sql_3vl.execute_sql({"u": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}], "o": [{"uid": 1, "amt": 50}, {"uid": 1, "amt": None}]}, "SELECT u.name AS name, COUNT(*) AS rows_n, COUNT(o.amt) AS non_null FROM u LEFT JOIN o ON u.id = o.uid GROUP BY u.name ORDER BY u.name") == [{"name": "A", "rows_n": 2, "non_null": 1}, {"name": "B", "rows_n": 1, "non_null": 0}]'),
            ("group_by_null_combined", 'sql_3vl.execute_sql({"t": [{"k": None, "v": 10}, {"k": None, "v": 20}, {"k": "a", "v": 5}]}, "SELECT k, SUM(v) AS s FROM t GROUP BY k ORDER BY k ASC NULLS FIRST") == [{"k": None, "s": 30}, {"k": "a", "s": 5}]'),
            ("count_distinct_ignores_null", 'sql_3vl.execute_sql({"t": [{"v": 1}, {"v": 1}, {"v": 2}, {"v": None}]}, "SELECT COUNT(DISTINCT v) AS d, AVG(v) AS a FROM t") == [{"d": 2, "a": 4/3}]'),
            ("empty_agg_without_groupby_returns_one_row", 'sql_3vl.execute_sql({"t": [{"v": 1}]}, "SELECT COUNT(*) AS c, SUM(v) AS s FROM t WHERE v > 99") == [{"c": 0, "s": None}]'),
            ("empty_agg_with_groupby_returns_zero_rows", 'sql_3vl.execute_sql({"t": [{"k": "a", "v": 1}]}, "SELECT k, COUNT(*) AS c FROM t WHERE v > 99 GROUP BY k") == []'),
            ("having_on_aggregate", 'sql_3vl.execute_sql({"t": [{"k": "a", "v": 10}, {"k": "a", "v": 20}, {"k": "b", "v": 5}]}, "SELECT k, SUM(v) AS s FROM t GROUP BY k HAVING SUM(v) > 15") == [{"k": "a", "s": 30}]'),
            ("correlated_scalar_subquery_where", 'sql_3vl.execute_sql({"e": [{"id": 1, "dept": "A", "sal": 100}, {"id": 2, "dept": "A", "sal": 300}, {"id": 3, "dept": "B", "sal": 50}, {"id": 4, "dept": "B", "sal": 150}]}, "SELECT e.id AS id FROM e WHERE e.sal > (SELECT AVG(e2.sal) FROM e AS e2 WHERE e2.dept = e.dept) ORDER BY e.id") == [{"id": 2}, {"id": 4}]'),
            ("correlated_exists_and_not_exists", 'sql_3vl.execute_sql({"u": [{"id": 1}, {"id": 2}, {"id": 3}], "o": [{"uid": 1}, {"uid": 3}]}, "SELECT u.id AS id FROM u WHERE NOT EXISTS (SELECT 1 FROM o WHERE o.uid = u.id)") == [{"id": 2}]'),
            ("coalesce_nullif_case", 'sql_3vl.execute_sql({"t": [{"a": 0, "b": 5}, {"a": 10, "b": None}]}, "SELECT COALESCE(NULLIF(a, 0), b, 99) AS r, CASE WHEN b IS NULL THEN \'missing\' ELSE \'ok\' END AS st FROM t ORDER BY a") == [{"r": 5, "st": "ok"}, {"r": 10, "st": "missing"}]'),
            ("like_and_between", 'sql_3vl.execute_sql({"t": [{"s": "abc", "n": 5}, {"s": "aXc", "n": 10}, {"s": "abXc", "n": 7}]}, "SELECT s FROM t WHERE s LIKE \'a_c\' AND n BETWEEN 5 AND 10 ORDER BY s") == [{"s": "aXc"}, {"s": "abc"}]'),
            ("distinct_order_nulls_limit_offset", 'sql_3vl.execute_sql({"t": [{"v": 2}, {"v": None}, {"v": 1}, {"v": 2}, {"v": 3}]}, "SELECT DISTINCT v FROM t ORDER BY v DESC NULLS LAST LIMIT 2 OFFSET 1") == [{"v": 2}, {"v": 1}]'),
            ("three_table_chain_join", 'sql_3vl.execute_sql({"a": [{"id": 1}], "b": [{"aid": 1, "cid": 10}], "c": [{"id": 10, "label": "ok"}]}, "SELECT c.label AS lbl FROM a INNER JOIN b ON a.id = b.aid LEFT JOIN c ON b.cid = c.id") == [{"lbl": "ok"}]'),
        ],
    },
    {
        "id": "unified_patch",
        "output_files": ["unified_patch.py"],
        "task": (
            "Implement `unified_patch.py` (Python stdlib ONLY) implementing a multi-file unified diff parser and patch applier.\n"
            "Public API:\n"
            "- `parse_patch(patch_text: str) -> list[dict]`: parses unified diff text into a list of file-patch dicts (each with `old_path`, `new_path`, `hunks`, where `old_path`/`new_path` strip leading `a/` or `b/` and represent `/dev/null` as `None`).\n"
            "- `apply_patch(files: dict[str, str], patch_text: str, *, max_fuzz: int = 2, reverse: bool = False) -> dict[str, str]`:\n"
            "Required semantics:\n"
            "1. Never mutate the input `files` dict; return a new `dict[str, str]`. Application is strictly atomic: if ANY file or hunk fails to apply cleanly, raise `ValueError`.\n"
            "2. Headers: support `diff --git ...`, `index ...`, `old mode`/`new mode`/`new file mode`/`deleted file mode`, `--- a/path` / `+++ b/path` (with optional trailing timestamp after a tab `\\t`), `--- /dev/null` (file creation; raise `ValueError` if target already exists), `+++ /dev/null` (file deletion; remove key from returned dict; raise `ValueError` if file missing or contents don't match), and `rename from`/`rename to` (with or without hunks).\n"
            "3. Hunk headers `@@ -old_start[,old_count] +new_start[,new_count] @@[ optional text]` (omitted count defaults to 1; count 0 is valid for empty files/pure insertions).\n"
            "4. Exact `\\ No newline at end of file` handling:\n"
            "   - Applies to the immediately preceding `-`, `+`, or ` ` line.\n"
            "   - Correctly preserves/adds/removes trailing newline when patching the end of a file (including adding a newline to a file without one, or stripping a trailing newline).\n"
            "5. Line endings: preserve the target file's existing line-ending style (`\\r\\n` vs `\\n`) when applying an LF patch to a CRLF file.\n"
            "6. Offset & fuzz search:\n"
            "   - First try exact hunk match at the expected line (`old_start - 1 + cumulative_delta`), then search nearest offset (preferring smallest `abs(offset)`, ties toward positive or smaller index) across the file.\n"
            "   - If exact match fails anywhere and `max_fuzz > 0`, try fuzz `f = 1 .. max_fuzz`: ignore up to `f` leading and up to `f` trailing context (` `) lines (never ignoring `-` lines or reducing matched lines to empty), search exact then nearest offset, and replace ONLY the matched inner slice (preserving untouched surrounding lines in the file!).\n"
            "   - Multiple hunks in one file apply sequentially in top-to-bottom order without overlapping earlier applied edits.\n"
            "7. `reverse=True`: reverses the patch (swaps `old_path`/`new_path`, creates become deletes and vice versa, swaps `-` and `+` lines and their no-newline markers, swaps hunk old/new line numbers/counts) and applies cleanly."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import unified_patch as up
            patch = "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,3 +1,3 @@\\n a\\n-b\\n+B\\n c\\n"
            out = up.apply_patch({"f.txt": "a\\nb\\nc\\n"}, patch)
            assert out == {"f.txt": "a\\nB\\nc\\n"}
            rev = up.apply_patch(out, patch, reverse=True)
            assert rev == {"f.txt": "a\\nb\\nc\\n"}
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("parse_basic_metadata", 'len(unified_patch.parse_patch("--- a/x.py\\t2025-01-01\\n+++ b/x.py\\t2025-01-02\\n@@ -1 +1 @@\\n-old\\n+new\\n")) == 1 and unified_patch.parse_patch("--- a/x.py\\t2025-01-01\\n+++ b/x.py\\t2025-01-02\\n@@ -1 +1 @@\\n-old\\n+new\\n")[0]["new_path"] == "x.py"'),
            ("create_new_file", 'unified_patch.apply_patch({}, "--- /dev/null\\n+++ b/new.txt\\n@@ -0,0 +1,2 @@\\n+hello\\n+world\\n") == {"new.txt": "hello\\nworld\\n"}'),
            ("create_existing_raises", '_raises(ValueError, unified_patch.apply_patch, {"new.txt": "x\\n"}, "--- /dev/null\\n+++ b/new.txt\\n@@ -0,0 +1 @@\\n+hi\\n")'),
            ("delete_file", 'unified_patch.apply_patch({"a.txt": "line1\\nline2\\n", "keep.txt": "ok\\n"}, "--- a/a.txt\\n+++ /dev/null\\n@@ -1,2 +0,0 @@\\n-line1\\n-line2\\n") == {"keep.txt": "ok\\n"}'),
            ("delete_mismatch_raises", '_raises(ValueError, unified_patch.apply_patch, {"a.txt": "wrong\\n"}, "--- a/a.txt\\n+++ /dev/null\\n@@ -1,2 +0,0 @@\\n-line1\\n-line2\\n")'),
            ("no_newline_added_to_eof", 'unified_patch.apply_patch({"f.txt": "a\\nb"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,2 +1,2 @@\\n a\\n-b\\n\\\\ No newline at end of file\\n+b\\n") == {"f.txt": "a\\nb\\n"}'),
            ("no_newline_removed_from_eof", 'unified_patch.apply_patch({"f.txt": "a\\nb\\n"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,2 +1,2 @@\\n a\\n-b\\n+b\\n\\\\ No newline at end of file\\n") == {"f.txt": "a\\nb"}'),
            ("no_newline_preserved_on_context", 'unified_patch.apply_patch({"f.txt": "a\\nb"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,2 +1,2 @@\\n-a\\n+A\\n b\\n\\\\ No newline at end of file\\n") == {"f.txt": "A\\nb"}'),
            ("crlf_preservation", 'unified_patch.apply_patch({"w.txt": "one\\r\\ntwo\\r\\nthree\\r\\n"}, "--- a/w.txt\\n+++ b/w.txt\\n@@ -1,3 +1,3 @@\\n one\\n-two\\n+TWO\\n three\\n") == {"w.txt": "one\\r\\nTWO\\r\\nthree\\r\\n"}'),
            ("hunk_offset_shift", 'unified_patch.apply_patch({"f.txt": "h1\\nh2\\nh3\\na\\nb\\nc\\n"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,3 +1,3 @@\\n a\\n-b\\n+B\\n c\\n") == {"f.txt": "h1\\nh2\\nh3\\na\\nB\\nc\\n"}'),
            ("hunk_fuzz_1_preserves_outer", 'unified_patch.apply_patch({"f.txt": "CHANGED\\nkeep1\\ntarget\\nkeep2\\nCHANGED2\\n"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,5 +1,5 @@\\n old_top\\n keep1\\n-target\\n+REPLACED\\n keep2\\n old_bot\\n", max_fuzz=1) == {"f.txt": "CHANGED\\nkeep1\\nREPLACED\\nkeep2\\nCHANGED2\\n"}'),
            ("hunk_fuzz_0_rejects", '_raises(ValueError, unified_patch.apply_patch, {"f.txt": "CHANGED\\nkeep1\\ntarget\\nkeep2\\nCHANGED2\\n"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,5 +1,5 @@\\n old_top\\n keep1\\n-target\\n+REPLACED\\n keep2\\n old_bot\\n", max_fuzz=0)'),
            ("multi_hunk_cumulative_delta", 'unified_patch.apply_patch({"f.txt": "1\\n2\\n3\\n4\\n5\\n6\\n"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,2 +1,4 @@\\n 1\\n+1a\\n+1b\\n 2\\n@@ -5,2 +7,1 @@\\n-5\\n 6\\n") == {"f.txt": "1\\n1a\\n1b\\n2\\n3\\n4\\n6\\n"}'),
            ("multi_file_atomic_rollback", '(lambda d: (_raises(ValueError, unified_patch.apply_patch, d, "--- a/a.txt\\n+++ b/a.txt\\n@@ -1 +1 @@\\n-1\\n+2\\n--- a/b.txt\\n+++ b/b.txt\\n@@ -1 +1 @@\\n-WRONG\\n+Y\\n") and d == {"a.txt": "1\\n", "b.txt": "x\\n"}))({"a.txt": "1\\n", "b.txt": "x\\n"})'),
            ("reverse_create_and_delete", 'unified_patch.apply_patch({"new.txt": "hi\\n"}, "--- /dev/null\\n+++ b/new.txt\\n@@ -0,0 +1 @@\\n+hi\\n", reverse=True) == {} and unified_patch.apply_patch({}, "--- a/old.txt\\n+++ /dev/null\\n@@ -1 +0,0 @@\\n-bye\\n", reverse=True) == {"old.txt": "bye\\n"}'),
            ("reverse_no_newline_roundtrip", 'unified_patch.apply_patch({"f.txt": "a\\nb\\n"}, "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,2 +1,2 @@\\n a\\n-b\\n\\\\ No newline at end of file\\n+b\\n", reverse=True) == {"f.txt": "a\\nb"}'),
            ("git_rename_pure", 'unified_patch.apply_patch({"old.py": "x = 1\\n"}, "diff --git a/old.py b/new.py\\nsimilarity index 100%\\nrename from old.py\\nrename to new.py\\n") == {"new.py": "x = 1\\n"}'),
            ("git_rename_with_edit", 'unified_patch.apply_patch({"old.py": "x = 1\\n"}, "diff --git a/old.py b/new.py\\nrename from old.py\\nrename to new.py\\n--- a/old.py\\n+++ b/new.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 2\\n") == {"new.py": "x = 2\\n"}'),
        ],
    },
]


def grade_hidden(workdir: str, mod_name: str, hidden_tests: list[tuple[str, str]]) -> dict:
    """Run hidden edge-case assertions in a clean subprocess and return per-test pass counts."""
    driver = textwrap.dedent(f"""\
        import ast, inspect, json, os, sys
        from datetime import datetime, timezone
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
            import {mod_name}
        except Exception as e:
            print(json.dumps({{"import_error": repr(e), "results": []}}))
            sys.exit(0)

        tests = {json.dumps(hidden_tests)}
        out = []
        for name, expr in tests:
            try:
                ok = bool(eval(expr, globals()))
                out.append({{"name": name, "ok": ok, "err": None if ok else "AssertionFalse"}})
            except Exception as e:
                out.append({{"name": name, "ok": False, "err": f"{{type(e).__name__}}: {{e}}"}})
        print(json.dumps({{"import_error": None, "results": out}}))
    """)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", driver],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=25,
        )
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
    with tempfile.TemporaryDirectory(prefix=f"hc_{task_spec['id']}_{preset}_") as td, \
         tempfile.TemporaryDirectory(prefix=f"smoke_{task_spec['id']}_") as smoke_td:
        smoke_path = Path(smoke_td) / "_smoke.py"
        smoke_path.write_text(task_spec["smoke_script"], encoding="utf-8")
        # Readable copy inside workdir; verifier executes immutable copy in smoke_td.
        (Path(td) / "_smoke.py").write_text(task_spec["smoke_script"], encoding="utf-8")

        res = solve_task(
            task=task_spec["task"],
            workdir=td,
            preset=preset,
            output_files=task_spec["output_files"],
            verify_cmd=f"PYTHONPATH=. {sys.executable} {smoke_path}",
            max_iters=2,
            timeout_s=60,
            task_id=f"hc_{task_spec['id']}_{preset}",
            on_progress=lambda m: print(f"  {m}", flush=True),
        )
        mod_name = Path(task_spec["output_files"][0]).stem
        hidden = (
            grade_hidden(td, mod_name, task_spec["hidden_tests"])
            if res["files_written"]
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
                if ev.get("role") in ("board_coach", "board_decision"):
                    ps5_events.append(ev)

        b = res.get("board") or {}
        xt = b.get("peer_cross_test") or {}
        print(
            f"  --> HIDDEN GRADE [{task_spec['id']} / {preset}]: "
            f"{hidden['passed_count']}/{hidden['total_count']} (full={hidden['full_pass']}) "
            f"failed={hidden['failed_names'][:4]} | ps5={len(ps5_events)} | "
            f"xt={xt.get('best_peer_passed', 0)}/{xt.get('best_peer_total', 0)} r2={xt.get('round2_triggered_by_peer_tests', False)}",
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
    # Load any existing partial results for safe resume
    report: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if OUT_JSON.exists():
        try:
            report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            done_keys = {(r["task"], r["preset"]) for r in report}
        except Exception:
            report = []
            done_keys = set()

    # Pass preset names as CLI args to run a custom subset (resumes safely from OUT_JSON).
    presets_to_run = tuple(sys.argv[1:]) if len(sys.argv) > 1 else (
        "home-board",
        "home-race",
        "apex-multi",
        "apex-board",
        "swift-solo",
        "apex-swift",
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    for preset in presets_to_run:
        for t in TASKS:
            if (t["id"], preset) in done_keys:
                print(f"Skipping completed {t['id']} : {preset}", flush=True)
                continue
            print(f"\n=== {t['id']} : {preset} ===", flush=True)
            row = run_one(t, preset)
            report.append(row)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== HARDCORE 4-TASK BENCHMARK COMPLETE ===")
    seen_presets = list(dict.fromkeys(r["preset"] for r in report))
    for preset in seen_presets:
        sub = [r for r in report if r["preset"] == preset]
        hp = sum(r["hidden_passed"] for r in sub)
        ht = sum(r["hidden_total"] for r in sub)
        pf = sum(1 for r in sub if r["hidden_full_pass"])
        el = sum(r["elapsed_s"] for r in sub)
        print(f"  {preset:12s}: {hp}/{ht} ({100.0 * hp / max(1, ht):.1f}%) | perfect={pf}/{len(sub)} | time={el:.1f}s")


if __name__ == "__main__":
    main()
