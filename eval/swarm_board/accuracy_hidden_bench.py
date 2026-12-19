"""Hidden-Grader Accuracy Benchmark: home-board (xhigh + file shelf + PS5 coach + peer check) vs home-race (baseline).

Workers ONLY see a 2-case happy-path smoke test inside workdir.
After solve_task returns, an external 12-16 assertion hidden edge-case suite grades the produced file.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from gvs5h_local.solver import solve_task

OUT_JSON = (Path(__file__).resolve().parent.parent / "results" / "swarm_board") / ("accuracy_hidden_results.json")

TASKS = [
    {
        "id": "semver_range",
        "output_files": ["semver_lib.py"],
        "task": (
            "Implement `semver_lib.py` (Python stdlib only) following SemVer 2.0.0 and NPM range semantics:\n"
            "Public API:\n"
            "- `parse_version(s: str) -> tuple[int, int, int, tuple[int | str, ...], str]` returning `(major, minor, patch, prerelease_ids, build_meta)`.\n"
            "  Reject invalid versions (leading zeros in numeric core or numeric prerelease identifiers like `01.2.3` or `1.0.0-01`, empty identifiers, missing patch, trailing junk) with `ValueError`. Accept optional leading `v` or `=` only inside ranges, NOT in `parse_version`.\n"
            "- `compare_versions(a: str, b: str) -> int` returning -1, 0, or 1 per SemVer 2.0.0 (build metadata `+...` ignored in precedence; normal release > prerelease; numeric prerelease identifiers < string identifiers; compare identifier by identifier, shorter tuple < longer if prefix matches).\n"
            "- `satisfies(version: str, range_str: str) -> bool` supporting:\n"
            "  - OR sets separated by `||`, AND comparators separated by whitespace\n"
            "  - Operators `=`, `>`, `>=`, `<`, `<=`, bare exact version, wildcards `*`, `x`, `X`, `1.x`, `1.2.x`, partial versions `1`, `1.2`\n"
            "  - Hyphen ranges `A - B` (inclusive on both ends; partial upper bound like `1.2 - 2.3` means `>=1.2.0 <2.4.0`, `1.2 - 2` means `>=1.2.0 <3.0.0`)\n"
            "  - Tilde `~1.2.3` (`>=1.2.3 <1.3.0`), `~1.2` (`>=1.2.0 <1.3.0`), `~1` (`>=1.0.0 <2.0.0`), `~0.2.3` (`>=0.2.3 <0.3.0`)\n"
            "  - Caret `^1.2.3` (`>=1.2.3 <2.0.0`), `^0.2.3` (`>=0.2.3 <0.3.0`), `^0.0.3` (`>=0.0.3 <0.0.4`), `^0.0.0` (`>=0.0.0 <0.0.1`), `^0.x` (`>=0.0.0 <1.0.0`), `^1.2.x` (`>=1.2.0 <2.0.0`)\n"
            "  - NPM prerelease matching rule: if `version` has a prerelease tag, it ONLY matches an AND comparator set if at least one comparator in THAT set has a prerelease tag AND shares the exact same `(major, minor, patch)` tuple.\n"
            "- `max_satisfying(versions: list[str], range_str: str) -> str | None`: returns the highest version string in `versions` satisfying `range_str` (ignoring invalid strings in `versions`? No, all input versions are valid SemVer strings), or `None` if none match."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import semver_lib
            assert semver_lib.compare_versions("1.0.0", "2.0.0") == -1
            assert semver_lib.satisfies("1.2.5", "^1.2.0") is True
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("parse_valid", 'semver_lib.parse_version("1.2.3-alpha.1+build.42") == (1, 2, 3, ("alpha", 1), "build.42")'),
            ("reject_leading_zero_core", '_raises(ValueError, semver_lib.parse_version, "01.2.3")'),
            ("reject_leading_zero_pre", '_raises(ValueError, semver_lib.parse_version, "1.2.3-01")'),
            ("allow_alnum_leading_zero_pre", 'semver_lib.parse_version("1.2.3-01a")[3] == ("01a",)'),
            ("cmp_prerelease_chain", 'all(semver_lib.compare_versions(a, b) == -1 for a, b in [("1.0.0-alpha","1.0.0-alpha.1"),("1.0.0-alpha.1","1.0.0-alpha.beta"),("1.0.0-alpha.beta","1.0.0-beta"),("1.0.0-beta","1.0.0-beta.2"),("1.0.0-beta.2","1.0.0-beta.11"),("1.0.0-beta.11","1.0.0-rc.1"),("1.0.0-rc.1","1.0.0")])'),
            ("cmp_build_ignored", 'semver_lib.compare_versions("1.0.0+20130313", "1.0.0+exp.sha") == 0'),
            ("caret_zero_minor", 'semver_lib.satisfies("0.2.9", "^0.2.3") and not semver_lib.satisfies("0.3.0", "^0.2.3")'),
            ("caret_zero_zero", 'semver_lib.satisfies("0.0.3", "^0.0.3") and not semver_lib.satisfies("0.0.4", "^0.0.3")'),
            ("caret_zero_x", 'semver_lib.satisfies("0.9.9", "^0.x") and not semver_lib.satisfies("1.0.0", "^0.x")'),
            ("tilde_partial", 'semver_lib.satisfies("1.9.9", "~1") and not semver_lib.satisfies("2.0.0", "~1") and semver_lib.satisfies("1.2.9", "~1.2") and not semver_lib.satisfies("1.3.0", "~1.2")'),
            ("hyphen_partial_upper", 'semver_lib.satisfies("2.3.9", "1.2 - 2.3") and not semver_lib.satisfies("2.4.0", "1.2 - 2.3") and semver_lib.satisfies("2.9.9", "1.2 - 2") and not semver_lib.satisfies("3.0.0", "1.2 - 2")'),
            ("prerelease_opt_in_blocked", 'not semver_lib.satisfies("1.2.4-alpha.1", "^1.2.3-alpha.1") and not semver_lib.satisfies("2.0.0-alpha.1", ">=1.0.0")'),
            ("prerelease_opt_in_same_tuple", 'semver_lib.satisfies("1.2.3-beta.2", "^1.2.3-alpha.1") and not semver_lib.satisfies("1.2.3-alpha.0", "^1.2.3-alpha.1")'),
            ("or_sets_mixed", 'semver_lib.satisfies("2.5.0", ">=1.0.0 <1.5.0 || ^2.4.0") and not semver_lib.satisfies("1.6.0", ">=1.0.0 <1.5.0 || ^2.4.0")'),
            ("max_satisfying_pre_and_or", 'semver_lib.max_satisfying(["1.2.3-alpha.1", "1.2.3-beta.1", "1.2.4-alpha.1", "1.2.2", "2.0.0"], "^1.2.3-alpha.1") == "1.2.3-beta.1"'),
        ],
    },
    {
        "id": "gitignore_match",
        "output_files": ["gitignore_lib.py"],
        "task": (
            "Implement `gitignore_lib.py` (Python stdlib only) providing:\n"
            "`is_ignored(rules: list[str], path: str, is_dir: bool = False) -> bool`\n"
            "Implementing Git's `.gitignore` specification accurately:\n"
            "1. `path` is a repo-relative POSIX path like `'src/app.py'` or `'build/out/a.o'` (strip any leading `./` or `/`).\n"
            "2. Blank lines and lines starting with unescaped `#` are ignored. Unescaped trailing spaces are stripped (an escaped trailing space `\\ ` is preserved). Leading `\\#` or `\\!` matches literal `#` or `!`.\n"
            "3. A leading `!` negates the pattern (re-includes a previously matched path). Last matching rule wins.\n"
            "4. CRITICAL Git directory rule: if ANY parent directory of `path` is ignored by the rules (checked recursively from top parent down), `path` is ALWAYS ignored and CANNOT be re-included by a later `!` rule!\n"
            "5. Trailing `/` means the pattern matches ONLY directories (when checking a file inside that directory, the parent directory check in rule 4 ignores the directory and therefore the file).\n"
            "6. Anchoring: if the pattern (after stripping any trailing `/`) contains a `/`, it is anchored to the repo root (strip a leading `/` if present). If it has NO `/` (after stripping trailing `/`), it matches against the basename at any depth.\n"
            "7. Globbing: `*` matches anything except `/`, `?` matches one char except `/`, `[abc]`/`[!a-z]`/`[^a-z]` character classes (never matching `/`), and `**`:\n"
            "   - Leading `**/` matches in all directories (zero or more parent segments)\n"
            "   - Trailing `/**` matches everything inside the directory (not the directory itself)\n"
            "   - Middle `a/**/b` matches `a/b`, `a/x/b`, `a/x/y/b` (zero or more intermediate dirs)."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import gitignore_lib
            assert gitignore_lib.is_ignored(["*.pyc"], "pkg/mod.pyc") is True
            assert gitignore_lib.is_ignored(["*.pyc"], "pkg/mod.py") is False
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("basename_any_depth", 'gitignore_lib.is_ignored(["*.log"], "a/b/c/debug.log")'),
            ("anchored_leading_slash", 'gitignore_lib.is_ignored(["/todo.txt"], "todo.txt") and not gitignore_lib.is_ignored(["/todo.txt"], "docs/todo.txt")'),
            ("anchored_middle_slash", 'gitignore_lib.is_ignored(["doc/frotz"], "doc/frotz") and not gitignore_lib.is_ignored(["doc/frotz"], "a/doc/frotz")'),
            ("trailing_slash_dir_only", 'gitignore_lib.is_ignored(["logs/"], "logs", is_dir=True) and not gitignore_lib.is_ignored(["logs/"], "logs", is_dir=False)'),
            ("file_inside_ignored_dir", 'gitignore_lib.is_ignored(["build/"], "build/out/app.o", is_dir=False)'),
            ("negation_cannot_reinclude_under_ignored_dir", 'gitignore_lib.is_ignored(["build/", "!build/keep.txt"], "build/keep.txt", is_dir=False)'),
            ("negation_works_with_wildcard_contents", 'not gitignore_lib.is_ignored(["build/*", "!build/keep.txt"], "build/keep.txt", is_dir=False) and gitignore_lib.is_ignored(["build/*", "!build/keep.txt"], "build/other.txt", is_dir=False)'),
            ("negation_deep_reinclude_when_dir_unignored", 'not gitignore_lib.is_ignored(["/*", "!/foo", "/foo/*", "!/foo/bar"], "foo/bar", is_dir=False)'),
            ("doublestar_middle_zero_and_many", 'gitignore_lib.is_ignored(["a/**/b"], "a/b") and gitignore_lib.is_ignored(["a/**/b"], "a/x/y/b") and not gitignore_lib.is_ignored(["a/**/b"], "c/a/b")'),
            ("doublestar_leading", 'gitignore_lib.is_ignored(["**/foo/bar"], "foo/bar") and gitignore_lib.is_ignored(["**/foo/bar"], "x/y/foo/bar")'),
            ("doublestar_trailing", 'gitignore_lib.is_ignored(["abc/**"], "abc/x") and gitignore_lib.is_ignored(["abc/**"], "abc/x/y") and not gitignore_lib.is_ignored(["abc/**"], "abc", is_dir=True)'),
            ("star_does_not_cross_slash", 'not gitignore_lib.is_ignored(["a/*.py"], "a/b/c.py") and gitignore_lib.is_ignored(["a/*.py"], "a/c.py")'),
            ("escaped_hash_and_bang", 'gitignore_lib.is_ignored([r"\\#note", r"\\!important"], "#note") and gitignore_lib.is_ignored([r"\\#note", r"\\!important"], "!important") and not gitignore_lib.is_ignored(["#comment"], "#comment")'),
            ("trailing_space_escape", 'gitignore_lib.is_ignored(["foo   "], "foo") and not gitignore_lib.is_ignored(["foo   "], "foo   ") and gitignore_lib.is_ignored([r"bar\\ "], "bar ")'),
            ("last_rule_wins", 'gitignore_lib.is_ignored(["*.txt", "!keep.txt", "keep.txt"], "keep.txt")'),
        ],
    },
    {
        "id": "rfc3986_uri",
        "output_files": ["uri_resolve.py"],
        "task": (
            "Implement `uri_resolve.py` (Python stdlib ONLY, do NOT import `urllib.parse`) providing:\n"
            "- `parse_uri(uri: str) -> dict[str, str | None]` returning keys `scheme`, `authority`, `path`, `query`, `fragment` per RFC 3986 Section 3 (note: `path` is always a `str`, possibly `''`; others are `str | None`; distinguish empty query `?` -> `query=''` from absent query -> `query=None`, same for `#` and `//`).\n"
            "- `remove_dot_segments(path: str) -> str` implementing RFC 3986 Section 5.2.4 exactly.\n"
            "- `resolve_uri(base: str, ref: str) -> str` implementing RFC 3986 Section 5.2 (strict parser, dot-segment removal, merge, and recomposition per Section 5.3) accurately on ALL RFC 3986 Section 5.4.1 normal and Section 5.4.2 abnormal examples."
        ),
        "smoke_script": textwrap.dedent("""\
            import inspect, os, sys
            sys.path.insert(0, os.getcwd())
            import uri_resolve
            assert "urllib" not in inspect.getsource(uri_resolve)
            assert uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g") == "http://a/b/c/g"
            assert uri_resolve.resolve_uri("http://a/b/c/d;p?q", "../g") == "http://a/b/g"
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("no_urllib", '"urllib" not in inspect.getsource(uri_resolve)'),
            ("empty_vs_none_components", 'uri_resolve.parse_uri("http://example.com?#") == {"scheme":"http","authority":"example.com","path":"","query":"","fragment":""}'),
            ("normal_scheme_and_authority", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g:h") == "g:h" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "//g") == "http://g"'),
            ("normal_dot_slash", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "./g") == "http://a/b/c/g" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g/") == "http://a/b/c/g/" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "/g") == "http://a/g"'),
            ("normal_query_fragment_empty", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "") == "http://a/b/c/d;p?q" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "?y") == "http://a/b/c/d;p?y" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "#s") == "http://a/b/c/d;p?q#s"'),
            ("normal_semicolon", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", ";x") == "http://a/b/c/;x" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g;x=1/../y") == "http://a/b/c/y"'),
            ("normal_dot_and_dotdot_end", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", ".") == "http://a/b/c/" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "./") == "http://a/b/c/" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "..") == "http://a/b/" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "../..") == "http://a/"'),
            ("abnormal_excess_dotdot", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "../../../g") == "http://a/g" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "../../../../g") == "http://a/g"'),
            ("abnormal_leading_slash_dots", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "/./g") == "http://a/g" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "/../g") == "http://a/g"'),
            ("abnormal_dot_in_filename", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g.") == "http://a/b/c/g." and uri_resolve.resolve_uri("http://a/b/c/d;p?q", ".g") == "http://a/b/c/.g" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g..") == "http://a/b/c/g.." and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "..g") == "http://a/b/c/..g"'),
            ("abnormal_nested_dots", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "./../g") == "http://a/b/g" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "./g/.") == "http://a/b/c/g/" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g/./h") == "http://a/b/c/g/h" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g/../h") == "http://a/b/c/h"'),
            ("abnormal_query_with_dots_untouched", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g?y/./x") == "http://a/b/c/g?y/./x" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g?y/../x") == "http://a/b/c/g?y/../x" and uri_resolve.resolve_uri("http://a/b/c/d;p?q", "g#s/./x") == "http://a/b/c/g#s/./x"'),
            ("base_empty_path_with_authority", 'uri_resolve.resolve_uri("http://a", "g") == "http://a/g"'),
            ("strict_same_scheme_ref", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "http:g") == "http:g"'),
            ("empty_query_ref_clears_base_query", 'uri_resolve.resolve_uri("http://a/b/c/d;p?q", "?") == "http://a/b/c/d;p?"'),
        ],
    },
    {
        "id": "http_cache_rfc9111",
        "output_files": ["http_cache.py"],
        "task": (
            "Implement `http_cache.py` (Python stdlib only) implementing RFC 9111 HTTP caching & conditional validation:\n"
            "1. `parse_cache_control(header: str) -> dict[str, str | bool]` (case-insensitive directive names, handles quoted strings with commas/escapes like `no-cache=\"Set-Cookie, X-Foo\"`, token values, and valueless flags as `True`).\n"
            "2. `evaluate_cache(entry: dict, req_headers: dict[str, str], now: float, *, shared: bool = True) -> dict`:\n"
            "   `entry` has: `status` (int), `headers` (dict[str,str]), `req_headers` (dict[str,str] of original request), `request_time` (float unix), `response_time` (float unix).\n"
            "   Return `{'action': 'hit' | 'revalidate' | 'miss', 'stale_while_revalidate': bool, 'age': float, 'freshness_lifetime': float}`:\n"
            "   - Header names in dicts are matched case-insensitively.\n"
            "   - If response has `no-store` (or `private` when `shared=True`), or request has `no-store`: `'miss'`.\n"
            "   - `Vary`: if response has `Vary: *` -> `'miss'`. Otherwise compare every header listed in `Vary` between `entry['req_headers']` and `req_headers` (whitespace-normalized, missing != present); mismatch -> `'miss'`.\n"
            "   - `age` per RFC 9111 Section 5.1: `apparent_age = max(0, response_time - date_hdr)` (0 if no valid Date), `corrected_age_value = age_hdr + (response_time - request_time)`, `initial_age = max(apparent_age, corrected_age_value)`, `current_age = initial_age + max(0, now - response_time)`.\n"
            "   - `freshness_lifetime` priority: (a) if `shared=True` and response `s-maxage` present -> `s-maxage`; (b) else if response `max-age` present -> `max-age`; (c) else if `Expires` header present -> `max(0.0, expires_ts - date_ts)` (invalid/unparseable `Expires` like `'0'` -> `0.0`); (d) else `0.0`.\n"
            "   - Request overrides: `no-cache` or `max-age=0` -> `'revalidate'`. Request `max-age=N` caps freshness (if `current_age >= N`, not fresh unless `max-stale` permits? Keep simple: if `current_age >= req_max_age` -> stale). Request `min-fresh=N` requires `freshness_lifetime - current_age > N`.\n"
            "   - Response `no-cache` -> `'revalidate'`.\n"
            "   - If fresh -> `'hit'`. If stale: if `must-revalidate` (or `proxy-revalidate` when `shared=True`) is NOT set, and response has `stale-while-revalidate=S` and `current_age < freshness_lifetime + S` (and request didn't demand `no-cache`/`max-age=0`) -> `'hit'` with `stale_while_revalidate=True`; else `'revalidate'`.\n"
            "3. `check_preconditions(method: str, req_headers: dict[str, str], etag: str | None, last_modified: str | None) -> int | None`:\n"
            "   Returns `304`, `412`, or `None` (proceed) per RFC 9110:\n"
            "   - `If-Match`: strong ETag comparison (`W/` weak tags NEVER strong-match!). If present and fails -> `412` (`*` matches any existing `etag is not None`).\n"
            "   - `If-None-Match`: weak ETag comparison (`W/\"x\"` matches `\"x\"`!). If present and matches -> `304` for `GET`/`HEAD`, `412` for other methods. If `If-None-Match` is present, ignore `If-Modified-Since`!\n"
            "   - `If-Modified-Since` (only for `GET`/`HEAD` when `If-None-Match` is absent): if `last_modified <= ims` -> `304`."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import http_cache
            cc = http_cache.parse_cache_control("public, max-age=60")
            assert cc["public"] is True and cc["max-age"] == "60"
            assert http_cache.check_preconditions("GET", {"If-None-Match": '"abc"'}, '"abc"', None) == 304
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("cc_quoted_comma", 'http_cache.parse_cache_control(\'private, no-cache="Set-Cookie, X-A", Max-Age=30\') == {"private": True, "no-cache": "Set-Cookie, X-A", "max-age": "30"}'),
            ("shared_smaxage_beats_maxage", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=10, s-maxage=120","Date":"Fri, 18 Dec 2026 12:00:00 GMT"},"req_headers":{},"request_time":1797595200.0,"response_time":1797595200.0},{},1797595260.0,shared=True)["action"] == "hit"'),
            ("private_cache_ignores_smaxage", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=10, s-maxage=120","Date":"Fri, 18 Dec 2026 12:00:00 GMT"},"req_headers":{},"request_time":1797595200.0,"response_time":1797595200.0},{},1797595260.0,shared=False)["action"] == "revalidate"'),
            ("private_response_shared_miss", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"private, max-age=60"},"req_headers":{},"request_time":1000.0,"response_time":1000.0},{},1010.0,shared=True)["action"] == "miss"'),
            ("private_response_private_hit", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"private, max-age=60"},"req_headers":{},"request_time":1000.0,"response_time":1000.0},{},1010.0,shared=False)["action"] == "hit"'),
            ("vary_star_always_miss", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=60","Vary":"*"},"req_headers":{"Accept":"*/*"},"request_time":1000.0,"response_time":1000.0},{"Accept":"*/*"},1005.0)["action"] == "miss"'),
            ("vary_header_match_and_mismatch", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=60","Vary":"Accept-Encoding"},"req_headers":{"accept-encoding":"gzip"},"request_time":1000.0,"response_time":1000.0},{"Accept-Encoding":"gzip"},1005.0)["action"] == "hit" and http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=60","Vary":"Accept-Encoding"},"req_headers":{"accept-encoding":"gzip"},"request_time":1000.0,"response_time":1000.0},{"Accept-Encoding":"br"},1005.0)["action"] == "miss"'),
            ("expires_zero_already_stale", 'http_cache.evaluate_cache({"status":200,"headers":{"Expires":"0","Date":"Fri, 18 Dec 2026 12:00:00 GMT"},"req_headers":{},"request_time":1797595200.0,"response_time":1797595200.0},{},1797595201.0)["action"] == "revalidate"'),
            ("age_calculation_with_delay", 'abs(http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=100","Age":"20","Date":"Fri, 18 Dec 2026 12:00:00 GMT"},"req_headers":{},"request_time":1797595200.0,"response_time":1797595205.0},{},1797595215.0)["age"] - 35.0) < 0.01'),
            ("swr_hit_when_within_window", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=10, stale-while-revalidate=30"},"req_headers":{},"request_time":1000.0,"response_time":1000.0},{},1025.0) == {"action":"hit","stale_while_revalidate":True,"age":25.0,"freshness_lifetime":10.0}'),
            ("swr_blocked_by_must_revalidate", 'http_cache.evaluate_cache({"status":200,"headers":{"Cache-Control":"max-age=10, stale-while-revalidate=30, must-revalidate"},"req_headers":{},"request_time":1000.0,"response_time":1000.0},{},1025.0)["action"] == "revalidate"'),
            ("if_match_rejects_weak_etag", 'http_cache.check_preconditions("PUT", {"If-Match": \'W/"abc"\'}, \'W/"abc"\', None) == 412 and http_cache.check_preconditions("PUT", {"If-Match": \'"abc"\'}, \'W/"abc"\', None) == 412'),
            ("if_none_match_weak_matches_and_method_code", 'http_cache.check_preconditions("GET", {"If-None-Match": \'"abc"\'}, \'W/"abc"\', None) == 304 and http_cache.check_preconditions("PUT", {"If-None-Match": \'"abc"\'}, \'W/"abc"\', None) == 412'),
            ("if_none_match_overrides_ims", 'http_cache.check_preconditions("GET", {"If-None-Match": \'"old"\', "If-Modified-Since": "Fri, 18 Dec 2026 12:00:00 GMT"}, \'"new"\', "Fri, 18 Dec 2026 11:00:00 GMT") is None'),
            ("ims_304_when_not_modified", 'http_cache.check_preconditions("GET", {"If-Modified-Since": "Fri, 18 Dec 2026 12:00:00 GMT"}, None, "Fri, 18 Dec 2026 11:00:00 GMT") == 304'),
        ],
    },
    {
        "id": "sql_window_eval",
        "output_files": ["sql_win.py"],
        "task": (
            "Implement `sql_win.py` (Python stdlib ONLY, do NOT import `sqlite3` or `duckdb`) providing:\n"
            "`eval_window(rows: list[dict], specs: list[dict]) -> list[dict]`\n"
            "Returns new dicts (preserving original row order of `rows`, copying each input row and adding each spec's `as` column).\n"
            "Each spec dict in `specs` has:\n"
            "- `as`: output column name (str)\n"
            "- `func`: `'row_number' | 'rank' | 'dense_rank' | 'sum' | 'count' | 'avg' | 'min' | 'max' | 'lag' | 'lead' | 'first_value' | 'last_value'`\n"
            "- `col`: optional column name (None for `row_number`/`rank`/`dense_rank`/`count` as COUNT(*))\n"
            "- `offset`: int (default 1, for `lag`/`lead`), `default`: any (default None, for `lag`/`lead`)\n"
            "- `partition_by`: list[str] (optional, default `[]`; `None` values form their own partition just like SQL)\n"
            "- `order_by`: list[tuple[str, str]] or list[tuple[str, str, str]] where each item is `(col, 'asc'|'desc')` or `(col, 'asc'|'desc', 'nulls_first'|'nulls_last')`. Default SQL null order: `asc` -> `nulls_last`, `desc` -> `nulls_first`.\n"
            "- `frame`: optional dict `{'mode': 'rows'|'range', 'start': int|'unbounded_preceding'|'current_row', 'end': int|'current_row'|'unbounded_following'}` (for integer offsets, negative = preceding, positive = following, 0 = current row).\n"
            "CRITICAL SQL Window Rules:\n"
            "1. Default frame for aggregates (`sum`, `count`, `avg`, `min`, `max`, `first_value`, `last_value`):\n"
            "   - If `order_by` is present and `frame` is omitted: `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` (peers with equal `order_by` keys are ALL included in each other's frame!).\n"
            "   - If `order_by` is empty and `frame` is omitted: entire partition (`ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`).\n"
            "2. `COUNT(col)` counts non-None values; `COUNT(*)` (`col is None`) counts all rows in frame; `SUM`/`AVG`/`MIN`/`MAX` ignore `None` and return `None` when all values in the frame are `None`.\n"
            "3. `RANK` leaves gaps on ties (1, 1, 3); `DENSE_RANK` has no gaps (1, 1, 2); `ROW_NUMBER` is strictly 1, 2, 3.\n"
            "4. `RANGE` with numeric offsets (e.g., `{'mode':'range','start':-10,'end':0}`): includes rows in the same partition whose single `order_by` key `v` satisfies `cur - 10 <= v <= cur` (for `asc`; for `desc`, `cur <= v <= cur + 10` for preceding, i.e., moving along the sort direction!).\n"
            "5. Output rows MUST remain in the exact input order of `rows` even when multiple specs use different `partition_by`/`order_by`."
        ),
        "smoke_script": textwrap.dedent("""\
            import inspect, os, sys
            sys.path.insert(0, os.getcwd())
            import sql_win
            assert "sqlite3" not in inspect.getsource(sql_win)
            out = sql_win.eval_window([{"k":"a","v":10},{"k":"a","v":20}], [{"as":"rn","func":"row_number","partition_by":["k"],"order_by":[("v","asc")]}])
            assert [r["rn"] for r in out] == [1, 2]
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("no_sqlite3", '"sqlite3" not in inspect.getsource(sql_win)'),
            ("preserves_input_order", '[r["id"] for r in sql_win.eval_window([{"id":1,"v":30},{"id":2,"v":10},{"id":3,"v":20}], [{"as":"rn","func":"row_number","order_by":[("v","asc")]}])] == [1,2,3] and [r["rn"] for r in sql_win.eval_window([{"id":1,"v":30},{"id":2,"v":10},{"id":3,"v":20}], [{"as":"rn","func":"row_number","order_by":[("v","asc")]}])] == [3,1,2]'),
            ("rank_and_dense_rank_ties", '[(r["rk"], r["drk"]) for r in sql_win.eval_window([{"v":10},{"v":10},{"v":20},{"v":20},{"v":30}], [{"as":"rk","func":"rank","order_by":[("v","asc")]},{"as":"drk","func":"dense_rank","order_by":[("v","asc")]}])] == [(1,1),(1,1),(3,2),(3,2),(5,3)]'),
            ("default_range_includes_peers", '[r["s"] for r in sql_win.eval_window([{"v":10},{"v":10},{"v":20}], [{"as":"s","func":"sum","col":"v","order_by":[("v","asc")]}])] == [20, 20, 40]'),
            ("rows_frame_excludes_future_peers", '[r["s"] for r in sql_win.eval_window([{"v":10},{"v":10},{"v":20}], [{"as":"s","func":"sum","col":"v","order_by":[("v","asc")],"frame":{"mode":"rows","start":"unbounded_preceding","end":"current_row"}}])] == [10, 20, 40]'),
            ("no_order_by_full_partition", '[r["s"] for r in sql_win.eval_window([{"g":"a","v":1},{"g":"a","v":2},{"g":"b","v":5}], [{"as":"s","func":"sum","col":"v","partition_by":["g"]}])] == [3, 3, 5]'),
            ("null_partition_grouped", '[r["c"] for r in sql_win.eval_window([{"g":None,"v":1},{"g":None,"v":2},{"g":"a","v":3}], [{"as":"c","func":"count","partition_by":["g"]}])] == [2, 2, 1]'),
            ("count_col_vs_count_star", '[(r["cs"], r["cc"], r["sm"]) for r in sql_win.eval_window([{"v":None},{"v":None}], [{"as":"cs","func":"count"},{"as":"cc","func":"count","col":"v"},{"as":"sm","func":"sum","col":"v"}])] == [(2,0,None),(2,0,None)]'),
            ("default_null_ordering_asc_desc", '[r["rn_a"] for r in sql_win.eval_window([{"v":None},{"v":2},{"v":1}], [{"as":"rn_a","func":"row_number","order_by":[("v","asc")]}])] == [3,2,1] and [r["rn_d"] for r in sql_win.eval_window([{"v":None},{"v":2},{"v":1}], [{"as":"rn_d","func":"row_number","order_by":[("v","desc")]}])] == [1,2,3]'),
            ("explicit_nulls_first_last", '[r["rn"] for r in sql_win.eval_window([{"v":None},{"v":2},{"v":1}], [{"as":"rn","func":"row_number","order_by":[("v","asc","nulls_first")]}])] == [1,3,2]'),
            ("lag_and_lead_with_default", '[(r["lg"], r["ld"]) for r in sql_win.eval_window([{"t":1,"v":10},{"t":2,"v":20},{"t":3,"v":30}], [{"as":"lg","func":"lag","col":"v","offset":2,"default":-1,"order_by":[("t","asc")]},{"as":"ld","func":"lead","col":"v","offset":1,"default":99,"order_by":[("t","asc")]}])] == [(-1,20),(-1,30),(10,99)]'),
            ("rows_sliding_window", '[r["s"] for r in sql_win.eval_window([{"t":1,"v":1},{"t":2,"v":2},{"t":3,"v":4},{"t":4,"v":8}], [{"as":"s","func":"sum","col":"v","order_by":[("t","asc")],"frame":{"mode":"rows","start":-1,"end":1}}])] == [3,7,14,12]'),
            ("range_numeric_offset_asc", '[r["s"] for r in sql_win.eval_window([{"t":0,"v":1},{"t":5,"v":2},{"t":10,"v":4},{"t":12,"v":8}], [{"as":"s","func":"sum","col":"v","order_by":[("t","asc")],"frame":{"mode":"range","start":-10,"end":0}}])] == [1,3,7,14]'),
            ("first_and_last_value_default_frame", '[(r["fv"], r["lv"]) for r in sql_win.eval_window([{"t":1,"v":"a"},{"t":2,"v":"b"},{"t":2,"v":"c"}], [{"as":"fv","func":"first_value","col":"v","order_by":[("t","asc")]},{"as":"lv","func":"last_value","col":"v","order_by":[("t","asc")]}])] == [("a","a"),("a","c"),("a","c")]'),
            ("multiple_specs_different_orders", '[(r["a"], r["b"]) for r in sql_win.eval_window([{"x":1,"y":20},{"x":2,"y":10}], [{"as":"a","func":"row_number","order_by":[("x","asc")]},{"as":"b","func":"row_number","order_by":[("y","asc")]}])] == [(1,2),(2,1)]'),
        ],
    },
    {
        "id": "cron_tz_dst",
        "output_files": ["cron_tz.py"],
        "task": (
            "Implement `cron_tz.py` (Python stdlib ONLY using `datetime` and `zoneinfo.ZoneInfo`) providing:\n"
            "`next_runs_tz(expr: str, start_iso: str, tz_name: str, count: int) -> list[str]`\n"
            "Requirements:\n"
            "1. Standard 5-field cron `minute hour dom month dow` (supports `*`, lists, ranges, steps `*/n`, `a-b/n`, `a/n`, month names `JAN-DEC`, dow `0-7` / `SUN-SAT`, Vixie OR semantics when both dom and dow are restricted).\n"
            "2. `start_iso` is an ISO-8601 timestamp WITH offset (e.g. `'2026-03-08T01:30-05:00'` or `'2026-11-01T01:15-04:00'`), converted to `ZoneInfo(tz_name)`. Returned timestamps MUST be formatted as `YYYY-MM-DDTHH:MM±HH:MM` in `tz_name`, strictly AFTER `start_iso` in real UTC instant order!\n"
            "3. CRITICAL DST rules:\n"
            "   - **Spring-forward gap** (e.g. `America/New_York` 2026-03-08 02:00..02:59 does NOT exist because clocks jump 01:59-05:00 -> 03:00-04:00): any matching wall-clock time that falls inside a nonexistent gap MUST BE SKIPPED (do not shift it to 03:30 and do not emit an invalid time).\n"
            "   - **Fall-back ambiguous hour** (e.g. `America/New_York` 2026-11-01 01:00..01:59 occurs twice: first at `-04:00` fold=0, then at `-05:00` fold=1): a scheduled wall-clock time in the ambiguous hour MUST fire ONLY ONCE at the FIRST occurrence (`fold=0`, `-04:00`), EXCEPT when the cron runs every N minutes across the hour? NO: keep the rule exact and simple: **every scheduled wall-clock `(Y,M,D,H,m)` fires at most ONCE, at `fold=0`**. So if `start_iso` is `2026-11-01T01:15-04:00`, `30 1 * * *` fires at `2026-11-01T01:30-04:00` (fold=0), and if `start_iso` is `2026-11-01T01:45-04:00`, `30 1 * * *` does NOT fire again at `01:30-05:00`, its next run is `2026-11-02T01:30-05:00`!\n"
            "   - Also works for non-hour DST zones like `Australia/Lord_Howe` (30-minute DST shift!) and Southern Hemisphere zones (`Australia/Sydney`).\n"
            "4. Fast on sparse schedules (`0 0 29 2 *` skipping non-leap 2100); invalid cron/tz/impossible dates (`0 0 30 2 *`) raise `ValueError`."
        ),
        "smoke_script": textwrap.dedent("""\
            import os, sys
            sys.path.insert(0, os.getcwd())
            import cron_tz
            assert cron_tz.next_runs_tz("0 9 * * *", "2026-01-01T08:00-05:00", "America/New_York", 2) == [
                "2026-01-01T09:00-05:00", "2026-01-02T09:00-05:00"
            ]
            print("SMOKE_OK")
        """),
        "hidden_tests": [
            ("spring_forward_skips_gap", 'cron_tz.next_runs_tz("30 2 * * *", "2026-03-07T03:00-05:00", "America/New_York", 2) == ["2026-03-09T02:30-04:00", "2026-03-10T02:30-04:00"]'),
            ("spring_forward_exact_boundary", 'cron_tz.next_runs_tz("0 * * * *", "2026-03-08T01:00-05:00", "America/New_York", 2) == ["2026-03-08T03:00-04:00", "2026-03-08T04:00-04:00"]'),
            ("spring_forward_every_30m", 'cron_tz.next_runs_tz("*/30 * * * *", "2026-03-08T01:30-05:00", "America/New_York", 2) == ["2026-03-08T03:00-04:00", "2026-03-08T03:30-04:00"]'),
            ("fall_back_fires_fold0_once", 'cron_tz.next_runs_tz("30 1 * * *", "2026-11-01T01:15-04:00", "America/New_York", 2) == ["2026-11-01T01:30-04:00", "2026-11-02T01:30-05:00"]'),
            ("fall_back_after_fold0_skips_fold1", 'cron_tz.next_runs_tz("30 1 * * *", "2026-11-01T01:45-04:00", "America/New_York", 1) == ["2026-11-02T01:30-05:00"]'),
            ("fall_back_start_in_fold1_does_not_repeat_fold0", 'cron_tz.next_runs_tz("30 1 * * *", "2026-11-01T01:15-05:00", "America/New_York", 1) == ["2026-11-02T01:30-05:00"]'),
            ("fall_back_hourly_no_duplicate_0100", 'cron_tz.next_runs_tz("0 * * * *", "2026-11-01T00:00-04:00", "America/New_York", 3) == ["2026-11-01T01:00-04:00", "2026-11-01T02:00-05:00", "2026-11-01T03:00-05:00"]'),
            ("start_in_different_offset_converted", 'cron_tz.next_runs_tz("0 9 * * *", "2026-03-08T12:00+00:00", "America/New_York", 1) == ["2026-03-08T09:00-04:00"]'),
            ("lord_howe_30min_gap", 'cron_tz.next_runs_tz("15 2 * * *", "2026-10-03T03:00+10:30", "Australia/Lord_Howe", 2) == ["2026-10-05T02:15+11:00", "2026-10-06T02:15+11:00"]'),
            ("vixie_or_semantics", 'cron_tz.next_runs_tz("0 12 15 * 1", "2026-01-01T00:00+00:00", "UTC", 3) == ["2026-01-05T12:00+00:00", "2026-01-12T12:00+00:00", "2026-01-15T12:00+00:00"]'),
            ("leap_year_2100_skip", 'cron_tz.next_runs_tz("0 0 29 2 *", "2096-01-01T00:00+00:00", "UTC", 2) == ["2096-02-29T00:00+00:00", "2104-02-29T00:00+00:00"]'),
            ("invalid_feb30_and_bad_tz", '_raises(ValueError, cron_tz.next_runs_tz, "0 0 30 2 *", "2026-01-01T00:00+00:00", "UTC", 1) and _raises(ValueError, cron_tz.next_runs_tz, "0 0 * * *", "2026-01-01T00:00+00:00", "Mars/Olympus", 1)'),
        ],
    },
]


def grade_hidden(workdir: str, module_name: str, tests: list[tuple[str, str]]) -> dict:
    runner = textwrap.dedent(f"""\
        import inspect, json, os, sys
        sys.path.insert(0, os.getcwd())
        import {module_name}

        def _raises(exc_t, fn, *a, **k):
            try:
                fn(*a, **k)
                return False
            except exc_t:
                return True
            except Exception:
                return False

        tests = {tests!r}
        results = []
        for name, expr in tests:
            try:
                ok = bool(eval(expr, {{"{module_name}": {module_name}, "inspect": inspect, "_raises": _raises}}))
                results.append({{"name": name, "passed": ok, "error": None if ok else "AssertionFalse"}})
            except Exception as exc:
                results.append({{"name": name, "passed": False, "error": f"{{type(exc).__name__}}: {{exc}}"}})
        print(json.dumps(results))
    """)
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "passed_count": 0,
            "total_count": len(tests),
            "full_pass": False,
            "failed_names": [n for n, _ in tests],
            "import_error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-500:],
        }
    items = json.loads(proc.stdout.strip().splitlines()[-1])
    passed_n = sum(1 for it in items if it["passed"])
    failed = [f"{it['name']}({it['error']})" for it in items if not it["passed"]]
    return {
        "passed_count": passed_n,
        "total_count": len(items),
        "full_pass": passed_n == len(items),
        "failed_names": failed,
        "import_error": None,
    }


def run_one(task_spec: dict, preset: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        sfile = Path(td) / "_smoke.py"
        sfile.write_text(task_spec["smoke_script"], encoding="utf-8")
        os.environ.pop("GVS5H_SWARM_BOARD_COLLECT_ALL", None)
        res = solve_task(
            task=task_spec["task"],
            workdir=td,
            preset=preset,
            output_files=task_spec["output_files"],
            verify_cmd=f"PYTHONPATH=. {sys.executable} _smoke.py",
            max_iters=2,
            timeout_s=60,
            task_id=f"acc_{task_spec['id']}_{preset}",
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
        print(
            f"  --> HIDDEN GRADE [{task_spec['id']} / {preset}]: "
            f"{hidden['passed_count']}/{hidden['total_count']} (full={hidden['full_pass']}) "
            f"failed={hidden['failed_names'][:4]}",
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
            "artifact_dir": res["artifact_dir"],
        }


def main() -> None:
    report = []
    # Run home-board (xhigh + file shelf + coach + peer check) first while 3080 is warm on 256k, then home-race
    for preset in ("home-board", "home-race"):
        for t in TASKS:
            print(f"\n=== {t['id']} : {preset} ===", flush=True)
            row = run_one(t, preset)
            report.append(row)
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== BENCHMARK COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
