"""Full tool-calling worker agent with copy-on-write per-worker filesystem sandbox.

Gives every GVS5H solver / batch worker native agentic tool-calling capability
(`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`)
inside an isolated copy-on-write sandbox so 4 to 12 parallel workers can inspect,
edit, compile, run Python/C probes, and verify concurrently with zero file collisions.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import fnmatch
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .board import SwarmBoard
from .gateway import est_prompt_tokens, gateway_chat_stream
from .presets import get_catalog, load_config
from .proc_guard import cleanup_sandbox_processes, record_retired_sandbox, run_guarded_command

# 0 = unlimited tool rounds while advancing (stops on stall or safety cap).
DEFAULT_WORKER_TOOL_ROUNDS = int(os.environ.get("GVS5H_WORKER_TOOL_ROUNDS", "0"))
DEFAULT_WORKER_STALL_ROUNDS = int(os.environ.get("GVS5H_WORKER_STALL_ROUNDS", "4"))
DEFAULT_WORKER_SAFETY_CAP = int(os.environ.get("GVS5H_WORKER_SAFETY_CAP", "80"))
PERSISTENT_SOLVER_MAX_TOKENS = int(os.environ.get("GVS5H_LIVE_SOLVER_MAX_TOKENS", "750000"))

SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
}

# Common top-level writable directories materialized as real dirs (with symlinked files)
# so even shell redirection (`> tools/foo.c`) inside run_command never leaks into real workdir.
_WRITABLE_TOP_DIRS = {
    "tools",
    "scripts",
    "src",
    "docs",
    "tests",
    "test",
    "lib",
    "pkg",
    "cmd",
    "app",
    "include",
    "bin",
    "utils",
    "helpers",
}

_BINARY_EXTS = {".o", ".a", ".so", ".dylib", ".dll", ".exe", ".pyc", ".pyo", ".bin", ".img", ".elf", ".class"}


def _is_under(path_real: str, root_real: str) -> bool:
    try:
        return os.path.commonpath([root_real, path_real]) == root_real
    except ValueError:
        return False


def _is_explicit_tmp(raw_path: str) -> tuple[bool, Path | None]:
    raw = (raw_path or "").strip()
    cand = Path(os.path.expanduser(raw))
    if not cand.is_absolute() or ".." in cand.parts:
        return False, None
    resolved = os.path.realpath(str(cand))
    for tmp_root in (os.path.realpath("/tmp"), "/tmp", "/private/tmp"):
        if _is_under(resolved, tmp_root):
            return True, Path(resolved)
    return False, None


def _normalize_rel(path_str: str) -> str:
    p = (path_str or "").strip().strip("`").strip("\"'").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _looks_binary(p: Path) -> bool:
    if p.suffix.lower() in _BINARY_EXTS:
        return True
    try:
        head = p.read_bytes()[:512]
    except OSError:
        return True
    if not head:
        return False
    if head.startswith((b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")):
        return True
    return b"\x00" in head


_RUNTIME_ENV_DIRS: frozenset[str] = frozenset({".venv", "venv", "node_modules"})


def _is_venv_dir(p: Path) -> bool:
    try:
        return (
            p.is_dir()
            and not p.is_symlink()
            and (
                p.name in (".venv", "venv")
                or (p / "pyvenv.cfg").is_file()
                or (p / "conda-meta").is_dir()
            )
        )
    except OSError:
        return False


_STAGED_HOST_LOCK = threading.Lock()
_STAGED_HOST_MAP: dict[str, tuple[Path, Path]] = {}


@contextmanager
def _staged_host_context(stage_dir: str | Path, host_workdir: str | Path):
    """Associate a temporary staging directory with its original host workdir across worker threads."""
    key = os.path.realpath(str(stage_dir))
    val = (Path(host_workdir), Path(os.path.abspath(str(host_workdir))))
    with _STAGED_HOST_LOCK:
        prev = _STAGED_HOST_MAP.get(key)
        _STAGED_HOST_MAP[key] = val
    try:
        yield
    finally:
        with _STAGED_HOST_LOCK:
            if prev is None:
                _STAGED_HOST_MAP.pop(key, None)
            else:
                _STAGED_HOST_MAP[key] = prev


def _expand_staged_workdirs(*workdirs: Path) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    queue: list[Path] = [w for w in workdirs if w is not None]
    while queue:
        w = queue.pop(0)
        out.append(w)
        rk = os.path.realpath(str(w))
        if rk in seen:
            continue
        seen.add(rk)
        with _STAGED_HOST_LOCK:
            mapped = _STAGED_HOST_MAP.get(rk)
        if mapped:
            queue.extend(mapped)
    return out


def _host_path_spellings(*workdirs: Path) -> list[str]:
    """Every way a shell command can spell host workdir(s) (absolute, ~, $HOME, ${HOME}, split-quoted), longest first."""
    expanded = _expand_staged_workdirs(*workdirs)
    out = {str(p).rstrip(os.sep) for w in expanded for p in (w, w.resolve())}
    home = os.environ.get("HOME", "")
    for h in {home.rstrip(os.sep), os.path.realpath(home)} if home else ():
        for p in list(out):
            if p.startswith(h + os.sep):
                tail = p[len(h):]
                out.update(pre + tail for pre in ("~", "$HOME", "${HOME}", '"$HOME"', '"${HOME}"'))
    return sorted((p for p in out if p), key=len, reverse=True)


def _host_path_pattern(raw_p: str) -> str:
    """Match a whole host path, including one glued to a flag (-I/abs, -L/abs, -o/abs) or a file:// scheme."""
    return r"(?<![\w./-])((?:-[A-Za-z][\w-]*|file://)?)" + re.escape(raw_p) + r"(?![\w.-])"


# Loaded by every Python the isolated command starts. Editable installs in a venv outside the workdir still put
# host paths on sys.path, so remap those entries in place (order kept, nothing added that could shadow stdlib).
# The default map is baked into each sandbox's sitecustomize.py so even `env -i` preserves host->sandbox remapping!
_PYSHIM_SRC = '''
import json, os, sys

_DEFAULT_MAP = json.loads(__DEFAULT_MAP_JSON__)


def _remap():
    raw = os.environ.get("GVS5H_PATH_MAP")
    m = json.loads(raw) if raw else _DEFAULT_MAP
    roots, iso = m.get("from") or [], m.get("to") or ""

    def fix(p):
        for r in roots:
            if isinstance(p, str) and (p == r or p.startswith(r + os.sep)):
                return iso + p[len(r):]
        return p

    sys.path[:] = [fix(p) for p in sys.path]
    for name, mod in list(sys.modules.items()):
        if name.startswith(("__editable__", "_editable")):
            for k, v in list((getattr(mod, "MAPPING", None) or {}).items()):
                mod.MAPPING[k] = fix(v)
            for k, v in list((getattr(mod, "NAMESPACES", None) or {}).items()):
                mod.NAMESPACES[k] = [fix(p) for p in v]


def _chain():
    from importlib.machinery import PathFinder
    from importlib.util import module_from_spec
    here = os.path.realpath(os.path.dirname(__file__))
    spec = PathFinder.find_spec("sitecustomize", [p for p in sys.path if os.path.realpath(p) != here])
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(module_from_spec(spec))


_remap()
_chain()
'''
_pyshim_lock = threading.Lock()
_pyshim_cache: dict[tuple[tuple[str, ...], str], str] = {}
atexit.register(lambda: [shutil.rmtree(d, True) for d in _pyshim_cache.values()])


def _ensure_pyshim_dir(from_roots: tuple[str, ...] | list[str] = (), iso_to: str = "") -> str:
    key = (tuple(from_roots), str(iso_to))
    with _pyshim_lock:
        d = _pyshim_cache.get(key)
        if d and os.path.isfile(os.path.join(d, "sitecustomize.py")):
            return d
        for old_key in [k for k in _pyshim_cache if k[1] and not os.path.isdir(k[1])]:
            shutil.rmtree(_pyshim_cache.pop(old_key), ignore_errors=True)
        d = tempfile.mkdtemp(prefix="gvs5h_pyshim_")
        baked_literal = json.dumps(json.dumps({"from": list(from_roots), "to": str(iso_to)}))
        Path(d, "sitecustomize.py").write_text(
            _PYSHIM_SRC.replace("__DEFAULT_MAP_JSON__", baked_literal),
            encoding="utf-8",
        )
        _pyshim_cache[key] = d
        return d


def _sub_host_paths_in_cmd(cmd: str, host_spellings: list[str], iso_s: str) -> str:
    """Point host workdir paths in a shell command at the sandbox, even when quotes split them (`"$HOME/Code"/proj/*.py`).

    Only the path itself is swapped and its delimiter quotes are kept in order, so globs, variables and `$(...)`
    behind it still expand, at any nesting (`bash -c`, heredocs, redirects), including folder names with quotes or `$`.
    """
    quote = r"""\\?["']"""
    gap_nc = f"(?:{quote})*"
    for p in host_spellings:
        if p.startswith(('"$HOME"', '"${HOME}"')):
            continue
        units = re.findall(r"\$\{HOME\}|\$HOME|.", p)
        has_q = any(u in ('"', "'") for u in units)
        gap = f"({gap_nc}?)" if has_q else gap_nc

        def _unit_pat(u: str) -> str:
            if u.isalnum() or len(u) > 1:
                return re.escape(u)
            if u == "'":
                # How a literal ' is spelled inside '...' (POSIX, shlex.quote), also inside single- or double-quoted `bash -c`
                spelled = ["'\\''", "'\"'\"'", "\\'", "'"]
                spelled += [x.replace("'", "'\"'\"'") for x in spelled] + [x.replace("'", "'\\''") for x in spelled]
                pats = (
                    [r"'(?:\\)+''", r"""'(?:\\)+"'(?:\\)+"'"""]
                    + [re.escape(x) for x in sorted(set(spelled) - {"'"}, key=len, reverse=True)]
                    + [r"(?:\\)+'", re.escape("'")]
                )
                return "(?:" + "|".join(pats) + ")"
            if u == '"':
                return r"""(?:\\+)?["]"""
            return r"(?:\\+)?" + re.escape(u)

        path = gap.join(_unit_pat(u) for u in units)
        if has_q:
            cmd = re.sub(
                rf"(?<![\w./-])((?:-[A-Za-z][\w-]*|file://)?)({path})(?!{gap_nc}[\w.-])",
                lambda m: m.group(1) + iso_s + "".join(g for g in m.groups()[2:] if g),
                cmd,
            )
        else:
            cmd = re.sub(
                rf"(?<![\w./-])((?:-[A-Za-z][\w-]*|file://)?)({path})(?!{gap_nc}[\w.-])",
                lambda m: m.group(1) + iso_s + "".join(re.findall(quote, m.group(2))),
                cmd,
            )
    return cmd


def _is_shell_data(prefix: str, *, readers: str | None = None) -> bool:
    """True when what follows `prefix` in a shell command is only text to its command (`printf 'X`, `cat > f <<EOF`)."""
    if readers is None:
        readers = r"echo|printf|cat|tee|[ef]?grep|rg|sed|awk|perl|python[\d.]*|node|jq|git|diff|cmp|test|\[\[?"
    # Drop finished quotes, comments, substitutions and heredocs; unwrap quoted executables ("grep", "/Shared Tools/bin/python").
    def _skel(m: re.Match[str]) -> str:
        if m.group("rest") is not None:
            return "\n" if re.search(r"\|\s*(?:\S*/)?\w*sh\b", m.group("rest")) else '"'
        tok = m.group(0)
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
            inner = tok[1:-1]
            is_s_arg = bool(re.search(r"(?:-[iv0]*S|--split-string)(?:=|\s+)?$", prefix[: m.start()]))
            if is_s_arg and inner and "`" not in inner and "$(" not in inner and "\n" not in inner:
                inner_unq = inner.replace('\\"', '"') if tok[0] == '"' else inner
                # Keep compound quoted assignments (`APP_NAME="My Project"`, `PYTHONPATH=/SHIM:"src:vendor packages"`)
                # as single tokens, and preserve single-token `-S'python3'` or trailing `-S '"-u"'` flags!
                sub_toks = [
                    m_t.group(0)
                    for m_t in re.finditer(
                        r'(?:[A-Za-z_]\w*=(?:"[^"]*"|\'[^\']*\'|[^\s"\'])+|"[^"]*"|\'[^\']*\'|\S+)',
                        inner_unq,
                    )
                ]
                idx_t = 0
                while idx_t < len(sub_toks):
                    t_cur = sub_toks[idx_t]
                    t_unq = (
                        t_cur[1:-1]
                        if len(t_cur) >= 2 and t_cur[0] == t_cur[-1] and t_cur[0] in ("'", '"')
                        else t_cur
                    )
                    if re.fullmatch(r"-\w*[uCP]", t_unq):
                        if idx_t + 1 < len(sub_toks):
                            idx_t += 2
                        else:
                            return " " + t_unq
                    elif t_unq.startswith("-") or re.match(r"^[A-Za-z_]\w*=", t_unq):
                        idx_t += 1
                    else:
                        cmd_base = t_unq.rsplit("/", 1)[-1]
                        if re.fullmatch(rf"(?:{readers})", cmd_base):
                            return " __Q__/" + cmd_base
                        if cmd_base == "env":
                            return " __Q__/env"
                        return " _"
                return " -"
            if inner and not re.search(r"""[\s;&|()"'\\`]""", inner):
                return inner
            if inner and "`" not in inner and "$(" not in inner and "\n" not in inner:
                if re.match(r"^[A-Za-z_]\w*=", inner):
                    return inner.split("=", 1)[0] + "=_"
                if "=" not in inner:
                    base = inner.rsplit("/", 1)[-1]
                    if re.fullmatch(rf"(?:env|{readers})", base):
                        return "__Q__/" + base
        return "_"

    toks = (
        r"""\\[\s\S]|(?<!\S)\#[^\n]*|'[^']*'|"(?:\\[\s\S]|[^"\\])*"|\$\([^()]*\)|`[^`]*`"""
        r"""|(?<!<)<<-?[ \t]*(["']?)([A-Za-z_]\w*)\1[^\n]*\n(?:.*\n)*?[ \t]*\2(?=\n)"""
        r"""|(?<!<)<<-?[ \t]*["']?[A-Za-z_]\w*["']?(?P<rest>[^\n]*)\n"""
    )
    env_wrap = r"(?:[^\s=]*/)?env(?:\s+(?:-\w*[uCP]\s+\S+|-\S*|\w+=\S*))*+"
    lead_no_env = r"\s*(?:(?:if|then|elif|else|while|until|do|time|!|\{|command|nohup|nice(?:\s+-n\s+\S+)?|exec|\w+=\S*)\s+)*"

    def _seg_owns_env(sk_before: str) -> bool:
        seg = re.split(r"""[;&|\n()"']""", re.split(r"\$\(|`", sk_before)[-1])[-1]
        return bool(re.fullmatch(rf"{lead_no_env}{env_wrap}\s*", seg))

    # Inside an unclosed `env -S "...` span, drop the opening quote and unescape `\"`. Finished tokens are masked first
    # (Gemini R24 B1) and only `env` owns `-S` so `rg -S` / `grep -E -S` / `git log -S` stay quoted (Gemini R25 B2).
    masked = re.sub(toks, lambda m: "_" * len(m.group(0)), prefix)
    m_open_s = re.search(r"""(?:^|[\s;&|()])(?P<flag>(?:-[iv0]*S|--split-string)(?:=|\s+)?)"[^"]*$""", masked)
    if m_open_s and _seg_owns_env(re.sub(toks, _skel, prefix[: m_open_s.start("flag")])):
        q_at = masked.index('"', m_open_s.start("flag"))
        prefix = prefix[:q_at].rstrip("=") + " " + prefix[q_at + 1 :].replace('\\"', '"')

    skeleton = re.sub(toks, _skel, prefix)
    # Any remaining `-S '` / `--split-string='` quote owned by `env` is unclosed (we are INSIDE `env -S '...'`),
    # so drop its quote boundary to keep `env -S` flags/assignments attached to the command inside `-S` (Astra R22 #1)!
    skeleton = re.sub(
        r"""(?:^|[\s;&|()])(?P<flag>(?:-[iv0]*S|--split-string)(?:=|\s+)?)(?P<q>['"])""",
        lambda m: (
            m.group(0)[: m.start("flag") - m.start()] + m.group("flag").rstrip("=") + " "
            if _seg_owns_env(skeleton[: m.start("flag")])
            else m.group(0)
        ),
        skeleton,
    )
    # Inside `$(` commands start over; otherwise each open quote belongs to the last command before it.
    levels = re.split(r"[\"']", re.split(r"\$\(|`", skeleton)[-1])
    lead = rf"\s*(?:(?:if|then|elif|else|while|until|do|time|!|\{{|command|nohup|nice(?:\s+-n\s+\S+)?|exec|\w+=\S*|{env_wrap})\s+)*(?:[^\s=]*/)?"
    return any(re.match(rf"{lead}(?:{readers})(?=\s|$)", re.split(r"[;&|\n()]", lvl)[-1]) for lvl in levels)


def _keep_pyshim_in_cmd(cmd: str, shim_dir: str) -> str:
    """`PYTHONPATH=x cmd` / `export PYTHONPATH=x` replaces the inherited value, so put the shim back in front of it.

    Applies wherever the assignment sits (`if`, `timeout 60 env`, `bash -euo pipefail -c '...'`): a missed one silently
    verifies the host's code. An empty assignment gets the shim alone: a trailing `:` would add the cwd to sys.path.
    """
    # `x="PYTHONPATH=src"` / `x="PYTHONPATH=vendor packages"` / `x+="..."` / `a[0]="..."` only store text,
    # while `--split-string='PYTHONPATH=...'` / `make test RUN="PYTHONPATH=. python ..."` / `eval "$C"` execute!
    def _is_plain_var_literal(s: str, start: int) -> bool:
        m_v = re.search(r"""(?:^|[\s;&|()'"])([A-Za-z_]\w*(?:\[[^\]]*\])?)\+?=(['"])$""", s[:start])
        if not m_v:
            return False
        qch = m_v.group(2)
        lit_pat = r'PYTHONPATH=(?:\\[\s\S]|[^"\\\n])*"' if qch == '"' else r"PYTHONPATH=[^'\n]*'"
        m_lit = re.match(lit_pat, s[start:])
        if not m_lit:
            return False
        var_base = m_v.group(1).split("[", 1)[0]
        ref = rf"""['"]?\$\{{?{re.escape(var_base)}(?!\w)"""
        sh_c = r"\b\w*sh\s+(?:[-+]o\s+\S+\s+|[-+]\S+\s+(?:pipefail\s+)?)*-\w*c(?:\s+--)?\s*"
        # `env $x python` / `env A=1 "$x" python` / `export "$x"` set PYTHONPATH from the literal, so only options and
        # assignments may sit before it: in `env LC_ALL=C grep "$x"` it is grep's argument (Opus R26 + Astra R26 #1).
        word = r"""(?:"[^"]*"|'[^']*'|[^\s"';&|()])+"""
        env_exec = rf"""\benv\s+(?:(?:-\w*[uCP]\s+{word}|(?=["']?(?:-(?![iv0]*S|-split)|\w+=)){word})\s+)*+(?:-[iv0]*S\s*|--split-string[=\s]\s*)?"""
        exports = r"\b(?:export|declare|typeset)\s+(?:(?:-\w+|\w+=\S*)\s+)*+"
        if re.search(rf"(?:\b(?:eval|source)\s+|{sh_c}|{env_exec}|{exports}){ref}", s):
            return False
        runs = r"""\s(?:\\?['"])?(?:\S*/|(?:python[\d.]*|pytest|py\.test|coverage|tox|nox|uv|poetry|pdm|hatch|pipenv|make|env|\w*sh)(?=\\?[\s'"&|;)]|$))"""
        if not re.search(runs, m_lit.group(0)):
            return True
        # A stored command is text only if it is never exported and every use is a grep/rg/test/[ argument
        # (reusing `_is_shell_data` so `LC_ALL=C grep`, `{ grep; }`, `/usr/bin/grep`, `env -S "grep -Fq"` all agree!).
        if re.search(rf"\b(?:export|declare|typeset)\s[^;&|\n]*\b{re.escape(var_base)}\b", s):
            return False
        uses = [u.start() for u in re.finditer(ref, s)]
        return bool(uses) and all(_is_shell_data(s[:u], readers=r"[ef]?grep|rg|test|\[\[?") for u in uses)

    out = re.sub(
        r"""(?<![\w$-])PYTHONPATH=((?:""|'')?(?=[\s;&|)]|$))?""",
        lambda m: m.group(0)
        if (_is_plain_var_literal(cmd, m.start()) or _is_shell_data(cmd[: m.start()]))
        else "PYTHONPATH=" + shim_dir + ("" if m.group(1) is not None else os.pathsep),
        cmd,
    )
    # `env -i`, `env -`, `env -u PYTHONPATH`, `env -i -S"..."`, and `unset PYTHONPATH` drop the inherited shim, so restore it
    gap = r"(?:[ \t]|\\\n)+"
    tok_q = r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|[^\s"'])+"""
    tok_q_opt = r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|[^\s"'])*"""
    q_opt_u = rf"""(?:"-\w*[uCP]"|'-\w*[uCP]'|-\w*[uCP]){gap}{tok_q}"""
    q_opt_o = rf"""(?:"-(?!(?:[iv0]*|-)?S|-split-string\b)[^"]*"|'-(?!(?:[iv0]*|-)?S|-split-string\b)[^']*'|-(?!(?:[iv0]*|-)?S|-split-string\b){tok_q_opt})"""
    opt_flag = rf"(?:{q_opt_u}|{q_opt_o})"
    drops = r"""\s(?:-|-\w*i\w*|--ignore-environment|["']?-\w*u["']?\s*["']?PYTHONPATH["']?|--unset=["']?PYTHONPATH["']?)(?=$|\s|["'])"""
    drops_s = r"""(?:^|\s|["'])(?:-|-\w*i\w*|--ignore-environment|["']?-\w*u["']?\s*["']?PYTHONPATH["']?|--unset=["']?PYTHONPATH["']?)(?=$|\s|["'])"""
    env_cmd = r"""(?:"(?:[^"\\`\n]*/)?env"|'(?:[^'\n]*/)?env'|(?<![\w.$-])env)"""
    # `env -i -S"python t.py"`, `env -S '-u' PYTHONPATH ...`, `env -S "-u \"PYTHONPATH\"" ...`, `env -S '-i' '-u' FOO ...`
    s_arg_tok = r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|[^\s"'&|;()]+)"""
    s_pat = re.compile(
        rf"""(?P<pre>{env_cmd}(?:{gap}{opt_flag})*{gap}(?:-[iv0]*S|--split-string)(?:=|{gap})?)(?P<sarg>{s_arg_tok})(?P<after_opts>(?:{gap}{opt_flag})*)"""
    )
    lead_pat = re.compile(
        rf"""\s*(?:(?:["']?-\w*[uCP]["']?\s+{tok_q}|(?:"-(?:\\.|[^"\\])*"|'-[^']*'|-{tok_q_opt}))(?:\s+|$))*"""
    )
    split_u_pat = re.compile(rf"""({gap}{tok_q})((?:{gap}{opt_flag})*)""")
    rebuilt: list[str] = []
    pos = 0
    while True:
        m = s_pat.search(out, pos)
        if not m:
            rebuilt.append(out[pos:])
            break
        rebuilt.append(out[pos : m.start()])
        end_pos = m.end()
        if _is_shell_data(out[: m.start()]):
            rebuilt.append(m.group(0))
            pos = end_pos
            continue
        pre = m.group("pre")
        sarg = m.group("sarg")
        after_opts = m.group("after_opts")
        if len(sarg) >= 2 and sarg[0] == sarg[-1] and sarg[0] in ("'", '"'):
            q, inner = sarg[0], sarg[1:-1]
        else:
            q, inner = "", sarg
        # Decode escaped quotes inside double-quoted -S while keeping exact index mapping back to `inner`
        if q == '"':
            chars: list[str] = []
            idx_map: list[int] = []
            i_ch = 0
            while i_ch < len(inner):
                if inner[i_ch] == "\\" and i_ch + 1 < len(inner) and inner[i_ch + 1] in ('"', "\\", "$", "`"):
                    chars.append(inner[i_ch + 1])
                    idx_map.append(i_ch)
                    i_ch += 2
                else:
                    chars.append(inner[i_ch])
                    idx_map.append(i_ch)
                    i_ch += 1
            idx_map.append(len(inner))
            work = "".join(chars)
        else:
            work = inner
            idx_map = list(range(len(inner) + 1))
        lead_m = lead_pat.match(work)
        lead = lead_m.group(0) if lead_m else ""
        rest = work[len(lead) :]
        split_arg = ""
        more_opts = ""
        if not rest.strip() and not after_opts and re.search(r"""(?:^|\s)["']?-\w*[uCP]["']?\s*$""", lead):
            sm = split_u_pat.match(out[end_pos:])
            if sm:
                split_arg, more_opts = sm.group(1), sm.group(2)
                end_pos += sm.end()
        check_blob = f"{lead}{split_arg}"
        if not (re.search(drops_s, pre) or re.search(drops_s, check_blob) or re.search(drops_s, after_opts) or re.search(drops_s, more_opts)):
            rebuilt.append(out[m.start() : end_pos])
            pos = end_pos
            continue
        if rest.strip():
            if re.match(r"""["']?PYTHONPATH=""", rest):
                rebuilt.append(out[m.start() : end_pos])
            else:
                raw_split = idx_map[len(lead)]
                rebuilt.append(f"{pre}{q}{inner[:raw_split]}PYTHONPATH={shim_dir} {inner[raw_split:]}{q}{after_opts}")
            pos = end_pos
            continue
        tail = out[end_pos:]
        if re.match(rf"""{gap}["']?PYTHONPATH=""", tail):
            rebuilt.append(out[m.start() : end_pos])
        else:
            rebuilt.append(f"{pre}{sarg}{after_opts}{split_arg}{more_opts} PYTHONPATH={shim_dir}")
        pos = end_pos
    out = "".join(rebuilt)
    return re.sub(
        rf"""({env_cmd}(?:{gap}{opt_flag})++(?!{gap}-)(?!{gap}["']?PYTHONPATH=)|(?<![\w.$-])(?:(?:command|builtin){gap})?unset(?:{gap}[\w-]+)*?{gap}PYTHONPATH(?:{gap}\w+)*(?!\w))""",
        lambda m: m.group(1)
        if (
            (not re.match(r"^(?:(?:command|builtin)\s+)?unset\b", m.group(1)) and not re.search(drops, m.group(1)))
            or _is_shell_data(out[: m.start()])
        )
        else (
            f"{m.group(1)} PYTHONPATH={shim_dir}"
            if not re.match(r"^(?:(?:command|builtin)\s+)?unset\b", m.group(1))
            else f"{{ {m.group(1)}; export PYTHONPATH={shim_dir}; }}"
        ),
        out,
    )


def _rewrite_isolated_paths_in_text(
    text: str,
    host_workdir: Path,
    isolated_root: Path,
    *,
    logical_workdir: Path | None = None,
) -> str:
    """Replace whole-segment host workdir path strings (logical, resolved, ~/$HOME, flags) with isolated_root."""
    out = text
    iso_s = str(isolated_root.resolve())
    # Replace longest path first so /private/var/... matches before /var/...
    for raw_p in _host_path_spellings(host_workdir, *([logical_workdir] if logical_workdir is not None else [])):
        if raw_p != iso_s and raw_p in out:
            out = re.sub(_host_path_pattern(raw_p), lambda m: m.group(1) + iso_s, out)
    return out


def _rewrite_isolated_env_and_cmd(
    cmd: str | None,
    *,
    host_workdir: str | Path,
    isolated_root: str | Path,
    env: dict[str, str],
    logical_workdir: str | Path | None = None,
) -> tuple[str | None, dict[str, str]]:
    """Rewrite host_workdir references inside shell command/env and inject in-place sys.path remapping shim."""
    host_p = Path(host_workdir)
    log_p = Path(logical_workdir) if logical_workdir is not None else Path(os.path.abspath(str(host_workdir)))
    iso_p = Path(isolated_root).resolve()
    host_variants = [p for p in _host_path_spellings(host_p, log_p) if p != str(iso_p)]
    new_cmd = _sub_host_paths_in_cmd(cmd, host_variants, str(iso_p)) if isinstance(cmd, str) else cmd
    abs_roots = [p for p in host_variants if os.path.isabs(p)]
    for k, v in list(env.items()):
        if not v or k in ("GVS5H_REAL_WORKDIR", "GVS5H_LOGICAL_WORKDIR", "GVS5H_SBX_ROOT", "GVS5H_EXTRA_HOST_WORKDIRS", "GVS5H_PATH_MAP", "GVS5H_PYSHIM_DIR"):
            continue
        if any(hv in v for hv in host_variants):
            env[k] = _rewrite_isolated_paths_in_text(v, host_p, iso_p, logical_workdir=log_p)
    env["GVS5H_PATH_MAP"] = json.dumps({"from": abs_roots, "to": str(iso_p)})
    shim_dir = _ensure_pyshim_dir(abs_roots, str(iso_p))
    # Keep empty components: Python reads them as the cwd (`export PYTHONPATH="$PYTHONPATH:/x"` leaves one).
    cur_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in cur_pp.split(os.pathsep) if p != shim_dir] if cur_pp else []
    env["PYTHONPATH"] = os.pathsep.join([shim_dir] + pp_parts)
    env["GVS5H_PYSHIM_DIR"] = shim_dir
    if isinstance(new_cmd, str):
        new_cmd = _keep_pyshim_in_cmd(new_cmd, shim_dir)
    return new_cmd, env


def _clone_tree_isolated(
    src: Path,
    dst: Path,
    *,
    real_workdir: Path | None = None,
    isolated_root: Path | None = None,
    logical_workdir: Path | None = None,
) -> None:
    """Clone a runtime env dir (venv by pyvenv.cfg or node_modules) privately and rewrite host-pointing symlinks/scripts/.pth."""
    cloned = False
    if sys.platform == "darwin":
        try:
            cp = subprocess.run(["cp", "-cRp", str(src), str(dst)], capture_output=True, timeout=30)
            cloned = cp.returncode == 0
        except Exception:
            cloned = False
    if not cloned:
        try:
            shutil.copytree(str(src), str(dst), symlinks=True, ignore_dangling_symlinks=True, dirs_exist_ok=True)
        except Exception:
            return
    if real_workdir is None or isolated_root is None or not dst.exists():
        return
    host_res = str(real_workdir.resolve())
    host_raw = str(real_workdir)
    log_p = logical_workdir if logical_workdir is not None else Path(os.path.abspath(str(real_workdir)))
    host_log = str(log_p)
    iso_res = isolated_root.resolve()
    is_venv = _is_venv_dir(src) or (dst / "pyvenv.cfg").is_file() or (dst / "conda-meta").is_dir()
    host_roots = tuple(dict.fromkeys(_host_path_spellings(real_workdir, log_p)))
    # Opus B1 + Gemini #3/#4 + Astra #2: Rewrite absolute symlinks pointing into real/logical workdir,
    # editable .pth / __editable__*.py / _editable*.py files, AND venv bin/Scripts text files!
    try:
        for dirpath, dirnames, filenames in os.walk(dst, followlinks=False):
            dp = Path(dirpath)
            for name in list(dirnames) + list(filenames):
                fp = dp / name
                if fp.is_symlink():
                    try:
                        raw_t = os.readlink(str(fp))
                        real_t = os.path.realpath(str(fp))
                    except OSError:
                        continue
                    if os.path.isabs(raw_t):
                        matched_rel: str | None = None
                        for hr in host_roots:
                            if not os.path.isabs(hr):
                                continue
                            if _is_under(real_t, hr):
                                matched_rel = os.path.relpath(real_t, hr)
                                break
                            if _is_under(raw_t, hr):
                                matched_rel = os.path.relpath(raw_t, hr)
                                break
                        if matched_rel is not None:
                            rebased = str(iso_res / matched_rel)
                            try:
                                fp.unlink()
                                os.symlink(rebased, str(fp))
                            except OSError:
                                pass
                elif is_venv and fp.is_file() and (
                    dp.name in ("bin", "Scripts")
                    or name.endswith(".pth")
                    or ((name.startswith("__editable__") or name.startswith("_editable")) and name.endswith(".py"))
                ):
                    try:
                        head = fp.read_bytes()[:4096]
                        if b"\0" in head:
                            continue
                        txt = fp.read_text(encoding="utf-8")
                        if any(hr in txt for hr in host_roots):
                            fp.write_text(
                                _rewrite_isolated_paths_in_text(txt, real_workdir, iso_res, logical_workdir=log_p),
                                encoding="utf-8",
                            )
                    except (OSError, UnicodeDecodeError):
                        pass
    except OSError:
        pass


def _copy_symlink_isolated(src: Path, dst: Path, real_workdir: Path, sandbox_root: Path) -> None:
    """Recreate a symlink safely inside the isolated root so writes can never mutate real_workdir."""
    try:
        raw_target = os.readlink(str(src))
        real_target = os.path.realpath(str(src))
    except OSError:
        return
    if _is_under(real_target, str(real_workdir)):
        if os.path.isabs(raw_target):
            rel = os.path.relpath(real_target, str(real_workdir))
            rebased = str(sandbox_root / rel)
        else:
            rebased = raw_target
        try:
            os.symlink(rebased, str(dst))
        except OSError:
            pass
        return
    # External symlink: copy regular file privately so it is readable without allowing host mutation
    try:
        tp = Path(real_target)
        if tp.is_file():
            shutil.copy2(str(tp), str(dst))
        elif not os.path.isabs(raw_target):
            os.symlink(raw_target, str(dst))
    except OSError:
        pass


class WorkerSandbox:
    """Lightweight copy-on-write sandbox directory over a real workspace (~2 ms setup).

    - Never symlinks `.git` so workers cannot corrupt git state.
    - Materializes target parent directories (real dirs with symlinked children) so both
      `write_file`/`edit_file` AND shell redirection inside `run_command` stay isolated.
    - Existing target `output_files` are copied (not symlinked) so in-place edits stay local.
    """

    def __init__(
        self,
        real_workdir: str,
        *,
        output_files: list[str] | None = None,
        tag: str = "wrk",
    ) -> None:
        self.logical_workdir = Path(os.path.abspath(real_workdir))
        self.real_workdir = Path(os.path.realpath(real_workdir))
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)[:24] or "wrk"
        self.root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"gvs5h_sbx_{safe_tag}_")))
        self.output_files = [_normalize_rel(p) for p in (output_files or []) if p and p.strip()]
        self.touched_files: set[str] = set()
        self._readonly_seed_files: set[str] = set()
        self._materialized_dirs: set[str] = {""}
        self._had_subprocesses: bool = False
        self._init_overlay()

    def _overlay_entry(self, src: Path, dst: Path) -> None:
        if src.name == ".git":
            return
        try:
            os.symlink(str(src), str(dst), target_is_directory=src.is_dir())
            return
        except OSError:
            pass
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            try:
                for sub in sorted(src.iterdir(), key=lambda p: p.name):
                    self._overlay_entry(sub, dst / sub.name)
            except OSError:
                pass
        elif src.is_file():
            try:
                os.link(str(src), str(dst))
            except OSError:
                shutil.copy2(str(src), str(dst))

    def _is_small_workspace_for_copy(self, max_files: int = 500, max_bytes: int = 50 * 1024 * 1024) -> bool:
        """True if real_workdir is small enough to copy cleanly (prevents subprocess symlink writes to source!)."""
        n_files = 0
        total_bytes = 0
        try:
            for dirpath, dirnames, filenames in os.walk(self.real_workdir, followlinks=False):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
                for fn in filenames:
                    n_files += 1
                    if n_files > max_files:
                        return False
                    fp = Path(dirpath) / fn
                    if fp.is_symlink():
                        continue
                    try:
                        total_bytes += fp.stat().st_size
                    except OSError:
                        pass
                    if total_bytes > max_bytes:
                        return False
        except OSError:
            return False
        return True

    def _record_baseline_hash(self, dst: Path) -> None:
        try:
            st = dst.stat()
            rel_p = os.path.relpath(str(dst), str(self.root)).replace(os.sep, "/")
            if st.st_size <= 4 * 1024 * 1024:
                self._baseline_hashes[rel_p] = hashlib.sha256(dst.read_bytes()).hexdigest()
            else:
                self._baseline_hashes[rel_p] = f"stat:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            pass

    def _copy_entry_isolated(self, src: Path, dst: Path) -> None:
        if (src.name in _RUNTIME_ENV_DIRS or _is_venv_dir(src)) and src.is_dir() and not src.is_symlink():
            # Opus N2/B1 + Gemini #3/#4 + Astra #2: Clone venv (by pyvenv.cfg) / node_modules privately and rewrite
            # host-pointing symlinks, editable .pth files, and venv bin scripts!
            _clone_tree_isolated(
                src, dst, real_workdir=self.real_workdir, isolated_root=self.root, logical_workdir=self.logical_workdir
            )
            return
        if src.name in SKIP_DIRS:
            return
        if src.is_symlink():
            _copy_symlink_isolated(src, dst, self.real_workdir, self.root)
            # Gemini #1: If an external symlink was copied as a regular private file, record its baseline hash
            # so untouched external symlinks are NEVER collected as modified files!
            if dst.exists() and not dst.is_symlink() and dst.is_file():
                self._record_baseline_hash(dst)
            return
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            rel_d = os.path.relpath(str(dst), str(self.root)).replace(os.sep, "/")
            if rel_d and rel_d != ".":
                self._materialized_dirs.add(rel_d)
            try:
                for sub in sorted(src.iterdir(), key=lambda p: p.name):
                    self._copy_entry_isolated(sub, dst / sub.name)
            except OSError:
                pass
        elif src.is_file():
            # Astra #2: Copy EVERY workspace file privately (including binary fixtures and >500-file trees!)
            # so subprocess writes inside the sandbox can NEVER mutate host files.
            # On macOS APFS, try instant zero-block clonefile (`cp -c`) for large binary blobs before copy2.
            try:
                sz = src.stat().st_size
            except OSError:
                sz = 0
            copied = False
            if sys.platform == "darwin" and sz >= 1024 * 1024:
                try:
                    cp = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True, timeout=10)
                    copied = cp.returncode == 0
                except Exception:
                    copied = False
            if not copied:
                try:
                    shutil.copy2(str(src), str(dst))
                    copied = True
                except OSError:
                    copied = False
            if copied:
                rel_p = os.path.relpath(str(dst), str(self.root)).replace(os.sep, "/")
                if sz <= 4 * 1024 * 1024:
                    try:
                        self._baseline_hashes[rel_p] = hashlib.sha256(dst.read_bytes()).hexdigest()
                    except OSError:
                        pass
                else:
                    try:
                        st = dst.stat()
                        self._baseline_hashes[rel_p] = f"stat:{st.st_size}:{st.st_mtime_ns}"
                    except OSError:
                        pass

    def _init_overlay(self) -> None:
        self._baseline_hashes: dict[str, str] = {}
        # Always use private isolated copies so subprocesses can NEVER mutate real_workdir at any workspace size!
        self._copied_isolated = True
        try:
            entries = sorted(self.real_workdir.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []

        for child in entries:
            if child.name == ".git":
                continue
            self._copy_entry_isolated(child, self.root / child.name)

        # Pre-materialize directories for expected output_files + common writable top-level dirs
        for rel in self.output_files:
            parent = os.path.dirname(rel)
            if parent:
                self._materialize_dir(parent)
            dst = self.root / rel
            if dst.is_symlink():
                src = Path(os.path.realpath(str(dst)))
                dst.unlink()
                if src.is_file():
                    shutil.copy2(str(src), str(dst))
            elif dst.is_file():
                real_src = self.real_workdir / rel
                try:
                    if real_src.exists() and os.path.samefile(str(dst), str(real_src)):
                        dst.unlink()
                        shutil.copy2(str(real_src), str(dst))
                except OSError:
                    pass

        for top in _WRITABLE_TOP_DIRS:
            cand = self.root / top
            if cand.is_symlink() and cand.is_dir():
                self._materialize_dir(top)

    def _materialize_dir(self, rel_dir: str) -> Path:
        norm = _normalize_rel(rel_dir).strip("/")
        if not norm or norm == ".":
            return self.root
        parts = [p for p in Path(norm).parts if p not in ("", ".")]
        if any(p == ".." or p == ".git" for p in parts):
            raise ValueError(f"Unsafe directory path: {rel_dir}")

        cur = self.root
        rel_acc = ""
        for part in parts:
            rel_acc = f"{rel_acc}/{part}" if rel_acc else part
            cur = cur / part
            if cur.is_symlink():
                real_target = Path(os.path.realpath(str(cur)))
                cur.unlink()
                cur.mkdir(parents=True, exist_ok=True)
                self._materialized_dirs.add(rel_acc)
                if real_target.is_dir():
                    try:
                        for sub in sorted(real_target.iterdir(), key=lambda p: p.name):
                            if sub.name == ".git":
                                continue
                            os.symlink(str(sub), str(cur / sub.name))
                    except OSError:
                        pass
            elif not cur.exists():
                cur.mkdir(parents=True, exist_ok=True)
                self._materialized_dirs.add(rel_acc)
            else:
                self._materialized_dirs.add(rel_acc)
        return cur

    def resolve_read(self, raw_path: str) -> tuple[Path, str]:
        ok_tmp, tmp_p = _is_explicit_tmp(raw_path)
        if ok_tmp and tmp_p is not None:
            return tmp_p, str(tmp_p)
        rel = _normalize_rel(raw_path)
        cand = Path(os.path.expanduser(rel))
        if not cand.is_absolute():
            cand = self.root / cand
        # Check logical path stays inside sandbox (symlinks inside sandbox point to real_workdir)
        abs_logical = Path(os.path.abspath(str(cand)))
        if not _is_under(str(abs_logical), str(self.root)):
            # Also allow absolute path inside real_workdir by rebasing into sandbox
            real_cand = os.path.realpath(str(cand))
            if _is_under(real_cand, str(self.real_workdir)):
                rel_from_real = os.path.relpath(real_cand, str(self.real_workdir)).replace(os.sep, "/")
                abs_logical = self.root / rel_from_real
            else:
                raise ValueError(f"Path escapes sandbox: {raw_path}")
        rel_out = os.path.relpath(str(abs_logical), str(self.root)).replace(os.sep, "/")
        return abs_logical, rel_out

    def prepare_write(self, raw_path: str) -> tuple[Path, str | None]:
        """Prepare a writable local path (COW-materializing parents and unlinking symlinks).

        Returns (path, rel_in_sandbox_or_None_if_tmp).
        """
        ok_tmp, tmp_p = _is_explicit_tmp(raw_path)
        if ok_tmp and tmp_p is not None:
            tmp_p.parent.mkdir(parents=True, exist_ok=True)
            return tmp_p, None

        raw = (raw_path or "").strip()
        cand = Path(os.path.expanduser(raw))
        if cand.is_absolute():
            real_c = os.path.realpath(str(cand))
            if _is_under(real_c, str(self.root)):
                rel = os.path.relpath(real_c, str(self.root)).replace(os.sep, "/")
            elif _is_under(real_c, str(self.real_workdir)):
                rel = os.path.relpath(real_c, str(self.real_workdir)).replace(os.sep, "/")
            else:
                raise ValueError(f"Write path escapes workspace: {raw_path}")
        else:
            rel = _normalize_rel(raw)

        parts = Path(rel).parts
        if not rel or rel.startswith("/") or ".." in parts or ".git" in parts:
            raise ValueError(f"Unsafe write path: {raw_path}")

        parent = os.path.dirname(rel)
        if parent:
            self._materialize_dir(parent)
        dst = self.root / rel
        if dst.is_symlink():
            dst.unlink()
        elif dst.is_file():
            real_src = self.real_workdir / rel
            try:
                if real_src.exists() and os.path.samefile(str(dst), str(real_src)):
                    dst.unlink()
            except OSError:
                pass
        self.touched_files.add(rel)
        return dst, rel

    def write_file(self, raw_path: str, content: str) -> dict[str, Any]:
        dst, rel = self.prepare_write(raw_path)
        dst.write_text(content, encoding="utf-8")
        return {
            "path": rel or str(dst),
            "bytes": len(content.encode("utf-8")),
            "lines": len(content.splitlines()),
        }

    def edit_file(self, raw_path: str, target: str, replacement: str) -> dict[str, Any]:
        if not target:
            return {"error": "target must be a non-empty string"}
        read_p, _ = self.resolve_read(raw_path)
        if not read_p.exists() or not read_p.is_file():
            return {"error": f"File not found: {raw_path}"}
        old_text = read_p.read_text(encoding="utf-8", errors="replace")
        count = old_text.count(target)
        if count == 0:
            return {"error": f"target text not found in {raw_path}"}
        new_text = old_text.replace(target, replacement)
        dst, rel = self.prepare_write(raw_path)
        dst.write_text(new_text, encoding="utf-8")
        return {
            "path": rel or str(dst),
            "replacements": count,
            "lines": len(new_text.splitlines()),
        }

    def seed_readonly_file(self, raw_path: str, content: str) -> str:
        """Write an auxiliary read-only reference file (e.g. `_peer_audit/...`) inside the sandbox
        without including it in `collect_modified_files()`."""
        rel = _normalize_rel(raw_path)
        parts = Path(rel).parts
        if not rel or rel.startswith("/") or ".." in parts or ".git" in parts:
            raise ValueError(f"Unsafe seed path: {raw_path}")
        parent = os.path.dirname(rel)
        if parent:
            self._materialize_dir(parent)
        dst = self.root / rel
        if dst.is_symlink():
            dst.unlink()
        dst.write_text(content, encoding="utf-8")
        self._readonly_seed_files.add(rel)
        return rel

    def collect_modified_files(self) -> dict[str, str]:
        """Return {rel_path: text_content} for files created or modified in this sandbox."""
        out: dict[str, str] = {}
        if self.output_files:
            for rel in self.output_files:
                p = self.root / rel
                if p.exists() and p.is_file() and not p.is_symlink():
                    try:
                        out[rel] = p.read_text(encoding="utf-8")
                    except UnicodeDecodeError:
                        pass
            return out

        # No explicit output_files: collect touched files + new text files in materialized dirs
        candidates: set[str] = set(self.touched_files) - self._readonly_seed_files
        for mdir in list(self._materialized_dirs):
            base = self.root / mdir if mdir else self.root
            if not base.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                dirnames[:] = [
                    d for d in dirnames
                    if d not in SKIP_DIRS and not (Path(dirpath) / d).is_symlink() and not _is_venv_dir(Path(dirpath) / d)
                ]
                for fn in filenames:
                    fp = Path(dirpath) / fn
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    rel = os.path.relpath(str(fp), str(self.root)).replace(os.sep, "/")
                    if ".git" in Path(rel).parts or rel in self._readonly_seed_files:
                        continue
                    # Skip unmodified files that were copied verbatim from real_workdir
                    base_h = getattr(self, "_baseline_hashes", {}).get(rel)
                    if base_h is not None and rel not in self.touched_files:
                        try:
                            if base_h.startswith("stat:"):
                                st = fp.stat()
                                if f"stat:{st.st_size}:{st.st_mtime_ns}" == base_h:
                                    continue
                            elif hashlib.sha256(fp.read_bytes()).hexdigest() == base_h:
                                continue
                        except OSError:
                            pass
                    real_src = self.real_workdir / rel
                    try:
                        if real_src.exists() and os.path.samefile(str(fp), str(real_src)):
                            continue
                    except OSError:
                        pass
                    if not _looks_binary(fp):
                        candidates.add(rel)

        for rel in sorted(candidates):
            p = self.root / rel
            if p.exists() and p.is_file() and not p.is_symlink() and not _looks_binary(p):
                try:
                    out[rel] = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
        return out

    def cleanup(self) -> None:
        root_str = str(self.root)
        if self._had_subprocesses:
            try:
                cleanup_sandbox_processes(root_str)
            except Exception:
                pass
        try:
            shutil.rmtree(self.root, ignore_errors=True)
        except Exception:
            pass
        try:
            record_retired_sandbox(root_str)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Worker tool specifications & handlers
# ---------------------------------------------------------------------------

WORKER_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace (skipping .git, node_modules, .venv, __pycache__).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative subdirectory (default '.')."},
                    "glob": {"type": "string", "description": "Optional glob pattern (e.g. '*.py', 'tools/*')."},
                    "max_entries": {"type": "integer", "description": "Max paths to return (default 150, max 400)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search workspace text files with a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "subdir": {"type": "string", "description": "Optional relative subdirectory."},
                    "glob": {"type": "string", "description": "Optional filename glob filter."},
                    "max_matches": {"type": "integer", "description": "Max matching lines (default 60)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file (workspace path or /tmp scratch path) with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative workspace path or /tmp/... path."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default start+249)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in your isolated workspace sandbox (or /tmp).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative target path (e.g. 'tools/device_read.c') or /tmp/..."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file inside your isolated workspace sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative target file path."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside your isolated sandbox (compile, run Python/C tests, run verify_cmd, probe tools).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60, max 240)."},
                },
                "required": ["command"],
            },
        },
    },
]

PYTHON_WORKER_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a Python 3 script inside your isolated workspace sandbox. "
                "A pre-imported `ws` helper is already in scope (no import needed): "
                "ws.files(subdir='.', glob='', max_entries=200), "
                "ws.grep(pattern, subdir='.', glob='', max_matches=60), "
                "ws.read(path, start=1, end=None), "
                "ws.read_bytes(path), "
                "ws.write(path, content), "
                "ws.edit(path, old, new), "
                "ws.sh(cmd, timeout=60). "
                "Use `write_file` / `edit_file` directly for creating or patching large source files "
                "(do NOT split large files into triple-quoted string chunks inside `run_python`). "
                "Use `run_python` to batch reads, searches, computation, and test/verification runs "
                "and print only concise findings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python 3 script to execute (`ws` is pre-imported)."},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60, max 240)."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file directly in your isolated workspace sandbox (preferred over triple-quoted strings in `run_python` for writing full source files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative target path (e.g. 'module.py' or 'src/foo.py') or /tmp/..."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file inside your isolated workspace sandbox (preferred for targeted patches).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative target file path."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
]

READONLY_PYTHON_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a read-only Python 3 inspection script inside an isolated workspace view. "
                "A pre-imported `ws` helper is already in scope (no import needed): "
                "ws.files(subdir='.', glob='', max_entries=200), "
                "ws.grep(pattern, subdir='.', glob='', max_matches=60), "
                "ws.read(path, start=1, end=None), "
                "ws.read_bytes(path), "
                "ws.sh(cmd, timeout=60). "
                "Do NOT modify repository files. Batch file listing, searching, slicing, and parsing into 1-2 scripts "
                "and print only concise evidence (file paths, line numbers, exact values)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Read-only Python 3 script to execute (`ws` is pre-imported)."},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60, max 120)."},
                },
                "required": ["code"],
            },
        },
    },
]

BOARD_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "post_message",
            "description": (
                "Post a short plain message to the shared team board so teammates can see your plan, "
                "findings, counterexamples, challenges, or verified result. Address teammates as @agent-1, @agent-2, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Concise message (under 4000 chars). Post new facts, not full code dumps."},
                    "kind": {
                        "type": "string",
                        "enum": ["plan", "finding", "check", "challenge", "result", "note"],
                        "description": "Message category (default 'note').",
                    },
                    "reply_to": {"type": "string", "description": "Optional message id (e.g. 'm1') you are replying to."},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_messages",
            "description": (
                "Read unread messages from teammates on the shared board (or pass since=0 to read from the beginning)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "since": {
                        "type": "integer",
                        "description": "Optional sequence number to read after. Omit to read unread messages since your last read.",
                    },
                    "limit": {"type": "integer", "description": "Max messages to return (default 30)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_for_message",
            "description": (
                "Wait briefly for a teammate to post a new message on the board (returns immediately if unread teammate messages exist)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timeout_s": {"type": "number", "description": "Seconds to wait (0.5 to 20, default 6)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "share_file",
            "description": (
                "Publish a file from your sandbox (such as an adversarial edge-case test script, reproducer, or candidate "
                "implementation) onto the shared read-only team shelf and announce it on the board so teammates can read or run it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in your sandbox (e.g. 'edge_tests.py' or 'expr_engine.py')."},
                    "note": {"type": "string", "description": "Short 1-sentence description of what this file tests or solves."},
                    "content": {"type": "string", "description": "Optional inline file content if not yet written to your sandbox."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_shared_files",
            "description": "List all files published to the shared team shelf by teammates or from prior rounds.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_shared_file",
            "description": (
                "Read a teammate's shared file (by ref like 'agent-3/edge_tests.py' or 'round_1/agent-2/foo.py'). "
                "Optionally pass save_as (e.g. '_peer_tests.py') to copy it straight into your sandbox so you can run it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Shared file reference from list_shared_files() or a board message."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line."},
                    "save_as": {"type": "string", "description": "Optional relative path in your sandbox to save a copy for running/testing."},
                },
                "required": ["ref"],
            },
        },
    },
]

_BOARD_TOOL_NAMES = {
    "post_message",
    "read_messages",
    "wait_for_message",
    "share_file",
    "list_shared_files",
    "read_shared_file",
}


# ws.sh() rewrites commands with the very same functions as run_command and verify.
_PY_WS_PRELUDE = "import os, re\n\n" + "\n\n".join(
    inspect.getsource(f) for f in (_sub_host_paths_in_cmd, _is_shell_data, _keep_pyshim_in_cmd)
) + r'''
import fnmatch as _fnmatch
import json as _json
import os as _os
import re as _re
import subprocess as _subprocess
import sys as _sys
import types as _types
from pathlib import Path as _Path

_SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "dist", "build",
}
_SBX_ROOT = _Path(_os.path.realpath(_os.environ["GVS5H_SBX_ROOT"]))
_REAL_WORKDIR = _Path(_os.path.realpath(_os.environ["GVS5H_REAL_WORKDIR"]))
_STATE_FILE = _os.environ["GVS5H_PY_STATE_FILE"]
_TOUCHED: set[str] = set()
_MDIRS: set[str] = set()


def _is_under(path_real: str, root_real: str) -> bool:
    try:
        return _os.path.commonpath([root_real, path_real]) == root_real
    except ValueError:
        return False


def _is_explicit_tmp(raw_path: str):
    raw = (raw_path or "").strip()
    cand = _Path(_os.path.expanduser(raw))
    if not cand.is_absolute() or ".." in cand.parts:
        return False, None
    resolved = _os.path.realpath(str(cand))
    for tmp_root in (_os.path.realpath("/tmp"), "/tmp", "/private/tmp"):
        if _is_under(resolved, tmp_root):
            return True, _Path(resolved)
    return False, None


def _norm_rel(path_str: str) -> str:
    p = (path_str or "").strip().strip("`").strip("\"'").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _materialize_dir(rel_dir: str) -> _Path:
    norm = _norm_rel(rel_dir).strip("/")
    if not norm or norm == ".":
        return _SBX_ROOT
    parts = [p for p in _Path(norm).parts if p not in ("", ".")]
    if any(p == ".." or p == ".git" for p in parts):
        raise ValueError(f"Unsafe directory path: {rel_dir}")
    cur = _SBX_ROOT
    rel_acc = ""
    for part in parts:
        rel_acc = f"{rel_acc}/{part}" if rel_acc else part
        cur = cur / part
        if cur.is_symlink():
            real_target = _Path(_os.path.realpath(str(cur)))
            cur.unlink()
            cur.mkdir(parents=True, exist_ok=True)
            _MDIRS.add(rel_acc)
            if real_target.is_dir():
                try:
                    for sub in sorted(real_target.iterdir(), key=lambda p: p.name):
                        if sub.name == ".git":
                            continue
                        _os.symlink(str(sub), str(cur / sub.name))
                except OSError:
                    pass
        elif not cur.exists():
            cur.mkdir(parents=True, exist_ok=True)
            _MDIRS.add(rel_acc)
        else:
            _MDIRS.add(rel_acc)
    return cur


def _resolve_read(raw_path: str):
    ok_tmp, tmp_p = _is_explicit_tmp(raw_path)
    if ok_tmp and tmp_p is not None:
        return tmp_p, str(tmp_p)
    rel = _norm_rel(raw_path)
    cand = _Path(_os.path.expanduser(rel))
    if not cand.is_absolute():
        cand = _SBX_ROOT / cand
    abs_logical = _Path(_os.path.abspath(str(cand)))
    if not _is_under(str(abs_logical), str(_SBX_ROOT)):
        real_cand = _os.path.realpath(str(cand))
        if _is_under(real_cand, str(_REAL_WORKDIR)):
            rel_from_real = _os.path.relpath(real_cand, str(_REAL_WORKDIR)).replace(_os.sep, "/")
            abs_logical = _SBX_ROOT / rel_from_real
        else:
            raise ValueError(f"Path escapes sandbox: {raw_path}")
    rel_out = _os.path.relpath(str(abs_logical), str(_SBX_ROOT)).replace(_os.sep, "/")
    return abs_logical, rel_out


def _prepare_write(raw_path: str):
    ok_tmp, tmp_p = _is_explicit_tmp(raw_path)
    if ok_tmp and tmp_p is not None:
        tmp_p.parent.mkdir(parents=True, exist_ok=True)
        return tmp_p, None
    raw = (raw_path or "").strip()
    cand = _Path(_os.path.expanduser(raw))
    if cand.is_absolute():
        real_c = _os.path.realpath(str(cand))
        if _is_under(real_c, str(_SBX_ROOT)):
            rel = _os.path.relpath(real_c, str(_SBX_ROOT)).replace(_os.sep, "/")
        elif _is_under(real_c, str(_REAL_WORKDIR)):
            rel = _os.path.relpath(real_c, str(_REAL_WORKDIR)).replace(_os.sep, "/")
        else:
            raise ValueError(f"Write path escapes workspace: {raw_path}")
    else:
        rel = _norm_rel(raw)
    parts = _Path(rel).parts
    if not rel or rel.startswith("/") or ".." in parts or ".git" in parts:
        raise ValueError(f"Unsafe write path: {raw_path}")
    parent = _os.path.dirname(rel)
    if parent:
        _materialize_dir(parent)
    dst = _SBX_ROOT / rel
    if dst.is_symlink():
        dst.unlink()
    elif dst.is_file():
        real_src = _REAL_WORKDIR / rel
        try:
            if real_src.exists() and _os.path.samefile(str(dst), str(real_src)):
                dst.unlink()
        except OSError:
            pass
    _TOUCHED.add(rel)
    return dst, rel


class _WS:
    def files(self, subdir: str = ".", glob: str = "", max_entries: int = 200) -> list[str]:
        base, _ = _resolve_read(subdir)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Directory not found: {subdir}")
        out: list[str] = []
        cap = max(1, min(1000, int(max_entries or 200)))
        for dirpath, dirnames, filenames in _os.walk(base, followlinks=True):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _SKIP_DIRS
                and not (_Path(dirpath) / d / "pyvenv.cfg").is_file()
                and not (_Path(dirpath) / d / "conda-meta").is_dir()
            )
            for fn in sorted(filenames):
                full = _os.path.join(dirpath, fn)
                rel = _os.path.relpath(full, str(_SBX_ROOT)).replace(_os.sep, "/")
                if glob and not (_fnmatch.fnmatch(rel, glob) or _fnmatch.fnmatch(fn, glob)):
                    continue
                out.append(rel)
                if len(out) >= cap:
                    return out
        return out

    def grep(self, pattern: str, subdir: str = ".", glob: str = "", max_matches: int = 60) -> list[str]:
        base, _ = _resolve_read(subdir)
        if not base.exists():
            raise FileNotFoundError(f"Path not found: {subdir}")
        rx = _re.compile(pattern)
        cap = max(1, min(500, int(max_matches or 60)))
        matches: list[str] = []
        for dirpath, dirnames, filenames in _os.walk(base, followlinks=True):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _SKIP_DIRS
                and not (_Path(dirpath) / d / "pyvenv.cfg").is_file()
                and not (_Path(dirpath) / d / "conda-meta").is_dir()
            )
            for fn in sorted(filenames):
                if glob and not _fnmatch.fnmatch(fn, glob):
                    continue
                fp = _Path(dirpath) / fn
                try:
                    if fp.stat().st_size > 2_000_000:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = _os.path.relpath(str(fp), str(_SBX_ROOT)).replace(_os.sep, "/")
                for idx, line in enumerate(text.splitlines(), start=1):
                    if rx.search(line):
                        matches.append(f"{rel}:{idx}: {line}")
                        if len(matches) >= cap:
                            return matches
        return matches

    def read(self, path: str, start: int = 1, end: int | None = None) -> str:
        target, _ = _resolve_read(path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        if start == 1 and end is None:
            return text
        lines = text.splitlines()
        s = max(1, int(start or 1))
        e = len(lines) if end is None else max(s, int(end))
        return "\n".join(lines[s - 1 : e])

    def read_bytes(self, path: str) -> bytes:
        target, _ = _resolve_read(path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return target.read_bytes()

    def write(self, path: str, content: str) -> dict:
        if _os.environ.get("GVS5H_PY_READONLY") == "1":
            raise PermissionError("Read-only inspection sandbox: ws.write() is disabled")
        dst, rel = _prepare_write(path)
        dst.write_text(content, encoding="utf-8")
        return {"path": rel or str(dst), "bytes": len(content.encode("utf-8")), "lines": len(content.splitlines())}

    def edit(self, path: str, old: str, new: str) -> dict:
        if _os.environ.get("GVS5H_PY_READONLY") == "1":
            raise PermissionError("Read-only inspection sandbox: ws.edit() is disabled")
        if not old:
            raise ValueError("old must be non-empty")
        src, _ = _resolve_read(path)
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        text = src.read_text(encoding="utf-8", errors="replace")
        count = text.count(old)
        if count == 0:
            raise ValueError(f"target text not found in {path}")
        updated = text.replace(old, new)
        dst, rel = _prepare_write(path)
        dst.write_text(updated, encoding="utf-8")
        return {"path": rel or str(dst), "replacements": count, "lines": len(updated.splitlines())}

    def sh(self, cmd: str, timeout: int = 60) -> dict:
        import re as _re_sh
        import signal as _signal
        import threading as _threading
        import time as _time

        iso_s = str(_SBX_ROOT.resolve())
        log_wd = _os.environ.get("GVS5H_LOGICAL_WORKDIR", "")
        host_set = {p.rstrip(_os.sep) for p in (str(_REAL_WORKDIR.resolve()), str(_REAL_WORKDIR), log_wd) if p and p != iso_s}
        try:
            for ep in _json.loads(_os.environ.get("GVS5H_EXTRA_HOST_WORKDIRS") or "[]"):
                if isinstance(ep, str) and ep and ep.rstrip(_os.sep) != iso_s:
                    host_set.add(ep.rstrip(_os.sep))
        except Exception:
            pass
        home = _os.environ.get("HOME", "")
        for h in {home.rstrip(_os.sep), _os.path.realpath(home)} if home else ():
            for p in list(host_set):
                if p.startswith(h + _os.sep):
                    tail = p[len(h):]
                    host_set.update(pre + tail for pre in ("~", "$HOME", "${HOME}", '"$HOME"', '"${HOME}"'))
        host_cands = sorted(host_set, key=len, reverse=True)
        eff_cmd = _sub_host_paths_in_cmd(str(cmd or ""), host_cands, iso_s)
        sh_env = dict(_os.environ)
        _skip_env = ("GVS5H_REAL_WORKDIR", "GVS5H_LOGICAL_WORKDIR", "GVS5H_SBX_ROOT", "GVS5H_EXTRA_HOST_WORKDIRS", "GVS5H_PATH_MAP", "GVS5H_PYSHIM_DIR")
        for hp in host_cands:
            pat = _re_sh.compile(r"(?<![\w./-])((?:-[A-Za-z][\w-]*|file://)?)" + _re_sh.escape(hp) + r"(?![\w.-])")
            for ek, ev in list(sh_env.items()):
                if ek not in _skip_env and hp in ev:
                    sh_env[ek] = pat.sub(lambda m: m.group(1) + iso_s, ev)

        shim = _os.environ.get("GVS5H_PYSHIM_DIR", "")
        if shim:
            # Gemini NB: Always ensure shim stays at front of sh_env["PYTHONPATH"] even if script mutated os.environ!
            cur_pp = sh_env.get("PYTHONPATH", "")
            pp_parts = [p for p in cur_pp.split(_os.pathsep) if p != shim] if cur_pp else []
            sh_env["PYTHONPATH"] = _os.pathsep.join([shim] + pp_parts)
            eff_cmd = _keep_pyshim_in_cmd(eff_cmd, shim)

        eff_timeout = max(1, min(240, int(timeout or 60)))
        proc = _subprocess.Popen(
            eff_cmd,
            cwd=str(_SBX_ROOT),
            shell=True,
            env=sh_env,
            stdin=_subprocess.DEVNULL,
            stdout=_subprocess.PIPE,
            stderr=_subprocess.PIPE,
            text=True,
            errors="replace",
        )
        out_chunks: list[str] = []
        err_chunks: list[str] = []

        def _drain(pipe, dst):
            try:
                total = 0
                while True:
                    c = pipe.read(65536)
                    if not c:
                        break
                    if total < 262144:
                        dst.append(c[: 262144 - total])
                        total += len(c)
            except Exception:
                pass
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass

        def _kill_descendants(root_pid: int, grace: float = 0.2):
            if _os.name == "nt":
                try:
                    _subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(root_pid)],
                        stdout=_subprocess.DEVNULL,
                        stderr=_subprocess.DEVNULL,
                        timeout=5,
                    )
                except Exception:
                    pass
                return
            try:
                ps_out = _subprocess.check_output(
                    ["ps", "-eo", "pid=,ppid="], text=True, stderr=_subprocess.DEVNULL, timeout=3
                )
            except Exception:
                ps_out = ""
            children: dict[int, list[int]] = {}
            for ln in ps_out.splitlines():
                parts = ln.split()
                if len(parts) == 2:
                    try:
                        p_id, pp_id = int(parts[0]), int(parts[1])
                        children.setdefault(pp_id, []).append(p_id)
                    except ValueError:
                        pass
            targets: set[int] = set()
            stack = [root_pid]
            while stack:
                cur = stack.pop()
                if cur in targets or cur <= 1 or cur == _os.getpid():
                    continue
                targets.add(cur)
                stack.extend(children.get(cur, ()))
            if grace > 0:
                for p_id in targets:
                    try:
                        _os.kill(p_id, _signal.SIGTERM)
                    except OSError:
                        pass
                _time.sleep(grace)
            for p_id in targets:
                try:
                    _os.kill(p_id, _signal.SIGKILL)
                except OSError:
                    pass

        t_o = _threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
        t_e = _threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
        t_o.start()
        t_e.start()
        timed_out = False
        try:
            proc.wait(timeout=eff_timeout)
        except _subprocess.TimeoutExpired:
            timed_out = True
            _kill_descendants(proc.pid, grace=0.2)
        finally:
            _kill_descendants(proc.pid, grace=0.0)
            try:
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            t_o.join(timeout=1.5)
            t_e.join(timeout=1.5)
        out_s = "".join(out_chunks)
        err_s = "".join(err_chunks)
        combined = out_s + (("\n" if out_s and err_s and not out_s.endswith("\n") else "") + err_s)
        if timed_out:
            prefix = f"COMMAND TIMED OUT after {eff_timeout}s"
            combined = f"{prefix}\n{combined}" if combined.strip() else prefix
        return {
            "returncode": -1 if timed_out else (proc.returncode if proc.returncode is not None else -1),
            "timed_out": timed_out,
            "output": combined.strip(),
        }


ws = _WS()
_ws_mod = _types.ModuleType("ws")
for _attr in ("files", "grep", "read", "read_bytes", "write", "edit", "sh"):
    setattr(_ws_mod, _attr, getattr(ws, _attr))
_sys.modules["ws"] = _ws_mod

_script_path = _os.environ["GVS5H_PY_SCRIPT_FILE"]
_code = _Path(_script_path).read_text(encoding="utf-8")
_exit_code = 0
try:
    exec(compile(_code, "<run_python>", "exec"), {"__name__": "__main__", "ws": ws})
except SystemExit as _se:
    _exit_code = _se.code if isinstance(_se.code, int) else (0 if _se.code is None else 1)
except BaseException:
    import traceback as _tb
    _tb.print_exc()
    _exit_code = 1
finally:
    try:
        _Path(_STATE_FILE).write_text(
            _json.dumps({"touched": sorted(_TOUCHED), "materialized_dirs": sorted(_MDIRS)}),
            encoding="utf-8",
        )
    except Exception:
        pass
_sys.exit(_exit_code)
'''


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        m = re.search(r"```[A-Za-z0-9_-]*\s*\n?(.*?)```", text, re.DOTALL)
        if m:
            text = m.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass
    repaired = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass
    start = repaired.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(repaired[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {"_parse_error": "Malformed JSON arguments", "_raw": text[:400]}


def _extract_xml_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]]:
    if "<tool_call>" not in (content or ""):
        return content, []
    found: list[dict[str, Any]] = []
    pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

    def _sub(match: re.Match[str]) -> str:
        obj = _parse_tool_args(match.group(1))
        name = obj.get("name")
        if isinstance(name, str) and name.strip():
            args = obj.get("arguments", obj.get("args", {}))
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            found.append(
                {
                    "id": f"wcall_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": name.strip(), "arguments": args},
                }
            )
            return ""
        return match.group(0)

    cleaned = pat.sub(_sub, content).strip()
    return cleaned, found


def _sbx_list_files(sbx: WorkerSandbox, args: dict[str, Any]) -> dict[str, Any]:
    subdir = str(args.get("subdir") or ".").strip() or "."
    glob_pat = str(args.get("glob") or "").strip()
    max_entries = max(1, min(400, int(args.get("max_entries") or 150)))
    base, _ = sbx.resolve_read(subdir)
    if not base.exists() or not base.is_dir():
        return {"error": f"Directory not found: {subdir}"}
    items: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(base, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not _is_venv_dir(Path(dirpath) / d))
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, str(sbx.root)).replace(os.sep, "/")
            if glob_pat and not (fnmatch.fnmatch(rel, glob_pat) or fnmatch.fnmatch(fn, glob_pat)):
                continue
            items.append(rel)
            if len(items) >= max_entries:
                truncated = True
                break
        if truncated:
            break
    return {"files": items, "count": len(items), "truncated": truncated}


def _sbx_search_text(sbx: WorkerSandbox, args: dict[str, Any]) -> dict[str, Any]:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return {"error": "pattern is required"}
    subdir = str(args.get("subdir") or ".").strip() or "."
    glob_pat = str(args.get("glob") or "").strip()
    max_matches = max(1, min(150, int(args.get("max_matches") or 60)))
    base, _ = sbx.resolve_read(subdir)
    if not base.exists():
        return {"error": f"Path not found: {subdir}"}
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return {"error": f"Invalid regex: {e}"}

    matches: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(base, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not _is_venv_dir(Path(dirpath) / d))
        for fn in sorted(filenames):
            if glob_pat and not fnmatch.fnmatch(fn, glob_pat):
                continue
            fp = Path(dirpath) / fn
            try:
                if fp.stat().st_size > 1_500_000:
                    continue
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = os.path.relpath(str(fp), str(sbx.root)).replace(os.sep, "/")
            for idx, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    matches.append(f"{rel}:{idx}: {line[:220]}")
                    if len(matches) >= max_matches:
                        truncated = True
                        break
            if truncated:
                break
        if truncated:
            break
    return {"matches": matches, "count": len(matches), "truncated": truncated}


def _sbx_read_file(sbx: WorkerSandbox, args: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return {"error": "path is required"}
    target, rel = sbx.resolve_read(raw_path)
    if not target.exists() or not target.is_file():
        return {"error": f"File not found: {raw_path}"}
    start_line = max(1, int(args.get("start_line") or 1))
    end_line = max(start_line, int(args.get("end_line") or (start_line + 249)))
    if end_line - start_line > 500:
        end_line = start_line + 500
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    slice_lines = lines[start_line - 1 : end_line]
    body = "\n".join(f"{i}: {ln}" for i, ln in enumerate(slice_lines, start=start_line))
    if len(body) > 14000:
        body = body[:14000] + "\n...[truncated]"
    return {
        "path": rel,
        "total_lines": len(lines),
        "start_line": start_line,
        "end_line": min(end_line, len(lines)),
        "content": body,
    }


_RECURSIVE_GVS5H_CMD_RE = re.compile(
    r"(?:^|[;&|(\s`'\"/])(?:gvs5h-(?:solve|batch|acp)|gvs5h_local\.(?:cli|acp_bridge))\b",
    re.IGNORECASE,
)


def _sbx_run_command(
    sbx: WorkerSandbox,
    args: dict[str, Any],
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return {"error": "command is required"}
    if _RECURSIVE_GVS5H_CMD_RE.search(cmd):
        return {
            "error": (
                "Refusing recursive gvs5h-solve/gvs5h-batch/gvs5h-acp inside a worker sandbox. "
                "You ARE the solver worker — edit files directly with write_file/edit_file and run verify_cmd."
            )
        }
    timeout_s = max(5, min(240, int(args.get("timeout_s") or 60)))
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GVS5H_IN_WORKER_SANDBOX"] = "1"
    cmd, env = _rewrite_isolated_env_and_cmd(
        cmd, host_workdir=sbx.real_workdir, isolated_root=sbx.root, env=env, logical_workdir=sbx.logical_workdir
    )
    sbx._had_subprocesses = True
    res = run_guarded_command(
        cmd,
        cwd=str(sbx.root),
        shell=True,
        env=env,
        timeout_s=timeout_s,
        cancel_event=cancel_event,
        sandbox_root=str(sbx.root),
    )
    out = res["stdout"]
    err = res["stderr"]
    combined = (out or "") + (("\n" if out and err and not out.endswith("\n") else "") + (err or ""))
    if res["oom_killed"]:
        oom_msg = (
            f"COMMAND KILLED: memory footprint {res['peak_mem_mb']:.0f} MB "
            f"exceeded limit {res['memory_limit_mb']} MB"
        )
        combined = f"{oom_msg}\n{combined}" if combined.strip() else oom_msg
    if len(combined) > 8000:
        combined = combined[:3000] + "\n...[truncated]...\n" + combined[-4500:]
    return {
        "command": cmd,
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "cancelled": res["cancelled"],
        "oom_killed": res["oom_killed"],
        "elapsed_s": round(res["elapsed_s"], 2),
        "output": combined.strip(),
    }


def _sbx_run_python(
    sbx: WorkerSandbox,
    args: dict[str, Any],
    *,
    cancel_event: threading.Event | None = None,
    readonly: bool = False,
) -> dict[str, Any]:
    code = str(args.get("code") or "")
    if not code.strip():
        return {"error": "code is required"}
    timeout_s = max(5, min(240, int(args.get("timeout_s") or 60)))

    # Write script and state file outside sbx.root so they never pollute collect_modified_files()
    tmp_dir = Path(tempfile.mkdtemp(prefix="gvs5h_pyrun_"))
    script_file = tmp_dir / "script.py"
    runner_file = tmp_dir / "runner.py"
    state_file = tmp_dir / "state.json"
    script_file.write_text(code, encoding="utf-8")
    runner_file.write_text(_PY_WS_PRELUDE, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GVS5H_IN_WORKER_SANDBOX"] = "1"
    env["GVS5H_SBX_ROOT"] = str(sbx.root)
    env["GVS5H_REAL_WORKDIR"] = str(sbx.real_workdir)
    env["GVS5H_LOGICAL_WORKDIR"] = str(sbx.logical_workdir)
    env["GVS5H_EXTRA_HOST_WORKDIRS"] = json.dumps(_host_path_spellings(sbx.real_workdir, sbx.logical_workdir))
    env["GVS5H_PY_SCRIPT_FILE"] = str(script_file)
    env["GVS5H_PY_STATE_FILE"] = str(state_file)
    _, env = _rewrite_isolated_env_and_cmd(
        None, host_workdir=sbx.real_workdir, isolated_root=sbx.root, env=env, logical_workdir=sbx.logical_workdir
    )
    if readonly:
        env["GVS5H_PY_READONLY"] = "1"

    sbx._had_subprocesses = True
    touched: list[str] = []
    try:
        res = run_guarded_command(
            [sys.executable, str(runner_file)],
            cwd=str(sbx.root),
            shell=False,
            env=env,
            timeout_s=timeout_s,
            cancel_event=cancel_event,
            sandbox_root=str(sbx.root),
        )
        if state_file.exists():
            try:
                st = json.loads(state_file.read_text(encoding="utf-8"))
                touched = list(st.get("touched") or [])
                sbx.touched_files.update(touched)
                sbx._materialized_dirs.update(st.get("materialized_dirs") or [])
            except Exception:
                pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    out = res["stdout"]
    err = res["stderr"]
    combined = (out or "") + (("\n" if out and err and not out.endswith("\n") else "") + (err or ""))
    if res["oom_killed"]:
        oom_msg = (
            f"PYTHON KILLED: memory footprint {res['peak_mem_mb']:.0f} MB "
            f"exceeded limit {res['memory_limit_mb']} MB"
        )
        combined = f"{oom_msg}\n{combined}" if combined.strip() else oom_msg
    if len(combined) > 5500:
        combined = combined[:2200] + "\n...[truncated]...\n" + combined[-3200:]
    return {
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "cancelled": res["cancelled"],
        "oom_killed": res["oom_killed"],
        "elapsed_s": round(res["elapsed_s"], 2),
        "touched": touched,
        "output": combined.strip(),
    }


def _trim_worker_history(
    model: str,
    sys_msg: dict[str, Any],
    msgs: list[dict[str, Any]],
    *,
    tool_specs: list[dict[str, Any]] | None = None,
    max_tokens: int = 0,
    live_ctx: int | None = None,
) -> list[dict[str, Any]]:
    specs = tool_specs if tool_specs is not None else WORKER_TOOL_SPECS
    cfg = load_config()
    cat = get_catalog(cfg)
    cat_ctx = cat.ctx_of(model, 0) if cat.get(model) else 0
    static_ctx = int((cfg.get("model_ctx") or {}).get(model) or cat_ctx or 131072)
    # Astra #5: Honor live catalog/node context limit (never allow stale presets.json model_ctx to exceed live ctx!)
    eff_cands = [c for c in (static_ctx, cat_ctx, int(live_ctx or 0)) if c and c > 0]
    model_ctx = min(eff_cands) if eff_cands else 131072
    # Physical context hard cap (Astra #5): never emit a prompt that exceeds model_ctx - safety margin!
    reserve = max(2048, min(int(max_tokens or 0) if max_tokens and max_tokens < model_ctx // 2 else 4096, model_ctx // 3))
    hard_limit = max(2048, model_ctx - reserve)
    if model_ctx >= 1048576:
        budget = min(hard_limit, int(model_ctx * 0.78), max(PERSISTENT_SOLVER_MAX_TOKENS, 750000))
    else:
        budget = min(hard_limit, max(2048, int(model_ctx * 0.72)))
    if est_prompt_tokens([sys_msg] + msgs, tools=specs) <= budget:
        return list(msgs)
    # Compact older tool outputs first while keeping initial task + recent turns intact
    trimmed = [dict(m) for m in msgs]
    for i in range(1, max(1, len(trimmed) - 6)):
        if trimmed[i].get("role") == "tool" and len(str(trimmed[i].get("content") or "")) > 600:
            trimmed[i]["content"] = str(trimmed[i]["content"])[:500] + '..."truncated":true}'
    if est_prompt_tokens([sys_msg] + trimmed, tools=specs) <= budget:
        return trimmed
    # Drop middle turns cleanly WITHOUT ever duplicating trimmed[0]
    if len(trimmed) > 7:
        keep_head = trimmed[:1]
        tail = trimmed[max(1, len(trimmed) - 6) :]
        while tail and tail[0].get("role") == "tool":
            tail = tail[1:]
        trimmed = keep_head + tail
    # Progressively shrink recent tail if still above budget
    while len(trimmed) > 2 and est_prompt_tokens([sys_msg] + trimmed, tools=specs) > budget:
        trimmed.pop(1)
        while len(trimmed) > 1 and trimmed[1].get("role") == "tool":
            trimmed.pop(1)
    if est_prompt_tokens([sys_msg] + trimmed, tools=specs) <= budget:
        return trimmed
    # Compact any huge recent assistant/tool content before slicing initial prompt
    for i in range(1, len(trimmed)):
        c = trimmed[i].get("content")
        if isinstance(c, str) and len(c) > 2000:
            trimmed[i] = dict(trimmed[i], content=c[:1500] + "\n...[truncated to fit context]")
    if est_prompt_tokens([sys_msg] + trimmed, tools=specs) <= budget:
        return trimmed
    # Still oversized (e.g., single giant prompt): preserve head (60%) + tail (40%) of initial message
    if trimmed and isinstance(trimmed[0].get("content"), str):
        overhead = est_prompt_tokens([sys_msg] + trimmed[1:], tools=specs)
        avail_toks = max(512, budget - overhead - 256)
        max_chars = int(avail_toks * 2.8)
        raw = trimmed[0]["content"]
        if len(raw) > max_chars and max_chars > 240:
            head_n = int(max_chars * 0.6)
            tail_n = max(80, max_chars - head_n - 80)
            trimmed[0] = dict(
                trimmed[0],
                content=(
                    raw[:head_n]
                    + f"\n\n...[middle {len(raw) - head_n - tail_n} chars omitted to fit {model_ctx}-token context]...\n\n"
                    + raw[-tail_n:]
                ),
            )
    return trimmed


def _sandbox_files_digest(sbx: WorkerSandbox) -> str:
    h = hashlib.sha1()
    for rel, body in sorted(sbx.collect_modified_files().items()):
        h.update(rel.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
        h.update(body.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()


def _format_worker_tool_output(tname: str, out: Any, *, max_out_len: int) -> str:
    """Serialize sandbox tool output in compact k=v + raw-body wire format (no JSON escaping overhead)."""
    if not isinstance(out, dict):
        s = str(out)
    elif out.get("error"):
        s = f"ERR:{out['error']}"
    elif tname in ("run_python", "run_command"):
        hdr = [f"rc={out.get('returncode', 0)}"]
        if out.get("elapsed_s") is not None:
            hdr.append(f"t={out['elapsed_s']}s")
        if out.get("timed_out"):
            hdr.append("timeout=1")
        if out.get("cancelled"):
            hdr.append("cancel=1")
        touched = out.get("touched_files") or out.get("touched")
        if touched:
            hdr.append("touched=" + ",".join(str(x) for x in touched[:12]))
        body = str(out.get("output") or out.get("stdout") or "").strip()
        if not body and out.get("stderr"):
            body = str(out["stderr"]).strip()
        s = " ".join(hdr) + (f"\n{body}" if body else "")
    elif tname == "read_file":
        hdr = f"{out.get('path', '')} {out.get('start_line', 1)}-{out.get('end_line', 0)}/{out.get('total_lines', 0)}"
        body = str(out.get("content") or "")
        s = f"{hdr}\n{body}" if body else hdr
    elif tname == "list_files":
        files = out.get("files") or []
        hdr = f"n={len(files)}" + (" trunc=1" if out.get("truncated") else "")
        s = hdr + ("\n" + "\n".join(str(f) for f in files) if files else "")
    elif tname == "search_text":
        matches = out.get("matches") or []
        hdr = f"n={len(matches)}" + (" trunc=1" if out.get("truncated") else "")
        s = hdr + ("\n" + "\n".join(str(m) for m in matches) if matches else "")
    elif tname in ("write_file", "edit_file"):
        parts = [f"ok={1 if out.get('ok', True) else 0}"]
        if out.get("path"):
            parts.append(f"path={out['path']}")
        if out.get("bytes") is not None:
            parts.append(f"b={out['bytes']}")
        if out.get("replacements") is not None:
            parts.append(f"n={out['replacements']}")
        s = " ".join(parts)
    else:
        slim = {k: v for k, v in out.items() if v not in (None, "", False, [], {})}
        s = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
    if len(s) > max_out_len:
        head = max(200, int(max_out_len * 0.6))
        tail = max(120, max_out_len - head - 32)
        s = f"{s[:head]}\n...[+{len(s) - head - tail}c omitted]...\n{s[-tail:]}"
    return s


_HEX_LITERAL_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_NUM_OR_HEX_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]*\d[0-9a-fA-F]*\b")


def tool_template_signature(tool_name: str, args: dict[str, Any]) -> str:
    """Return a parameter-normalized signature collapsing numeric/hex literals so single-step sweeps match."""
    raw = json.dumps(args or {}, sort_keys=True, ensure_ascii=False)
    norm = _HEX_LITERAL_RE.sub("#", raw)
    norm = _NUM_OR_HEX_TOKEN_RE.sub("#", norm)
    return hashlib.sha1(f"{tool_name}:{norm}".encode("utf-8", errors="ignore")).hexdigest()


def run_tool_worker(
    *,
    sbx: WorkerSandbox,
    model: str,
    system_prompt: str,
    user_prompt: str,
    tool_mode: str = "standard",
    reasoning_effort: str | None = "medium",
    reasoning_budget_tokens: int | None = None,
    max_tokens: int = 16384,
    temperature: float = 0.2,
    session_id: str = "gvs5h-wrk",
    flow_id: str = "gvs5h-wrk:tool",
    max_rounds: int | None = None,
    stall_rounds: int | None = None,
    cancel_event: threading.Event | None = None,
    on_step: Callable[[str], None] | None = None,
    board: SwarmBoard | None = None,
    seat: str | None = None,
    wake_prompt: str | None = None,
    max_wakes: int = 1,
    capture_messages: bool = False,
    prior_messages: list[dict[str, Any]] | None = None,
    run_id: str | None = None,
    no_substitute: bool = False,
    total_token_budget: int | None = None,
    live_ctx: int | None = None,
) -> dict[str, Any]:
    """Execute a full agentic tool-calling loop inside `sbx` until the worker finishes, stalls, or cancels."""
    use_python = (tool_mode or "standard").strip().lower() in ("python", "codeact", "py")
    base_specs = PYTHON_WORKER_TOOL_SPECS if use_python else WORKER_TOOL_SPECS
    active_specs = list(base_specs) + (list(BOARD_TOOL_SPECS) if (board is not None and seat) else [])
    raw_cap = int(max_rounds if max_rounds is not None else DEFAULT_WORKER_TOOL_ROUNDS)
    unlimited = raw_cap <= 0
    rounds_cap = max(8, DEFAULT_WORKER_SAFETY_CAP) if unlimited else max(1, raw_cap)
    stall_limit = int(stall_rounds if stall_rounds is not None else DEFAULT_WORKER_STALL_ROUNDS)
    sys_msg = {"role": "system", "content": system_prompt}
    if prior_messages:
        msgs = [dict(m) for m in prior_messages if isinstance(m, dict) and m.get("role") != "system"]
        msgs.append({"role": "user", "content": user_prompt})
    else:
        msgs = [{"role": "user", "content": user_prompt}]

    total_ptok = 0
    peak_ptok = 0
    total_ctok = 0
    total_decode_s = 0.0
    last_served_model = model
    last_served_profile = ""
    any_served_mismatch = False
    tool_calls_ran = 0
    rounds_ran = 0
    wakes_used = 0
    final_text = ""
    finish_reason: str | None = None
    cancelled = False
    stalled = False
    prev_files_digest = _sandbox_files_digest(sbx)
    seen_call_outs: set[tuple[str, str]] = set()
    stall_streak = 0
    no_mutation_streak = 0
    prev_template_sigs: set[str] = set()
    template_streak = 0
    nudge_sent = False
    t0 = time.monotonic()

    for r_idx in range(1, rounds_cap + 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        call_max_tokens = int(max_tokens)
        if total_token_budget is not None and int(total_token_budget) > 0:
            rem_budget = int(total_token_budget) - total_ctok
            if rem_budget < 256:
                finish_reason = "budget_exhausted"
                break
            call_max_tokens = min(call_max_tokens, rem_budget)

        rounds_ran = r_idx
        req_msgs = [sys_msg] + _trim_worker_history(
            model, sys_msg, msgs, tool_specs=active_specs, max_tokens=call_max_tokens, live_ctx=live_ctx
        )
        if live_ctx and int(live_ctx) > 0:
            est_p = est_prompt_tokens(req_msgs, tools=active_specs)
            # Astra #5: Match gateway.py CONTEXT_SAFETY_MARGIN (1024) so est_prompt + max_tokens + 1024 <= live_ctx!
            avail_out = max(256, int(live_ctx) - est_p - 1024)
            call_max_tokens = min(call_max_tokens, avail_out)
        req_hdrs = {
            "x-session-id": session_id,
            "x-llm-flow-id": flow_id,
            "x-client-request-id": f"{flow_id}:r{r_idx}",
        }
        if run_id:
            req_hdrs["X-GVS5H-Run-Id"] = str(run_id)
        if no_substitute:
            req_hdrs["X-GVS5H-No-Substitute"] = "1"
        res = gateway_chat_stream(
            model,
            req_msgs,
            tools=active_specs,
            tool_choice="auto",
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=reasoning_budget_tokens,
            max_tokens=call_max_tokens,
            headers=req_hdrs,
            run_id=run_id,
            no_substitute=no_substitute,
            cancel_event=cancel_event,
        )
        usage = res.get("usage") or {}
        cur_ptok = int(usage.get("prompt_tokens") or 0)
        total_ptok += cur_ptok
        if cur_ptok > peak_ptok:
            peak_ptok = cur_ptok
        cur_ctok = int(usage.get("completion_tokens") or 0)
        if cur_ctok <= 0:
            # Astra #5: If SSE stream omitted usage metadata, estimate consumed completion tokens so budgets stay bounded!
            _est_chars = (
                len(str(res.get("content") or ""))
                + len(str(res.get("reasoning") or ""))
                + (len(json.dumps(res.get("tool_calls"))) if res.get("tool_calls") else 0)
            )
            if _est_chars > 0:
                cur_ctok = max(1, _est_chars // 3)
        total_ctok += cur_ctok
        call_el = float(res.get("elapsed_s") or 0.0)
        call_ttft = float(res.get("ttft_s") or 0.0)
        dec_d = max(0.0, call_el - call_ttft)
        total_decode_s += dec_d if dec_d > 0.05 else call_el
        if res.get("served_model"):
            last_served_model = str(res["served_model"])
        if res.get("served_profile"):
            last_served_profile = str(res["served_profile"])
        if res.get("served_model_mismatch"):
            any_served_mismatch = True
        finish_reason = res.get("finish_reason")

        if res.get("cancelled") or (cancel_event is not None and cancel_event.is_set()):
            cancelled = True
            break

        content = res.get("content") or ""
        tcs = list(res.get("tool_calls") or [])
        if not tcs and "<tool_call>" in content:
            content, tcs = _extract_xml_tool_calls(content)

        amsg: dict[str, Any] = {"role": "assistant", "content": content}
        if tcs:
            amsg["tool_calls"] = tcs
        msgs.append(amsg)

        if not tcs:
            if (
                board is not None
                and seat
                and wake_prompt
                and wakes_used < max(0, int(max_wakes))
                and r_idx < rounds_cap
            ):
                unread_n = board.unread_from_others(seat)
                not_posted = not board.has_posted(seat)
                if not_posted or unread_n > 0:
                    wakes_used += 1
                    hints: list[str] = []
                    if not_posted:
                        hints.append("You have not posted to the board yet.")
                    if unread_n > 0:
                        hints.append(f"You have {unread_n} unread message(s) from teammates.")
                    msgs.append({"role": "user", "content": f"{' '.join(hints)} {wake_prompt}".strip()})
                    continue
            final_text = content
            break

        round_mutated = False
        round_novel_obs = False
        round_template_sigs: set[str] = set()
        round_tmpl_tool = ""
        for tc in tcs:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            targs = _parse_tool_args(fn.get("arguments"))
            tcid = str(tc.get("id") or f"wcall_{uuid.uuid4().hex[:8]}")
            tool_calls_ran += 1
            if board is not None and seat:
                board.record_tool_call(seat, is_board=(tname in _BOARD_TOOL_NAMES))
            if on_step is not None:
                try:
                    code_first = ((targs.get("code") or "").strip().splitlines() or [""])[0]
                    preview = str(
                        targs.get("path")
                        or targs.get("command")
                        or targs.get("pattern")
                        or targs.get("text")
                        or code_first
                    )
                    on_step(f"{tname}({preview[:60]})")
                except Exception:
                    pass
            try:
                if tname == "post_message" and board is not None and seat:
                    out = board.post_message(
                        seat,
                        str(targs.get("text") or ""),
                        kind=str(targs.get("kind") or "note"),
                        reply_to=targs.get("reply_to"),
                    )
                elif tname == "read_messages" and board is not None and seat:
                    since_raw = targs.get("since")
                    since_val = int(since_raw) if since_raw is not None and str(since_raw).strip() != "" else None
                    out = board.read_messages(
                        seat,
                        since=since_val,
                        limit=int(targs.get("limit") or 30),
                    )
                elif tname == "wait_for_message" and board is not None and seat:
                    out = board.wait_for_message(
                        seat,
                        timeout_s=float(targs.get("timeout_s") or 6.0),
                        cancel_event=cancel_event,
                    )
                elif tname == "share_file" and board is not None and seat:
                    raw_p = str(targs.get("path") or "").strip()
                    inline_body = targs.get("content")
                    if inline_body is not None and str(inline_body):
                        body_to_share = str(inline_body)
                    else:
                        rp, _ = sbx.resolve_read(raw_p)
                        if not rp.exists() or not rp.is_file():
                            out = {"error": f"File not found in sandbox: {raw_p}"}
                            body_to_share = None
                        else:
                            body_to_share = rp.read_text(encoding="utf-8", errors="replace")
                    if body_to_share is not None:
                        out = board.share_file(
                            seat,
                            raw_p,
                            body_to_share,
                            note=str(targs.get("note") or ""),
                        )
                elif tname == "list_shared_files" and board is not None and seat:
                    out = board.list_shared_files()
                elif tname == "read_shared_file" and board is not None and seat:
                    ref_val = str(targs.get("ref") or "").strip()
                    s_ln = int(targs.get("start_line") or 1)
                    e_raw = targs.get("end_line")
                    e_ln = int(e_raw) if e_raw is not None and str(e_raw).strip() != "" else None
                    res_sh = board.read_shared_file(seat, ref_val, start_line=s_ln, end_line=e_ln)
                    raw_copy = res_sh.pop("_raw_content", None)
                    save_as = str(targs.get("save_as") or "").strip()
                    if save_as and raw_copy is not None and "error" not in res_sh:
                        wr = sbx.write_file(save_as, raw_copy)
                        res_sh["saved_as"] = wr.get("path")
                    out = res_sh
                elif tname == "run_python":
                    out = _sbx_run_python(sbx, targs, cancel_event=cancel_event)
                elif tname == "list_files":
                    out = _sbx_list_files(sbx, targs)
                elif tname == "search_text":
                    out = _sbx_search_text(sbx, targs)
                elif tname == "read_file":
                    out = _sbx_read_file(sbx, targs)
                elif tname == "write_file":
                    out = sbx.write_file(str(targs.get("path") or ""), str(targs.get("content") or ""))
                elif tname == "edit_file":
                    out = sbx.edit_file(
                        str(targs.get("path") or ""),
                        str(targs.get("target") or ""),
                        str(targs.get("replacement") or ""),
                    )
                elif tname == "run_command":
                    out = _sbx_run_command(sbx, targs, cancel_event=cancel_event)
                else:
                    out = {"error": f"Unknown tool: {tname}"}
            except Exception as exc:  # noqa: BLE001
                out = {"error": f"{type(exc).__name__}: {exc}"}

            max_out_len = 6200 if use_python else 10000
            out_str = _format_worker_tool_output(tname, out, max_out_len=max_out_len)
            msgs.append({"role": "tool", "tool_call_id": tcid, "name": tname, "content": out_str})

            if tname in ("post_message", "share_file") and not (isinstance(out, dict) and out.get("error")):
                round_mutated = True
            call_sig = hashlib.sha1(
                f"{tname}:{json.dumps(targs, sort_keys=True, ensure_ascii=False)}".encode("utf-8", errors="ignore")
            ).hexdigest()
            hdr_line, nl, body_rest = out_str.partition("\n")
            norm_out = re.sub(r"\s*\bt=\d+(?:\.\d+)?s\b", "", hdr_line) + nl + body_rest
            out_sig = hashlib.sha1(f"{tname}:{norm_out}".encode("utf-8", errors="ignore")).hexdigest()
            # Only an identical (call, semantic output) pair since the last workspace mutation is a true no-op duplicate;
            # different commands returning identical output or re-running checks with new output are progress.
            pair_sig = (call_sig, out_sig)
            if pair_sig not in seen_call_outs:
                round_novel_obs = True
            seen_call_outs.add(pair_sig)
            if tname in ("run_python", "run_command", "read_file"):
                round_template_sigs.add(tool_template_signature(tname, targs))
                round_tmpl_tool = tname
        if cancelled:
            break

        cur_files_digest = _sandbox_files_digest(sbx)
        if cur_files_digest != prev_files_digest:
            prev_files_digest = cur_files_digest
            round_mutated = True

        if round_mutated:
            seen_call_outs.clear()
            stall_streak = 0
            no_mutation_streak = 0
            template_streak = 0
            prev_template_sigs.clear()
        else:
            no_mutation_streak += 1
            if round_novel_obs:
                stall_streak = 0
            else:
                stall_streak += 1
            if len(round_template_sigs) == 1 and round_template_sigs == prev_template_sigs:
                template_streak += 1
            elif len(round_template_sigs) == 1:
                template_streak = 1
                prev_template_sigs = set(round_template_sigs)
            else:
                template_streak = 0
                prev_template_sigs.clear()
            if template_streak >= 6 and (template_streak - 6) % 4 == 0 and msgs and msgs[-1].get("role") == "tool":
                msgs[-1]["content"] = (
                    str(msgs[-1].get("content") or "")
                    + f"\n[harness:batch] You ran {template_streak} consecutive near-identical {round_tmpl_tool} calls "
                    "differing only by numeric/hex parameters. Batch the remaining sweep, probe, or pagination "
                    "into ONE short Python/shell loop inside a single tool call instead of stepping one LLM round at a time."
                )

        if stall_limit > 0 and stall_streak >= stall_limit:
            stalled = True
            final_text = f"Stopped after {stall_streak} consecutive stalled tool rounds (round {r_idx}, {tool_calls_ran} tool call(s))."
            break
        if unlimited and stall_limit > 0:
            if no_mutation_streak == 20 and not nudge_sent:
                nudge_sent = True
                mutate_hint = (
                    "Apply your fix via `run_python` (`ws.write(...)` / `ws.edit(...)`)"
                    if use_python
                    else "Apply your fix with `write_file` / `edit_file`"
                )
                msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "You have run 20 inspection turns without modifying any workspace file. "
                            f"{mutate_hint} now or finish with your final summary."
                        ),
                    }
                )
            elif no_mutation_streak >= 36:
                stalled = True
                final_text = f"Stopped after {no_mutation_streak} consecutive rounds without workspace changes (round {r_idx}, {tool_calls_ran} tool call(s))."
                break
    else:
        # Hit rounds_cap; collect final summary without more tools if not cancelled
        if not cancelled:
            final_text = f"Reached {rounds_cap} tool rounds ({tool_calls_ran} tool call(s))."

    agg_decode_tps = round(total_ctok / total_decode_s, 2) if (total_ctok > 0 and total_decode_s > 0.05) else None
    result: dict[str, Any] = {
        "content": final_text,
        "files": sbx.collect_modified_files(),
        "tool_mode": "python" if use_python else "standard",
        "rounds_ran": rounds_ran,
        "tool_calls_ran": tool_calls_ran,
        "wakes_used": wakes_used,
        "finish_reason": "cancelled" if cancelled else ("stalled" if stalled else finish_reason),
        "cancelled": cancelled,
        "stalled": stalled,
        "prompt_tokens": total_ptok,
        "peak_prompt_tokens": peak_ptok,
        "completion_tokens": total_ctok,
        "decode_tps": agg_decode_tps,
        "served_model": last_served_model,
        "served_profile": last_served_profile,
        "served_model_mismatch": any_served_mismatch,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    if capture_messages:
        result["messages"] = [sys_msg] + list(msgs)
    return result
