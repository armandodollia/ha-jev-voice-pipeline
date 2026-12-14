"""Full tool-calling worker agent with copy-on-write per-worker filesystem sandbox.

Gives every GVS5H solver / batch worker native agentic tool-calling capability
(`list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`)
inside an isolated copy-on-write sandbox so 4 to 12 parallel workers can inspect,
edit, compile, run Python/C probes, and verify concurrently with zero file collisions.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .gateway import est_prompt_tokens, gateway_chat_stream
from .presets import load_config

DEFAULT_WORKER_TOOL_ROUNDS = int(os.environ.get("GVS5H_WORKER_TOOL_ROUNDS", "12"))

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
        self.real_workdir = Path(os.path.realpath(real_workdir))
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)[:24] or "wrk"
        self.root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"gvs5h_sbx_{safe_tag}_")))
        self.output_files = [_normalize_rel(p) for p in (output_files or []) if p and p.strip()]
        self.touched_files: set[str] = set()
        self._materialized_dirs: set[str] = {""}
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

    def _init_overlay(self) -> None:
        try:
            entries = sorted(self.real_workdir.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []

        for child in entries:
            if child.name == ".git":
                continue
            self._overlay_entry(child, self.root / child.name)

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
        candidates: set[str] = set(self.touched_files)
        for mdir in list(self._materialized_dirs):
            base = self.root / mdir if mdir else self.root
            if not base.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not (Path(dirpath) / d).is_symlink()]
                for fn in filenames:
                    fp = Path(dirpath) / fn
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    rel = os.path.relpath(str(fp), str(self.root)).replace(os.sep, "/")
                    if ".git" in Path(rel).parts:
                        continue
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
        try:
            shutil.rmtree(self.root, ignore_errors=True)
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
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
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
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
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


def _sbx_run_command(
    sbx: WorkerSandbox,
    args: dict[str, Any],
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return {"error": "command is required"}
    timeout_s = max(5, min(240, int(args.get("timeout_s") or 60)))
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(sbx.root),
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    timed_out = False
    cancelled = False
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            try:
                proc.terminate()
            except Exception:
                pass
            break
        if time.monotonic() - t0 > timeout_s:
            timed_out = True
            try:
                proc.terminate()
            except Exception:
                pass
            break
        time.sleep(0.1)
    try:
        out, err = proc.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        out, err = proc.communicate(timeout=2)

    combined = (out or "") + (("\n" if out and err and not out.endswith("\n") else "") + (err or ""))
    if len(combined) > 8000:
        combined = combined[:3000] + "\n...[truncated]...\n" + combined[-4500:]
    return {
        "command": cmd,
        "returncode": proc.returncode if proc.returncode is not None else -1,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "output": combined.strip(),
    }


def _trim_worker_history(model: str, sys_msg: dict[str, Any], msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cfg = load_config()
    model_ctx = int((cfg.get("model_ctx") or {}).get(model, 65536))
    budget = max(8000, int(model_ctx * 0.72))
    if est_prompt_tokens([sys_msg] + msgs, tools=WORKER_TOOL_SPECS) <= budget:
        return list(msgs)
    # Compact older tool outputs first while keeping initial task + recent turns intact
    trimmed = [dict(m) for m in msgs]
    for i in range(1, max(1, len(trimmed) - 6)):
        if trimmed[i].get("role") == "tool" and len(str(trimmed[i].get("content") or "")) > 600:
            trimmed[i]["content"] = str(trimmed[i]["content"])[:500] + '..."truncated":true}'
    if est_prompt_tokens([sys_msg] + trimmed, tools=WORKER_TOOL_SPECS) <= budget:
        return trimmed
    # Drop middle turns cleanly on assistant/user boundaries
    keep_head = trimmed[:1]
    tail = trimmed[-6:]
    while tail and tail[0].get("role") == "tool":
        tail = tail[1:]
    return keep_head + tail


def run_tool_worker(
    *,
    sbx: WorkerSandbox,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str | None = "medium",
    reasoning_budget_tokens: int | None = None,
    max_tokens: int = 16384,
    temperature: float = 0.2,
    session_id: str = "gvs5h-wrk",
    flow_id: str = "gvs5h-wrk:tool",
    max_rounds: int | None = None,
    cancel_event: threading.Event | None = None,
    on_step: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute a full agentic tool-calling loop inside `sbx` until the worker finishes or cancels."""
    rounds_cap = max(1, int(max_rounds if max_rounds is not None else DEFAULT_WORKER_TOOL_ROUNDS))
    sys_msg = {"role": "system", "content": system_prompt}
    msgs: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

    total_ptok = 0
    total_ctok = 0
    tool_calls_ran = 0
    final_text = ""
    finish_reason: str | None = None
    cancelled = False
    t0 = time.monotonic()

    for r_idx in range(1, rounds_cap + 1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        req_msgs = [sys_msg] + _trim_worker_history(model, sys_msg, msgs)
        res = gateway_chat_stream(
            model,
            req_msgs,
            tools=WORKER_TOOL_SPECS,
            tool_choice="auto",
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=reasoning_budget_tokens,
            max_tokens=max_tokens,
            headers={"x-session-id": session_id, "x-llm-flow-id": f"{flow_id}:r{r_idx}"},
            cancel_event=cancel_event,
        )
        usage = res.get("usage") or {}
        total_ptok += int(usage.get("prompt_tokens") or 0)
        total_ctok += int(usage.get("completion_tokens") or 0)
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
            final_text = content
            break

        for tc in tcs:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            targs = _parse_tool_args(fn.get("arguments"))
            tcid = str(tc.get("id") or f"wcall_{uuid.uuid4().hex[:8]}")
            tool_calls_ran += 1
            if on_step is not None:
                try:
                    on_step(f"{tname}({str(targs.get('path') or targs.get('command') or targs.get('pattern') or '')[:60]})")
                except Exception:
                    pass
            try:
                if tname == "list_files":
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

            out_str = json.dumps(out, ensure_ascii=False)
            if len(out_str) > 10000:
                out_str = out_str[:9800] + '..."truncated":true}'
            msgs.append({"role": "tool", "tool_call_id": tcid, "name": tname, "content": out_str})
        if cancelled:
            break
    else:
        # Hit rounds_cap; collect final summary without more tools if not cancelled
        if not cancelled:
            final_text = f"Reached {rounds_cap} tool rounds ({tool_calls_ran} tool call(s))."

    return {
        "content": final_text,
        "files": sbx.collect_modified_files(),
        "tool_calls_ran": tool_calls_ran,
        "finish_reason": "cancelled" if cancelled else finish_reason,
        "cancelled": cancelled,
        "prompt_tokens": total_ptok,
        "completion_tokens": total_ctok,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
