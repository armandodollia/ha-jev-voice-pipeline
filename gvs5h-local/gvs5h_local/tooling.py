"""Cached host capability probe and domain-specific native tooling guidance for GVS5H Local."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

TOOLING_DOMAINS = (
    "none",
    "crypto_hash",
    "binary_re",
    "data_parse",
    "media_image",
    "web_api",
    "system_build",
)

_HOST_LOCK = threading.Lock()
_HOST_CACHE: dict[str, Any] | None = None

_CLI_PROBES = (
    "openssl",
    "clang",
    "gcc",
    "cc",
    "python3",
    "jq",
    "rg",
    "xxd",
    "strings",
    "otool",
    "objdump",
    "llvm-objdump",
    "nm",
    "file",
    "sqlite3",
    "ffmpeg",
    "sips",
    "curl",
    "gh",
    "git",
    "cmake",
    "ninja",
    "cargo",
    "rustc",
    "node",
    "bun",
    "uv",
)

_PY_PROBES = (
    "cryptography",
    "Crypto",
    "PIL",
    "numpy",
    "yaml",
    "lxml",
)

_HELPER_DIRS = ("tools", "scripts", "bin", "utils", "helpers")
_HELPER_EXTS = {".py", ".sh", ".c", ".h", ".rs", ".js", ".ts", ".mjs", ".go"}


def probe_host_capabilities(*, refresh: bool = False) -> dict[str, Any]:
    """Probe installed CLIs, OS native headers/libs, and Python packages once per process."""
    global _HOST_CACHE
    with _HOST_LOCK:
        if _HOST_CACHE is not None and not refresh:
            return _HOST_CACHE

        clis = sorted(name for name in _CLI_PROBES if shutil.which(name))
        py_pkgs = sorted(pkg for pkg in _PY_PROBES if importlib.util.find_spec(pkg) is not None)

        native_libs: list[str] = []
        if sys.platform == "darwin":
            native_libs.extend(["<CommonCrypto/CommonDigest.h> (CC_SHA256/CC_SHA1/CC_SHA512)", "<CommonCrypto/CommonCryptor.h> (CCCrypt)", "zlib (-lz)"])
        else:
            native_libs.append("zlib (-lz)")

        openssl_prefix: str | None = None
        for cand in ("/opt/homebrew/opt/openssl@3", "/usr/local/opt/openssl@3", "/opt/homebrew/opt/openssl"):
            if os.path.isdir(cand) and os.path.isdir(os.path.join(cand, "include", "openssl")):
                openssl_prefix = cand
                break
        if openssl_prefix:
            native_libs.append(f"OpenSSL 3 (-I{openssl_prefix}/include -L{openssl_prefix}/lib -lcrypto)")
        elif os.path.exists("/usr/include/openssl/sha.h"):
            native_libs.append("OpenSSL (-lcrypto)")

        info = {
            "platform": sys.platform,
            "clis": clis,
            "py_pkgs": py_pkgs,
            "native_libs": native_libs,
            "openssl_prefix": openssl_prefix,
        }
        _HOST_CACHE = info
        return info


def discover_repo_helpers(workdir: str | None, max_items: int = 12) -> list[str]:
    """Quick shallow discovery of existing helper scripts in tools/, scripts/, utils/, etc."""
    if not workdir:
        return []
    try:
        root = Path(os.path.realpath(os.path.expanduser(workdir)))
    except Exception:
        return []
    # Skip /tmp scratch roots so we don't list unrelated temp files
    if str(root) in ("/tmp", "/private/tmp") or str(root).startswith(("/tmp/", "/private/tmp/")):
        return []
    if not root.is_dir():
        return []

    found: list[str] = []
    for dname in _HELPER_DIRS:
        sub = root / dname
        if not sub.is_dir():
            continue
        try:
            for p in sorted(sub.iterdir()):
                if p.is_file() and p.suffix.lower() in _HELPER_EXTS and not p.name.startswith("."):
                    found.append(f"{dname}/{p.name}")
                    if len(found) >= max_items:
                        return found
        except Exception:
            continue
    return found


def build_tooling_guidance(
    tooling_domain: str | None,
    *,
    workdir: str | None = None,
    capabilities: dict[str, Any] | None = None,
) -> str:
    """Return a concise, domain-targeted tooling instruction block grounded in host capabilities."""
    dom = (tooling_domain or "none").strip().lower()
    if dom not in TOOLING_DOMAINS:
        dom = "none"
    caps = capabilities if capabilities is not None else probe_host_capabilities()
    clis = set(caps.get("clis") or [])
    py_pkgs = set(caps.get("py_pkgs") or [])
    native_libs = list(caps.get("native_libs") or [])

    lines = [
        "Tooling rule: Reuse existing repo helpers, OS native libraries, and installed CLI tools instead of "
        "hand-rolling standard algorithms (SHA/HMAC/AES/zlib/JSON/HTTP/codecs). Only implement custom primitives "
        "when the specification itself is non-standard (e.g. modified cipher rounds or a proprietary format)."
    ]

    if dom == "crypto_hash":
        c_opts = [x for x in native_libs if any(k in x for k in ("CommonCrypto", "OpenSSL", "zlib"))]
        py_opts = ["hashlib", "hmac", "zlib"] + [p for p in ("cryptography", "Crypto") if p in py_pkgs]
        cli_opts = [c for c in ("openssl",) if c in clis]
        parts = []
        if c_opts:
            parts.append("C/C++ native: " + ", ".join(c_opts))
        parts.append("Python: " + ", ".join(py_opts))
        if cli_opts:
            parts.append("CLI: " + ", ".join(cli_opts))
        lines.append(
            "Native crypto/hashing available on this host (" + "; ".join(parts) + "). "
            "Do NOT hand-roll SHA-256, SHA-1, MD5, HMAC, or standard AES; link or import these directly."
        )
    elif dom == "binary_re":
        re_clis = [c for c in ("xxd", "strings", "file", "otool", "llvm-objdump", "objdump", "nm", "rg") if c in clis]
        c_opts = [x for x in native_libs if any(k in x for k in ("CommonCrypto", "OpenSSL", "zlib"))]
        bits = []
        if re_clis:
            bits.append("CLIs: " + ", ".join(re_clis))
        bits.append("Python: struct, mmap, zlib, hashlib")
        if c_opts:
            bits.append("C libs: " + ", ".join(c_opts))
        lines.append("Installed binary/RE tooling (" + "; ".join(bits) + "). Prefer these over custom parsers or hand-rolled hashers.")
    elif dom == "data_parse":
        d_clis = [c for c in ("jq", "sqlite3", "rg") if c in clis]
        py_opts = ["json", "csv", "sqlite3", "plistlib", "xml.etree", "tomllib"] + [p for p in ("yaml", "lxml", "numpy") if p in py_pkgs]
        bits = (["CLIs: " + ", ".join(d_clis)] if d_clis else []) + ["Python: " + ", ".join(py_opts)]
        lines.append("Installed data/parsing tooling (" + "; ".join(bits) + "). Use standard parsers instead of ad-hoc regex/manual parsers.")
    elif dom == "media_image":
        m_clis = [c for c in ("ffmpeg", "sips") if c in clis]
        m_py = [p for p in ("PIL", "numpy") if p in py_pkgs]
        bits = (["CLIs: " + ", ".join(m_clis)] if m_clis else []) + (["Python: " + ", ".join(m_py)] if m_py else [])
        if bits:
            lines.append("Installed media/image tooling (" + "; ".join(bits) + "). Use these instead of writing custom codecs.")
    elif dom == "web_api":
        w_clis = [c for c in ("curl", "gh", "jq") if c in clis]
        if w_clis:
            lines.append("Installed web/API tooling (CLIs: " + ", ".join(w_clis) + "; Python: urllib.request, json).")
    elif dom == "system_build":
        b_clis = [c for c in ("clang", "cc", "cmake", "ninja", "cargo", "uv", "node", "bun", "git") if c in clis]
        if b_clis:
            lines.append("Installed build/system tooling (CLIs: " + ", ".join(b_clis) + ").")

    helpers = discover_repo_helpers(workdir)
    if helpers:
        lines.append("Existing repo helper scripts (check/reuse before rewriting): " + ", ".join(helpers))

    return "\n".join(lines)
