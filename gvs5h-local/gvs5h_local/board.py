"""In-process thread-safe swarm message board and fsynced JSONL journal.

Modeled on `ai-app-factory`'s `intercom-room.mjs` (append-only fsynced JSONL journal,
per-seat cursor via `since`, redaction, turn/length caps) and Hugging Face's SmolSwarm
(`post_message`, `read_messages`, `wait_for_message`, collaboration metrics, and
3-axis self-distillation trajectory filtering).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

VALID_MESSAGE_KINDS = ("plan", "finding", "check", "challenge", "result", "note")

_MENTION_RE = re.compile(r"@(agent-\d+)", re.I)

# Redaction patterns applied before anything enters board state or hits the JSONL journal.
_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+ PRIVATE KEY-----"), "[redacted:private-key]"),
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._~+/=-]{12,}"), r"\1[redacted:bearer]"),
    (re.compile(r"\b(ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b"), "[redacted:github-token]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[redacted:hf-token]"),
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"), "[redacted:api-key]"),
    (re.compile(r"(?i)\b((?:api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*['\"]?)([A-Za-z0-9._~+/=-]{16,})"), r"\1[redacted:secret]"),
]


def scrub_secrets(text: str) -> str:
    """Redact common credentials/tokens before storing or logging board content."""
    out = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_board_journal(path: str | Path) -> list[dict[str, Any]]:
    """Read an append-only board JSONL journal, ignoring an unterminated trailing line."""
    raw = Path(path).read_text(encoding="utf-8")
    lines = raw.split("\n")
    lines.pop()  # drop trailing fragment after last newline (never acknowledged)
    events: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"board journal {path}, line {idx}: invalid JSON ({exc})") from exc
    return events


class SwarmBoard:
    """Thread-safe shared message board for a single GVS5H swarm solve run."""

    def __init__(
        self,
        *,
        room_id: str | None = None,
        task_id: str = "task",
        seats: list[str],
        journal_path: str | Path | None = None,
        max_msg_len: int = 4000,
        max_posts_per_seat: int = 20,
    ) -> None:
        if not seats:
            raise ValueError("SwarmBoard requires at least one seat")
        self.room_id = room_id or f"swarm--{task_id}--{uuid.uuid4().hex[:8]}"
        self.task_id = task_id
        self.seats = list(dict.fromkeys(str(s) for s in seats))
        self.seat_set = set(self.seats)
        self.max_msg_len = max(256, int(max_msg_len))
        self.max_posts_per_seat = max(1, int(max_posts_per_seat))
        self.journal_path = Path(journal_path) if journal_path else None
        self.shared_dir = (self.journal_path.parent / "shared") if self.journal_path else None

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._seq = 0
        self._msg_counter = 0
        self._messages: list[dict[str, Any]] = []
        self._messages_by_id: dict[str, dict[str, Any]] = {}
        self._cursors: dict[str, int] = {s: 0 for s in self.seats}
        self._posts_by_seat: dict[str, int] = {s: 0 for s in self.seats}
        self._seen_other_by_seat: dict[str, bool] = {s: False for s in self.seats}
        self._mentions_received: dict[str, list[int]] = {s: [] for s in self.seats}
        self._mentions_replied: set[tuple[str, int]] = set()
        self._shared_files: dict[str, dict[str, Any]] = {}
        self._cross_interactions = 0
        self._board_tool_calls = 0
        self._total_tool_calls = 0
        self._fd: Any = None

        if self.journal_path is not None:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = open(self.journal_path, "a", encoding="utf-8")

        with self._lock:
            self._write_event_locked({
                "type": "open",
                "room_id": self.room_id,
                "task_id": self.task_id,
                "seats": list(self.seats),
            })

    def _write_event_locked(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        event = {"seq": self._seq, "ts": _now_iso(), **payload}
        if self._fd is not None:
            line = json.dumps(event, ensure_ascii=False) + "\n"
            self._fd.write(line)
            self._fd.flush()
            try:
                os.fsync(self._fd.fileno())
            except OSError:
                pass
        return event

    def _validate_seat_locked(self, seat: str) -> str:
        s = str(seat or "").strip()
        if s not in self.seat_set:
            raise ValueError(f"Unknown board seat: {s}")
        return s

    def record_tool_call(self, seat: str, *, is_board: bool = False) -> None:
        with self._lock:
            self._total_tool_calls += 1
            if is_board:
                self._board_tool_calls += 1

    def post_message(
        self,
        seat: str,
        text: str,
        *,
        kind: str = "note",
        reply_to: str | None = None,
    ) -> dict[str, Any]:
        with self._cond:
            s = self._validate_seat_locked(seat)
            if self._closed:
                return {"error": "Board is closed"}
            if self._posts_by_seat[s] >= self.max_posts_per_seat:
                return {
                    "error": f"Post limit reached ({self.max_posts_per_seat} posts per seat)",
                    "posts_left": 0,
                }
            clean_text = scrub_secrets((text or "").strip())
            if not clean_text:
                return {"error": "text must be a non-empty string"}
            truncated = False
            if len(clean_text) > self.max_msg_len:
                clean_text = clean_text[: self.max_msg_len]
                truncated = True

            norm_kind = str(kind or "note").strip().lower()
            if norm_kind not in VALID_MESSAGE_KINDS:
                norm_kind = "note"

            reply_id = str(reply_to or "").strip() or None
            replied_other = False
            if reply_id:
                parent = self._messages_by_id.get(reply_id)
                if parent is None:
                    reply_id = None
                elif parent["seat"] != s:
                    replied_other = True

            raw_mentions = _MENTION_RE.findall(clean_text)
            mentions: list[str] = []
            for m in raw_mentions:
                m_low = m.lower()
                if m_low in self.seat_set and m_low != s and m_low not in mentions:
                    mentions.append(m_low)

            self._msg_counter += 1
            msg_id = f"m{self._msg_counter}"
            event = self._write_event_locked({
                "type": "message",
                "id": msg_id,
                "seat": s,
                "kind": norm_kind,
                "reply_to": reply_id,
                "mentions": mentions,
                "text": clean_text,
            })
            rec = {
                "id": msg_id,
                "seq": event["seq"],
                "ts": event["ts"],
                "seat": s,
                "kind": norm_kind,
                "reply_to": reply_id,
                "mentions": mentions,
                "text": clean_text,
            }
            self._messages.append(rec)
            self._messages_by_id[msg_id] = rec
            self._posts_by_seat[s] += 1

            # Track mention targets and replies to earlier mentions of this seat.
            for target in mentions:
                self._mentions_received[target].append(event["seq"])
            for mention_seq in self._mentions_received[s]:
                if mention_seq < event["seq"]:
                    self._mentions_replied.add((s, mention_seq))

            if replied_other or mentions or self._seen_other_by_seat[s]:
                self._cross_interactions += 1

            # Do not skip unread messages from teammates when posting, but advance past own post if already caught up.
            unread_others = sum(
                1 for m in self._messages if m["seq"] > self._cursors[s] and m["seat"] != s
            )
            if unread_others == 0:
                self._cursors[s] = event["seq"]

            self._cond.notify_all()
            return {
                "id": msg_id,
                "seq": event["seq"],
                "seat": s,
                "kind": norm_kind,
                "mentions": mentions,
                "truncated": truncated,
                "posts_left": self.max_posts_per_seat - self._posts_by_seat[s],
                "unread_from_teammates": unread_others,
            }

    def read_messages(
        self,
        seat: str,
        *,
        since: int | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        with self._lock:
            s = self._validate_seat_locked(seat)
            cap = max(1, min(100, int(limit or 30)))
            cursor_before = self._cursors[s]
            start_seq = cursor_before if since is None else max(0, int(since))
            items = [m for m in self._messages if m["seq"] > start_seq][:cap]
            next_since = items[-1]["seq"] if items else start_seq
            if items and next_since > self._cursors[s]:
                self._cursors[s] = next_since
            for m in items:
                if m["seat"] != s:
                    self._seen_other_by_seat[s] = True
            return {
                "messages": list(items),
                "count": len(items),
                "next_since": self._cursors[s],
                "total_messages": len(self._messages),
                "seats": list(self.seats),
                "your_seat": s,
                "closed": self._closed,
            }

    def wait_for_message(
        self,
        seat: str,
        *,
        timeout_s: float = 8.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        wait_cap = max(0.5, min(20.0, float(timeout_s or 8.0)))
        deadline = time.monotonic() + wait_cap
        with self._cond:
            s = self._validate_seat_locked(seat)

            def _unread_other_msgs() -> list[dict[str, Any]]:
                cur = self._cursors[s]
                return [m for m in self._messages if m["seq"] > cur and m["seat"] != s]

            while True:
                unread = _unread_other_msgs()
                if unread:
                    all_new = [m for m in self._messages if m["seq"] > self._cursors[s]]
                    self._cursors[s] = all_new[-1]["seq"]
                    self._seen_other_by_seat[s] = True
                    return {
                        "woke": True,
                        "reason": "new_message",
                        "messages": all_new,
                        "count": len(all_new),
                        "next_since": self._cursors[s],
                    }
                if self._closed:
                    return {
                        "woke": False,
                        "reason": "closed",
                        "messages": [],
                        "count": 0,
                        "next_since": self._cursors[s],
                    }
                if cancel_event is not None and cancel_event.is_set():
                    return {
                        "woke": False,
                        "reason": "cancelled",
                        "messages": [],
                        "count": 0,
                        "next_since": self._cursors[s],
                    }
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return {
                        "woke": False,
                        "reason": "timeout",
                        "messages": [],
                        "count": 0,
                        "next_since": self._cursors[s],
                    }
                self._cond.wait(timeout=min(0.25, rem))

    def post_system_note(self, text: str, *, kind: str = "note") -> dict[str, Any]:
        """Post a coordinator/verify status update visible to all seats (not counted as a seat post)."""
        with self._cond:
            if self._closed:
                return {"error": "Board is closed"}
            clean_text = scrub_secrets((text or "").strip())[: self.max_msg_len]
            if not clean_text:
                return {"error": "empty system note"}
            self._msg_counter += 1
            msg_id = f"m{self._msg_counter}"
            event = self._write_event_locked({
                "type": "message",
                "id": msg_id,
                "seat": "system",
                "kind": kind,
                "reply_to": None,
                "mentions": [],
                "text": clean_text,
            })
            rec = {
                "id": msg_id,
                "seq": event["seq"],
                "ts": event["ts"],
                "seat": "system",
                "kind": kind,
                "reply_to": None,
                "mentions": [],
                "text": clean_text,
            }
            self._messages.append(rec)
            self._messages_by_id[msg_id] = rec
            self._cond.notify_all()
            return rec

    def record_verify(self, seat: str, *, passed: bool, returncode: int, summary: str = "") -> None:
        with self._lock:
            self._write_event_locked({
                "type": "verify",
                "seat": str(seat),
                "passed": bool(passed),
                "returncode": int(returncode),
                "summary": scrub_secrets(summary)[:1000],
            })

    @staticmethod
    def _sanitize_rel_name(raw_name: str) -> str:
        rel = str(raw_name or "").strip().replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        rel = rel.lstrip("/")
        parts = [p for p in Path(rel).parts if p not in ("", ".")]
        if not parts or any(p == ".." or p == ".git" for p in parts):
            raise ValueError(f"Unsafe shared filename: {raw_name}")
        return "/".join(parts)

    def share_file(
        self,
        seat: str,
        name: str,
        content: str,
        *,
        note: str = "",
        max_bytes: int = 131072,
    ) -> dict[str, Any]:
        """Publish a file from a worker sandbox onto the read-only shared shelf and announce it on the board."""
        clean_name = self._sanitize_rel_name(name)
        clean_content = scrub_secrets(str(content or ""))
        encoded = clean_content.encode("utf-8")
        if len(encoded) > max_bytes:
            clean_content = encoded[:max_bytes].decode("utf-8", errors="ignore")
            encoded = clean_content.encode("utf-8")
        lines_n = len(clean_content.splitlines())
        note_clean = scrub_secrets((note or "").strip())[:300]

        with self._cond:
            s = self._validate_seat_locked(seat)
            if self._closed:
                return {"error": "Board is closed"}
            ref = f"{s}/{clean_name}"
            disk_path: str | None = None
            if self.shared_dir is not None:
                dst = self.shared_dir / s / clean_name
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                tmp.write_text(clean_content, encoding="utf-8")
                os.replace(tmp, dst)
                disk_path = str(dst)
            rec = {
                "ref": ref,
                "seat": s,
                "name": clean_name,
                "bytes": len(encoded),
                "lines": lines_n,
                "note": note_clean,
                "path": disk_path,
                "content": clean_content,
                "ts": _now_iso(),
            }
            self._shared_files[ref] = rec
            self._write_event_locked({
                "type": "share_file",
                "seat": s,
                "ref": ref,
                "bytes": len(encoded),
                "lines": lines_n,
                "note": note_clean,
            })

        # Post a compact board announcement so teammates see the new shared file automatically.
        announce = f"Shared `{ref}` ({lines_n} lines)" + (f": {note_clean}" if note_clean else "")
        post_res = self.post_message(seat, announce, kind="finding")
        return {
            "ref": ref,
            "bytes": len(encoded),
            "lines": lines_n,
            "note": note_clean,
            "board_msg_id": post_res.get("id"),
        }

    def list_shared_files(self) -> dict[str, Any]:
        with self._lock:
            items = [
                {
                    "ref": r["ref"],
                    "seat": r["seat"],
                    "name": r["name"],
                    "bytes": r["bytes"],
                    "lines": r["lines"],
                    "note": r["note"],
                }
                for r in self._shared_files.values()
            ]
            return {"files": items, "count": len(items)}

    def read_shared_file(
        self,
        seat: str,
        ref: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            s = self._validate_seat_locked(seat)
            key = str(ref or "").strip().lstrip("/")
            rec = self._shared_files.get(key)
            if rec is None:
                return {"error": f"Shared file not found: {key}", "available": sorted(self._shared_files.keys())}
            if rec["seat"] != s:
                self._seen_other_by_seat[s] = True
                self._cross_interactions += 1
            raw = rec["content"]
            lines = raw.splitlines()
            s_ln = max(1, int(start_line or 1))
            e_ln = len(lines) if end_line is None else min(len(lines), max(s_ln, int(end_line)))
            if e_ln - s_ln > 500:
                e_ln = s_ln + 500
            body = "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines[s_ln - 1 : e_ln], start=s_ln))
            if len(body) > 16000:
                body = body[:16000] + "\n...[truncated]"
            return {
                "ref": key,
                "seat": rec["seat"],
                "name": rec["name"],
                "total_lines": len(lines),
                "start_line": s_ln,
                "end_line": e_ln,
                "note": rec["note"],
                "content": body,
                "_raw_content": raw,
            }

    def get_shared_file_content(self, ref: str) -> str | None:
        """Read raw content of a shared file for coordinator/harness verification without altering seat metrics."""
        with self._lock:
            key = str(ref or "").strip().lstrip("/")
            rec = self._shared_files.get(key)
            return rec["content"] if rec is not None else None

    def snapshot_round(self, round_idx: int, seat_results: list[dict[str, Any]]) -> list[str]:
        """Persist every Round N seat's candidate files onto the shared shelf for fresh-context Round N+1."""
        saved_refs: list[str] = []
        with self._lock:
            for r in seat_results:
                seat_name = str(r.get("seat") or "agent")
                files = r.get("files") or {}
                ver = r.get("verify") or {}
                v_tag = "PASS" if ver.get("passed") else f"FAIL(rc={ver.get('returncode')})"
                for rel, body in files.items():
                    try:
                        clean_rel = self._sanitize_rel_name(rel)
                    except ValueError:
                        continue
                    clean_body = scrub_secrets(str(body or ""))
                    ref = f"round_{round_idx}/{seat_name}/{clean_rel}"
                    disk_path: str | None = None
                    if self.shared_dir is not None:
                        dst = self.shared_dir / f"round_{round_idx}" / seat_name / clean_rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(clean_body, encoding="utf-8")
                        disk_path = str(dst)
                    self._shared_files[ref] = {
                        "ref": ref,
                        "seat": f"round_{round_idx}/{seat_name}",
                        "name": clean_rel,
                        "bytes": len(clean_body.encode("utf-8")),
                        "lines": len(clean_body.splitlines()),
                        "note": f"Round {round_idx} candidate ({r.get('model')}, {v_tag})",
                        "path": disk_path,
                        "content": clean_body,
                        "ts": _now_iso(),
                    }
                    saved_refs.append(ref)
        return saved_refs

    def build_round_ledger(self, round_idx: int, seat_results: list[dict[str, Any]]) -> str:
        """Build a concise GVS5H-style ledger.md summarizing Round N outcomes and shared files."""
        lines = [f"# Round {round_idx} Ledger", ""]
        lines.append("## Seat Outcomes")
        for r in seat_results:
            ver = r.get("verify") or {}
            status = "PASS" if ver.get("passed") else f"FAIL (rc={ver.get('returncode')})"
            files_list = ", ".join(sorted((r.get("files") or {}).keys())) or "(none)"
            vtail = " | ".join((ver.get("output") or "").strip().splitlines()[-3:])[:260]
            lines.append(f"- {r.get('seat')} ({r.get('model')}): {status} | files: {files_list}")
            if vtail:
                lines.append(f"  verify: {vtail}")
        with self._lock:
            if self._shared_files:
                lines.append("")
                lines.append("## Shared Files (inspect with read_shared_file)")
                for ref, rec in list(self._shared_files.items())[:24]:
                    lines.append(f"- `{ref}` ({rec['lines']} lines): {rec['note']}")
        lines.append("")
        lines.append("## Board Highlights")
        lines.append(self.compact_digest(max_chars=1800))
        return "\n".join(lines).strip() + "\n"

    def has_posted(self, seat: str) -> bool:
        with self._lock:
            return self._posts_by_seat.get(seat, 0) > 0

    def unread_from_others(self, seat: str) -> int:
        with self._lock:
            cur = self._cursors.get(seat, 0)
            return sum(1 for m in self._messages if m["seq"] > cur and m["seat"] != seat)

    def seat_stats(self, seat: str) -> dict[str, Any]:
        with self._lock:
            return {
                "posts": self._posts_by_seat.get(seat, 0),
                "saw_teammates": self._seen_other_by_seat.get(seat, False),
            }

    def compact_digest(self, max_chars: int = 3000) -> str:
        """Render a concise text digest of board messages (fits PS5 4K context or notes.md)."""
        with self._lock:
            if not self._messages:
                return "(no board messages)"
            lines: list[str] = []
            for m in self._messages:
                body = re.sub(r"\s+", " ", m["text"]).strip()
                if len(body) > 320:
                    body = body[:317] + "..."
                ref = f" -> {m['reply_to']}" if m.get("reply_to") else ""
                lines.append(f"[{m['id']} {m['seat']} ({m['kind']}){ref}] {body}")
            text = "\n".join(lines)
            if len(text) > max_chars:
                return text[: max_chars - 24] + "\n...[digest truncated]"
            return text

    def _metrics_locked(self) -> dict[str, Any]:
        seat_msgs = [m for m in self._messages if m["seat"] in self.seat_set]
        silent = sum(1 for s in self.seats if self._posts_by_seat[s] == 0)
        mentions_total = sum(len(v) for v in self._mentions_received.values())
        mentions_replied = len(self._mentions_replied)
        return {
            "room_id": self.room_id,
            "team_size": len(self.seats),
            "total_messages": len(seat_msgs),
            "messages_by_seat": dict(self._posts_by_seat),
            "silent_agents": silent,
            "silent_rate": round(silent / len(self.seats), 3),
            "silent_team": len(seat_msgs) == 0,
            "mentions_total": mentions_total,
            "mentions_replied": mentions_replied,
            "reply_rate": round(mentions_replied / mentions_total, 3) if mentions_total else None,
            "cross_interactions": self._cross_interactions,
            "shared_files_count": len(self._shared_files),
            "board_tool_calls": self._board_tool_calls,
            "total_tool_calls": self._total_tool_calls,
            "coordination_share": (
                round(self._board_tool_calls / self._total_tool_calls, 3)
                if self._total_tool_calls
                else 0.0
            ),
        }

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            return self._metrics_locked()

    def close(self, reason: str = "finished", *, winner: str | None = None) -> dict[str, Any]:
        with self._cond:
            if self._closed:
                return self._metrics_locked()
            snap = {
                "room_id": self.room_id,
                "team_size": len(self.seats),
                "total_messages": sum(self._posts_by_seat.values()),
                "messages_by_seat": dict(self._posts_by_seat),
                "silent_agents": sum(1 for s in self.seats if self._posts_by_seat[s] == 0),
                "cross_interactions": self._cross_interactions,
                "shared_files_count": len(self._shared_files),
                "board_tool_calls": self._board_tool_calls,
                "total_tool_calls": self._total_tool_calls,
            }
            self._write_event_locked({
                "type": "close",
                "reason": reason,
                "winner": winner,
                "metrics": snap,
            })
            self._closed = True
            if self._fd is not None:
                try:
                    self._fd.close()
                except OSError:
                    pass
                self._fd = None
            self._cond.notify_all()
            return snap


def evaluate_smolswarm_trajectory(
    *,
    seat: str,
    model: str,
    task_id: str,
    messages: list[dict[str, Any]],
    agent_passed: bool,
    team_passed: bool,
    board_metrics: dict[str, Any],
    seat_posts: int,
    saw_teammates: bool,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Build one SmolSwarm-compatible self-distillation trajectory record with 3-axis filter flags."""
    broken_tool_calls = 0
    assistant_turns = 0
    for msg in messages:
        if msg.get("role") == "assistant":
            assistant_turns += 1
        elif msg.get("role") == "tool":
            body = str(msg.get("content") or "")
            if '"_parse_error"' in body or '"error": "Unknown tool:' in body:
                broken_tool_calls += 1

    axis_correctness = bool(agent_passed and team_passed)
    axis_quality = (
        broken_tool_calls == 0
        and assistant_turns > 0
        and finish_reason not in ("length", "cancelled")
    )
    axis_collaboration = (
        seat_posts > 0
        and (int(board_metrics.get("cross_interactions") or 0) > 0 or saw_teammates)
    )
    return {
        "task_id": task_id,
        "room_id": board_metrics.get("room_id"),
        "seat": seat,
        "model": model,
        "agent_passed": bool(agent_passed),
        "team_passed": bool(team_passed),
        "finish_reason": finish_reason,
        "posts_count": seat_posts,
        "saw_teammates": saw_teammates,
        "broken_tool_calls": broken_tool_calls,
        "filter": {
            "correctness": axis_correctness,
            "quality": axis_quality,
            "collaboration": axis_collaboration,
            "keep": bool(axis_correctness and axis_quality and axis_collaboration),
        },
        "messages": messages,
    }


def write_trajectories_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    """Write per-agent self-distillation trajectories as JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out
