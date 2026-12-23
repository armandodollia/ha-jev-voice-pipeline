"""Thinking that goes in circles in other words, which no exact check can see. A decision model judges it.

The question and the limits are those of the gateway's scripts/loop_guard.py, which leaves the solver's requests to this check.
Asking is left to the caller (`judge`), so nothing here knows about gateways or models.
"""

from __future__ import annotations

import queue
import threading
import zlib
from typing import Any, Callable

WINDOW = 6000
DENSE = 0.28
LONG = 50000
EVERY = 25000
AGAIN = 3000
SURE = 0.85
CIRCLES = "going in circles"
INSTRUCTIONS = "The context is the last part of what a language model wrote while it works on a task."
SCHEMA: dict[str, Any] = {
    "new_info": {
        "type": "boolean",
        "description": "Does the second half contain new facts, steps or results that the first half does not?",
    },
    "state": {
        "type": "enum",
        "description": "What is the model doing in this text?",
        "choices": [
            CIRCLES,
            "making progress",
            "repeating the same text",
            "writing code, data or edits",
        ],
    },
}


def question(text: str) -> dict[str, Any]:
    """Build the POST /v1/decision payload asking whether thinking is going in circles."""
    return {
        "model": "jev-decision",
        "instructions": INSTRUCTIONS,
        "schema": SCHEMA,
        "contexts": [text],
    }


def is_stuck(reply: Any) -> bool:
    """Return True iff the decision reply reports new_info=false and state='going in circles' at >=0.85."""
    try:
        fields = reply["results"][0]["fields"]
        new_f = fields["new_info"]
        state_f = fields["state"]
        if new_f["value"] is not False or state_f["value"] != CIRCLES:
            return False
        p_new = new_f["probability"]
        p_state = state_f["probability"]
        if isinstance(p_new, bool) or isinstance(p_state, bool):
            return False
        return float(min(p_new, p_state)) >= SURE
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def _is_dense(text: str) -> bool:
    raw = text.encode("utf-8", errors="replace")
    return len(zlib.compress(raw)) < DENSE * len(raw)


class ThinkingWatch:
    """Shows the thinking of one reply to the judge now and then, in a thread next to the stream.

    The stream never waits for it. Two yeses in a row, AGAIN characters apart, count as stuck. A yes that
    arrives once the answer has started or the reply has ended is ignored. A judge that costs next to nothing
    can look at all of it, once per `every` characters.
    """

    def __init__(self, judge: Callable[[str], bool] | None, every: int | None = None) -> None:
        self.judge = judge
        self.every = every
        self.yeses = 0
        self.next_at = WINDOW
        self.thought_chars = 0
        self._tail = ""
        self._answers: queue.SimpleQueue[bool] = queue.SimpleQueue()
        self._asked = False

    def stop(self) -> None:
        self.judge = None

    def feed_reasoning(self, chunk: str) -> bool:
        """Take in more thinking. Returns True once the model is stuck."""
        if self.judge is None:
            return False
        self._tail = (self._tail + chunk)[-WINDOW:]
        self.thought_chars += len(chunk)
        if self._asked:
            try:
                yes = self._answers.get_nowait()
            except queue.Empty:
                return False
            self._asked = False
            self.yeses = self.yeses + 1 if yes else 0
            self.next_at = self.thought_chars + (AGAIN if yes else self.every or EVERY)
        elif self.thought_chars >= self.next_at:
            if self.every or self.yeses or self.thought_chars >= LONG or _is_dense(self._tail):
                self._asked = True
                threading.Thread(target=self._ask, args=(self.judge, self._tail), daemon=True).start()
            else:
                self.next_at = self.thought_chars + WINDOW // 3
        return self.yeses >= 2

    def _ask(self, judge: Callable[[str], bool], text: str) -> None:
        try:
            yes = bool(judge(text))
        except Exception:
            yes = False
        self._answers.put(yes)
