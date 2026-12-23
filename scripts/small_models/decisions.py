"""Answers /v1/decision requests with the small models, in the form the PS5's decision model uses."""
import asyncio
from pathlib import Path

from .encoder import Encoder
from .loops import LoopDetector
from .tasks import YES_NO, TaskClassifier

SURE = 0.85             # what callers of the loop question take for a yes, see loop_guard.py
CIRCLES, PROGRESS = "going in circles", "making progress"
LOOP_QUESTION = {"new_info", "state"}


def _fields(request):
    schema = request.get("schema")
    fields = schema.get("properties", schema) if isinstance(schema, dict) else None
    return fields if isinstance(fields, dict) else {}


def _choices(field):
    return field.get("choices") or field.get("enum") if isinstance(field, dict) else None


def _takes(field, answers):
    """Whether each of `answers` is one that `field` asks for."""
    choices = _choices(field)
    if answers == YES_NO:
        return isinstance(field, dict) and not choices and field.get("type", "boolean") == "boolean"
    return isinstance(choices, list) and all(answer in choices for answer in answers)


class SmallModels:
    """The models found in `folder`. Either may be missing."""

    def __init__(self, folder, load=Encoder):
        folder = Path(folder)
        self.loops = LoopDetector(load(folder / "loops")) if (folder / "loops").is_dir() else None
        self.tasks = TaskClassifier(load(folder / "tasks")) if (folder / "tasks").is_dir() else None
        self._turn = asyncio.Lock()     # one at a time, so they never take more than a few processor cores

    def can_answer(self, request):
        fields = _fields(request)
        if self.asks_about_loops(request):
            return self.loops is not None
        if self.tasks is None or not fields.keys() & set(self.tasks.use):
            return False
        heads = self.tasks.heads
        return all(name in heads and _takes(field, heads[name]) for name, field in fields.items())

    @staticmethod
    def asks_about_loops(request):
        fields = _fields(request)
        return fields.keys() == LOOP_QUESTION and _takes(fields["new_info"], YES_NO) and _takes(fields["state"], [CIRCLES, PROGRESS])

    async def answer(self, request):
        """The reply to a request that `can_answer`."""
        read = self._loop_fields if self.asks_about_loops(request) else self._task_fields
        async with self._turn:
            results = [{"fields": await asyncio.to_thread(read, str(text), _fields(request))} for text in request.get("contexts") or []]
        return {"model": "small-models", "results": results, "usage": {"prompt_tokens": 0}}

    def _loop_fields(self, text, _):
        sure, cutoff = self.loops.probability(text), self.loops.cutoff
        stuck = sure >= cutoff
        # Moved so that this model's own cutoff is where callers begin to say yes.
        probability = SURE + (sure - cutoff) * (1 - SURE) / (1 - cutoff) if stuck else 1 - sure
        return {"new_info": {"value": not stuck, "probability": probability},
                "state": {"value": CIRCLES if stuck else PROGRESS, "probability": probability}}

    def _task_fields(self, text, asked):
        answers = self.tasks.answers(text)
        return {name: {"value": value if _choices(asked[name]) else value == "yes", "probability": probability}
                for name, (value, probability) in answers.items() if name in asked}
