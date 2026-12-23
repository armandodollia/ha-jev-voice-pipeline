"""scripts/small_models: from a decision request to the reply, with the numerical part replaced."""
import asyncio
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import loop_guard  # noqa: E402
from small_models import SmallModels  # noqa: E402
from small_models.encoder import shortened  # noqa: E402
from small_models.features import features  # noqa: E402

# Says yes when little of the second half is new.
LOOPS = {"window": 6000, "cutoff": 0.6, "bias": 0.0, "weights": [["new5", -4.0, 0.5, 0.25]]}
CIRCLING = "Wait, maybe the lock is taken twice. But then the test would hang. " * 200
MOVING = " ".join(f"Step {n} reads page{n} and adds {n * n} to total{n % 7}." for n in range(400))
WORK = ["quick_chat", "research", "single_code"]
TASKS = {"heads": {"hard_coding": ["no", "yes"], "work_type": WORK, "ui_visual": ["no", "yes"]},
         "use": ["hard_coding", "work_type"], "temperature": {"work_type": 1.0}, "cutoff": {"hard_coding": 0.3},
         "chars_from_start": 20, "chars_from_end": 10}


def logit(probability):
    return math.log(probability / (1 - probability))


class FakeEncoder:
    outputs, seen = {}, []

    def __init__(self, folder):
        self.name = Path(folder).name
        self.settings = json.loads((Path(folder) / "model.json").read_text())

    def __call__(self, text):
        FakeEncoder.seen.append(text)
        return list(FakeEncoder.outputs[self.name])


class SmallModelsTest(unittest.TestCase):
    def models(self, **settings):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        for name, values in settings.items():
            (folder / name).mkdir()
            (folder / name / "model.json").write_text(json.dumps(values))
        FakeEncoder.seen = []
        return SmallModels(folder, load=FakeEncoder)

    def ask(self, models, request):
        self.assertTrue(models.can_answer(request))
        return asyncio.run(models.answer(request))["results"]

    def test_the_guards_question_is_answered_so_that_the_cutoff_is_where_it_says_yes(self):
        models = self.models(loops=LOOPS)
        for sure, stuck in ((0.59, False), (0.61, True), (0.99, True), (0.01, False)):
            with mock.patch.object(models.loops, "probability", return_value=sure):
                reply = {"results": self.ask(models, loop_guard.question("x" * 9000))}
            self.assertIs(loop_guard.is_stuck(reply), stuck, sure)

    def test_thinking_that_goes_in_circles_is_told_from_thinking_that_moves_on(self):
        models = self.models(loops=LOOPS)
        for text, stuck in ((CIRCLING, True), (MOVING, False), (CIRCLING + MOVING, False), (MOVING + CIRCLING, True)):
            reply = {"results": self.ask(models, loop_guard.question(text))}
            self.assertIs(loop_guard.is_stuck(reply), stuck, text[:30])
        self.assertEqual(FakeEncoder.seen, [])                                  # needs none of the packages the encoder does

    def test_any_text_can_be_measured(self):
        names = features("").keys()
        self.assertEqual(len(names), 36)
        for text in ("", "\n" * 50, "...", "7", "\ud800 half a character", "思考しています。" * 40, MOVING):
            measured = features(text)
            self.assertEqual(measured.keys(), names)
            self.assertTrue(all(math.isfinite(value) for value in measured.values()), text[:20])

    def test_a_long_text_keeps_its_start_and_its_end(self):
        ids = list(range(10))
        for limit, start, kept in ((10, 3, ids), (4, 1, [0, 7, 8, 9]), (4, 0, [6, 7, 8, 9]), (4, 4, [0, 1, 2, 3])):
            self.assertEqual(shortened(ids, limit, start), kept, (limit, start))

    def test_task_questions_in_both_notations(self):
        models = self.models(tasks=TASKS)
        FakeEncoder.outputs = {"tasks": [logit(0.6), 0.0, 0.0, 3.0, 0.0, 5.0, 0.0]}
        plain = {"schema": {"hard_coding": {"type": "boolean"}, "work_type": {"type": "enum", "choices": [*WORK, "other"]}},
                 "contexts": ["a", "b"]}
        nested = {"schema": {"type": "object", "properties": {"work_type": {"type": "string", "enum": WORK}}}, "contexts": ["a"]}
        first, second = self.ask(models, plain)
        self.assertEqual(first, second)
        self.assertIs(first["fields"]["hard_coding"]["value"], True)            # 0.4 is over this question's cutoff
        self.assertAlmostEqual(first["fields"]["hard_coding"]["probability"], 0.4, places=2)
        self.assertEqual(first["fields"]["work_type"]["value"], "research")
        self.assertEqual(self.ask(models, nested)[0]["fields"].keys(), {"work_type"})

    def test_a_question_the_model_is_not_good_at_is_left_open(self):
        models = self.models(tasks=TASKS)
        FakeEncoder.outputs = {"tasks": [0.0] * 7}
        fields = self.ask(models, {"schema": {"work_type": {"choices": WORK}, "ui_visual": {}}, "contexts": ["a"]})[0]["fields"]
        self.assertEqual(fields.keys(), {"work_type"})

    def test_a_long_prompt_keeps_its_start_and_end(self):
        models = self.models(tasks=TASKS)
        FakeEncoder.outputs = {"tasks": [0.0] * 7}
        self.ask(models, {"schema": {"work_type": {"choices": WORK}}, "contexts": ["s" * 50 + "e" * 50]})
        self.assertEqual(FakeEncoder.seen, ["s" * 20 + "\n[...]\n" + "e" * 10])

    def test_everything_else_is_left_to_the_decision_model(self):
        both, no_loops = self.models(loops=LOOPS, tasks=TASKS), self.models(tasks=TASKS)
        self.assertFalse(no_loops.can_answer(loop_guard.question("x")))
        for schema in (None, {}, [], {"answer": {"type": "boolean"}}, {"work_type": {}, "room": {}},
                       {"type": "object", "properties": {}}, {"new_info": {}, "state": {"choices": ["on", "off"]}}):
            self.assertFalse(both.can_answer({"schema": schema, "contexts": ["x"]}), schema)

    def test_it_never_gives_an_answer_that_was_not_asked_for(self):
        both, loops = self.models(loops=LOOPS, tasks=TASKS), loop_guard.question("x")["schema"]
        for schema in ({"ui_visual": {"type": "boolean"}}, {"work_type": {"choices": ["quick_chat", "single_code"]}}, {"work_type": {"type": "string"}}, {"work_type": None},
                       {"work_type": {"type": "boolean"}}, {"hard_coding": {"choices": ["easy", "hard"]}}, {"hard_coding": {"type": "string"}},
                       {**loops, "state": {"choices": ["going in circles", "waiting"]}}, {**loops, "new_info": {"type": "string"}},
                       {**loops, "new_info": {"choices": ["old", "new"]}}, {**loops, "state": {"choices": "going in circles, making progress"}}):
            for request in ({"schema": schema}, {"schema": {"type": "object", "properties": schema}}):
                self.assertFalse(both.can_answer(request), schema)

    def test_a_loop_model_of_another_kind_is_refused_right_away(self):
        with self.assertRaises(KeyError):
            self.models(loops={"prefix": "Thinking:", "window": 6000, "cutoff": 0.6})

    def test_only_the_models_that_are_there(self):
        models = self.models()
        self.assertIsNone(models.loops)
        self.assertIsNone(models.tasks)


if __name__ == "__main__":
    unittest.main()
