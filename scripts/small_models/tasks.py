"""What kind of work a prompt asks for: a fixed set of questions, all answered in one pass."""
import math

YES_NO = ["no", "yes"]


class TaskClassifier:
    """`heads` in model.json maps each question to its answers, in the order of the model's output. A yes/no question
    says yes from its `cutoff` on. Only the questions in `use` get an answer, because not every one is good enough. Those
    who ask have rules of their own for the others."""

    def __init__(self, encoder):
        self._encoder = encoder
        self._settings = encoder.settings
        self.heads, self.use = self._settings["heads"], self._settings["use"]

    def _clip(self, text):
        """The start and the end, so that a question after a long paste is not lost."""
        start, end = self._settings["chars_from_start"], self._settings["chars_from_end"]
        text = text.strip()
        return text if len(text) <= start + end else f"{text[:start]}\n[...]\n{text[-end:]}"

    def answers(self, text):
        """{question: (answer, probability)}"""
        logits, out = self._encoder(self._clip(text)), {}
        for question, choices in self.heads.items():
            mine, logits = logits[:len(choices)], logits[len(choices):]
            heat = self._settings["temperature"].get(question, 1.0)
            weights = [math.exp((value - max(mine)) / heat) for value in mine]
            shares = [weight / sum(weights) for weight in weights]
            best = max(range(len(choices)), key=shares.__getitem__)
            if choices == YES_NO:
                best = int(shares[1] >= self._settings["cutoff"].get(question, 0.5))
            if question in self.use:
                out[question] = (choices[best], shares[best])
        return out
