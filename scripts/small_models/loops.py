"""Whether the last part of a model's thinking goes in circles."""
import json
import math
from pathlib import Path

from .features import features


class LoopDetector:
    """A logistic regression over `features`. It takes a few hundredths of a second and needs no packages."""

    look_every = 6000       # characters of thinking. It was tested at that pace, with a second look after a yes

    def __init__(self, folder):
        self._model = json.loads((Path(folder) / "model.json").read_text(encoding="utf-8"))
        self.cutoff = self._model["cutoff"]
        self.probability("")                    # a model of another kind fails here, not in the middle of a reply

    def probability(self, text):
        measured = features(text[-self._model["window"]:])
        logit = self._model["bias"] + sum(weight * (measured[name] - mean) / scale for name, weight, mean, scale in self._model["weights"])
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, logit))))
