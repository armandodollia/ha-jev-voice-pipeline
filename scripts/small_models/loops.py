"""Whether the last part of a model's thinking goes in circles."""
import math


class LoopDetector:
    def __init__(self, encoder):
        self._encoder = encoder
        self.cutoff = encoder.settings["cutoff"]

    def probability(self, text):
        settings = self._encoder.settings
        logit = self._encoder(settings["prefix"] + text[-settings["window"]:])[0]
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, logit))))
