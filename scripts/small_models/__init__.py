"""Two tiny models that make small decisions on the gateway's own processor, next to the large models.

They are for setups without a second machine to ask, and for questions that shouldn't keep that machine busy:
  loops/   whether a model's thinking goes in circles
  tasks/   what kind of work a prompt asks for

A model is a folder with `model.onnx`, `tokenizer.json` and `model.json`, which says how to use it. A new version is
another folder. Needs onnxruntime and tokenizers (requirements.txt here). Without them, or without a folder, the gateway
works as if this package were not there.
"""
from .decisions import SmallModels

__all__ = ["SmallModels"]
