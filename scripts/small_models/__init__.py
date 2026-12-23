"""Two tiny models that make small decisions on the gateway's own processor, next to the large models.

They are for setups without a second machine to ask, and for questions that shouldn't keep that machine busy:
  loops/   whether a model's thinking goes in circles
  tasks/   what kind of work a prompt asks for

A model is a folder with `model.json`, which says how to use it. loops/ has nothing else: its model is a weighted sum of
measurements of the text. tasks/ also has `model.onnx` and `tokenizer.json`, and needs onnxruntime and tokenizers
(requirements.txt here). A new version is another folder. When a model can't be loaded, the gateway works as if this
package were not there.
"""
from .decisions import SmallModels

__all__ = ["SmallModels"]
