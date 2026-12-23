"""Runs one exported model: text in, numbers out."""
import json
from pathlib import Path


def shortened(ids, limit, from_start):
    """At most `limit` tokens: the first `from_start` and the last ones."""
    return ids if len(ids) <= limit else ids[:from_start] + ids[len(ids) - (limit - from_start):]


class Encoder:
    """`settings` is model.json: `max_tokens`, and how many of them come from the start of a text that is too long."""

    def __init__(self, folder, threads=2):
        import numpy
        import onnxruntime
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.settings = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        self._numpy = numpy
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")      # an idle model uses no processor
        self._session = onnxruntime.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])

    def __call__(self, text):
        ids = shortened(self._tokenizer.encode(text).ids, self.settings["max_tokens"], self.settings["tokens_from_start"])
        batch = self._numpy.array([ids], dtype=self._numpy.int64)
        out = self._session.run(None, {"input_ids": batch, "attention_mask": self._numpy.ones_like(batch)})[0]
        return [float(value) for value in self._numpy.ravel(out)]
