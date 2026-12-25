"""config.json's direct_tool_models: a model kept out of tool work by the catalog may still get tools when a client asks for it."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import gateway
except ImportError as e:
    gateway, SKIP = None, f"gateway not importable: {e}"
else:
    SKIP = ""
    gateway.LOG = Path(tempfile.gettempdir()) / "gvs5h_test_gateway_direct_tools.log"

TOOL = {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}


class Admitted(Exception):
    """The request got past the admission checks."""


class Request(dict):
    headers = {}

    def __init__(self, model):
        super().__init__(client="c1")
        self.app = {"leases": {}, "live_catalog": gateway._BASE_CATALOG}
        self.model = model

    async def json(self):
        return {"model": self.model, "messages": [{"role": "user", "content": "hi"}], "tools": [TOOL]}


@unittest.skipIf(gateway is None, SKIP)
class DirectTools(unittest.TestCase):
    def ask(self, model, allowed):
        with mock.patch.object(gateway, "DIRECT_TOOL_MODELS", frozenset(allowed)), \
                mock.patch.object(gateway, "clamp_reasoning_effort", side_effect=Admitted):
            return asyncio.run(gateway.chat(Request(model)))

    def assert_tools_refused(self, response):
        self.assertEqual(response.status, 400)
        self.assertEqual(json.loads(response.body)["error"]["type"], "tools_not_supported")

    def test_refused_unless_listed(self):
        self.assert_tools_refused(self.ask("deepseek-v4.1-flash", ()))
        self.assert_tools_refused(self.ask("deepseek-v4.1-flash", ("mistral5-nano",)))

    def test_listed_model_takes_tools_when_asked_for_by_name(self):
        for name in ("deepseek-v4.1-flash", "home/deepseek-v4.1-flash"):
            with self.assertRaises(Admitted):
                self.ask(name, ("deepseek-v4.1-flash",))

    def test_automatic_choice_still_refuses_a_listed_model(self):
        chosen = mock.AsyncMock(return_value=("deepseek-v4.1-flash", "test", None))
        with mock.patch.object(gateway, "resolve_gvs5h_auto_detailed", chosen):
            for name in ("gvs5h-auto", "gvs5h-daily"):
                self.assert_tools_refused(self.ask(name, ("deepseek-v4.1-flash",)))


if __name__ == "__main__":
    unittest.main()
