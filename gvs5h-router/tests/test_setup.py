"""`gvs5h-router setup`: from a running model server to a first answer through the real gateway."""

import asyncio
import contextlib
import io
import json
import os
import shutil
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gvs5h_router import cli, config, discovery, gateway_files, setup

from . import fakes
from .test_server import Base, Home

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Checkout(Home):
    """Each test gets its own copy of the gateway, so the real settings are never read or written."""

    def setUp(self):
        super().setUp()
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        self.scripts = Path(d.name).resolve() / "scripts"
        shutil.copytree(SCRIPTS, self.scripts, ignore=shutil.ignore_patterns(
            "config.json", "secrets", "backend-keys", "gateway.log", "__pycache__"))
        self.settings = self.scripts / "config.json"
        self.key = self.scripts / "secrets" / "gateway-key.txt"


class AddressTest(unittest.TestCase):
    def test_what_people_type(self):
        for typed, url in (("9000", "http://127.0.0.1:9000"), (" localhost:9000 ", "http://localhost:9000"),
                           ("192.168.1.5:8080", "http://192.168.1.5:8080"), ("http://box:1234/v1/", "http://box:1234"),
                           ("https://box/llm", "https://box/llm")):
            self.assertEqual(setup.server_url(typed), url)

    def test_what_cannot_be_an_address(self):
        for typed in ("", "nine", "0", "70000", "box", "http://", "ftp://box:21", "box:port"):
            with self.assertRaises(config.ConfigError, msg=typed):
                setup.server_url(typed)


class GatewayFilesTest(Checkout, unittest.TestCase):
    def test_new_settings_stay_on_this_computer(self):
        gw = gateway_files.prepare(self.scripts, 8123)
        self.assertEqual(json.loads(self.settings.read_text()), {"only_added_machines": True, "host": "127.0.0.1", "port": 8123})
        self.assertEqual(gw.url, "http://127.0.0.1:8123")
        self.assertEqual(self.key.read_text().strip(), gw.key)
        self.assertGreater(len(gw.key), 30)
        if os.name == "posix":
            self.assertEqual(self.key.stat().st_mode & 0o77, 0)

    def test_a_second_run_changes_nothing(self):
        self.settings.write_text('{"only_added_machines": true, "host": "0.0.0.0", "loop_guard": false}')
        first = gateway_files.prepare(self.scripts, None)
        before = self.settings.read_text()
        self.assertEqual(gateway_files.prepare(self.scripts, None), first)
        self.assertEqual(self.settings.read_text(), before)
        self.assertEqual(json.loads(before), {"only_added_machines": True, "host": "0.0.0.0", "loop_guard": False})
        self.assertEqual(first.url, "http://127.0.0.1:8090")

    def test_leaves_other_gateways_alone(self):
        for text in ('{"strata_url": "http://box:8081"}', "not json", "[]"):
            self.settings.write_text(text)
            with self.assertRaises(config.ConfigError):
                gateway_files.prepare(self.scripts, None)
            self.assertEqual(self.settings.read_text(), text)
            self.assertFalse(self.key.exists())

    def test_finds_the_gateway_from_the_repo_and_from_scripts(self):
        for folder in (self.scripts, self.scripts.parent):
            self.assertEqual(gateway_files.find(folder), self.scripts)
        with self.assertRaises(config.ConfigError):
            gateway_files.find(self.scripts / "secrets")


class SetupTest(Checkout, Base):
    def setUp(self):
        super().setUp()
        self.port = free_port()

    async def run_setup(self, *, server=None, server_key_file=None, answers=()):
        """Exit code, what was printed, and how many questions were asked."""
        left, out = list(answers), io.StringIO()
        with contextlib.redirect_stdout(out):
            code = await setup.run(self.scripts, server=server, server_key_file=server_key_file, port=self.port,
                                   ask=(lambda _: left.pop(0)) if answers else None)
        return code, out.getvalue(), len(answers) - len(left)

    async def test_first_answer_without_a_question(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 0, out)
        self.assertIn(f"hello from {f.port}", out)
        self.assertIn("Tiny-1.7B-Q4_0@me", out)
        self.assertIn(f"http://127.0.0.1:{self.port}/v1", out)
        self.assertNotIn(self.key.read_text().strip(), out)
        self.assertFalse(await discovery.port_open("127.0.0.1", self.port, 2))      # the trial gateway is gone

    async def test_asks_until_it_finds_a_server(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [9]}})
        code, out, asked = await self.run_setup(answers=["what?", str(free_port()), str(f.port)])
        self.assertEqual((code, asked), (0, 3), out)
        self.assertEqual(config.load()["local"]["engines"], [{"url": f.url}])

    async def test_a_given_address_is_saved_once(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [9]}})
        for _ in range(2):
            code, out, _ = await self.run_setup(server=str(f.port))
            self.assertEqual(code, 0, out)
        self.assertEqual(config.load()["local"]["engines"], [{"url": f.url}])

    async def test_writes_nothing_without_a_model(self):
        config.save({"local": {"ports": [9]}})
        before = config.config_path().read_text()
        for answers in ((), ("",)):
            code, out, _ = await self.run_setup(answers=answers)
            self.assertEqual(code, 1)
            self.assertIn("--server", out)
        self.assertEqual(config.config_path().read_text(), before)
        self.assertFalse(self.settings.exists() or self.key.exists())

    async def test_a_server_that_wants_a_key(self):
        f = await self.fake(fakes.openai_like("vllm", "m", key="secret"))
        config.save({"name": "me", "local": {"ports": [f.port]}})
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 1)
        self.assertIn(f"--server {f.url} --server-key-file", out)
        key_file = self.scripts.parent / "server.key"
        for text, want in (("wrong", 1), ("secret", 0)):
            key_file.write_text(text)
            code, out, _ = await self.run_setup(server=str(f.port), server_key_file=str(key_file))
            self.assertEqual(code, want, out)
        self.assertEqual(config.load()["local"]["engines"], [{"url": f.url, "api_key_file": str(key_file)}])

    async def test_says_what_the_model_server_answered(self):
        f = await self.fake(fakes.llamacpp())
        f.chat_status = 400
        config.save({"local": {"ports": [f.port]}})
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 1)
        self.assertIn("400", out)

    async def test_uses_a_gateway_that_already_runs(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        gw = gateway_files.prepare(self.scripts, self.port)
        async with gateway_files.running(gw):
            with mock.patch.object(gateway_files, "_start", side_effect=AssertionError("started twice")):
                code, out, _ = await self.run_setup()
            self.assertEqual(code, 0, out)
            self.assertTrue(await discovery.port_open("127.0.0.1", self.port, 2))      # and leaves it running

    async def test_waits_until_the_gateway_has_found_a_model(self):
        """It always lists `auto`, also before it has looked at the machine."""
        def listed(*names):
            return {"data": [{"id": n} for n in names]}
        gw = await self.fake(fakes.Fake({"/v1/models": listed("auto", "auto-fast")}, key="k"))
        async def find_one():
            await asyncio.sleep(0.5)
            gw.replies["/v1/models"] = listed("auto", "auto-fast", "m@me")
        finding = asyncio.create_task(find_one())
        async with gateway_files.running(gateway_files.Gateway(self.scripts, "127.0.0.1", gw.port, "k")):
            self.assertTrue(finding.done())

    async def test_port_of_another_program(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"local": {"ports": [f.port]}})
        self.port = f.port
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 1)
        self.assertIn("--port", out)


class CommandTest(Checkout, unittest.TestCase):
    def test_outside_the_repo_it_says_so(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["setup", "--gateway", str(self.scripts / "secrets")]), 1)
        self.assertIn("gateway.py", err.getvalue())

    def test_a_key_file_needs_its_server(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["setup", "--gateway", str(self.scripts), "--server-key-file", "k"]), 1)
        self.assertIn("--server", err.getvalue())

    def test_leaving_at_the_question(self):
        config.save({"local": {"ports": [9]}})
        for leave in (EOFError, KeyboardInterrupt):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch("sys.stdin.isatty", return_value=True), \
                    mock.patch("builtins.input", side_effect=leave):
                self.assertEqual(cli.main(["setup", "--gateway", str(self.scripts)]), 1)
            self.assertFalse(self.settings.exists())


if __name__ == "__main__":
    unittest.main()
