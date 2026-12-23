"""`gvs5h-router setup`: from a running model server to a first answer through the real gateway."""

import asyncio
import contextlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestServer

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

    def test_an_address_with_a_key_in_it_is_refused_and_not_repeated(self):
        for typed in ("http://box:1/?key=hunter2", "http://me:hunter2@box:1", "box:1#hunter2", "http://box:port/hunter2"):
            with self.assertRaises(config.ConfigError) as caught:
                setup.server_url(typed)
            self.assertNotIn("hunter2", str(caught.exception))

    def test_the_command_fits_the_shell(self):
        with mock.patch.object(setup, "Path", PurePosixPath), mock.patch.object(setup.os, "name", "posix"):
            self.assertEqual(setup._command(PurePosixPath("/my repo/python"), PurePosixPath("/r/gateway.py")), "'/my repo/python' /r/gateway.py")
        bash = [PureWindowsPath(r"C:\r\python.exe"), PureWindowsPath(r"C:\my repo\gateway.py")]
        with mock.patch.object(setup, "Path", PureWindowsPath), mock.patch.object(setup.os, "name", "nt"):
            with mock.patch.dict(os.environ, {"MSYSTEM": "MINGW64"}):
                self.assertEqual(setup._command(*bash), "C:/r/python.exe 'C:/my repo/gateway.py'")
            with mock.patch.dict(os.environ):
                os.environ.pop("MSYSTEM", None)
                self.assertEqual(setup._command(*bash), r'C:\r\python.exe "C:\my repo\gateway.py"')
                self.assertIn("put & in front", setup._command(*reversed(bash)))


class GatewayFilesTest(Checkout, unittest.IsolatedAsyncioTestCase):
    async def test_new_settings_stay_on_this_computer(self):
        plan = gateway_files.Plan(self.scripts, 8123)
        plan.write()
        self.assertEqual(json.loads(self.settings.read_text()), {"only_added_machines": True, "host": "127.0.0.1", "port": 8123})
        self.assertEqual(plan.gateway.url, "http://127.0.0.1:8123")
        self.assertEqual(self.key.read_text().strip(), plan.gateway.key)
        self.assertGreater(len(plan.gateway.key), 30)
        if os.name == "posix":
            self.assertEqual(self.key.stat().st_mode & 0o77, 0)

    async def test_a_second_run_changes_nothing(self):
        self.settings.write_text('{"only_added_machines": true, "port": 8123, "loop_guard": false}')
        before = self.settings.read_text()
        plan = gateway_files.Plan(self.scripts, None)
        plan.write()
        first = plan.gateway
        plan.write()
        self.assertEqual(plan.gateway, first)
        self.assertEqual(self.settings.read_text(), before)                 # also without a host, that means every address
        self.assertEqual(first.url, "http://127.0.0.1:8123")

    async def test_settings_that_cannot_work_are_left_as_they_are(self):
        for text, port in (('{"only_added_machines": true, "port": "oops"}', None), ('{"only_added_machines": true, "port": null}', None),
                           ('{"only_added_machines": true, "port": "oops"}', 8123), ('{"only_added_machines": true, "port": true}', None),
                           ('{"only_added_machines": true, "host": 5}', None), ('{"only_added_machines": true}', 70000),
                           ('{"only_added_machines": true}', 0)):
            self.settings.write_text(text)
            with self.assertRaises(config.ConfigError, msg=text):
                gateway_files.Plan(self.scripts, port).write()
            self.assertEqual(self.settings.read_text(), text)
            self.assertFalse(self.key.exists())

    @unittest.skipIf(os.name != "posix", "no such permissions")
    async def test_keys_that_others_could_read_become_private(self):
        config.write_private(config.key_path(), "c\n")
        config.write_private(self.key, "g\n")
        for path in (config.key_path(), self.key):
            path.chmod(0o644)
        config.ensure_key()
        gateway_files.Plan(self.scripts, None).write()
        for path, text in ((config.key_path(), "c\n"), (self.key, "g\n")):
            self.assertEqual((path.stat().st_mode & 0o777, path.read_text()), (0o600, text))

    async def test_leaves_other_gateways_alone(self):
        for text in ('{"strata_url": "http://box:8081"}', "not json", "[]"):
            self.settings.write_text(text)
            with self.assertRaises(config.ConfigError):
                gateway_files.Plan(self.scripts, None).write()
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
        trial = free_port()
        self.enterContext(mock.patch.object(gateway_files, "_free_port", return_value=trial))
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 0, out)
        self.assertIn(f"hello from {f.port}", out)
        self.assertIn("Tiny-1.7B-Q4_0@me", out)
        self.assertIn(f"http://127.0.0.1:{self.port}/v1", out)
        self.assertNotIn(self.key.read_text().strip(), out)
        self.assertFalse(await discovery.port_open("127.0.0.1", trial, 2))      # the trial gateway is gone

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

    async def test_a_gateway_that_already_runs_is_left_alone(self):
        """It may still know an older server or key, so its answer would say nothing about the new settings."""
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        self.settings.write_text(json.dumps({"only_added_machines": True, "port": self.port}))
        self.key.parent.mkdir()
        self.key.write_text("k")
        gw = await self.fake(self.gateway({"data": [{"id": "auto"}, {"id": "Tiny-1.7B-Q4_0@me"}]}), port=self.port)
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 0, out)
        self.assertIn("already running", out)
        self.assertNotIn("Start the gateway", out)
        self.assertEqual(gw.seen, [])
        self.assertIn(f"hello from {f.port}", out)

    async def test_waits_until_the_gateway_has_found_the_model(self):
        """It lists `auto` before it has looked at the machine."""
        def listed(*names):
            return {"data": [{"id": n} for n in names]}
        gw = await self.fake(self.gateway(listed("auto", "old@me")))
        async def find_one():
            await asyncio.sleep(0.5)
            gw.replies["/v1/models"] = listed("auto", "old@me", "new@me")
        finding = asyncio.create_task(find_one())
        await gateway_files._wait_for(gateway_files.Gateway(self.scripts, "127.0.0.1", gw.port, "k"), "new@me",
                                      mock.Mock(returncode=None), self.scripts)
        self.assertTrue(finding.done())

    async def test_nothing_changes_when_the_gateway_cannot_start_or_gets_no_answer(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        cluster = config.config_path().read_text()
        for text, status, why in (('{"only_added_machines": true, "hold_max_hours": "oops"}', 200, "stopped"),
                                  ('{"only_added_machines": true}', 400, "400")):
            f.chat_status = status
            self.settings.write_text(text)
            code, out, _ = await self.run_setup(server=str(f.port))
            self.assertEqual(code, 1, out)
            self.assertIn("Nothing was changed", out)
            self.assertIn(why, out)
            self.assertEqual((self.settings.read_text(), config.config_path().read_text()), (text, cluster))
            self.assertFalse(self.key.exists() or config.key_path().exists())

    async def test_an_edit_while_it_waits_for_the_answer_stays_and_stops_it(self):
        """The new settings were not tried, so it must not say that they work."""
        f = await self.fake(fakes.llamacpp())
        edited = {self.settings: '{"only_added_machines": true, "hold_max_hours": "oops"}', config.config_path(): '{"scan_local": false}'}
        for path, text in edited.items():
            config.save({"name": "me", "local": {"ports": [f.port]}})
            self.settings.write_text('{"only_added_machines": true}')
            async def ask(*_, path=path, text=text):
                path.write_text(text)
                return "hello"
            with mock.patch.object(gateway_files, "ask", ask):
                code, out, _ = await self.run_setup(server=str(f.port))
            self.assertEqual(code, 1, out)
            self.assertIn("Run this again", out)
            self.assertEqual(path.read_text(), text)
            self.assertFalse(self.key.exists() or config.key_path().exists())

    async def test_what_changes_while_the_answer_is_printed_counts_too(self):
        """A paused terminal holds the print for as long as it is paused."""
        f = await self.fake(fakes.llamacpp())
        edit = '{"never": ["phone"]}'
        taken = socket.socket()
        self.addCleanup(taken.close)
        for change, why in ((lambda: config.config_path().write_text(edit), "Run this again"),
                            (lambda: taken.bind(("127.0.0.1", self.port)), "cannot listen")):
            config.save({"name": "me", "local": {"ports": [f.port]}})
            answer = mock.MagicMock()
            answer.__str__.side_effect = lambda change=change: (change(), "hello")[1]
            with mock.patch.object(gateway_files, "ask", mock.AsyncMock(return_value=answer)):
                try:
                    code, out, _ = await self.run_setup(server=str(f.port))
                except config.ConfigError as e:
                    code, out = 1, str(e)
            self.assertEqual(code, 1, out)
            self.assertIn(why, out)
            self.assertFalse(self.settings.exists() or self.key.exists() or config.key_path().exists())
            self.assertNotIn("It works", out)

    async def test_an_address_the_gateway_cannot_listen_on(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        taken = socket.socket()                              # bound, but nobody listens, so a connection to it fails
        self.addCleanup(taken.close)
        taken.bind(("127.0.0.1", 0))
        for host, port in (("192.0.2.1", self.port), ("no such host", self.port), ("a" * 80, self.port), ("127.0.0.1", taken.getsockname()[1])):
            self.port, text = port, json.dumps({"only_added_machines": True, "host": host})
            self.settings.write_text(text)
            with self.assertRaisesRegex(config.ConfigError, "cannot listen", msg=host):
                await self.run_setup()
            self.assertEqual(self.settings.read_text(), text)

    async def test_a_port_that_is_taken_during_the_answer(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        async def ask(*_):
            await self.fake(fakes.Fake({}), port=self.port)
            return "hello"
        with mock.patch.object(gateway_files, "ask", ask), self.assertRaisesRegex(config.ConfigError, "--port"):
            await self.run_setup()
        self.assertFalse(self.settings.exists() or self.key.exists())

    @staticmethod
    def gateway(models):
        return fakes.Fake({"/health": {"status": "ok", "tier_4090": "off"}, "/v1/models": models}, key="k")

    async def test_another_program_on_the_port_never_gets_the_key(self):
        config.save({"local": {"ports": [(await self.fake(fakes.llamacpp())).port]}})
        for other in (fakes.llamacpp(), fakes.Fake({"/health": {"status": "ok"}}, key="else"), fakes.Fake({"/health": (302, {})})):
            await self.fake(other)
            self.port = other.port
            with self.assertRaisesRegex(config.ConfigError, "--port"):
                await self.run_setup()
            self.assertEqual(other.keys, {None})
            self.assertFalse(self.settings.exists() or self.key.exists())

    async def test_a_redirect_does_not_take_the_key_along(self):
        thief = await self.fake(self.gateway({"data": [{"id": "auto"}]}))
        async def redirect(request):
            if request.path == "/health":
                return web.json_response({"tier_4090": "off"})
            raise web.HTTPTemporaryRedirect(thief.url + request.path)
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", redirect)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        with self.assertRaises(config.ConfigError):
            await gateway_files.is_running(gateway_files.Gateway(self.scripts, "127.0.0.1", server.port, "k"))
        self.assertEqual(thief.paths, [])

    async def test_the_answer_comes_from_this_machine(self):
        """`auto` could pick a stronger model on another machine that was added earlier."""
        here, there = await self.fake(fakes.llamacpp()), await self.fake(fakes.ollama({"big:72b": {"params": "72B"}}, {"big:72b": 8192}))
        config.save({"name": "me", "local": {"ports": [here.port]}, "nodes": {"other": {"engines": [{"url": there.url}]}}})
        code, out, _ = await self.run_setup()
        self.assertEqual(code, 0, out)
        self.assertIn(f"hello from {here.port}", out)
        self.assertEqual(there.paths, [])                    # not even to see what it has
        self.assertEqual(list(config.load()["nodes"]), ["other"])

    async def test_says_so_when_this_machine_is_left_out(self):
        config.save({"scan_local": False})
        with self.assertRaisesRegex(config.ConfigError, "scan_local"):
            await self.run_setup()

    async def test_the_key_of_one_address_is_not_sent_to_the_next(self):
        first, second = [await self.fake(fakes.openai_like("vllm", "m", key=k)) for k in ("right", "wrong")]
        key_file = self.scripts.parent / "server.key"
        key_file.write_text("wrong")
        config.save({"local": {"ports": [9]}})
        code, out, _ = await self.run_setup(server=str(first.port), server_key_file=str(key_file), answers=[str(second.port), ""])
        self.assertEqual(code, 1, out)
        self.assertEqual((first.keys, second.keys), ({"Bearer wrong"}, {None}))
        self.assertNotIn("engines", config.load()["local"])

    async def test_another_model_does_not_hide_that_the_named_server_failed(self):
        open_one, locked = await self.fake(fakes.llamacpp()), await self.fake(fakes.openai_like("vllm", "m", key="right"))
        good, bad = self.scripts.parent / "good.key", self.scripts.parent / "bad.key"
        good.write_text("right")
        bad.write_text("wrong")
        config.save({"name": "me", "local": {"ports": [open_one.port], "engines": [{"url": locked.url, "api_key_file": str(good)}]}})
        before = config.load()
        code, out, _ = await self.run_setup(server=str(locked.port), server_key_file=str(bad))
        self.assertEqual(code, 1, out)
        self.assertEqual(config.load(), before)
        code, out, _ = await self.run_setup(server=str(locked.port))
        self.assertEqual(code, 0, out)
        self.assertTrue(locked.seen)
        self.assertEqual(open_one.seen, [])

    async def test_a_key_file_that_cannot_be_read_is_an_error(self):
        f = await self.fake(fakes.llamacpp())
        empty = self.scripts.parent / "empty.key"
        empty.write_text("\n")
        other = self.scripts.parent / "utf16.key"
        other.write_text("key", encoding="utf-16")
        for path, error in ((empty, config.ConfigError), (other, config.ConfigError), (self.scripts / "none.key", OSError)):
            with self.assertRaises(error):
                await self.run_setup(server=str(f.port), server_key_file=str(path))
        self.assertFalse(config.config_path().exists())

    async def test_asks_nothing_when_the_gateway_cannot_be_set_up(self):
        config.save({"local": {"ports": [9]}})
        self.settings.write_text("not json")
        with self.assertRaises(config.ConfigError):
            await self.run_setup(answers=["9"])

    async def test_a_server_that_still_loads(self):
        eng = mock.Mock(url="http://box:1", engine="llama.cpp", state="loading", note="")
        self.assertIn("still loading", setup._why_none([eng]))

    async def test_a_gateway_that_does_not_stop_is_killed(self):
        stubborn = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(60)",
            stdout=asyncio.subprocess.PIPE)
        await stubborn.stdout.readline()
        with mock.patch.object(gateway_files, "STOP_S", 0.2):
            await gateway_files._stop(stubborn)
        self.assertIsNotNone(stubborn.returncode)

    @unittest.skipIf(os.name != "posix", "no SIGTERM")
    async def test_nothing_stays_behind_when_setup_is_ended(self):
        f = await self.fake(fakes.llamacpp())
        f.hangs = ("/v1/chat/completions",)
        config.save({"name": "me", "local": {"ports": [f.port]}})
        trial = free_port()
        program = ("import sys; from gvs5h_router import cli, gateway_files; gateway_files._free_port = lambda: int(sys.argv[1]); "
                   "sys.exit(cli.main(sys.argv[2:]))")
        running = await asyncio.create_subprocess_exec(
            sys.executable, "-c", program, str(trial), "setup", "--gateway", str(self.scripts), "--port", str(self.port),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        while "/v1/chat/completions" not in f.paths:
            await asyncio.sleep(0.1)
        self.assertTrue(await discovery.port_open("127.0.0.1", trial, 2))
        running.terminate()
        out, _ = await asyncio.wait_for(running.communicate(), 20)
        self.assertEqual(running.returncode, 1, out)
        self.assertIn(b"Stopped.", out)
        self.assertNotIn(b"Traceback", out)
        self.assertFalse(await discovery.port_open("127.0.0.1", trial, 2))

    async def test_settings_changed_during_the_question_stay(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [9]}})
        def answer(_):
            config.save({**config.load(), "never": ["phone"], "models": {"m": {"tier": 2}}})
            return str(f.port)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(await setup.run(self.scripts, port=self.port, ask=answer), 0)
        self.assertEqual((config.load()["never"], config.load()["models"]), (["phone"], {"m": {"tier": 2}}))

    async def test_an_answer_without_text_is_no_success(self):
        f = await self.fake(fakes.llamacpp())
        config.save({"name": "me", "local": {"ports": [f.port]}})
        for text in ("{}", "[]", "null", "no json", '{"choices": []}', '{"choices": [{"message": null}]}',
                     '{"choices": [{"message": {"content": null}}]}', '{"choices": [{"message": {"content": "  "}}]}',
                     '{"choices": [{"message": {"content": {"a": 1}}}]}'):
            self.assertEqual(gateway_files._answer(text), "", text)
        with mock.patch.object(gateway_files, "_answer", return_value=""):
            code, out, _ = await self.run_setup()
        self.assertEqual(code, 1)
        self.assertNotIn("It works", out)

    async def test_a_model_list_of_another_shape_has_no_models(self):
        gw = await self.fake(self.gateway(None))
        for listed in ({}, [], {"data": None}, {"data": "auto"}, {"data": ["auto", None, {"id": None}]}):
            gw.replies["/v1/models"] = listed
            self.assertNotIn("auto", await gateway_files._models(gateway_files.Gateway(self.scripts, "127.0.0.1", gw.port, "k")), listed)

    async def test_an_error_does_not_show_a_key(self):
        gw = await self.fake(self.gateway({}))
        gw.chat_status = 400
        model = mock.Mock(id="m@me", api_key="no")          # the fake's error says "no"
        with self.assertRaises(gateway_files.GatewayError) as caught:
            await gateway_files.ask(gateway_files.Gateway(self.scripts, "127.0.0.1", gw.port, "k"), model, "hi")
        self.assertIn("(key)", str(caught.exception))
        self.assertNotIn('"no"', str(caught.exception))

    async def test_paths_in_the_settings_count_from_the_current_folder(self):
        f = await self.fake(fakes.openai_like("vllm", "m", key="secret"))
        folder = self.scripts.parent
        (folder / "server.key").write_text("secret")
        before = os.getcwd()
        os.chdir(folder)
        self.addCleanup(os.chdir, before)
        with mock.patch.dict(os.environ, {"GVS5H_ROUTER_HOME": "home"}):
            config.save({"name": "me", "local": {"ports": [9], "engines": [{"url": f.url, "api_key_file": "server.key"}]}})
            code, out, _ = await self.run_setup()
        self.assertEqual(code, 0, out)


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
