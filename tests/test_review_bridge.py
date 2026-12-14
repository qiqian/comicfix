"""在隔离的登记库里测试真实命名管道，窗口不启动 Tk，也不读取用户漫画。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from multiprocessing import AuthenticationError, connection
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, get_ident
import unittest
from unittest.mock import patch

from comicfix import review_bridge as bridge
from comicfix.ledger import Workspace


class Sandbox(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.state = self.root / "校正"
        self.home = self.root / "home"
        self.library = self.root / "library"
        self.args = dict(state=self.state, home=self.home, library=self.library)
        self.calls = []
        self.stack.enter_context(patch.object(bridge, "_dispatch", self.fake))

    def fake(self, workspace, library, method, params):
        with workspace.use() as db:
            self.calls.append((workspace, library, db, get_ident()))
            return {"method": method, "params": params}


class BridgeTests(Sandbox):
    def test_direct_and_stale(self):
        path = bridge._descriptor(self.home, self.state)
        self.home.mkdir()
        for content in (None, "{", '{"session":"../../x","key":3}',
                        json.dumps({"session": "a" * 32, "key": "b" * 64})):
            if content:
                path.write_text(content)
            self.assertEqual(bridge.request("status", {}, **self.args)["method"], "status")
            ws, library, _, ident = self.calls[-1]
            self.assertEqual((ws.state, library, ident), (self.state, self.library, get_ident()))
            with Workspace(self.state).use():
                pass  # 直连结束就释放单写者锁。

    def test_reject_before_open(self):
        for method, params in (("unknown", {}), ("status", []), ("next", {"path": "x"}),
                               ("restore", {"state": "x"}), ("correct", {"path": "x"}),
                               ("reopen_pair", {"library": "x"}),
                               ("status", {"bad": object()}),
                               ("submit", {"body": "x" * bridge._MAX_REQUEST})):
            with self.assertRaises(ValueError):
                bridge.request(method, params, **self.args)
        self.assertFalse(self.calls)
        self.assertFalse(self.state.exists())

    def test_direct_error_releases_lock(self):
        with patch.object(bridge, "_dispatch", side_effect=OSError("书库不可用")):
            with self.assertRaisesRegex(RuntimeError, "书库不可用"):
                bridge.request("next", {}, **self.args)
        with patch.object(bridge, "_dispatch", return_value={"thumb": "x" * 200}), \
                patch.object(bridge, "_MAX_REPLY", 128):
            with self.assertRaisesRegex(ValueError, "过大"):
                bridge.request("next", {}, **self.args)
        with Workspace(self.state).use():
            pass

    def test_old_window(self):
        with Workspace(self.state).use():
            with self.assertRaisesRegex(RuntimeError, "重新打开"):
                bridge.request("status", {}, **self.args)
        self.assertFalse(self.calls)


@unittest.skipUnless(os.name == "nt", "Windows 命名管道")
class PipeTests(Sandbox):
    def start(self, state=None):
        ws = Workspace(state or self.state)
        db = self.stack.enter_context(ws.use())
        changed = Event()
        server = bridge.Bridge(ws, self.home, self.library, changed.set)
        server.start()
        self.stack.callback(self.stop, server)
        self.assertTrue(server.ready.wait(3))
        self.assertFalse(server.last_error)
        return server, db, changed

    def stop(self, server):
        server.stop()
        server.join(3)
        self.assertFalse(server.is_alive())
        self.assertFalse(server.last_error)
        self.assertFalse(server.path.exists())

    def test_shares_windows_workspace_and_ignores_client_library(self):
        server, db, changed = self.start()
        args = dict(self.args, library=self.root / "unexpected")
        bridge.request("status", {}, **args)
        self.assertFalse(changed.is_set())
        for method in ("next", "received", "submit", "restore", "correct", "reopen_pair"):
            changed.clear()
            params = {"text": "原图"}
            self.assertEqual(bridge.request(method, params, **args)["params"], params)
            self.assertTrue(changed.is_set())
        self.assertEqual(self.calls, [(server.workspace, self.library, db, server.ident)] * 7)

    def test_separate_process(self):
        server, db, _ = self.start()
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c",
             "import sys, json; from comicfix.review_bridge import request; "
             "print(json.dumps(request('status', {}, **json.loads(sys.argv[1]))))",
             json.dumps(self.args, default=str)], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, encoding="utf-8", timeout=12, creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["method"], "status")
        self.assertEqual(self.calls, [(server.workspace, self.library, db, server.ident)])

    def test_parallel_clients_and_multiple_windows(self):
        first, db1, _ = self.start()
        second, db2, _ = self.start(self.root / "other")
        self.assertNotEqual(first.path, second.path)
        args = [self.args, dict(self.args, state=second.workspace.state)] * 6
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda a: bridge.request("status", {}, **a), args))
        self.assertEqual(len(replies), len(args))
        self.assertCountEqual([row[2] for row in self.calls], [db1, db2] * 6)

    def test_bad_messages_do_not_kill_listener(self):
        server, _, _ = self.start()
        address, secret = bridge._discover(server.path)
        with bridge._connect(address) as pipe:
            with self.assertRaises((AuthenticationError, EOFError, OSError)):
                connection.answer_challenge(pipe, b"bad key")
        for payload in (b"{", b"x" * (bridge._MAX_REQUEST + 1),
                        b'{"method":"status","params":{},"library":"x"}',
                        b'{"method":"status","params":{"state":"x"}}'):
            with connection.Client(address, family="AF_PIPE", authkey=secret) as pipe:
                pipe.send_bytes(payload)
                try:
                    self.assertTrue(pipe.poll(3))
                    self.assertIn("error", json.loads(pipe.recv_bytes(1024)))
                except (EOFError, OSError):
                    self.assertGreater(len(payload), bridge._MAX_REQUEST)
        bridge.request("status", {}, **self.args)
        self.assertEqual(len(self.calls), 1)

    def test_large_reply_and_errors(self):
        self.start()
        result = {"image": "x" * 1024**2}
        with patch.object(bridge, "_dispatch", return_value=result):
            self.assertEqual(bridge.request("next", {}, **self.args), result)
            with patch.object(bridge, "_MAX_REPLY", 4096):
                with self.assertRaisesRegex(ValueError, "过大"):
                    bridge.request("next", {}, **self.args)
        with patch.object(bridge, "_dispatch", side_effect=ValueError("已由窗口处理")):
            with self.assertRaisesRegex(ValueError, "已由窗口处理"):
                bridge.request("submit", {}, **self.args)
        self.assertEqual(bridge.request("status", {}, **self.args)["method"], "status")

    def test_shutdown_with_idle_client(self):
        server, _, _ = self.start()
        address, _ = bridge._discover(server.path)
        with bridge._connect(address) as pipe:
            self.assertTrue(pipe.poll(2))
            self.stop(server)
        self.assertFalse(self.calls)

    def test_nonreading_client_does_not_hang_window(self):
        server, _, changed = self.start()
        address, secret = bridge._discover(server.path)
        with patch.object(bridge, "_SEND_TIMEOUT", .2), \
                patch.object(bridge, "_dispatch", return_value={"image": "x" * 1024**2}), \
                connection.Client(address, family="AF_PIPE", authkey=secret) as pipe:
            pipe.send_bytes(b'{"method":"next","params":{}}')
            self.assertTrue(changed.wait(2))
            self.stop(server)

    def test_no_retry_after_submit(self):
        self.start()
        send = bridge._Channel.send_bytes

        def lose_reply(channel, data):
            if data.startswith(b'{"result"'):
                raise EOFError
            return send(channel, data)

        with patch.object(bridge._Channel, "send_bytes", lose_reply):
            with self.assertRaisesRegex(RuntimeError, "查询最新状态"):
                bridge.request("submit", {}, **self.args)
        self.assertEqual(len(self.calls), 1)
