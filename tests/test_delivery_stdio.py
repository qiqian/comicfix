"""真实 stdio 拆批测试。仅使用临时目录、随机噪点和隔离的进度库。"""
from base64 import b64decode
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from comicfix import HOME, PROJECT, history
from comicfix.engine import Engine
from comicfix.ledger import Workspace
from comicfix.review_bridge import Bridge
from comicfix.vision import Decision
from PIL import Image


class StdioDeliveryTests(unittest.TestCase):
    def rpc(self, name, **kwargs):
        if name != "status":
            kwargs["scan_id"] = self.scan
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "comic_review_" + name, "arguments": kwargs}}
        line = json.dumps(req).encode() + b"\n"
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(self.script)],
                              input=line, cwd=self.script.parent, check=True,
                              capture_output=True, timeout=40)
        self.assertLess(len(proc.stdout), 1024 * 1024)
        result = json.loads(proc.stdout)["result"]
        self.assertFalse(result["isError"], result["content"][0]["text"])
        blocks = result["content"]
        state = json.loads(blocks[0]["text"])
        if name != "status":
            self.assertEqual(state["scan_id"], self.scan)
        if name != "next":
            self.assertEqual(len(blocks), 1)
        return state, blocks[1:]

    def test_split_across_clients_and_keep_manual_after_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            lib = Path(folder)
            state = lib / "漫画校正"
            self.script = state / "comic_review_mcp.py"
            (state / "comicfix").mkdir(parents=True)
            for src in (PROJECT / "comicfix").glob("*.py"):
                shutil.copyfile(src, state / "comicfix" / src.name)
            shutil.copyfile(PROJECT / self.script.name, self.script)
            book = lib / "日漫" / "测试.cbz"
            book.parent.mkdir()
            rng = Random(77)
            with ZipFile(book, "w") as z:
                for i in range(4):
                    buf = BytesIO()
                    Image.frombytes("L", (610, 850), rng.randbytes(610*850)).save(buf, format="BMP")
                    z.writestr(f"{i}.bmp", buf.getvalue())
            ws = Workspace(state, precheck=True)
            with ws.use() as db:
                ws.begin_scan()
                Engine(db, lib, None, lambda _: Decision(0, 0, .5, True)).process(book, apply=True)
                ws.end_scan()
            bridge = None
            if os.name == "nt":
                bridge = Bridge(ws, HOME, lib, lambda: None)
                bridge.start()
            try:
                if bridge:
                    self.assertTrue(bridge.ready.wait(8))
                    self.assertFalse(bridge.last_error)
                self.scan = self.rpc("status")[0]["scan_id"]
                pages = set()
                chunks = 0
                while len(pages) < 4:
                    state_now, data = self.rpc("next", limit=4)
                    self.assertGreater(len(data), 0)
                    self.assertEqual(state_now["sending"], len(data)//2)
                    tokens = []
                    for label, image in zip(data[::2], data[1::2], strict=True):
                        tokens.append(label["text"].removeprefix("token="))
                        jpg = b64decode(image["data"], validate=True)
                        self.assertNotIn(hash(jpg), pages)
                        pages.add(hash(jpg))
                        with Image.open(BytesIO(jpg)) as decoded:
                            decoded.load()
                            self.assertEqual(decoded.size, (610, 850))
                    ack, _ = self.rpc("received", tokens=tokens)
                    self.assertEqual((ack["received"], ack["sending"]), (len(tokens), 0))
                    answer, _ = self.rpc("submit", decisions=[
                        dict(token=t, decision="manual", reason="传输测试") for t in tokens])
                    self.assertEqual(answer["in_flight"], 0)
                    self.assertEqual(answer["manual"], len(pages))
                    chunks += 1
                self.assertGreater(chunks, 1)
            finally:
                if bridge:
                    bridge.stop()
                    bridge.join(8)
                    self.assertFalse(bridge.is_alive())
            final, _ = self.rpc("status")
            self.assertEqual((final["pending"], final["in_flight"], final["manual"]), (0, 0, 4))
            with ws.use() as db:
                self.assertEqual(history.count(db, "inbox"), 4)
