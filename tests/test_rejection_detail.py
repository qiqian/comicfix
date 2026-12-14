"""用临时书库验证配对否决详情，旧版三列记录不推断时间或来源。"""

from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, pairscan, precheck
from comicfix.ledger import Ledger, Workspace, key, stamp
from comicfix.pages import Report
from comicfix.vision import digest


class RejectionDetailTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = Workspace(self.root / "state", precheck=True)
        self.db = self.enterContext(self.workspace.use())
        self.book = self.root / "日漫" / "test.cbz"
        self.book.parent.mkdir()
        with ZipFile(self.book, "w") as z:
            for name, color in (("1.png", "red"), ("2.png", "blue")):
                with Image.new("RGB", (80, 120), color) as image, BytesIO() as buf:
                    image.save(buf, "PNG")
                    z.writestr(name, buf.getvalue())
        self.pair = dict(first="1.png", second="2.png", names=["2.png", "1.png"],
                         angles=[0, 0], vertical=False, score=.95, reason="模型给出的试拼依据")
        self.scan_id = self.call("status")["scan_id"]

    def call(self, method, **params):
        if method != "status":
            params["scan_id"] = self.scan_id
        return precheck.dispatch(self.workspace, self.root, method, params)

    def submit(self, decision, reason):
        sha = digest(self.book)
        self.db.finish(self.book, stamp(self.book), sha, "checked", Report(pages=2),
                       pairs=pairscan.Result(sha, True, "default", [self.pair]))
        item, = self.call("next")["items"]
        entry = dict(token=item["token"], layout="panels", join="none", decision=decision,
                     pair_clear=decision == "keep", reason=reason)
        self.assertEqual(self.call("submit", decisions=[entry])["submitted"], 1)
        return item["token"]

    def test_ai_reason_and_preview_survive_until_restore(self):
        with patch("comicfix.ledger.now", return_value="2026-12-14T01:02:03+00:00"):
            token = self.submit("keep", "两侧画框完整")
        row, = self.db.conn.execute("SELECT * FROM pair_rejection_details")
        self.assertEqual((row["path_key"], row["first"], row["second"]), (key(self.book), "1.png", "2.png"))
        self.assertEqual((row["ai"], row["reason"], row["decided_at"]), (1, "两侧画框完整", "2026-12-14T01:02:03+00:00"))
        self.assertEqual(json.loads(row["pair_info"]), self.pair)
        self.assertEqual(self.call("restore", tokens=[token])["restored"], 1)
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM pair_rejection_details").fetchone())
        question, = history.records(self.db, "inbox")
        history.dismiss_pair(self.db, question["id"])
        new, = self.db.conn.execute("SELECT * FROM pair_rejection_details")
        self.assertGreater(new["id"], row["id"])
        self.assertEqual((new["ai"], new["reason"]), (0, ""))

    def test_manual_dismissal_does_not_adopt_previous_ai_or_model_reason(self):
        self.pair.update(angles=[90, 270], vertical=True)
        self.submit("manual", "请核对接缝")
        question, = history.records(self.db, "inbox")
        with patch("comicfix.ledger.now", return_value="2026-12-14T02:03:04+00:00"):
            history.dismiss_pair(self.db, question["id"])
        row, = self.db.conn.execute("SELECT * FROM pair_rejection_details")
        self.assertEqual((row["ai"], row["reason"], row["decided_at"]), (0, "", "2026-12-14T02:03:04+00:00"))
        self.assertEqual(json.loads(row["pair_info"]), self.pair)
        with self.db.conn:
            pairscan.invalidate_page(self.db.conn, key(self.book), "2.png")
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM pair_rejection_details").fetchone())

    def test_opening_legacy_database_preserves_rejections_without_inventing_details(self):
        path = self.root / "legacy.sqlite3"
        conn = sqlite3.connect(path)
        try:
            conn.executescript("""CREATE TABLE pair_rejections(
                path_key TEXT NOT NULL, first TEXT NOT NULL, second TEXT NOT NULL,
                PRIMARY KEY(path_key,first,second));
                INSERT INTO pair_rejections VALUES('old','a.png','b.png');""")
        finally:
            conn.close()
        old = Ledger(path)
        self.addCleanup(old.close)
        row, = old.conn.execute("SELECT * FROM pair_rejections")
        self.assertEqual(tuple(row), ("old", "a.png", "b.png"))
        self.assertFalse(old.conn.execute("SELECT 1 FROM pair_rejection_details").fetchone())
