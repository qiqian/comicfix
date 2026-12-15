"""只使用临时书库检查「不操作」中的原图保留与配对否决。"""

from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, pairscan
from comicfix.ledger import Workspace, key, stamp
from comicfix.pages import Report
from comicfix.vision import digest


class NoopHistoryTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = Workspace(root / "state", precheck=True)
        self.db = self.enterContext(self.workspace.use())
        self.book = root / "日漫" / "测试.cbz"
        self.book.parent.mkdir()
        with ZipFile(self.book, "w") as z:
            for i in range(1, 8):
                with Image.new("RGB", (30+i, 50), (i, 20, 30)) as image, BytesIO() as buf:
                    image.save(buf, "PNG")
                    z.writestr(f"{i}.png", buf.getvalue())
        self.pair = dict(first="1.png", second="2.png", names=["2.png", "1.png"],
                         angles=[90, 270], vertical=True, score=.95, reason="试拼")

    def publish(self, pairs=(), review=None, rtl=False):
        sha = digest(self.book)
        self.db.finish(self.book, stamp(self.book), sha, "checked", Report(7, review=review or {}),
                       pairs=pairscan.Result(sha, rtl, "default", list(pairs)))

    def legacy(self, first="1.png", second="2.png"):
        with self.db.conn:
            self.db.conn.execute("INSERT INTO pair_rejections VALUES(?,?,?)", (key(self.book), first, second))

    def test_mixed_history_orders_by_decision_and_searches_both_members(self):
        ai = dict(self.pair, first="3.png", second="4.png", names=["3.png", "4.png"], angles=[0, 0])
        self.publish([self.pair, ai], review={"5.png": {}})
        ids = {r["name"]: r["id"] for r in history.records(self.db, "inbox")}
        with patch("comicfix.ledger.now", return_value="2026-12-14T01:00:00+00:00"):
            history.dismiss_pair(self.db, ids["1.png"])
        decided = "2026-12-14T02:00:00+00:00"
        with patch("comicfix.history.now", return_value=decided):
            history.accept(self.db, ids["5.png"])
        with self.db.conn, patch("comicfix.ledger.now", return_value="2026-12-14T03:00:00+00:00"):
            pairscan.dismiss(self.db, -ids["3.png"], ai=True, reason="两侧画框独立")
        self.legacy("6.png", "7.png")
        rows = history.records(self.db, "noop")
        self.assertEqual(history.count(self.db, "noop"), 4)
        self.assertEqual(history.count(self.db, "kept"), 1)
        self.assertEqual(history.count(self.db, "inbox"), 0)
        self.assertEqual([r["name"] for r in rows], ["3.png", "5.png", "1.png", "6.png"])
        self.assertEqual([r["source_label"] for r in rows], ["AI", "人工", "人工", ""])
        self.assertEqual(rows[0]["review_reason"], "两侧画框独立")
        self.assertEqual(rows[1]["id"], ids["5.png"])
        self.assertLess(rows[1]["id"], 0)
        self.assertEqual(rows[1]["time"], datetime.fromisoformat(decided).astimezone().strftime("%Y-%m-%d %H:%M"))
        self.assertEqual((rows[-1]["time"], rows[-1]["review_reason"]), ("", ""))
        self.assertEqual(history.records(self.db, "noop", limit=2, offset=1), rows[1:3])
        for pos, row in enumerate(rows):
            self.assertEqual(history.position(self.db, row["id"], "noop"), pos)
        for name in ("1.png", "2.PNG"):
            self.assertEqual(history.count(self.db, "noop", name), 1)
            self.assertEqual(history.records(self.db, "noop", name), [rows[2]])
            self.assertEqual(history.position(self.db, rows[2]["id"], "noop", name), 0)

    def test_queued_partner_turn_is_searchable_even_after_failure(self):
        self.publish([self.pair], review={"3.png": {}, "4.png": {}, "5.png": {}})
        self.legacy("6.png", "7.png")
        ids = {r["name"]: r["id"] for r in history.records(self.db, "inbox")}
        pair, = history.records(self.db, "inbox", "2.png")
        jobs.enqueue_pair_turn(self.db, pair, 90)
        history.accept(self.db, ids["3.png"])
        jobs.enqueue(self.db, ids["3.png"], 270, accept_after=True)
        jobs.enqueue(self.db, ids["4.png"], 180)  # 旧请求写回后还要确认。
        history.accept(self.db, ids["5.png"])
        self.assertEqual(history.count(self.db, "accepted"), 0)
        kept = history.records(self.db, "noop")
        self.assertEqual([r["name"] for r in kept], ["5.png", "6.png"])
        self.assertEqual(history.position(self.db, kept[1]["id"], "noop"), 1)
        for term in ("1.png", "2.png", "3.png"):
            self.assertEqual(history.count(self.db, "noop", term), 0)
            self.assertEqual(history.records(self.db, "noop", term), [])
        (turn,), total, full = history.accepted_page(self.db, " 2.PNG ")
        self.assertEqual((turn["name"], turn["angle"], total, full), ("2.png", 90, 1, 2))
        self.assertEqual(history.accepted_page(self.db, "1.png"), ([], 0, 2))
        first, total, full = history.accepted_page(self.db, "测试.cbz", limit=1)
        self.assertEqual((first[0]["name"], total, full), ("3.png", 2, 2))
        self.assertEqual(history.accepted_page(self.db, limit=1, focus=turn["id"])[0], first + [turn])
        jobs._fail(self.db, [{"id": turn["job_id"]}], "文件占用")
        failed = history.accepted_page(self.db, "2.png")[0][0]
        self.assertEqual(failed["error"], "文件占用")
        self.assertEqual(history.records(self.db, "noop"), kept)
        self.assertEqual(jobs.retry(self.db), 1)
        self.assertEqual(history.preview_row(self.db, failed), turn)

    def test_pair_preview_reads_unrotated_originals_and_reopens_one_manual_pair(self):
        self.publish([self.pair])
        item, = history.records(self.db, "inbox")
        history.dismiss_pair(self.db, item["id"])
        row, = history.records(self.db, "noop")
        self.assertIsInstance(row["id"], str)
        self.assertEqual((row["action"], row["name"], row["partner"]), ("rejected_pair", "1.png", "2.png"))
        self.assertEqual(row["display_names"], self.pair["names"])
        before = digest(self.book)
        first, second = history.comparison(history.preview_row(self.db, row), original=True)
        with first, second:
            self.assertEqual((first.size, second.size), ((32, 50), (31, 50)))
            self.assertEqual((first.getpixel((0, 0)), second.getpixel((0, 0))), ((2, 20, 30), (1, 20, 30)))
        history.reopen_rejected(self.workspace, row)
        self.assertEqual(history.count(self.db, "noop"), 0)
        reopened, = history.records(self.db, "inbox")
        self.assertEqual(reopened["review_stage"], "manual")
        for field in ("names", "angles", "vertical"):
            self.assertEqual(reopened["pair"][field], self.pair[field])
        self.assertEqual(digest(self.book), before)

    def test_legacy_pair_uses_reading_direction_and_no_trial_rotations(self):
        self.publish(rtl=True)
        self.legacy()
        row, = history.records(self.db, "noop")
        self.assertEqual(row["display_names"], ["2.png", "1.png"])
        history.reopen_rejected(self.workspace, row)
        reopened, = history.records(self.db, "inbox")
        pair = reopened["pair"]
        self.assertEqual((pair["names"], pair["angles"], pair["vertical"]), (row["display_names"], [0, 0], False))
        self.assertEqual(reopened["review_stage"], "manual")

    def test_reopen_refuses_changed_book(self):
        self.publish()
        self.legacy()
        row, = history.records(self.db, "noop")
        with ZipFile(self.book, "a") as z:
            z.comment = b"changed"
        with self.assertRaises(ValueError):
            history.reopen_rejected(self.workspace, row)
        self.assertEqual(history.count(self.db, "noop"), 1)
        self.assertEqual(history.count(self.db, "inbox"), 0)

    def test_reopen_refuses_repeated_spine_member(self):
        original, self.book = self.book, self.book.with_suffix(".epub")
        with ZipFile(original) as src, ZipFile(self.book, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for name in src.namelist():
                z.writestr(name, src.read(name))
            manifest = "".join(f'<item id="p{i}" href="{i}.png" media-type="image/png"/>' for i in range(1, 8))
            spine = "".join(f'<itemref idref="p{i}"/>' for i in (1, 2, 1, 3, 4, 5, 6, 7))
            z.writestr("book.opf", f"<package><manifest>{manifest}</manifest><spine>{spine}</spine></package>")
        self.publish()
        self.legacy()
        row, = history.records(self.db, "noop")
        with self.assertRaises(ValueError):
            history.reopen_rejected(self.workspace, row)
        self.assertEqual(history.count(self.db, "noop"), 1)
        self.assertEqual(history.count(self.db, "inbox"), 0)
