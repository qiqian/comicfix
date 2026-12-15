"""只在临时目录中验证合并、断点恢复及历史重建。"""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, precheck
from comicfix.engine import Engine
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.spread import render_join
from comicfix.viewer import page_names
from comicfix.vision import Decision, digest


class JoinTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = Workspace(self.root / "state", precheck=True)
        self.book = self.root / "日漫" / "拼接.cbz"
        self.book.parent.mkdir()
        self.names = [f"{i}.png" for i in (1, 2, 10, 11, 12)]
        self.images = {}
        with ZipFile(self.book, "w") as z:
            z.comment = b"test"
            for i, name in enumerate(reversed(self.names)):
                im = Image.new("RGB", (10+i, 21-i), (100+i, 200, 100))
                im.putpixel((i, 0), (1, 2, 3))
                self.images[name] = im
                buf = BytesIO()
                im.save(buf, "PNG")
                z.writestr(name, buf.getvalue())
            z.writestr("ComicInfo.xml", "<ComicInfo><PageCount>5</PageCount><Pages>" +
                       "".join(f'<Page Image="{i}" ImageWidth="12"/>' for i in range(5)) +
                       "</Pages></ComicInfo>")
            z.writestr("readme.txt", b"unchanged")
        with self.workspace.use() as db:
            self.engine(db).process(self.book, apply=True)
            self.ids = {row["name"]: row["id"] for row in history.records(db, "inbox")}
        self.original = digest(self.book)

    def engine(self, db):
        return Engine(db, self.root, None, lambda im: Decision(0, 90, .5, True))

    def spec(self, a="10.png", b="2.png", vertical=False):
        return {"names": [a, b], "angles": [90, 180], "vertical": vertical, "stamp": stamp(self.book)}

    def batch(self, db):
        return [dict(x) for x in db.conn.execute("SELECT * FROM repair_queue ORDER BY id")]

    def drain(self, db):
        worker = jobs.RepairWorker(self.workspace, self.root, self.root, lambda: None)
        worker._first = None
        worker._drain(db)

    def check_originals(self, row):
        a, b, result = history.join_comparison(row)
        for im, name in zip((a,b), ("2.png", "10.png")):
            self.assertEqual(im.size, self.images[name].size)
            self.assertEqual(im.tobytes(), self.images[name].tobytes())
        return result

    def test_two_page_claim_reopen_no_other_pages_rewritten(self):
        with self.workspace.use() as db:
            scan = precheck._status(db, self.workspace)["scan_id"]
            tokens = precheck._next(db, self.workspace, self.root, scan, 5)["items"]
            spec = self.spec()
            with patch.object(Path, "stat", side_effect=AssertionError("确认入队不读取原书")):
                jobs.enqueue_join(db, self.ids["10.png"], spec)
            self.assertEqual(history.count(db, "inbox"), 3)
            self.assertEqual(jobs.status(db), (1, 0, ""))
            for name in spec["names"]:
                with self.assertRaises(ValueError):
                    history.accept(db, self.ids[name])
                with self.assertRaises(ValueError):
                    jobs.enqueue(db, self.ids[name], 90)
            with self.assertRaises(ValueError):
                jobs.enqueue_join(db, self.ids["1.png"], self.spec("1.png", "2.png"))
            reply = precheck._submit(db, self.workspace, self.root, scan,
                                     [dict(token=t["token"], decision="manual", reason="需要人工判断") for t in tokens])
            self.assertEqual((reply["submitted"], reply["stale"]), (3, 2))
            self.assertEqual(digest(self.book), self.original)
        with self.workspace.use() as db:
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "inbox"), 3)
            self.assertEqual(history.count(db, "joined", "10.png"), 1)
            row, = history.records(db, "accepted", "10.png")
            self.assertEqual(row["name"], "2.png")
            self.assertEqual(history.position(db, row["id"], "joined"), 0)
            self.assertEqual(history.records(db, "joined"), [row])
            details = json.loads(row["join_info"])
            self.assertEqual(details["positions"], [3, 2])
            self.assertEqual(details["sizes"], [[12, 19], [13, 18]])
            self.assertEqual(details["boxes"], [[0, 3, 19, 15], [19, 0, 32, 18]])
            self.assertEqual(details["output_size"], [32, 18])
            result = self.check_originals(row)
            self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(result.size, (32, 18))
            self.assertEqual(db.details(self.book, stamp(self.book))["pages"], 4)
            self.assertNotIn("10.png", db.details(self.book, stamp(self.book))["report"])
            self.assertEqual(self.engine(db).process(self.book, apply=True).action, "skipped")
            self.assertEqual(page_names(self.book), ["1.png", "2.png", "11.png", "12.png"])
            with ZipFile(self.book) as z:
                self.assertEqual(z.read("readme.txt"), b"unchanged")
                self.assertEqual(z.comment, b"test")
                self.assertNotIn("10.png", z.namelist())
                self.assertEqual(len(z.namelist()), 6)
                self.assertEqual(ET.fromstring(z.read("ComicInfo.xml")).findtext("PageCount"), "4")
            self.assertFalse((self.workspace.state / "原件备份").exists())
            self.assertFalse(list((self.root / "work").iterdir()))

    def test_mixed_rotation_join_queue_multiple_pairs_and_history(self):
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids["1.png"], 90)
            jobs.enqueue_join(db, self.ids["2.png"], self.spec(vertical=True))
            jobs.enqueue_join(db, self.ids["12.png"], self.spec("11.png", "12.png"))
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "joined"), 2)
            self.assertEqual(history.count(db, "inbox"), 1)
            row, = history.records(db, "joined", "10.png")
            self.assertEqual(self.check_originals(row).size, (19, 30))
            with self.assertRaises(ValueError):
                jobs.enqueue_join(db, row["id"], self.spec("1.png", "2.png"))
            prior, = history.records(db, "pending")
            jobs.enqueue(db, prior["id"], 0, accept_after=True)
            jobs.enqueue(db, row["id"], 270, accept_after=True)
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            restored, = history.records(db, "joined", "10.png")
            self.assertEqual(restored["current_total"], 270)
            self.assertEqual(self.check_originals(restored).size, (19, 30))

    def test_shifted_join_no_question_preserves_anchor_and_queued_pairs(self):
        with self.workspace.use() as db:
            # 仅 10.png 是待办。两侧各有一对未标记的相邻图。
            anchor = "10.png"
            with db.conn:
                db.conn.execute("DELETE FROM questions WHERE name<>?", (anchor,))
            row, = history.records(db, "inbox")
            left, right = self.spec("2.png", "1.png"), self.spec("11.png", "12.png", True)
            with patch.object(Path, "stat", side_effect=AssertionError("入队不读书")):
                jobs.enqueue_neighbor_join(db, self.book, "2.png", left)
                jobs.enqueue_neighbor_join(db, self.book, "11.png", right)
            self.assertEqual([j["edit_id"] for j in self.batch(db)], [None, None])
            self.assertEqual(history.records(db, "inbox"), [row])
            self.assertEqual(history.count(db, "all"), 0)
            self.assertEqual(db.conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0], 1)
        with self.workspace.use() as db:
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(page_names(self.book), ["1.png", anchor, "11.png"])
            self.assertEqual(history.count(db, "joined"), 2)
            fresh, = history.records(db, "inbox")
            self.assertEqual(fresh["id"], row["id"])
            self.assertEqual(fresh["name"], anchor)
            self.assertIsNone(fresh["accepted_at"])
            self.assertEqual(fresh["current_stamp"], stamp(self.book))
            self.assertEqual(precheck.waiting(db), 1)
            with ZipFile(self.book) as z, Image.open(BytesIO(z.read(anchor))) as im:
                self.assertEqual(im.tobytes(), self.images[anchor].tobytes())
            with self.assertRaisesRegex(ValueError, "第三页"):
                jobs.enqueue_neighbor_join(db, self.book, anchor, self.spec(anchor, "11.png"))

    def test_legacy_queue_migration_keeps_jobs_and_sequence(self):
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids["1.png"], 90)
            jobs.enqueue_join(db, self.ids["2.png"], self.spec())
            original = self.batch(db)
            with db.conn:
                db.conn.execute("BEGIN IMMEDIATE")
                db.conn.execute("ALTER TABLE repair_queue RENAME TO fixture_queue")
                db.conn.execute("""CREATE TABLE repair_queue(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, edit_id INTEGER NOT NULL UNIQUE,
                    path_key TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL,
                    angle INTEGER NOT NULL CHECK(angle IN (0,90,180,270)),
                    created_at TEXT NOT NULL, error TEXT, accept_after INTEGER NOT NULL DEFAULT 0,
                    partner TEXT, join_info TEXT, UNIQUE(path_key,name))""")
                db.conn.execute("INSERT INTO repair_queue SELECT * FROM fixture_queue")
                db.conn.execute("DROP TABLE fixture_queue")
                db.conn.execute("UPDATE sqlite_sequence SET seq=17 WHERE name='repair_queue'")
        with self.workspace.use() as db:
            self.assertEqual(self.batch(db), original)
            pair = self.spec("11.png", "12.png")
            self.assertEqual(jobs.enqueue_neighbor_join(db, self.book, "11.png", pair), 18)
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "joined"), 2)
            self.assertEqual(page_names(self.book), ["1.png", "2.png", "11.png"])

    def test_shifted_join_rotated_accepted_and_kept_pages(self):
        with self.workspace.use() as db:
            history.accept(db, self.ids["2.png"])
            jobs.enqueue(db, self.ids["10.png"], 90, accept_after=True)
            self.drain(db)
            jobs.enqueue_neighbor_join(db, self.book, "10.png", self.spec())
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "inbox"), 3)
            self.assertEqual(history.count(db, "kept"), 0)
            merged, former = history.records(db, "all")
            kept, = json.loads(merged["join_info"])["prior_kept"]
            self.assertEqual(kept["name"], "2.png")
            self.assertTrue(kept["confirmed_at"])
            self.assertTrue(former["absorbed"])
            self.assertEqual(former["replaced_by"], merged["id"])
            a, b, _ = history.join_comparison(merged)
            self.assertEqual(a.tobytes(), self.images["2.png"].tobytes())
            self.assertEqual(b.tobytes(), self.images["10.png"].rotate(-90, expand=True).tobytes())

    def test_shifted_join_reserves_both_pages_and_recovers(self):
        with self.workspace.use() as db:
            spec = self.spec()
            jobs.enqueue_neighbor_join(db, self.book, "10.png", spec)
            self.assertEqual(history.count(db, "inbox"), 3)
            self.assertEqual(precheck.waiting(db), 3)
            self.assertEqual(db.details(self.book, stamp(self.book))["review"], 3)
            for name in spec["names"]:
                with self.assertRaises(ValueError):
                    history.accept(db, self.ids[name])
                with self.assertRaises(ValueError):
                    jobs.enqueue(db, self.ids[name], 90)
                with self.assertRaises(ValueError):
                    jobs.enqueue_neighbor_join(db, self.book, name, spec)
            with patch.object(db, "finish", side_effect=OSError("模拟替换后中断")):
                self.drain(db)
            self.assertIsNotNone(db.pending(self.book))
            written = stamp(self.book)
        with self.workspace.use() as db, patch.object(history, "_join", side_effect=AssertionError("不能二次写回")):
            self.assertEqual(jobs.retry(db), 1)
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(stamp(self.book), written)
            self.check_originals(history.records(db, "joined")[0])

    def test_cancel_one_failure_preserves_other_book_and_original_stages(self):
        other = self.book.with_name("另一本.cbz")
        other.write_bytes(self.book.read_bytes())
        with self.workspace.use() as db:
            scan = precheck._status(db, self.workspace)["scan_id"]
            items = precheck._next(db, self.workspace, self.root, scan, 5)["items"]
            tokens = dict(db.conn.execute("SELECT name,review_token FROM questions"))
            self.assertEqual(len(items), 5)
            precheck._submit(db, self.workspace, self.root, scan, [
                dict(token=tokens["10.png"], decision="right", layout="panels",
                     join="none", reason="原来的转向建议")])
            first = jobs.enqueue_join(db, self.ids["1.png"], self.spec("1.png", "10.png"))
            self.drain(db)
            selected, = jobs.failed_joins(db)
            self.assertEqual(selected["id"], first)
            self.engine(db).process(other, apply=True)
            second = jobs.enqueue_neighbor_join(db, other, "1.png",
                         dict(self.spec("1.png", "10.png"), stamp=stamp(other)))
            self.drain(db)
            self.assertEqual([r["id"] for r in jobs.failed_joins(db)], [first, second])
            self.assertEqual(precheck.waiting(db), 6)
        # 重开后仍按原任务 ID 撤回，另一本书的同名页保持排队。
        with self.workspace.use() as db:
            for invalid in (None, True, 0, -1, "1"):
                with self.assertRaises(ValueError):
                    jobs.cancel_failed_join(db, invalid)
            self.assertEqual(jobs.cancel_failed_join(db, first), 1)
            self.assertEqual(jobs.cancel_failed_join(db, first), 0)
            remaining, = jobs.failed_joins(db)
            self.assertEqual(remaining["id"], second)
            self.assertEqual(precheck.waiting(db), 7)
            rows = {r["name"]: r for r in history.records(db, "inbox") if r["path"] == str(self.book)}
            self.assertEqual(rows["1.png"]["review_stage"], "waiting")
            self.assertEqual(rows["10.png"]["review_stage"], "manual")
            self.assertEqual(rows["10.png"]["review_reason"], "原来的转向建议")
            self.assertEqual(rows["10.png"]["suggestion"], 90)
            stale = precheck._submit(db, self.workspace, self.root, scan, [
                dict(token=tokens["1.png"], decision="manual", reason="迟到的判断")])
            self.assertEqual(stale["stale"], 1)
            self.assertEqual(jobs.retry(db), 1)
            self.assertEqual(jobs.cancel_failed_join(db, second), 0)
            self.assertEqual(jobs.status(db)[:2], (1, 0))
        self.assertEqual(digest(self.book), self.original)
        self.assertEqual(digest(other), self.original)

    def test_neighbor_turn_rejects_stale_preview_other_pair_and_duplicate(self):
        from comicfix import pairscan
        signature = stamp(self.book)
        with self.workspace.use() as db:
            pk = history.records(db, "inbox")[0]["path_key"]
            with db.conn:
                db.conn.execute("DELETE FROM questions WHERE name='12.png'")
                pair = dict(first="1.png", second="2.png", names=["2.png", "1.png"],
                            angles=[0, 0], vertical=False, score=.95, reason="试拼")
                pairscan._activate(db, pk, [pair])
            for name, version, angle in (("12.png", "stale", 90), ("12.png", signature, 0),
                                         ("1.png", signature, 90), ("2.png", signature, 90)):
                with self.assertRaises(ValueError):
                    jobs.enqueue_neighbor_turn(db, self.book, name, version, angle)
            self.assertFalse(db.conn.execute("SELECT 1 FROM questions WHERE name='12.png'").fetchone())
            self.assertEqual(jobs.status(db), (0, 0, ""))
            jobs.enqueue_neighbor_turn(db, self.book, "12.png", signature, 270)
            with self.assertRaises(ValueError):
                jobs.enqueue_neighbor_turn(db, self.book, "12.png", signature, 90)
            self.assertEqual(jobs.status(db), (1, 0, ""))
            self.assertEqual(self.batch(db)[0]["angle"], 270)
            self.assertTrue(any(r["pair"] == pair for r in history.records(db, "inbox")))
        self.assertEqual(digest(self.book), self.original)

    def test_shifted_join_rejects_invalid_or_stale_request(self):
        with self.workspace.use() as db:
            for path, center, spec in ((self.book, "11.png", self.spec()),
                                       (self.book, "10.png", dict(self.spec(), stamp="stale")),
                                       (self.book.with_suffix(".epub"), "10.png", self.spec())):
                with self.assertRaises(ValueError):
                    jobs.enqueue_neighbor_join(db, path, center, spec)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            jobs.enqueue_neighbor_join(db, self.book, "1.png", self.spec("1.png", "10.png"))
            self.drain(db)
            self.assertEqual(len(jobs.failed_joins(db)), 1)
            failed, = jobs.failed_joins(db)
            self.assertEqual(jobs.cancel_failed_join(db, failed["id"]), 1)
            self.assertEqual(digest(self.book), self.original)
            self.assertEqual(history.count(db, "inbox"), 5)

    def test_shifted_join_epub_uses_spine_not_name(self):
        from test_spread_epub import sources, OPF, FIRST, SECOND, KEPT
        book = self.book.with_suffix(".epub")
        files = sources()
        anchor = "OPS/pics/40.png"
        files[OPF] = files[OPF].replace("</manifest>", """
            <item id="c" href="text/c.xhtml" media-type="application/xhtml+xml"/>
            <item id="im3" href="pics/40.png" media-type="image/png"/></manifest>""").replace(
            "</spine>", '<itemref idref="c"/></spine>')
        files["OPS/text/c.xhtml"] = files[KEPT].replace("90.png", "40.png")
        with ZipFile(book, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for name, im in zip((FIRST, SECOND, anchor), self.images.values()):
                with BytesIO() as buf:
                    im.save(buf, "PNG")
                    files[name] = buf.getvalue()
            for name, data in files.items():
                z.writestr(name, data)
        with self.workspace.use() as db:
            db.finish(book, stamp(book), digest(book), "checked", Report(pages=3, review={anchor: {}}))
            self.assertEqual(page_names(book), [FIRST, SECOND, anchor])
            spec = dict(self.spec(SECOND, FIRST), stamp=stamp(book))
            jobs.enqueue_neighbor_join(db, book, SECOND, spec)
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(page_names(book), [FIRST, anchor])
            row, = history.records(db, "inbox", anchor)
            self.assertIsNone(row["accepted_at"])
            merged, = history.records(db, "joined")
            self.assertEqual(json.loads(merged["join_info"])["positions"], [2, 1])

    def test_merging_rotated_accepted_pair_supersedes_both(self):
        with self.workspace.use() as db:
            for name in self.spec()["names"]:
                jobs.enqueue(db, self.ids[name], 90, accept_after=True)
            self.drain(db)
            second, = history.records(db, "accepted", "10.png")
            jobs.enqueue_join(db, second["id"], self.spec())
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            merged, first, second = history.records(db, "all")
            self.assertEqual(history.count(db, "inbox"), 3)
            for stale in (first, second):
                self.assertTrue(stale["absorbed"])
                self.assertEqual(stale["replaced_by"], merged["id"])
                with self.assertRaises(ValueError):
                    history.comparison(stale)
            a, b, result = history.join_comparison(merged)
            self.assertEqual(a.tobytes(), self.images["2.png"].rotate(-90, expand=True).tobytes())
            self.assertEqual(b.tobytes(), self.images["10.png"].rotate(-90, expand=True).tobytes())

    def test_invalid_stale_or_nonadjacent_request_never_writes(self):
        with self.workspace.use() as db:
            for spec in (dict(self.spec(), angles=[90, 45]), dict(self.spec(), stamp="stale"),
                         self.spec("2.png", "2.png"), self.spec("11.png", "12.png")):
                with self.assertRaises(ValueError):
                    jobs.enqueue_join(db, self.ids["10.png"], spec)
            jobs.enqueue_join(db, self.ids["1.png"], self.spec("1.png", "10.png"))
            self.drain(db)
            self.assertEqual(digest(self.book), self.original)
            self.assertEqual(len(jobs.failed_joins(db)), 1)
            failed, = jobs.failed_joins(db)
            self.assertEqual(jobs.cancel_failed_join(db, failed["id"]), 1)
            self.assertEqual(history.count(db, "inbox"), 5)
            jobs.enqueue_join(db, self.ids["2.png"], self.spec())
            self.book.write_bytes(b"external replacement")
            self.drain(db)
            self.assertEqual(self.book.read_bytes(), b"external replacement")
            self.assertEqual(len(jobs.failed_joins(db)), 1)

    def test_resume_after_replace(self):
        with self.workspace.use() as db:
            jobs.enqueue_join(db, self.ids["10.png"], self.spec())
            with patch.object(db, "finish", side_effect=OSError("模拟替换后中断")):
                self.drain(db)
            self.assertIsNotNone(db.pending(self.book))
            saved = digest(self.book), stamp(self.book)
            job_id = db.conn.execute("SELECT id FROM repair_queue LIMIT 1").fetchone()[0]
            self.assertFalse(jobs.failed_joins(db))
            self.assertEqual(jobs.cancel_failed_join(db, job_id), 0)
            self.assertEqual(jobs.retry(db), 1)
            with patch.object(history, "_join", side_effect=AssertionError("不能二次写回")):
                self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(saved, (digest(self.book), stamp(self.book)))
            self.assertIsNone(db.pending(self.book))
            self.check_originals(history.records(db, "joined")[0])

    def test_resume_before_replace(self):
        with self.workspace.use() as db:
            jobs.enqueue_join(db, self.ids["2.png"], self.spec())
            with patch("comicfix.engine.os.replace", side_effect=OSError("模拟写回前中断")):
                self.drain(db)
            self.assertEqual(digest(self.book), self.original)
            self.assertIsNotNone(db.pending(self.book))
            self.assertEqual(jobs.retry(db), 1)
            self.drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertIsNone(db.pending(self.book))
            self.check_originals(history.records(db, "joined")[0])

    def test_exif_jpeg_join_keeps_reading_format_and_rejects_invalid_boxes(self):
        # 编码格式按阅读顺序的第一张，显示顺序和各页旋转独立决定。
        src = self.book.with_name("混合.zip")
        out = self.root / "result.zip"
        with ZipFile(src, "w") as package, BytesIO() as buf:
            exif = Image.Exif()
            exif[274] = 6
            self.images["10.png"].save(buf, "JPEG", exif=exif)
            package.writestr("01.jpg", buf.getvalue())
            with ZipFile(self.book) as z:
                package.writestr("02.png", z.read("2.png"))
        spec = dict(self.spec("02.png", "01.jpg"), stamp=stamp(src))
        first, second, details = render_join(src, out, spec)
        self.assertEqual((first, second), ("01.jpg", "02.png"))
        self.assertEqual(details["sizes"], [[13, 18], [19, 12]])
        self.assertEqual(details["output_size"], [37, 13])
        with ZipFile(out) as z, Image.open(BytesIO(z.read("01.jpg"))) as page:
            self.assertEqual(page.format, "JPEG")
            self.assertEqual(page.getexif().get(274, 1), 1)
            self.assertEqual(page.size, (37, 13))
        details["boxes"][0][-1] += 1
        with self.assertRaisesRegex(ValueError, "位置"):
            history.join_comparison({"join_info": json.dumps(details), "other_book": False,
                                     "absorbed": False, "current_total": 0, "name": first})
