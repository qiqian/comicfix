"""临时漫画，验证旧拼接页去白边与新拼接共用的持久化流程。"""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs
from comicfix.engine import Engine
from comicfix.ledger import Workspace, stamp
from comicfix.vision import Decision, digest


class TrimJobsTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = Workspace(self.root / "state")
        self.book = self.root / "日漫" / "白边.cbz"
        self.book.parent.mkdir()
        self.images = {}

    def create_join(self, db, *, vertical=False, trim=False, extra=False, pages=None):
        self.vertical = vertical
        spec = dict(names=["2.png", "1.png"], angles=[90, 270], vertical=vertical)
        with ZipFile(self.book, "w") as z:
            for i, (name, angle) in enumerate(zip(spec["names"], spec["angles"])):
                if pages is not None:
                    im = pages[i]
                else:
                    im = Image.new("RGB", (100+20*i, 90-10*i), ("green", "blue")[i])
                    if vertical:
                        im.paste("white", (0, 0, 120, 6) if i else (0, 86, 100, 90))
                    else:
                        im.paste("white", (0, 0, 6, 80) if i else (96, 0, 100, 90))
                self.images[name] = im.rotate(angle, expand=True)
                with BytesIO() as buf:
                    self.images[name].save(buf, "PNG")
                    z.writestr(name, buf.getvalue())
                    if i and extra:
                        z.writestr("3.png", buf.getvalue())
            z.writestr("meta.txt", b"untouched")
        engine = Engine(db, self.root, None, lambda im: Decision(0, 90, .5, True))
        engine.process(self.book, apply=True)
        self.ids = {r["name"]: r["id"] for r in history.records(db, "inbox")}
        if trim:
            spec["trim"] = [4, 6]
        jobs.enqueue_join(db, self.ids["2.png"], dict(spec, stamp=stamp(self.book)))
        self.drain(db)
        row, = history.records(db, "joined")
        self.assertEqual("1.png", row["name"])
        self.assertEqual("trim" in json.loads(row["join_info"]), trim)
        return row

    def spec(self):
        return dict(trim=[4, 6], stamp=stamp(self.book))

    def drain(self, db, *, fail=False):
        worker = jobs.RepairWorker(self.workspace, self.root, self.root, lambda: None)
        worker._first = None
        worker._drain(db)
        if fail:
            self.assertEqual(jobs.status(db)[:2], (0, 1))
        else:
            self.assertEqual(jobs.status(db), (0, 0, ""))

    def check_result(self, db, original, total=0, pages=1):
        row, = history.records(db, "joined")
        self.assertEqual(row["id"], original["id"])
        self.assertFalse(row["trim_pending"])
        self.assertEqual(row["current_total"], total)
        self.assertEqual(row["accepted_at"], original["accepted_at"])
        self.assertEqual(json.loads(row["join_info"])["trim"], [4, 6])
        self.assertEqual(row["current_sha"], digest(self.book))
        self.assertEqual(db.details(self.book, stamp(self.book))["pages"], pages)
        a, b, merged = history.join_comparison(row)
        for page, name in zip((a, b), ("1.png", "2.png")):
            self.assertEqual(page.size, self.images[name].size)
            self.assertEqual(page.tobytes(), self.images[name].tobytes())
        self.assertEqual(merged.size, (120, 160) if self.vertical else (210, 90))
        with ZipFile(self.book) as z, Image.open(BytesIO(z.read("1.png"))) as page:
            self.assertEqual(z.read("meta.txt"), b"untouched")
            self.assertNotIn("2.png", z.namelist())
            self.assertEqual(page.size, merged.size[::-1] if total in (90, 270) else merged.size)
            self.assertEqual(page.tobytes(), merged.rotate(-total, expand=True).tobytes())
        self.assertFalse((self.workspace.state / "原件备份").exists())
        self.assertFalse(list((self.root / "work").iterdir()))
        self.assertFalse(db.pending(self.book))
        with self.assertRaises(ValueError):
            jobs.enqueue_trim(db, row["id"], self.spec())

    def test_sloped_trim_queue_history_and_originals(self):
        from comicfix.spread import preview_trim
        from desktop import join_summary, trim_result
        from test_seam import complementary
        with self.workspace.use() as db:
            row = self.create_join(db, pages=complementary())
            preview, size, trim = preview_trim(row, max_side=180)
            with preview:
                self.assertEqual(size, (584, 600))
                bands = preview.info["seam"]
                self.assertIn("左页 10–14 像素，右页 12–16 像素", trim_result(trim, False, bands))
            jobs.enqueue_trim(db, row["id"], dict(trim=trim, stamp=stamp(self.book)))
        with self.workspace.use() as db:
            self.drain(db)
            updated, = history.records(db, "joined")
            self.assertEqual(updated["id"], row["id"])
            self.assertEqual(json.loads(updated["join_info"])["seam"], bands)
            self.assertIn("合计去除 26 像素", join_summary(updated, detail=True))
            first, second, result = history.join_comparison(updated)
            with first, second, result:
                self.assertEqual(result.size, size)
                for page, name in zip((first, second), ("1.png", "2.png")):
                    self.assertEqual(page.tobytes(), self.images[name].tobytes())
            with self.assertRaisesRegex(ValueError, "未检测到"):
                preview_trim(updated)

    def test_existing_one_page_book_after_restart(self):
        with self.workspace.use() as db:
            row = self.create_join(db)
            spec = self.spec()
            with patch.object(Path, "stat", side_effect=AssertionError("确认入队不读取原书")):
                jobs.enqueue_trim(db, row["id"], spec)
            self.assertTrue(history.records(db, "joined")[0]["trim_pending"])
            with self.assertRaises(ValueError):
                jobs.enqueue_trim(db, row["id"], spec)
            with self.assertRaises(ValueError):
                jobs.enqueue(db, row["id"], 90)
            self.assertEqual(row["current_sha"], digest(self.book))
        with self.workspace.use() as db:
            self.drain(db)
            self.assertEqual(history.count(db, "all"), 1)
            self.check_result(db, row)

    def test_vertical_after_rotation_with_other_queued_page(self):
        with self.workspace.use() as db:
            row = self.create_join(db, vertical=True, extra=True)
            old = self.spec()
            jobs.enqueue(db, row["id"], 270, accept_after=True)
            with self.assertRaises(ValueError):
                jobs.enqueue_trim(db, row["id"], old)
            self.drain(db)
            with self.assertRaises(ValueError):
                jobs.enqueue_trim(db, row["id"], old)
            jobs.enqueue(db, self.ids["3.png"], 90, accept_after=True)
            jobs.enqueue_trim(db, row["id"], self.spec())
            self.drain(db)
            self.check_result(db, row, total=270, pages=2)
            rotation = next(r for r in history.records(db, "all") if r["name"] == "1.png" and not r["join_info"])
            jobs.enqueue(db, rotation["id"], 0, accept_after=True)
            self.drain(db)
            self.check_result(db, row, pages=2)

    def test_new_trimmed_join_saves_one_record(self):
        with self.workspace.use() as db:
            row = self.create_join(db, trim=True)
            self.assertEqual(history.count(db, "all"), 1)
            self.check_result(db, row)

    def test_invalid_trim_and_cancellation_preserve_book(self):
        with self.workspace.use() as db:
            row = self.create_join(db)
            spec = self.spec()
            for trim in ([0, 0], [4, -1], [True, 1], [1], [100, 6]):
                with self.assertRaises(ValueError):
                    jobs.enqueue_trim(db, row["id"], dict(spec, trim=trim))
            jobs.enqueue_trim(db, row["id"], dict(spec, trim=[5, 6]))
            self.drain(db, fail=True)
            failed, = jobs.failed_joins(db)
            self.assertEqual(jobs.cancel_failed_join(db, failed["id"]), 1)
            self.assertEqual(row["current_sha"], digest(self.book))
            self.assertEqual(history.records(db, "joined"), [row])

    def test_resume_before_replace(self):
        with self.workspace.use() as db:
            row = self.create_join(db)
            jobs.enqueue_trim(db, row["id"], self.spec())
            with patch("comicfix.engine.os.replace", side_effect=OSError("模拟替换前中断")):
                self.drain(db, fail=True)
            self.assertEqual(row["current_sha"], digest(self.book))
            self.assertIsNotNone(db.pending(self.book))
            self.assertEqual(jobs.retry(db), 1)
            self.drain(db)
            self.check_result(db, row)

    def test_resume_after_replace(self):
        with self.workspace.use() as db:
            row = self.create_join(db)
            jobs.enqueue_trim(db, row["id"], self.spec())
            with patch.object(db, "finish", side_effect=OSError("模拟替换后中断")):
                self.drain(db, fail=True)
            self.assertIsNotNone(db.pending(self.book))
            job_id = db.conn.execute("SELECT id FROM repair_queue LIMIT 1").fetchone()[0]
            self.assertFalse(jobs.failed_joins(db))
            self.assertEqual(jobs.cancel_failed_join(db, job_id), 0)
            saved = stamp(self.book)
        with self.workspace.use() as db:
            self.assertEqual(jobs.retry(db), 1)
            with patch.object(history, "_join", side_effect=AssertionError("不能再次去白边")):
                self.drain(db)
            self.assertEqual(saved, stamp(self.book))
            self.check_result(db, row)
