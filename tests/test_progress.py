"""界面进度、停止时机和扫描范围。"""

from io import BytesIO
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from comicfix.engine import Engine, PreviewStopped, selection
from comicfix.ledger import Ledger, stamp
from comicfix.pages import Report, analyze, render
from comicfix.viewer import read_page
from comicfix.vision import Decision, digest


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = self.root / "日漫" / "新书" / "1.cbz"
        self.book.parent.mkdir(parents=True)
        buf = BytesIO()
        Image.new("RGB", (10, 20), "red").save(buf, "PNG")
        self.png = buf.getvalue()
        with ZipFile(self.book, "w") as z:
            z.writestr("ComicInfo.xml", "<ComicInfo/>")
            z.writestr("页1.png", self.png)
            z.writestr("无扩展名", self.png)
            z.writestr("__MACOSX/._3.png", self.png)
        self.db = Ledger(self.root / "db.sqlite3")
        self.addCleanup(self.db.close)
        self.detector = Mock(return_value=Decision(90, 90, 0.96))
        self.engine = Engine(self.db, self.root, self.root / "backup", self.detector)
        self.stop = Event()
        self.events = []

    def events_for(self, kind):
        return [e for e in self.events if e["kind"] == kind]

    def test_scan_count_and_immediate_stop(self):
        paths = selection(self.root, ["日漫", str(self.book)], progress=self.events.append)
        self.assertEqual(paths, [self.book])
        self.assertEqual(self.events_for("scan")[-1]["found"], 1)
        with patch("comicfix.engine.os.scandir") as scan:
            with self.assertRaises(PreviewStopped):
                selection(self.root, ["日漫"], progress=lambda e: self.stop.set(), stop=self.stop)
            scan.assert_not_called()

    def test_scan_stop_during_enumeration(self):
        child = self.book.parent / "后续目录"
        child.mkdir()
        (child / "2.png").write_bytes(self.png)
        self.events.clear()

        def cancel(event):
            self.events.append(event)
            if event["found"] == 1:
                self.stop.set()

        with patch("comicfix.engine.time") as clock:
            clock.monotonic.side_effect = count()
            with self.assertRaises(PreviewStopped):
                selection(self.root, ["日漫"], progress=cancel, stop=self.stop)
        self.assertEqual(self.events[-1]["found"], 1)

    def test_copy_and_page_events(self):
        self.detector.side_effect = [Decision(90, 90, 0.96), Decision(0, 180, 0.63, True)]
        outcome = self.engine.process(self.book, progress=self.events.append)
        self.assertEqual(outcome.action, "preview")
        size = self.book.stat().st_size
        self.assertEqual(self.events_for("copy")[-1], {"kind": "copy", "done": size, "total": size})
        pages = self.events_for("page")
        self.assertEqual([(p["name"], p["done"], p["total"]) for p in pages],
                         [("页1.png", 1, 2), ("无扩展名", 2, 2)])
        self.assertEqual([(p["angle"], p["guess"], p["score"], p["review"]) for p in pages],
                         [(90, 90, 0.96, False), (0, 180, 0.63, True)])
        self.assertTrue(all("image" not in event for event in self.events))

    def test_stop_during_copy(self):
        large = self.book.with_name("large.zip")
        with ZipFile(large, "w") as z:
            z.writestr("a.png", self.png)
            z.writestr("large.bin", bytes(5 * 1024**2))
        original = stamp(large)

        def cancel(event):
            self.events.append(event)
            if event["kind"] == "copy" and event["done"] > 0:
                self.stop.set()

        with patch("comicfix.engine.time") as clock:
            clock.monotonic.side_effect = count()
            with self.assertRaises(PreviewStopped):
                self.engine.process(large, apply=True, progress=cancel, stop=self.stop)
        self.assertLess(self.events[-1]["done"], large.stat().st_size)
        self.assertEqual(stamp(large), original)
        self.assertIsNone(self.db.pending(large))
        self.assertFalse(list(self.engine.work.iterdir()))
        self.detector.assert_not_called()

    def test_stop_after_first_page_never_commits(self):
        original = stamp(self.book)

        def cancel(event):
            if event["kind"] == "page":
                self.stop.set()

        for apply in (False, True):
            with self.subTest(apply=apply):
                self.stop.clear()
                self.detector.reset_mock()
                with self.assertRaises(PreviewStopped):
                    self.engine.process(self.book, apply=apply, progress=cancel, stop=self.stop)
                self.assertEqual(self.detector.call_count, 1)
                self.assertEqual(stamp(self.book), original)
                self.assertIsNone(self.db.current(self.book, original))
                self.assertIsNone(self.db.pending(self.book))
                self.assertFalse(self.engine.backups.exists())
                self.assertFalse(list(self.engine.work.iterdir()))

    def test_stop_during_write_finishes_current_book(self):
        def cancel(event):
            self.events.append(event)
            if event["kind"] == "stage" and len(self.events_for("page")) == 2:
                self.stop.set()

        outcome = self.engine.process(self.book, apply=True, progress=cancel, stop=self.stop)
        self.assertTrue(self.stop.is_set())
        self.assertEqual(outcome.action, "corrected")
        self.assertEqual(read_page(self.book, "页1.png").size, (20, 10))
        self.assertIsNone(self.db.pending(self.book))
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")

    def test_resume_uses_full_batches_and_tail_after_restart(self):
        with ZipFile(self.book, "w") as z:
            for i in range(38):
                z.writestr(f"{i}.png", self.png)
        original = digest(self.book)
        self.detector.side_effect = [Decision(90, 90, 0.96), Decision(0, 270, 0.64, True)] + [
            Decision(0, 0, 0.99)] * 33

        def cancel(event):
            if event["kind"] == "page" and event["done"] == 35:
                self.stop.set()

        with patch.object(self.db, "checkpoint", wraps=self.db.checkpoint) as save:
            with self.assertRaises(PreviewStopped):
                self.engine.process(self.book, apply=True, progress=cancel, stop=self.stop)
            self.assertEqual([len(c.args[1]) for c in save.call_args_list], [32, 3])
        self.assertEqual(self.detector.call_count, 35)
        self.assertEqual(digest(self.book), original)
        self.db.close()
        db = Ledger(self.root / "db.sqlite3")
        self.addCleanup(db.close)
        self.assertEqual(len(db.partial(original)), 35)
        detector = Mock(return_value=Decision(0, 0, 0.97))
        engine = Engine(db, self.root, self.root / "backup", detector)
        with patch.object(db, "checkpoint", wraps=db.checkpoint) as save:
            result = engine.process(self.book, apply=True, progress=self.events.append)
            self.assertEqual(set(save.call_args.args[1]), {"35.png", "36.png", "37.png"})
        self.assertEqual(detector.call_count, 3)
        self.assertEqual([e["cached"] for e in self.events_for("page")], [True] * 35 + [False] * 3)
        self.assertEqual(result.report.pages, 38)
        self.assertEqual(result.report.changes, {"0.png": 90})
        self.assertEqual(result.report.review["1.png"]["guess"], 270)
        self.assertEqual(db.partial(original), {})

    def test_failed_detector_keeps_finished_pages_for_same_hash_only(self):
        original = digest(self.book)
        self.detector.side_effect = [Decision(0, 0, 0.98), RuntimeError("模型停止")]
        with self.assertRaises(ValueError):
            self.engine.process(self.book, apply=True)
        self.assertEqual(set(self.db.partial(original)), {"页1.png"})
        with ZipFile(self.book, "a") as z:
            z.writestr("更新.txt", "新版本")
        self.detector.reset_mock(side_effect=True)
        self.engine.process(self.book, apply=True, progress=self.events.append)
        self.assertEqual(self.detector.call_count, 2)
        self.assertFalse(any(event["cached"] for event in self.events_for("page")))

    def test_single_picture_total(self):
        path = self.book.with_name("封面.png")
        path.write_bytes(self.png)
        self.engine.process(path, progress=self.events.append)
        page, = self.events_for("page")
        self.assertEqual((page["name"], page["done"], page["total"]), ("1", 1, 1))

    def test_pdfs_excluded_from_counts_and_mixed_selection(self):
        folder = self.book.parent / "附件"
        folder.mkdir()
        pdfs = [folder / name for name in ("a.pdf", "b.PDF", "c.PdF")]
        for path in pdfs:
            path.write_bytes(b"%PDF-1.7")
        for targets, expected in [(["日漫"], [self.book]), ([*pdfs, self.book], [self.book]),
                                  ([folder], []), (pdfs, [])]:
            with self.subTest(targets=targets):
                self.events.clear()
                self.assertEqual(selection(self.root, list(map(str, targets)), progress=self.events.append),
                                 expected)
                self.assertEqual(self.events_for("scan")[-1]["found"], len(expected))

    def test_direct_pdf_is_never_copied_analyzed_or_written(self):
        path = self.book.with_suffix(".PdF")
        path.write_bytes(b"%PDF-1.7")
        before = stamp(path)
        output = path.with_suffix(".tmp")
        with patch("comicfix.engine._copy") as copy:
            for apply in (True, False):
                result = self.engine.process(path, apply=apply, verify=True, progress=self.events.append)
                self.assertEqual(result.action, "skipped")
            copy.assert_not_called()
        with self.assertRaisesRegex(ValueError, "不支持"):
            analyze(path, self.detector)
        with self.assertRaisesRegex(ValueError, "不支持"):
            render(path, output, Report(turned={"1": {"angle": 90}}))
        self.detector.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertEqual(stamp(path), before)
        self.assertFalse(output.exists())
        self.assertIsNone(self.db.current(path, before))
        self.assertIsNone(self.db.pending(path))

    def test_embedded_pdf_attachments_are_preserved_without_classification(self):
        # 即使附件恰好有图片文件头，也不对 PDF 成员运行图片识别。
        with ZipFile(self.book, "a") as archive:
            archive.writestr("目录.PDF", b"%PDF-1.7")
            archive.writestr("附录.PdF", self.png)
        result = self.engine.process(self.book, apply=True, progress=self.events.append)
        self.assertEqual(result.action, "corrected")
        self.assertEqual(self.detector.call_count, 2)
        self.assertEqual(self.events_for("page")[-1]["total"], 2)
        with ZipFile(self.book) as archive:
            self.assertEqual(archive.read("目录.PDF"), b"%PDF-1.7")
            self.assertEqual(archive.read("附录.PdF"), self.png)


if __name__ == "__main__":
    unittest.main()
