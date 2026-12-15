from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED

from PIL import Image

from comicfix.engine import Engine, _copy, selection
from comicfix.ledger import Ledger, stamp
from comicfix.vision import Decision, digest


def png(size=(10, 20), color="red"):
    buffer = BytesIO()
    im = Image.new("RGB", size, color)
    im.putpixel((0, 0), (1, 2, 3))
    im.save(buffer, "PNG")
    return buffer.getvalue()


def make_book(path, extra=False):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        z.comment = b"keep"
        if path.suffix == ".epub":
            z.writestr("mimetype", "application/epub+zip")
            z.writestr("content/page.xhtml", b'<img src="page.png" width="10" height="20"/>')
        z.writestr("content/page.png", png())
        z.writestr("content/图二.png", png((21, 11), "blue"))
        z.writestr("ComicInfo.xml", "<ComicInfo/>")
        z.writestr("../../unsafe.txt", b"no extraction")
        if extra:
            z.writestr("extra.jpg", b"broken")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.books = self.root / "日漫" / "漫画[1]"
        self.books.mkdir(parents=True)
        self.db = Ledger(self.root / "state" / "records.sqlite3")
        self.addCleanup(self.db.close)
        self.detector = Mock(side_effect=lambda im: Decision(90, 90, 0.92) if im.width == 10
                             else Decision(0, 0, 0.90))
        self.engine = Engine(self.db, self.root, self.root / "backup", self.detector)
        self.path = self.books / "[第一卷].cbz"
        make_book(self.path)

    def test_scoped_selection(self):
        self.assertEqual(selection(self.root, ["日漫", str(self.books), str(self.path)]), [self.path])
        for args in ([], ["."], ["日漫/../state"], ["日漫/并不存在"], [str(self.root.parent)]):
            with self.assertRaises(ValueError):
                selection(self.root, args)

    def test_epub_hints_need_visual_agreement_and_survive_resume(self):
        from comicfix.pages import analyze
        path = self.path.with_suffix(".epub")
        with ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for i in range(8):
                z.writestr(f"{i}.png", png((150, 115) if i == 4 else (110, 150)))
                z.writestr(f"{i}.xhtml", f'<img src="{i}.png" kmoetag="rotate:{int(i < 6)}"/>')
        self.detector.side_effect = [
            Decision(90, 90, .91), Decision(90, 90, .92),
            Decision(0, 90, .53, True), Decision(0, 0, .43, True, center=(.3, .05, .13, .52)),
            Decision(0, 0, .92), Decision(0, 0, .43, True, center=(.5, .2, .2, .1)),
            Decision(270, 270, .92), Decision(0, 270, .54, True, document=(.76, .08, .08, .08))]
        cached = {}
        result = analyze(path, self.detector, remember=cached.__setitem__)
        self.assertEqual(result.changes, {f"{i}.png": 90 for i in range(4)})
        self.assertEqual(set(result.review), {"5.png", "6.png"})
        self.assertEqual(analyze(path, None, previous=cached), result)
        # 单张低分页面仅有元数据提示，不足以自动转。已有同卷证据时可以重判。
        weak = dict(only={"3.png"}, previous=cached)
        self.assertIn("3.png", analyze(path, None, **weak).review)
        self.assertEqual(analyze(path, None, earlier={"0.png", "1.png"}, **weak).changes,
                         {"3.png": 90})

    def test_epub_sideways_spread_with_only_upright_glyphs_needs_review(self):
        from comicfix import history
        path = self.path.with_suffix(".epub")
        with ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for i in range(6):
                z.writestr(f"{i}.png", png((150, 115) if i == 1 else (110, 150)))
                z.writestr(f"{i}.xhtml", f'<img src="{i}.png" kmoetag="rotate:{int(i != 2)}"/>')
        glyphs = dict(kind="glyphs", angle=0, chars=0, lines=2, glyph=.89, read_at=90, visual_guess=90)
        self.detector.side_effect = [
            Decision(0, 0, .913, check=.918, lettering=glyphs) for _ in range(3)
        ] + [Decision(0, 0, .913, check=.918, lettering=dict(glyphs, kind="short", chars=3)),
             Decision(0, 0, .913, check=.58, lettering=glyphs),
             Decision(0, 0, .913, check=.918, lettering=glyphs, document=(.82, .05, .06, .07))]
        before = digest(path)
        result = self.engine.process(path, apply=True)
        self.assertEqual(result.report.changes, {})
        self.assertEqual(digest(path), before)
        row, = history.records(self.db, "inbox")
        self.assertEqual((row["name"], row["guess"]), ("0.png", 90))

    def test_old_epub_reviews_upgrade_without_rechecking_corrected_pages(self):
        from comicfix import history
        from comicfix.ledger import key
        path = self.path.with_suffix(".epub")
        with ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for i in range(3):
                z.writestr(f"{i}.png", png((120, 150)))
                z.writestr(f"{i}.html", f'<img src="{i}.png" kmoetag="rotate:1"/>')
        self.detector.side_effect = [Decision(90, 90, .91), Decision(90, 90, .92), Decision(0, 0, .4, True)]
        self.engine.process(path, apply=True)
        for row in history.records(self.db):
            history.accept(self.db, row['id'])
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET model='old' WHERE path_key=?", (key(path),))
        self.detector.reset_mock()
        self.detector.side_effect = [Decision(0, 0, .43, True, center=(.3, .05, .13, .52))]
        result = self.engine.process(path, apply=True)
        self.assertEqual(result.report.changes, {"2.png": 90})
        self.detector.assert_called_once()
        self.assertEqual(history.count(self.db, "accepted"), 2)
        self.assertEqual(history.count(self.db, "review"), 0)
        self.assertEqual(history.count(self.db), 1)

    def test_preview_apply_skip_rename_and_new(self):
        path = self.path
        initial = digest(path)
        download = path.read_bytes()
        self.assertEqual(self.engine.process(path).action, "preview")
        self.assertEqual(digest(path), initial)
        self.assertFalse(self.db.known(initial))
        self.assertFalse((self.root / "backup").exists())
        actual = self.engine.process(path, apply=True)
        self.assertEqual(actual.action, "corrected")
        self.assertEqual(actual.report.pages, 2)
        self.assertEqual(actual.report.changes, {"content/page.png": 90})
        self.assertNotEqual(initial, digest(path))
        self.assertFalse((self.root / "backup").exists())
        event, = self.db.conn.execute("SELECT original,output,backup FROM history").fetchall()
        self.assertEqual((event["original"], event["output"]), (initial, digest(path)))
        self.assertFalse(event["backup"])
        edit, = self.db.conn.execute("SELECT angle,total,basis FROM edits").fetchall()
        self.assertEqual((edit["angle"], edit["total"]), (90, 90))
        self.assertFalse(edit["basis"])
        with ZipFile(path) as saved, ZipFile(BytesIO(download)) as old:
            self.assertEqual(saved.namelist(), old.namelist())
            self.assertEqual(saved.comment, b"keep")
            self.assertIsNone(saved.testzip())
            for n in saved.namelist():
                if n != "content/page.png":
                    self.assertEqual(saved.read(n), old.read(n))
            rotated = Image.open(BytesIO(saved.read("content/page.png")))
            self.assertEqual(rotated.size, (20, 10))
            self.assertEqual(rotated.getpixel((19, 0)), (1, 2, 3))
            with Image.open(BytesIO(old.read("content/page.png"))) as source:
                self.assertEqual(rotated.tobytes(), source.transpose(Image.Transpose.ROTATE_270).tobytes())
        self.assertFalse((self.root / "unsafe.txt").exists())
        self.detector.reset_mock()
        self.assertEqual(self.engine.process(path, apply=True).action, "skipped")
        renamed = path.rename(self.books / "改名.cbz")
        self.assertEqual(self.engine.process(renamed, apply=True).action, "matched")
        self.assertEqual(self.engine.process(renamed, apply=True, verify=True).action, "matched")
        # 模拟再次下载最初版本，复用 SQLite 中的判定，不依赖任何本地备份。
        renamed.write_bytes(download)
        self.assertTrue(self.engine.process(renamed, apply=True).reused)
        with ZipFile(renamed) as saved, ZipFile(BytesIO(download)) as old:
            with Image.open(BytesIO(saved.read("content/page.png"))) as actual:
                self.assertEqual(actual.size, rotated.size)
                self.assertEqual(actual.tobytes(), rotated.tobytes())
            for name in old.namelist():
                if name != "content/page.png":
                    self.assertEqual(saved.read(name), old.read(name))
        self.assertFalse((self.root / "backup").exists())
        self.detector.assert_not_called()
        new = self.books / "新下载.png"
        new.write_bytes(png((21, 22)))
        self.assertEqual(self.engine.process(new, apply=True).action, "checked")
        self.assertEqual(self.engine.process(new, apply=True).action, "skipped")
        new.write_bytes(png((10, 40)))
        self.assertEqual(self.engine.process(new, apply=True).action, "corrected")
        self.assertEqual(self.detector.call_count, 2)
        self.assertFalse((self.root / "backup").exists())

    def test_epub_only_changes_pixels(self):
        path = self.books / "合集.epub"
        make_book(path)
        with ZipFile(path) as old:
            contents = {n: old.read(n) for n in old.namelist()}
        self.engine.process(path, apply=True)
        with ZipFile(path) as saved:
            self.assertEqual(saved.namelist()[0], "mimetype")
            self.assertEqual(saved.infolist()[0].compress_type, ZIP_STORED)
            for name, data in contents.items():
                self.assertEqual(saved.read(name) == data, name != "content/page.png")

    def test_no_repack_for_uncertain(self):
        start = stamp(self.path)
        self.engine.detector = Mock(return_value=Decision(0, 270, 0.61, True))
        result = self.engine.process(self.path, apply=True)
        self.assertEqual(result.action, "checked")
        self.assertEqual(stamp(self.path), start)
        self.assertEqual(self.db.details(self.path, start)["review"], 2)
        self.assertEqual(self.engine.process(self.path, apply=True).action, "skipped")
        self.assertFalse((self.root / "backup").exists())

    def test_corrupt_book_never_commits(self):
        make_book(self.path, extra=True)
        original = digest(self.path)
        with self.assertRaises(ValueError):
            self.engine.process(self.path, apply=True)
        self.assertEqual(digest(self.path), original)
        self.assertIsNone(self.db.current(self.path, stamp(self.path)))
        self.path.write_bytes(b"truncated")
        with self.assertRaises(BadZipFile):
            self.engine.process(self.path, apply=True)
        self.assertIsNone(self.db.current(self.path, stamp(self.path)))

    def test_source_modified_mid_run(self):
        def change_file(image):
            self.path.write_bytes(b"another downloader")
            return Decision(90, 90, 0.92)
        self.engine.detector = change_file
        with self.assertRaises(OSError):
            self.engine.process(self.path, apply=True)
        self.assertEqual(self.path.read_bytes(), b"another downloader")
        self.assertIsNone(self.db.current(self.path, stamp(self.path)))
        self.assertFalse(list(self.books.glob("*.tmp")))

    def test_recover_after_replace(self):
        with patch.object(self.db, "finish", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.engine.process(self.path, apply=True)
        after = digest(self.path)
        self.assertEqual(self.db.pending(self.path)["expected"], after)
        self.assertFalse(self.db.pending(self.path)["backup"])
        self.assertFalse((self.root / "backup").exists())
        self.assertFalse(self.db.known(after))
        self.detector.reset_mock()
        self.assertEqual(self.engine.process(self.path, apply=True).action, "recovered")
        self.detector.assert_not_called()
        self.assertTrue(self.db.known(after))
        self.assertIsNone(self.db.pending(self.path))
        self.assertEqual(digest(self.path), after)
        self.assertFalse((self.root / "backup").exists())
        self.assertEqual([tuple(r) for r in self.db.conn.execute("SELECT angle,total FROM edits")], [(90, 90)])

    def test_failed_staging_copy_and_failed_replace(self):
        before = digest(self.path)
        def fail_write(source, destination, **kwargs):
            if destination.parent == self.books:
                raise OSError("full")
            return _copy(source, destination, **kwargs)
        with patch("comicfix.engine._copy", side_effect=fail_write):
            with self.assertRaises(OSError):
                self.engine.process(self.path, apply=True)
        self.assertEqual(digest(self.path), before)
        self.assertIsNone(self.db.pending(self.path))
        self.assertFalse((self.root / "backup").exists())
        self.assertFalse(list(self.books.glob("*.tmp")))
        from comicfix.engine import os
        real_replace = os.replace
        def replace(src, dst):
            if dst == self.path:
                raise OSError("locked")
            return real_replace(src, dst)
        with patch("comicfix.engine.os.replace", side_effect=replace):
            with self.assertRaises(OSError):
                self.engine.process(self.path, apply=True)
        self.assertEqual(digest(self.path), before)
        self.assertFalse(self.db.known(before))
        self.assertFalse(self.db.pending(self.path)["backup"])
        self.assertFalse(list(self.books.glob("*.tmp")))
        self.detector.reset_mock()
        self.assertTrue(self.engine.process(self.path, apply=True).reused)
        self.detector.assert_not_called()
        self.assertFalse((self.root / "backup").exists())

    def test_legacy_non_utf8_names(self):
        # 控制文件名的原始字节，模拟没有 UTF-8 标记的 GBK 压缩包。
        raw = "第一".encode("gbk")
        self.path.write_bytes(self.path.read_bytes().replace(b"page.png", raw + b".png"))
        self.engine.process(self.path, apply=True)
        self.assertIn(raw + b".png", self.path.read_bytes())
        with ZipFile(self.path, metadata_encoding="gbk") as z:
            self.assertIn("content/第一.png", z.namelist())


if __name__ == "__main__":
    unittest.main()
