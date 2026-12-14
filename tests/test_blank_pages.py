"""空白页保留页序、进度和断点，不参加朝向或跨页判断。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, pairmodel, pairscan
from comicfix.engine import Engine
from comicfix.ledger import Ledger, stamp
from comicfix.pages import Report, analyze
from comicfix.vision import Decision, digest, is_blank_page


def picture(color, mark=None):
    with Image.new("RGBA", (200, 300), color) as page, BytesIO() as out:
        if mark is not None:
            page.putpixel((199, 299), mark)
        page.save(out, "PNG")
        return out.getvalue()


class BlankPageTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.db = Ledger(self.root / "test.sqlite3")
        self.addCleanup(self.db.close)
        self.db.precheck_enabled = True
        self.detect = Mock(return_value=Decision(0, 0, .99))
        self.engine = Engine(self.db, self.root, None, self.detect)

    def test_only_exact_black_or_white_after_compositing(self):
        path = self.root / "page.png"
        for color, mark, skip in (("white", None, True), ("black", None, True),
                                  ((30, 20, 10, 0), None, True), ("gray", None, False),
                                  ("white", (255, 254, 255, 255), False),
                                  ("black", (0, 0, 1, 255), False)):
            with self.subTest(color=color, mark=mark):
                self.detect.reset_mock()
                path.write_bytes(picture(color, mark))
                report = analyze(path, self.detect)
                self.assertEqual(report.pages, 1)
                self.assertEqual(self.detect.call_count, int(not skip))

    def test_scanned_jpeg_tolerates_gray_noise_and_sparse_edge_marks(self):
        path = self.root / "scan.jpg"
        for paper in (0, 255):
            with self.subTest(paper=paper), Image.new("L", (480, 640), paper) as page:
                page.paste(abs(paper-2), (80, 80, 160, 160))
                page.save(path, quality=100)
                analyze(path, self.detect)
                page.paste(128, (0, 60, 1, 80))
                page.putpixel((10, 15), 100)
                page.save(path, quality=100)
                analyze(path, self.detect)
        self.detect.assert_not_called()

    def test_jpeg_tolerance_preserves_small_type_color_and_central_ink(self):
        with Image.new("RGB", (480, 640), "white") as page:
            page.putpixel((10, 10), (128,)*3)
            self.assertFalse(is_blank_page(page))  # 非 JPEG 不放宽
            page.info["jfif"] = 257
            self.assertTrue(is_blank_page(page))
            for xy, color in (((8, 8), (253, 254, 253)), ((240, 320), (160,)*3),
                              ((0, 0), (0,)*3)):
                with self.subTest(xy=xy), page.copy() as marked:
                    marked.putpixel(xy, color)
                    self.assertFalse(is_blank_page(marked))
            # 边缘的小号 T 字仍须检查，笔画数量远少于整页噪声上限。
            page.paste((128,)*3, (8, 16, 13, 17))
            page.paste((128,)*3, (10, 17, 11, 23))
            self.assertFalse(is_blank_page(page))

    def test_epub_rotation_hint_cannot_revive_blank_pages_on_resume(self):
        path = self.root / "book.epub"
        with ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for color in ("black", "white"):
                z.writestr(color + ".png", picture(color))
                z.writestr(color + ".xhtml", f'<img src="{color}.png" kmoetag="rotate:1"/>')
        sha = digest(path)
        self.detect.return_value = Decision(90, 90, .99)
        events, saved = [], {}
        result = analyze(path, self.detect, progress=events.append, remember=saved.__setitem__)
        self.assertEqual((result.pages, result.review, result.turned), (2, {}, {}))
        self.assertEqual([(e["done"], e["total"]) for e in events], [(1, 2), (2, 2)])
        self.db.checkpoint(sha, saved)
        with patch("comicfix.pages.prepare_image", side_effect=AssertionError("不应重复解码")):
            self.assertEqual(analyze(path, self.detect, previous=self.db.partial(sha)), result)
        self.detect.assert_not_called()

    def test_no_pair_across_blank_pages_on_scan_or_backfill(self):
        path = self.root / "book.cbz"
        names = ["1.png", "2.png", "3.png", "4.png"]
        with ZipFile(path, "w") as z:
            for name, color in zip(names, ("white", "white", "black", "white")):
                with Image.new("RGB", (200, 300), color) as page, BytesIO() as out:
                    if name in ("1.png", "4.png"):
                        page.paste("black", (10, 10, 100, 120))
                    page.save(out, "PNG")
                    z.writestr(name, out.getvalue())
        sha = digest(path)
        with patch.object(pairmodel, "features", wraps=pairmodel.features) as features, \
                patch.object(pairmodel, "match") as match, patch.object(pairmodel, "recheck") as recheck:
            outcome = self.engine.process(path, apply=True)
            self.assertEqual(outcome.report.pages, 4)
            self.assertEqual(self.detect.call_count, 2)
            self.assertEqual(features.call_count, 2)
            backfill = pairscan.scan(self.db, path, path, sha, None, {}, lambda _: None, lambda: None)
            self.assertEqual(features.call_count, 4)
            for pairs in (outcome.pairs, backfill):
                self.assertEqual((pairs.order, pairs.checked, pairs.matches), (names, 0, []))
            match.assert_not_called()
            recheck.assert_not_called()
        self.assertEqual(history.count(self.db, "inbox"), 0)
        self.assertEqual(digest(path), sha)

    def test_recheck_clears_old_unconfirmed_blank_question(self):
        path = self.root / "blank.png"
        path.write_bytes(picture("white"))
        sha = digest(path)
        self.db.finish(path, stamp(path), sha, "checked",
                       Report(1, review={"1": dict(guess=90, score=.7)}, model="old"))
        self.assertEqual(history.count(self.db, "inbox"), 1)
        result = self.engine.process(path, apply=True)
        self.assertEqual(result.report.rechecked, ["1"])
        self.assertEqual(history.count(self.db, "inbox"), 0)
        self.assertEqual(self.engine.process(path, apply=True).action, "skipped")
        self.detect.assert_not_called()
        self.assertEqual(digest(path), sha)
