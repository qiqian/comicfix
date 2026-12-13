"""仅在临时库验证阅读顺序索引、旧库补序和写回。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import inbox_order, pairmodel, spread
from comicfix.engine import Engine
from comicfix.ledger import Ledger, key, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


class InboxOrderTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Ledger(self.root / "test.db")
        self.addCleanup(self.db.close)
        self.conn = self.db.conn

    def book(self, filename, pages=("10", "1", "2"), *, scanned=False):
        path = self.root / filename
        with ZipFile(path, "w") as z:
            if path.suffix == ".epub":
                z.writestr("mimetype", "application/epub+zip")
                manifest = "".join(f'<item id="p{i}" href="{i}.xhtml" media-type="application/xhtml+xml"/>'
                                   for i in range(len(pages)))
                spine = "".join(f'<itemref idref="p{i}"/>' for i in range(len(pages)))
                z.writestr("book.opf", f'<package><manifest>{manifest}</manifest>'
                           f'<spine page-progression-direction="rtl">{spine}</spine></package>')
                for i, page in enumerate(pages):
                    z.writestr(f"{i}.xhtml", f'<html><img src="{page}.png"/></html>')
            for name in sorted(set(pages)):
                buf = BytesIO()
                with Image.new("RGB", (200, 280), "white") as im:
                    im.paste("black", (10, 20, 100, 80))
                    im.save(buf, "PNG")
                z.writestr(name + ".png", buf.getvalue())
        if not scanned:
            report = Report(len(pages), review={n + ".png": {} for n in pages})
            self.db.finish(path, stamp(path), digest(path), "checked", report)
        return path

    def ranks(self, path):
        return dict(self.conn.execute("SELECT name,ordinal FROM page_order WHERE path_key=?", (key(path),)))

    def test_scan_reuses_strict_spine_and_indexes_fallback_pairs(self):
        path = self.book("scan.epub", ("10", "1", "2", "3", "4"), scanned=True)
        self.db.precheck_enabled = True
        engine = Engine(self.db, self.root, None, lambda im: Decision(0, 0, .99))
        match = dict(score=.91, angles=[0, 0], vertical=False, reverse=True, reason="跨页")
        with patch.object(spread, "_order", wraps=spread._order) as read, \
                patch.object(pairmodel, "match", side_effect=[match, match, None, None]):
            result = engine.process(path, apply=True)
        self.assertEqual(result.pairs.published, 1)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(self.ranks(path), {"10.png": 1, "1.png": 2, "2.png": 3})
        self.assertFalse(inbox_order.needed(self.db))

    def test_legacy_order_ignores_errors_later_checks_and_missing_history_is_stable(self):
        self.db.error(self.root / "a.cbz", "test")
        first = self.book("z.cbz")
        second = self.book("a.cbz")
        older = self.book("no-history.cbz")
        self.db.finish(first, stamp(first), digest(first), "matched")
        with self.conn:
            self.conn.execute("DELETE FROM history WHERE path=?", (str(older),))
            self.conn.execute("DROP TABLE book_order")
        inbox_order.install(self.conn)
        initial = dict(self.conn.execute("SELECT path_key, first_scan FROM book_order"))
        self.assertLess(initial[key(older)], initial[key(first)])
        self.assertLess(initial[key(first)], initial[key(second)])
        self.db.finish(older, stamp(older), digest(older), "matched")
        inbox_order.install(self.conn)
        self.assertEqual(dict(self.conn.execute("SELECT path_key, first_scan FROM book_order")), initial)

    def test_only_pending_legacy_books_once_metadata_only_outside_guard(self):
        path = self.book("chapter.epub", ("1", "2", "10", "1"))
        cbz = self.book("archive.cbz")
        done = self.book("done.cbz")
        with self.conn:
            self.conn.execute("UPDATE questions SET confirmed_at='ok' WHERE path_key=?", (key(done),))
        original = ZipFile.open

        def metadata(z, member, *args, **kwargs):
            self.assertFalse(self.db.guard._is_owned())
            self.assertNotEqual(Path(z.filename), done)
            self.assertFalse(str(member).endswith(".png"))
            return original(z, member, *args, **kwargs)

        self.assertTrue(inbox_order.needed(self.db))
        with patch.object(ZipFile, "open", metadata):
            self.assertEqual(inbox_order.backfill(self.db), 2)
        self.assertFalse(inbox_order.needed(self.db))
        self.assertEqual(self.ranks(path), {"1.png": None, "2.png": 2, "10.png": 3})
        self.assertEqual(self.ranks(cbz), {"1.png": 1, "2.png": 2, "10.png": 3})
        self.assertFalse(self.ranks(done))
        with patch.object(inbox_order, "ZipFile", side_effect=AssertionError):
            self.assertEqual(inbox_order.backfill(self.db), 0)

    def test_busy_cancelled_or_stale_book_can_retry(self):
        path = self.book("busy.cbz")
        skipped = []
        lock = Lock()
        with lock:
            self.assertEqual(inbox_order.backfill(self.db, book_lock=lambda _: lock, on_skip=skipped.append), 0)
        self.assertEqual(skipped, [key(path)])
        self.assertEqual(inbox_order.backfill(self.db, stopped=lambda: True), 0)

        def replace(*args):
            self.db.finish(path, stamp(path), "other-version", "checked", Report(1, review={"2.png": {}}))
            return ["2.png"]

        with patch.object(spread, "_order", replace):
            self.assertEqual(inbox_order.backfill(self.db), 0)
        self.assertFalse(self.ranks(path))
        self.assertTrue(inbox_order.needed(self.db))

    def test_missing_spine_never_uses_filename_order(self):
        path = self.book("broken.epub")
        with patch.object(spread, "_order", side_effect=ValueError("missing spine")):
            self.assertEqual(inbox_order.backfill(self.db), 1)
        self.assertEqual(set(self.ranks(path).values()), {None})
        self.assertFalse(inbox_order.needed(self.db))

    def test_manual_join_keeps_relative_order_replacement_invalidates(self):
        path = self.book("joined.cbz")
        inbox_order.backfill(self.db)
        item = dict(name="1.png", removed="2.png", angle=0, join_info="join", join_details={})
        self.db.finish(path, "new", "merged", "manual", Report(2, manual=item), digest(path), path)
        self.assertEqual(self.ranks(path), {"1.png": 1, "10.png": 3})
        self.assertFalse(inbox_order.needed(self.db))
        self.db.finish(path, "other", "external", "checked", Report(3, review={"1.png": {}}))
        self.assertFalse(self.ranks(path))
        self.assertTrue(inbox_order.needed(self.db))
