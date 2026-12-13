"""用临时书库验证逐页校正、确认、恢复和重新启动后的状态。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from comicfix.engine import Engine
from comicfix.history import accept, comparison, records, repair
from comicfix.ledger import Ledger
from comicfix.vision import Decision


FIRST = "图/第一页.png"
SECOND = "图/第二页.png"


def png(size, color):
    image = Image.new("RGB", size, color)
    image.putpixel((0, 0), (1, 2, 3))
    output = BytesIO()
    # 使用不同的压缩级别，确保方向恢复按解码像素判断。
    image.save(output, "PNG", compress_level=0)
    return output.getvalue()


def members(path):
    with ZipFile(path) as z:
        return {name: z.read(name) for name in z.namelist()}


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = self.root / "国漫" / "测试[合集]" / "第一卷.cbz"
        self.book.parent.mkdir(parents=True)
        self.original = {FIRST: png((10, 20), "red"), SECOND: png((13, 23), "blue"),
                         "ComicInfo.xml": b"<ComicInfo/>"}
        with ZipFile(self.book, "w", compression=ZIP_DEFLATED) as z:
            for name, data in self.original.items():
                z.writestr(name, data)
        self.detector = Mock(return_value=Decision(90, 90, 0.99))
        self.connect()
        self.addCleanup(lambda: self.db.close())

    def connect(self):
        self.db = Ledger(self.root / "state" / "records.sqlite3")
        self.engine = Engine(self.db, self.root, self.root / "backup", self.detector)

    def assert_original(self, data, name):
        with Image.open(BytesIO(data)) as actual, Image.open(BytesIO(self.original[name])) as expected:
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.mode, expected.mode)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def assert_restored(self, name, before):
        restored = members(self.book)
        self.assertEqual(list(restored), list(before))
        self.assert_original(restored[name], name)
        for other in before.keys() - {name}:
            self.assertEqual(restored[other], before[other])
        self.assertFalse((self.root / "backup").exists())

    def correct(self):
        self.assertEqual(self.engine.process(self.book, apply=True).action, "corrected")
        self.assertEqual(self.detector.call_count, 2)
        self.detector.reset_mock()
        rows = records(self.db)
        self.assertCountEqual([row["name"] for row in rows], [FIRST, SECOND])
        for row in rows:
            self.assertEqual(Path(row["path"]), self.book)
            self.assertEqual((row["angle"], row["total"]), (90, 90))
            self.assertFalse(row["backup"])
            self.assertFalse(row["basis"])
        self.assertFalse((self.root / "backup").exists())
        return {row["name"]: row["id"] for row in rows}

    def test_accept_filter_reopen_and_skip(self):
        self.engine.process(self.book)
        self.assertEqual(records(self.db, mode="all"), [])
        self.detector.reset_mock()
        ids = self.correct()
        rows = records(self.db, search="第一卷")
        self.assertEqual(len(rows), 2)
        self.assertEqual(records(self.db, search="另外一本"), [])
        self.assertEqual(records(self.db, limit=1, offset=1), rows[1:])
        corrected = self.book.read_bytes()
        accept(self.db, ids[FIRST])
        self.db.close()
        self.connect()
        self.assertEqual([r["id"] for r in records(self.db)], [ids[SECOND]])
        self.assertEqual([r["id"] for r in records(self.db, mode="accepted")], [ids[FIRST]])
        self.assertCountEqual([r["id"] for r in records(self.db, mode="all")], ids.values())
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")
        self.detector.assert_not_called()
        self.assertEqual(self.book.read_bytes(), corrected)
        accept(self.db, ids[SECOND])
        self.assertEqual(records(self.db), [])

    def test_single_page_rotation_then_restore_direction_after_restart(self):
        ids = self.correct()
        first = next(r for r in records(self.db) if r["name"] == FIRST)
        before, after = comparison(first)
        self.assertEqual((before.size, after.size), ((10, 20), (20, 10)))
        self.assertEqual(before.getpixel((0, 0)), (1, 2, 3))
        self.assertEqual(after.getpixel((19, 0)), (1, 2, 3))
        corrected = members(self.book)
        accept(self.db, ids[SECOND])
        edit = repair(self.engine, self.root, ids[FIRST], 90)
        self.assertNotEqual(edit, ids[FIRST])
        pending, = records(self.db)
        self.assertEqual((pending["id"], pending["angle"], pending["total"]), (edit, 90, 180))
        current = members(self.book)
        with Image.open(BytesIO(current[FIRST])) as page:
            self.assertEqual(page.size, (10, 20))
            self.assertEqual(page.getpixel((9, 19)), (1, 2, 3))
        self.assertEqual(current[SECOND], corrected[SECOND])
        self.assertEqual(current["ComicInfo.xml"], self.original["ComicInfo.xml"])
        self.db.close()
        self.connect()
        restored = repair(self.engine, self.root, edit, 0)
        pending, = records(self.db)
        self.assertEqual((pending["id"], pending["total"]), (restored, 0))
        self.assertEqual(pending["angle"], 180)
        self.assertFalse(pending["basis"] or pending["backup"])
        self.assert_restored(FIRST, current)
        self.assertEqual([r["id"] for r in records(self.db, mode="accepted")], [ids[SECOND]])
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")
        self.detector.assert_not_called()

    def test_repair_another_page_after_first(self):
        ids = self.correct()
        repair(self.engine, self.root, ids[FIRST], 180)
        before = members(self.book)
        repair(self.engine, self.root, ids[SECOND], 0)
        self.assert_restored(SECOND, before)
        self.assertEqual(len(records(self.db)), 2)
        self.detector.assert_not_called()

    def test_historical_comparison_and_superseded_edit(self):
        ids = self.correct()
        edit = repair(self.engine, self.root, ids[FIRST], 90)
        repair(self.engine, self.root, edit, 0)
        current = self.book.read_bytes()
        past = {r["id"]: r for r in records(self.db, mode="all")}
        before, after = comparison(past[edit])
        self.assertEqual((before.size, after.size), ((20, 10), (10, 20)))
        self.assertEqual(before.getpixel((19, 0)), (1, 2, 3))
        self.assertEqual(after.getpixel((9, 19)), (1, 2, 3))
        # 对照窗口从现书反推首次原向，右侧仍重现此条历史修改的累计结果。
        left, right = comparison(past[edit], original=True)
        with Image.open(BytesIO(self.original[FIRST])) as source:
            self.assertEqual(left.size, source.size)
            self.assertEqual(left.tobytes(), source.tobytes())
            self.assertEqual(right.size, source.size)
            self.assertEqual(right.tobytes(), source.transpose(Image.Transpose.ROTATE_180).tobytes())
        self.assertFalse((self.root / "backup").exists())
        with self.assertRaises(ValueError):
            accept(self.db, edit)
        with self.assertRaises(ValueError):
            repair(self.engine, self.root, edit, 90)
        self.assertEqual(self.book.read_bytes(), current)

    def test_restart_after_manual_replace_before_database_commit(self):
        ids = self.correct()
        with patch.object(self.db, "finish", side_effect=OSError("模拟断电")):
            with self.assertRaises(OSError):
                repair(self.engine, self.root, ids[FIRST], 90)
        written = self.book.read_bytes()
        self.assertFalse(self.db.pending(self.book)["backup"])
        self.assertFalse((self.root / "backup").exists())
        self.db.close()
        self.connect()
        self.assertEqual(self.engine.process(self.book, apply=True).action, "recovered")
        self.assertEqual(self.book.read_bytes(), written)
        rows = records(self.db)
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["name"]: r["total"] for r in rows}, {FIRST: 180, SECOND: 90})
        before = members(self.book)
        repair(self.engine, self.root, ids[SECOND], 0)
        self.assert_restored(SECOND, before)
        self.detector.assert_not_called()

    def test_refuse_external_replacement(self):
        ids = self.correct()
        with ZipFile(self.book, "w") as z:
            z.writestr(FIRST, png((10, 20), "yellow"))
            z.writestr(SECOND, self.original[SECOND])
        other = self.book.read_bytes()
        with self.assertRaises((OSError, ValueError)):
            repair(self.engine, self.root, ids[FIRST], 90)
        self.assertEqual(self.book.read_bytes(), other)
        self.assertCountEqual([r["id"] for r in records(self.db)], ids.values())
        self.detector.assert_not_called()

    def test_refuse_old_page_even_after_replacement_was_checked(self):
        ids = self.correct()
        restored = repair(self.engine, self.root, ids[FIRST], 0)
        # 新书同名同页码，同样无需旋转，但不能沿用旧书的角度。
        with ZipFile(self.book, "w") as z:
            z.writestr(FIRST, png((10, 20), "yellow"))
            z.writestr(SECOND, self.original[SECOND])
        other = self.book.read_bytes()
        self.detector.return_value = Decision(0, 0, 0.99)
        self.assertEqual(self.engine.process(self.book, apply=True).action, "checked")
        row = next(r for r in records(self.db) if r["id"] == restored)
        with self.assertRaises(ValueError):
            comparison(row, original=True)
        with self.assertRaises((OSError, ValueError)):
            repair(self.engine, self.root, restored, 90)
        self.assertEqual(self.book.read_bytes(), other)

    def test_standalone_picture(self):
        path = self.book.with_name("单页.png")
        path.write_bytes(self.original[FIRST])
        self.engine.process(path, apply=True)
        self.detector.reset_mock()
        row, = records(self.db)
        self.assertEqual(row["name"], "1")
        edit = repair(self.engine, self.root, row["id"], 180)
        with Image.open(path) as page:
            self.assertEqual(page.size, (20, 10))
            self.assertEqual(page.getpixel((0, 9)), (1, 2, 3))
        repair(self.engine, self.root, edit, 0)
        self.assert_original(path.read_bytes(), FIRST)
        self.assertFalse((self.root / "backup").exists())
        self.assertEqual(self.engine.process(path, apply=True).action, "skipped")
        self.detector.assert_not_called()


if __name__ == "__main__":
    unittest.main()
