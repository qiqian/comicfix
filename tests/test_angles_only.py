"""使用临时书库验证只记角度时的历史回看、反转和中断恢复。"""

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageChops, ImageStat

from comicfix import history, jobs
from comicfix.engine import Engine
from comicfix.ledger import Workspace
from comicfix.vision import Decision
from desktop import pictures


FIRST, SECOND = "内页/01.png", "内页/02.png"


def page_bytes(size, offset, fmt="PNG"):
    # 明暗和边缘标记均不对称，宽高相同的 0° 与 180° 也能区分。
    image = Image.new("L", size)
    image.putdata([(offset + x * 3 + y * 2) % 256
                   for y in range(image.height) for x in range(image.width)])
    image.paste(255, (0, 0, 6, 8))
    output = BytesIO()
    image.save(output, fmt, quality=95, compress_level=0)
    return output.getvalue()


class AnglesOnlyTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "日漫" / "测试[合订本]" / "第一卷.cbz"
        self.path.parent.mkdir(parents=True)
        self.state = self.root / "进度"
        self.backups = self.root / "原件备份"
        self.session = self.enterContext(ExitStack())
        self.detector = Mock(side_effect=[Decision(90, 90, .99), Decision(270, 270, .98)])
        self.raw = {FIRST: page_bytes((31, 47), 0), SECOND: page_bytes((33, 49), 100)}
        self.reopen()

    def reopen(self):
        self.session.close()
        self.workspace = Workspace(self.state)
        self.db = self.session.enter_context(self.workspace.use())
        self.engine = Engine(self.db, self.root, self.backups, self.detector)

    def assert_no_backups(self):
        allowed = {self.path, self.state / "records.sqlite3", self.state / "records.sqlite3-journal",
                   self.state / "run.lock"}
        self.assertEqual({p for p in self.root.rglob("*") if p.is_file()} - allowed, set())

    def write_book(self, data):
        with ZipFile(self.path, "w", compression=ZIP_DEFLATED) as book:
            for name, content in data.items():
                book.writestr(name, content)
            book.writestr("ComicInfo.xml", b"<ComicInfo/>")

    def correct(self):
        self.write_book(self.raw)
        result = self.engine.process(self.path, apply=True)
        self.assertEqual(result.action, "corrected")
        self.assertEqual(result.report.changes, {FIRST: 90, SECOND: 270})
        self.assertEqual(self.detector.call_count, 2)
        self.detector.reset_mock()
        self.assert_no_backups()
        return {row["name"]: row["id"] for row in history.records(self.db)}

    def check_image(self, actual, name, angle):
        with Image.open(BytesIO(self.raw[name])) as original:
            expected = original.convert("RGB").rotate(-angle, expand=True)
            self.assertEqual(actual.size, expected.size)
            diff = ImageChops.difference(expected, actual.convert("RGB"))
            if original.format == "JPEG":
                # 非整块 JPEG 必须重编码。完整画幅和方向应还原，字节可能不同。
                self.assertLess(max(ImageStat.Stat(diff).mean), 4)
            else:
                self.assertIsNone(diff.getbbox())

    def check_book(self, a, b):
        with ZipFile(self.path) as book:
            self.assertIsNone(book.testzip())
            self.assertEqual(book.read("ComicInfo.xml"), b"<ComicInfo/>")
            for name, angle in ((FIRST, a), (SECOND, b)):
                with Image.open(BytesIO(book.read(name))) as image:
                    self.check_image(image, name, angle)
        self.assert_no_backups()

    def check_previews(self, row, before, after):
        name = row["name"]
        self.assertEqual((row["angle"], row["total"]), ((after - before) % 360, after))
        previous, result = history.comparison(row)
        self.check_image(previous, name, before)
        self.check_image(result, name, after)
        first, result, _, source = pictures(self.workspace, row)
        self.assertEqual(source["id"], row["id"])
        self.check_image(first, name, 0)
        self.check_image(result, name, after)

    def test_history_after_interleaved_edits_acceptance_and_restore(self):
        ids = self.correct()
        a1, b1 = ids[FIRST], ids[SECOND]
        self.check_book(90, 270)
        history.accept(self.db, a1)
        self.reopen()
        accepted, = history.records(self.db, "accepted")
        self.check_previews(accepted, 0, 90)
        a2 = history.repair(self.engine, self.root, a1, 90)
        self.check_book(180, 270)
        b2 = history.repair(self.engine, self.root, b1, 180)
        self.check_book(180, 90)
        history.accept(self.db, b2)
        a3 = history.repair(self.engine, self.root, a2, 90)
        self.check_book(270, 90)
        self.reopen()
        a4 = history.repair(self.engine, self.root, a3, 0)
        self.check_book(0, 90)
        self.reopen()
        rows = {row["id"]: row for row in history.records(self.db, "all")}
        expected = {a1: (0, 90), a2: (90, 180), a3: (180, 270), a4: (270, 0),
                    b1: (0, 270), b2: (270, 90)}
        self.assertEqual(set(rows), set(expected))
        # 界面可能仍持有第一次接受时的行。应刷新当前方向，保留选中的历史步骤。
        first, then, _, refreshed = pictures(self.workspace, accepted)
        self.assertEqual(refreshed["id"], a1)
        self.check_image(first, FIRST, 0)
        self.check_image(then, FIRST, 90)
        for edit, angles in expected.items():
            with self.subTest(edit=edit):
                self.check_previews(rows[edit], *angles)
        self.assertEqual(rows[a1]["replaced_by"], a2)
        self.assertIsNotNone(rows[b2]["accepted_at"])
        self.assertEqual([r["id"] for r in history.records(self.db)], [a4])
        with self.assertRaises(ValueError):
            history.repair(self.engine, self.root, a2, 90)
        self.assertEqual(self.engine.process(self.path, apply=True).action, "skipped")
        self.detector.assert_not_called()
        self.check_book(0, 90)

    def test_matching_another_known_book_cannot_reuse_previous_page_angles(self):
        ids = self.correct()
        # 完整核验同一份内容也会产生 matched，旧记录应照常可看。
        self.assertEqual(self.engine.process(self.path, apply=True, verify=True).action, "matched")
        first, = history.records(self.db, "all", FIRST)
        self.check_previews(first, 0, 90)
        # 另一册已经在库中登记，替换到相同路径后也会得到 matched。
        other = self.path.with_name("第二卷.cbz")
        with ZipFile(other, "w") as book:
            book.writestr(FIRST, page_bytes((31, 47), 120))
            book.writestr(SECOND, self.raw[SECOND])
        self.detector.side_effect = None
        self.detector.return_value = Decision(0, 0, .99)
        self.assertEqual(self.engine.process(other, apply=True).action, "checked")
        external = other.read_bytes()
        other.replace(self.path)
        self.assertEqual(self.engine.process(self.path, apply=True).action, "matched")
        self.reopen()
        row, = history.records(self.db, "all", FIRST)
        with self.assertRaises(ValueError):
            history.comparison(row)
        with self.assertRaises(ValueError):
            pictures(self.workspace, row)
        with self.assertRaises(ValueError):
            history.repair(self.engine, self.root, ids[FIRST], 90)
        self.assertEqual(self.path.read_bytes(), external)
        self.assert_no_backups()

    def test_external_replacement_blocks_preview_and_write_even_after_new_scan(self):
        ids = self.correct()
        restored = history.repair(self.engine, self.root, ids[FIRST], 0)
        self.write_book({**self.raw, FIRST: page_bytes((31, 47), 175)})
        external = self.path.read_bytes()
        for rescanned in (False, True):
            if rescanned:
                self.detector.side_effect = None
                self.detector.return_value = Decision(0, 0, .99)
                self.assertEqual(self.engine.process(self.path, apply=True).action, "checked")
                self.reopen()
            for row in history.records(self.db, "all"):
                with self.subTest(rescanned=rescanned, edit=row["id"]):
                    with self.assertRaises((ValueError, OSError)):
                        history.comparison(row)
                    with self.assertRaises((ValueError, OSError)):
                        pictures(self.workspace, row)
            with self.assertRaises((ValueError, OSError)):
                history.repair(self.engine, self.root, restored, 90)
            self.assertEqual(self.path.read_bytes(), external)
            self.assert_no_backups()

    def test_failed_replace_does_not_change_original_and_retries_after_reopen(self):
        self.write_book(self.raw)
        original = self.path.read_bytes()
        with patch("comicfix.engine.os.replace", side_effect=OSError("替换失败")):
            with self.assertRaises(OSError):
                self.engine.process(self.path, apply=True)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(history.records(self.db, "all"))
        self.assertFalse(self.db.pending(self.path)["backup"])
        self.assert_no_backups()
        self.reopen()
        self.assertEqual(self.engine.process(self.path, apply=True).action, "corrected")
        self.assertIsNone(self.db.pending(self.path))
        self.assertEqual(history.count(self.db, "all"), 2)
        self.check_book(90, 270)

    def test_queued_edits_recover_after_replace_before_ledger_commit(self):
        ids = self.correct()
        jobs.enqueue(self.db, ids[FIRST], 0, accept_after=True)
        jobs.enqueue(self.db, ids[SECOND], 90)
        batch = [dict(r) for r in self.db.conn.execute("SELECT * FROM repair_queue ORDER BY id")]
        with patch.object(self.db, "finish", side_effect=OSError("登记中断")):
            with self.assertRaises(OSError):
                history.repair_batch(self.engine, self.root, batch)
        self.check_book(0, 0)
        written = self.path.read_bytes()
        self.reopen()
        self.assertFalse(self.db.pending(self.path)["backup"])
        self.assertEqual(jobs.status(self.db)[:2], (2, 0))
        self.assertTrue(jobs._recover(self.db, self.root, self.path, batch))
        self.assertIsNone(self.db.pending(self.path))
        self.assertEqual(jobs.status(self.db)[:2], (0, 0))
        self.assertEqual(self.path.read_bytes(), written)
        first, = history.records(self.db, "accepted")
        second, = history.records(self.db)
        self.assertEqual(first["event"], second["event"])
        self.check_previews(first, 90, 0)
        self.check_previews(second, 270, 0)
        self.detector.assert_not_called()
        self.assert_no_backups()

    def test_unaligned_jpeg_round_trip_retains_full_image_and_preview_direction(self):
        self.path = self.path.with_suffix(".jpg")
        self.raw = {"1": page_bytes((37, 59), 3, "JPEG")}
        self.path.write_bytes(self.raw["1"])
        self.assertEqual(self.engine.process(self.path, apply=True).action, "corrected")
        original, = history.records(self.db)
        self.check_previews(original, 0, 90)
        edit = history.repair(self.engine, self.root, original["id"], 180)
        with Image.open(self.path) as current:
            self.check_image(current, "1", 270)
        self.reopen()
        restored = history.repair(self.engine, self.root, edit, 0)
        with Image.open(self.path) as current:
            self.assertEqual(current.format, "JPEG")
            self.check_image(current, "1", 0)
        rows = {row["id"]: row for row in history.records(self.db, "all")}
        self.check_previews(rows[original["id"]], 0, 90)
        self.check_previews(rows[edit], 90, 270)
        self.check_previews(rows[restored], 270, 0)
        self.assert_no_backups()
