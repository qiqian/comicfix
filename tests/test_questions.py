"""临时书库验证待复核页、保持原样、实际修复与恢复原向之间的转换。"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from comicfix.engine import Engine, PreviewStopped
from comicfix.history import accept, comparison, count, position, records, repair
from comicfix.ledger import Ledger, key, stamp
from comicfix.vision import Decision, digest


FIRST = "图/01.png"
SECOND = "图/02.png"


def picture(width, color, *, compress_level=0):
    image = Image.new("RGB", (width, 20), color)
    image.putpixel((0, 0), (1, 2, 3))
    stream = BytesIO()
    image.save(stream, "PNG", compress_level=compress_level)
    return stream.getvalue()


class QuestionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.book = self.root / "日漫" / "测试合集" / "第1卷.cbz"
        self.book.parent.mkdir(parents=True)
        with ZipFile(self.book, "w") as archive:
            archive.writestr(FIRST, picture(11, "red"))
            archive.writestr(SECOND, picture(12, "green"))
        self.original = self.book.read_bytes()
        self.detect = Mock(side_effect=lambda image: Decision(0, 90 if image.width == 11 else 0, .5, True))
        self.connect()
        self.addCleanup(lambda: self.db.close())
        self.assertEqual(self.engine.process(self.book, apply=True).action, "checked")
        self.rows = {r["name"]: r for r in records(self.db, "review")}
        self.assertEqual(set(self.rows), {FIRST, SECOND})
        self.detect.reset_mock()

    def connect(self):
        self.db = Ledger(self.root / "state" / "records.sqlite3")
        self.engine = Engine(self.db, self.root, self.root / "backups", self.detect)

    def mark_old(self, path):
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET model='old' WHERE path_key=?", (key(path),))

    def assert_picture(self, data, source, clockwise=0):
        self.assertFalse((self.root / "backups").exists())
        with Image.open(BytesIO(data)) as saved, Image.open(BytesIO(source)) as original:
            expected = original.rotate(-clockwise, expand=True)
            self.assertEqual(saved.size, expected.size)
            self.assertEqual(saved.tobytes(), expected.tobytes())

    def assert_manual_origin(self, row):
        self.assertFalse(row["backup"])
        self.assertEqual(row["basis"], "")
        self.assertEqual(row["basis_sha"], sha256(self.original).hexdigest())
        self.assertFalse((self.root / "backups").exists())

    def test_list_preview_keep_reopen_and_undo(self):
        rows = records(self.db, "review")
        self.assertEqual(count(self.db, "review", "第1卷"), 2)
        self.assertEqual(count(self.db, "review", "另一册"), 0)
        self.assertEqual(count(self.db, "all"), 0)
        self.assertEqual(records(self.db, "review", "01.PNG"), [self.rows[FIRST]])
        for index, row in enumerate(rows):
            self.assertLess(row["id"], 0)
            self.assertEqual(row["action"], "question")
            self.assertEqual(row["total"], 0)
            self.assertIsNone(row["accepted_at"])
            self.assertIsNone(row["replaced_by"])
            self.assertEqual(position(self.db, row["id"], "review"), index)
            self.assertEqual(records(self.db, "review", limit=1, offset=index), [row])
        before, suggested = comparison(self.rows[FIRST])
        self.assertEqual((before.size, suggested.size), ((11, 20), (20, 11)))
        self.assertEqual(suggested.getpixel((19, 0)), (1, 2, 3))
        before, suggested = comparison(self.rows[SECOND])
        self.assertEqual(before.tobytes(), suggested.tobytes())
        qid = self.rows[FIRST]["id"]
        accept(self.db, qid)
        self.db.close()
        self.connect()
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")
        self.detect.assert_not_called()
        self.assertEqual(records(self.db, "review"), [self.rows[SECOND]])
        kept, = records(self.db, "kept")
        self.assertEqual(kept["id"], qid)
        self.assertTrue(kept["accepted_at"])
        self.assertEqual(position(self.db, qid, "kept"), 0)
        accept(self.db, qid, False)
        self.assertEqual(count(self.db, "kept"), 0)
        self.assertEqual(records(self.db, "review"), rows)
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_upgrade_existing_reports_to_questions_only_once(self):
        # 仅在测试用临时库中还原旧表结构。原始清单保留，人工确认不应被下次启动覆盖。
        with self.db.conn:
            self.db.conn.execute("DROP TABLE questions")
            self.db.conn.execute("PRAGMA user_version=0")
        self.db.close()
        self.connect()
        self.assertEqual({row["name"] for row in records(self.db, "review")}, {FIRST, SECOND})
        accept(self.db, records(self.db, "review")[0]["id"])
        self.db.close()
        self.connect()
        self.assertEqual(count(self.db, "review"), 1)
        self.assertEqual(count(self.db, "kept"), 1)
        self.assertEqual(self.db.details(self.book, stamp(self.book))["review"], 1)
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")
        self.detect.assert_not_called()

    def test_explicit_angle_and_restore_same_book(self):
        qid = self.rows[FIRST]["id"]
        other = self.rows[SECOND]["id"]
        accept(self.db, other)
        with self.assertRaises(ValueError):
            repair(self.engine, self.root, qid, 0)
        # 建议右转，用户选择左转，应以用户指定的当前原页方向为准。
        edit = repair(self.engine, self.root, qid, 270)
        self.assertGreater(edit, 0)
        self.assertEqual(count(self.db, "review"), 0)
        self.assertEqual([row["id"] for row in records(self.db, "kept")], [other])
        manual, = records(self.db)
        self.assertEqual((manual["id"], manual["total"], manual["action"]), (edit, 270, "manual"))
        self.assert_manual_origin(manual)
        before, after = comparison(manual)
        self.assertEqual((before.size, after.size), ((11, 20), (20, 11)))
        self.assertEqual(before.getpixel((0, 0)), (1, 2, 3))
        self.assertEqual(after.getpixel((0, 10)), (1, 2, 3))
        with ZipFile(self.book) as current, ZipFile(BytesIO(self.original)) as old:
            self.assert_picture(current.read(FIRST), old.read(FIRST), 270)
            self.assertEqual(current.read(SECOND), old.read(SECOND))
        with self.assertRaises(ValueError):
            accept(self.db, qid)
        with self.assertRaises(ValueError):
            repair(self.engine, self.root, qid, 180)
        self.db.close()
        self.connect()
        repair(self.engine, self.root, edit, 0)
        with ZipFile(self.book) as current, ZipFile(BytesIO(self.original)) as old:
            self.assert_picture(current.read(FIRST), old.read(FIRST))
            self.assertEqual(current.read(SECOND), old.read(SECOND))
        self.assertEqual(count(self.db, "review"), 0)
        self.assertEqual(count(self.db, "kept"), 1)
        # 已确认原样的页也可以重新选择角度。
        self.assertGreater(repair(self.engine, self.root, other, 180), 0)
        self.assertEqual(count(self.db, "kept"), 0)
        self.detect.assert_not_called()

    def test_recover_after_file_written(self):
        qid = self.rows[FIRST]["id"]
        with patch.object(self.db, "finish", side_effect=OSError("模拟中断")), self.assertRaises(OSError):
            repair(self.engine, self.root, qid, 90)
        self.assertEqual(self.db.pending(self.book)["backup"], "")
        written = self.book.read_bytes()
        self.db.close()
        self.connect()
        self.assertEqual(self.engine.process(self.book, apply=True).action, "recovered")
        self.assertEqual(self.book.read_bytes(), written)
        self.assertEqual([r["name"] for r in records(self.db, "review")], [SECOND])
        manual, = records(self.db)
        self.assert_manual_origin(manual)
        repair(self.engine, self.root, manual["id"], 0)
        with ZipFile(self.book) as current, ZipFile(BytesIO(self.original)) as old:
            self.assert_picture(current.read(FIRST), old.read(FIRST))
            self.assertEqual(current.read(SECOND), old.read(SECOND))
        self.detect.assert_not_called()

    def test_review_alongside_an_automatic_edit(self):
        self.detect.side_effect = lambda image: (
            Decision(90, 90, .99) if image.width == 14 else Decision(0, 180, .55, True))
        other = self.book.with_name("第2卷.cbz")
        with ZipFile(other, "w") as archive:
            archive.writestr(FIRST, picture(14, "blue"))
            archive.writestr(SECOND, picture(15, "yellow"))
        self.assertEqual(self.engine.process(other, apply=True).action, "corrected")
        corrected = other.read_bytes()
        question, = records(self.db, "review", "第2卷")
        automatic, = records(self.db, "pending", "第2卷")
        self.assertEqual((question["name"], automatic["name"]), (SECOND, FIRST))
        edit = repair(self.engine, self.root, question["id"], 180)
        self.assertEqual(count(self.db, "pending", "第2卷"), 2)
        self.assertEqual(count(self.db, "review", "第2卷"), 0)
        repair(self.engine, self.root, edit, 0)
        with ZipFile(other) as saved, ZipFile(BytesIO(corrected)) as expected:
            self.assertEqual(saved.read(FIRST), expected.read(FIRST))
            second = saved.read(SECOND)
            self.assert_picture(second, expected.read(SECOND))
        repair(self.engine, self.root, automatic["id"], 0)
        with ZipFile(other) as restored:
            self.assert_picture(restored.read(FIRST), picture(14, "blue"))
            self.assertEqual(restored.read(SECOND), second)

    def test_standalone_restores_previously_seen_hash(self):
        other = self.book.with_name("单页.png")
        # 此例专测哈希重合时的状态，使用与默认 PNG 编码一致的压缩级别。
        original = picture(16, "red", compress_level=6)
        other.write_bytes(original)
        original_sha = digest(other)
        self.engine.process(other, apply=True)
        row, = records(self.db, "review", "单页")
        self.assertEqual(row["guess"], 0)
        edit = repair(self.engine, self.root, row["id"], 90)
        repair(self.engine, self.root, edit, 0)
        self.assert_picture(other.read_bytes(), original)
        self.assertEqual(digest(other), original_sha)
        self.assertEqual(count(self.db, "review", "单页"), 0)
        self.db.close()
        self.connect()
        self.assertEqual(count(self.db, "review", "单页"), 0)

    def test_upgrade_only_rechecks_open_questions_and_preserves_edit_history(self):
        other = self.book.with_name("升级测试.cbz")
        third, fourth, fifth = "图/03.png", "图/04.png", "图/05.png"
        names = (FIRST, SECOND, third, fourth, fifth)
        with ZipFile(other, "w") as archive:
            for width, name in enumerate(names, start=10):
                archive.writestr(name, picture(width, "red"))
        # 一张已接受的自动修改，一张保持原样，一张正常页，两张未确认。
        self.detect.side_effect = [Decision(90, 90, .97), Decision(0, 180, .5, True),
                                   Decision(0, 0, .99), Decision(0, 270, .5, True),
                                   Decision(0, 0, .5, True)]
        self.engine.process(other, apply=True)
        edit, = records(self.db, "pending", "升级测试")
        kept = next(r for r in records(self.db, "review", "升级测试") if r["name"] == SECOND)
        accept(self.db, edit["id"])
        accept(self.db, kept["id"])
        before = other.read_bytes()
        self.mark_old(other)
        self.assertEqual(self.db.recheck(other, digest(other)), {fourth, fifth})
        seen = []

        def predict(image):
            seen.append(image.width)
            return Decision(180, 180, .99)

        self.detect.side_effect = predict
        with patch.object(self.db, "reused_report", side_effect=AssertionError("不得复用旧报告")), \
                patch.object(self.engine, "commit", wraps=self.engine.commit) as commit:
            outcome = self.engine.process(other, apply=True)
            commit.assert_called_once()
        self.assertEqual(seen, [13, 14])
        self.assertFalse(outcome.reused)
        self.assertEqual(outcome.report.pages, 2)
        self.assertEqual(outcome.report.rechecked, [fourth, fifth])
        self.assertEqual(outcome.report.changes, {fourth: 180, fifth: 180})
        with ZipFile(other) as new, ZipFile(BytesIO(before)) as old:
            for name in names[:3]:
                self.assertEqual(new.read(name), old.read(name))
        self.assertEqual(self.db.details(other, stamp(other))["pages"], 5)
        self.assertEqual([r["id"] for r in records(self.db, "accepted", "升级测试")], [edit["id"]])
        self.assertEqual([r["id"] for r in records(self.db, "kept", "升级测试")], [kept["id"]])
        self.assertEqual(count(self.db, "pending", "升级测试"), 2)
        self.assertEqual(self.engine.process(other, apply=True).action, "skipped")
        self.assertEqual(seen, [13, 14])
        repair(self.engine, self.root, edit["id"], 0)
        with ZipFile(other) as restored:
            self.assert_picture(restored.read(FIRST), picture(10, "red"))

    def test_recheck_unchanged_file_does_not_loop(self):
        accept(self.db, self.rows[FIRST]["id"])
        self.mark_old(self.book)
        start = stamp(self.book)
        self.detect.side_effect = [Decision(0, 270, .63, True)]
        result = self.engine.process(self.book, apply=True, verify=True)
        self.assertEqual(result.action, "checked")
        self.assertEqual(result.report.rechecked, [SECOND])
        self.assertEqual(result.report.pages, 1)
        self.assertEqual(stamp(self.book), start)
        self.assertEqual(self.book.read_bytes(), self.original)
        self.assertEqual(self.db.recheck(self.book, digest(self.book)), set())
        row, = records(self.db, "review")
        self.assertEqual((row["name"], row["guess"]), (SECOND, 270))
        self.assertEqual(count(self.db, "kept"), 1)
        self.db.close()
        self.connect()
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")
        self.detect.assert_called_once()

    def test_same_hash_matches_share_decisions_but_not_keep_choices(self):
        def copy_book(name):
            path = self.book.with_name(name + ".cbz")
            path.write_bytes(self.original)
            self.assertEqual(self.engine.process(path, apply=True).action, "matched")
            return path

        other = copy_book("另一份")
        accept(self.db, self.rows[FIRST]["id"])
        other_keep = next(r for r in records(self.db, "review", "另一份") if r["name"] == SECOND)
        accept(self.db, other_keep["id"])
        self.mark_old(self.book)
        self.mark_old(other)
        kept = records(self.db, "kept")
        sha = digest(self.book)
        # 第一份仅重判第二页，确认原向。未判的第一页仍属于旧模型。
        self.detect.side_effect = [Decision(0, 0, .99), Decision(0, 270, .58, True)]
        result = self.engine.process(self.book, apply=True)
        self.assertEqual(result.report.rechecked, [SECOND])
        self.assertEqual(digest(self.book), sha)
        self.db.close()
        self.connect()
        self.assertEqual(records(self.db, "kept"), kept)
        self.assertEqual(self.db.recheck(self.book, sha), set())
        self.assertEqual(self.db.recheck(other, sha), {FIRST})
        third = copy_book("新增副本")
        self.assertEqual([r["name"] for r in records(self.db, "review", "新增副本")], [FIRST])
        self.assertEqual(self.db.recheck(third, sha), {FIRST})
        # 新副本的第一页经新版复核仍存疑。下一个副本继承新建议，不能再次推理。
        self.assertEqual(self.engine.process(third, apply=True).report.rechecked, [FIRST])
        fourth = copy_book("再次复制")
        row, = records(self.db, "review", "再次复制")
        self.assertEqual((row["name"], row["guess"]), (FIRST, 270))
        self.assertEqual(self.engine.process(fourth, apply=True).action, "skipped")
        self.assertEqual(records(self.db, "kept"), kept)
        self.assertEqual(self.engine.process(self.book, apply=True).action, "skipped")
        self.assertEqual(self.detect.call_count, 2)

    def test_upright_recheck_updates_shared_report_without_losing_rotations(self):
        path = self.book.with_name("含已改页.cbz")
        with ZipFile(path, "w") as archive:
            archive.writestr(FIRST, picture(16, "red"))
            archive.writestr(SECOND, picture(17, "blue"))
        self.detect.side_effect = [Decision(90, 90, .99), Decision(0, 180, .51, True), Decision(0, 0, .99)]
        self.engine.process(path, apply=True)
        original = self.db.details(path, stamp(path))
        edit, = records(self.db, "pending", "含已改页")
        accept(self.db, edit["id"])
        self.mark_old(path)
        result = self.engine.process(path, apply=True)
        self.assertEqual(result.report.rechecked, [SECOND])
        self.assertEqual(digest(path), original["sha256"])
        matched = path.with_name("已解决页的副本.cbz")
        matched.write_bytes(path.read_bytes())
        self.assertEqual(self.engine.process(matched, apply=True).action, "matched")
        self.assertEqual(self.engine.process(matched, apply=True).action, "skipped")
        saved = self.db.conn.execute("SELECT * FROM results WHERE sha256=?", (digest(path),)).fetchone()
        self.assertEqual((saved["pages"], saved["turned"], saved["review"]), (2, 1, 0))
        report = json.loads(saved["report"])
        self.assertEqual(report["review"], {})
        self.assertEqual(report["turned"], json.loads(original["report"])["turned"])
        self.assertEqual(count(self.db, "review", "已解决页的副本"), 0)
        self.assertEqual(count(self.db, "accepted", "含已改页"), 1)
        repair(self.engine, self.root, edit["id"], 0)
        with ZipFile(path) as restored:
            self.assert_picture(restored.read(FIRST), picture(16, "red"))
            self.assertEqual(restored.read(SECOND), picture(17, "blue"))
        self.assertEqual(self.detect.call_count, 3)

    def test_recheck_resumes_partial_pages_and_recovers_after_replace(self):
        self.mark_old(self.book)
        stop = Event()
        self.detect.side_effect = [Decision(90, 90, .95), Decision(0, 0, .99)]

        def cancel(event):
            if event["kind"] == "page":
                stop.set()

        with self.assertRaises(PreviewStopped):
            self.engine.process(self.book, apply=True, progress=cancel, stop=stop)
        self.assertEqual(self.book.read_bytes(), self.original)
        self.assertEqual(set(self.db.partial(digest(self.book))), {FIRST})
        self.db.close()
        self.connect()
        with patch.object(self.db, "finish", side_effect=OSError("模拟断电")), self.assertRaises(OSError):
            self.engine.process(self.book, apply=True)
        written = self.book.read_bytes()
        self.assertNotEqual(written, self.original)
        self.db.close()
        self.connect()
        self.assertEqual(self.engine.process(self.book, apply=True).action, "recovered")
        self.assertEqual(self.book.read_bytes(), written)
        self.assertEqual(self.detect.call_count, 2)
        self.assertEqual(count(self.db, "review"), 0)
        edit, = records(self.db, "pending")
        self.assertEqual((edit["name"], edit["action"]), (FIRST, "rechecked"))
        repair(self.engine, self.root, edit["id"], 0)

    def test_cli_skips_pdf_only_and_rechecks_only_pending_comic_pages(self):
        from comicfix.pages import Report
        from correct import main

        # 旧版未完成的任务中既有 PDF 也有漫画，且两者都有旧模型存疑记录。
        path = self.book.with_suffix(".PDF")
        path.write_bytes(b"%PDF-1.7")
        before = stamp(path)
        self.db.finish(path, before, digest(path), "checked",
                       Report(pages=1, review={"1": {"guess": 90, "score": .7}}, model="old"))
        accept(self.db, self.rows[FIRST]["id"])
        self.mark_old(self.book)
        self.db.remember([str(path), str(self.book)])
        targets = self.db.resume()
        self.db.close()
        events = []
        model = Mock(side_effect=[Decision(90, 90, .99)])
        model.device = "模拟"
        factory = Mock(return_value=model)
        options = dict(library=self.root, home=self.root, state=self.root / "state",
                       output=lambda _: None, progress=events.append, detector_factory=factory)
        try:
            for action in ("status", "review", "apply"):
                self.assertEqual(main([action, str(path)], **options), 0)
            self.assertFalse(any(e["kind"] in ("file", "page") for e in events))
            factory.assert_not_called()
            for _ in range(2):
                self.assertEqual(main(["apply", *targets], **options), 0)
        finally:
            self.connect()
        factory.assert_called_once()
        model.assert_called_once()
        self.assertEqual([(e["name"], e["total"]) for e in events if e["kind"] == "page"], [(SECOND, 1)])
        self.assertEqual([e["path"] for e in events if e["kind"] == "file"], [str(self.book)] * 2)
        self.assertEqual([r["name"] for r in records(self.db, "inbox")], [SECOND])
        self.assertEqual(count(self.db, "inbox", ".pdf"), 0)
        self.assertEqual(self.db.resume(), [])
        self.assertEqual(stamp(path), before)
        self.assertEqual(path.read_bytes(), b"%PDF-1.7")
        self.assertEqual(self.db.conn.execute("SELECT COUNT(*) FROM history WHERE path=?",
                                              (str(path),)).fetchone()[0], 1)
        self.assertEqual(self.db.conn.execute("SELECT model,confirmed_at FROM questions WHERE path_key=?",
                                              (key(path),)).fetchone()[:], ("old", None))

    def test_reject_external_replacement(self):
        row = self.rows[FIRST]
        with ZipFile(self.book, "w") as new:
            new.writestr(FIRST, picture(11, "blue"))
        changed = self.book.read_bytes()
        with self.assertRaises((OSError, ValueError)):
            comparison(row)
        with self.assertRaises((OSError, ValueError)):
            accept(self.db, row["id"])
        with self.assertRaises((OSError, ValueError)):
            repair(self.engine, self.root, row["id"], 90)
        self.assertEqual(self.book.read_bytes(), changed)
        self.assertEqual(count(self.db, "kept"), 0)
        self.assertEqual(self.engine.process(self.book, apply=True).action, "checked")
        replacement, = records(self.db, "review")
        self.assertNotEqual(replacement["id"], row["id"])
        with self.assertRaises(ValueError):
            repair(self.engine, self.root, row["id"], 90)
        self.assertEqual(self.book.read_bytes(), changed)


if __name__ == "__main__":
    unittest.main()
