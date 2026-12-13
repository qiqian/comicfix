"""临时书库中验证同卷合批提交，以及只凭累计角度恢复页面方向。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from comicfix import engine, history, jobs
from comicfix.ledger import Ledger, Workspace, key, now, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


def picture(width):
    image = Image.new("RGB", (width, 31), "white")
    image.putpixel((0, 0), (20, 30, 40))
    data = BytesIO()
    image.save(data, "PNG", compress_level=0)
    return data.getvalue()


def contents(path):
    with ZipFile(path) as book:
        return {name: book.read(name) for name in book.namelist()}


class BatchRepairTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "国漫" / "合订本"
        self.folder.mkdir(parents=True)
        self.db = Ledger(self.root / "state" / "records.sqlite3")
        self.addCleanup(self.db.close)
        self.engine = engine.Engine(self.db, self.root, self.root / "backup", None)

    def package(self, suffix=".cbz"):
        path = self.folder / ("合批" + suffix)
        with ZipFile(path, "w") as book:
            book.comment = suffix.encode()
            if suffix == ".epub":
                book.writestr("mimetype", "application/epub+zip")
                book.writestr("page.xhtml", b'<img src="1.png"/>')
            for i in range(1, 6):
                book.writestr(f"{i}.png", picture(10 + i))
            book.writestr("ComicInfo.xml", b"<ComicInfo/>")
        raw = contents(path)
        self.engine.detector = Mock(side_effect=[
            Decision(90, 90, .99), Decision(270, 270, .99), Decision(0, 90, .5, True),
            Decision(0, 0, .6, True), Decision(0, 0, .99)])
        self.assertEqual(self.engine.process(path, apply=True).action, "corrected")
        self.engine.detector = None
        return path, raw

    def queue(self, path, mapping):
        rows = {r["name"]: r for r in history.records(self.db, "inbox", path.name)}
        for name, angle in mapping.items():
            jobs.enqueue(self.db, rows[name]["id"], angle)
        return [dict(r) for r in self.db.conn.execute(
            "SELECT * FROM repair_queue WHERE path_key=? ORDER BY id", (key(path),))]

    def assert_pixels(self, data, original, clockwise=0):
        with Image.open(BytesIO(data)) as actual, Image.open(BytesIO(original)) as source:
            expected = source.rotate(-clockwise, expand=True)
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.mode, expected.mode)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def assert_members(self, current, before, angles):
        self.assertEqual(list(current), list(before))
        for name, data in before.items():
            if name in angles:
                self.assert_pixels(current[name], data, angles[name])
            else:
                self.assertEqual(current[name], data, name)

    def test_packages_one_copy_and_one_render_per_batch(self):
        for suffix in (".cbz", ".zip", ".epub"):
            with self.subTest(suffix=suffix):
                path, raw = self.package(suffix)
                before = contents(path)
                batch = self.queue(path, {"1.png": 0, "2.png": 180, "3.png": 270, "4.png": 90})
                self.assertEqual(history.count(self.db, "inbox", path.name), 0)
                with patch.object(history, "_copy", wraps=history._copy) as copy, \
                        patch.object(history, "render", wraps=history.render) as render, \
                        patch.object(self.engine, "commit", wraps=self.engine.commit) as commit:
                    self.assertEqual(history.repair_batch(self.engine, self.root, batch), 4)
                render.assert_called_once()
                deltas = {"1.png": 270, "2.png": 180, "3.png": 270, "4.png": 90}
                self.assertEqual(render.call_args.args[2].changes, deltas)
                commit.assert_called_once()
                copy.assert_called_once()
                self.assertEqual(copy.call_args.args[0], path)
                self.assertEqual(render.call_args.args[0], copy.call_args.args[1])
                self.assertFalse((self.root / "backup").exists())
                items = commit.call_args.args[-1].manual["items"]
                self.assertEqual([i["job_id"] for i in items], [j["id"] for j in batch])
                self.assertEqual([i["total"] for i in items], [0, 90, 270, 90])
                self.assertEqual(jobs.status(self.db)[:2], (0, 0))
                rows = history.records(self.db, "pending", path.name)
                self.assertEqual(len(rows), 4)
                self.assertEqual(len({r["event"] for r in rows}), 1)
                self.assertEqual(len({r["basis_sha"] for r in rows}), 2)
                self.assertTrue(all(not r["backup"] and not r["basis"] for r in rows))
                current = contents(path)
                self.assert_members(current, before, deltas)
                self.assert_members(current, raw, {"1.png": 0, "2.png": 90, "3.png": 270, "4.png": 90})
                # 三页初次修改时间不同，均只需复制一次现书，按各自累计角度反转。
                second = self.queue(path, {"2.png": 0, "3.png": 0, "4.png": 0})
                with patch.object(history, "_copy", wraps=history._copy) as copy, \
                        patch.object(history, "render", wraps=history.render) as render:
                    history.repair_batch(self.engine, self.root, second)
                copy.assert_called_once()
                self.assertEqual(copy.call_args.args[0], path)
                render.assert_called_once()
                back = {"2.png": 270, "3.png": 90, "4.png": 270}
                self.assertEqual(render.call_args.args[2].changes, back)
                restored = contents(path)
                self.assert_members(restored, current, back)
                self.assert_members(restored, raw, {name: 0 for name in deltas})
                self.assertFalse((self.root / "backup").exists())

    def test_old_pdf_history_retained_but_never_queued_retried_or_written(self):
        path = self.folder / "图文.PdF"
        path.write_bytes(b"%PDF-1.7")
        before = stamp(path)
        self.db.finish(path, before, digest(path), "corrected",
                       Report(pages=2, turned={"1": {"angle": 90}},
                              review={"2": {"guess": 180, "score": .5}}), "0" * 64, "")
        edit, = history.records(self.db, "all")
        question = -self.db.conn.execute("SELECT id FROM questions").fetchone()[0]
        self.assertEqual(history.count(self.db, "inbox"), 0)
        self.assertEqual(history.records(self.db, "inbox"), [])
        for edit_id in (edit["id"], question):
            with self.assertRaises(ValueError):
                history.accept(self.db, edit_id)
            with self.assertRaisesRegex(ValueError, "PDF"):
                jobs.enqueue(self.db, edit_id, 90)
            with self.assertRaisesRegex(ValueError, "PDF"):
                history.repair(self.engine, self.root, edit_id, 90)

        # 模拟旧程序留下的一条排队任务和一条写回失败的任务。
        with self.db.conn:
            self.db.conn.executemany("""
                INSERT INTO repair_queue(edit_id,path_key,path,name,angle,created_at,error)
                VALUES(?,?,?,?,90,?,?)""", [
                    (edit["id"], key(path), str(path), "1", now(), None),
                    (question, key(path), str(path), "2", now(), "旧版错误")])
        self.assertEqual(jobs.status(self.db), (0, 0, ""))
        self.assertEqual(jobs.retry(self.db), 0)
        worker = jobs.RepairWorker(Workspace(self.root / "state"), self.root, self.root, Mock())
        with patch.object(jobs, "_recover") as recover, patch.object(history, "repair_batch") as repair:
            worker._drain(self.db)
            recover.assert_not_called()
            repair.assert_not_called()
        self.assertEqual(dict(self.db.conn.execute("SELECT edit_id,error FROM repair_queue")),
                         {edit["id"]: None, question: "旧版错误"})
        self.assertEqual(history.records(self.db, "all"), [edit])
        self.assertEqual(stamp(path), before)
        self.assertEqual(path.read_bytes(), b"%PDF-1.7")

    def test_picture(self):
        path = self.folder / "封面.png"
        image = picture(12)
        path.write_bytes(image)
        self.engine.detector = Mock(return_value=Decision(0, 90, .5, True))
        self.engine.process(path, apply=True)
        history.repair_batch(self.engine, self.root, self.queue(path, {"1": 90}))
        with Image.open(path) as changed:
            self.assertEqual(changed.size, (31, 12))
        history.repair_batch(self.engine, self.root, self.queue(path, {"1": 0}))
        self.assert_pixels(path.read_bytes(), image)
        self.assertFalse((self.root / "backup").exists())

    def test_failed_queue_is_hidden_and_cannot_be_accepted(self):
        path, _ = self.package()
        batch = self.queue(path, {"1.png": 0, "3.png": 90})
        with self.db.conn:
            self.db.conn.execute("UPDATE repair_queue SET error='临时写入失败'")
        self.assertEqual(history.count(self.db, "pending"), 1)
        self.assertEqual(history.count(self.db, "review"), 1)
        visible = history.records(self.db, "inbox")
        self.assertEqual([r["name"] for r in visible], ["2.png", "4.png"])
        self.assertEqual(history.position(self.db, visible[1]["id"], "inbox"), 1)
        self.assertEqual(history.count(self.db, "all"), 2)
        for job in batch:
            with self.assertRaises(ValueError):
                history.accept(self.db, job["edit_id"])
            with self.assertRaises(ValueError):
                history.repair(self.engine, self.root, job["edit_id"], 180)
        self.assertEqual(jobs.status(self.db)[:2], (0, 2))
        self.assertEqual(jobs.retry(self.db), 2)
        history.repair_batch(self.engine, self.root, batch)
        self.assertEqual(jobs.status(self.db)[:2], (0, 0))

    def test_mixed_source_events_and_single_page_compatibility(self):
        path, raw = self.package()
        latest = history.repair(self.engine, self.root, history.records(self.db, "pending")[0]["id"], 90)
        new_row = history.records(self.db, "pending")[0]
        self.assertEqual(new_row["id"], latest)
        self.assertEqual(new_row["name"], "2.png")
        batch = self.queue(path, {"2.png": 180, "1.png": 0, "4.png": 90})
        history.repair_batch(self.engine, self.root, batch)
        self.assert_members(contents(path), raw, {"1.png": 0, "2.png": 180, "4.png": 90})
        self.assertEqual(history.count(self.db, "review"), 1)
        for name in ("2.png", "4.png"):
            row, = history.records(self.db, "pending", name)
            history.repair(self.engine, self.root, row["id"], 0)
        self.assert_members(contents(path), raw, {"1.png": 0, "2.png": 0, "4.png": 0})
        self.assertFalse((self.root / "backup").exists())

    def test_invalid_or_changed_job_never_partially_replaces_book(self):
        path, _ = self.package()
        before = path.read_bytes()
        batch = self.queue(path, {"1.png": 0, "4.png": 90})
        for invalid in ([], [batch[0], batch[0]], [batch[0], dict(batch[1], angle=180)],
                        [batch[0], dict(batch[1], path_key="另一册")], [batch[0], dict(batch[1], id=999)]):
            with self.assertRaises(ValueError):
                history.repair_batch(self.engine, self.root, invalid)
        # 模拟当前书复制后的哈希不符。即使时间戳没变也不能写入。
        with patch.object(history, "_copy", return_value="0" * 64), self.assertRaisesRegex(ValueError, "哈希"):
            history.repair_batch(self.engine, self.root, batch)
        with patch.object(history, "render", side_effect=OSError("工作盘空间不足")), self.assertRaises(OSError):
            history.repair_batch(self.engine, self.root, batch)
        self.assertFalse((self.root / "backup").exists())
        self.assertEqual(path.read_bytes(), before)
        self.assertIsNone(self.db.pending(path))
        self.assertEqual(jobs.status(self.db)[:2], (2, 0))
        path.write_bytes(b"external replacement")
        with self.assertRaises(ValueError):
            history.repair_batch(self.engine, self.root, batch)
        self.assertEqual(path.read_bytes(), b"external replacement")
        self.assertEqual(jobs.status(self.db)[:2], (2, 0))


if __name__ == "__main__":
    unittest.main()
