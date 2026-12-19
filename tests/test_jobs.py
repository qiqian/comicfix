"""使用临时书库验证持久队列、同书合批以及文件替换前后的恢复。"""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs
from comicfix.engine import Engine
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


class FastWorker(jobs.RepairWorker):
    QUIET_SECONDS = .03
    MAX_WAIT = .15


class JobTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / "state"
        self.workspace = Workspace(self.state)
        self.events = Queue()
        self.path, self.ids = self.book(1)

    def book(self, number):
        path = self.root / "国漫" / f"测试卷{number}.cbz"
        path.parent.mkdir(exist_ok=True)
        with ZipFile(path, "w") as z:
            for index in range(2):
                image = Image.new("RGB", (10 + index, 20), (number, 70, 80))
                image.putpixel((0, 0), (1, 2, 3))
                stream = BytesIO()
                image.save(stream, "PNG", compress_level=0)
                z.writestr(f"{index}.png", stream.getvalue())
        with self.workspace.use() as db:
            engine = Engine(db, self.root, self.state / "原件备份", lambda _: Decision(0, 90, .5, True))
            engine.process(path, apply=True)
            rows = history.records(db, "review", search=path.name)
            return path, [r["id"] for r in sorted(rows, key=lambda r: r["name"])]

    def start(self):
        worker = FastWorker(self.workspace, self.root, self.root, lambda: self.events.put(True))
        worker.start()
        self.addCleanup(self.close, worker)
        return worker

    def close(self, worker):
        worker.stop()
        worker.join(4)
        self.assertFalse(worker.is_alive())

    def wait(self):
        self.events.get(timeout=5)

    def assert_directions(self, original, angles):
        self.assertFalse((self.state / "原件备份").exists())
        with ZipFile(self.path) as new, ZipFile(BytesIO(original)) as old:
            self.assertEqual(new.namelist(), old.namelist())
            for name in old.namelist():
                if name not in angles:
                    self.assertEqual(new.read(name), old.read(name))
                    continue
                with Image.open(BytesIO(old.read(name))) as source, Image.open(BytesIO(new.read(name))) as saved:
                    expected = source.rotate(-angles[name], expand=True)
                    self.assertEqual(saved.size, expected.size)
                    self.assertEqual(saved.tobytes(), expected.tobytes())

    def test_enqueue_without_reading_book_reopen_batch_and_restore(self):
        original = self.path.read_bytes()
        with self.workspace.use() as db:
            with patch.object(Path, "stat", side_effect=AssertionError("入队访问了原书")):
                with self.assertRaises(ValueError):
                    jobs.enqueue(db, self.ids[0], 0)
                with self.assertRaises(ValueError):
                    jobs.enqueue(db, self.ids[0], 45)
                first = jobs.enqueue(db, self.ids[0], 90)
                with self.assertRaises(ValueError):
                    jobs.enqueue(db, self.ids[0], 180)
                self.assertGreater(jobs.enqueue(db, self.ids[1], 270), first)
            self.assertEqual(jobs.status(db), (2, 0, ""))
            self.assertEqual(history.count(db, "inbox"), 0)
        self.assertEqual(self.path.read_bytes(), original)
        worker = self.start()  # 没有 wake 也要接续上次关闭前的请求。
        self.wait()
        self.assert_directions(original, {"0.png": 90, "1.png": 270})
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            rows = history.records(db, "pending")
            self.assertEqual({r["name"]: r["total"] for r in rows}, {"0.png": 90, "1.png": 270})
            self.assertTrue(all(not row["backup"] and not row["basis"] for row in rows))
            self.assertEqual(len({r["event"] for r in rows}), 1)
            with self.assertRaises(ValueError):
                jobs.enqueue(db, self.ids[0], 90)
            for row in rows:
                jobs.enqueue(db, row["id"], 0)
                worker.wake()
        self.wait()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            with self.assertRaises(ValueError):
                jobs.enqueue(db, rows[0]["id"], 90)
            restored = history.records(db)
            self.assertEqual(len({r["event"] for r in restored}), 1)
            self.assertEqual([r["total"] for r in restored], [0, 0])
        self.assert_directions(original, {"0.png": 0, "1.png": 0})

    def test_migrated_queue_and_confirmed_preview_batch_keep_separate_states(self):
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90)
            db.conn.execute("ALTER TABLE repair_queue DROP COLUMN accept_after")
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[1], 180, accept_after=True)
            self.assertEqual(history.count(db, "accepted"), 0)
        self.start()
        self.wait()
        with self.workspace.use() as db:
            prior, = history.records(db, "pending")
            confirmed, = history.records(db, "accepted")
            self.assertEqual(prior["event"], confirmed["event"])
            self.assertEqual((prior["total"], confirmed["total"]), (90, 180))

    def change(self, queued, angle, name="0.png", signature=None):
        jobs.change_turn(self.workspace, self.path, name, signature or stamp(self.path), queued, angle)

    def queue(self, db):
        return [tuple(r) for r in db.conn.execute("SELECT name,angle,accept_after,error FROM repair_queue ORDER BY id")]

    def test_change_queued_turn_writes_only_the_new_angle(self):
        original = self.path.read_bytes()
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 180, accept_after=True)
            jobs.enqueue(db, self.ids[1], 90, accept_after=True)
            self.change(180, 270)
            # 再改一次时以上次确认的方向为准，旧预览不能覆盖新选择。
            with self.assertRaisesRegex(ValueError, "已变化"):
                self.change(180, 90)
            self.change(270, 90)
            self.assertEqual(self.queue(db), [("0.png", 90, 1, None), ("1.png", 90, 1, None)])
            rows, total, _ = history.accepted_page(db)
            self.assertEqual((total, {r["name"]: r["angle"] for r in rows}), (2, {"0.png": 90, "1.png": 90}))
        self.assertEqual(self.path.read_bytes(), original)
        self.start()
        self.wait()
        self.assert_directions(original, {"0.png": 90, "1.png": 90})
        with self.workspace.use() as db:
            self.assertEqual({r["name"]: r["total"] for r in history.records(db, "accepted")},
                             {"0.png": 90, "1.png": 90})

    def test_change_queued_turn_rejects_stale_preview_and_other_jobs(self):
        with self.workspace.use() as db:
            with self.assertRaises(ValueError):
                self.change(90, 180)  # 没有排队的转向。
            jobs.enqueue(db, self.ids[0], 90, accept_after=True)
            before = self.queue(db)
            for queued, angle in ((90, 90), (90, 45), (0, 90), (90, True), (270, 180)):
                with self.assertRaises(ValueError):
                    self.change(queued, angle)
            with self.assertRaisesRegex(ValueError, "版本已变化"):
                self.change(90, 180, signature="stale")
            with patch.object(db, "pending", return_value={"original": "x"}), \
                    self.assertRaisesRegex(ValueError, "正在写回"):
                self.change(90, 180)
            self.assertEqual(self.queue(db), before)
            db.conn.execute("UPDATE repair_queue SET error='占用'")
            with self.assertRaisesRegex(ValueError, "已变化"):
                self.change(90, 180)
            db.conn.execute("UPDATE repair_queue SET error=NULL")
            # 失败后书锁必须归还，后续操作不受影响。
            self.change(90, 180)
            self.assertEqual(self.queue(db), [("0.png", 180, 1, None)])
            db.conn.execute("DELETE FROM repair_queue")
            jobs.enqueue_join(db, self.ids[0], dict(names=["0.png", "1.png"], angles=[0, 0], vertical=False,
                                                    stamp=stamp(self.path)))
            for name in ("0.png", "1.png"):
                with self.assertRaisesRegex(ValueError, "已变化"):
                    self.change(90, 180, name)

    def test_change_queued_turn_back_keeps_page_as_is(self):
        original = self.path.read_bytes()
        signature = stamp(self.path)
        with self.workspace.use() as db:
            # 第一页有待办，第二页是漏检页，排队时才补建记录。
            with db.conn:
                db.conn.execute("DELETE FROM questions WHERE name='1.png'")
            jobs.enqueue_neighbor_turn(db, self.path, "0.png", signature, 180)
            jobs.enqueue_neighbor_turn(db, self.path, "1.png", signature, 90)
            with patch.object(history, "accept", side_effect=OSError("模拟保存失败")), self.assertRaises(OSError):
                self.change(180, 0)
            self.assertEqual([r[:2] for r in self.queue(db)], [("0.png", 180), ("1.png", 90)])
            self.change(180, 0)
            self.change(90, 0, "1.png")
            self.assertEqual(self.queue(db), [])
            self.assertEqual(history.count(db, "inbox"), 0)
            kept = {r["name"]: r for r in history.records(db, "noop")}
            self.assertEqual(set(kept), {"0.png", "1.png"})
            self.assertEqual(kept["1.png"]["guess"], 0)
            self.assertTrue(all(r["accepted_at"] and r["source_label"] == "人工" for r in kept.values()))
            # 保留后仍可退回待处理，也能重新转向。
            history.accept(db, kept["1.png"]["id"], False)
            row, = history.records(db, "inbox")
            self.assertEqual((row["name"], row["guess"]), ("1.png", 0))
            jobs.enqueue_neighbor_turn(db, self.path, "1.png", signature, 270)
            self.assertEqual([r[:2] for r in self.queue(db)], [("1.png", 270)])
        self.assertEqual(self.path.read_bytes(), original)

    def test_change_queued_turn_of_written_page_is_relative_to_current_book(self):
        original = self.path.read_bytes()
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90, accept_after=True)
        worker = self.start()
        self.wait()
        self.close(worker)
        with self.workspace.use() as db:
            row, = history.records(db, "accepted")
            # 恢复原图存为 0°，三页对照里显示的是实际角度 270°。
            jobs.enqueue(db, row["id"], 0)
            self.change(270, 180)
            self.assertEqual(self.queue(db), [("0.png", 180, 1, None)])
            self.change(180, 0)
            self.assertEqual(self.queue(db), [])
            kept, = history.records(db, "accepted")
            self.assertEqual((kept["id"], kept["total"]), (row["id"], 90))
            jobs.enqueue(db, row["id"], 90, accept_after=True)
            self.change(90, 180)
        self.start()
        self.wait()
        self.assert_directions(original, {"0.png": 270})
        with self.workspace.use() as db:
            latest, = [r for r in history.records(db, "accepted") if not r["replaced_by"]]
            self.assertEqual((latest["angle"], latest["total"]), (180, 270))

    def test_change_during_write_is_refused_instead_of_lost(self):
        original = self.path.read_bytes()
        signature = stamp(self.path)
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90, accept_after=True)
        writing, release = Event(), Event()
        render = history.render

        def slow(*args):
            writing.set()
            self.assertTrue(release.wait(5))
            return render(*args)

        with patch.object(history, "render", slow), ThreadPoolExecutor(max_workers=1) as pool:
            self.start()
            self.assertTrue(writing.wait(5))
            # 写回已读入旧角度但还没登记暂存事务，此时改动必须等书锁，不能误报成功。
            change = pool.submit(self.change, 90, 180, signature=signature)
            with self.assertRaises(TimeoutError):
                change.result(timeout=.3)
            release.set()
            with self.assertRaisesRegex(ValueError, "版本已变化"):
                change.result(timeout=5)
        self.wait()
        self.assert_directions(original, {"0.png": 90})

    def test_interrupted_confirmed_preview_remains_accepted(self):
        self.interrupted(True, accept_after=True)
        self.start()
        self.wait()
        with self.workspace.use() as db:
            self.assertIsNone(db.pending(self.path))
            self.assertEqual(history.count(db, "pending"), 0)
            row, = history.records(db, "accepted")
            self.assertEqual(row["total"], 90)

    def interrupted(self, replaced, accept_after=False):
        replace = os.replace

        def fail_before(src, dst):
            if Path(dst) == self.path:
                raise OSError("模拟写回前中断")
            replace(src, dst)

        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90, accept_after=accept_after)
            engine = Engine(db, self.root, self.state / "原件备份", None)
            batch = [dict(r) for r in db.conn.execute("SELECT * FROM repair_queue")]
            crash = (patch.object(db, "finish", side_effect=OSError("模拟写回后中断")) if replaced
                     else patch("comicfix.engine.os.replace", side_effect=fail_before))
            with crash, self.assertRaisesRegex(OSError, "模拟写回"):
                history.repair_batch(engine, self.root, batch)
            pending = db.pending(self.path)
            self.assertEqual(pending["backup"], "")
            self.assertEqual(digest(self.path), pending["expected" if replaced else "original"])
            return pending

    def test_interrupted_before_replace_restarts_and_adds_another_page(self):
        self.interrupted(False)
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[1], 180)
        self.start()
        self.wait()
        with self.workspace.use() as db:
            self.assertIsNone(db.pending(self.path))
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual({r["total"] for r in history.records(db)}, {90, 180})

    def test_interrupted_after_replace_reconciles_without_writing_again(self):
        self.interrupted(True)
        before = stamp(self.path), digest(self.path)
        with patch.object(history, "repair_batch", side_effect=AssertionError("重复写回")) as repair:
            self.start()
            self.wait()
        repair.assert_not_called()
        self.assertEqual(before, (stamp(self.path), digest(self.path)))
        with self.workspace.use() as db:
            self.assertIsNone(db.pending(self.path))
            self.assertEqual(jobs.status(db), (0, 0, ""))
            row, = history.records(db)
            self.assertEqual((row["action"], row["total"]), ("manual", 90))

    def test_other_page_preview_and_confirmation_during_replace(self):
        original = self.path.read_bytes()
        with self.workspace.use() as db:
            waiting = next(row for row in history.records(db, "review") if row["id"] == self.ids[1])
            jobs.enqueue(db, self.ids[0], 90)
            finish = db.finish
            def before_finish(*args):
                self.assertNotEqual(stamp(self.path), waiting["current_stamp"])
                snapshot = history.preview_row(db, waiting)
                self.assertEqual(db.pending(self.path)["backup"], "")
                self.assertEqual(snapshot["path"], str(self.path))
                self.assertEqual(snapshot["current_stamp"], stamp(self.path))
                self.assertEqual(history.comparison(snapshot)[0].size, (11, 20))
                history.accept(db, waiting["id"])
                return finish(*args)
            with patch.object(db, "finish", side_effect=before_finish):
                self.start()
                self.wait()
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "kept"), 1)
            self.assertEqual(history.count(db, "inbox"), 1)
            self.assert_directions(original, {"0.png": 90})
            updated = history.preview_row(db, waiting)
            self.assertEqual(updated["current_stamp"], stamp(self.path))
            self.assertEqual(history.comparison(updated)[0].size, (11, 20))
            self.path.write_bytes(b"externally replaced")
            with self.assertRaises(ValueError):
                history.comparison(history.preview_row(db, waiting))
            with self.assertRaises(ValueError):
                history.accept(db, waiting["id"], False)

    def test_auto_scan_leaves_queue_and_staging_intact(self):
        pending = self.interrupted(False)
        with self.workspace.use() as db:
            engine = Engine(db, self.root, self.state / "原件备份", None)
            self.assertEqual(engine.process(self.path, apply=True, verify=True).action, "skipped")
            self.assertEqual(db.pending(self.path), pending)
            self.assertEqual(jobs.status(db), (1, 0, ""))
        self.start()
        self.wait()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "pending"), 1)

    def test_manual_decision_during_recheck_wins(self):
        with self.workspace.use() as db:
            with db.conn:
                db.conn.execute("UPDATE questions SET model='earlier'")
            def detector(im):
                if im.width == 10:
                    jobs.enqueue(db, self.ids[0], 270)
                return Decision(90, 90, .99)
            engine = Engine(db, self.root, self.state / "原件备份", detector)
            report = engine.process(self.path, apply=True).report
            self.assertEqual(report.rechecked, ["1.png"])
            self.assertEqual(report.changes, {"1.png": 90})
            self.assertEqual(jobs.status(db), (1, 0, ""))
            self.start()
            self.wait()
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual({r["name"]:r["total"] for r in history.records(db)}, {"0.png":270, "1.png":90})

    def test_transient_sharing_violation_does_not_repeat_batch(self):
        replace, calls = os.replace, []
        def held_for_reading(src, dst):
            if Path(dst) == self.path:
                calls.append(src)
                if len(calls) == 1:
                    error = PermissionError("模拟短暂预览占用")
                    error.winerror = 32
                    raise error
            replace(src, dst)
        with self.workspace.use() as db, patch("comicfix.engine.os.replace", side_effect=held_for_reading):
            jobs.enqueue(db, self.ids[0], 90)
            self.start()
            self.wait()
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(history.count(db, "all"), 1)

    def test_interrupted_after_replace_keeps_later_jobs(self):
        self.interrupted(True)
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[1], 180)
        self.start()
        self.wait()
        self.wait()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            rows = history.records(db)
            self.assertEqual(len({r["event"] for r in rows}), 2)
            self.assertEqual({r["total"] for r in rows}, {90, 180})

    def test_enqueue_during_staging_is_saved_for_next_batch(self):
        entered, proceed = Event(), Event()
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90)
            original_stage = db.stage

            def hold(*args):
                original_stage(*args)
                entered.set()
                if not proceed.wait(4):
                    raise AssertionError("等待模拟写回超时")

            with patch.object(db, "stage", side_effect=hold) as stage:
                worker = self.start()
                try:
                    self.assertTrue(entered.wait(4))
                    jobs.enqueue(db, self.ids[1], 270)
                    self.assertEqual(jobs.status(db), (2, 0, ""))
                    worker.wake()
                finally:
                    proceed.set()
                self.wait()
                self.wait()
                self.assertEqual(stage.call_count, 2)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual({r["total"] for r in history.records(db)}, {90, 270})

    def test_restore_interrupted_after_replace(self):
        original = self.path.read_bytes()
        with self.workspace.use() as db:
            engine = Engine(db, self.root, self.state / "原件备份", None)
            edited = history.repair(engine, self.root, self.ids[0], 90)
            history.accept(db, edited)
            jobs.enqueue(db, edited, 0)
            batch = [dict(r) for r in db.conn.execute("SELECT * FROM repair_queue")]
            with patch.object(db, "finish", side_effect=OSError("模拟中断")), self.assertRaises(OSError):
                history.repair_batch(engine, self.root, batch)
        before = stamp(self.path), digest(self.path)
        self.start()
        self.wait()
        self.assertEqual(before, (stamp(self.path), digest(self.path)))
        self.assert_directions(original, {"0.png": 0})
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            row, = history.records(db)
            self.assertEqual(row["total"], 0)

    def assert_blocked(self, pending):
        before = self.path.read_bytes()
        self.start()
        self.wait()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db)[:2], (0, 1))
            self.assertEqual(db.pending(self.path), pending)
        self.assertEqual(self.path.read_bytes(), before)

    def test_do_not_clear_unrelated_pending(self):
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90)
            db.stage(self.path, digest(self.path), "other", self.root / "backup", Report())
            pending = db.pending(self.path)
            with self.assertRaisesRegex(ValueError, "其他未完成"):
                jobs.enqueue(db, self.ids[1], 90)
            self.assertEqual(jobs.status(db), (1, 0, ""))
        self.assert_blocked(pending)

    def test_do_not_clear_foreign_batch(self):
        pending = self.interrupted(False)
        report = Report(**json.loads(pending["report"]))
        report.manual["items"][0]["job_id"] += 1
        with self.workspace.use() as db:
            db.stage(self.path, pending["original"], pending["expected"], pending["backup"], report)
            pending = db.pending(self.path)
        self.assert_blocked(pending)

    def test_do_not_overwrite_externally_changed_file(self):
        pending = self.interrupted(True)
        self.path.write_bytes(b"new file")
        self.assert_blocked(pending)

    def test_damaged_legacy_backup_does_not_consume_staging_or_job(self):
        pending = self.interrupted(False)
        legacy = self.root / (pending["original"] + ".cbz")
        legacy.write_bytes(b"changed")
        with self.workspace.use() as db:
            db.stage(self.path, pending["original"], pending["expected"], legacy,
                     Report(**json.loads(pending["report"])))
            pending = db.pending(self.path)
        self.assert_blocked(pending)
        with self.workspace.use() as db:
            self.assertIn("备份", jobs.status(db)[2])

    def test_failure_survives_reopen_and_is_only_retried_on_request(self):
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90)
        with patch.object(history, "repair_batch", side_effect=OSError("模拟占用")) as repair:
            worker = self.start()
            self.wait()
            self.close(worker)
            repair.assert_called_once()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db)[:2], (0, 1))
            self.assertIn("模拟占用", jobs.status(db)[2])
            worker = self.start()
            self.assertEqual(jobs.retry(db), 1)
            self.assertEqual(jobs.retry(db), 0)
            worker.wake()
        self.wait()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))

    def test_busy_book_does_not_block_another_book_or_closing(self):
        other, other_ids = self.book(2)
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90)
            jobs.enqueue(db, other_ids[0], 180)
        with self.workspace.book(self.path):
            worker = self.start()
            self.wait()
            self.close(worker)
        with self.workspace.use() as db:
            self.assertTrue(db.queued(self.path))
            self.assertFalse(db.queued(other))

    def test_stop_finishes_active_book_only(self):
        _, other_ids = self.book(2)
        with self.workspace.use() as db:
            jobs.enqueue(db, self.ids[0], 90)
            jobs.enqueue(db, other_ids[0], 180)
        entered, proceed = Event(), Event()
        repair = history.repair_batch

        def hold(*args):
            entered.set()
            if not proceed.wait(4):
                raise AssertionError("测试未释放写回")
            return repair(*args)

        with patch.object(history, "repair_batch", side_effect=hold) as task:
            worker = self.start()
            try:
                self.assertTrue(entered.wait(4))
                worker.stop()
                self.assertTrue(worker.is_alive())
            finally:
                proceed.set()
            self.close(worker)
            task.assert_called_once()
        with self.workspace.use() as db:
            self.assertEqual(jobs.status(db), (1, 0, ""))
            self.assertFalse(db.queued(self.path))

    def test_open_failure_is_reported_and_worker_can_close(self):
        with patch.object(self.workspace, "use", side_effect=OSError("登记库不可用")):
            worker = self.start()
            self.wait()
            self.assertIn("登记库不可用", worker.last_error)
            self.close(worker)
