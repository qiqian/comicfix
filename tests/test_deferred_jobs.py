"""在临时进度库中验证按书等待、恢复及安全停止，不读取用户书库。"""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, pairscan
from comicfix.engine import Engine
from comicfix.ledger import Workspace, key, now, stamp
from comicfix.pages import Report
from comicfix.vision import digest


class DeferredJobs(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = Workspace(self.root / "state", precheck=True)
        self.folder = self.root / "日漫"
        self.folder.mkdir()

    def book(self, db, title="甲", pages=3):
        path = self.folder / (title + ".cbz")
        with ZipFile(path, "w") as z:
            z.comment = title.encode()
            for i in range(pages):
                with Image.new("RGB", (22+i, 30), (15, i, 70)) as im, BytesIO() as buf:
                    im.save(buf, "PNG")
                    z.writestr(f"{i}.png", buf.getvalue())
        review = {f"{i}.png": {} for i in range(pages)}
        db.finish(path, stamp(path), digest(path), "checked", Report(pages=pages, review=review))
        rows = history.records(db, "inbox", path.name)
        return path, [r["id"] for r in sorted(rows, key=lambda r: r["name"])]

    def join(self, db, path, page, i=0):
        spec = dict(names=[f"{i}.png", f"{i+1}.png"], stamp=stamp(path), angles=[0, 0], vertical=False)
        jobs.enqueue_join(db, page, spec)

    def start(self):
        waiting = Event()
        class Worker(jobs.RepairWorker):
            INBOX_POLL = .02

            def _wait_for_change(self, db, changes):
                waiting.set()
                return super()._wait_for_change(db, changes)

        worker = Worker(self.workspace, self.root, self.root, lambda: None, defer_inbox=True)
        worker.start()
        self.addCleanup(self.stop, worker)
        return worker, waiting

    def stop(self, worker):
        worker.stop()
        worker.join(5)
        self.assertFalse(worker.is_alive())

    def until(self, condition):
        end = monotonic() + 5
        while not condition():
            if monotonic() > end:
                self.fail("等待写回超时")
            sleep(.01)

    def test_two_queued_pages_do_not_block_themselves_and_restart_waits(self):
        with self.workspace.use() as db:
            path, ids = self.book(db)
            before = digest(path)
            self.join(db, path, ids[0])
            self.assertEqual(history.count(db, "inbox"), 1)
            self.assertEqual(jobs.deferred_count(db), 1)
        worker, waiting = self.start()
        self.assertTrue(waiting.wait(5))
        self.stop(worker)
        with self.workspace.use() as db:
            worker, waiting = self.start()
            self.assertTrue(waiting.wait(5))
            self.assertEqual(digest(path), before)
            self.assertTrue(self.workspace.book(path).acquire(blocking=False))
            self.workspace.book(path).release()
            # 保留原图不再入队，也没有显式 wake。
            history.accept(db, ids[2])
            self.until(lambda: not db.queued(path))
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "joined"), 1)
            self.assertEqual(history.count(db, "kept"), 1)

    def test_ai_in_flight_does_not_hold_other_books(self):
        with self.workspace.use() as db:
            path, ids = self.book(db)
            other, second = self.book(db, "乙", 2)
            with db.conn:
                db.conn.execute("""UPDATE questions SET review_token='test',review_until=unixepoch()+600
                                    WHERE id=?""", (-ids[2],))
            self.join(db, path, ids[0])
            self.join(db, other, second[0])
            worker, waiting = self.start()
            self.assertTrue(waiting.wait(5))
            self.assertTrue(db.queued(path))
            self.assertFalse(db.queued(other))
            self.assertEqual(jobs.status(db), (1, 0, ""))
            # 模拟 AI 保留最后一页后的数据库状态，不唤醒后台。
            with db.guard, db.conn:
                db.conn.execute("""UPDATE questions SET review_token=NULL,review_until=0,
                                    precheck='kept',confirmed_at=? WHERE id=?""", (now(), -ids[2]))
            self.until(lambda: not db.queued(path))
            self.assertEqual(history.count(db, "joined"), 2)

    def test_pair_dismissal_unmasks_single_before_write(self):
        with self.workspace.use() as db:
            path, ids = self.book(db)
            pair = dict(first="1.png", second="2.png", names=["2.png", "1.png"],
                        angles=[0, 0], score=.98, vertical=False)
            with db.conn:
                pairscan.publish(db, key(path), pairscan.Result(digest(path), True, "test", [pair]))
            jobs.enqueue(db, ids[0], 90, accept_after=True)
            question, = history.records(db, "inbox")
            self.assertEqual(jobs.deferred_count(db), 1)
            history.dismiss_pair(db, question["id"])
            self.assertEqual(history.count(db, "inbox"), 2)
            self.assertEqual(jobs.deferred_count(db), 1)
            self.join(db, path, ids[1], 1)
            self.assertEqual(jobs.deferred_count(db), 0)
            self.start()
            self.until(lambda: not db.queued(path))
            self.assertEqual(history.count(db, "inbox"), 0)
            self.assertEqual(history.count(db, "accepted"), 2)

    def test_pending_legacy_edit_blocks_until_confirmation(self):
        with self.workspace.use() as db:
            path, ids = self.book(db)
            edit = history.repair(Engine(db, self.root, None, None), self.root, ids[2], 90)
            self.join(db, path, ids[0])
            self.assertEqual(history.count(db, "pending"), 1)
            self.assertEqual(history.count(db, "review"), 0)
            self.assertEqual(jobs.deferred_count(db), 1)
            worker, waiting = self.start()
            self.assertTrue(waiting.wait(5))
            history.accept(db, edit)
            self.until(lambda: not db.queued(path))
            self.assertEqual(history.count(db, "accepted"), 2)

    def test_flush_only_once_does_not_accept_open_pages(self):
        with self.workspace.use() as db:
            path, ids = self.book(db, pages=4)
            self.join(db, path, ids[0])
            worker, waiting = self.start()
            self.assertTrue(waiting.wait(5))
            with self.workspace.book(path):
                worker.flush()
                self.assertTrue(worker.flushing())
            self.until(lambda: not worker.flushing())
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "inbox"), 2)
            waiting.clear()
            jobs.enqueue(db, ids[2], 90, accept_after=True)
            worker.wake()
            self.assertTrue(waiting.wait(5))
            self.assertEqual(jobs.deferred_count(db), 1)
            history.accept(db, ids[3])
            self.until(lambda: not db.queued(path))
            self.assertEqual(history.count(db, "accepted"), 2)

    def test_flush_reports_failure_and_leaves_retry_explicit(self):
        with self.workspace.use() as db:
            path, ids = self.book(db)
            self.join(db, path, ids[0])
            worker, waiting = self.start()
            self.assertTrue(waiting.wait(5))
            with patch.object(history, "repair_batch", side_effect=OSError("模拟占用")) as fail:
                worker.flush()
                self.until(lambda: not worker.flushing())
                worker.flush()
                self.until(lambda: not worker.flushing())
                fail.assert_called_once()
            self.assertEqual(jobs.status(db)[:2], (0, 1))
            self.assertEqual(jobs.deferred_count(db), 0)
            self.assertEqual(jobs.retry(db), 1)
            history.accept(db, ids[2])
            worker.wake()
            self.until(lambda: not db.queued(path))
            self.assertEqual(history.count(db, "joined"), 1)

    def test_staged_write_reconciles_before_remaining_inbox(self):
        with self.workspace.use() as db:
            path, ids = self.book(db)
            self.join(db, path, ids[0])
            batch = [dict(r) for r in db.conn.execute("SELECT * FROM repair_queue")]
            with patch.object(db, "finish", side_effect=OSError("模拟掉电")), self.assertRaises(OSError):
                history.repair_batch(Engine(db, self.root, None, None), self.root, batch)
            before = stamp(path)
            self.assertEqual(jobs.deferred_count(db), 0)
            self.start()
            self.until(lambda: not db.queued(path))
            self.assertEqual(stamp(path), before)
            self.assertEqual(history.count(db, "inbox"), 1)
            self.assertEqual(history.count(db, "joined"), 1)

    def test_corrupt_second_join_or_remaining_pages_prevents_recovery(self):
        with self.workspace.use() as db:
            path, ids = self.book(db, pages=5)
            self.join(db, path, ids[0])
            self.join(db, path, ids[2], 2)
            batch = [dict(r) for r in db.conn.execute("SELECT * FROM repair_queue ORDER BY id")]
            with patch.object(db, "finish", side_effect=OSError("模拟掉电")), self.assertRaises(OSError):
                history.repair_batch(Engine(db, self.root, None, None), self.root, batch)
            staged = db.pending(path)
            self.assertEqual(digest(path), staged["expected"])
            for defect in ("第二对页面错误", "重复任务", "遗漏第二对", "丢失其他待办", "页数错误"):
                with self.subTest(defect=defect):
                    report = Report(**json.loads(staged["report"]))
                    items = report.manual["items"]
                    if defect == "第二对页面错误":
                        items[1]["removed"] = items[0]["removed"]
                    elif defect == "重复任务":
                        items[1]["job_id"] = items[0]["job_id"]
                    elif defect == "遗漏第二对":
                        items.pop()
                    elif defect == "丢失其他待办":
                        report.review.clear()
                    else:
                        report.pages += 1
                    db.stage(path, staged["original"], staged["expected"], "", report)
                    with self.assertRaises(ValueError):
                        jobs._recover(db, self.root, path, batch)
                    self.assertIsNotNone(db.pending(path))
                    self.assertEqual(jobs.status(db), (2, 0, ""))
                    self.assertEqual(history.count(db, "joined"), 0)
                    self.assertEqual(digest(path), staged["expected"])
