"""仅使用临时 CBZ，检查三页预览、同书连续确认及安全停止。"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import tkinter as tk
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

import desktop
from comicfix import history, jobs, pairscan, spread
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.vision import digest


class PreviewLockTest(TestCase):
    def test_wait_for_busy_book_can_be_cancelled_on_page_change(self):
        with TemporaryDirectory() as base, ThreadPoolExecutor(max_workers=1) as pool:
            workspace = Workspace(Path(base))
            path = Path(base) / "临时.cbz"
            read = Mock(return_value="新图")
            with workspace.book(path):
                stale = desktop.book_preview(pool, workspace, path, read)
                with self.assertRaises(TimeoutError):
                    stale.result(timeout=.4)
                self.assertTrue(stale.cancel())
                current = desktop.book_preview(pool, workspace, path, read)
                with self.assertRaises(TimeoutError):
                    current.result(timeout=.4)
            self.assertEqual(current.result(timeout=2), "新图")
            read.assert_called_once()


class DeferredUI(TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.root.withdraw()
        self.errors = []
        self.root.report_callback_exception = lambda kind, error, trace: self.errors.append(error)
        self.enterContext(patch("tkinter.messagebox.showerror",
                                side_effect=lambda title, why, **kw: self.errors.append(why)))
        base = Path(self.enterContext(TemporaryDirectory()))
        state = base / "state"
        self.book = base / "日漫" / "测试.cbz"
        self.book.parent.mkdir()
        review = {f"{i}.png": {} for i in range(5)}
        with ZipFile(self.book, "w") as z:
            for i, name in enumerate(review):
                with BytesIO() as buf, Image.new("RGB", (20, 30), (i, 17, 35)) as im:
                    im.save(buf, "PNG")
                    z.writestr(name, buf.getvalue())
        self.original = digest(self.book)
        with Workspace(state).use() as db:
            db.finish(self.book, stamp(self.book), self.original, "checked", Report(pages=5, review=review))
        self.app = desktop.App(self.root, state=state, home=base, library=base)
        self.addCleanup(self.close)
        self.pages = self.app.review.inline
        self.app.review.open_edits()
        self.wait(lambda: self.app.worker.is_alive() and self.pages.pages)

    def wait(self, check):
        end = monotonic() + 8
        while not check():
            self.root.update()
            self.assertFalse(self.errors, self.errors)
            if monotonic() > end:
                self.fail(f"{self.app.run.status.get()} · {self.app.review.notice.get()} · {self.app.job_text.get()}")
            sleep(.01)

    def close(self):
        if not self.app.closed:
            self.app.close()
            self.wait(lambda: self.app.closed)
        # 关闭窗口无需等待在途预览，销毁临时书前要让线程释放文件和 Tk 引用。
        self.app.review.neighbor_pool.shutdown(wait=True)
        self.app.review.index_pool.shutdown(wait=True)
        self.app.review.pool.shutdown(wait=True)
        import gc
        gc.collect()

    def confirm_join(self, count):
        self.pages.join_buttons[2, False].invoke()
        self.wait(lambda: self.pages.confirm_button.instate(["!disabled"]))
        self.pages.confirm_button.invoke()
        self.wait(lambda: self.app.queued_jobs == count and self.pages.pages and not self.app.review.busy)
        self.assertIn("等同书待办", self.app.job_text.get())
        self.assertEqual(digest(self.book), self.original)

    def another_book(self):
        book = self.book.with_name("A.cbz")
        book.write_bytes(self.book.read_bytes())
        with self.app.workspace.use() as db:
            db.finish(book, stamp(book), digest(book), "checked",
                      Report(pages=5, review={f"{i}.png": {} for i in range(5)}))
        return book

    def test_legacy_book_waits_for_order_without_blocking_review(self):
        panel = self.app.review
        book = self.another_book()
        started, resume = Event(), Event()
        real_order = spread._order

        def paused(*args):
            started.set()
            self.assertTrue(resume.wait(6))
            return real_order(*args)

        with patch.object(spread, "_order", paused):
            try:
                panel.load()
                self.wait(lambda: started.is_set() and not panel.busy and panel.images)
                self.assertEqual(panel.total, 10)
                self.assertEqual([r["path"] for r in panel.rows], [str(self.book)] * 5)
                self.assertIn("整理页序", panel.info.get())
                self.pages.accept.invoke()
                self.wait(lambda: not panel.busy and panel.images and panel.current["name"] == "1.png")
                panel.turn(90)
            finally:
                resume.set()
            self.wait(lambda: not panel.live_running and len(panel.rows) == 9)
        self.assertEqual([r["path"] for r in panel.rows], [str(self.book)] * 4 + [str(book)] * 5)
        self.assertEqual([r["name"] for r in panel.rows[-5:]], [f"{i}.png" for i in range(5)])
        self.assertEqual(panel.current["name"], "1.png")
        self.assertEqual(panel.preview_delta, 90)

    def test_retries_old_book_on_unlock(self):
        panel = self.app.review
        book = self.another_book()
        with self.app.workspace.book(book):
            panel.load()
            self.wait(lambda: not panel.busy and panel.total == 10)
            self.assertIn("整理页序", panel.info.get())
            self.assertEqual(len(panel.rows), 5)
        self.wait(lambda: not panel.live_running and len(panel.rows) == 10
                  and not any(r["order_missing"] for r in panel.rows))
        self.assertEqual([r["name"] for r in panel.rows[-5:]], [f"{i}.png" for i in range(5)])

    def test_released_single_pages_not_skipped_after_dismiss_or_turn(self):
        panel = self.app.review
        proposals = [dict(first=f"{i}.png", second=f"{i+1}.png", score=.8+i*.05,
                          angles=[0, 0], vertical=False, names=[f"{i+1}.png", f"{i}.png"], reason="测试")
                     for i in (0, 2)]
        with self.app.workspace.use() as db, db.guard, db.conn:
            pairscan._activate(db, panel.current["path_key"], proposals)
        panel.load()
        self.wait(lambda: not panel.busy and panel.total == 3 and self.pages.pages)
        self.assertEqual(panel.current["pair"], proposals[0])
        self.pages.dismiss_button.invoke()
        self.wait(lambda: not panel.busy and panel.total == 4 and self.pages.pages)
        for i in range(2):
            self.assertEqual(panel.current["name"], f"{i}.png")
            self.assertIsNone(panel.current["pair"])
            self.pages.accept.invoke()
            self.wait(lambda: not panel.busy and self.pages.pages)
        self.assertEqual(panel.current["pair"], proposals[1])
        panel.turn(90)
        self.pages.accept.invoke()
        self.wait(lambda: not panel.busy and self.pages.pages and self.app.queued_jobs)
        self.assertEqual(panel.current["name"], "3.png")
        self.assertEqual(panel.total, 2)

    def test_preview_collapses_queued_pair_but_allows_next_pair(self):
        self.assertEqual(self.pages.pages.names, (None, "0.png", "1.png"))
        self.confirm_join(1)
        self.assertEqual(self.pages.pages.names, ("0.png", "2.png", "3.png"))
        self.assertEqual(self.pages.images[0].size, (40, 30))
        self.assertEqual(self.pages.images[0].getpixel((0, 0))[0], 1)
        self.assertTrue(self.pages.join_buttons[0, False].instate(["disabled"]))
        self.assertTrue(self.pages.join_buttons[2, False].instate(["!disabled"]))
        self.pages.move(1)
        self.wait(lambda: not self.pages.move_future)
        self.assertEqual(self.pages.pages.names, (None, "0.png", "2.png"))
        self.assertTrue(self.pages.rotate_buttons[1].instate(["disabled"]))
        self.assertTrue(all(b.instate(["disabled"]) for b in self.pages.join_buttons.values()))
        self.pages.move(0)
        self.wait(lambda: not self.pages.move_future)
        self.confirm_join(2)
        self.pages.accept.invoke()
        self.wait(lambda: not self.app.review.busy and not self.app.queued_jobs)
        with self.app.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "joined"), 2)
            self.assertEqual(history.count(db, "kept"), 1)
        with ZipFile(self.book) as z:
            self.assertEqual(z.namelist(), ["0.png", "2.png", "4.png"])

    def test_stop_waits_for_scan_and_write_before_closing(self):
        self.confirm_join(1)
        worker_started, release = Event(), Event()
        real_repair = history.repair_batch

        def paused_repair(*args):
            worker_started.set()
            self.assertTrue(release.wait(6))
            real_repair(*args)

        run = self.app.run
        run.busy = True
        run.refresh()
        with patch.object(history, "repair_batch", paused_repair):
            try:
                run.cancel.invoke()
                self.assertTrue(run.stop.is_set())
                self.assertTrue(run.cancel.instate(["disabled"]))
                self.assertFalse(worker_started.is_set())
                run.messages.put({"kind": "end", "code": 0})
                self.wait(worker_started.is_set)
                self.assertNotIn("已停止", run.status.get())
                self.assertNotIn("已安全停止", run.live.get())
                self.app.close()
                self.assertFalse(self.app.closing)
            finally:
                release.set()
            self.wait(lambda: self.app.closed)
        with self.app.workspace.use() as db:
            self.assertEqual(history.count(db, "inbox"), 3)
            self.assertEqual(history.count(db, "joined"), 1)
            self.assertEqual(jobs.status(db), (0, 0, ""))

    def test_failed_last_confirmation_keeps_window_open_and_flushes_prior_jobs(self):
        self.confirm_join(1)
        with patch.object(history, "accept", side_effect=ValueError("最后一次保存失败")), \
                patch("tkinter.messagebox.showerror") as notice:
            self.pages.accept.invoke()
            self.assertTrue(self.app.review.busy)
            self.app.run.cancel.invoke()
            self.app.close()
            self.wait(lambda: not self.app.stopping)
            notice.assert_called_once()
        self.assertFalse(self.app.closing)
        self.assertIn("未能确认保存", self.app.run.live.get())
        with self.app.workspace.use() as db:
            self.assertEqual(history.count(db, "inbox"), 3)
            self.assertEqual(history.count(db, "joined"), 1)
            self.assertEqual(jobs.status(db), (0, 0, ""))
