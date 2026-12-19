"""仅使用临时 CBZ，检查三页预览、同书连续确认及安全停止。"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack
from io import BytesIO
import json
import os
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
from comicfix.ledger import Workspace, single_writer, stamp
from comicfix.pages import Report
from comicfix.vision import digest


class PreviewLockTest(TestCase):
    def test_noop_pair_page_names(self):
        row = dict(name="卷一/0176.JPG", partner="卷一/0177.jpg")
        self.assertEqual(desktop.pair_page_names(row), "0176 / 0177")
        row.update(name="封面.png", partner="目录.jpg")
        self.assertEqual(desktop.pair_page_names(row), "封面.png / 目录.jpg")

    def test_join_summary_matches_spacing_and_restored_black_edges(self):
        base = dict(names=["a.png", "b.png"], positions=[1, 2], angles=[0, 0], vertical=False,
                    retained="a.png", sizes=[[20, 30], [20, 30]])
        cut = dict(join_info=json.dumps(dict(base, trim=[2, 1], output_size=[37, 30], black_edge=True)))
        self.assertIn("接缝已去黑边 3 像素", desktop.join_summary(cut))
        self.assertIn("补回黑色", desktop.join_summary(cut, detail=True))
        for color, label in (("black", "黑"), ("white", "白")):
            gap = dict(join_info=json.dumps(dict(base, gap=28, gap_color=color, output_size=[68, 30])))
            self.assertIn(f"新增{label}色间距 28 像素", desktop.join_summary(gap))
            self.assertIn("拆分预览时已移除", desktop.join_summary(gap, detail=True))
        both = dict(join_info=json.dumps(dict(base, trim=[3, 4], gap=5, gap_color="black", output_size=[38, 30])))
        self.assertIn("接缝已去白边 7 像素", desktop.join_summary(both))
        self.assertIn("新增黑色间距 5 像素", desktop.join_summary(both))
        self.assertIn("补回白色", desktop.join_summary(both, detail=True))
        self.assertIn("拆分预览时已移除", desktop.join_summary(both, detail=True))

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
                    im.putpixel((4, 7), (i, 91, 35))  # 非对称标记，区分左转和右转。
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
        self.app.review.join_pool.shutdown(wait=True)
        self.app.review.ahead_pool.shutdown(wait=True)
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

    def test_turn_missed_right_neighbor_preserves_center_and_left_trials(self):
        panel, pages = self.app.review, self.pages
        with self.app.workspace.use() as db, db.guard, db.conn:
            db.conn.execute("DELETE FROM questions WHERE name='0.png'")
            db.conn.execute("UPDATE questions SET suggestion=90 WHERE name IN ('1.png','2.png')")
        panel.load()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.names[1] == "1.png")
        self.assertTrue(pages.rtl)
        self.assertIn("单页建议右 90°", pages.labels[2])
        self.assertEqual(pages.angles, [0, 90, 0])
        pages.rotate_buttons[1].invoke()
        pages.rotate_buttons[2].invoke()
        pages.rotate_buttons[0].invoke()
        self.assertTrue(all(btn.winfo_manager() for btn in pages.side_accept.values()))
        right = pages.images[0].copy()
        pages.side_accept[0].invoke()
        self.wait(lambda: not panel.busy and pages.pages and self.app.queued_jobs == 1)
        self.assertEqual(panel.current["name"], "1.png")
        self.assertEqual(panel.total, 4)
        self.assertEqual(pages.angles, [0, 180, 90])
        self.assertEqual(pages.images[0], right)
        self.assertTrue(pages.reserved(0))
        self.assertFalse(pages.side_accept[0].winfo_manager())
        pages.side_accept[2].invoke()
        self.wait(lambda: not panel.busy and pages.pages and self.app.queued_jobs == 2)
        self.assertEqual(panel.total, 3)
        self.assertEqual(pages.angles, [0, 180, 0])
        self.assertEqual(digest(self.book), self.original)
        with self.app.workspace.use() as db, db.guard:
            self.assertEqual(dict(db.conn.execute("SELECT name,angle FROM repair_queue")),
                             {"0.png": 90, "2.png": 90})
        for remaining in (2, 1, 0):
            pages.accept.invoke()
            self.wait(lambda: not panel.busy and panel.total == remaining and (not remaining or pages.pages))
        self.wait(lambda: self.app.queued_jobs == 0 and digest(self.book) != self.original)
        with ZipFile(self.book) as z, Image.open(BytesIO(z.read("0.png"))) as img:
            self.assertEqual(img.convert("RGB"), right)

    def test_accept_shifted_middle_turn_does_not_accept_original_task(self):
        panel, pages = self.app.review, self.pages
        pages.arrows[-1].invoke()
        self.wait(lambda: not pages.move_future and pages.shifted)
        self.assertTrue(pages.accept.instate(["disabled"]))
        pages.rotate_buttons[1].invoke()
        self.assertEqual(pages.accept["text"], "接受转向")
        pages.accept.invoke()
        self.wait(lambda: not panel.busy and pages.pages and self.app.queued_jobs == 1)
        self.assertEqual(panel.current["name"], "0.png")
        self.assertEqual(pages.reserved(2), "已排队旋转")
        self.assertEqual(panel.total, 4)

    def queue_left(self, turns):
        """按从右往左阅读，把左侧的下一页右转若干次并接受。"""
        pages = self.pages
        source = pages.images[2].copy()
        for _ in range(turns):
            pages.rotate_buttons[2].invoke()
        pages.side_accept[2].invoke()
        self.wait(lambda: not self.app.review.busy and pages.pages and self.app.queued_jobs == 1)
        self.assertEqual(pages.reserved(2), "已排队旋转")
        return source

    def queued(self):
        with self.app.workspace.use() as db, db.guard:
            return dict(db.conn.execute("SELECT name,angle FROM repair_queue"))

    def test_queued_neighbor_turn_can_be_corrected_in_place(self):
        panel, pages = self.app.review, self.pages
        source = self.queue_left(2)
        self.assertEqual(pages.images[2], source.rotate(180))
        self.assertTrue(pages.rotate_buttons[2].instate(["!disabled"]))
        self.assertTrue(all(pages.join_buttons[2, v].instate(["disabled"]) for v in (False, True)))
        self.assertFalse(pages.side_accept[2].winfo_manager())
        self.assertNotIn("改为", pages.labels[2])
        # 中图的试转不受影响，也不会被一起提交。
        pages.rotate_buttons[1].invoke()
        pages.rotate_buttons[2].invoke()
        self.assertIn("改为右 270°", pages.labels[2])
        self.assertEqual(pages.side_accept[2]["text"], "接受转向")
        self.assertTrue(pages.side_accept[2].instate(["!disabled"]))
        self.assertEqual(self.queued(), {"1.png": 180})
        shown = pages.images[2].copy()
        pages.side_accept[2].invoke()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.queued[2] == 270)
        self.assertEqual(self.queued(), {"1.png": 270})
        self.assertEqual(self.app.queued_jobs, 1)
        self.assertEqual(panel.current["name"], "0.png")
        self.assertEqual(pages.angles, [0, 90, 0])
        self.assertEqual(pages.images[2], shown)
        self.assertEqual(shown, source.rotate(-270, expand=True))
        self.assertFalse(pages.side_accept[2].winfo_manager())
        self.assertEqual(digest(self.book), self.original)
        self.app.run.cancel.invoke()
        self.wait(lambda: not self.app.stopping and digest(self.book) != self.original)
        with ZipFile(self.book) as z, Image.open(BytesIO(z.read("1.png"))) as img:
            self.assertEqual(img.convert("RGB"), shown)

    def test_queued_neighbor_turn_back_to_original_is_kept(self):
        panel, pages = self.app.review, self.pages
        source = self.queue_left(1)
        for _ in range(3):
            pages.rotate_buttons[2].invoke()
        self.assertEqual(pages.images[2], source)
        self.assertIn("改为原向 0°", pages.labels[2])
        self.assertEqual(pages.side_accept[2]["text"], "保留原向")
        self.assertIn("「保留原向」", panel.notice.get())
        # 再转一次回到已排队的方向，没有改动可提交。
        pages.rotate_buttons[2].invoke()
        self.assertFalse(pages.side_accept[2].winfo_manager())
        for _ in range(3):
            pages.rotate_buttons[2].invoke()
        pages.side_accept[2].invoke()
        self.wait(lambda: not panel.busy and pages.pages and self.app.queued_jobs == 0)
        self.assertFalse(pages.reserved(2))
        self.assertEqual(pages.side_accept[2]["text"], "接受转向")
        self.assertEqual(pages.images[2], source)
        self.assertEqual(pages.angles, [0, 0, 0])
        self.assertEqual(self.queued(), {})
        self.assertEqual(panel.total, 4)
        self.assertEqual(digest(self.book), self.original)
        self.assertEqual(self.app.job_text.get(), "已撤下 1.png 的转向，原书未改动")

    def test_pending_correction_survives_accepting_other_side(self):
        panel, pages = self.app.review, self.pages
        with self.app.workspace.use() as db, db.guard, db.conn:
            db.conn.execute("DELETE FROM questions WHERE name='0.png'")
        panel.load()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.names[1] == "1.png")
        pages.rotate_buttons[0].invoke()
        pages.side_accept[0].invoke()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.queued[0] == 90)
        pages.rotate_buttons[0].invoke()
        shown = pages.images[0].copy()
        pages.rotate_buttons[2].invoke()
        pages.side_accept[2].invoke()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.queued[2] == 90)
        self.assertEqual(pages.angles, [90, 0, 0])
        self.assertEqual(pages.images[0], shown)
        self.assertTrue(pages.side_accept[0].winfo_manager())
        self.assertEqual(self.queued(), {"0.png": 90, "2.png": 90})

    def test_pending_correction_survives_write_of_old_turn(self):
        panel, pages = self.app.review, self.pages
        source = self.queue_left(2)
        pages.rotate_buttons[2].invoke()
        self.app.run.cancel.invoke()
        self.wait(lambda: not self.app.stopping and not panel.busy and pages.pages and not pages.reserved(2)
                  and digest(self.book) != self.original)
        # 现书已是旧角度，未提交的改转继续显示，接受后再写入差值。
        self.assertEqual(pages.angles, [0, 0, 90])
        self.assertEqual(pages.images[2], source.rotate(-270, expand=True))
        pages.side_accept[2].invoke()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.queued[2] == 90)
        self.assertEqual(self.queued(), {"1.png": 90})
        self.assertEqual(pages.angles, [0, 0, 0])
        self.assertEqual(pages.images[2], source.rotate(-270, expand=True))

    def test_turn_failed_while_out_of_view_shows_current_book(self):
        panel, pages = self.app.review, self.pages
        source = self.queue_left(2)
        pages.rotate_buttons[2].invoke()

        def move(direction, center):
            pages.arrows[direction].invoke()
            self.wait(lambda: not pages.move_future and pages.pages.names[1] == center)

        for center in ("1.png", "2.png", "3.png"):
            move(-1, center)
        with patch.object(history, "repair_batch", side_effect=PermissionError("占用")):
            self.app.run.cancel.invoke()
            self.wait(lambda: not self.app.stopping and panel.failed_jobs == 1)
        self.assertEqual(pages.pages.names[1], "3.png")
        move(1, "2.png")
        self.assertEqual(pages.reserved(0), "写回失败")
        self.assertEqual(pages.angles[0], 0)
        self.assertEqual(pages.images[0], source)
        self.assertTrue(pages.rotate_buttons[0].instate(["disabled"]))

    def test_queued_turn_can_be_corrected_after_moving_to_center(self):
        panel, pages = self.app.review, self.pages
        source = self.queue_left(2)
        pages.rotate_buttons[2].invoke()
        pages.arrows[-1].invoke()
        self.wait(lambda: not pages.move_future and pages.shifted)
        self.assertEqual(pages.images[1], source.rotate(-270, expand=True))
        self.assertIn("已排队旋转  ·  改为右 270°", pages.labels[1])
        self.assertIn("还没写回", panel.notice.get())
        self.assertTrue(all(b.instate(["disabled"]) for b in pages.join_buttons.values()))
        pages.rotate_buttons[1].invoke()
        self.assertEqual(pages.accept["text"], "保留原向")
        # 翻到别的页再回来，仍保留没提交的试转。
        pages.arrows[-1].invoke()
        self.wait(lambda: not pages.move_future and pages.pages.names[1] == "2.png")
        self.assertEqual(pages.accept["text"], "接受转向")
        self.assertTrue(pages.accept.instate(["disabled"]))
        self.assertEqual(pages.images[0], source)
        pages.rotate_buttons[0].invoke()
        pages.side_accept[0].invoke()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.queued[2] == 90)
        self.assertEqual(self.queued(), {"1.png": 90})
        self.assertEqual(panel.current["name"], "0.png")
        self.assertEqual(pages.images[2], source.rotate(-90, expand=True))

    def test_correcting_blank_page_does_not_reapply_trial(self):
        # 纯色页转半圈后画面不变，不能因为看起来一样就把已提交的试转再叠加一次。
        panel, pages = self.app.review, self.pages
        blank = Image.new("RGB", (20, 30), "white")
        with ZipFile(self.book, "w") as z, BytesIO() as buf:
            blank.save(buf, "PNG")
            for i in range(5):
                z.writestr(f"{i}.png", buf.getvalue())
        with self.app.workspace.use() as db:
            db.finish(self.book, stamp(self.book), digest(self.book), "checked",
                      Report(pages=5, review={f"{i}.png": {} for i in range(5)}))
        panel.load()
        self.wait(lambda: not panel.busy and pages.pages and pages.images[2] == blank)
        self.queue_left(1)
        pages.rotate_buttons[2].invoke()
        pages.rotate_buttons[2].invoke()
        pages.side_accept[2].invoke()
        self.wait(lambda: not panel.busy and pages.pages and pages.pages.queued[2] == 270)
        self.assertEqual(pages.angles, [0, 0, 0])
        self.assertFalse(pages.side_accept[2].winfo_manager())

    def test_failed_or_stale_correction_keeps_saved_turn(self):
        panel, pages = self.app.review, self.pages
        self.queue_left(2)
        with self.app.workspace.use() as db, db.guard, db.conn:
            db.conn.execute("UPDATE repair_queue SET angle=90")
        pages.rotate_buttons[2].invoke()
        pages.side_accept[2].invoke()
        with self.assertRaisesRegex(AssertionError, "排队转向已变化"):
            self.wait(lambda: False)
        self.errors.clear()
        self.assertEqual(self.queued(), {"1.png": 90})
        # 写回失败的页仍只显示状态，重试后才能改。
        with self.app.workspace.use() as db, db.guard, db.conn:
            db.conn.execute("UPDATE repair_queue SET error='占用'")
        panel.load()
        self.wait(lambda: not panel.busy and pages.pages and pages.reserved(2) == "写回失败")
        self.assertTrue(pages.rotate_buttons[2].instate(["disabled"]))
        self.app.retry_button.invoke()
        self.wait(lambda: pages.pages and pages.reserved(2) == "已排队旋转")
        self.assertTrue(pages.rotate_buttons[2].instate(["!disabled"]))

    def test_accepted_pair_turn_stays_visible_until_written(self):
        panel = self.app.review
        pair = dict(first="0.png", second="1.png", names=["1.png", "0.png"], angles=[0, 0],
                    vertical=False, score=.95, reason="试拼")
        with self.app.workspace.use() as db, db.guard, db.conn:
            pairscan._activate(db, panel.current["path_key"], [pair])
        panel.load()
        self.wait(lambda: not panel.busy and self.pages.pages and panel.current.get("pair"))
        before = self.pages.images[1].copy()
        after = before.transpose(Image.Transpose.ROTATE_270)
        self.pages.rotate_buttons[1].invoke()
        self.assertEqual(self.pages.accept["text"], "接受转向")
        self.pages.accept.invoke()
        self.wait(lambda: not panel.busy and self.app.queued_jobs == 1 and panel.total == 4)
        self.assertEqual(digest(self.book), self.original)
        panel.mode.set("不操作")
        panel.reset_filter()
        self.wait(lambda: not panel.busy)
        self.assertEqual(panel.total, 0)
        self.assertFalse(panel.table.get_children())

        def check_turn(status):
            self.assertEqual(panel.total, 1)
            item, = panel.table.get_children()
            self.assertEqual(panel.table.set(item, "page"), "0.png")
            self.assertEqual(panel.table.set(item, "status"), status)
            self.assertEqual(panel.table.set(item, "turn"), "右 90°")
            self.assertEqual(panel.images, (before, after))

        panel.mode.set("已接受")
        panel.search.set("0.png")
        panel.load()
        self.wait(lambda: not panel.busy and panel.images)
        check_turn("待写回")
        self.assertTrue(all(b.instate(["disabled"]) for b in (*panel.fixes, panel.accept, panel.original)))
        with patch.object(panel, "load") as load:
            panel.turn(90)
            panel.accept_right()
            panel.modify("confirm", 90)
            load.assert_not_called()
        self.assertEqual(panel.preview_delta, 0)
        self.app.run.cancel.invoke()
        self.wait(lambda: not self.app.stopping and not panel.busy and panel.images
                  and panel.current["action"] == "manual")
        check_turn("已接受")
        with ZipFile(self.book) as book, Image.open(BytesIO(book.read("0.png"))) as saved:
            self.assertEqual(saved.size, after.size)
            self.assertEqual(saved.tobytes(), after.tobytes())

    def test_noop_pairs_and_singles_share_one_list_and_reopen_separately(self):
        panel = self.app.review
        book = self.book.with_name("对照.cbz")
        book.write_bytes(self.book.read_bytes())
        match = dict(first="0.png", second="1.png", names=["1.png", "0.png"], angles=[0, 0],
                     vertical=False, score=.95, reason="试拼")
        result = pairscan.Result(self.original, True, "default", [match], order=[f"{i}.png" for i in range(5)])
        reason = "两页分镜各自完整"
        with self.app.workspace.use() as db, db.guard:
            db.finish(book, stamp(book), self.original, "checked", Report(pages=5, review={"4.png": {}}),
                      pairs=result)
            items = {r["name"]: r for r in history.records(db, "inbox") if r["path"] == str(book)}
            history.accept(db, items["4.png"]["id"])
            pair = items["0.png"]
            with db.conn:
                pairscan.dismiss(db, -pair["source_id"], ai=True, reason=reason)
                # 升级前的记录只有两个页名，不能猜测来源、时间或理由。
                db.conn.execute("INSERT INTO pair_rejections VALUES(?,?,?)", (pair["path_key"], "2.png", "3.png"))
        panel.mode.set("不操作")
        panel.reset_filter()
        self.wait(lambda: not panel.busy and panel.total == 3 and panel.images)
        ids = {r["name"]: str(r["id"]) for r in panel.rows}

        def select(name):
            panel.table.selection_set(ids[name])
            self.wait(lambda: not panel.busy and panel.images and panel.current["name"] == name)

        select("4.png")
        self.assertEqual(panel.table.set(ids["4.png"], "status"), "已保留")
        self.assertIn("人工", panel.headline.get())
        self.assertTrue(panel.neighbor_button.instate(["!disabled"]))
        panel.turn(90)
        self.assertEqual(panel.preview_delta, 90)
        select("0.png")
        self.assertEqual(panel.table.set(ids["0.png"], "page"), "0 / 1")
        self.assertEqual(panel.table.set(ids["0.png"], "status"), "不拼接")
        self.assertIn("AI", panel.headline.get())
        self.assertIn(reason, panel.notice.get())
        self.assertFalse(panel.inbox)
        self.assertTrue(panel.split.winfo_manager())
        self.assertFalse(panel.before_pane.winfo_manager())
        self.assertEqual(panel.original["text"], "退回待处理")
        self.assertTrue(panel.original.instate(["!disabled"]))
        self.assertTrue(all(b.instate(["disabled"]) for b in (*panel.fixes, panel.neighbor_button,
                                                              panel.trim_button, panel.accept)))
        with patch.object(desktop, "Zoom") as zoom:
            for i, name in enumerate(match["names"]):
                self.assertIn(name, panel.captions[i].get())
                self.assertEqual(panel.images[i].getpixel((0, 0))[0], 1-i)
                panel.zoom(i)
                zoom.assert_called_with(self.root, panel.images[i], panel.captions[i].get())
        with patch.object(panel, "load") as load:
            panel.turn(90)
            panel.accept_right()
            panel.modify("accept")
            panel.modify("undo")
            panel.modify("confirm", 90)
            load.assert_not_called()
        self.assertEqual(panel.preview_delta, 0)
        panel.search.set("3.png")
        panel.load()
        self.wait(lambda: not panel.busy and panel.total == 1 and panel.images)
        self.assertEqual(panel.headline.get(), "不拼接")
        self.assertNotIn(reason, panel.notice.get())
        self.assertEqual([im.getpixel((0, 0))[0] for im in panel.images], [3, 2])
        self.assertEqual(panel.original["text"], "退回待处理")
        # 旧记录跟随阅读方向。后台刷新后原图和两侧标题须一起换位。
        with self.app.workspace.use() as db:
            history.set_reading_direction(db, pair["path_key"], False)
        panel.refresh_live()
        self.wait(lambda: not panel.busy and not panel.live_running and panel.images)
        self.assertEqual([im.getpixel((0, 0))[0] for im in panel.images], [2, 3])
        self.assertIn("2.png", panel.captions[0].get())
        self.assertIn("3.png", panel.captions[1].get())
        panel.reset_filter()
        self.wait(lambda: not panel.busy and panel.total == 3 and panel.images)
        select("0.png")
        panel.original.invoke()
        self.wait(lambda: not panel.busy and panel.total == 2 and panel.images)
        self.assertEqual(panel.mode.get(), "不操作")
        self.assertNotIn(ids["0.png"], panel.table.get_children())
        select("4.png")
        self.assertEqual(panel.captions[0].get(), "原图")
        self.assertTrue(panel.fixes[0].instate(["!disabled"]))
        panel.original.invoke()
        self.wait(lambda: not panel.busy and panel.total == 1 and panel.images)
        self.assertEqual(panel.current["name"], "2.png")
        with self.app.workspace.use() as db:
            self.assertEqual(history.count(db, "kept"), 0)
            restored = [r for r in history.records(db, "inbox") if r["path"] == str(book)]
            self.assertEqual({r["name"] for r in restored}, {"0.png", "4.png"})
            self.assertEqual(next(r["pair"] for r in restored if r["pair"])["names"], match["names"])
            self.assertEqual(jobs.status(db), (0, 0, ""))
        panel.original.invoke()
        self.wait(lambda: not panel.busy and not panel.total)
        self.assertIsNone(panel.current)
        self.assertIsNone(panel.images)
        self.assertTrue(panel.original.instate(["disabled"]))
        self.assertEqual(panel.captions[0].get(), "原图")
        panel.mode.set("待处理")
        panel.search.set("3.png")
        panel.load()
        self.wait(lambda: not panel.busy and panel.images and self.pages.pages)
        self.assertTrue(panel.inbox)
        proposal = next(r for r in panel.rows if r["path"] == str(book))
        panel.table.selection_set(str(proposal["id"]))
        self.wait(lambda: not panel.busy and self.pages.pages and panel.current["id"] == proposal["id"])
        self.assertEqual(panel.current["pair"]["names"], ["2.png", "3.png"])
        self.assertTrue(self.pages.suggested_button.instate(["!disabled"]))
        self.assertEqual(digest(book), self.original)

    def wait_for_preview(self):
        self.wait(lambda: self.pages.confirm_button.instate(["!disabled"]) and not self.pages.redraw)

    def set_spacing(self, text):
        entry = self.pages.spacing_entry
        entry.delete(0, "end")
        entry.insert(0, str(text))

    def test_spacing_switches_use_cached_images_and_submit_only_after_redraw(self):
        window = self.pages
        # 缩略图刻意与实际尺寸不同，避免误把显示尺寸作为原图裁量。
        def compare(path, spec, **_):
            image = Image.new("RGB", (8, 6), "red")
            image.info.update(prefer_trim=True, suggested_trim=[1, 2],
                              adjusted=Image.new("RGB", (9, 6), "green"),
                              untrimmed=Image.new("RGB", (10, 6), "blue"))
            return image, (20, 53) if spec["vertical"] else (33, 30), [3, 4]

        with patch.object(spread, "preview_join", side_effect=compare) as detect, \
                patch.object(window, "submit") as submit:
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertIn("自动调距", window.trim_status["text"])
            self.assertIn("37 × 30", window.preview_title["text"])
            self.assertEqual(window.spec["trim"], [1, 2])
            original = window.spread
            self.assertEqual(original.size, (9, 6))
            self.assertEqual(window.spacing_entry.get(), "-3")
            window.spacing_minus.invoke()
            self.assertEqual(window.spec["trim"], [2, 2])
            self.assertIn("36 × 30", window.preview_title["text"])
            self.set_spacing(0)
            self.assertNotIn("trim", window.spec)
            self.assertIn("40 × 30", window.preview_title["text"])
            self.assertEqual(window.spread.size, (10, 6))
            self.assertIn("裁 0 像素", window.trim_status["text"])
            self.set_spacing(-7)
            self.assertEqual(window.spec["trim"], [3, 4])
            self.assertTrue(window.spacing_minus.instate(["disabled"]))
            self.assertIn("33 × 30", window.preview_title["text"])
            self.assertEqual(window.spread.size, (8, 6))
            window.trim_auto.invoke()
            self.assertIs(window.spread, original)
            self.assertEqual(window.spec["trim"], [1, 2])
            self.assertTrue(window.confirm_button.instate(["disabled"]))
            window.confirm()
            submit.assert_not_called()
            self.wait_for_preview()
            detect.assert_called_once()
            window.axis_buttons[True].invoke()
            self.wait_for_preview()
            self.assertIn("20 × 57", window.preview_title["text"])
            self.assertIn("上页 1 像素，下页 2 像素", window.trim_status["text"])
            window.confirm_button.invoke()
            submit.assert_called_once()
            self.assertEqual(submit.call_args.args[1]["trim"], [1, 2])
            self.assertEqual(submit.call_args.args[1]["tuning"]["spacing"], dict(auto=-3, final=-3, manual=False))

    def test_manual_border_choice_follows_preview_and_resets_on_new_join(self):
        panel, window = self.app.review, self.pages
        def compare(path, spec, **_):
            image = Image.new("RGB", (37, 30), "red")
            image.info.update(prefer_trim=True, untrimmed=Image.new("RGB", (40, 30), "green"))
            return image, image.size, [1, 2]

        with patch.object(spread, "preview_join", side_effect=compare):
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertEqual(window.spec["trim"], [1, 2])
            self.set_spacing(0)
            self.wait_for_preview()
            window.swap_button.invoke()
            self.wait_for_preview()
            self.assertNotIn("trim", window.spec)
            panel.start_comparison(window, trial=window.snapshot())
            self.wait_for_preview()
            self.assertNotIn("trim", window.spec)
            self.assertIn("手动保留", window.trim_status["text"])
            window.discard_button.invoke()
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertIn("自动调距", window.trim_status["text"])
            self.assertEqual(window.spec["trim"], [1, 2])

    def test_panel_refresh_keeps_manual_cut_and_queues_it(self):
        panel, window = self.app.review, self.pages
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()
        self.assertEqual([text.get() for text in window.trim_texts], ["0", "0"])
        for side, value in enumerate((3, 1)):
            window.trim_controls[side][1].delete(0, "end")
            window.trim_controls[side][1].insert(0, str(value))
        window.offset_plus.invoke()
        panel.start_comparison(window, trial=window.snapshot())
        # 刷新后先显示恢复的裁量，重新对齐完才能接受。
        self.wait(lambda: window.trim_choice)
        self.assertTrue(window.confirm_button.instate(["disabled"]))
        self.wait_for_preview()
        self.assertEqual([text.get() for text in window.trim_texts], ["3", "1"])
        self.assertIn("手动裁边 左 3、右 1 像素", window.trim_status["text"])
        self.assertEqual((window.spec["trim"], window.spec["offset"]), ([3, 1], 1))
        # 关着裁边时刷新，再打开仍是原来的手动裁量。
        window.trim_toggle.invoke()
        panel.start_comparison(window, trial=window.snapshot())
        self.wait_for_preview()
        self.assertNotIn("trim", window.spec)
        window.trim_toggle.invoke()
        self.wait_for_preview()
        self.assertEqual(window.spec["trim"], [3, 1])
        window.confirm_button.invoke()
        self.wait(lambda: self.app.queued_jobs == 1 and not panel.busy)
        with self.app.workspace.use() as db:
            (saved,), = db.conn.execute("SELECT join_info FROM repair_queue")
        saved = json.loads(saved)
        self.assertEqual((saved["trim"], saved["offset"]), ([3, 1], 1))
        self.assertEqual(saved["tuning"]["trim"], dict(auto=[0, 0], final=[3, 1], manual=True))
        self.assertEqual(digest(self.book), self.original)

    def test_dragging_divider_leaves_room_for_both_cuts(self):
        root, window = self.root, self.pages
        root.attributes("-alpha", 0)
        root.geometry("%dx%d+-6000+-5000" % root.minsize())
        root.deiconify()
        right = window.win.master
        divider = right.master
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()

        def check_visible():
            for control in (window.trim_auto, window.trim_toggle, window.confirm_button,
                            *(c for side in window.trim_controls for c in side)):
                with self.subTest(vertical=window.vertical, control=str(control)):
                    self.assertGreaterEqual(control.winfo_width(), control.winfo_reqwidth())
                    # 放不下时控件仍报告正常尺寸，是被上层容器裁掉的，逐层检查。
                    parent = control.master
                    while parent is not root:
                        x = control.winfo_rootx() - parent.winfo_rootx()
                        self.assertGreaterEqual(x, 0)
                        self.assertLessEqual(x + control.winfo_width(), parent.winfo_width())
                        parent = parent.master

        for vertical in (False, True):
            # 第二轮是在分隔条已拖到最窄时直接切到竖拼，控件不能因换了箭头而放不下。
            window.axis_buttons[vertical].invoke()
            self.wait_for_preview()
            root.update()
            check_visible()
            needed = max(window.options.winfo_reqwidth() + 28, window.trim_box.winfo_reqwidth() + 20)
            total, y = divider.winfo_width(), divider.winfo_height() // 2
            for start in (total // 2, None):
                # 先从中间拖，再从停住的地方继续往右拖。拖动中和停手后都要留够位置。
                if start:
                    divider.sashpos(0, start)
                    root.update()
                start = divider.sashpos(0)
                root.tk.call("ttk::panedwindow::Press", divider, start + 1, y)
                for x in range(start + 1, total - 90, 23):
                    root.tk.call("ttk::panedwindow::Drag", divider, x, y)
                    root.update()
                    self.assertGreaterEqual(right.winfo_width(), needed)
                root.tk.call("ttk::panedwindow::Release", divider, x, y)
                root.update()
                self.assertLess(right.winfo_width(), needed + 30)
                check_visible()

    def test_gap_and_manual_spacing_use_original_pixel_units_and_no_rereads(self):
        window = self.pages

        def compare(path, spec, **_):
            # 横向没有可裁边，纵向同时有裁边上限与建议加缝。两种情况均应使用未裁原图加缝。
            vertical = spec["vertical"]
            image = Image.new("RGB", (10, 27) if vertical else (20, 15), "green")
            if vertical:
                image.info["untrimmed"] = Image.new("RGB", (10, 30), "red")
            image.info.update(gap=28, gap_color="white", prefer_trim=vertical,
                              spaced=Image.new("RGB", (10, 44) if vertical else (34, 15), "blue"))
            return (image, (20, 54), [2, 4]) if vertical else (image, (40, 30), [0, 0])

        with patch.object(spread, "preview_join", side_effect=compare) as detect, \
                patch.object(window, "submit") as submit:
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertEqual(window.spacing_entry.get(), "28")
            self.assertEqual(window.spec["gap"], 28)
            self.assertEqual(window.spec["gap_color"], "white")
            self.assertIn("新增白边 28 像素", window.trim_status["text"])
            self.assertIn("68 × 30", window.preview_title["text"])
            auto = window.spread
            window.spacing_minus.invoke()
            self.assertEqual(window.spec["gap"], 27)
            self.assertEqual(window.spread.getpixel((10, 3)), (255, 255, 255))
            window.spacing_plus.invoke()
            self.assertIs(window.spread, auto)
            self.set_spacing(0)
            self.assertNotIn("gap", window.spec)
            self.assertNotIn("gap_color", window.spec)
            self.assertTrue(window.spacing_minus.instate(["disabled"]))
            self.assertEqual(window.spread.size, (20, 15))
            with patch.object(spread, "MAX_PIXELS", 40 * 30):
                window.spacing_plus.invoke()
                self.wait(lambda: not window.redraw)
                self.assertIn("过大", window.trim_status["text"])
                self.assertTrue(window.confirm_button.instate(["disabled"]))
            self.set_spacing(96)
            self.assertTrue(window.spacing_plus.instate(["disabled"]))
            self.set_spacing(97)
            self.wait(lambda: not window.redraw)
            self.assertTrue(window.confirm_button.instate(["disabled"]))
            window.confirm()
            submit.assert_not_called()
            window.trim_auto.invoke()
            self.wait_for_preview()
            self.assertIs(window.spread, auto)
            detect.assert_called_once()
            window.axis_buttons[True].invoke()
            self.wait_for_preview()
            self.assertIn("20 × 88", window.preview_title["text"])
            self.assertNotIn("trim", window.spec)
            self.set_spacing(-3)
            self.assertEqual(window.spec["trim"], [1, 2])
            self.assertNotIn("gap", window.spec)
            self.assertNotIn("gap_color", window.spec)
            self.set_spacing(12)
            self.assertNotIn("trim", window.spec)
            self.assertEqual(window.spread.size, (10, 36))
            self.assertEqual(window.spread.getpixel((5, 14)), (255, 0, 0))
            self.assertEqual(window.spread.getpixel((5, 15)), (255, 255, 255))
            self.assertIn("20 × 72", window.preview_title["text"])
            self.assertIn("手动增距", window.trim_status["text"])
            self.wait_for_preview()
            window.confirm_button.invoke()
            self.assertEqual(detect.call_count, 2)
            self.assertEqual(submit.call_args.args[1]["gap"], 12)
            self.assertEqual(submit.call_args.args[1]["gap_color"], "white")
            self.assertEqual(submit.call_args.args[1]["tuning"]["spacing"], dict(auto=28, final=12, manual=True))

    def test_white_trim_precedes_auto_and_manual_gap(self):
        window = self.pages
        base = Image.new("RGB", (33, 30), "red")
        spaced = Image.new("RGB", (38, 30), "green")
        base.info.update(base_trim=True, gap=5, gap_color="black", spaced=spaced)
        with patch.object(spread, "preview_join", return_value=(base, base.size, [3, 4])) as detect, \
                patch.object(window, "submit") as submit:
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertIs(window.spread, spaced)
            self.assertIn("38 × 30", window.preview_title["text"])
            self.assertEqual(window.trim_status["text"], "自动去白边 左 3、右 4 像素，自动加黑缝 5 像素")
            self.assertIn("0 直接贴合", window.spacing_hint["text"])
            self.assertEqual(window.spacing_entry.get(), "5")
            self.assertEqual(window.spec["trim"], [3, 4])
            self.assertEqual(window.spec["gap"], 5)
            self.set_spacing(0)
            self.assertIs(window.spread, base)
            self.assertEqual(window.spec["trim"], [3, 4])
            self.assertNotIn("gap", window.spec)
            self.assertNotIn("gap_color", window.spec)
            self.assertIn("直接贴合", window.trim_status["text"])
            self.assertTrue(window.spacing_minus.instate(["disabled"]))
            self.set_spacing(-1)
            self.wait(lambda: not window.redraw)
            self.assertTrue(window.confirm_button.instate(["disabled"]))
            window.confirm()
            submit.assert_not_called()
            window.trim_auto.invoke()
            self.wait_for_preview()
            self.assertIs(window.spread, spaced)
            self.assertEqual(window.spacing_entry.get(), "5")
            window.spacing_plus.invoke()
            self.assertEqual(window.spread.size, (39, 30))
            self.assertEqual(window.spread.getpixel((16, 4)), (255, 0, 0))
            self.assertEqual(window.spread.getpixel((17, 4)), (0, 0, 0))
            self.assertEqual(window.spread.getpixel((22, 4)), (0, 0, 0))
            self.assertEqual(window.spread.getpixel((23, 4)), (255, 0, 0))
            self.wait_for_preview()
            window.confirm_button.invoke()
            spec = submit.call_args.args[1]
            self.assertEqual((spec["trim"], spec["gap"], spec["gap_color"]), ([3, 4], 6, "black"))
            detect.assert_called_once()

    def test_sloped_white_trim_kept_at_zero_and_forwarded_to_manual_gap(self):
        window = self.pages
        base = Image.new("RGB", (10, 26), "red")
        bands = [[0, 10, 0], [10, 20, 2]]
        base.info.update(base_trim=True, seam=bands)
        spaced = Image.new("RGB", (10, 28), "green")
        with patch.object(spread, "preview_join", return_value=(base, (20, 52), [3, 5])), \
                patch.object(desktop.neighbors, "space_preview", return_value=(spaced, (20, 56))) as make_gap, \
                patch.object(window, "submit") as submit:
            window.join_buttons[2, True].invoke()
            self.wait_for_preview()
            self.assertEqual(window.spacing_entry.get(), "0")
            self.assertEqual(window.spec["trim"], [3, 5])
            self.assertTrue(window.spacing_minus.instate(["disabled"]))
            self.set_spacing(4)
            make_gap.assert_called_once_with(base, (20, 52), 27, True, 4, "black", bands=bands)
            self.assertIs(window.spread, spaced)
            self.assertIn("20 × 56", window.preview_title["text"])
            window.trim_auto.invoke()
            self.wait_for_preview()
            self.assertIs(window.spread, base)
            window.confirm_button.invoke()
            spec = submit.call_args.args[1]
            self.assertEqual(spec["trim"], [3, 5])
            self.assertFalse({"gap", "gap_color", "seam"} & spec.keys())

    def test_partial_cut_skips_unsafe_sloped_widths(self):
        window = self.pages
        image = Image.new("RGB", (31, 30), "red")
        image.info.update(prefer_trim=True, seam=[[0, 30, 4]],
                          untrimmed=Image.new("RGB", (40, 30), "green"))
        with patch.object(spread, "preview_join", return_value=(image, image.size, [2, 7])):
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertEqual(window.spacing_entry.get(), "-9")
            window.spacing_plus.invoke()
            self.assertEqual(window.spacing_entry.get(), "-5")
            self.assertEqual(window.spec["trim"], [2, 3])
            window.spacing_minus.invoke()
            self.assertEqual(window.spec["trim"], [2, 7])
            self.set_spacing(-7)
            self.wait(lambda: not window.redraw)
            self.assertTrue(window.confirm_button.instate(["disabled"]))
            self.assertIn("斜裁 -9", window.trim_status["text"])
            self.set_spacing(-4)
            self.wait_for_preview()
            self.assertEqual(window.spec["trim"], [2, 2])

    def test_gap_joins_queue_and_writes_black_on_explicit_accept(self):
        window = self.pages
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()
        self.set_spacing(28)
        self.wait_for_preview()
        self.assertIn("新增黑边 28 像素", window.trim_status["text"])
        self.assertEqual(window.spread.size, (68, 30))
        expected = window.spread.tobytes()
        self.assertEqual(self.app.queued_jobs, 0)
        window.confirm_button.invoke()
        self.wait(lambda: self.app.queued_jobs == 1 and window.pages and not self.app.review.busy)
        self.assertEqual(window.images[0].tobytes(), expected)
        self.assertEqual(digest(self.book), self.original)
        self.app.run.cancel.invoke()
        self.wait(lambda: not self.app.stopping)
        with self.app.workspace.use() as db:
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(history.count(db, "joined"), 1)
        with ZipFile(self.book) as book, Image.open(BytesIO(book.read("0.png"))) as result:
            self.assertEqual(result.size, (68, 30))
            self.assertEqual(result.tobytes(), expected)
            self.assertEqual(result.getpixel((20, 5)), (0, 0, 0))
        panel = self.app.review
        self.assertEqual(list(desktop.MODES), ["待处理", "已接受", "不操作"])
        panel.mode.set("已接受")
        panel.load()
        self.wait(lambda: not panel.busy and panel.total == 1 and panel.images)
        self.assertTrue(panel.current["join_info"])
        self.assertIn("新增黑色间距 28 像素", panel.details.get())
        self.assertTrue(panel.trim_button.instate(["disabled"]))
        self.assertEqual([image.size for image in panel.images[0]], [(20, 30), (20, 30)])

    def test_sketch_is_marked_until_result_arrives(self):
        window = self.pages
        resume = Event()
        self.addCleanup(resume.set)
        real = spread.preview_join

        def slow(*args, **kw):
            self.assertTrue(resume.wait(6))
            return real(*args, **kw)

        with patch.object(spread, "preview_join", slow):
            window.join_buttons[2, False].invoke()
            self.wait(lambda: not window.redraw)
            self.assertIn("正在计算", window.join_status["text"])
            self.assertEqual(window.spread.size, (40, 30))
            for control in (window.spacing_entry, window.spacing_plus, window.offset_entry, window.offset_plus,
                            window.trim_auto, window.confirm_button):
                self.assertTrue(control.instate(["disabled"]))
            # 换向、放弃仍可用，不必等算完。
            self.assertTrue(window.axis_buttons[True].instate(["!disabled"]))
            self.assertTrue(window.discard_button.instate(["!disabled"]))
            with patch.object(desktop, "fit_picture") as fit, patch.object(window, "draw_progress") as bar:
                window.draw()
                fit.assert_called_once_with(window.join_canvas, window.spread, dim=True)
                bar.assert_called_once_with()
            resume.set()
            self.wait_for_preview()
            self.assertIn("已算完，可手动调整", window.join_status["text"])
            self.assertTrue(window.spacing_plus.instate(["!disabled"]))
            self.assertTrue(window.offset_plus.instate(["!disabled"]))
            with patch.object(desktop, "fit_picture") as fit, patch.object(window, "draw_progress") as bar:
                window.draw()
                fit.assert_called_once_with(window.join_canvas, window.spread, dim=False)
                bar.assert_not_called()
            # 手动调整不重新计算，状态保持已算完。
            window.spacing_plus.invoke()
            self.assertIn("已算完", window.join_status["text"])
            self.wait_for_preview()

    def test_progress_card_fits_any_canvas_and_moves(self):
        window = self.pages
        canvas = window.join_canvas
        window.computing = True
        self.addCleanup(setattr, window, "computing", False)
        for width, height in ((900, 600), (420, 90), (200, 30), (30, 8), (1, 1)):
            with self.subTest(size=(width, height)), \
                    patch.object(canvas, "winfo_width", return_value=width), \
                    patch.object(canvas, "winfo_height", return_value=height):
                canvas.delete("all")
                window.progress = None
                window.draw_progress()
                if not window.progress:
                    self.assertLess(height, 30)
                    self.assertFalse(canvas.find_all())
                    continue
                left, top, right, bottom = canvas.bbox("all")
                self.assertGreaterEqual(left, 0)
                self.assertLessEqual(right, width)
                if height >= 90:
                    self.assertGreaterEqual(top, 0)
                    self.assertLessEqual(bottom, height)
                if height == 600:
                    texts = [canvas.itemcget(i, "text") for i in canvas.find_all() if canvas.type(i) == "text"]
                    self.assertEqual(len(texts), 2)
                    self.assertTrue(any("草图" in text for text in texts))
                bar = window.progress[0]
                with patch.object(desktop.time, "monotonic", side_effect=[0, .5]):
                    window.move_progress()
                    before = canvas.coords(bar)
                    window.move_progress()
                self.assertNotEqual(canvas.coords(bar), before)

    def test_waiting_for_book_lock_is_shown_then_computed(self):
        window = self.pages
        lock = self.app.workspace.book(self.book)
        lock.acquire()
        try:
            window.join_buttons[2, False].invoke()
            self.wait(lambda: window.join_state == "blocked")
            self.assertIn("等本书空闲", window.join_status["text"])
            self.assertTrue(window.confirm_button.instate(["disabled"]))
        finally:
            lock.release()
        self.wait_for_preview()
        self.assertEqual(window.join_state, "done")

    def test_same_join_is_computed_once_and_shown_without_sketch(self):
        window = self.pages
        with patch.object(spread, "preview_join", wraps=spread.preview_join) as detect:
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            first = window.spread
            window.axis_buttons[True].invoke()
            self.wait_for_preview()
            self.assertEqual(detect.call_count, 2)
            with patch.object(window, "sketch") as sketch:
                window.axis_buttons[False].invoke()
                self.assertNotEqual(window.join_state, "busy")
                self.assertTrue(window.confirm_button.instate(["disabled"]))
                self.wait_for_preview()
                self.assertIs(window.spread, first)
                window.discard_button.invoke()
                window.join_buttons[2, False].invoke()
                self.wait_for_preview()
                self.assertIs(window.spread, first)
                sketch.assert_not_called()
            self.assertEqual(detect.call_count, 2)
            # 换了角度就是另一组拼接。
            window.discard_button.invoke()
            window.turn(2)
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertEqual(detect.call_count, 3)
            self.assertEqual(window.spec["angles"], [90, 0])

    def test_failed_join_is_retried(self):
        window = self.pages
        with patch.object(spread, "preview_join", side_effect=ValueError("无法测量")):
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertIn("按原边拼接", window.join_status["text"])
            self.assertEqual(window.spread.size, (40, 30))
            self.assertFalse(window.computing)
            self.assertIsNone(window.progress)
        window.discard_button.invoke()
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()
        self.assertEqual(window.join_state, "done")

    def test_rewritten_book_cannot_be_accepted_from_cached_preview(self):
        window = self.pages
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()
        window.axis_buttons[True].invoke()
        self.wait_for_preview()
        stat = self.book.stat()
        os.utime(self.book, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
        with patch.object(window, "submit") as submit:
            # 算好的横拼和没算过的换位都要认出原书已变。
            for button in (window.axis_buttons[False], window.swap_button):
                button.invoke()
                self.wait(lambda: not window.detection and not window.redraw)
                self.assertEqual(window.join_state, "stale")
                self.assertIn("原书已变化", window.preview_title["text"])
                self.assertEqual(window.spread.size, (40, 30))
                self.assertTrue(window.confirm_button.instate(["disabled"]))
                window.confirm()
            submit.assert_not_called()
        window.discard_button.invoke()
        self.assertTrue(window.join_buttons[2, False].instate(["!disabled"]))

    def test_slow_version_check_shows_waiting_state(self):
        window = self.pages
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()
        shown = window.spread
        window.axis_buttons[True].invoke()
        self.wait_for_preview()
        resume = Event()
        self.addCleanup(resume.set)

        def slow(path):
            self.assertTrue(resume.wait(6))
            return stamp(path)

        with patch.object(desktop, "stamp", slow):
            window.axis_buttons[False].invoke()
            self.assertEqual(window.join_state, "done")
            self.wait(lambda: window.computing)
            self.assertEqual(window.join_state, "busy")
            self.assertTrue(window.confirm_button.instate(["disabled"]))
            resume.set()
            self.wait_for_preview()
        self.assertEqual(window.join_state, "done")
        self.assertIs(window.spread, shown)

    def test_oversized_join_is_not_announced_as_possible(self):
        window = self.pages
        with patch.object(spread, "MAX_PIXELS", 40*30 - 1):
            window.join_buttons[2, False].invoke()
            self.wait(lambda: not window.detection and not window.redraw)
            self.assertIn("不能拼接", window.join_status["text"])
            self.assertIn("过大", window.trim_status["text"])
            self.assertTrue(window.confirm_button.instate(["disabled"]))

    def test_status_does_not_invite_adjusting_while_stopping(self):
        window = self.pages
        window.join_buttons[2, False].invoke()
        self.wait_for_preview()
        self.app.review.buttons(False)
        self.assertTrue(window.spacing_plus.instate(["disabled"]))
        self.assertIn("暂不能调整", window.join_status["text"])
        self.app.review.buttons(True)
        self.assertTrue(window.spacing_plus.instate(["!disabled"]))
        self.assertIn("可手动调整", window.join_status["text"])
        # 停止期间才算完的也一样。
        window.axis_buttons[True].invoke()
        self.app.review.buttons(False)
        self.wait(lambda: window.join_state == "done" and not window.redraw)
        self.assertIn("暂不能调整", window.join_status["text"])
        self.app.review.buttons(True)
        self.assertIn("可手动调整", window.join_status["text"])

    def test_book_is_released_while_join_is_computed(self):
        window = self.pages
        computing, resume = Event(), Event()
        self.addCleanup(resume.set)
        real = spread._fit_join

        def slow(*args):
            computing.set()
            self.assertTrue(resume.wait(6))
            return real(*args)

        with patch.object(spread, "_fit_join", slow):
            window.join_buttons[2, False].invoke()
            self.wait(computing.is_set)
            self.assertFalse(self.app.workspace.book(self.book).locked())
            resume.set()
            self.wait_for_preview()

    def test_switching_back_restores_every_detail(self):
        window = self.pages

        def compare(path, spec, **_):
            if spec["vertical"]:
                return Image.new("RGB", (20, 60), "gray"), (20, 60), [0, 0]
            image = Image.new("RGB", (33, 30), "red")
            image.info.update(base_trim=True, gap=5, gap_color="black", spaced=Image.new("RGB", (38, 30), "green"),
                              untrimmed=Image.new("RGB", (40, 30), "blue"))
            return image, image.size, [3, 4]

        def state():
            window.trim_toggle.invoke()
            uncut = window.spread
            window.trim_toggle.invoke()
            self.wait_for_preview()
            return (window.spec, window.spread, uncut, window.spacing_entry.get(), window.offset_entry.get(),
                    window.trim_status["text"], window.preview_title["text"], window.spacing_hint["text"])

        with patch.object(spread, "preview_join", side_effect=compare) as detect:
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            before = state()
            self.assertEqual(before[0]["gap"], 5)
            for _ in range(2):
                window.axis_buttons[True].invoke()
                self.wait_for_preview()
                window.axis_buttons[False].invoke()
                self.wait_for_preview()
                self.assertEqual(state(), before)
            self.assertEqual(detect.call_count, 2)

    def test_click_does_not_wait_for_joins_computed_ahead(self):
        window = self.pages
        running, resume = Event(), Event()
        self.addCleanup(resume.set)
        real = spread._fit_join

        def slow(images, spec, max_side):
            if not spec["vertical"]:
                running.set()
                self.assertTrue(resume.wait(6))
            return real(images, spec, max_side)

        with patch.object(spread, "_fit_join", side_effect=slow) as detect:
            for order in ((2, 1), (1, 2)):
                window.ahead.append(window.detect(window.join_spec(order, [0, 0], False), ahead=True))
            self.wait(running.is_set)
            # 没提前算的立即开始。
            window.join_buttons[2, True].invoke()
            self.wait_for_preview()
            self.assertEqual(window.join_state, "done")
            self.assertEqual(detect.call_count, 2)
            # 还在排队的改为立即开始，不等前一组算完。
            resume.set()
            window.axis_buttons[False].invoke()
            self.wait_for_preview()
            window.swap_button.invoke()
            self.wait_for_preview()
            self.assertEqual(sum(not c.args[1]["vertical"] for c in detect.call_args_list), 2)

    def test_suggested_join_is_ready_before_click(self):
        panel, window = self.app.review, self.pages
        book = self.another_book()
        match = dict(first="1.png", second="2.png", names=["2.png", "1.png"], angles=[90, 270],
                     vertical=True, score=.95, reason="试拼")
        with self.app.workspace.use() as db:
            db.finish(book, stamp(book), digest(book), "checked", Report(pages=5, review={}),
                      pairs=pairscan.Result(digest(book), True, "default", [match],
                                            order=[f"{i}.png" for i in range(5)]))
        with patch.object(spread, "preview_join", wraps=spread.preview_join) as detect:
            panel.load()
            self.wait(lambda: not panel.busy and any(r.get("pair") for r in panel.rows))
            row = next(r for r in panel.rows if r.get("pair"))
            panel.table.selection_set(str(row["id"]))
            self.wait(lambda: not panel.busy and panel.current["id"] == row["id"] and window.ahead
                      and all(f.done() for f in window.ahead))
            detect.assert_called_once()
            self.assertIsNone(window.spread)  # 只在后台计算，不改变三页对照。
            spec = detect.call_args.args[1]
            with patch.object(window, "sketch") as sketch:
                window.suggested_button.invoke()
                self.wait_for_preview()
                sketch.assert_not_called()
            self.assertEqual({k: window.spec[k] for k in spec}, spec)
            self.assertEqual((spec["names"], spec["angles"], spec["vertical"]), (["2.png", "1.png"], [90, 270], True))
            detect.assert_called_once()

    def test_hinted_direction_is_ready_on_both_sides(self):
        panel, window = self.app.review, self.pages
        with self.app.workspace.use() as db, db.guard, db.conn:
            db.conn.execute("UPDATE questions SET precheck='manual',review_reason=? WHERE name='2.png'",
                            ("检查拼接 · 可能横拼，人物跨出画面",))
        with patch.object(spread, "preview_join", wraps=spread.preview_join) as detect:
            panel.load()
            self.wait(lambda: not panel.busy and any(r.get("review_reason") for r in panel.rows))
            row = next(r for r in panel.rows if r.get("review_reason"))
            panel.table.selection_set(str(row["id"]))
            self.wait(lambda: not panel.busy and panel.current["id"] == row["id"] and len(window.ahead) == 2
                      and all(f.done() for f in window.ahead))
            self.assertEqual(sorted(tuple(c.args[1]["names"]) for c in detect.call_args_list),
                             [("2.png", "1.png"), ("3.png", "2.png")])
            for partner in (0, 2):
                window.join_buttons[partner, False].invoke()
                self.wait_for_preview()
                window.discard_button.invoke()
            self.assertEqual(detect.call_count, 2)

    def test_leaving_row_cancels_joins_computed_ahead(self):
        window = self.pages
        waiting, plain = Mock(), Mock()
        window.ahead[:] = [waiting, plain]
        window.ahead_poll = window.win.after(60_000, self.fail)
        window.clear()
        waiting.cancel.assert_called_once_with()
        plain.cancel.assert_called_once_with()
        self.assertFalse(window.ahead)
        self.assertIsNone(window.ahead_poll)

    def test_seam_error_can_only_submit_without_trim(self):
        window = self.pages
        with patch.object(spread, "preview_join", side_effect=ValueError("无法测量")), \
                patch.object(window, "submit") as submit:
            window.join_buttons[2, False].invoke()
            self.wait_for_preview()
            self.assertIn("检测失败", window.trim_status["text"])
            self.assertIn("裁 0 像素", window.trim_status["text"])
            self.assertEqual(window.spacing_entry.get(), "0")
            self.assertTrue(window.spacing_entry.instate(["disabled"]))
            self.assertTrue(window.trim_auto.instate(["disabled"]))
            window.confirm_button.invoke()
            self.assertNotIn("trim", submit.call_args.args[1])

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


class StartupLockTest(TestCase):
    def test_window_loads_after_other_process_releases_records(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        errors = []
        root.report_callback_exception = lambda kind, error, trace: errors.append(error)
        base = Path(self.enterContext(TemporaryDirectory()))
        state = base / "state"
        # 另开句柄持锁，与复核服务等其他进程直接占用登记库相同。
        held = ExitStack()
        held.enter_context(single_writer(state))
        self.addCleanup(held.close)
        app = desktop.App(root, state=state, home=base, library=base)

        def wait(check):
            end = monotonic() + 8
            while not check():
                root.update()
                self.assertFalse(errors, errors)
                self.assertLess(monotonic(), end, app.run.live.get())
                sleep(.01)

        wait(lambda: "释放后自动载入" in app.run.live.get())
        sleep(1.5)
        root.update()
        self.assertFalse(app.worker.is_alive())
        self.assertNotIn("无法", app.job_text.get())
        held.close()
        wait(app.worker.is_alive)
        app.close()
        wait(lambda: app.closed)
        app.review.pool.shutdown(wait=True)
