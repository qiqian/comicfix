"""接缝两侧手动裁边。界面只用内存图，写回只用临时书。"""

from concurrent.futures import Future
import gc
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image, ImageChops, ImageDraw, ImageStat

import desktop
from comicfix import history, jobs, neighbors, spread
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.seam_edge import lean_page
from comicfix.viewer import read_page
from comicfix.vision import digest
from test_seam import complementary, encode
from test_seam_edge import image as picture, page as sloped
from test_seam_rim import black_sample


def ready(value):
    future = Future()
    future.set_result(value)
    return future


def page(color, first, white, *, vertical=False):
    """靠接缝的一边留 white 像素白纸，画面带一条斜线，错位或裁错时像素必然不同。"""
    image = Image.new("RGB", (160, 120) if vertical else (120, 160), color)
    ImageDraw.Draw(image).line((0, 10, *image.size), fill="yellow", width=3)
    w, h = image.size
    if vertical:
        image.paste("white", (0, h-white, w, h) if first else (0, 0, w, white))
    else:
        image.paste("white", (w-white, 0, w, h) if first else (0, 0, white, h))
    return image


class ManualTrimControls(TestCase):
    @classmethod
    def tearDownClass(cls):
        # 在主线程回收 Tk 回调的循环引用，避免之后的写回测试在线程池中释放 Tcl。
        gc.collect()

    def setUp(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        root.withdraw()
        self.errors = []
        root.report_callback_exception = lambda kind, error, trace: self.errors.append(error)
        self.addCleanup(lambda: self.assertFalse(self.errors))
        self.enterContext(patch.object(desktop, "_fit_popup"))
        self.enterContext(patch.object(desktop.PageComparison, "close", create=True))
        # 缩图也在主线程做。前面用例的 Tk 循环引用若恰好在缩图线程中被回收，整个测试进程会退出。
        self.enterContext(patch.object(spread._SHRINK, "submit", side_effect=lambda job, *a, **k: ready(job(*a, **k))))
        self.window = desktop.PageComparison(root)
        self.addCleanup(self.window.clear)
        self.window.arrange(True)
        self.submit = Mock()
        self.detect = Mock(side_effect=self.compute)
        self.load(page("red", True, 6), page("navy", False, 4))

    def load(self, left, right):
        """从右往左读，横拼时前一页在右。"""
        self.images = {"1.png": right, "2.png": left}
        pages = neighbors.NeighborPages((None, left), (None, "1.png", "2.png"), (None, right.size, left.size))
        self.window.show(right, 0, "stamp", ready(pages), self.submit, self.detect)

    def turned(self, spec):
        return [self.images[n].rotate(-a, expand=True) for n, a in zip(spec["names"], spec["angles"])]

    def compute(self, spec):
        return ready(spread._fit_join(self.turned(spec), spec, 2200))

    def suggest(self, spec, offset, gap):
        with patch.object(spread, "choose_alignment", return_value=(offset, 0)), \
                patch.object(spread, "choose_joint", return_value=None), \
                patch.object(spread, "choose_spacing", return_value=(spec["trim"], gap)):
            return self.compute(spec)

    def expected(self, trim, **extra):
        return spread._assemble(self.turned(self.window.spec), self.window.vertical, trim, **extra)[0]

    def open(self, vertical=False):
        self.window.preview(2, vertical)
        self.settle()

    def settle(self):
        """立即执行正在等候的回调，不真的等半秒。"""
        w = self.window
        if w.detection_poll:
            w.win.after_cancel(w.detection_poll)
        if w.detection:
            (w.check_realign if w.spacing_views else w.check_detection)(w.detection)
        elif w.detection_poll:
            w.realign()
        self.redraw()

    def redraw(self):
        if self.window.redraw:
            self.window.win.after_cancel(self.window.redraw)
            self.window.draw()

    def type(self, side, text):
        entry = self.window.trim_controls[side][1]
        entry.delete(0, "end")
        entry.insert(0, str(text))

    def press(self, side, event):
        # 隐藏窗口收不到键盘事件，直接执行绑定的命令。
        entry = self.window.trim_controls[side][1]
        command = re.search(r"\[(\S+)", entry.bind(event))[1]
        return entry.tk.call(command, *["0"]*19)

    def shown(self):
        return [text.get() for text in self.window.trim_texts]

    def accept(self):
        self.window.confirm()
        spec = self.submit.call_args.args[1]
        spread.validate(spec)
        return spec

    def all_trim(self, state):
        return all(c.instate([state]) for controls in self.window.trim_controls for c in controls)

    def test_each_side_is_cut_at_once_then_realigned(self):
        w = self.window
        for vertical, offset in ((False, 9), (True, -7)):
            with self.subTest(vertical=vertical):
                self.detect.side_effect = self.compute
                # 纵拼时前一页在上。
                self.load(*((page("navy", False, 4, vertical=True), page("red", True, 6, vertical=True)) if vertical
                            else (page("red", True, 6), page("navy", False, 4))))
                self.detect.reset_mock()
                self.submit.reset_mock()
                self.open(vertical)
                a, b = ("上", "下") if vertical else ("左", "右")
                self.assertEqual([n["text"] for n in w.trim_names], [a + "页裁", b + "页裁"])
                self.assertEqual((self.shown(), w.trim_limits), (["6", "4"], [30, 30]))
                self.assertIn(f"自动去白边 {a} 6、{b} 4 像素", w.trim_status["text"])
                w.trim_controls[0][2].invoke()
                w.trim_controls[1][0].invoke()
                self.assertEqual(self.shown(), ["7", "3"])
                self.assertIn(f"手动裁边 {a} 7、{b} 3 像素", w.trim_status["text"])
                self.assertEqual(w.spread.tobytes(), self.expected([7, 3], offset=w.offset).tobytes())
                # 画面已经换了，但还没重新对齐，不能接受，也没有立即重算。
                self.detect.assert_called_once()
                self.redraw()
                self.assertEqual(w.join_status["text"], "正在重新对齐…")
                self.assertTrue(w.confirm_button.instate(["disabled"]))
                w.confirm()
                self.submit.assert_not_called()
                self.detect.side_effect = lambda spec: self.suggest(spec, offset, 5)
                self.settle()
                self.assertEqual(self.detect.call_args.args[0], dict(
                    names=w.spec["names"], angles=[0, 0], vertical=vertical, stamp="stamp", trim=[7, 3]))
                self.assertEqual((w.spec["trim"], w.spec["offset"], w.spec["gap"]), ([7, 3], offset, 5))
                self.assertEqual(w.spread.tobytes(), self.expected([7, 3], offset=offset, gap=5).tobytes())
                self.assertIn("可手动调整", w.join_status["text"])
                # 提示紧挨着裁量框，要写明说的是间距。
                self.assertIn("间距 0 直接贴合", w.spacing_hint["text"])
                self.assertEqual(self.accept()["tuning"], dict(
                    model=spread.SEAM_VERSION, spacing=dict(auto=5, final=5, manual=False),
                    offset=dict(auto=offset, final=offset, manual=False),
                    trim=dict(auto=[6, 4], final=[7, 3], manual=True)))

    def test_keys_step_and_stop_at_limits(self):
        w = self.window
        self.open()
        for event, value in (("<Up>", "7"), ("<Shift-Up>", "17"), ("<Shift-Up>", "27"), ("<Shift-Up>", "30"),
                             ("<Up>", "30"), ("<Down>", "29"), ("<Shift-Down>", "19"), ("<Shift-Down>", "9"),
                             ("<Shift-Down>", "0"), ("<Down>", "0")):
            self.assertEqual(self.press(0, event), "break")
            self.assertEqual(self.shown(), [value, "4"])
        minus, entry, plus = w.trim_controls[0]
        self.assertTrue(minus.instate(["disabled"]) and plus.instate(["!disabled"]))
        # 可以只裁一侧。
        self.assertEqual(w.spec["trim"], [0, 4])
        self.type(0, 30)
        self.assertTrue(minus.instate(["!disabled"]) and plus.instate(["disabled"]))
        self.settle()
        self.assertEqual(w.spec["trim"], [30, 4])
        # 到头再按不算修改，不必重算。
        self.detect.reset_mock()
        self.press(0, "<Up>")
        self.assertTrue(w.aligned and not w.detection_poll)
        self.detect.assert_not_called()

    def test_invalid_numbers_never_submit_the_previous_preview(self):
        w = self.window
        self.open()
        for text in ("", "-", "-1", "31", "x"):
            with self.subTest(text=text):
                self.type(1, text)
                self.redraw()
                self.assertIn("右页裁请输入 0 至 30", w.trim_status["text"])
                self.assertTrue(w.confirm_button.instate(["disabled"]))
                w.confirm()
                self.submit.assert_not_called()
                self.assertTrue(w.trim_auto.instate(["!disabled"]))
        # 重算期间改成无效数值。算完也不能放行，也不覆盖正在输入的内容。
        self.type(1, 12)
        self.type(1, "")
        self.settle()
        self.assertTrue(w.aligned)
        self.assertEqual(self.shown(), ["6", ""])
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        self.assertIn("请输入", w.trim_status["text"])
        self.assertNotIn("正在", w.spacing_hint["text"])
        self.type(1, 13)
        self.settle()
        self.assertTrue(w.confirm_button.instate(["!disabled"]))
        self.assertEqual(w.spec["trim"], [6, 13])

    def test_new_change_discards_running_realignment(self):
        w = self.window
        self.open()
        waiting = [Future(), Future()]
        self.detect.side_effect = waiting
        self.press(0, "<Up>")
        self.settle()
        self.assertIs(w.detection, waiting[0])
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        # 重算期间两侧都还能继续调。
        self.assertTrue(self.all_trim("!disabled"))
        self.press(0, "<Up>")
        self.assertTrue(waiting[0].cancelled())
        w.check_realign(waiting[0])  # 旧回调迟到也不起作用。
        self.assertFalse(w.aligned or w.detection)
        self.settle()
        self.assertEqual(self.detect.call_args.args[0]["trim"], [8, 4])
        waiting[1].set_result(self.compute(self.detect.call_args.args[0]).result())
        self.settle()
        self.assertTrue(w.confirm_button.instate(["!disabled"]))
        self.assertEqual(self.accept()["trim"], [8, 4])

    def test_realignment_starts_half_a_second_after_last_change(self):
        w = self.window
        self.open()
        with patch.object(w.win, "after", wraps=w.win.after) as after:
            self.press(0, "<Up>")
            first = w.detection_poll
            self.press(0, "<Up>")
        self.assertEqual([c.args for c in after.call_args_list if c.args[0] == 500], [(500, w.realign)] * 2)
        self.assertNotEqual(w.detection_poll, first)
        with self.assertRaises(tk.TclError):
            w.win.tk.call("after", "info", first)

    def test_held_key_keeps_redrawing(self):
        w = self.window
        first = w.redraw
        self.assertIsNotNone(first)
        w.preview(2, False)
        w.check_detection(w.detection)
        # 刚进预览时画布还没排好版，不能沿用三页对照留下的那次重绘。
        self.assertNotEqual(w.redraw, first)
        self.settle()
        self.press(0, "<Up>")
        pending = w.redraw
        for _ in range(3):
            self.press(0, "<Up>")
        # 连发比重绘的等待还密。已排好的重绘不能一再推迟，否则松手才换图。
        self.assertEqual(w.redraw, pending)
        painted = Mock()
        w.win.after_idle(painted)
        with patch.object(desktop, "fit_picture", wraps=desktop.fit_picture) as show:
            self.redraw()
        self.assertEqual(show.call_args.args[1].tobytes(), self.expected([10, 4], offset=w.offset).tobytes())
        # 上屏属于空闲任务，按键占满事件循环时轮不到，重绘要自己带上。
        painted.assert_called_once()
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        # 画完以后再按，又会排下一次。
        self.press(0, "<Up>")
        self.assertNotIn(w.redraw, (None, pending))

    def test_waiting_for_book_is_told_apart_from_realigning(self):
        w = self.window
        self.open()
        future = Future()
        future.blocked = True
        self.detect.side_effect = [future]
        self.press(0, "<Up>")
        self.settle()
        self.assertEqual(w.join_state, "blocked")
        future.set_running_or_notify_cancel()
        self.settle()
        self.assertEqual(w.join_state, "realign")

    def test_failed_realignment_keeps_cut_and_stays_adjustable(self):
        w = self.window
        self.open()
        w.offset_plus.invoke()
        offset = w.offset
        broken = Future()
        broken.set_exception(ValueError("读取失败"))
        for failure in (ValueError("读取失败"), broken):
            with self.subTest(failure=failure):
                self.detect.side_effect = [failure]
                self.press(1, "<Shift-Up>")
                self.settle()
                self.assertEqual(w.join_status["text"], "没能重新对齐")
                self.assertIn("没能重新对齐", w.spacing_hint["text"])
                self.assertIn("读取失败", w.spacing_hint["text"])
                self.assertTrue(w.confirm_button.instate(["!disabled"]))
                self.assertEqual(w.spec["offset"], offset)
        self.assertEqual(w.spec["trim"], [6, 24])
        w.spacing_plus.invoke()
        self.redraw()
        spec = self.accept()
        self.assertEqual((spec["trim"], spec["gap"], spec["offset"]), ([6, 24], 1, offset))
        self.assertEqual(spec["tuning"]["spacing"], dict(auto=0, final=1, manual=True))

    def test_changed_book_cannot_be_accepted_after_manual_cut(self):
        w = self.window
        self.open()
        self.detect.side_effect = spread.BookChanged("原书已变化")
        self.press(0, "<Up>")
        self.settle()
        self.assertEqual(w.join_state, "stale")
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        self.assertTrue(self.all_trim("disabled"))
        w.confirm()
        self.submit.assert_not_called()

    def test_only_untouched_axes_follow_new_suggestions(self):
        w = self.window
        self.open()
        self.detect.side_effect = lambda spec: self.suggest(spec, 8, 5)
        w.offset_plus.invoke()
        self.press(0, "<Up>")
        w.offset_plus.invoke()  # 重算期间也能调别的轴。
        self.assertFalse(w.aligned)
        self.settle()
        self.assertEqual((w.offset, w.spacing), (2, 5))
        self.assertEqual(w.spread.tobytes(), self.expected([7, 4], offset=2, gap=5).tobytes())
        w.spacing_minus.invoke()
        self.detect.side_effect = lambda spec: self.suggest(spec, 3, 9)
        self.press(0, "<Up>")
        self.settle()
        spec = self.accept()
        self.assertEqual((spec["offset"], spec["gap"], spec["trim"]), (2, 4, [8, 4]))
        self.assertEqual(spec["tuning"]["offset"], dict(auto=3, final=2, manual=True))
        self.assertEqual(spec["tuning"]["spacing"], dict(auto=9, final=4, manual=True))

    def test_auto_button_and_returning_to_auto_numbers(self):
        w = self.window
        self.open()
        auto, before = w.spread, w.spec.copy()

        def check_auto(automatic):
            self.assertEqual(str(w.trim_auto["style"]), "Primary.TButton" if automatic else "TButton")
            self.assertTrue(w.trim_auto.instate(["disabled" if automatic else "!disabled"]))

        check_auto(True)
        self.press(0, "<Shift-Up>")
        check_auto(False)
        self.settle()
        w.offset_plus.invoke()
        w.spacing_plus.invoke()
        self.press(1, "<Up>")
        calls = self.detect.call_count
        w.trim_auto.invoke()
        # 还没开始的重算也一并作废。
        self.assertIsNone(w.detection_poll)
        self.assertIs(w.spread, auto)
        self.assertEqual((w.spec, self.shown(), w.trim_choice), (before, ["6", "4"], None))
        check_auto(True)
        # 逐个调回自动数值同样恢复自动结果，不必重算。
        self.press(0, "<Up>")
        self.press(0, "<Down>")
        self.redraw()
        self.assertIs(w.spread, auto)
        self.assertTrue(w.confirm_button.instate(["!disabled"]))
        check_auto(True)
        self.assertNotIn("trim", self.accept()["tuning"])
        self.assertEqual(self.detect.call_count, calls)

    def test_zero_on_both_sides_is_submitted_as_manual(self):
        w = self.window
        self.open()
        self.type(0, 0)
        self.type(1, 0)
        self.assertIn("手动裁边 左 0、右 0 像素", w.trim_status["text"])
        self.settle()
        self.assertEqual(w.spread.tobytes(), self.expected([0, 0], offset=w.offset, gap=w.spacing).tobytes())
        spec = self.accept()
        self.assertNotIn("trim", spec)
        self.assertEqual(spec["tuning"]["trim"], dict(auto=[6, 4], final=[0, 0], manual=True))

    def test_toggle_keeps_manual_cut_and_works_without_detected_paper(self):
        w = self.window
        self.load(page("red", True, 0), page("navy", False, 0))
        self.open()
        self.assertEqual(self.shown(), ["0", "0"])
        self.assertTrue(w.trim_toggle.instate(["disabled"]))
        self.type(1, 15)
        self.settle()
        self.assertTrue(w.trim_toggle.instate(["!disabled"]))
        before = w.spec.copy()
        w.trim_toggle.invoke()
        self.assertEqual(w.trim_toggle["text"], "开启裁边")
        self.assertTrue(self.all_trim("disabled"))
        self.assertNotIn("trim", w.spec)
        self.assertEqual(w.spread.tobytes(), self.expected([0, 0], offset=w.offset, gap=w.spacing).tobytes())
        self.redraw()
        spec = self.accept()
        self.assertNotIn("trim", spec)
        self.assertNotIn("trim", spec["tuning"])
        w.trim_toggle.invoke()
        self.assertEqual((w.spec, self.shown()), (before, ["0", "15"]))
        # 裁边关着时换到没有白边的接缝，开关不可用，仍要能直接手动裁。
        w.trim_toggle.invoke()
        w.swap()
        self.settle()
        self.assertTrue(w.trim_toggle.instate(["disabled"]))
        def check_untouched():
            self.assertEqual(w.trim_toggle["text"], "关闭裁边")
            self.assertTrue(w.trim_toggle.instate(["disabled"]) and w.trim_auto.instate(["disabled"]))
            self.assertIn("自动保留原边", w.trim_status["text"])
            self.assertNotIn("已关闭", w.spacing_hint["text"])
            self.assertTrue(all(entry.instate(["!disabled"]) for _, entry, _ in w.trim_controls))

        check_untouched()
        self.press(0, "<Up>")
        self.assertEqual(w.spec["trim"], [1, 0])
        self.assertEqual(w.trim_toggle["text"], "关闭裁边")
        # 先关闭裁边再点「自动」，也回到没有可裁边时的样子，不能停在「已关闭」又点不开。
        self.settle()
        w.trim_toggle.invoke()
        self.assertIn("已关闭", w.spacing_hint["text"])
        w.trim_auto.invoke()
        check_untouched()

    def test_another_seam_starts_from_automatic_cut(self):
        w = self.window
        for action in (w.swap, w.rotate_spread, lambda: w.set_axis(True), lambda: (w.back(), w.preview(2, False))):
            self.open()
            self.press(0, "<Shift-Up>")
            self.settle()
            self.assertEqual(w.trim_choice, [16, 4])
            action()
            self.assertIsNone(w.trim_choice)
            self.assertEqual(self.shown(), ["", ""])
            self.assertTrue(self.all_trim("disabled"))
            self.settle()
            self.assertEqual(w.join_state, "done")
            self.assertNotIn("手动裁边", w.trim_status["text"])
            self.assertTrue(w.trim_auto.instate(["disabled"]))
            w.back()

    def test_negative_spacing_becomes_straight_cut_from_zero(self):
        w = self.window
        uncut = spread._assemble([self.images["2.png"], self.images["1.png"]], False, [0, 0])[0]
        base = Image.new("RGB", (230, 160), "gray")
        base.info.update(prefer_trim=True, untrimmed=uncut)
        self.detect.side_effect = [ready((base, base.size, [6, 4]))]
        self.open()
        self.assertEqual((w.spacing, self.shown()), (-10, ["6", "4"]))
        w.spacing_plus.invoke()
        w.spacing_plus.invoke()
        self.assertEqual((w.spacing, self.shown()), (-8, ["5", "3"]))
        self.detect.side_effect = self.compute
        self.press(0, "<Up>")
        self.assertEqual((w.spec["trim"], w.spacing), ([6, 3], 0))
        self.assertTrue(w.spacing_minus.instate(["disabled"]))
        self.settle()
        spec = self.accept()
        self.assertEqual(spec["tuning"]["trim"], dict(auto=[6, 4], final=[6, 3], manual=True))
        self.assertFalse(spec["tuning"]["spacing"]["manual"])
        self.press(1, "<Up>")
        self.assertEqual((w.spacing, w.trim_choice), (-10, None))
        self.assertIs(w.spread, base)

    def test_sloping_seam_turns_straight(self):
        w = self.window
        self.load(*complementary())
        self.open()
        self.assertTrue(w.sloped)
        self.assertEqual(self.shown(), ["10", "16"])
        self.assertIn("左 10–14、右 12–16", w.trim_status["text"])
        self.press(0, "<Up>")
        self.assertTrue(w.offset_entry.instate(["!disabled"]))
        self.assertEqual(w.spread.tobytes(), self.expected([11, 16]).tobytes())
        self.settle()
        w.offset_plus.invoke()
        self.redraw()
        spec = self.accept()
        self.assertEqual((spec["trim"], spec["offset"]), ([11, 16], 1))
        self.press(0, "<Down>")
        self.assertTrue(w.sloped and w.offset_entry.instate(["disabled"]))

    def test_straightened_pages_stay_straight_while_cutting(self):
        w = self.window
        self.load(picture(sloped(20), True), picture(sloped(-12, seed=2)))
        self.open()
        lean, auto = list(w.lean), list(w.trim)
        self.assertTrue(all(lean))
        self.assertEqual((w.spec["lean"], w.spec["trim"]), (lean, auto))
        self.assertIn("已摆正", w.spacing_hint["text"])
        level = [lean_page(p, False, i == 0, n) for i, (p, n) in enumerate(zip(self.turned(w.spec), lean))]

        def cut(trim):
            joined, _ = spread._assemble(level, False, trim, offset=w.offset, gap=w.spacing)
            joined.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
            return joined

        self.press(0, "<Shift-Up>")
        trim = [auto[0] + 10, auto[1]]
        # 停手前先用摆正过的画面裁，不会跳回斜的。
        self.assertEqual((w.spec["lean"], w.spec["trim"]), (lean, trim))
        rough = ImageChops.difference(w.spread.convert("L"), cut(trim).resize(w.spread.size).convert("L"))
        plain, _ = spread._assemble(self.turned(w.spec), False, trim, offset=w.offset, gap=w.spacing)
        slanted = ImageChops.difference(w.spread.convert("L"), plain.resize(w.spread.size).convert("L"))
        self.assertLess(3 * ImageStat.Stat(rough).mean[0], ImageStat.Stat(slanted).mean[0])
        self.settle()
        self.assertEqual((w.join_state, w.spec["lean"], w.spec["trim"]), ("done", lean, trim))
        self.assertTrue(w.spread.tobytes() == cut(trim).tobytes())
        spec = self.accept()
        self.assertEqual((spec["lean"], spec["tuning"]["trim"]["final"]), (lean, trim))
        # 不裁边就是原页，不能带着摆正幅度提交。
        w.trim_toggle.invoke()
        self.assertNotIn("lean", w.spec)
        self.redraw()
        self.assertNotIn("lean", self.accept())
        w.trim_toggle.invoke()
        self.assertEqual(w.spec["lean"], lean)
        for side in (0, 1):
            self.type(side, 0)
        self.assertNotIn("lean", w.spec)
        self.settle()
        self.assertNotIn("lean", w.spec)
        self.type(0, 30)
        self.settle()
        self.assertEqual((w.spec["lean"], w.spec["trim"]), (lean, [30, 0]))
        w.trim_auto.invoke()
        self.assertEqual((w.spec["lean"], w.spec["trim"]), (lean, auto))

    def test_zero_on_both_sides_shows_the_original_even_if_realignment_fails(self):
        w = self.window
        self.load(picture(sloped(20), True), picture(sloped(-12, seed=2)))
        self.open()
        self.assertTrue(all(w.lean))
        self.detect.side_effect = ValueError("读取失败")
        for side in (0, 1):
            self.type(side, 0)
        self.settle()
        self.assertIn("没能重新对齐", w.spacing_hint["text"])
        # 屏幕上就是接受后写回的原页，不是摆正过的画面。
        plain, _ = spread._assemble(self.turned(w.spec), False, [0, 0], offset=w.offset, gap=w.spacing)
        plain.thumbnail(w.spread.size, Image.Resampling.LANCZOS)
        self.assertLess(ImageStat.Stat(ImageChops.difference(w.spread.convert("L"), plain.convert("L"))).mean[0], 1)
        spec = self.accept()
        self.assertNotIn("lean", spec)
        self.assertFalse(any(spec.get("trim", (0, 0))))

    def test_summary_lists_automatic_and_manual_cut(self):
        details = dict(names=["2.png", "1.png"], positions=[2, 1], angles=[0, 0], vertical=True, retained="1.png",
                       sizes=[[20, 30]] * 2, output_size=[20, 48], trim=[12, 0],
                       tuning=dict(model="seam-8", spacing=dict(auto=0, final=0, manual=False),
                                   offset=dict(auto=0, final=0, manual=False),
                                   trim=dict(auto=[3, 4], final=[12, 0], manual=True)))
        summary = desktop.join_summary(dict(join_info=json.dumps(details)), detail=True)
        self.assertIn("裁边    自动建议 上 3、下 4 像素 → 手调 上 12、下 0 像素", summary)
        self.assertNotIn("摆正", summary)
        del details["tuning"]["trim"]
        details["lean"] = [0, -7]
        summary = desktop.join_summary(dict(join_info=json.dumps(details)), detail=True)
        self.assertNotIn("裁边    ", summary)
        self.assertEqual(summary.count("按画面斜边摆正 7 像素"), 1)


class JoinCacheTests(TestCase):
    def test_manual_cuts_never_evict_automatic_results(self):
        with TemporaryDirectory() as folder, patch.object(desktop, "book_preview") as start, \
                patch.object(desktop.JoinPreviews, "recheck", side_effect=lambda future, _: future):
            start.side_effect = lambda *args, **_: ready(args[-1])
            joins = desktop.JoinPreviews(None, None, Workspace(Path(folder)), None)
            spec = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp="1")
            kept = [joins(dict(spec, vertical=v)) for v in (False, True)]
            cuts = [joins(dict(spec, trim=[n, 4])) for n in range(6)]
            self.assertEqual(len({id(f) for f in (*kept, *cuts)}), 8)
            self.assertEqual([joins(dict(spec, vertical=v)) for v in (False, True)], kept)
            self.assertIs(joins(dict(spec, trim=[5, 4])), cuts[5])
            self.assertIsNot(joins(dict(spec, trim=[0, 4])), cuts[0])
            self.assertEqual(len(joins.futures), 2 + joins.TRIMMED)


class ManualTrimWriting(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "日漫" / "手动裁边.cbz"
        self.path.parent.mkdir()

    def book(self, *images):
        with ZipFile(self.path, "w") as book:
            for i, image in enumerate(images, 1):
                book.writestr(f"{i}.png", encode(image))
        return stamp(self.path)

    def base(self, images, vertical=False):
        return dict(names=["1.png", "2.png"], angles=[0, 0], vertical=vertical, stamp=self.book(*images))

    def tuned(self, spec, auto, final, *, gap=0, offset=0):
        spec = dict(spec, tuning=dict(model=spread.SEAM_VERSION, spacing=dict(auto=gap, final=gap, manual=False),
                                      offset=dict(auto=offset, final=offset, manual=False),
                                      trim=dict(auto=auto, final=final, manual=True)))
        if any(final):
            spec["trim"] = final
        if gap:
            spec.update(gap=gap, gap_color="black")
        if offset:
            spec["offset"] = offset
        return spec

    def check_saved(self, spec, pages):
        """写回与排队预览一致，都是直裁，并能按记录还原两页。"""
        out = self.root / "out.cbz"
        _, _, details = spread.render_join(self.path, out, spec)
        details = json.loads(json.dumps(details))
        spread.check_details(details, "1.png")
        trim, vertical = spec.get("trim", [0, 0]), spec["vertical"]
        with ZipFile(self.path) as book, read_page(out, "1.png", max_side=spread.MAX_PIXELS) as saved:
            expected, _ = spread._assemble(pages, vertical, trim, gap=spec.get("gap", 0), offset=spec.get("offset", 0))
            self.assertEqual((saved.size, saved.tobytes()), (expected.size, expected.tobytes()))
            self.assertEqual(neighbors._queued_image(book, "1.png", spec).tobytes(), saved.tobytes())
            for i, (image, cut) in enumerate(zip(pages, trim)):
                original = image.copy()
                w, h = original.size
                edge = h - cut if vertical else w - cut
                box = ((0, 0, w, cut) if vertical else (0, 0, cut, h)) if i else (
                    (0, edge, w, h) if vertical else (edge, 0, w, h))
                original.paste("black" if details.get("black_edge") else "white", box)
                restored = spread.restore_part(saved, details, i)
                self.assertEqual((restored.size, restored.tobytes()), (original.size, original.tobytes()))
        return details

    def test_wider_narrower_one_sided_and_zero_cuts(self):
        for vertical in (False, True):
            pages = page("red", True, 6, vertical=vertical), page("navy", False, 4, vertical=vertical)
            base = self.base(pages, vertical)
            self.assertEqual(spread.preview_join(self.path, base)[2], [6, 4])
            for final, gap, offset in (([25, 13], 0, 0), ([30, 30], 7, -9), ([2, 0], 0, 4), ([0, 0], 3, 0)):
                with self.subTest(vertical=vertical, final=final):
                    details = self.check_saved(self.tuned(base, [6, 4], final, gap=gap, offset=offset), pages)
                    self.assertFalse({"seam", "black_edge"} & details.keys())
                    with patch.object(spread, "choose_alignment", return_value=(offset, 0)), \
                            patch.object(spread, "choose_joint", return_value=None), \
                            patch.object(spread, "choose_spacing", return_value=(final, gap)):
                        shown, size, trim = spread.preview_join(self.path, dict(base, trim=final))
                    self.assertEqual(trim, final)
                    self.assertTrue(shown.info["given_trim"])
                    # 指定裁量的预览与写回采用同一裁法。
                    shown = shown.info.get("spaced", shown)
                    with read_page(self.root / "out.cbz", "1.png") as saved:
                        self.assertEqual((shown.size, shown.tobytes()), (saved.size, saved.tobytes()))

    def test_unmarked_or_excessive_cut_is_still_refused(self):
        base = self.base((page("red", True, 6), page("navy", False, 4)))
        out = self.root / "out.cbz"
        with self.assertRaisesRegex(ValueError, "裁量"):
            spread.render_join(self.path, out, dict(base, trim=[7, 4]))
        for final in ([31, 4], [6, 31]):
            with self.subTest(final=final):
                with self.assertRaisesRegex(ValueError, "超出范围"):
                    spread.render_join(self.path, out, self.tuned(base, [6, 4], final))
                with self.assertRaisesRegex(ValueError, "超出范围"):
                    spread.preview_join(self.path, dict(base, trim=final))

    def test_manual_cut_never_uses_sloping_bands(self):
        pages = complementary()
        base = self.base(pages)
        for final in ([10, 16], [11, 16]):
            with self.subTest(final=final):
                self.assertNotIn("seam", self.check_saved(self.tuned(base, [10, 12], final, offset=3), pages))
        self.assertNotIn("seam", spread.preview_join(self.path, dict(base, trim=[10, 16]))[0].info)

    def test_sloping_paper_left_by_manual_cut_can_still_be_trimmed(self):
        # 第一页已手动裁到画面，再去白边时只从第二页裁，剩下的斜边仍按段贴合。
        for vertical in (False, True):
            pages = complementary()
            if vertical:
                pages = [p.transpose(Image.Transpose.TRANSPOSE) for p in pages]
            base = self.base(pages, vertical)
            trim, bands, _ = spread._join_edges(pages, vertical)
            automatic, _ = spread._assemble(pages, vertical, trim, bands)
            self.assertEqual((trim, bands), ([10, 16], [[200, 400, 2], [400, 600, 4]]))
            for final in ([10, 12], [10, 0], [10, 15]):
                with self.subTest(vertical=vertical, final=final):
                    details = self.check_saved(self.tuned(base, trim, final), pages)
                    joined, again = self.root / "out.cbz", self.root / "again.cbz"
                    updated = spread.render_trim(joined, again, details, 0, trim)
                    self.assertEqual((updated["trim"], updated["tuning"]), (trim, details["tuning"]))
                    with read_page(again, "1.png", max_side=spread.MAX_PIXELS) as saved:
                        self.assertEqual(spread.restore_part(saved, updated, 0).tobytes(), pages[0].tobytes())
                        if final[1] > 12:
                            # 手动已裁到第二页的画面，剩下的斜边比原来窄。
                            self.assertEqual(updated["seam"], [[200, 600, 1]])
                            continue
                        self.assertEqual(updated["seam"], bands)
                        self.assertEqual((saved.size, saved.tobytes()), (automatic.size, automatic.tobytes()))
                        self.assertEqual(spread.restore_part(saved, updated, 1).tobytes(), pages[1].tobytes())

    def test_black_borders_are_restored_in_black(self):
        pages = black_sample(True, 8), black_sample(False, 11)
        base = self.base(pages)
        self.assertEqual(spread._join_edges(pages, False), ([8, 11], [], True))
        # 按指定裁量直裁，不再用负间距表示。
        self.assertTrue(spread.preview_join(self.path, dict(base, trim=[12, 9]))[0].info["base_trim"])
        self.assertTrue(self.check_saved(self.tuned(base, [8, 11], [12, 9]), pages)["black_edge"])

    def test_tuning_is_strictly_checked(self):
        base = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp="stamp")
        good = self.tuned(base, [6, 4], [9, 0], gap=2)
        spread.validate(good)
        spread.validate(dict(self.tuned(base, [6, 4], [0, 0]), trim=[0, 0]))
        tuning = good["tuning"]
        item = tuning["trim"]
        for bad in (None, {}, dict(item, extra=1), dict(item, manual=False), dict(item, manual=1),
                    dict(item, auto=[9, 0]), dict(item, auto=(6, 4)), dict(item, auto=[6]), dict(item, auto=[6, -1]),
                    dict(item, auto=[6, 4.0]), dict(item, final=[9, 1]), dict(item, final=[True, 0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spread.validate(dict(good, tuning=dict(tuning, trim=bad)))
        with self.assertRaises(ValueError):
            spread.validate(dict(good, tuning=dict(tuning, other=1)))
        with self.assertRaises(ValueError):
            spread.validate({k: v for k, v in good.items() if k != "trim"})
        # 手动裁边时间距不再表示裁量。
        plain = self.tuned(base, [6, 4], [9, 0])
        for spacing in (dict(auto=-3, final=0, manual=True), dict(auto=-3, final=-3, manual=False)):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                spread.validate(dict(plain, tuning=dict(plain["tuning"], spacing=spacing)))

    def test_queue_history_samples_restore_and_later_trim(self):
        # 第一组手动少裁，之后还能继续去白边。第二组手动归零。
        pages = page("red", True, 6), page("navy", False, 4), page("green", True, 6), page("purple", False, 4)
        version = self.book(*pages)
        workspace = Workspace(self.root / "state")
        base = dict(angles=[0, 0], vertical=False, stamp=version)
        specs = [self.tuned(dict(base, names=["1.png", "2.png"]), [6, 4], [2, 1]),
                 self.tuned(dict(base, names=["3.png", "4.png"]), [6, 4], [0, 0], offset=5)]

        def drain(db):
            worker = jobs.RepairWorker(workspace, self.root, self.root, lambda: None)
            worker._first = None
            worker._drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))

        with workspace.use() as db:
            db.finish(self.path, version, digest(self.path), "checked", Report(pages=4))
            bad = dict(specs[0], tuning=dict(specs[0]["tuning"], trim=dict(auto=[6, 4], final=[3, 1], manual=True)))
            with self.assertRaises(ValueError):
                jobs.enqueue_neighbor_join(db, self.path, "1.png", bad)
            for spec in specs:
                jobs.enqueue_neighbor_join(db, self.path, spec["names"][0], spec)
            drain(db)
            rows = {r["name"]: r for r in history.records(db, "joined")}
            targets = {s["details"]["retained"]: s["targets"] for s in history.manual_tuning_samples(db)}
            self.assertEqual(targets, {"1.png": {"trim": [2, 1]}, "3.png": {"trim": [0, 0]}})
            # 没裁到画面的两页能逐像素还原。
            for row, spec in zip((rows["1.png"], rows["3.png"]), specs):
                details = json.loads(row["join_info"])
                self.assertEqual({k: details[k] for k in spec}, spec)
                for restored, name in zip(history.join_comparison(row), spec["names"]):
                    original = pages[int(name[0]) - 1]
                    self.assertEqual((restored.size, restored.tobytes()), (original.size, original.tobytes()))
            row = rows["1.png"]
            self.assertEqual(spread.preview_trim(row)[2], [6, 4])
            jobs.enqueue_trim(db, row["id"], dict(trim=[6, 4], stamp=stamp(self.path)))
            drain(db)
            row, = (r for r in history.records(db, "joined") if r["name"] == "1.png")
            details = json.loads(row["join_info"])
            # 追加去白边不改当时的手调记录，样本仍按手调数值。
            self.assertEqual((details["trim"], details["tuning"]), ([6, 4], specs[0]["tuning"]))
            targets = {s["details"]["retained"]: s["targets"] for s in history.manual_tuning_samples(db)}
            self.assertEqual(targets["1.png"], {"trim": [2, 1]})
            for restored, original in zip(history.join_comparison(row), pages[:2]):
                self.assertEqual(restored.tobytes(), original.tobytes())
            with self.assertRaises(ValueError):
                spread.check_details(dict(details, trim=[1, 1]), "1.png")
