"""用透明离屏 Tk 窗口测量待处理右栏，不启动应用或打开漫画。"""

from concurrent.futures import Future
import tkinter as tk
from tkinter import ttk
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

import desktop
from comicfix import neighbors, theme


class InboxGeometryTests(TestCase):
    def open_pages(self, dpi, size):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root = root
        self.addCleanup(root.destroy)
        self.errors = []
        root.report_callback_exception = lambda kind, error, trace: self.errors.append(error)
        root.withdraw()
        root.attributes("-alpha", 0)
        root.tk.call("tk", "scaling", dpi / 72)
        theme.apply(root, dpi / 96)
        root.geometry(f"{size}+-5000+-5000")
        order_host = ttk.Frame(root)
        order_host.pack(side="bottom", fill="x")
        self.host = ttk.Frame(root)
        self.host.pack(fill="both", expand=True)
        image = Image.new("RGB", (90, 140), "white")
        current = image.transpose(Image.Transpose.ROTATE_270)
        self.review = review = Mock(root=root, busy=False, preview_delta=0, images=(image, current))
        review.app.closing = False
        review.current = dict(action="question", total=0, guess=90, name="2.png")
        review.initial_angle.return_value = review.display_angle.return_value = 90
        inline = desktop.InlinePages(review, self.host, order_host)
        self.addCleanup(inline.clear)
        expected = neighbors.NeighborPages((image, image), ("上" * 100 + ".png", "2.png", "3.png"),
                                            (image.size,) * 3)
        pages = Future()
        pages.set_result(expected)
        self.submit = Mock()
        def detect(spec):
            preview, size = neighbors.spread_preview([image, current], [image.size, current.size], spec["vertical"])
            result = Future()
            result.set_result((preview, size, [0, 0]))
            return result
        inline.show(current, 90, "stamp", pages, self.submit, detect)
        self.inline = inline
        root.deiconify()
        root.update()

    def check_controls(self, *controls):
        self.root.update()
        self.assertFalse(self.errors)
        for button in controls:
            with self.subTest(button=str(button)):
                self.assertTrue(button.winfo_ismapped())
                self.assertGreaterEqual(button.winfo_width(), button.winfo_reqwidth())
                self.assertGreaterEqual(button.winfo_height(), button.winfo_reqheight())
                # grid 的子控件即使超过父容器也可能报告正常尺寸，逐层检查裁切。
                parent = button.master
                while parent is not None:
                    x = button.winfo_rootx() - parent.winfo_rootx()
                    y = button.winfo_rooty() - parent.winfo_rooty()
                    self.assertGreaterEqual(min(x, y), 0)
                    self.assertLessEqual(x + button.winfo_width(), parent.winfo_width())
                    self.assertLessEqual(y + button.winfo_height(), parent.winfo_height())
                    parent = parent.master

    def check_pages(self):
        pages = self.inline
        self.check_controls(*pages.rotate_buttons, *pages.join_buttons.values(),
                            *pages.order_buttons.values(), pages.toggle_button, pages.accept)
        for canvas in pages.canvases:
            self.assertTrue(canvas.winfo_ismapped())
            self.assertGreater(canvas.winfo_height(), 1)
        self.assertGreater(pages.canvases[0].winfo_rootx(), pages.canvases[1].winfo_rootx())
        self.assertGreater(pages.canvases[1].winfo_rootx(), pages.canvases[2].winfo_rootx())

    def test_compact_three_columns(self):
        self.open_pages(96, "529x281")
        self.check_pages()

    def test_short_panel_at_one_and_a_half_scale(self):
        self.open_pages(144, "529x222")
        self.check_pages()

    def test_manual_check_actions_follow_the_visible_page(self):
        self.open_pages(144, "529x222")
        pages = self.inline
        row = self.review.current
        row.update(path="test.cbz", review_stage="manual", guess=0,
                   review_reason="检查拼接 · 可能横拼，左侧人物跨出分格")
        self.review.initial_angle.return_value = self.review.display_angle.return_value = 0
        pages.angles[1] = 0
        pages.update_controls()
        self.check_controls(pages.accept, *pages.join_buttons.values())
        self.assertFalse(pages.toggle_button.winfo_ismapped())
        self.assertEqual(pages.accept["text"], "不拼接·保留原向")
        self.assertEqual(desktop.review_evidence(row), "左侧人物跨出分格")
        self.assertEqual(pages.join_buttons[2, False]["text"], "预览横拼")
        pages.join_buttons[2, False].invoke()
        self.assertEqual(pages.spec["names"], ["3.png", "2.png"])
        self.submit.assert_not_called()
        pages.discard_button.invoke()
        pages.accept.invoke()
        self.review.modify.assert_called_once_with("accept")
        self.review.modify.reset_mock()
        self.review.display_angle.return_value = pages.angles[1] = 90
        pages.update_controls()
        self.check_controls(pages.accept, pages.toggle_button)
        self.assertEqual(pages.accept["text"], "不拼接·接受转向")
        self.assertEqual(pages.join_buttons[2, True]["text"], "预览纵拼")
        self.assertEqual(pages.join_buttons[2, False]["text"], "横向拼接")
        pages.accept.invoke()
        self.review.modify.assert_called_once_with("confirm", 90)
        row["review_reason"] = "上下两种方向均无文字可核对"
        self.review.display_angle.return_value = pages.angles[1] = 0
        pages.update_controls()
        self.assertEqual(pages.accept["text"], "保留原向")
        self.assertIn("待判断", pages.labels[1])
        row.update(review_stage="", review_reason="")
        pages.update_controls()
        self.check_pages()
        self.assertEqual(pages.accept["text"], "接受")

    def test_toggle_long_labels_at_same_width(self):
        self.open_pages(192, "779x404")
        self.check_pages()
        self.review.display_angle.return_value = 0
        self.review.preview_delta = 270
        for action, label in (("question", "建议朝向"), ("manual", "已写回朝向")):
            self.review.current.update(action=action, total=90 if action == "manual" else 0)
            self.inline.update_controls()
            self.assertEqual(self.inline.toggle_button["text"], label)
            self.check_pages()

    def test_preview_resize_change_axis_and_discard_at_high_dpi(self):
        self.open_pages(192, "779x404")
        pages = self.inline
        self.check_pages()
        with patch.object(desktop, "_fit_popup") as reposition:
            pages.join_buttons[0, False].invoke()
            for size, vertical in (("779x404", False), ("1100x660", True), ("640x360", False)):
                self.root.geometry(size)
                pages.axis_buttons[vertical].invoke()
                self.check_controls(*pages.axis_buttons.values(), pages.swap_button, pages.trim_auto,
                                    pages.spacing_minus, pages.spacing_entry, pages.spacing_plus,
                                    pages.discard_button, pages.confirm_button, pages.rotate_spread_button, pages.trim_toggle)
                discard, confirm = pages.discard_button, pages.confirm_button
                self.assertEqual(confirm.winfo_x(), discard.winfo_x() + discard.winfo_width() + 4)
                self.assertGreater(pages.rotate_spread_button.winfo_x(), confirm.winfo_x() + confirm.winfo_width())
                self.assertGreater(pages.join_canvas.winfo_height(), 1)
                self.assertEqual(pages.spec["vertical"], vertical)
            pages.discard_button.invoke()
            self.check_pages()
            self.submit.assert_not_called()
            reposition.assert_not_called()


def tearDownModule():
    # 在主线程回收 Tk 回调的循环引用，避免之后的并发复核测试在线程池中释放 Tcl。
    import gc
    gc.collect()
