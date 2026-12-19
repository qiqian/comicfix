"""只创建透明测试窗口，图片在内存中合成，不启动应用或加载书库。"""

from concurrent.futures import Future
import json
from pathlib import Path
import sys
import tkinter as tk
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import desktop
from comicfix import neighbors, theme
from PIL import Image


def ready(value):
    future = Future()
    future.set_result(value)
    return future


class PopupGeometryTests(TestCase):
    @skipUnless(sys.platform == "win32", "Windows 显示器接口")
    def test_use_parent_monitor_workarea_and_keep_full_handle(self):
        user = Mock()
        handle = 0x123456781 if sys.maxsize > 2**32 else 1234
        user.MonitorFromWindow.return_value = handle

        def get_info(monitor, data):
            self.assertEqual(monitor.value, handle)
            info = data._obj
            info.monitor.left, info.monitor.top = -1920, -1080
            info.work.left, info.work.top = -1856, -1040
            return True

        user.GetMonitorInfoW.side_effect = get_info
        parent = Mock()
        parent.wm_frame.return_value = hex(handle)
        with patch.object(desktop.ctypes.windll, "user32", user):
            self.assertEqual(desktop._popup_workarea(parent), (-1856, -1040, 0, 0))
        hwnd, nearest = user.MonitorFromWindow.call_args.args
        self.assertEqual((hwnd.value, nearest), (handle, 2))

    def test_negative_screen_position_uses_absolute_coordinates(self):
        win = Mock()
        win.winfo_fpixels.return_value = 192
        parent = win.master
        parent.winfo_x.return_value, parent.winfo_y.return_value = -80, -60
        parent.winfo_rootx.return_value, parent.winfo_rooty.return_value = -64, 10
        parent.winfo_width.return_value, parent.winfo_height.return_value = 960, 670
        with patch.object(desktop, "_popup_workarea", return_value=(-800, -540, -40, -20)):
            desktop._fit_popup(win, opening=True)
        # 扣除两侧各 16 的间距和边框，标题栏 70，外框不会压到工作区外。
        win.minsize.assert_called_once_with(696, 402)
        win.geometry.assert_called_once_with("696x402+-784+-524")

    def test_switch_preserves_fitting_window_and_maximized_state(self):
        win = Mock()
        win.winfo_fpixels.return_value = 144
        win.winfo_x.return_value, win.winfo_y.return_value = 2120, 50
        win.winfo_rootx.return_value, win.winfo_rooty.return_value = 2132, 102
        win.winfo_width.return_value, win.winfo_height.return_value = 900, 480
        win.state.return_value = "normal"
        with patch.object(desktop, "_popup_workarea", return_value=(1952, 8, 3200, 650)):
            desktop._fit_popup(win)
            win.state.return_value = "zoomed"
            desktop._fit_popup(win)
        win.geometry.assert_called_once_with("900x480+2120+50")


class PopupControlTests(TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.addCleanup(self.root.destroy)
        self.root.attributes("-alpha", 0)
        self.root.tk.call("tk", "scaling", 192 / 72)
        theme.apply(self.root, 2)
        self.root.geometry("320x240+620+410")
        self.root.update()
        self.area = (32, 16, 672, 456)
        self.enterContext(patch.object(desktop, "_popup_workarea", return_value=self.area))
        self.image = Image.new("RGB", (90, 140))
        self.submit = Mock()

    def show_invisible(self, popup):
        self.addCleanup(popup.close)
        self.win = popup.win
        self.win.attributes("-alpha", 0)
        self.win.update()

    def check_visible(self, *buttons):
        self.win.update()
        left, top, right, bottom = self.area
        x, y = self.win.winfo_rootx(), self.win.winfo_rooty()
        border = x - self.win.winfo_x()
        self.assertGreaterEqual(self.win.winfo_x(), left)
        self.assertGreaterEqual(self.win.winfo_y(), top)
        self.assertLessEqual(x + self.win.winfo_width() + border, right)
        self.assertLessEqual(y + self.win.winfo_height() + border, bottom)
        for button in buttons:
            with self.subTest(button=str(button)):
                self.assertTrue(button.winfo_ismapped())
                self.assertGreaterEqual(button.winfo_width(), button.winfo_reqwidth())
                self.assertGreaterEqual(button.winfo_height(), button.winfo_reqheight())
                bx, by = button.winfo_rootx() - x, button.winfo_rooty() - y
                self.assertGreaterEqual(min(bx, by), 0)
                self.assertLessEqual(bx + button.winfo_width(), self.win.winfo_width())
                self.assertLessEqual(by + button.winfo_height(), self.win.winfo_height())

    def test_neighbors_both_axes_and_discard_under_large_scaling(self):
        names = ("上一页" * 40 + ".png", "2.png", "3.png")
        pages = neighbors.NeighborPages((self.image, self.image), names, (self.image.size,) * 3)
        def detect(spec):
            preview, size = neighbors.spread_preview([self.image] * 2, [self.image.size] * 2, spec["vertical"])
            return ready((preview, size, [0, 0]))

        popup = desktop.NeighborWindow(self.root, Path("test.cbz"), "2.png", self.image,
                                       0, "stamp", ready(pages), self.submit, detect)
        self.show_invisible(popup)
        self.check_visible(*popup.join_buttons.values(), *popup.rotate_buttons)
        self.assertGreater(popup.canvases[1].winfo_height(), 1)
        for button in (popup.join_buttons[0, False], popup.axis_buttons[True]):
            self.win.geometry("+590+385")
            self.win.update()
            button.invoke()
            self.check_visible(*popup.axis_buttons.values(), popup.swap_button, popup.trim_auto,
                               popup.spacing_minus, popup.spacing_entry, popup.spacing_plus,
                               popup.discard_button, popup.confirm_button, popup.rotate_spread_button, popup.trim_toggle,
                               *popup.trim_names, *(c for side in popup.trim_controls for c in side))
            self.assertGreaterEqual(popup.trim_status.winfo_width(), .7 * popup.trim_status.winfo_reqwidth())
            discard, confirm = popup.discard_button, popup.confirm_button
            self.assertEqual(confirm.winfo_x(), discard.winfo_x() + discard.winfo_width() + 4)
            self.assertGreater(popup.rotate_spread_button.winfo_x(), confirm.winfo_x() + confirm.winfo_width())
            self.assertGreater(popup.join_canvas.winfo_height(), 1)
        self.assertTrue(popup.spec["vertical"])
        self.root.after(180, self.root.quit)
        self.root.mainloop()
        self.assertTrue(popup.confirm_button.instate(["!disabled"]))
        popup.discard_button.invoke()
        self.check_visible(*popup.join_buttons.values())
        self.assertIsNone(popup.spec)
        self.submit.assert_not_called()

    def test_trim_status_and_comparison_cannot_hide_accept_or_discard(self):
        row = dict(path="test.cbz", name="2.png", current_stamp="stamp",
                   join_info=json.dumps(dict(output_size=self.image.size, vertical=False)))
        popup = desktop.TrimWindow(self.root, row, self.image,
                                   ready((self.image, self.image.size, (0, 1))), self.submit)
        self.show_invisible(popup)
        popup.status.configure(text="超长状态信息" * 80)
        for preview in (True, False, True):
            self.check_visible(popup.confirm_button, popup.discard_button, popup.compare_button)
            self.assertEqual(popup.confirm_button.instate(["!disabled"]), preview)
            self.assertGreater(popup.canvas.winfo_height(), 1)
            self.win.geometry("+620+405")
            self.win.update()
            popup.compare_button.invoke()
        popup.discard_button.invoke()
        self.submit.assert_not_called()


def tearDownModule():
    # 在主线程回收 Tk 回调的循环引用，避免之后的并发复核测试在线程池中释放 Tcl。
    import gc
    gc.collect()
