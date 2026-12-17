"""只用内存中的两张色块测试自动对齐和手动微调。"""

from concurrent.futures import Future
import json
import tkinter as tk
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

import desktop
from comicfix import neighbors, spread


def ready(value):
    future = Future()
    future.set_result(value)
    return future


class OffsetPreviewTests(TestCase):
    def test_cached_shift_matches_source_layout_in_both_directions(self):
        pages = [Image.new("RGB", (35, 38), "red"), Image.new("RGB", (41, 32), "blue")]
        for vertical in (False, True):
            lengths = tuple(p.size[1-int(vertical)] for p in pages)
            first = pages[0].size[int(vertical)] - 2
            for before, after in ((-9, 0), (0, 12), (10, -13), (-2, 3)):
                with self.subTest(vertical=vertical, before=before, after=after):
                    cached, _ = spread._assemble(pages, vertical, [2, 3], offset=before)
                    shown, size = neighbors.offset_preview(cached, cached.size, first, vertical,
                                                          lengths, before, after)
                    final, _ = spread._assemble(pages, vertical, [2, 3], offset=after)
                    self.assertEqual((size, shown.size), (final.size, final.size))
                    self.assertEqual(shown.tobytes(), final.tobytes())

    def test_history_shows_direction_and_distance(self):
        details = dict(names=["1.png", "2.png"], positions=[1, 2], angles=[0, 0], offset=-5,
                       retained="1.png", sizes=[[20, 30], [20, 30]], output_size=[40, 35], vertical=False)
        row = dict(join_info=json.dumps(details))
        for detail in (False, True):
            self.assertIn("右页上移 5 像素", desktop.join_summary(row, detail=detail))
        self.assertNotIn("自动建议", desktop.join_summary(row, detail=True))
        details["tuning"] = dict(model="seam-1", spacing=dict(auto=6, final=0, manual=True),
                                 offset=dict(auto=-5, final=-5, manual=False))
        summary = desktop.join_summary(dict(join_info=json.dumps(details)), detail=True)
        self.assertIn("间距    自动建议 6 像素 → 手调 0 像素", summary)
        self.assertIn("位移    自动建议 -5 像素", summary)
        self.assertEqual(summary.count("手调"), 1)


class OffsetControlsTests(TestCase):
    def setUp(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        root.withdraw()
        self.enterContext(patch.object(desktop, "_fit_popup"))
        self.enterContext(patch.object(desktop.PageComparison, "close", create=True))
        self.window = desktop.PageComparison(root)
        self.addCleanup(self.window.clear)
        self.window.arrange(True)
        self.images = [Image.new("RGB", (40, 60), color) for color in ("red", "blue")]
        pages = neighbors.NeighborPages((None, self.images[0]), (None, "1.png", "2.png"),
                                        (None, self.images[1].size, self.images[0].size))
        self.detect = Mock(side_effect=self.preview)
        self.submit = Mock()
        self.window.show(self.images[1], 0, "stamp", ready(pages), self.submit, self.detect)

    def preview(self, spec):
        if spec["vertical"]:
            pages, offset = self.images[::-1], 4
        else:
            pages, offset = self.images, -8
        base, _ = spread._assemble(pages, spec["vertical"], [2, 2], offset=offset)
        spaced, _ = spread._assemble(pages, spec["vertical"], [2, 2], offset=offset, gap=6)
        preview = base.reduce(2)
        original, _ = spread._assemble(pages, spec["vertical"], [0, 0], offset=offset)
        preview.info.update(offset=offset, base_trim=True, gap=6, gap_color="black", spaced=spaced.reduce(2),
                            untrimmed=original.reduce(2))
        return ready((preview, base.size, [2, 2]))

    def finish(self):
        window = self.window
        window.win.after_cancel(window.detection_poll)
        window.check_detection(window.detection)

    def test_keep_gap_and_reuse_original_thumbnail_until_reset(self):
        w = self.window
        w.preview(2, False)
        self.finish()
        self.assertEqual(w.offset_entry.get(), "-8")
        self.assertIn("右页上移 8 像素", w.trim_status["text"])
        auto = w.spread
        w.offset_plus.invoke()
        w.offset_plus.invoke()
        self.assertEqual(w.spec["offset"], -6)
        self.assertEqual(w.spread.size, (41, 33))
        self.assertIn("82 × 66", w.preview_title["text"])
        w.spacing_plus.invoke()
        self.assertEqual(w.spec["gap"], 7)
        w.offset_entry.delete(0, "end")
        w.offset_entry.insert(0, "0")
        self.assertNotIn("offset", w.spec)
        self.assertIn("83 × 60", w.preview_title["text"])
        w.offset_entry.delete(0, "end")
        w.offset_entry.insert(0, "66")
        self.assertTrue(w.spacing_valid)
        self.assertEqual(w.spec["offset"], 66)
        w.offset_entry.delete(0, "end")
        w.offset_entry.insert(0, str(spread.MAX_SHIFT + 1))
        self.assertFalse(w.spacing_valid)
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        w.trim_auto.invoke()
        self.assertIs(w.spread, auto)
        self.assertEqual((w.spec["offset"], w.spec["gap"]), (-8, 6))
        self.detect.assert_called_once()
        w.offset_minus.invoke()
        w.set_axis(True)
        self.finish()
        self.assertEqual(w.offset_entry.get(), "4")
        self.assertIn("下页右移 4 像素", w.trim_status["text"])
        w.offset_minus.invoke()
        self.assertIn("43 × 122", w.preview_title["text"])
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        w.win.after_cancel(w.redraw)
        w.draw()
        w.confirm()
        self.assertEqual(self.submit.call_args.args[1]["offset"], 3)
        tuning = self.submit.call_args.args[1]["tuning"]
        self.assertEqual(tuning["offset"], dict(auto=4, final=3, manual=True))
        self.assertEqual(tuning["spacing"], dict(auto=6, final=6, manual=False))

    def test_explicit_zero_survives_trim_and_reset_clears_manual_flags(self):
        w = self.window
        w.preview(2, False)
        self.finish()
        w.spacing_plus.invoke()
        w.edit_spacing("0")
        w.edit_offset("0")
        w.win.after_cancel(w.redraw)
        w.draw()
        self.submit.assert_not_called()
        w.confirm()
        spec = self.submit.call_args.args[1]
        spread.validate(spec)
        self.assertEqual(spec["trim"], [2, 2])
        self.assertNotIn("gap", spec)
        self.assertNotIn("offset", spec)
        self.assertEqual(spec["tuning"], dict(model=spread.SEAM_VERSION,
                         spacing=dict(auto=6, final=0, manual=True), offset=dict(auto=-8, final=0, manual=True)))
        w.trim_auto.invoke()
        w.win.after_cancel(w.redraw)
        w.draw()
        w.confirm()
        restored = self.submit.call_args.args[1]
        spread.validate(restored)
        self.assertEqual(restored["tuning"]["spacing"], dict(auto=6, final=6, manual=False))
        self.assertEqual(restored["tuning"]["offset"], dict(auto=-8, final=-8, manual=False))
        self.assertEqual(spec["tuning"]["offset"]["final"], 0)

    def test_trim_toggle_keeps_shift_and_spacing_without_reloading(self):
        w = self.window
        w.preview(2, False)
        self.finish()
        w.offset_plus.invoke()
        w.spacing_plus.invoke()
        before = w.spec.copy()
        w.trim_toggle.invoke()
        self.assertNotIn("trim", w.spec)
        self.assertIn("87 × 67", w.preview_title["text"])
        self.assertEqual((w.spec["offset"], w.spec["gap"]), (-7, 7))
        self.assertEqual(w.trim_toggle["text"], "开启裁边")
        self.assertTrue(w.confirm_button.instate(["disabled"]))
        w.trim_toggle.invoke()
        self.assertEqual(w.spec, before)
        self.detect.assert_called_once()
        w.trim_toggle.invoke()
        w.win.after_cancel(w.redraw)
        w.draw()
        w.confirm()
        spec = self.submit.call_args.args[1]
        spread.validate(spec)
        self.assertNotIn("trim", spec)
        self.assertEqual(spec["tuning"]["spacing"]["final"], 7)
        w.set_axis(True)
        self.finish()
        self.assertNotIn("trim", w.spec)
        self.assertIn("44 × 127", w.preview_title["text"])
        w.back()
        w.preview(2, False)
        self.finish()
        self.assertEqual(w.spec["trim"], [2, 2])

    def test_turning_off_negative_trim_records_zero_and_can_toggle_back(self):
        w = self.window
        base = Image.new("RGB", (76, 60), "white")
        base.info.update(prefer_trim=True, untrimmed=Image.new("RGB", (80, 60), "white"))
        self.detect.side_effect = None
        self.detect.return_value = ready((base, base.size, [2, 2]))
        w.preview(2, False)
        self.finish()
        self.assertEqual(w.spacing, -4)
        w.trim_toggle.invoke()
        self.assertEqual(w.spacing, 0)
        self.assertTrue(w.spacing_minus.instate(["disabled"]))
        w.win.after_cancel(w.redraw)
        w.draw()
        w.confirm()
        spec = self.submit.call_args.args[1]
        spread.validate(spec)
        self.assertNotIn("trim", spec)
        self.assertEqual(spec["tuning"]["spacing"], dict(auto=-4, final=0, manual=True))
        w.trim_toggle.invoke()
        self.assertEqual(w.spec["trim"], [2, 2])

    def test_abandon_discards_adjustments(self):
        w = self.window
        w.preview(2, False)
        self.finish()
        w.offset_minus.invoke()
        w.spacing_minus.invoke()
        w.back()
        self.submit.assert_not_called()
        self.assertIsNone(w.spacing_choice)
        self.assertIsNone(w.offset_choice)

    def test_sloping_seam_disables_offset_but_keeps_gap_adjustable(self):
        w = self.window
        preview = Image.new("RGB", (76, 60), "white")
        preview.info.update(base_trim=True, seam=[[0, 20, 1]])
        self.detect.side_effect = None
        self.detect.return_value = ready((preview, preview.size, [2, 2]))
        w.preview(2, False)
        self.finish()
        for control in (w.offset_entry, w.offset_minus, w.offset_plus):
            self.assertTrue(control.instate(["disabled"]))
        w.spacing_plus.invoke()
        self.assertEqual(w.spec["gap"], 1)
        self.assertNotIn("offset", w.spec)
