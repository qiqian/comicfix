"""从已知位置裁出两页，验证轮廓、背景线和沿缝错位的联合判断。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from comicfix import seam_fit, seam_joint


def scene(gap, shift, slopes, *, masked=0, outline=None, rows=(108, 166, 225, 292, 370, 446, 510, 607)):
    """上方是横向笔画，下方可加一片带弧形外轮廓的前景。"""
    y, x = np.ogrid[:1400, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119-x
        pos = depth+gap+1 if i else -depth
        ink = np.zeros((1400, 120))
        for row, slope in zip(rows, slopes):
            ink = np.maximum(ink, np.clip(2.1-abs(y+i*shift-row-pos*slope), 0, 1))
        if outline is not None:
            # 左右切线斜率分别为 1/2 和 2，角平分线为 45°，高差就是所需间距。
            edge = 775 + (outline-shift+2*(x+.5) if i else .5*(x-119.5))
            ink = np.maximum(ink, np.clip(y-edge+.5, 0, 1))
        pixels = np.rint(235-200*ink*(depth >= masked)).astype("uint8")
        pages.append(Image.fromarray(pixels).convert("RGB"))
    return pages


class AlignmentTests(TestCase):
    def check(self, pages, gap, offset):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle, gap=gap, offset=offset):
                images = [p.rotate(-angle, expand=True) for p in pages]
                if angle >= 180:
                    images.reverse()
                vertical = bool(angle % 180)
                shift, hint = seam_fit.choose_alignment(images, vertical, [0, 0])
                self.assertEqual(shift, -offset if vertical else offset)
                result = seam_fit.choose_spacing(images, vertical, [0, 0], max_gap=96,
                                                  offset=shift, fallback_gap=hint)
                self.assertEqual(result, ([0, 0], gap))

    def test_translation_and_missing_strip_are_distinct(self):
        self.check(scene(0, -31, [0]*7), 0, -31)
        self.check(scene(18, 15, [0]*5+[.45, -.72, .57]), 18, 15)

    def test_curved_foreground_wins_over_rows_of_background_lines(self):
        slopes = [.02, -.03, -.04, -.07, -.10, -.12, -.15, -.17]
        for distance in (0, 12, 62):
            self.check(scene(27, -2, slopes, outline=distance), min(45, distance), -2)

    def test_two_independent_strokes_survive_blank_tips(self):
        for distance in (0, 33, 61):
            self.check(scene(distance, 0, [-.36, .27], masked=6), min(45, distance), 0)

    def test_distributed_contours_agree_on_limit_but_not_exact_width(self):
        # 模拟装订处的变形。不同高度的画线外推宽度不同，近缝笔尖被遮住。
        y, x = np.ogrid[:1400, :120]
        for gaps, expected in (((55, 62, 66, 78, 86, 93), 45), ((0, 0, 0, 78, 86, 93), 0)):
            pages = []
            for i in range(2):
                depth = x if i else 119-x
                ink = np.zeros((1400, 120))
                for row, slope, gap in zip(np.linspace(150, 1250, 6), (.43, -.36, .54, -.51, .68, -.66), gaps):
                    pos = depth+gap+1 if i else -depth
                    ink = np.maximum(ink, np.clip(2.4-abs(y-row-pos*slope), 0, 1))
                pixels = np.rint(212+30*np.sin(y/111)-175*ink*(depth >= 6)).astype("uint8")
                pages.append(Image.fromarray(pixels).convert("RGB"))
            self.check(pages, expected, 0)

    def test_one_stroke_cannot_establish_displacement(self):
        self.check(scene(0, 26, [0]), 0, 0)

    def test_parallel_slanted_lines_do_not_hide_flush_shift(self):
        # 斜率相近的一组线也能用少移位、加宽缝来解释，但贴合时接得最好，位移仍应采用。
        slopes = list(np.linspace(-.15, -.21, 8))
        for offset in (20, -31):
            self.check(scene(0, offset, slopes), 0, offset)
        # 斜率完全相同时位移和间距无法分开，不移动。
        self.assertEqual(seam_fit.choose_alignment(scene(0, 20, [-.18]*8), False, [0, 0]), (0, 0))

    def test_repeating_rows_give_no_shift(self):
        for period, count in ((24, 12), (30, 10), (36, 16)):
            rows = range(500, 500 + period*count, period)
            self.check(scene(0, 10, [0]*count, rows=rows), 0, 0)

    def test_one_weak_scale_can_confirm_a_clear_shift(self):
        fit = seam_fit._Fit
        cases = [
            ((fit(21, 0, True, True, True), fit(21, 0, True, False, False), fit(21, 0, False, True, False)), 21),
            # 未通过的取样最高票不在贴合处，可能是加宽缝的另一种解释。
            ((fit(21, 0, True, True, True), fit(21, 0, True, False, False), fit(22, 0, False, False, False)), 0),
            ((fit(21, 0, True, True, True), fit(21, 0, False, True, False), fit(21, 0, False, True, False)), 0),
            ((fit(20, 0, False, True, True), fit(20, 0, False, True, True), fit(21, 0, False, True, False)), 20),
            # 证据较弱时不做几像素的移动。
            ((fit(3, 0, True, True, True), fit(3, 0, True, True, True), fit(3, 0, False, True, False)), 0),
        ]
        pages = scene(0, 0, [0]*8)
        for fits, expected in cases:
            with self.subTest(fits=fits), patch.object(seam_fit, "_shallow_fit", side_effect=fits):
                self.assertEqual(seam_fit.choose_alignment(pages, False, [0, 0]), (expected, 0))

    def test_joint_keeps_shift_found_by_alignment(self):
        # 对齐测出的位移交给调距和联合估计后，联合估计不应改回原位或另加缝。
        slopes = list(np.linspace(-.15, -.21, 8))
        for offset in (20, -31):
            pages = scene(0, offset, slopes)
            shift, hint = seam_fit.choose_alignment(pages, False, [0, 0])
            _, gap = seam_fit.choose_spacing(pages, False, [0, 0], max_gap=45, offset=shift, fallback_gap=hint)
            joint = seam_joint.choose_joint(pages, False, [0, 0], (shift, gap), 45)
            self.assertEqual(joint or (shift, gap), (offset, 0))
