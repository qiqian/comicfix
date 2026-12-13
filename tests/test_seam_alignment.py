"""从已知位置裁出两页，验证轮廓、背景线和沿缝错位的联合判断。"""

from unittest import TestCase

import numpy as np
from PIL import Image

from comicfix import seam_fit


def scene(gap, shift, slopes, *, masked=0, outline=None):
    """上方是横向笔画，下方可加一片带弧形外轮廓的前景。"""
    y, x = np.ogrid[:1400, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119-x
        pos = depth+gap+1 if i else -depth
        ink = np.zeros((1400, 120))
        for row, slope in zip([108, 166, 225, 292, 370, 446, 510, 607], slopes):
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

    def test_one_stroke_cannot_establish_displacement(self):
        self.check(scene(0, 26, [0]), 0, 0)
