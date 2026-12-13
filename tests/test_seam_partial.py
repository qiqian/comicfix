"""模拟半页跨缝、扫描白边遮盖笔尖，以及两侧印刷网点不同的情况。"""

from unittest import TestCase

import numpy as np
from PIL import Image

from comicfix import seam_fit, spread


def fragments(gap, *, slanted=False, screentone=False):
    """接缝首列的横坐标分别是 0 和 gap+1。额外的白色遮盖不改变画线位置。"""
    width, height = 200, 1024
    y, x = np.ogrid[:height, :width]
    pages = []
    for i in range(2):
        depth = x if i else width - 1 - x
        pos = depth + gap + 1 if i else -depth
        ink = np.zeros((height, width))
        # 上半页四处稀疏的抗锯齿轮廓，接缝附近下半页没有延续的线条。
        for row, slope in [(95, -.55), (188, .78), (308, -.42), (416, .63)]:
            coverage = np.clip(1.7 - np.abs(y - row - slope * pos), 0, 1)
            ink = np.maximum(ink, coverage)
        gray = 245 - 204 * ink
        if screentone:
            pitch = (5, 7)[i]
            dots = ((x + i) % pitch == 0) & (y % pitch == 0) & (y >= 580)
            gray[dots] = 110
            gray += np.random.default_rng(28 + i).normal(0, 3, ink.shape)
        if slanted:
            # 白边互补，沿缝从五像素逐渐过渡到十像素，不能当成额外页宽。
            rim = 5 + np.minimum(y // 90, 5)
            gray[depth < (15 - rim if i else rim)] = 255
        pages.append(Image.fromarray(np.rint(gray).clip(0, 255).astype("uint8")).convert("RGB"))
    return pages


class PartialSpacingTests(TestCase):
    def check_net_gap(self, pages, expected):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle, expected=expected):
                images = [p.rotate(-angle, expand=True) for p in pages]
                if angle >= 180:
                    images.reverse()
                vertical = bool(angle % 180)
                trim, bands, black = spread._join_edges(images, vertical)
                cuts, gap = seam_fit.choose_spacing(images, vertical, trim, bands, black=black,
                                                   max_gap=spread.MAX_GAP)
                self.assertEqual(cuts, trim)
                self.assertEqual(gap, min(45, expected + sum(trim)))

    def test_sparse_strokes_under_sloping_paper(self):
        self.check_net_gap(fragments(16, slanted=True), 16)

    def test_hatching_does_not_overrule_sparse_outlines(self):
        # 四条分散的细线决定形状，十条更粗的速度线暗示了错误间距。
        y, x = np.ogrid[:1024, :200]
        for gap, hatch_gap in ((0, 18), (24, 0), (24, 18)):
            pages = fragments(gap)
            for i, page in enumerate(pages):
                pos = x + hatch_gap + 1 if i else x - 199
                mask = ((y - .5 * pos) % 15 < 6) & (y >= 615) & (y < 765)
                page.paste(0, mask=Image.fromarray(mask))
            self.check_net_gap(pages, gap)

    def test_printed_dots_do_not_outvote_the_other_half(self):
        self.check_net_gap(fragments(18, screentone=True), 18)
        self.check_net_gap(fragments(14, slanted=True, screentone=True), 14)

    def test_already_aligned_behind_the_paper(self):
        self.check_net_gap(fragments(0, slanted=True, screentone=True), 0)

    def test_large_missing_section_is_measured_before_capping(self):
        self.check_net_gap(fragments(65, slanted=True, screentone=True), 65)

    def test_independent_hatching_does_not_reopen_a_trimmed_seam(self):
        y, x = np.ogrid[:1024, :55]
        for seed in (0, 2, 12):
            rng = np.random.default_rng(seed)
            pages = []
            for depth in (54-x, x):
                ink = np.zeros((1024, 55))
                for row, slope in zip(rng.uniform(30, 1000, 30), rng.uniform(-1.2, 1.2, 30)):
                    line = np.clip(3 - abs(y-row-depth*slope), 0, 1)
                    ink = np.maximum(ink, (depth > 6)*line)
                pages.append(Image.fromarray(np.rint(245-210*ink).astype("uint8")).convert("RGB"))
            trim, bands, _ = spread._join_edges(pages, False)
            self.assertEqual(trim, [7, 7])
            self.assertEqual(seam_fit.choose_spacing(pages, False, trim, bands, max_gap=96), (trim, 0))

    def test_no_common_contour(self):
        pages = fragments(14, slanted=True, screentone=True)
        pages[1] = pages[1].transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        for vertical in (False, True):
            images = [p.transpose(Image.Transpose.TRANSPOSE) for p in pages] if vertical else pages
            trim, bands, _ = spread._join_edges(images, vertical)
            self.assertEqual(seam_fit.choose_spacing(images, vertical, trim, bands, max_gap=96), (trim, 0))
        self.check_net_gap([Image.new("RGB", (200, 1024), "white")] * 2, 0)
