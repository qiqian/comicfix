"""从同一幅长轮廓图中挖掉已知宽度，验证调距看画线而非底色。"""

from unittest import TestCase

import numpy as np
from PIL import Image

from comicfix.seam_fit import choose_spacing


def contours(gap, *, contrast=180, tint=False, count=3):
    width, height = 180, 1024
    y, x = np.ogrid[:height, :2*width+gap]
    ink = np.zeros((height, 2*width+gap))
    # 在整幅图上画三条相距很远、各约三像素宽的抗锯齿斜线。
    for center, slope in [(210, .45), (520, -.78), (810, .65)][:count]:
        distance = np.abs(y - center - slope * (x - width - gap/2))
        ink = np.maximum(ink, np.clip(2 - distance, 0, 1))
    rgb = np.full((*ink.shape, 3), 238.)
    if tint:
        # 两页纸色不同，并有缓慢明暗变化。画线方向及其相对纸色的反差保持连续。
        rgb[:, :width] = [228, 208, 193]
        rgb[:, width:] = [146, 181, 211]
        rgb += 20 * np.sin(y / 100)[..., None]
    with Image.fromarray(np.rint(rgb - contrast * ink[..., None]).astype("uint8")) as spread:
        return spread.crop((0, 0, width, height)), spread.crop((width+gap, 0, spread.width, height))


class ContourSpacingTests(TestCase):
    def check_gap(self, pages, expected):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                images = [p.transpose(Image.Transpose.TRANSPOSE) for p in pages] if vertical else pages
                cuts, gap = choose_spacing(images, vertical, [0, 0], max_gap=96)
                self.assertEqual(cuts, [0, 0])
                self.assertAlmostEqual(gap, expected, delta=2 if expected else 0)

    def test_sparse_diagonal_outlines(self):
        self.check_gap(contours(14), 14)

    def test_long_faint_outlines(self):
        self.check_gap(contours(16, contrast=35), 16)

    def test_paper_color_change_does_not_move_the_contours(self):
        for gap in (0, 15):
            with self.subTest(missing=gap):
                self.check_gap(contours(gap, tint=True, contrast=115), gap)

    def test_two_edges_of_one_stroke_do_not_justify_a_gap(self):
        self.check_gap(contours(16, count=1), 0)
