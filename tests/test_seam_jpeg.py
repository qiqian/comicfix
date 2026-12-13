"""只压缩内存中的合成色块，验证接缝白纸和 JPEG 色晕的边界。"""

from io import BytesIO
from unittest import TestCase

import numpy as np
from PIL import Image, ImageDraw

from comicfix import spread


def printed_page(first, width=6, *, faded=False):
    # 混合黑白及彩色笔画，改变 JPEG 块相对纸边的位置。
    bars = np.random.default_rng(42).integers(0, 225, (320, 3), dtype=np.uint8).repeat(3, axis=0)
    bars[:720] = bars[:720, :1]
    if faded:
        bars[:576] = 195
    pixels = np.broadcast_to(bars[:, None, :], (960, 188, 3)).copy()
    pixels[:, :width] = 255
    if faded:
        # 扫描边缘混入相邻画面的颜色，最后一列仍属于白边。
        pixels[:, width-1] = np.rint(.82*255 + .18*bars)
    with Image.fromarray(pixels[:, ::-1] if first else pixels) as page, BytesIO() as data:
        page.save(data, "JPEG", quality=80)
        return spread.prepare_image(data.getvalue())


class JpegPaperTests(TestCase):
    def test_color_bleed_and_faded_last_column_on_both_axes(self):
        for left, right in ((6, 6), (3, 11), (17, 6)):
            pages = [printed_page(True, left), printed_page(False, right, faded=right == 6)]
            for angle in (0, 90, 180, 270):
                with self.subTest(widths=(left, right), angle=angle):
                    images = [p.rotate(-angle, expand=True) for p in pages]
                    expected = [left, right]
                    if angle >= 180:
                        images.reverse()
                        expected.reverse()
                    self.assertEqual(spread._join_edges(images, bool(angle % 180)), (expected, [], False))

    def test_separate_strokes_on_paper_are_not_jpeg_noise(self):
        for x, color in ((0, "black"), (2, (254, 248, 225)), (5, (220, 220, 220))):
            with self.subTest(x=x, color=color):
                page = printed_page(False)
                ImageDraw.Draw(page).line((x, 50, x, 81), fill=color)
                self.assertLessEqual(spread._detect([printed_page(True), page], False)[1], x)

    def test_gradient_before_dark_artwork_is_not_paper(self):
        page = printed_page(False)
        for x in range(6):
            page.paste((255 - 6*x,)*3, (x, 0, x+1, page.height))
        self.assertEqual(spread._detect([printed_page(True), page], False), [6, 0])
