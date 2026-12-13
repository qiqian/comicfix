from contextlib import closing
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from comicfix import pages, pairmodel, pairscan
from comicfix.ledger import Ledger
from comicfix.vision import Decision
from PIL import Image, ImageDraw


def spread():
    """只用程序绘制的弯折线稿，不依赖任何用户图片或操作记录。"""
    canvas = Image.new("L", (600, 450), 255)
    rng = Random(45)
    draw = ImageDraw.Draw(canvas)
    for _ in range(42):
        y = rng.randint(40, 410)
        draw.line((rng.randint(0, 200), y, rng.randint(400, 600), y + rng.randint(-80, 80)),
                  fill=rng.randint(0, 70), width=rng.randint(1, 12))
    return canvas.crop((300, 0, 600, 450)), canvas.crop((0, 0, 300, 450))


def narrow_panel(rows=(20, 29, 34, 47, 56, 61), *, other=None, shift=0, margin=0):
    # 画格只伸入右页 6 列，再往里是大片空白和另一格的竖框。
    right = Image.new("L", (256, 256), 255)
    left = right.copy()
    draw = ImageDraw.Draw(right)
    draw.rectangle((28, 3, 248, 235), outline=0, width=2)
    draw.ellipse((65, 70, 200, 175), fill=64)
    for y in rows:
        draw.line((margin, y, margin+5, y), fill=0)
    draw = ImageDraw.Draw(left)
    draw.rectangle((8, 10, 204, 246), outline=0, width=2)
    draw.rectangle((20, 65, 100, 180), fill=80)
    for y in rows if other is None else other:
        draw.line((205, y+shift, 255, y+shift), fill=0)
    return right, left


def faint_panel(rows=(150, 154, 157, 162, 166, 171, 178, 181, 185), *, margin=0, flat=False):
    # 左侧笔触在接缝处多一行，单看最外两列不足以认出跨页。
    right = Image.new("L", (256, 256), 255)
    left = right.copy()
    for page, fill in ((right, 65), (left, 125)):
        draw = ImageDraw.Draw(page)
        draw.ellipse((35, 40, 205, 132), fill=fill)
        for i, y in enumerate(rows):
            dy = 0 if flat and page is right else i % 2 * 3 - 1
            draw.line((margin, y, margin+10, y+dy), fill=155)
            if page is left:
                draw.line((margin, y+1, margin+1, y+1), fill=155)
    return right, left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def compare(first, second, **options):
    return pairmodel.match(pairmodel.features(first), pairmodel.features(second), **options)


class PairModelTests(unittest.TestCase):
    @patch.object(pairmodel, "_BIAS", -30)  # 单独验证局部笔迹，避免整页分数掩盖结果。
    def test_faint_strokes_need_matching_texture_at_the_physical_edge(self):
        result = compare(*faint_panel())
        self.assertGreater(result["score"], pairscan.STRONG_SEAM)
        self.assertEqual((result["reverse"], result["vertical"], result["angles"]), (True, False, [0, 0]))
        for options in (dict(flat=True),  # 右侧端点不变，但近处没有纹理起伏
                        dict(margin=2),  # 两边均隔着白边
                        dict(rows=()),  # 空白
                        dict(rows=(150, 151, 152, 153, 154, 180, 181, 182, 183))):  # 仅有上下框
            with self.subTest(options=options):
                self.assertIsNone(compare(*faint_panel(**options)))

    def test_narrow_panel_at_physical_edge_survives_margin_detection(self):
        right, left = narrow_panel(shift=1, margin=2)
        for first, second, rtl in ((right, left, True), (left, right, False)):
            result = compare(first, second, rtl=rtl)
            self.assertGreater(result["score"], pairscan.STRONG_SEAM)
            self.assertEqual((result["reverse"], result["vertical"]), (rtl, False))
        vertical = compare(*(p.transpose(Image.Transpose.TRANSPOSE) for p in (right, left)))
        self.assertTrue(vertical["vertical"])
        self.assertTrue(vertical["reverse"])

    def test_narrow_panel_needs_separate_irregular_strokes_inside_frame(self):
        for options in (dict(rows=(20, 21, 22, 59, 60, 61)),  # 仅有上下框
                        dict(rows=(24, 29, 34, 39, 44, 49)),  # 周期排线
                        dict(rows=(20, 22, 24, 26, 28, 52)),  # 一簇密集的点
                        dict(other=(20, 25, 38, 43, 52, 61)),  # 框内笔迹错开
                        dict(margin=9)):  # 离真实页边太远
            with self.subTest(options=options):
                self.assertIsNone(compare(*narrow_panel(**options)))

    def test_horizontal_order_and_vote(self):
        a, b = spread()
        self.assertEqual(a.size, (300, 450))
        for first, second, reverse in ((a, b, True), (b, a, False)):
            for rtl in (reverse, None):
                result = compare(first, second, rtl=rtl)
                self.assertFalse(result["vertical"])
                self.assertEqual(result["reverse"], reverse)
                self.assertGreater(result["score"], .8)
                self.assertEqual(result["angles"], [0, 0])
        self.assertEqual(a.size, (300, 450))
        self.assertLess(pairmodel.features(a).image.nbytes, 100 * 1024)

    def test_vertical_both_orders(self):
        a, b = (p.transpose(Image.Transpose.TRANSPOSE) for p in spread())
        for first, second, reverse in ((a, b, True), (b, a, False)):
            result = compare(first, second, rtl=not reverse)
            self.assertTrue(result["vertical"])
            self.assertEqual(result["reverse"], reverse)

    def test_shape_filter_uses_rotated_canvas_before_scoring(self):
        a, b = (pairmodel.features(p.resize(size)) for p, size in
                zip(spread(), ((736, 1200), (728, 1200))))
        # 原向纵拼为 736 × 2400。一起侧转后横拼同样不合理，纵拼则可行。
        for hint in ((0, 0), (90, 90), (270, 270), (180, 180)):
            options = {(angles, vertical) for angles, vertical, _, _ in
                       pairmodel._hypotheses(a, b, hint, None)}
            supported = hint[0] in (90, 270)
            self.assertIn((hint, supported), options)
            self.assertNotIn((hint, not supported), options)
            self.assertNotIn(((0, 0), True), options)
        # 即使两竖页的上下边确有连续线条，也不能生成过高的合图。
        x, y = (p.transpose(Image.Transpose.TRANSPOSE).resize((368, 600)) for p in spread())
        self.assertIsNone(compare(x, y))

    def test_full_spreads_and_real_halves_in_fresh_scan_and_backfill(self):
        with TemporaryDirectory() as tmp, closing(Ledger(Path(tmp) / "test.db")) as db:
            path = Path(tmp) / "book.cbz"
            # 两组相同的横向线稿，长宽比一致。只有前一组与整书竖页同高、宽约两倍。
            with ZipFile(path, "w") as z:
                for i in range(16):
                    with BytesIO() as out:
                        if i < 12:
                            page = Image.new("L", (390, 600), 255)
                        else:
                            size = (780, 600) if i < 14 else (390, 300)
                            page = spread()[i % 2].transpose(Image.Transpose.TRANSPOSE).resize(size)
                        page.save(out, "PNG")
                        z.writestr(f"{i}.png", out.getvalue())
            for fresh in (True, False):
                cache, report = {}, None
                if fresh:
                    report = pages.analyze(path, lambda im: Decision(0, 0, .99),
                                           capture=lambda n, im: pairscan.capture(cache, n, im))
                with self.subTest(fresh=fresh), patch.object(pairscan, "typical_size", wraps=pages.typical_size) as ref:
                    result = pairscan.scan(db, path, path, "test", report, cache, lambda msg: None, lambda: None)
                    self.assertEqual(ref.call_count, 0 if fresh else 1)
                    self.assertEqual([(p["first"], p["second"], p["vertical"]) for p in result.matches],
                                     [("14.png", "15.png", True)])

    def test_rotation_hint_in_page_order(self):
        a, b = spread()
        b = b.transpose(Image.Transpose.ROTATE_90)
        result = compare(a, b, angles=(0, 90))
        self.assertEqual(result["angles"], [0, 90])
        self.assertTrue(result["reverse"])
        self.assertFalse(result["vertical"])
        self.assertIsNotNone(compare(a, b))
        with self.assertRaises(ValueError):
            compare(a, b, angles=(0, 37))

    def test_fixed_pages_never_rotate_even_with_old_hints_and_mixed_shapes(self):
        a, b = spread()
        r = compare(a, b, angles=(90, 90), fixed=(True, True))
        self.assertEqual(r["angles"], [0, 0])
        self.assertFalse(r["vertical"])
        b = b.transpose(Image.Transpose.ROTATE_90)
        r = compare(a, b, angles=(90, 90), fixed=(True, False))
        self.assertEqual(r["angles"], [0, 90])
        locked = compare(a, b, angles=(90, 90), fixed=(True, True))
        if locked is not None:
            self.assertEqual(locked["angles"], [0, 0])

    def test_both_sideways_pages_keep_orientation_hint(self):
        a, b = spread()
        for first, second, rtl in ((a, b, True), (b, a, False)):
            for angle in (90, 270):
                result = compare(first, second, angles=(angle, angle), rtl=rtl)
                self.assertEqual(result["angles"], [angle, angle])
                self.assertTrue(result["vertical"])
                self.assertEqual(result["reverse"], rtl if angle == 90 else not rtl)

    def test_missing_seam_and_shift(self):
        a, b = spread()
        a, b = a.crop((9, 0, 300, 450)), b.crop((0, 12, 289, 450))
        self.assertFalse(compare(a, b)["vertical"])

    def test_half_panel_and_white_margin(self):
        a, b = spread()
        for p in a, b:
            ImageDraw.Draw(p).rectangle((0, 193, 300, 450), fill=255)
        self.assertFalse(compare(a, b)["vertical"])
        a, b = spread()
        ImageDraw.Draw(a).rectangle((0, 0, 14, 450), fill=255)
        ImageDraw.Draw(b).rectangle((286, 0, 300, 450), fill=255)
        self.assertFalse(compare(a, b)["vertical"])

    def test_frame_blank_and_duplicate(self):
        a, b = spread()
        self.assertIsNone(compare(a, a.copy()))
        for color in (0, 255):
            self.assertIsNone(compare(a, Image.new("L", a.size, color)))
        for p in a, b:
            d = ImageDraw.Draw(p)
            d.rectangle((0, 0, 299, 449), outline=255, width=19)
            d.rectangle((20, 20, 280, 430), outline=0, width=4)
        self.assertIsNone(compare(a, b))

    def test_noise_does_not_pair(self):
        rng = Random(77)
        pages = [pairmodel.features(Image.frombytes("L", (610, 850), rng.randbytes(610 * 850)))
                 for _ in range(4)]
        for first, second in zip(pages, pages[1:]):
            self.assertIsNone(pairmodel.match(first, second, rtl=None))


if __name__ == "__main__":
    unittest.main()
