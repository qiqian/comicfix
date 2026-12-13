"""高清接缝补漏。只用程序绘制的图形，不依赖用户漫画或操作记录。"""

from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from comicfix import pairmodel, seamscan


def canvas(seed=45, strokes=70):
    """一整幅横跨两页的弯折线稿。"""
    page = Image.new("L", (1400, 1000), 255)
    rng, draw = Random(seed), ImageDraw.Draw(page)
    for _ in range(strokes):
        y = rng.randint(40, 960)
        draw.line((rng.randint(0, 500), y, rng.randint(900, 1400), y + rng.randint(-160, 160)),
                  fill=rng.randint(0, 70), width=rng.randint(2, 12))
    return page


def halves(seed=45):
    page = canvas(seed)
    return page.crop((700, 0, 1400, 1000)), page.crop((0, 0, 700, 1000))


def with_bleed(right, left, width=5, gap=5):
    """右页最外侧夹着左页的延续，隔一条白缝才是右页自己的画面。"""
    page = canvas(99).crop((500, 0, 1200, 1000))
    page.paste(255, (0, 0, width + gap, 1000))
    page.paste(right.crop((0, 0, width, 1000)), (0, 0))
    return page, left


def full_bleed(seed):
    page = Image.new("L", (700, 1000), 255)
    rng, draw = Random(seed), ImageDraw.Draw(page)
    for _ in range(110):
        y = rng.randint(0, 1000)
        draw.line((-20, y, 720, y + rng.randint(-300, 300)), fill=rng.randint(0, 90), width=rng.randint(2, 9))
    return page


def gutters(page, rows=(0, 320, 650, 976)):
    for y in rows:
        page.paste(255, (0, y, page.width, y + 25))
    return page


def confirm(right, left):
    return seamscan.confirm(seamscan.edges(right)[0], seamscan.edges(left)[1])


class SeamScanTests(TestCase):
    def test_continuous_drawing_and_unrelated_pages(self):
        right, left = halves()
        self.assertIn("放大后", confirm(right, left))
        # 越过白边、上下错开几个像素也能对上。
        shifted = Image.new("L", (712, 1000), 255)
        shifted.paste(right, (12, 6))
        self.assertIn("放大后", confirm(shifted, left))
        self.assertIsNone(confirm(halves(7)[0], left))
        self.assertIsNone(confirm(left, right))

    def test_aligned_panel_gutters_are_not_evidence(self):
        # 这几对画面满版但互不相干，只看轮廓会放行，不去掉共同的间隔就会误报。
        for seed in (14, 24, 46):
            right, left = (gutters(full_bleed(s)) for s in (seed, seed+1))
            sides = seamscan.edges(right)[0], seamscan.edges(left)[1]
            outline = seamscan._outline(*map(seamscan._profiles, sides))
            with self.subTest(seed=seed):
                self.assertGreater(outline @ seamscan._OUTLINE + seamscan._OUTLINE_BIAS, 0)
                with patch.object(seamscan, "_gutters", return_value=np.zeros(seamscan.ROWS, bool)):
                    self.assertIsNotNone(confirm(right, left))
                self.assertIsNone(confirm(right, left))

    def test_matching_strip_of_neighbor_is_a_spread(self):
        right, left = halves()
        page, left = with_bleed(right, left)
        side = seamscan.edges(page)[0]
        self.assertIsNotNone(side.bleed)
        self.assertIn("夹带", confirm(page, left))
        mirrored = [p.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for p in (left, page)]
        self.assertIn("夹带", confirm(*mirrored))
        # 同样的窄条换成别页的画面就接不上。
        self.assertIsNone(confirm(page, halves(7)[1]))

    def test_plain_strip_is_not_a_pattern_even_with_shared_gutters(self):
        for tone, rows in ((0, ()), (120, ()), (0, (180, 360, 540, 720)), (120, (150, 330, 500, 680, 850))):
            page = canvas(99).crop((500, 0, 1200, 1000))
            page.paste(255, (0, 0, 10, 1000))
            page.paste(tone, (0, 0, 5, 1000))
            left = Image.new("L", (700, 1000), tone // 2)
            with self.subTest(tone=tone, rows=rows):
                page, left = gutters(page, rows), gutters(left, rows)
                sides = seamscan.edges(page)[0], seamscan.edges(left)[1]
                self.assertIsNotNone(sides[0].bleed)
                self.assertFalse(seamscan._bleed_match(*sides))

    def test_blank_small_and_landscape_pages(self):
        blank = Image.new("L", (700, 1000), 255)
        self.assertIsNone(confirm(blank, blank))
        for size in ((200, 900), (1400, 1000), (400, 599), (800, 5000)):
            self.assertIsNone(seamscan.edges(Image.new("L", size, 255)))

    def test_recheck_follows_reading_direction_and_page_height(self):
        right, left = (pairmodel.features(p) for p in halves())
        for first, second, rtl in ((right, left, True), (left, right, False)):
            match = pairmodel.recheck(first, second, rtl)
            self.assertEqual((match["angles"], match["vertical"], match["reverse"]), ([0, 0], False, rtl))
            self.assertLess(match["score"], .31)
            self.assertIsNone(pairmodel.recheck(first, second, not rtl))
        short = pairmodel.features(halves()[1].resize((700, 900)))
        self.assertIsNone(pairmodel.recheck(right, short, True))
        self.assertIsNone(pairmodel.recheck(right, right, True))
        self.assertIsNone(pairmodel.recheck(right, None, True))
