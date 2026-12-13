"""竖排气泡的几何检查、复读和拒判条件。"""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.bubble import bubble_direction


def bubble(chars=2, slope=0., *, dot=True, offset=0, blank=False):
    w, h = 68+4*(chars-1), 48*(chars+1)+22
    page = Image.new("RGB", (w+32, h+32), "white")
    draw = ImageDraw.Draw(page)

    def center(y):
        return round(page.width/2 + slope*(y-page.height/2))

    if not blank:
        for i in range(chars):
            top = 28+48*i
            x = center(top+20)
            draw.rectangle((x-18, top, x+18, top+40), outline="black", width=5)
            draw.line((x, top, x, top+40), fill="black", width=4)
    y = 28+48*chars
    for j in range(32):
        x = center(y+j)
        draw.line((x-3, y+j, x+3, y+j), fill="black")
    if dot:
        x = center(y+40)+offset
        draw.ellipse((x-3, y+37, x+3, y+44), fill="black")
    return page


def bounds(page):
    return (16, 16, page.width-16, page.height-16)


def paired(slope=.15, fault=None):
    """网点背景中的一列四字对白，末尾两枚等高、与字列同向的叹号。"""
    page = Image.new("RGB", (170, 300), "white")
    draw = ImageDraw.Draw(page)
    for x in range(18, 36, 3):
        for y in range(17, 280, 5):
            draw.point((x, y), fill="black")
    if fault != "blank":
        for n in range(4):
            y = 30+48*n
            x = round(85+(y+20-150)*slope)
            draw.rectangle((x-18, y, x+18, y+40), outline="black", width=5)
            draw.line((x, y, x, y+40), fill="black", width=4)
    for shift in (-10, 10):
        y = 222-round(slope*shift)
        tilt = slope
        if shift > 0:
            if fault == "height":
                y += 10
            if fault == "diverge":
                tilt = slope-.12
        x = 85+(y-150)*slope+shift
        for j in range(32):
            center = round(x+j*tilt)
            draw.line((center-3, y+j, center+3, y+j), fill="black")
        if shift < 0 or fault != "missing":
            center = round(x+40*tilt)
            draw.ellipse((center-3, y+37, center+3, y+44), fill="black")
    return page


def read(text="小心！", score=.94, other=.3):
    return (text, score), ("i", other)


class BubbleTests(TestCase):
    def setUp(self):
        self.reader = Mock()
        self.reader._glyphs.return_value = [np.tile([.28, .35, .11, .26], (4, 1))]*2
        self.reader._read.return_value = read()

    def check(self, page):
        return bubble_direction(self.reader, page, [bounds(page), bounds(page)])

    def test_different_lengths_and_slants_in_four_directions(self):
        for text, slope in (("咦", 0), ("小心", -.10), ("快跑跑跑", .16)):
            for angle in range(0, 360, 90):
                with self.subTest(text=text, angle=angle):
                    self.reader._read.side_effect = [read(text+"!"), read(text+"！", .92)]
                    page = bubble(len(text), slope).rotate(angle, expand=True)
                    self.assertEqual(self.check(page), dict(kind="bubble", lines=1, angle=angle,
                                                           chars=len(text), score=.92, glyph=.28))

    def test_missing_or_displaced_dot_and_empty_text(self):
        for page in (bubble(dot=False), bubble(offset=8), bubble(blank=True)):
            self.assertIsNone(self.check(page))
        self.reader._glyphs.assert_not_called()

    def test_ocr_must_repeat_and_outscore_reverse(self):
        for second in (read("危險！"), read("小心"), read("!!"), read("ii!"),
                       read(score=.78), read(other=.89), (("小心！", .99), ("！心", .2))):
            self.reader._read.side_effect = [read(), second]
            self.assertIsNone(self.check(bubble()))
        self.reader._glyphs.assert_not_called()

    def test_conflicting_glyphs_rejected(self):
        self.reader._glyphs.return_value = [np.tile([.08, .05, .82, .05], (4, 1))]*2
        self.assertIsNone(self.check(bubble()))

    def test_repeated_words_with_two_slanted_marks_in_all_directions(self):
        for slope in (.15, -.15):
            for angle in range(0, 360, 90):
                with self.subTest(slope=slope, angle=angle):
                    page = paired(slope).rotate(angle, expand=True)
                    self.reader._read.side_effect = [read("呀呀呀呀！！"), read("呀呀呀呀!!", .97)]
                    self.assertEqual(self.check(page), dict(kind="bubble", angle=angle, lines=1,
                                                           chars=4, score=.94, glyph=.28))
                    first, second = self.reader._glyphs.call_args.args[0]
                    self.assertNotEqual(first.width, second.width)
                    self.assertEqual(first.height, second.height)

    def test_pair_requires_aligned_stems_both_dots_and_text(self):
        self.reader._read.return_value = read("呀呀呀呀!!")
        for fault in ("height", "diverge", "missing", "blank"):
            with self.subTest(fault=fault):
                self.assertIsNone(self.check(paired(fault=fault)))
        self.reader._glyphs.assert_not_called()

    def test_deskewed_ocr_keeps_original_tilt(self):
        self.reader._read.return_value = read("呀呀呀呀!!")
        for slope in (.22, -.22):
            result = self.check(paired(slope))
            self.assertAlmostEqual(result["skew"], np.degrees(np.arctan(abs(slope))), delta=.5)

    def test_pair_requires_same_repeat_count_and_clear_reverse_margin(self):
        for second in (read("呀呀呀!!"), read("呀呀呀呀!"), read("呀呀呀呀!!", .88),
                       read("呀呀呀呀!!", other=.83), (("呀呀呀呀!!", .99), ("！！", .2))):
            self.reader._read.side_effect = [read("呀呀呀呀!!"), second]
            self.assertIsNone(self.check(paired()))
        self.reader._glyphs.assert_not_called()

    def test_multiple_bubbles_must_agree(self):
        first = bubble()
        w, h = first.size
        page = Image.new("RGB", (2*w, h), "white")
        page.paste(first)
        page.paste(first, (w, 0))
        boxes = [bounds(first), (w+16, 16, 2*w-16, h-16)]
        self.assertEqual(bubble_direction(self.reader, page, boxes)["lines"], 2)
        page.paste(first.rotate(180), (w, 0))
        self.assertIsNone(bubble_direction(self.reader, page, boxes))
