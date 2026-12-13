"""白底叹号的方向和拒绝条件。"""

from unittest import TestCase

from PIL import Image, ImageDraw, ImageFont

from comicfix.marks import exclamation_marks


def sample(*, background="white", dot=True, offset=0, straight=False):
    page = Image.new("RGB", (180, 180), background)
    draw = ImageDraw.Draw(page)
    inset = 0 if straight else 3
    draw.polygon([(84, 48), (95, 48), (95-inset, 99), (84+inset, 99)], fill="black")
    if dot:
        draw.ellipse((84+offset, 108, 95+offset, 120), fill="black")
    return page


def pair(*, left=False, hook=True, dot=True, shift=0, straight=False):
    page = sample(straight=straight)
    # 叹号外侧压入一条画线。没有另一枚有效标点时必须拒绝。
    x = 99 if left else 80
    ImageDraw.Draw(page).line((x, 74, x, 124), fill="black", width=2)
    mark = Image.new("L", (32, 74), "white")
    draw = ImageDraw.Draw(mark)
    if hook:
        draw.ellipse((0, 0, 31, 29), fill="black")
        draw.ellipse((6, 5, 24, 24), fill="white")
        draw.rectangle((0, 17, 20, 29), fill="white")
        draw.line([(27, 18), (23, 26), (16, 34), (16, 51)], fill="black", width=5)
    else:
        draw.rectangle((0, 0, 31, 5), fill="black")
        draw.rectangle((14, 6, 18, 51), fill="black")
    if dot:
        draw.ellipse((10, 60, 21, 72), fill="black")
    page.paste(mark, (44 if left else 104, 48+shift))
    return page


class MarksTests(TestCase):
    def test_four_directions_and_source_unchanged(self):
        for angle in range(0, 360, 90):
            page = sample().rotate(angle, expand=True)
            before = page.tobytes()
            self.assertEqual(exclamation_marks(page), dict(kind="marks", angle=angle, lines=1, chars=0))
            self.assertEqual(page.tobytes(), before)

    def test_reject_unreliable_shapes(self):
        nearby = sample()
        ImageDraw.Draw(nearby).line((81, 52, 81, 120), fill="black", width=2)
        for page in (sample(dot=False), sample(offset=5), sample(background="#bcbcbc"), nearby):
            self.assertIsNone(exclamation_marks(page))

    def test_lowercase_i_is_not_an_inverted_mark(self):
        printed = Image.new("RGB", (220, 220), "white")
        ImageDraw.Draw(printed).text((110, 110), "i", fill="black",
                                    font=ImageFont.load_default(size=100), anchor="mm")
        for letter in (sample(straight=True), printed):
            for angle in range(0, 360, 90):
                self.assertIsNone(exclamation_marks(letter.rotate(angle, expand=True)))

    def test_multiple_marks_must_agree(self):
        page = Image.new("RGB", (360, 180), "white")
        page.paste(sample(), (0, 0))
        page.paste(sample(), (180, 0))
        self.assertEqual(exclamation_marks(page), dict(kind="marks", angle=0, lines=2, chars=0))
        for angle in (90, 180, 270):
            page.paste(sample().rotate(angle), (180, 0))
            self.assertIsNone(exclamation_marks(page))

    def test_nearby_ink_needs_a_complete_question_mark(self):
        for left in (False, True):
            for angle in (0, 90, 180, 270):
                with self.subTest(left=left, angle=angle):
                    result = exclamation_marks(pair(left=left).rotate(angle))
                    self.assertEqual(result, dict(kind="marks", angle=angle, lines=1, chars=0))

    def test_incomplete_or_misaligned_pairs_are_not_evidence(self):
        for options in (dict(hook=False), dict(dot=False), dict(shift=7), dict(straight=True)):
            for angle in (0, 90, 180, 270):
                with self.subTest(options=options, angle=angle):
                    self.assertIsNone(exclamation_marks(pair(**options).rotate(angle)))

    def test_pair_cannot_override_conflicting_mark(self):
        page = Image.new("RGB", (360, 180), "white")
        page.paste(pair(), (0, 0))
        page.paste(sample().rotate(180), (180, 0))
        self.assertIsNone(exclamation_marks(page))
