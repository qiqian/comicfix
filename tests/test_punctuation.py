"""叹号方向只在其他证据缺失时使用。模拟检测框和 OCR，实际检查像素结构。"""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.lettering import Line, TextReader


def sample(chars=1, *, horizontal=False, fault=None):
    w, h = (chars*50+25, 50) if horizontal else (50, chars*50+50)
    page = Image.new("RGB", (w+50, h+50), "white")
    draw = ImageDraw.Draw(page)
    for i in range(chars):
        x, y = (25+i*50, 25) if horizontal else (25, 25+i*50)
        draw.rectangle((x, y, x+43, y+43), width=5, outline="black")
        draw.line((x, y+20, x+43, y+20), width=4, fill="black")
    x, y = (25+50*chars, 25) if horizontal else (43, 25+50*chars)
    draw.rectangle((x, y, x+6, y+29), fill="black")
    if fault == "offset":
        x += 10
    if fault != "missing":
        draw.ellipse((x, y+35, x+6, y+42), fill="black")
    if fault == "joined":
        draw.line((x+3, y+28, x+3, y+36), fill="black")
    return page


def box(page):
    return (20, 20, page.width-20, page.height-20)


def readings(text, score=.89, back="i", other=.43):
    return (text, score), (back, other)


VOTES = np.tile([.73, .10, .09, .08], (4, 1))


class PunctuationTests(TestCase):
    def setUp(self):
        self.page = sample()
        self.reader = TextReader.__new__(TextReader)
        self.reader._read = Mock(return_value=readings("啊！"))
        self.reader._glyphs = Mock(return_value=[VOTES, VOTES])

        def locate(page, *, glyph_boxes, **kwargs):
            # 侧转时检测框常常略短，未入选长文字行。
            glyph_boxes.append(box(page))
            return []

        self.reader.locate = locate

    def test_one_or_two_chars_in_four_directions(self):
        for chars, text in ((1, "啊"), (2, "小心")):
            for horizontal in (False, True):
                for angle in range(0, 360, 90):
                    with self.subTest(chars=chars, horizontal=horizontal, angle=angle):
                        page = sample(chars, horizontal=horizontal).rotate(angle, expand=True)
                        self.reader._read.side_effect = [readings(text+"！"), readings(text+"!", .84)]
                        evidence = self.reader(page)
                        self.assertEqual(evidence, dict(kind="punctuation", angle=angle, lines=1,
                                                       chars=chars, score=.84, glyph=.73))
                        crops, = self.reader._glyphs.call_args.args
                        self.assertNotEqual(crops[0].size, crops[1].size)

    def test_stem_and_separate_dot_both_required_before_ocr(self):
        for fault in ("missing", "offset", "joined"):
            page = sample(fault=fault)
            self.assertIsNone(self.reader._punctuation(page, [box(page)]), fault)
        self.reader._read.assert_not_called()

    def test_repeated_text_and_reverse_margin_required(self):
        for repeat in (readings("啊"), readings("哦！"), readings("啊？"), readings("啊！", .71),
                       readings("啊！", other=.81), readings("啊！", back="！哦")):
            self.reader._read.side_effect = [readings("啊！"), repeat]
            self.assertIsNone(self.reader._punctuation(self.page, [box(self.page)]), repeat)
        self.reader._glyphs.assert_not_called()

    def test_short_dialogue_fallback_rejects_single_glyph_and_conflicting_reads(self):
        for text in ("鬼", "!!", "哈哈", "123", "？"):
            self.reader._read.return_value = readings(text, .99)
            self.assertIsNone(self.reader(self.page), text)
        self.reader._read.side_effect = [readings("咦?", .97), readings("喂?", .99)]
        self.assertIsNone(self.reader._snippet(self.page, [(.91, 0, box(self.page))]))
        self.reader._read.side_effect = [readings("咦?", .97), readings("咦？", .93)]
        self.assertEqual(self.reader._snippet(self.page, [(.91, 0, box(self.page))])["kind"], "snippet")
        self.assertIsNone(self.reader._snippet(self.page, [(.91, 0, box(self.page)), (.91, 90, box(self.page))]))

    def test_chapter_end_must_be_at_edge_with_repeated_reading(self):
        page = Image.new("RGB", (600, 900), "white")
        self.reader._read.return_value = readings("前章Ⅱ 完", .96)
        self.assertIsNone(self.reader._chapter_end(page, (20, 450, 200, 500)))
        self.reader._read.assert_not_called()
        for region, angle in (((20, 810, 200, 860), 0), ((20, 40, 200, 90), 180),
                              ((530, 100, 580, 280), 90), ((20, 100, 70, 280), 270)):
            result = self.reader._chapter_end(page, region)
            self.assertEqual((result["kind"], result["angle"]), ("ending", angle))
        self.reader._read.side_effect = [readings("前章完", .96), readings("後章完", .94)]
        self.assertIsNone(self.reader._chapter_end(page, (20, 810, 200, 860)))

    def test_two_complete_sets_of_glyph_votes_required(self):
        for votes in (np.tile([.46, .21, .17, .16], (4, 1)), np.roll(VOTES, 1, axis=1)):
            self.reader._glyphs.return_value = [VOTES, votes]
            self.assertIsNone(self.reader(self.page))

    def test_other_evidence_has_priority_and_conflict_is_preserved(self):
        self.reader.lines = Mock(return_value=[Line(90, 4, .95, .5, .86)])
        self.assertEqual(self.reader(self.page)["kind"], "conflict")
        self.reader._read.reset_mock()
        self.reader.lines.return_value = []
        prior = dict(kind="folio", angle=0)
        self.reader._band_folio = Mock(return_value=prior)
        self.assertIs(self.reader(self.page), prior)
        self.reader._read.assert_not_called()

    def test_opposing_marks_are_ambiguous(self):
        page = Image.new("RGB", (200, 150), "white")
        page.paste(self.page)
        page.paste(self.page.rotate(180), (100, 0))
        self.assertIsNone(self.reader._punctuation(page, [box(self.page), (120, 20, 180, 130)]))
        self.reader._read.assert_not_called()
