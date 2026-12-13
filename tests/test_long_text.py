"""长正文的定位框只来自临时图。模拟正反 OCR，实际检查取样、重排和投票。"""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from comicfix.lettering import Line, TextReader
from comicfix.long_text import long_columns


class LongTextTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (380, 480), "white")
        self.boxes = [(x, 40, x+20, 440) for x in (30, 140, 250, 300)]
        draw = ImageDraw.Draw(self.page)
        for x, y, _, b in self.boxes:
            for t in range(y+2, b, 16):
                draw.rectangle((x+4, t, x+15, t+11), outline="black", width=2)
        self.reader = TextReader.__new__(TextReader)
        self.votes = np.tile([.91, .03, .03, .03], (4, 1))
        self.reader._glyphs = Mock(return_value=[self.votes])
        self.reader._read = Mock()
        self.words = [("一二三四五六七", .99), ("错", .25)]

    def test_oversized_lines_recovered_in_four_directions(self):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                page, boxes = self.page, self.boxes[:3]
                if angle % 180:
                    page = page.transpose(Image.Transpose.TRANSPOSE)
                    boxes = [(y, x, b, r) for x, y, r, b in boxes]

                def locate(_, *, glyph_boxes, headings):
                    glyph_boxes.extend(boxes)
                    return []  # 普通行筛选器已跳过所有超长字框。

                self.reader.locate = locate
                forward = self.words if angle < 180 else self.words[::-1]
                self.reader._read.side_effect = [forward, forward, self.words]*3
                self.reader._band_folio = Mock(return_value=None)
                result = self.reader(page)
                self.assertEqual((result["kind"], result["angle"]), ("long_columns", angle))
                self.assertEqual((result["lines"], result["chars"]), (3, 21))
                self.assertLessEqual(result["skew"], 1)

    def test_short_duplicate_or_unsegmented_boxes_do_not_invoke_ocr(self):
        boxes = self.boxes[:2]
        for group in (boxes*3, boxes+[(35, 35, 54, 430)],
                      [(x, y, r, y+100) for x, y, r, _ in self.boxes]):
            self.assertIsNone(long_columns(self.reader, self.page, group))
        self.assertIsNone(long_columns(self.reader, Image.new("RGB", self.page.size), self.boxes))
        self.reader._read.assert_not_called()

    def test_horizontal_writing_cannot_pass_on_ocr_order_alone(self):
        page = self.page.transpose(Image.Transpose.TRANSPOSE)
        boxes = [(y, x, b, r) for x, y, r, b in self.boxes]
        self.reader._read.return_value = self.words
        self.reader._glyphs.return_value = [np.roll(self.votes, 1, axis=1)]
        self.assertIsNone(long_columns(self.reader, page, boxes))
        self.reader._glyphs.assert_called()
        self.reader._glyphs.return_value = [self.votes]
        self.reader._read.side_effect = [self.words, self.words, [("错误复读", .99), ("", 0.)]]*4
        self.assertIsNone(long_columns(self.reader, page, boxes))

    def test_skew_and_conflicting_evidence_prevent_consensus(self):
        vote = dict(angle=90, chars=7, skew=.3, score=.98, glyph=.89)
        with patch("comicfix.long_text._read_column") as read:
            for skew in (None, 15):
                read.return_value = dict(vote, skew=skew)
                self.assertIsNone(long_columns(self.reader, self.page, self.boxes))
            read.side_effect = [vote]*3 + [dict(vote, angle=270)]
            self.assertEqual(long_columns(self.reader, self.page, self.boxes)["kind"], "conflict")

            def locate(_, *, glyph_boxes, headings):
                glyph_boxes.extend(self.boxes)
                return []

            self.reader.locate = locate
            self.reader.lines = Mock(return_value=[Line(0, 5, .99, .4, .92)])
            read.side_effect = [vote]*4
            self.assertEqual(self.reader(self.page)["kind"], "conflict")
