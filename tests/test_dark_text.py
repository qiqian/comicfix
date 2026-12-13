from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.dark_text import dark_text


class DarkTextTests(TestCase):
    def setUp(self):
        self.reader = Mock()
        self.reader._read.return_value = [("TO BE CONTINUED … No.12", .94), ("?", .42)]
        votes = np.tile([.87, .03, .07, .03], (4, 1))
        self.reader._glyphs.return_value = [votes, votes]
        self.page = Image.new("RGB", (480, 720), "#222222")
        draw = ImageDraw.Draw(self.page)
        for x in range(140, 340, 12):
            draw.rectangle((x, 625, x+4, 642), fill="white")

    def test_bright_and_empty_pages_do_not_call_ocr(self):
        for color in ("white", "black"):
            self.assertIsNone(dark_text(self.reader, Image.new("RGB", (480, 720), color)))
        self.reader._read.assert_not_called()
        self.reader._glyphs.assert_not_called()

    def test_ending_and_heading_at_each_edge(self):
        for text, kind in (("TO BE CONTINUED IN No.10", "ending"), ("第１２話", "heading")):
            self.reader._read.return_value = [(text, .98), ("?", .41)]
            for rotation in range(0, 360, 90):
                page = self.page.rotate(rotation, expand=True)
                result = dark_text(self.reader, page)
                self.assertEqual((result["angle"], result["kind"]), (rotation, kind))
                self.assertEqual(set(result), {"angle", "kind", "score", "glyph", "lines", "chars"})
        self.reader.assert_not_called()

    def test_borderline_ending_needs_two_passes_and_consistent_glyphs(self):
        strong = [("TO BE CONTINUED. No.11", .93), ("?", .55)]
        weak = [("TO BE CONTINUED...No.11", .857), ("?", .48)]
        check = [("TO BE CONTINUED…No.11", .897), ("?", .51)]
        votes = self.reader._glyphs.return_value[0]
        self.reader._glyphs.return_value = [votes] * 3
        for pair in ((strong, weak), (weak, strong)):
            self.reader._read.side_effect = [*pair, check]
            found = dark_text(self.reader, self.page)
            self.assertEqual((found["kind"], found["score"]), ("ending", .897))
            self.assertEqual(len(self.reader._glyphs.call_args.args[0]), 3)
        for readings in ([weak, weak], [strong, weak, weak],
                         [strong, weak, [("第九回", .99), ("?", .42)]],
                         [strong, [("TO BE CONTINUED", .81), ("?", .22)]]):
            self.reader._read.side_effect = readings
            self.assertIsNone(dark_text(self.reader, self.page))
        self.reader._read.side_effect = [strong, weak, check]
        self.reader._glyphs.return_value = [votes, np.roll(votes, 2, axis=1), votes]
        self.assertIsNone(dark_text(self.reader, self.page))

    def test_long_line_requires_high_confidence_ending(self):
        page = Image.new("RGB", (480, 720))
        draw = ImageDraw.Draw(page)
        for x in range(72, 408, 12):
            draw.rectangle((x, 625, x+4, 642), fill="white")
        for text, score in (("COMING SOON", .99), ("第十二回", .98),
                            ("TO BE CONTINUED IN No.16", .92)):
            self.reader._read.return_value = [(text, score), ("?", .45)]
            self.assertIsNone(dark_text(self.reader, page))
        self.reader._read.return_value = [("TO BE CONTINUED IN No.16", .96), ("?", .45)]
        for rotation in range(0, 360, 90):
            found = dark_text(self.reader, page.rotate(rotation, expand=True))
            self.assertEqual((found["kind"], found["angle"]), ("ending", rotation))

    def test_numeric_footer_needs_two_matching_readings(self):
        page = Image.new("RGB", (480, 720))
        draw = ImageDraw.Draw(page)
        for x in (210, 258):
            draw.rectangle((x, 691, x+11, 692), fill="white")
        for x in (225, 237, 249):
            draw.rectangle((x, 686, x+4, 697), fill="white")
        first = [("123", .96), ("?", .51)]
        self.reader._read.return_value = first
        for rotation in range(0, 360, 90):
            result = dark_text(self.reader, page.rotate(rotation, expand=True))
            self.assertEqual((result["angle"], result["kind"]), (rotation, "folio"))
        self.reader._read.side_effect = [first, [("132", .97), ("?", .33)]]
        self.assertIsNone(dark_text(self.reader, page))

    @staticmethod
    def number_page(symmetric=False):
        page = Image.new("RGB", (960, 1440), "black")
        draw = ImageDraw.Draw(page)
        for x in (420, 518):
            draw.rectangle((x, 1390, x+21, 1391), fill="white")
        if symmetric:
            for x in (452, 476, 500):
                draw.rectangle((x, 1376, x+7, 1399), fill="white")
        else:
            draw.rectangle((457, 1376, 460, 1399), fill="white")
            draw.rectangle((472, 1376, 491, 1399), outline="white", width=4)
            draw.rectangle((472, 1386, 491, 1389), fill="white")
            draw.line([(512, 1378), (496, 1378), (496, 1387), (512, 1387),
                       (512, 1398), (496, 1398)], width=4, fill="white")
        return page

    @staticmethod
    def number_reads(value="185"):
        # 压窄后看起来像倒置的另一组数字，原字宽下倒读不一致。
        return [((value, .99), ("981", .68)), ((value, .99), ("981", .88)),
                ((value, .99), ("181", .69)), ((value, .98), ("181", .74))]

    def test_recheck_numeric_reverse_at_original_width_on_all_four_edges(self):
        page = self.number_page()
        for angle in range(0, 360, 90):
            with self.subTest(angle=angle):
                self.reader._read.reset_mock()
                self.reader._read.side_effect = self.number_reads()
                result = dark_text(self.reader, page.rotate(angle, expand=True))
                self.assertEqual((result["angle"], result["kind"], result["chars"]), (angle, "folio", 3))
                crops = [call.args[0] for call in self.reader._read.call_args_list]
                self.assertEqual(len({img.size for img in crops}), 4)
                self.assertGreater(crops[2].width, crops[0].width)
                self.assertEqual(self.reader._glyphs.call_args.args[0], crops[2:])

    def test_ambiguous_numbers_and_disagreeing_views_stay_undecided(self):
        reads = self.number_reads()
        page = self.number_page()
        for readings in (
            self.number_reads("169"), self.number_reads("1857"), self.number_reads("85"),
            [(("185", .99), ("185", .42))] * 4,
            [(("185", .99), ("981", .69))] * 4,
            [reads[0], (("185", .99), ("981", .95)), *reads[2:]],
            [*reads[:3], (("135", .99), ("181", .60))],
            [*reads[:3], (("185", .99), ("181", .91))],
            [*reads[:3], (("185", .91), ("?", .24))],
        ):
            with self.subTest(readings=readings):
                self.reader._read.side_effect = readings
                self.assertIsNone(dark_text(self.reader, page))
        self.reader._read.side_effect = reads
        self.assertIsNone(dark_text(self.reader, self.number_page(symmetric=True)))
        self.reader._glyphs.assert_not_called()
        self.reader._read.side_effect = reads
        self.reader._glyphs.return_value[1] = self.reader._glyphs.return_value[1].copy()
        self.reader._glyphs.return_value[1][3] = [.1, .1, .7, .1]
        self.assertIsNone(dark_text(self.reader, page))
        self.reader._glyphs.assert_called_once()

    def test_inconsistent_and_ambiguous_titles_do_not_decide(self):
        for pair in ([("第二十回", .98), ("第二十回", .45)],
                     [("TO BE CONTINUED", .93), ("?", .91)],
                     [("CONTINUED", .99), ("?", .22)]):
            self.reader._read.return_value = pair
            self.assertIsNone(dark_text(self.reader, self.page))
        self.reader._read.side_effect = [[("第八回", .99), ("?", .43)],
                                         [("第九回", .99), ("?", .43)]]
        self.assertIsNone(dark_text(self.reader, self.page))

    def test_opposite_edges_conflict(self):
        page = self.page.copy()
        page.paste(self.page.rotate(180).crop((0, 0, 480, 200)))
        self.assertIsNone(dark_text(self.reader, page))
