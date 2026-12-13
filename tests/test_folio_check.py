"""用合成页检查截断横线、正反歧义及四个方向。"""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.folio_check import fallback_folio


class FolioCheckTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (1000, 1500), "white")
        self.box = (440, 1430, 543, 1470)
        draw = ImageDraw.Draw(self.page)
        for x in (440, 538):
            draw.rectangle((x, 1450, x+19, 1451), fill="black")
        for x in (475, 497):
            draw.rectangle((x, 1438, x+3, 1459), fill="black")
        draw.line([(528, 1440), (513, 1440), (513, 1448), (528, 1448),
                   (528, 1458), (513, 1458)], width=4, fill="black")
        self.reader = Mock()
        self.reader._read.side_effect = self.reads()
        self.votes = np.tile([.85, .05, .05, .05], (4, 1))
        self.reader._glyphs.return_value = [self.votes]*3

    @staticmethod
    def reads(number="115", opposite="111", other=.65):
        return [((value, .97), (opposite, other)) for value in (number, number, f"-{number}-")]

    def test_rotations_and_missing_right_edge(self):
        for angle, box in ((0, self.box), (90, (1430, 457, 1470, 560)),
                           (180, (457, 30, 560, 70)), (270, (30, 440, 70, 543))):
            with self.subTest(angle=angle):
                self.reader._read.side_effect = self.reads()
                page = self.page.rotate(angle, expand=True)
                value = fallback_folio(self.reader, page, [box, box])
                self.assertEqual(value, dict(kind="folio_check", angle=angle, lines=1, chars=3,
                                             score=.97, glyph=.85))
                crops = self.reader._glyphs.call_args.args[0]
                self.assertEqual(len({crop.size for crop in crops}), 3)

    def test_no_isolated_dash_pair_or_wrong_position(self):
        for box in ([], [(440, 730, 543, 770)]):
            self.assertIsNone(fallback_folio(self.reader, self.page, box))
        for coords, colour in (((538, 1450, 557, 1451), "white"), ((404, 1436, 600, 1436), "black")):
            page = self.page.copy()
            ImageDraw.Draw(page).rectangle(coords, fill=colour)
            self.assertIsNone(fallback_folio(self.reader, page, [self.box]))
        self.reader._read.assert_not_called()

    def test_keep_space_at_trimmed_paper_edge_but_require_clearance(self):
        page = self.page.crop((0, 0, 1000, 1480))
        self.assertEqual(fallback_folio(self.reader, page, [self.box])["angle"], 0)
        page = self.page.crop((0, 0, 1000, 1463))
        self.assertIsNone(fallback_folio(self.reader, page, [self.box]))

    def test_tight_digits_only_detection_still_requires_real_dashes(self):
        box = (470, 1435, 532, 1465)
        self.assertEqual(fallback_folio(self.reader, self.page, [box])["angle"], 0)
        ImageDraw.Draw(self.page).rectangle((440, 1450, 459, 1451), fill="white")
        self.assertIsNone(fallback_folio(self.reader, self.page, [box]))
        self.assertEqual(self.reader._read.call_count, 3)

    def test_conflicting_footer_candidates_are_rejected_before_ocr(self):
        self.page.paste(self.page.rotate(180).crop((0, 0, 1000, 100)))
        self.assertIsNone(fallback_folio(self.reader, self.page, [self.box, (457, 30, 560, 70)]))
        self.reader._read.assert_not_called()

    @staticmethod
    def wide_reads():
        return [(("135", .99), ("131", .72)), (("135", .99), ("131", .87)),
                (("-135-", .93), ("-531-", .92)), (("135", .99), ("133", .64)),
                (("135", .99), ("132", .71)), (("-135-", .98), ("-531-", .80))]

    def test_widely_spaced_digits_must_survive_width_change_and_glyph_check(self):
        for angle, box in ((0, self.box), (90, (1430, 457, 1470, 560)),
                           (180, (457, 30, 560, 70)), (270, (30, 440, 70, 543))):
            with self.subTest(angle=angle):
                self.reader._read.side_effect = self.wide_reads()
                value = fallback_folio(self.reader, self.page.rotate(angle, expand=True), [box])
                self.assertEqual(value, dict(kind="folio_check", angle=angle, lines=1, chars=3,
                                             score=.98, glyph=.85))
                calls = self.reader._read.call_args_list[-6:]
                self.assertLess(calls[3].args[0].width, calls[0].args[0].width)
                self.assertEqual(self.reader._glyphs.call_args.args[0], [c.args[0] for c in calls[3:]])

    def test_compact_reread_rejects_ambiguity_and_disagreement(self):
        for index, result in ((0, (("135", .99), ("132", .94))),
                              (2, (("-135-", .93), ("-531-", .99))),
                              (3, (("135", .99), ("135", .56))),
                              (4, (("135", .99), ("132", .88))),
                              (5, (("-125-", .98), ("-531-", .74))),
                              (5, (("135", .98), ("-531-", .74)))):
            with self.subTest(index=index, result=result):
                reads = self.wide_reads()
                reads[index] = result
                self.reader._read.side_effect = reads
                self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))
        for reverse_text in (["131"]*6, ["?", "131"]*3, ["?"]*6):
            self.reader._read.side_effect = [(forward, (text, reverse[1]))
                                             for (forward, reverse), text in zip(self.wide_reads(), reverse_text)]
            self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))
        self.reader._glyphs.assert_not_called()

    def test_symmetric_shapes_cannot_pass_via_compact_reread(self):
        draw = ImageDraw.Draw(self.page)
        draw.rectangle((470, 1435, 535, 1465), fill="white")
        for x in (475, 497, 519):
            draw.rectangle((x, 1438, x+3, 1459), fill="black")
        self.reader._read.side_effect = self.wide_reads()
        self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))
        self.assertEqual(self.reader._read.call_count, 3)
        self.reader._glyphs.assert_not_called()

    def test_high_bare_reverse_needs_three_strong_decorated_checks(self):
        reads = [(("135", .998), ("L31", .82)), (("135", .998), ("131", .84)),
                 (("-135-", .994), ("-631-", .93)), (("135", .997), ("131", .82)),
                 (("135", .999), ("131", .88)), (("-135-", .998), ("-731-", .82)),
                 (("-135-", .995), ("-631-", .82))]
        self.reader._read.side_effect = reads
        value = fallback_folio(self.reader, self.page, [self.box])
        self.assertEqual(value["angle"], 0)
        self.assertEqual(value["score"], .994)
        calls = self.reader._read.call_args_list
        self.assertEqual(self.reader._glyphs.call_args.args[0], [calls[i].args[0] for i in (2, 6, 5)])
        for i, bad in ((0, (("135", .98), ("L31", .82))),
                       (4, (("135", .998), ("131", .91))),
                       (5, (("-135-", .998), ("-631-", .82))),
                       (6, (("-125-", .995), ("-631-", .82))),
                       (6, (("-135-", .995), ("-135-", .50)))):
            self.reader._read.side_effect = reads[:i] + [bad] + reads[i+1:]
            self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))
        self.reader._read.side_effect = reads
        self.reader._glyphs.return_value = [self.votes, self.votes, np.tile([.77, .1, .1, .03], (4, 1))]
        self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))

    def test_require_matching_unambiguous_number_in_all_views(self):
        invalid = [self.reads("115", "115"), self.reads("115", "911", .93),
                   self.reads("689", "689"), self.reads("196", "?"), self.reads("15"),
                   self.reads()[:2] + [self.reads("125")[-1]], self.reads()[:1]*3]
        for reads in invalid:
            self.reader._read.side_effect = reads
            self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))
        self.reader._glyphs.assert_not_called()

    def test_all_four_glyph_votes_must_agree(self):
        weak = self.votes.copy()
        weak[1] = [.4, .0, .6, .0]
        self.reader._glyphs.return_value = [self.votes, weak, self.votes]
        self.assertIsNone(fallback_folio(self.reader, self.page, [self.box]))
        self.reader._glyphs.assert_called_once()
