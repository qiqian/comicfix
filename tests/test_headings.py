"""侧边章号的合并、正反复读和写回保护。"""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from comicfix.headings import _confirm, _rows, chapter_direction
from comicfix.vision import Detector, Decision, advice


class HeadingTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (1000, 1600), "white")
        self.box = (120, 95, 434, 153)
        self.reader = Mock()
        self.reader.locate.return_value = [self.box]
        self.good = [("第十二話", .97), ("話二十", .42)]
        self.reader._read.return_value = self.good

    def test_rejoin_initial_column_and_separated_final_character(self):
        # 「第」和下方书名连成竖框。
        self.assertIn((40, 90, 435, 151), list(_rows([
            (40, 87, 110, 216), (98, 90, 435, 151)])))
        # 「話」与章号中间字分离，首字漏检，下一行能补回齐头位置。
        self.assertIn((35, 215, 431, 276), list(_rows([
            (35, 268, 319, 361), (373, 222, 431, 276), (84, 215, 307, 276)])))

    def test_rotation_is_relative_to_whole_page(self):
        for clockwise, box in [(0, (560, 1300, 950, 1490)), (90, (20, 920, 158, 1420)),
                               (180, (50, 110, 440, 300)), (270, (842, 180, 980, 680))]:
            result = chapter_direction(self.reader, self.page, [box])
            self.assertEqual(result["angle"], -clockwise % 360)
            self.assertNotIn("text", result)
            self.reader._read.return_value = self.good[::-1]
            self.assertEqual(chapter_direction(self.reader, self.page, [box])["angle"],
                             (180-clockwise) % 360)
            self.reader._read.return_value = self.good

    def test_chapter_with_two_loose_ends_needs_a_merged_middle(self):
        ends = [(40, 100, 73, 150), (300, 103, 335, 154)]
        self.assertEqual(list(_rows(ends)), [])
        self.assertIn((40, 100, 335, 154), list(_rows(ends + [(95, 96, 193, 221)])))
        self.assertIn((40, 100, 335, 154), list(_rows(ends + [(252, 96, 307, 221)])))
        self.assertEqual(list(_rows(ends + [(95, 160, 193, 221)])), [])

    def test_both_directions_or_uncertain_format_do_not_count(self):
        for readings in ([("第九章", .99), ("第六章", .50)],
                         [("第九章", .97), ("别的", .90)],
                         [("第一章完", .99), ("", 0)],
                         [("第二十三", .99), ("", 0)],
                         [("第十話", .88), ("", 0)]):
            self.reader._read.return_value = readings
            self.assertIsNone(_confirm(self.reader, self.page, self.box))
        self.reader._read.side_effect = [self.good, [("第十三話", .97), ("", 0.)]]
        self.assertIsNone(_confirm(self.reader, self.page, self.box))

    def test_center_is_not_a_corner_and_opposing_corners_conflict(self):
        self.assertIsNone(chapter_direction(self.reader, self.page, [(300, 630, 770, 870)]))
        self.reader.locate.assert_not_called()
        result = chapter_direction(self.reader, self.page,
                                   [(80, 60, 420, 190), (560, 1300, 950, 1490)])
        self.assertEqual(result["kind"], "conflict")

    def test_upside_down_title_can_challenge_confident_art_without_writing(self):
        detector = Detector.__new__(Detector)
        self.page.info["_comic_regular"] = True
        detector.visual = Mock(return_value=Decision(0, 0, .92))
        detector.document_scores = Mock(return_value=np.tile([.28, .16, .41, .15], (10, 1)))
        def read(page, *, fallback_boxes):
            fallback_boxes.append((80, 60, 420, 190))
        self.reader.side_effect = read
        detector.reader = self.reader
        self.reader.locate.return_value = [self.box]
        result = detector(self.page)
        self.assertEqual((result.angle, result.guess, result.review), (0, 180, True))
        self.assertEqual(result.lettering["kind"], "heading")

    def test_unsubstantiated_visual_flip_is_not_committed(self):
        detector = Detector.__new__(Detector)
        self.page.info["_comic_regular"] = True
        detector.visual = Mock(return_value=Decision(180, 180, .91, False, .76, (.21, .39, .21, .19)))
        detector.reader = Mock(return_value=None)
        result = detector(self.page)
        self.assertEqual((result.angle, result.review), (0, True))
        self.assertEqual(advice(vars(result)), (True, 0))

    def test_sideways_illustration_requires_agreement_to_offer_angle(self):
        sample = dict(regular=True, guess=270, score=.92, check=.92, document=(.30, .32, .18, .20))
        self.assertEqual(advice(sample), (True, 270))
        for field in (dict(score=.80), dict(check=.68), dict(document=(.34, .32, .18, .16))):
            self.assertEqual(advice(sample | field), (False, 0))
