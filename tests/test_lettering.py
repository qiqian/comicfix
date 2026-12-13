from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from comicfix.lettering import Line, TextReader, consensus
from comicfix.pages import Report, _combine_hints
from comicfix.vision import Decision, Detector, reconcile


class LetteringTests(TestCase):
    def setUp(self):
        self.first = Line(0, 5, .995, .32, .91)
        self.second = Line(0, 10, .950, .55, .92)
        self.evidence = consensus([self.first, self.second])

    def test_weak_or_conflicting_lines_cannot_decide(self):
        self.assertIsNone(consensus([self.first]))
        self.assertIsNone(consensus([self.first, Line(180, 8, .96, .52, .91)]))
        original = Decision(0, 180, .497, True)
        self.assertEqual(reconcile(original, None), original)

    def test_upright_title_overrides_drawing_and_stale_epub_hint(self):
        for old in (Decision(0, 180, .497, True), Decision(180, 180, .91)):
            result = reconcile(old, self.evidence)
            self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))
            report = Report()
            _combine_hints(report, {"cover.jpg": (result, (100, 140))}, earlier=4)
            self.assertFalse(report.review or report.turned)

    def test_sideways_text_needs_evidence_for_automatic_rotation(self):
        evidence = dict(self.evidence, angle=270)
        old = Decision(0, 90, .50, True, document=(.16, .38, .25, .21))
        self.assertEqual(reconcile(old, evidence).angle, 270)
        conflict = reconcile(Decision(90, 90, .91), evidence)
        self.assertTrue(conflict.review)
        self.assertEqual(conflict.angle, 0)

    def test_vertical_and_horizontal_ocr_axes(self):
        page = Image.new("RGB", (200, 200))
        for vertical, backwards in ((True, {90, 180}), (False, {180, 270})):
            reader = TextReader.__new__(TextReader)
            boxes = [(0, 0, 20, 90), (30, 0, 50, 90)] if vertical else [
                (0, 0, 90, 20), (0, 30, 90, 50)]
            reader.locate = Mock(return_value=boxes)
            for angle in range(0, 360, 90):
                votes = np.tile(np.eye(4)[(-angle//90) % 4], (4, 1))
                reader._glyphs = Mock(return_value=[votes, votes])
                pair = [("文字方向", .96), ("？", .34)]
                reader._read = Mock(return_value=pair[::-1] if angle in backwards else pair)
                self.assertEqual(reader(page)["angle"], angle)
                reader._read = Mock(return_value=pair if angle in backwards else pair[::-1])
                self.assertIsNone(reader(page))

    def test_run_ocr_for_question_or_turn_only(self):
        detector = Detector.__new__(Detector)
        detector.visual = Mock(side_effect=[Decision(0, 0, .91), Decision(0, 180, .497, True),
                                           Decision(90, 90, .92)])
        detector.reader = Mock(return_value=self.evidence)
        page = Image.new("RGB", (300, 180))
        for _ in range(3):
            result = detector(page)
            self.assertEqual((result.angle, result.review), (0, False))
        self.assertEqual(detector.reader.call_count, 2)
