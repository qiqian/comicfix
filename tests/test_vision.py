from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from comicfix.vision import Detector, align, inputs


class OrientationTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (180, 300), "white")
        self.page.paste("black", (30, 30, 120, 100))
        self.detector = Detector.__new__(Detector)

    def test_blank_pages_bypass_visual_and_text_models(self):
        self.detector.predict = Mock(side_effect=AssertionError("不应执行方向模型"))
        self.detector.reader = Mock(side_effect=AssertionError("不应执行 OCR"))
        for mode, color in (("1", 1), ("L", 0), ("RGB", "white"), ("RGB", "black")):
            with self.subTest(mode=mode, color=color), Image.new(mode, (180, 300), color) as page:
                page.info["_comic_swapped"] = True
                result = self.detector(page)
                self.assertTrue(result.blank)
                self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))

    def test_four_clockwise_labels(self):
        for label in range(4):
            raw = np.roll(np.eye(4), label, axis=1)
            votes = align(raw)
            self.assertEqual(votes.argmax(axis=1).tolist(), [label] * 4)
            self.detector.predict = Mock(return_value=votes)
            self.detector.document_scores = Mock(return_value=np.tile(votes[0], (10, 1)))
            result = self.detector(self.page)
            self.assertEqual(result.angle, -label * 90 % 360)
            self.assertFalse(result.review)

    def test_disagreement_without_document_support_does_not_rotate(self):
        self.detector.predict = Mock(return_value=np.eye(4)[[3, 3, 0, 3]])
        self.detector.document_scores = Mock(return_value=np.full((10, 4), .25))
        result = self.detector(self.page)
        self.assertTrue(result.review)
        self.assertEqual(result.angle, 0)

    def test_vertical_text_overrules_sideways_art(self):
        # 横分格、文字正立的国漫样本。模拟全图误判和局部模型的方向分数。
        self.detector.predict = Mock(return_value=np.tile([0.026, 0.026, 0.026, 0.922], (4, 1)))
        self.detector.document_scores = Mock(return_value=np.tile([0.44, 0.17, 0.16, 0.23], (10, 1)))
        result = self.detector(self.page)
        self.assertEqual((result.guess, result.angle, result.review), (90, 0, True))

    def test_strong_text_evidence_needs_visual_support(self):
        votes = np.tile([0.10, 0.09, 0.09, 0.72], (4, 1))
        self.detector.predict = Mock(return_value=votes)
        self.detector.document_scores = Mock(return_value=np.tile([0.04, 0.03, 0.03, 0.90], (10, 1)))
        self.assertEqual(self.detector(self.page).angle, 90)
        self.detector.predict = Mock(side_effect=[votes, np.roll(votes, 1, axis=1)])
        result = self.detector(self.page)
        self.assertEqual(result.angle, 0)
        self.assertTrue(result.review)

    def test_thumbnail_does_not_change_page(self):
        original = self.page.tobytes()
        for inset in (False, True):
            self.assertEqual(inputs(self.page, inset).shape, (4, 3, 224, 224))
            self.assertEqual(self.page.size, (180, 300))
            self.assertEqual(self.page.tobytes(), original)
        with self.assertRaises(ValueError):
            align(np.full((4, 4), np.nan))

    def test_weak_upright_guess_requires_independent_confirmation(self):
        whole = np.tile([.52, .12, .16, .2], (4, 1))
        other = np.tile([.06, .06, .06, .82], (4, 1))
        self.detector.document_scores = Mock(return_value=other)
        self.detector.predict = Mock(side_effect=[whole, other])
        result = self.detector(self.page)
        self.assertEqual((result.guess, result.angle, result.review), (0, 90, False))
        self.detector.predict = Mock(side_effect=[whole, whole])
        result = self.detector(self.page)
        self.assertEqual((result.angle, result.review), (0, True))
