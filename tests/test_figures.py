from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from comicfix.figures import _faces, sideways_hint, upright_faces, upright_regions
from comicfix.vision import Decision, Detector, advice


def votes(label):
    return np.tile(np.roll([.91, .03, .03, .03], label), (4, 1))


class FigureTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (800, 1200), "white")
        self.raw = np.zeros((8400, 5), dtype=np.float32)
        self.raw[:3] = [(205, 205, 45, 61, .86), (210, 209, 50, 64, .81), (390, 400, 60, 69, .78)]
        self.session = Mock()
        self.session.run.return_value = [self.raw.T[None]]

    def test_overlapping_boxes_count_once_and_a_single_face_cannot_decide(self):
        self.assertEqual(len(list(_faces(self.raw, self.page.size))), 2)
        self.raw[2, 4] = .40
        predict = Mock(return_value=votes(0))
        self.assertFalse(upright_faces(self.page, self.session, predict))
        predict.assert_not_called()

    def test_two_scales_and_multiple_faces_required(self):
        for directions, accepted in (((0, 0, 0, 0), True), ((0, 0, 0, 2), False),
                                     ((0, 0, 1, 1), False), ((2, 2, 2, 2), False)):
            predict = Mock(side_effect=[votes(k) for k in directions])
            self.assertEqual(upright_faces(self.page, self.session, predict), accepted)
        self.raw[3] = (345, 180, 51, 61, .65)
        predict = Mock(side_effect=[votes(k) for k in (0, 0, 0, 0, 2, 2)])
        self.assertFalse(upright_faces(self.page, self.session, predict))

    def test_windows_must_be_independent_and_must_not_strongly_disagree(self):
        medium = np.tile([.45, .19, .20, .16], (4, 1))
        for positions, accepted in (((0, 1), False), ((0, 2), True), ((1, 7), True)):
            data = [votes(0) if i in positions else medium for i in range(9)]
            self.assertEqual(upright_regions(self.page, Mock(side_effect=data)), accepted)
            data[8] = votes(2)
            self.assertFalse(upright_regions(self.page, Mock(side_effect=data)))

    def test_figures_cannot_override_text_or_priority_review(self):
        detector = Detector.__new__(Detector)
        detector.faces = Mock()
        self.page.info["_comic_regular"] = True
        detector.visual = Mock(return_value=Decision(0, 180, .92, True, document=(.2, .2, .4, .2)))
        detector.check_axis = lambda _, d: d
        detector.reader = Mock(return_value=None)
        with patch("comicfix.figures.upright_faces", return_value=True) as faces:
            self.assertTrue(detector(self.page).review)
            detector.reader.return_value = dict(kind="conflict", angle=0)
            self.assertTrue(detector(self.page).review)
            faces.assert_not_called()
            detector.reader.return_value = None
            detector.visual.return_value = Decision(0, 0, .52, True)
            result = detector(self.page)
            self.assertEqual((result.review, result.angle), (False, 0))
            faces.assert_called_once()

    def test_left_and_right_must_not_conflict(self):
        with patch("comicfix.figures.upright_faces", return_value=False), \
                patch("comicfix.figures.upright_regions") as regions:
            for sides, expected in [([True, False], 90), ([False, True], 270),
                                    ([False, False], 0), ([True, True], 0)]:
                regions.side_effect = sides
                self.assertEqual(sideways_hint(self.page, self.session, None), expected)

    def test_swapped_shape_stays_in_inbox_even_with_strong_portrait_evidence(self):
        detector = Detector.__new__(Detector)
        detector.faces = Mock()
        detector.visual = Mock(return_value=Decision(0, 0, .60, True, document=(.3, .2, .3, .2)))
        self.page.info["_comic_swapped"] = True
        detector.reader = Mock(return_value=None)
        detector.check_axis = lambda _, d: d
        with patch("comicfix.figures.sideways_hint") as check:
            for human_hint in (0, 90, 270):
                check.return_value = human_hint
                result = detector(self.page)
                self.assertTrue(result.review)
                self.assertEqual(result.angle, 0)
                self.assertEqual(advice(vars(result)), (True, human_hint))

    def test_disagreements_on_upright_fast_path_get_manual_review(self):
        detector = Detector.__new__(Detector)
        self.page.info["_comic_regular"] = True
        detector.reader = Mock(return_value=None)
        detector.predict = Mock(return_value=np.tile([.72, .09, .11, .08], (4, 1)))
        detector.document_scores = Mock(return_value=np.tile([.17, .23, .16, .44], (10, 1)))
        for visual in (Decision(0, 0, .89), Decision(0, 0, .47, document=(.46, .16, .27, .11))):
            detector.visual = Mock(return_value=visual)
            result = detector(self.page)
            self.assertEqual((result.angle, result.guess, result.review), (0, 0, True))
        detector.reader.return_value = dict(kind="heading", angle=0, score=.95, chars=6)
        self.assertFalse(detector(self.page).review)
