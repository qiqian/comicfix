"""同卷正向单页的底部数字。只使用合成页脚和模拟的 OCR 输出。"""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.folio_check import upright_folio
from comicfix.lettering import Line, TextReader
from comicfix.vision import Decision, Detector


class ForwardFolioTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (1000, 1500), "white")
        self.page.info["_comic_regular"] = True
        self.box = (80, 1438, 162, 1482)
        draw = ImageDraw.Draw(self.page)
        draw.rectangle((91, 1447, 96, 1472), fill="black")
        draw.ellipse((108, 1446, 132, 1465), outline="black", width=4)
        draw.line((130, 1456, 126, 1472), fill="black", width=4)
        draw.rectangle((144, 1447, 149, 1472), fill="black")
        self.reader = TextReader.__new__(TextReader)
        self.reader.locate = Mock(return_value=[self.box])
        self.reader._read = Mock(return_value=[("191", .99)])
        self.reader._glyphs = Mock(side_effect=AssertionError("正读明确的页码无需再做四向推断"))
        self.detector = Detector.__new__(Detector)
        self.detector.visual = Mock(return_value=Decision(90, 90, .92, check=.93))
        self.detector.reader = self.reader

    def test_clear_number_prevents_false_turn_without_reverse_read(self):
        result = self.detector(self.page)
        self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))
        self.assertEqual(result.lettering["kind"], "folio")
        calls = self.reader._read.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call.kwargs == {"forward_only": True} for call in calls))
        self.assertNotEqual(calls[0].args[0].size, calls[1].args[0].size)

    def test_forward_batch_excludes_reverse_image(self):
        reader = TextReader.__new__(TextReader)
        reader.rec, reader.vocab = object(), ["", "1", "9"]
        scores = np.eye(3)[[1, 1, 2, 0, 1]]
        reader._predict = Mock(side_effect=lambda _, batch: np.stack([scores] * len(batch)))
        with self.page.crop(self.box) as crop:
            self.assertEqual(reader._read(crop, forward_only=True), [("191", 1.)])
            self.assertEqual(reader._read(crop), [("191", 1.)] * 2)
        self.assertEqual([len(call.args[1]) for call in reader._predict.call_args_list], [1, 2])

    def test_uncertain_digits_use_existing_verification(self):
        self.reader.lines = Mock(return_value=[])
        old = dict(kind="folio", angle=0)
        self.reader._folio = Mock(return_value=old)
        for text, confidence in (("191", .94), ("161", .98), ("19", .99), ("19A", .99)):
            with self.subTest(text=text):
                self.reader._read.side_effect = [[("191", .99)], [(text, confidence)]]
                self.assertIs(self.reader(self.page), old)
                self.reader._folio.assert_called_with(self.page, self.box, 0)
                self.assertEqual(self.reader.lines.call_args.args[1], [self.box])

    def test_other_margins_no_clearance_or_unusual_layout_cannot_decide(self):
        for regular, swapped in ((False, False), (True, True)):
            page = self.page.copy()
            page.info.update(_comic_regular=regular, _comic_swapped=swapped)
            self.assertIsNone(upright_folio(self.reader, page, [self.box]))
        self.assertIsNone(upright_folio(self.reader, self.page, [self.box, (80, 18, 162, 62)]))
        draw = ImageDraw.Draw(self.page)
        draw.line((65, 1444, 170, 1444), fill="black", width=2)
        self.assertIsNone(upright_folio(self.reader, self.page, [self.box]))
        self.reader._read.assert_not_called()

    def test_conflicting_body_text_is_not_hidden(self):
        words = (100, 300, 142, 530)
        self.reader.locate.return_value = [self.box, words]
        self.reader.lines = Mock(return_value=[Line(90, 5, .99, .45, .9)])
        result = self.detector(self.page)
        self.assertEqual(self.reader.lines.call_args.args[1], [words])
        self.assertEqual((result.angle, result.guess, result.review), (0, 0, True))
        self.assertEqual(result.lettering["kind"], "conflict")

    def test_trial_views_cannot_gain_forward_only_evidence(self):
        calls = []

        def read(view, **kwargs):
            calls.append(view.info.get("_comic_regular"))

        self.detector.reader = read
        self.detector(self.page)
        self.assertEqual(calls, [True, None, None])
        self.assertTrue(self.page.info["_comic_regular"])
