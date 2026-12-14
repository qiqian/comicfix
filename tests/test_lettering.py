from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.lettering import Line, TextReader, consensus, line_skew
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

    def test_straight_body_outvotes_slanted_caption_only(self):
        body = [Line(0, 4, .95, .40, .90, 2.), Line(0, 5, .94, .38, .91, 4.)]
        sound = Line(90, 5, .99, .52, .98, 16.)
        self.assertEqual(consensus(body + [sound])["angle"], 0)
        self.assertIsNone(consensus(body + [Line(90, 5, .99, .52, .98, 3.)]))
        self.assertIsNone(consensus([body[0], sound]))

    @staticmethod
    def dialogue(offset):
        crop = Image.new("RGB", (52, 114), "white")
        draw = ImageDraw.Draw(crop)
        for y, x in ((6, 10), (42, 10+offset)):
            draw.rectangle((x, y, x+28, y+30), outline="black", width=3)
            draw.line((x+12, y, x+12, y+30), fill="black", width=2)
        # 偏向一侧的句号不应扭曲字列方向。
        draw.ellipse((36, 90, 45, 99), outline="black", width=2)
        return crop

    def test_skew_measures_ink_not_box_shape_or_reading_axis(self):
        for angle in (0, 90, 180, 270):
            for offset in (0, 2, 9, -9):
                with self.subTest(angle=angle, offset=offset):
                    crop = self.dialogue(offset).rotate(angle, expand=True)
                    actual = line_skew(crop, 2)
                    self.assertAlmostEqual(actual, np.degrees(np.arctan(abs(offset)/36)), delta=.2)
        self.assertIsNone(line_skew(Image.new("RGB", (52, 114), "white"), 2))
        self.assertIsNone(line_skew(self.dialogue(0), 1))

    def test_two_upright_characters_override_sideways_art_only_after_reflow(self):
        detector = Detector.__new__(Detector)
        detector.visual = Mock(return_value=Decision(270, 270, .91, check=.92,
                                                       document=(.25, .25, .30, .20)))
        reader = detector.reader = TextReader.__new__(TextReader)
        reader.locate = Mock(return_value=[(12, 80, 64, 194)])
        reader._heading = reader._chapter_end = Mock(return_value=None)
        reader._glyphs = Mock(return_value=[np.tile([.92, .03, .03, .02], (4, 1))])
        pair = (("小心。", .99), ("?", .35))
        for offset, across, expected in ((2, pair, (0, 0, False)),
                                         (2, (("其他。", .99), ("?", .32)), (0, 0, True)),
                                         (5, pair, (0, 0, True)),
                                         (9, pair, (0, 0, True))):
            with self.subTest(offset=offset, across=across):
                page = Image.new("RGB", (400, 600), "white")
                page.paste(self.dialogue(offset), (12, 80))
                page.info["_comic_regular"] = True
                reader._read = Mock(side_effect=[pair, pair, across])
                result = detector(page)
                self.assertEqual((result.angle, result.guess, result.review), expected)
                self.assertEqual(reader._read.call_count, 3 if offset == 2 else 2)
                self.assertNotIn("小心", str(result.lettering))

    def test_upright_title_overrides_drawing_and_stale_epub_hint(self):
        for old in (Decision(0, 180, .497, True), Decision(180, 180, .91)):
            result = reconcile(old, self.evidence)
            self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))
            report = Report()
            _combine_hints(report, {"cover.jpg": (result, (100, 140))}, earlier=4)
            self.assertFalse(report.review or report.turned)

    def test_upright_word_survives_weak_matching_reverse_only_on_second_read(self):
        page = Image.new("RGB", (240, 340), "white")
        box = (30, 140, 190, 180)
        for i in range(4):
            x = 40 + 40*i
            page.paste("black", (x, 146+i, x+20, 172+i))
        reader = TextReader.__new__(TextReader)
        reader.locate = Mock(return_value=[box])
        reader._glyphs = Mock(side_effect=[[np.tile([p, 1-p, 0., 0.], (4, 1))]
                                           for p in (.879, .918)])
        forward = ("Kmoe", .999)
        reader._read = Mock(side_effect=[(forward, ("Koe", .754)), (forward, ("Kmoe", .659))])
        evidence = reader(page)
        self.assertEqual((evidence["kind"], evidence["angle"], evidence["chars"]), ("short", 0, 4))
        self.assertNotIn("Kmoe", str(evidence))
        self.assertFalse(reconcile(Decision(0, 0, .48, True), evidence).review)
        for reverse in (("Kmoe", .3), ("Koe", .85)):
            short = []
            reader._glyphs = Mock(return_value=[np.tile([.90, .10, 0., 0.], (4, 1))])
            reader._read = Mock(return_value=(forward, reverse))
            reader.lines(page, [box], short=short)
            self.assertEqual(short, [])

    def test_matching_reverse_word_needs_strong_straight_original_evidence(self):
        page = Image.new("RGB", (240, 340), "white")
        reader = TextReader.__new__(TextReader)
        for changes in (dict(word="Abc"), dict(word="AbbaB"), dict(word="Level"),
                        dict(box=(30, 100, 70, 260)), dict(skew=None), dict(skew=6.),
                        dict(score=.969), dict(check=.969), dict(reverse=.76),
                        dict(first=.849), dict(second=.849),
                        dict(info="_comic_trial"), dict(info="_comic_swapped")):
            with self.subTest(**changes):
                word = changes.get("word", "Kmoe")
                page.info = {changes["info"]: True} if "info" in changes else {}
                candidate = (changes.get("score", .99), changes.get("box", (30, 140, 190, 180)),
                             word, changes.get("first", .9), changes.get("skew", 1.6))
                p = changes.get("second", .9)
                reader._glyphs = Mock(return_value=[np.tile([p, 1-p, 0., 0.], (4, 1))])
                reader._read = Mock(return_value=((word, changes.get("check", .99)),
                                                  (word, changes.get("reverse", .65))))
                self.assertIsNone(reader._upright_line(page, [candidate]))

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
