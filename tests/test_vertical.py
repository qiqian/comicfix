"""竖排字格重排、旋转视野的坐标还原，以及误判正立时的复核保护。"""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from comicfix.vertical import _row, original_boxes, vertical_direction, upright_columns, upright_dotted_column
from comicfix.lettering import Line, TextReader
from comicfix.vision import Decision, Detector, advice, mixed_layout, reconcile


def reading(text, side=0, score=.95, opposite=.24):
    pair = [(text, score), ("?", opposite)]
    return pair[::-1] if side else pair


class VerticalTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (400, 600), "white")
        self.box = (32, 70, 62, 160)
        self.reader = Mock()
        self.reader._glyphs.return_value = [np.tile([.82, .08, .05, .05], (4, 1))]

    def test_rotated_box_restores_exact_source_pixels(self):
        source = Image.fromarray(np.arange(17*31, dtype=np.uint8).reshape(17, 31))
        for angle, box in ((0, (0, 3, 7, 17)), (90, (0, 0, 14, 7)),
                           (180, (24, 0, 31, 14)), (270, (3, 24, 17, 31))):
            mapped, = original_boxes([box], angle, source.size)
            self.assertEqual(mapped, (0, 3, 7, 17))
            view = source.rotate(-angle, expand=True)
            self.assertEqual(source.crop(mapped).tobytes(), view.crop(box).rotate(angle, expand=True).tobytes())

    def test_reflow_preserves_each_glyph_orientation_and_order(self):
        column = Image.new("RGB", (10, 30), "white")
        for i in range(3):
            column.putpixel((2, 10*i+1), (20*i, 50, 70))
        row = _row(column, 3)
        for i in range(3):
            self.assertEqual(row.getpixel((10*i+3, 2)), (20*i, 50, 70))

    def test_four_directions_require_repeated_ocr_and_reflow(self):
        for angle in range(0, 360, 90):
            with self.subTest(angle=angle):
                box = self.box if angle % 180 == 0 else (32, 70, 122, 100)
                self.reader._read.side_effect = [reading("快跑！", angle >= 180)]*2 + [reading("快跑！")]
                found = vertical_direction(self.reader, self.page, [box])
                self.assertEqual((found["kind"], found["angle"], found["chars"]), ("vertical", angle, 2))

    def test_sideways_line_without_reflow_or_weak_glyphs_is_rejected(self):
        for readings in ([reading("快跑！"), reading("小心！"), reading("快跑！")],
                         [reading("快跑！")]*2+[reading("跑快！")],
                         [reading("快跑！")]*2+[reading("快跑！", opposite=.89)],
                         [reading("第七話")]*3):
            self.reader._glyphs.return_value = [np.tile([.21, .70, .04, .05], (4, 1))]
            self.reader._read.side_effect = readings
            self.assertIsNone(vertical_direction(self.reader, self.page, [self.box]))

    def test_reflow_glyphs_can_only_confirm_strong_upright_text_when_enabled(self):
        sideways = np.tile([.1, .8, .05, .05], (4, 1))
        for changes in ({}, dict(enabled=False), dict(word="快点走"), dict(word="快走快走"),
                        dict(inverted=True), dict(score=.89), dict(opposite=.67), dict(glyph=.79)):
            with self.subTest(**changes):
                word = changes.get("word", "快点离开")
                column = reading(word, side=changes.get("inverted", False))
                row = reading(word, score=changes.get("score", .95), opposite=changes.get("opposite", .24))
                self.reader._read.side_effect = [column, column, row]
                p = changes.get("glyph", .9)
                self.reader._glyphs.side_effect = [[sideways], [np.tile([p, 1-p, 0., 0.], (4, 1))]]
                options = {"allow_upright_reflow": True} if changes.get("enabled", True) else {}
                found = vertical_direction(self.reader, self.page, [self.box], **options)
                if changes:
                    self.assertIsNone(found)
                else:
                    self.assertEqual((found["angle"], found["chars"], found["glyph"]), (0, 4, .9))
                    row_image = self.reader._glyphs.call_args.args[0][0]
                    self.assertGreater(row_image.width, row_image.height)

    def test_low_upright_visual_keeps_verified_column_but_not_uncertain_read(self):
        detector = Detector.__new__(Detector)
        self.page.info["_comic_regular"] = True
        detector.visual = Mock(return_value=Decision(0, 0, .47, document=(.44, .23, .12, .21)))
        def read(view, *, fallback_boxes):
            fallback_boxes.append(self.box)
        detector.reader = self.reader
        self.reader.side_effect = read
        self.reader.locate.return_value = []
        for last, review in (("快点离开", False), ("快点回家", True)):
            self.reader._read.side_effect = [reading("快点离开")]*2 + [reading(last)]
            result = detector(self.page)
            self.assertEqual((result.angle, result.guess, result.review), (0, 0, review))
            if not review:
                self.assertEqual(result.lettering["kind"], "vertical")

    def test_conflicting_vertical_columns_do_not_choose_a_direction(self):
        self.reader._read.side_effect = ([reading("快跑！")]*3+[reading("小心！", 1)]*2
                                         +[reading("小心！")])
        result = vertical_direction(self.reader, self.page, [self.box, (80, 70, 110, 160)])
        self.assertEqual(result, dict(kind="conflict", angle=0))

    def test_sideways_snippet_cannot_hide_swapped_page(self):
        start = Decision(0, 90, .46, True)
        text = dict(kind="snippet", angle=0, glyph=.92, score=.97, chars=5)
        result = mixed_layout(start, reconcile(start, text), False, True)
        self.assertTrue(result.review)
        self.assertIsNone(result.lettering)
        self.assertEqual(result.angle, 0)

    def test_only_mixed_side_vote_can_use_extra_verification(self):
        reader = TextReader.__new__(TextReader)
        reader.locate = Mock(return_value=[self.box])
        reader._heading = reader._chapter_end = reader._band_folio = Mock(return_value=None)
        normal = Line(0, 5, .97, .32, .84)
        for angles, expect in (([270], True), ([90], True), ([180], False), ([270, 90], False)):
            reader.lines = Mock(return_value=[normal, normal]+[Line(a, 4, .97, .32, .8) for a in angles])
            for kind in ("glyphs", "punctuation", "snippet"):
                reader._compact_text = Mock(return_value=dict(kind=kind, angle=0))
                evidence = reader(self.page)
                self.assertEqual(evidence["kind"], "conflict")
                self.assertEqual(bool(evidence.get("mixed_columns")), expect)

    def test_multiple_distinct_columns_must_survive_reflow(self):
        good = dict(angle=0, chars=6, score=.96, glyph=.87)
        short = dict(good, chars=2, score=.86)
        across = (120, 40, 210, 60)
        boxes = [self.box, (31, 69, 63, 161), (95, 140, 120, 225)]
        with patch("comicfix.vertical._read_column", side_effect=[good, short]) as verify:
            self.assertEqual(upright_columns(self.reader, self.page, boxes)["lines"], 2)
            self.assertEqual(verify.call_count, 2)
        for results in ([good, None], [good, dict(short, angle=180)], [short, short],
                        [dict(good, score=.90), short], [good, short, dict(good, angle=90)]):
            with patch("comicfix.vertical._read_column", side_effect=results):
                self.assertIsNone(upright_columns(self.reader, self.page, boxes + [across][:len(results)-2]))

    def test_sideways_lines_need_several_upright_glyphs_and_no_inverted_line(self):
        reader = TextReader.__new__(TextReader)
        reader.locate = Mock(return_value=[self.box])
        reader._heading = reader._chapter_end = reader._band_folio = Mock(return_value=None)
        for count, angle, supported in ((5, 270, True), (2, 270, False), (5, 180, False)):
            reader.lines = Mock(return_value=[Line(angle, 4, .97, .32, .8)])
            reader._compact_text = Mock(return_value=dict(kind="glyphs", angle=0, lines=count))
            evidence = reader(self.page)
            self.assertEqual(evidence["kind"], "conflict")
            self.assertEqual(bool(evidence.get("upright_glyphs")), supported)

    def test_mixed_text_is_checked_only_on_original_regular_page(self):
        detector = Detector.__new__(Detector)
        detector.visual = Mock(return_value=Decision(0, 270, .46, True, document=(.35, .41, .12, .12)))
        def read(view, *, fallback_boxes):
            fallback_boxes.append(self.box)
            return dict(kind="conflict", angle=0, mixed_columns=True)
        detector.reader = Mock(side_effect=read)
        for regular, swapped in ((True, False), (False, False), (False, True)):
            self.page.info.update(_comic_regular=regular, _comic_swapped=swapped)
            with patch("comicfix.vertical.upright_columns", return_value=dict(kind="columns", angle=0)) as verify:
                result = detector(self.page)
                self.assertEqual((result.angle, result.review), (0, not regular))
                self.assertEqual(verify.call_count, int(regular))

    def test_ellipsis_reflow_needs_four_stable_readings(self):
        box = (12, 20, 26, 108)
        pen = ImageDraw.Draw(self.page)
        for y in (22, 52, 64, 76):
            pen.rectangle((14, y, 23, y+9), fill="black")
        for y in (37, 41, 45):
            pen.rectangle((18, y, 19, y+1), fill="black")
        text = reading("你……在哪里……")
        row = reading("你在哪里")
        self.reader._read.side_effect = [text, text, row, row]
        self.assertEqual(upright_dotted_column(self.reader, self.page, [box])["angle"], 0)
        for wrong in (reading("你在那里"), reading("你在哪里", opposite=.91)):
            self.reader._read.side_effect = [text, text, row, wrong]
            self.assertIsNone(upright_dotted_column(self.reader, self.page, [box]))

    def test_rotated_fallback_can_suggest_but_never_write_by_itself(self):
        detector = Detector.__new__(Detector)
        detector.visual = Mock(return_value=Decision(0, 90, .58, True, document=(.15, .1, .1, .65)))
        self.page.info["_comic_swapped"] = True
        detector.check_axis = Mock(side_effect=lambda page, result: result)
        detector.recheck_text = Mock(side_effect=lambda page, boxes, result: result)
        def read(view, *, fallback_boxes):
            if view.width == 600:
                fallback_boxes.append((15, 18, 45, 138))
        detector.reader = Mock(side_effect=read)
        detector.reader.locate.return_value = []  # 页角重定位未发现横排章号
        proof = dict(kind="vertical", angle=90, score=.97, glyph=.84, lines=1, chars=4)
        with patch("comicfix.dark_text.dark_text", return_value=None), \
                patch("comicfix.vertical.vertical_direction", return_value=proof) as vertical:
            result = detector(self.page)
        self.assertEqual(result.angle, 0)
        self.assertTrue(result.review)
        self.assertEqual(advice(vars(result)), (True, 90))
        self.assertEqual(vertical.call_args.args[2], [(18, 555, 138, 585), (262, 15, 382, 45)])

    def test_borderline_upright_visual_still_checks_inverted_dialogue(self):
        detector = Detector.__new__(Detector)
        self.page.info["_comic_regular"] = True
        detector.visual = Mock(return_value=Decision(0, 0, .77))
        def read(view, *, fallback_boxes):
            fallback_boxes.append(self.box)
        detector.reader = Mock(side_effect=read)
        proof = dict(kind="bubble", angle=180, score=.88, glyph=.25, lines=1, chars=4)
        detector.recheck_text = Mock(return_value=Decision(0, 180, .77, True, lettering=proof))
        with patch("comicfix.dark_text.dark_text", return_value=None):
            result = detector(self.page)
        self.assertEqual((result.angle, result.review, result.guess), (0, True, 180))
