"""单行页码和章节标题的方向保护。全部样本在内存中生成。"""

from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from comicfix import HOME
from comicfix.lettering import Line, SOURCES, TextReader, _boxes, _footer_angle, _read_number, upright_print
from comicfix.pages import Report, _combine_hints
from comicfix.vision import DOC_MODEL, Decision, Detector, reconcile


SIZE = (1075, 1572)
BOX = (493, 1515, 576, 1552)
READING = (("-140-", .98), ("?", .31))
UPRIGHT = np.tile([.92, .02, .03, .03], (4, 1))


class FolioTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", SIZE, "white")
        ImageDraw.Draw(self.page).text((537, 1531), "-140-", anchor="mm", fill="black",
                                      font=ImageFont.load_default(size=32))
        self.reader = TextReader.__new__(TextReader)
        self.reader.locate = Mock(return_value=[BOX])
        self.reader._read = Mock(return_value=READING)
        self.reader._glyphs = Mock(side_effect=lambda crops: [UPRIGHT] * len(crops))
        self.visual = Decision(90, 90, .9133, check=.85153)

    @staticmethod
    def margin_sample():
        page = Image.new("RGB", (1000, 1500), "white")
        draw = ImageDraw.Draw(page)
        for x in (450, 530):
            draw.rectangle((x, 1450, x+19, 1451), fill="black")
        for x in (480, 505):
            draw.rectangle((x, 1440, x+14, 1460), outline="black", width=3)
        return page

    def test_isolated_number_on_all_four_margins_is_only_a_hint(self):
        self.reader.locate.return_value = []
        page = self.margin_sample()
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                self.reader._read.side_effect = [(("32", .99), ("23", .56))] * 2 + [
                    (("-32-", .85), ("-22-", .62))]
                evidence = self.reader(page.rotate(angle, expand=True))
                self.assertEqual((evidence["kind"], evidence["angle"]), ("folio", angle))
                result = reconcile(Decision(0, 0, .5, True), evidence)
                self.assertEqual(result.angle, 0)
                self.assertEqual(result.review, bool(angle))

    def test_margin_requires_whitespace_dashes_and_matching_numbers(self):
        page = self.margin_sample()
        for change in ("missing", "panel"):
            altered = page.copy()
            draw = ImageDraw.Draw(altered)
            if change == "missing":
                draw.rectangle((450, 1450, 469, 1451), fill="white")
            else:
                draw.line((400, 1437, 650, 1437), fill="black", width=2)
            self.assertIsNone(self.reader._band_folio(altered))
        self.reader._read.assert_not_called()
        pair = (("32", .98), ("23", .50))
        for last in ("32", "-31-"):
            self.reader._read.side_effect = [pair, pair, ((last, .94), ("?", .32))]
            self.assertIsNone(self.reader._band_folio(page))
        self.reader._read.side_effect = [pair, (("32", .99), ("23", .98)), (("-32-", .95), ("?", .3))]
        self.assertIsNone(self.reader._band_folio(page))

    def test_accept_only_whole_positive_page_numbers(self):
        for text in ("-140-", " − １ ４ ０ − ", "—140—", "ー140ー", "–140–"):
            self.assertEqual(_read_number(text), ("140", True))
        self.assertEqual(_read_number(" 42 "), ("42", False))
        for text in ("", "—", "0", "-000-", "12345", "1-40", "140頁", "P140", "14O"):
            self.assertIsNone(_read_number(text), text)

    def test_credit_lines_require_two_stable_distinct_and_separated_words(self):
        first = (15, 45, 315, 95)
        last = (110, 1300, 510, 1450)
        name = (("MIRA LEE", .99), ("II", .32))
        work = (("DAWN", .98), ("N", .35))
        reverse = (("DAWN", .98), ("NWAD", .94))
        for box, reads, expected in [
                (last, [name, name, work, work], "credits"),
                (last, [name, name, name, name], None),
                (last, [name, name, work, reverse], None),
                ((340, 53, 512, 103), [name, name, work, work], None)]:
            self.reader._read.side_effect = reads
            self.assertEqual(upright_print(self.reader, self.page, [first, box], self.visual), expected)

    @patch("comicfix.lettering._band_candidates")
    def test_one_digit_needs_bottom_edge_two_reads_and_independent_upright_votes(self, bands):
        band = (0, np.zeros((20, 64), dtype=np.uint8), 20, 44)
        other = (180, *band[1:])
        one = (("8", .99), ("8", .99))
        good = Decision(0, 0, .55, True, document=(.34, .25, .24, .17))
        bad = Decision(0, 0, .55, True, document=(.21, .24, .31, .24))
        for region, visual, expected in [([band], good, "footer"), ([other], good, None),
                                         ([band, other], good, None), ([band], bad, None)]:
            bands.return_value = region
            self.reader._read.side_effect = [one, one]
            self.assertEqual(upright_print(self.reader, self.page, [], visual), expected)
        bands.return_value = [band]
        self.reader._read.side_effect = [one, (("3", .99), ("", .2))]
        self.assertIsNone(upright_print(self.reader, self.page, [], good))

    def test_four_edges_and_invalid_geometry(self):
        for box, angle in (((460, 1360, 540, 1390), 0), ((460, 10, 540, 40), 180),
                           ((960, 660, 990, 740), 90), ((10, 660, 40, 740), 270),
                           ((15, 1360, 95, 1390), 0)):
            self.assertEqual(_footer_angle(box, (1000, 1400)), angle)
        for box in ((460, 660, 540, 690), (210, 1360, 290, 1390),
                    (480, 1350, 520, 1390), (370, 1350, 630, 1390)):
            self.assertIsNone(_footer_angle(box, (1000, 1400)))

    def test_one_upright_number_stops_visual_rotation_and_stale_epub_hint(self):
        evidence = self.reader(self.page)
        self.assertEqual((evidence["kind"], evidence["angle"], evidence["lines"]), ("folio", 0, 1))
        sizes = {call.args[0].size for call in self.reader._read.call_args_list}
        self.assertGreaterEqual(len(sizes), 2)
        self.assert_upright(evidence)

    def assert_upright(self, evidence):
        result = reconcile(self.visual, evidence)
        self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))
        self.assertEqual(result.lettering["visual_guess"], 90)
        report = Report()
        _combine_hints(report, {"page.jpg": (result, SIZE)}, earlier=10)
        self.assertFalse(report.turned or report.review)

    def test_single_low_or_inconsistent_reads_cannot_decide(self):
        weak = (("-140-", .73), ("?", .1))
        moderate = (("-140-", .89), ("?", .1))
        tied = (("-140-", .98), ("041", .93))
        same_number = (("-140-", .98), ("140", .22))
        other_number = (("-141-", .99), ("?", .12))
        one_digit = (("7", .99), ("?", .1))
        for reads in ([READING] + [weak] * 4, [moderate] * 5, [tied] * 5, [same_number] * 5,
                      [READING, other_number] + [READING] * 3, [one_digit] * 5):
            with self.subTest(reads=reads):
                self.reader._read = Mock(side_effect=reads)
                self.assertIsNone(self.reader._folio(self.page, BOX, 0))
        self.reader._glyphs.assert_not_called()

    def test_center_number_does_not_count_as_a_footer(self):
        self.reader.locate.return_value = [(493, 715, 576, 752)]
        self.reader._folio = Mock()
        self.assertIsNone(self.reader(self.page))
        self.reader._folio.assert_not_called()

    def test_tight_crop_can_be_ambiguous_without_losing_the_page_number(self):
        self.reader._read.side_effect = [
            (("-32-", .88), ("32-", .74)),  # 正反同号，不计入证据
            (("-32-", .88), ("-22-", .55)),
            (("-32-", .95), ("-22-", .71)),
        ]
        result = self.reader(self.page)
        self.assertEqual((result["kind"], result["chars"]), ("folio", 2))
        self.assert_upright(result)
        widths = [call.args[0].width for call in self.reader._read.call_args_list]
        self.assertLess(widths[1] - widths[0], widths[2] - widths[1])
        self.assertEqual(len(self.reader._glyphs.call_args.args[0]), 2)

    def test_joined_title_lines_with_first_character_separate(self):
        # 首列、两行和中间的细桥模拟文字检测器的连通区域，复用同一次定位。
        heatmap = np.zeros((500, 360), dtype=np.float32)
        heatmap[399:449, 174:189] = .95
        heatmap[395:413, 205:300] = .95
        heatmap[435:453, 205:300] = .95
        heatmap[410:440, 230:232] = .95
        headings = []
        _boxes(heatmap, (360, 500), headings)
        box, = headings
        self.assertLess(box[0], 174)
        self.assertLess(box[3], 435)
        self.reader._read.return_value = (("第十七回", .993), ("回十十年", .867))
        evidence = self.reader._heading(Image.new("RGB", (360, 500)), box)
        self.assert_upright(evidence)
        self.reader._read.return_value = (("第十七回", .993), ("第十二回", .87))
        self.assertIsNone(self.reader._heading(Image.new("RGB", (360, 500)), box))
        self.reader._read.return_value = (("第十七回", .993), ("回十十年", .95))
        self.assertIsNone(self.reader._heading(Image.new("RGB", (360, 500)), box))

    def test_unreliable_glyph_direction_blocks_number(self):
        for votes in (np.tile([.64, .12, .12, .12], (4, 1)),
                      np.tile([.04, .91, .03, .02], (4, 1))):
            self.reader._glyphs = Mock(return_value=[UPRIGHT, votes])
            self.assertIsNone(self.reader._folio(self.page, BOX, 0))

    def test_sideways_number_alone_cannot_trigger_a_write(self):
        self.reader.locate.return_value = [(15, 750, 45, 830)]
        evidence = self.reader(self.page)
        self.assertEqual(evidence["angle"], 270)
        for visual in (self.visual, Decision(0, 270, .62, True)):
            result = reconcile(visual, evidence)
            self.assertEqual((result.angle, result.guess, result.review), (0, 270, True))
            report = Report(review={"p.jpg": {"angle": 0}})
            _combine_hints(report, {"p.jpg": (result, SIZE)}, earlier=10)
            self.assertFalse(report.turned)
            self.assertIn("p.jpg", report.review)

    def test_conflict_between_text_and_page_number_goes_to_review(self):
        self.reader.lines = Mock(return_value=[Line(90, 8, .99, .5, .98)] * 2)
        evidence = self.reader(self.page)
        self.assertEqual(evidence["kind"], "conflict")
        result = reconcile(self.visual, evidence)
        self.assertEqual((result.angle, result.guess, result.review), (0, 0, True))

    def test_upright_heading_protects_chapter_with_no_dialogue(self):
        self.reader.locate.return_value = [(390, 1320, 670, 1370)]
        for text in ("PART 2", "第四回", "第 １２ 章"):
            self.reader._read.return_value = ((text, .99), ("?", .18))
            evidence = self.reader(self.page)
            self.assertEqual(evidence["kind"], "heading")
            self.assert_upright(evidence)
        self.reader._read.side_effect = [(("PART 2", .99), ("?", .1)), (("PART 3", .99), ("?", .1))]
        self.assertIsNone(self.reader._heading(self.page, self.reader.locate.return_value[0]))

    def test_short_dialogue_needs_repeated_reading_and_upright_glyphs(self):
        self.reader.locate.return_value = [(430, 760, 480, 892)]
        pair = (("別動！", .97), ("?", .33))
        self.reader._read.return_value = pair
        evidence = self.reader(self.page)
        self.assertEqual(evidence["kind"], "short")
        self.assert_upright(evidence)
        self.assertEqual(self.reader._glyphs.call_count, 2)
        self.reader._read.side_effect = [pair, (("不要！", .98), ("?", .22))]
        self.assertIsNone(self.reader(self.page))
        self.reader._read.side_effect = [pair, pair]
        self.reader._glyphs.side_effect = [[UPRIGHT], [np.roll(UPRIGHT, 2, axis=1)]]
        self.assertIsNone(self.reader(self.page))

    def test_single_or_repeated_character_cannot_override(self):
        self.reader.locate.return_value = [(430, 760, 480, 892)]
        for text in ("啊", "呀呀", "！！", "-140-"):
            self.reader._read.return_value = ((text, .99), ("?", .14))
            self.assertIsNone(self.reader(self.page))

    def test_three_moderate_scores_require_decorated_number_and_strong_glyphs(self):
        self.reader._read.return_value = (("-225-", .92), ("25", .6))
        self.assert_upright(self.reader(self.page))
        self.reader._read.return_value = (("225", .92), ("25", .6))
        self.assertIsNone(self.reader(self.page))
        self.reader._read.return_value = (("-225-", .92), ("25", .6))
        self.reader._glyphs.side_effect = lambda crops: [np.tile([.75, .10, .10, .05], (4, 1))] * len(crops)
        self.assertIsNone(self.reader(self.page))

    @skipUnless(DOC_MODEL.is_file() and all((HOME / "models" / n).is_file() for n in SOURCES),
                "未安装本地漫画 OCR 模型")
    def test_real_ocr_reads_the_only_printed_line(self):
        # 仅模拟整图误判。定位、两种视野读数和字形复核均走本地模型。
        import onnxruntime as ort
        detector = Detector.__new__(Detector)
        detector.visual = Mock(return_value=self.visual)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        doc = ort.InferenceSession(str(DOC_MODEL), options, providers=["CPUExecutionProvider"])
        detector.reader = TextReader(doc)
        result = detector(self.page)
        self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))
        self.assertEqual(result.lettering["kind"], "folio")
        self.assertEqual(result.lettering["chars"], 3)
