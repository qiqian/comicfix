"""使用合成字格和模拟模型，验证正读成立时不再倒读。"""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw

from comicfix.lettering import TextReader
from comicfix.vision import Decision, Detector


class ForwardTextTest(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (500, 700), "white")
        self.page.info["_comic_regular"] = True
        draw = ImageDraw.Draw(self.page)
        self.boxes = [(x, 100, x+32, 220) for x in (100, 200, 300)]
        for x, y, _, _ in self.boxes:
            for offset in range(0, 120, 30):
                draw.rectangle((x+8, y+offset+5, x+23, y+offset+24), fill="black")
        self.reader = TextReader.__new__(TextReader)
        self.reader.locate = Mock(return_value=self.boxes)
        self.reader._glyphs = Mock(return_value=[self.votes(0)] * 3)
        self.reader._read = Mock()
        self.detector = Detector.__new__(Detector)
        self.detector.visual = Mock(return_value=Decision(180, 180, .95))
        self.detector.reader = self.reader

    @staticmethod
    def votes(angle):
        return np.tile(np.eye(4)[(-angle//90) % 4], (4, 1))

    def test_two_clear_lines_exclude_inversion_and_stop_early(self):
        self.reader._read.side_effect = [[("你好世界", .98)], [("天气很好", .96)]]
        result = self.detector(self.page)
        self.assertEqual((result.angle, result.guess, result.review), (0, 0, False))
        self.assertEqual(result.lettering["chars"], 8)
        self.assertNotIn("你好", str(result.lettering))
        self.reader.locate.assert_called_once()
        self.assertEqual(self.reader._read.call_count, 2)
        self.assertTrue(all(c.kwargs == {"forward_only": True} for c in self.reader._read.call_args_list))

    def test_genuinely_rotated_pages_still_get_checked(self):
        for angle in (90, 180, 270):
            with self.subTest(angle=angle):
                self.detector.visual.return_value = Decision(angle, angle, .95)
                self.reader._glyphs.return_value = [self.votes(angle)] * 3
                pair = [("文字方向", .98), ("?", .40)]
                self.reader._read.return_value = pair[::-1] if angle in (90, 180) else pair
                result = self.detector(self.page)
                self.assertEqual((result.angle, result.guess, result.review), (angle, angle, False))
                self.assertTrue(all(not c.kwargs for c in self.reader._read.call_args_list))

    def test_uncertain_read_reverts_to_full_verification(self):
        pair = [("普通文字", .99), ("其他文字", .94)]
        self.reader._read.side_effect = [[("你好世界", .98)], [("天气很好", .87)]] + [pair]*3
        self.assertFalse(self.reader.lines(self.page, self.boxes))
        self.assertEqual(self.reader._read.call_count, 5)

    def test_conflicting_glyphs_and_swapped_layout_do_not_take_shortcut(self):
        self.reader._read.return_value = [("普通文字", .99), ("?", .1)]
        for swapped, angle in ((False, 180), (False, 90), (True, 0)):
            with self.subTest(swapped=swapped, angle=angle):
                self.page.info["_comic_swapped"] = swapped
                self.reader._glyphs.return_value = [self.votes(0)] * 2 + [self.votes(angle)]
                self.reader.lines(self.page, self.boxes)
                self.assertTrue(all(not c.kwargs for c in self.reader._read.call_args_list))

    def test_clear_visual_keep_does_not_start_ocr(self):
        self.detector.visual.return_value = Decision(0, 0, .98, document=(.93, .02, .03, .02))
        self.assertFalse(self.detector(self.page).review)
        self.reader.locate.assert_not_called()
        self.reader._read.assert_not_called()
