"""极简白底卷名页，仅测试原向证据。"""

from unittest import TestCase
from unittest.mock import Mock

from PIL import Image, ImageDraw, ImageFont

from comicfix.lettering import upright_volume


class VolumeTextTests(TestCase):
    def setUp(self):
        self.page = Image.new("RGB", (600, 920), "white")
        draw = ImageDraw.Draw(self.page)
        self.boxes = []
        for text, size, y in (("FIREBIRD", 64, 746), ("Vol.12", 48, 813)):
            font = ImageFont.load_default(size=size)
            draw.text((550, y), text, font=font, fill="black", anchor="rt")
            self.boxes.append(draw.textbbox((550, y), text, font=font, anchor="rt"))
        self.reader = Mock()
        self.title = [("FIREBIRD", .998), ("BEI", .55)]
        self.volume = [("Vol. 12", .99), ("Z1O", .69)]
        self.reader._read.side_effect = [self.title, self.title, self.volume, self.volume]

    def test_missing_volume_box_is_recovered_from_ink(self):
        original = self.page.tobytes()
        self.assertTrue(upright_volume(self.reader, self.page, self.boxes[:1]))
        self.assertEqual(self.reader._read.call_count, 4)
        self.assertEqual(original, self.page.tobytes())

    def test_varied_name_and_volume_format(self):
        for text in ("Vol.1", "Volume 253", "Ｖｏｌ．７"):
            title = [("North Wind", .99), ("EF", .65)]
            vol = [(text, .99), ("", 0)]
            self.reader._read.side_effect = [title, title, vol, vol]
            self.assertTrue(upright_volume(self.reader, self.page, self.boxes))

    def test_rotated_titles_do_not_protect_wrong_orientation(self):
        for angle in (90, 180, 270):
            with self.page.rotate(angle, expand=True) as rotated:
                self.assertFalse(upright_volume(self.reader, rotated, self.boxes))
        self.reader._read.assert_not_called()

    def test_only_blank_two_line_layout_can_qualify(self):
        for rectangle in ((100, 216, 188, 230), (30, 10, 580, 680)):
            panel = self.page.copy()
            ImageDraw.Draw(panel).rectangle(rectangle, outline="black", width=3)
            self.assertFalse(upright_volume(self.reader, panel, self.boxes))
        self.assertFalse(upright_volume(self.reader, self.page, []))
        self.reader._read.assert_not_called()

    def test_opposing_readings_or_unstable_number_are_rejected(self):
        for last in (self.volume[::-1], [("Vol.12", .99), ("Vol.21", .57)],
                     [("Vol.12", .99), ("X", .98)], [("Vol.13", .99), ("", 0)],
                     [("Vol.12", .68), ("", 0)]):
            self.reader._read.side_effect = [self.title, self.title, self.volume, last]
            self.assertFalse(upright_volume(self.reader, self.page, self.boxes))
        for title in (self.title[::-1], [("FIREBIRD", .98), ("ERR", .91)],
                      [("AAAAA", .99), ("", 0)]):
            self.reader._read.side_effect = [title, title, self.volume, self.volume]
            self.assertFalse(upright_volume(self.reader, self.page, self.boxes))
        for other in ("Part 12", "Volume", "See you", "12"):
            vol = [(other, .99), ("", 0)]
            self.reader._read.side_effect = [self.title, self.title, vol, vol]
            self.assertFalse(upright_volume(self.reader, self.page, self.boxes))
