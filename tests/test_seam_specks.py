"""用合成像素验证接缝白边里的污点：孤立的浅色污点可以越过，像笔迹的墨块一律保留。"""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from comicfix import spread

LENGTH, DEPTH, ART = 2400, 600, 90
# 扫描出的模糊灰点，最外一个贴着接缝。旧规则会停在第 0 列。
SPECKS = [(300, 4, 14, 12, 150), (700, 20, 12, 16, 170), (1100, 0, 16, 14, 160),
          (1500, 45, 12, 12, 140), (1900, 60, 14, 18, 175), (2200, 10, 10, 12, 165)]


def blob(rgb, top, left, high, wide, value):
    # 椭圆形墨块，外圈浅灰，近似扫描出的模糊边缘。value 可以是彩色。
    y, x = np.ogrid[:high, :wide]
    r = ((y - (high - 1) / 2) / (high / 2)) ** 2 + ((x - (wide - 1) / 2) / (wide / 2)) ** 2
    area = rgb[top:top + high, left:left + wide]
    area[r <= 1] = np.minimum(area[r <= 1], 215)
    area[r <= .6] = value


def page(*marks, specks=SPECKS):
    """第二页的像素：接缝在左边，第 ART 列起是画面。"""
    rgb = np.full((LENGTH, DEPTH, 3), 255, np.uint8)
    rgb[:, ART:] = 30
    for mark in [*specks, *marks]:
        if callable(mark):
            mark(rgb)
        else:
            blob(rgb, *mark)
    return rgb


def images(rgb, vertical):
    # 第一页接缝在右边，竖拼时在下边，用同样的像素镜像过去。
    if vertical:
        rgb = rgb.transpose(1, 0, 2)
        pair = rgb[::-1], rgb
    else:
        pair = rgb[:, ::-1], rgb
    return [Image.fromarray(np.ascontiguousarray(a)) for a in pair]


def tone(rgb):
    # 贴近接缝的一小片网点。
    for y in range(1200, 1260, 9):
        for x in range(20, 70, 9):
            rgb[y:y + 5, x:x + 5] = 120


def tip(rgb):
    # 从画面伸向接缝的细线。
    for x in range(30, ART + 1):
        y = 1300 + (x - 30) * 2 // 3
        rgb[y:y + 2, x] = 40


def hair(rgb):
    # 与画面不相连的细长浅线。
    rgb[1600:1602, 25:75] = 150


def sparkles(rgb):
    # 几个浅色小点聚在一起，像雪花或碎屑。
    for i in range(6):
        blob(rgb, 1650 + 16 * i, 20 + 17 * i % 55, 6, 6, 170)


def ring(rgb):
    # 印得很浅的空心圈，像句号或数字 0。
    y, x = np.ogrid[:12, :12]
    r = np.hypot(y - 5.5, x - 5.5)
    rgb[1000:1012, 40:52][(r >= 3.5) & (r <= 6)] = 150


def rim(rgb):
    # 扫描仪在页端留下的灰边，横贯整个白边。
    rgb[:3, :ART] = 200
    rgb[-3:, :ART] = 205


# 每种墨块和它离接缝最近的一列。
ART_MARKS = {
    "页码": ([(1000, 40, 16, 10, 30), (1000, 53, 16, 10, 30)], 40),
    "彩色": ([(1000, 40, 12, 12, (220, 60, 60))], 40),
    "空心圈": ([ring], 40),
    "网点": ([tone], 20),
    "笔尖": ([tip], 30),
    "细线": ([hair], 25),
    "雪花": ([sparkles], 20),
    "一行浅字": ([(1700, 30, 14, 10, 150), (1700, 44, 14, 10, 150), (1700, 58, 14, 10, 150)], 30),
}


def old_rule(ink, cut, *args):
    return cut


class SeamSpeckTests(TestCase):
    def each(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                yield vertical

    def test_skip_faint_specks_and_page_rim(self):
        for vertical in self.each():
            for marks in ((), (rim,)):
                pair = images(page(*marks), vertical)
                with patch("comicfix.spread._skip_specks", old_rule):
                    self.assertEqual(spread._join_edges(pair, vertical), ([0, 0], [], False))
                self.assertEqual(spread._plan(pair, vertical), ([ART, ART], []))
                self.assertEqual(spread._join_edges(pair, vertical), ([ART, ART], [], False))

    def test_keep_marks_that_look_like_art(self):
        for vertical in self.each():
            for name, (marks, depth) in ART_MARKS.items():
                with self.subTest(name):
                    trim, bands = spread._plan(images(page(*marks), vertical), vertical)
                    self.assertFalse(bands)
                    self.assertEqual(trim, [depth, depth])

    def test_never_cut_less_than_before(self):
        cases = [page(*marks) for marks, _ in ART_MARKS.values()]
        cases += [page(specks=SPECKS[:k]) for k in range(len(SPECKS))]
        cases.append(page((300, 82, 10, 10, 150)))  # 紧挨画面的污点一起保留
        for vertical in self.each():
            for rgb in cases:
                pair = images(rgb, vertical)
                with patch("comicfix.spread._skip_specks", old_rule):
                    before = spread._join_edges(pair, vertical)[0]
                after = spread._join_edges(pair, vertical)[0]
                self.assertTrue(all(a >= b for a, b in zip(after, before)), (before, after))
