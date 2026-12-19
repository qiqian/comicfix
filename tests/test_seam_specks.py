"""用合成像素验证接缝白边里的污点：孤立的浅色污点可以越过，像笔迹的墨块一律保留。"""
from contextlib import contextmanager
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


# 对页透印的灰斑铺满白边的每一列深度，找不到一行空白的纸。
SMUDGES = [(100 + 115 * i, 5 * i % 70, 12, 14, 150 + 4 * (i % 5)) for i in range(20)]


def cut_edge(rgb):
    # 纸的切边在最外两行留下一串深色碎点。
    for y in range(40, LENGTH, 83):
        rgb[y:y + 4, :2] = 130


def core(rgb):
    # 灰斑中心偶有几个黑点。
    rgb[1255:1258, 56:59] = 40


def pair_of(first, second, vertical):
    # 两页各用自己的像素，第一页同样镜像到接缝另一侧。
    if vertical:
        first, second = first.transpose(1, 0, 2), second.transpose(1, 0, 2)
        pair = first[::-1], second
    else:
        pair = first[:, ::-1], second
    return [Image.fromarray(np.ascontiguousarray(a)) for a in pair]


# 装订孔穿透两页，比普通污点大、深，中心透出几个黑点。单页规则不敢越过。
HOLES = [(600, 30, 30, 30, 120), (1800, 34, 30, 30, 120)]


def holes(along=0, depth=0, value=None):
    def draw(rgb):
        for top, left, high, wide, gray in HOLES:
            top, left = top + along, left + depth
            blob(rgb, top, left, high, wide, value or gray)
            rgb[top + 14:top + 16, left + 14:left + 16] = 40
    return draw


def frame(rgb):
    # 跨过接缝的分格框线。
    rgb[1200:1203, :ART] = 30


def thick_rim(rows):
    # 扫描仪在页首留下几行厚的灰边，内侧一行模糊，再往里有几粒连着它的浅灰杂点。
    def draw(rgb):
        rgb[:rows, :ART] = 170
        rgb[rows, :ART:2] = 200
        for y in range(rows + 1, rows + 16, 2):
            rgb[y, 3 + y % 5] = 225
    return draw


def torn(value=150, flip=False, slope=-.15, seam=0):
    # 缝边的页角撕掉后，断口的灰影从缝边斜着连到页端，页端另有两行扫描灰边。
    def draw(rgb):
        view = rgb[::-1] if flip else rgb
        for y in range(70):
            edge = seam + int(24 + slope * y)
            view[y, max(seam, edge - 8):edge] = value
            view[y, seam:max(seam, edge - 8):3] = 224
        view[68:70, seam:seam + 24 + int(slope * 70)] = value
        view[:2, :ART] = 180
    return draw


def light_line(rgb):
    # 从画面斜伸向接缝的浅灰细线，只比纸稍暗，像速度线变淡的末端。
    for x in range(40, ART + 1):
        rgb[1200 + x:1202 + x, x:x + 2] = 210


def light_hatch(rgb):
    # 从第 50 列连到画面的六条 1 像素宽浅灰排线，彼此相隔 12 像素。
    for i in range(6):
        for x in range(50, ART + 1):
            rgb[1100 + 12 * i + (x - 50) // 4, x] = 200


def faint_tip(rgb):
    # 画面边上 17 像素长的一段灰线，离画面隔 3 像素，像细线印淡后只剩的笔尖末端。
    rgb[1400:1402, ART - 20:ART - 3] = 170


def late(rgb):
    # 画面在可裁上限之后才开始。
    rgb[:, ART:LATE] = 255


# 纸宽 600 时可裁上限是 150。
LATE = 152


def old_rule(ink, cut, *args):
    return cut


@contextmanager
def old_rules():
    # 越过污点的规则和按齐边裁都不用，即原来的结果。
    with (patch("comicfix.spread._skip_specks", old_rule), patch("comicfix.spread._grey_margin", old_rule),
          patch("comicfix.spread.find_edge", return_value=None)):
        yield


class SeamSpeckTests(TestCase):
    def each(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                yield vertical

    def test_skip_faint_specks_and_page_rim(self):
        for vertical in self.each():
            for marks in ((), (rim,)):
                pair = images(page(*marks), vertical)
                with old_rules():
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
                with old_rules():
                    before = spread._join_edges(pair, vertical)[0]
                after = spread._join_edges(pair, vertical)[0]
                self.assertTrue(all(a >= b for a, b in zip(after, before)), (before, after))

    def test_skip_grey_set_off_without_blank_paper(self):
        for vertical in self.each():
            pair = images(page(cut_edge, core, specks=SMUDGES), vertical)
            with old_rules():
                self.assertEqual(spread._join_edges(pair, vertical), ([0, 0], [], False))
            self.assertEqual(spread._join_edges(pair, vertical), ([ART, ART], [], False))
            # 灰斑之间夹着像笔迹的墨块时，不越过它。
            for name, (marks, depth) in ART_MARKS.items():
                with self.subTest(name):
                    rgb = page(cut_edge, core, *marks, specks=SMUDGES)
                    trim = spread._join_edges(images(rgb, vertical), vertical)[0]
                    self.assertLessEqual(max(trim), depth)

    def test_skip_binding_holes_seen_on_both_pages(self):
        for vertical in self.each():
            # 对页同一位置也有，两对的错位和深度差一致，是装订孔。
            pair = pair_of(page(holes()), page(holes(9, 2)), vertical)
            with patch("comicfix.spread._set_off", lambda strips, previous: [None, None]):
                self.assertEqual(spread._join_edges(pair, vertical), ([30, 32], [], False))
            self.assertEqual(spread._join_edges(pair, vertical), ([ART, ART], [], False))
            # 只有一页有的同样灰团仍保留。
            pair = pair_of(page(holes()), page(), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([30, ART], [], False))
            # 两页对称的画面不是透印：与画面一样黑的墨块、跨过接缝的框线都保留。
            pair = pair_of(page(holes(value=30)), page(holes(9, 2, value=30)), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([30, 32], [], False))
            pair = pair_of(page(holes(), frame), page(holes(9, 2), frame), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([0, 0], [], False))

    def test_skip_thick_scanner_rim_at_page_end(self):
        for vertical in self.each():
            pair = images(page(thick_rim(5), specks=()), vertical)
            with patch("comicfix.spread._end_rims", lambda light, rgb: []):
                self.assertEqual(spread._join_edges(pair, vertical), ([3, 3], [], False))
            self.assertEqual(spread._join_edges(pair, vertical), ([ART, ART], [], False))
            # 更厚的灰带可能是画面，保留。
            pair = images(page(thick_rim(12), specks=()), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([0, 0], [], False))

    def test_skip_torn_page_corner_beside_binding_holes(self):
        for vertical in self.each():
            for flip in (False, True):
                # 装订孔证明白边是扫描的纸，缝边撕掉的页角和断口的灰影都不是画面。
                pair = pair_of(page(holes()), page(holes(9, 2), torn(flip=flip)), vertical)
                self.assertEqual(spread._join_edges(pair, vertical), ([ART, ART], [], False))
                with patch("comicfix.spread._torn_corner", lambda ink, light, colored: np.zeros_like(ink)):
                    self.assertEqual(spread._join_edges(pair, vertical)[0][1], 0)
            # 没有装订孔印证时仍保留。
            pair = pair_of(page(specks=()), page(torn(), specks=()), vertical)
            self.assertEqual(spread._join_edges(pair, vertical)[0][1], 0)
            # 与画面一样黑、彩色、越靠页端越窄，或没贴着缝边的，都可能是画面。
            for mark in (torn(30), torn((220, 120, 120)), torn(slope=.5)):
                pair = pair_of(page(holes()), page(holes(9, 2), mark), vertical)
                self.assertEqual(spread._join_edges(pair, vertical)[0][1], 0)
            # 断口以外的页角里有彩色时也保留。
            pair = pair_of(page(holes()), page(holes(9, 2), torn(), (20, 4, 10, 8, (220, 30, 30))), vertical)
            self.assertEqual(spread._join_edges(pair, vertical)[0][1], 0)
            pair = pair_of(page(holes()), page(holes(9, 2), torn(seam=20)), vertical)
            self.assertLessEqual(spread._join_edges(pair, vertical)[0][1], 20)

    def test_keep_light_lines_when_paper_texture_is_dropped(self):
        for vertical in self.each():
            # 两页互证出装订孔后，浅色纸纹可以去掉，但浅灰的细线仍是画面。
            pair = pair_of(page(holes()), page(holes(9, 2), light_line), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([ART, 40], [], False))
            # 只有页端几行厚的扫描灰边时也一样。
            pair = images(page(thick_rim(5), light_line, specks=()), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([40, 40], [], False))
            # 成排挨着的浅灰排线不当作纸纹。
            pair = pair_of(page(holes()), page(holes(9, 2), light_hatch), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([ART, 50], [], False))
            # 只剩十几像素、还没连到画面的笔尖末端也一样。
            pair = pair_of(page(holes()), page(holes(9, 2), faint_tip), vertical)
            self.assertEqual(spread._join_edges(pair, vertical), ([ART, ART - 20], [], False))

    def test_skipping_to_limit_never_cuts_less_than_one_page_alone(self):
        for vertical in self.each():
            # 越过互证的装订孔会裁到可裁上限而作废，这时保留单页规则越过浅色污点的结果。
            pair = pair_of(page(holes(), late), page(holes(9, 2), late), vertical)
            with patch("comicfix.spread._set_off", lambda strips, previous: [None, None]):
                alone = spread._join_edges(pair, vertical)[0]
            self.assertEqual(alone, [30, 32])
            self.assertEqual(spread._join_edges(pair, vertical), (alone, [], False))
