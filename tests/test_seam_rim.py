"""只用合成像素测试接缝灰边和黑边。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from comicfix.seam_rim import black_edges, clear_rim, faded_edges
from comicfix.spread import _join_edges


def sample(first, length=None):
    # 两张图高度相差一像素，内侧约四成是黑色画线。外沿是两种不同浓度的白纸混色。
    slope, offset, floor, noise = (.305, 177, 170, 18) if first else (.206, 202, 193, 16)
    length = length or (1951 if first else 1950)
    rng = np.random.default_rng(length)
    dark = np.repeat(rng.random((length + 4) // 5), 5)[:length] < (.39 if first else .36)
    inner = np.where(dark, rng.integers(0, 75, length), rng.integers(247, 256, length))
    jitter = np.random.default_rng(length + 1).normal(0, np.where(dark, noise, 4))
    edge = np.maximum(inner - 15, (slope * inner + offset + jitter).round().clip(floor, 255))
    edge[0], inner[0] = 230, 250  # 孤立浅灰噪声
    gray = np.tile(inner[:, None], (1, 24)).astype("uint8")
    gray[:, -1 if first else 0] = edge
    return Image.fromarray(gray).convert("RGB")


class SeamRimTests(TestCase):
    def check_pair(self, pages, expected):
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                turned = [page.rotate(-angle, expand=True) for page in pages]
                if angle >= 180:
                    turned.reverse()
                self.assertIs(faded_edges(turned, bool(angle % 180)), expected)

    def test_different_fades_and_unequal_lengths(self):
        self.check_pair((sample(True), sample(False)), True)

    def test_one_sided_or_wrong_edges(self):
        left, right = sample(True), sample(False)
        self.check_pair((left, right.transpose(Image.Transpose.FLIP_LEFT_RIGHT)), False)
        self.check_pair((right, left), False)
        self.check_pair((left, sample(False, 1600)), False)
        self.check_pair((sample(True, 150), sample(False, 150)), False)

    def test_protect_ink_or_tint_on_either_edge(self):
        for i in (0, 1):
            for pixel in ((0, 0, 0), (170, 170, 170), (255, 248, 220)):
                with self.subTest(side=i, pixel=pixel):
                    pages = sample(True), sample(False)
                    x = 0 if i else pages[i].width - 1
                    pages[i].putpixel((x, 0), pixel)
                    self.assertIs(faded_edges(pages, False), False)
            pages = sample(True), sample(False)
            x = 0 if i else pages[i].width - 1
            pages[i].putpixel((x, 1), (230,) * 3)
            pages[i].putpixel((1 if i else x - 1, 1), (250,) * 3)
            self.assertIs(faded_edges(pages, False), False)

    def test_reject_flat_tone_gradient_and_independent_texture(self):
        left = sample(True)
        gradient = np.linspace(0, 255, 1950)
        gray = np.tile(gradient[:, None], (1, 24)).astype("uint8")
        gray[:, 0] = 202 + .206 * gradient
        self.check_pair((left, Image.fromarray(gray).convert("RGB")), False)
        right = sample(False)
        right.paste((245,) * 3, (0, 0, 1, right.height))
        self.check_pair((left, right), False)
        texture = np.asarray(sample(False)).copy()
        texture[:, 0] = np.roll(texture[:, 0], 31, axis=0)
        self.check_pair((left, Image.fromarray(texture)), False)


def black_sample(first, width, length=900):
    # 接到边界的深色笔迹在浅底上延续，外侧另有近黑的整条填边。
    rng = np.random.default_rng(width)
    gray = np.full((length, 300), 240, dtype="uint8")
    for y in range(15, length, 70):
        gray[y:y+6] = 32
    gray[:, :width] = rng.integers(0, 6, (length, width))
    return Image.fromarray(gray[:, ::-1] if first else gray).convert("RGB")


class BlackEdgeTests(TestCase):
    def test_both_sides_and_quarter_turns(self):
        pair = black_sample(True, 7), black_sample(False, 13, 901)
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                pages = [p.rotate(-angle, expand=True) for p in pair]
                if angle >= 180:
                    pages.reverse()
                self.assertEqual(black_edges(pages, bool(angle % 180)),
                                 [13, 7] if angle >= 180 else [7, 13])

    def test_requires_two_borders_of_safe_width(self):
        first = black_sample(True, 5)
        self.assertEqual(black_edges((first, black_sample(False, 29)), False), [5, 29])
        for width in (0, 1, 2, 30, 35, 300):
            with self.subTest(width=width):
                self.assertEqual(black_edges((first, black_sample(False, width)), False), [0, 0])
        self.assertEqual(black_edges((first, black_sample(False, 6, 750)), False), [0, 0])
        self.assertEqual(black_edges((black_sample(False, 6), first), False), [0, 0])

    def test_never_cross_mark_or_color_inside_black(self):
        for color in [(255,) * 3, (15,) * 3, (0, 0, 8)]:
            for side in (0, 1):
                with self.subTest(color=color, side=side):
                    pages = black_sample(True, 10), black_sample(False, 10)
                    pages[side].putpixel((5 if side else 294, 450), color)
                    self.assertEqual(black_edges(pages, False), [0, 0])

    def test_require_visible_detail_against_boundary(self):
        first = black_sample(True, 5)
        for edge in (np.full(900, 255), np.linspace(0, 255, 900), np.full(900, 18)):
            right = black_sample(False, 10)
            flat = Image.fromarray(edge.astype("uint8").reshape(900, 1)).convert("RGB")
            right.paste(flat, (10, 0))
            self.assertEqual(black_edges((first, right), False), [0, 0])


def rim_sample(paper=6, length=1600):
    """左缘先是 paper 列白纸，再是成片画面。"""
    rng = np.random.default_rng(paper)
    dark = np.repeat(rng.random(length // 8), 8) < .4
    gray = np.full((length, 400), 252, dtype="uint8")
    gray[dark, paper:] = 20
    return gray


def rim(gray, cut=0, *, first=False, vertical=False):
    page = Image.fromarray(gray).convert("RGB")
    if first:
        page = page.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if vertical:
        page = page.transpose(Image.Transpose.TRANSPOSE)
    return clear_rim(page, vertical, first, cut)


class ClearRimTests(TestCase):
    def test_dust_and_faint_smudge_do_not_stop_at_paper(self):
        gray = rim_sample()
        gray[300:303, 2:4] = 90        # 小灰尘
        gray[900:940, 1:4] = 190       # 发虚的淡墨痕
        for first in (False, True):
            for vertical in (False, True):
                with self.subTest(first=first, vertical=vertical):
                    self.assertEqual(rim(gray, first=first, vertical=vertical), 6)
                    self.assertEqual(rim(gray, 2, first=first, vertical=vertical), 6)

    def test_keep_clear_strokes_and_pen_tips_in_paper(self):
        for box in ((slice(700, 712), slice(2, 4)),       # 清楚的短线
                    (slice(700, 704), slice(2, 6)),       # 从画面伸出来的笔尖
                    (slice(700, 704), slice(4, 6)),       # 只伸出两列的深色笔尖
                    (slice(700, 860), slice(2, 4))):      # 长线，再淡也不是墨点
            gray = rim_sample()
            gray[695:870, 6:] = 20 if box[1].stop == 6 else 252
            gray[box] = 60
            with self.subTest(box=box):
                self.assertLessEqual(rim(gray), box[1].start)
        gray = rim_sample()
        gray[700:860, 2:4] = 190
        self.assertLessEqual(rim(gray), 2)

    def test_keep_colored_or_deep_gray_shapes_in_paper(self):
        gray = rim_sample(20)
        self.assertEqual(rim(gray), 20)
        gray[700:704, 3:18] = 150                         # 横穿白边的浅灰细线
        self.assertLessEqual(rim(gray), 3)
        for color in ((255, 150, 180), (255, 220, 0), (150, 200, 255)):
            page = Image.fromarray(rim_sample(20)).convert("RGB")
            page.paste(color, (3, 700, 8, 740))           # 彩色花瓣之类
            with self.subTest(color=color):
                self.assertLessEqual(clear_rim(page, False, False, 0), 3)

    def test_one_pale_copy_column(self):
        gray = rim_sample(0)
        gray[:, 0] = 252 - (252 - gray[:, 1].astype(int)) * .3
        self.assertEqual(rim(gray), 1)
        gray[400:420, 0] = 0            # 这一列有自己的笔迹
        self.assertEqual(rim(gray), 0)

    def test_never_cut_into_art_tint_or_wide_paper(self):
        self.assertEqual(rim(rim_sample(0)), 0)
        self.assertEqual(rim(np.full((1600, 400), 252, "uint8")), 0)
        self.assertEqual(rim(rim_sample(60)), 0)
        toned = rim_sample()
        toned[:, :6] = 225
        self.assertEqual(rim(toned), 0)

    def test_join_only_adds_to_plain_plan_and_keeps_bands(self):
        pages = [Image.fromarray(rim_sample()).convert("RGB") for _ in range(2)]
        pages[0] = pages[0].transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        with patch("comicfix.spread._measure_edges", return_value=([2, 1], [], [2, 1], [2, 1])):
            self.assertEqual(_join_edges(pages, False), ([6, 6], [], False))
        bands = [(0, 800, 2, 1), (800, 1600, 1, 2)]
        with patch("comicfix.spread._measure_edges", return_value=([2, 2], bands, [2, 2], [2, 2])):
            self.assertEqual(_join_edges(pages, False), ([2, 2], bands, False))

    def test_black_borders_and_faded_pair_keep_their_own_result(self):
        black = black_sample(True, 8), black_sample(False, 11)
        faded = sample(True), sample(False)
        with patch("comicfix.spread._measure_edges", return_value=([0, 0], [], [0, 0], [0, 0])):
            self.assertEqual(_join_edges(black, False), ([8, 11], [], True))
            trim, bands, is_black = _join_edges(faded, False)
            self.assertTrue(min(trim) >= 1 and not bands and not is_black)
