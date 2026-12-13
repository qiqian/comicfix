"""只用合成像素测试接缝灰边和黑边。"""

from unittest import TestCase

import numpy as np
from PIL import Image

from comicfix.seam_rim import black_edges, faded_edges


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
