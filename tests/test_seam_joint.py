"""用已知缺口和错位的合成页，核对位移和间距的联合估计及观感取舍。"""

from unittest import TestCase, mock

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from comicfix import seam_joint
from comicfix.seam_fit import _strip


def scene(gap, shift, slopes):
    """一组跨缝直线。第二页沿缝移动 shift 后与第一页相接，中间缺 gap 像素。"""
    y, x = np.ogrid[:1400, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + gap + 1 if i else -depth
        ink = np.zeros((1400, 120))
        for row, slope in zip(range(120, 1300, 70), slopes * 40):
            ink = np.maximum(ink, np.clip(2.1 - abs(y + i*shift - row - pos*slope), 0, 1))
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages


def families(seed):
    """几组斜率不同、条数不等的跨缝直线，长度、间距和错位随机。返回两页、间距、错位和各线斜率。"""
    rs = np.random.RandomState(seed)
    k = rs.randint(2, 5)
    while True:
        family = rs.uniform(-1.4, 1.4, k)
        if np.min(np.diff(np.sort(family))) > .25:
            break
    share = rs.dirichlet(np.ones(k))
    length = int(rs.randint(600, 1600))
    count = int(length // rs.uniform(40, 90))
    rows = rs.uniform(60, length - 60, count)
    slopes = rs.choice(family, count, p=share)
    gap, shift = int(rs.randint(20, 45)), int(rs.randint(-10, 11))
    width = rs.uniform(1.5, 3)
    y, x = np.ogrid[:length, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + gap + 1 if i else -depth
        ink = np.zeros((length, 120))
        for row, slope in zip(rows, slopes):
            ink = np.maximum(ink, np.clip(width - abs(y + i*shift - row - pos*slope), 0, 1))
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages, gap, shift, slopes


def blobs(gap, sigma, seed=1):
    """不规则色块。从一整张图中间抽掉 gap 像素宽的一条，左右两边作为两页。"""
    field = gaussian_filter(np.random.RandomState(seed).randn(1500, 800 + gap), sigma)
    pixels = np.rint(235 - 200*(field > .6*field.std())).astype("uint8")
    return [Image.fromarray(pixels[50:1450, :400]).convert("RGB"),
            Image.fromarray(pixels[50:1450, 400 + gap:]).convert("RGB")]


def tone(step, degrees, hatch=False):
    """整张斜置的网点（或两组交叉排线）从中间齐切成两页，缝处本来连续。"""
    y, x = np.mgrid[:1400, :800].astype(np.float32)
    turn = np.radians(degrees)
    u, v = np.cos(turn)*x - np.sin(turn)*y, np.sin(turn)*x + np.cos(turn)*y
    ink = ((u % step < 1.2) | ((u + v) % step < 1.2)) if hatch else (u % step < step/2) & (v % step < step/2)
    pixels = np.where(ink, 40, 230).astype("uint8")
    return [Image.fromarray(pixels[:, :400]).convert("RGB"), Image.fromarray(pixels[:, 400:]).convert("RGB")]


def estimate(pages, suggestion=(0, 0), max_gap=96, flipped=False):
    if flipped:
        # 纵拼：整体右转 90°，第一页在上。
        pages = [p.rotate(-90, expand=True) for p in pages]
    return seam_joint.choose_joint(pages, flipped, [0, 0], suggestion, max_gap)


class JointTests(TestCase):
    def test_lines_of_different_slopes_fix_offset_and_gap(self):
        for slopes in ([.9, -.5, .3], [.6, -.6], [1.2, -.4]):
            for gap, shift in ((24, 0), (18, 6), (12, -9)):
                for flipped in (False, True):
                    with self.subTest(slopes=slopes, gap=gap, shift=shift, flipped=flipped):
                        offset, found = estimate(scene(gap, shift, slopes), flipped=flipped)
                        self.assertLessEqual(abs(found - gap), 2)
                        self.assertLessEqual(abs(offset - (-shift if flipped else shift)), 2)

    def test_lines_of_different_slopes_keep_wide_gaps(self):
        # 缺口较宽时沿某一族线换成小间距，其余斜率的线会错开好几像素，应保留已定出的组合。
        for slopes in ([.9, -.5, .3], [.6, -.6], [1.2, -.4], [.9, -.5]):
            for gap, shift in ((30, 0), (35, 3), (40, -6), (44, 0)):
                with self.subTest(slopes=slopes, gap=gap, shift=shift):
                    offset, found = estimate(scene(gap, shift, slopes))
                    self.assertLessEqual(abs(found - gap), 2)
                    self.assertLessEqual(abs(offset - shift), 2)

    def test_unequal_slope_families_are_not_traded_for_a_narrower_gap(self):
        # 某组斜率的线条数较少时，也不能为少留缝让这组线整组错开。
        for seed in (18, 23, 85, 97):
            with self.subTest(seed=seed):
                pages, gap, shift, slopes = families(seed)
                offset, found = estimate(pages)
                for slope in set(slopes):
                    self.assertLessEqual(abs((gap - found)*slope - shift + offset), 3, (offset, found))

    def test_single_slope_trades_offset_for_a_narrower_gap(self):
        # 只有一种斜率时，缺 24 像素可以全靠间距，也可以多移位少留缝。两者相当处最不显眼。
        for slope in (.5, -.5):
            with self.subTest(slope=slope):
                offset, gap = estimate(scene(24, 0, [slope]))
                self.assertTrue(5 <= gap <= 12, gap)
                self.assertTrue(5 <= abs(offset) <= 12, offset)
                self.assertLessEqual(abs(offset - slope*(gap - 24)), 2)

    def test_lines_across_the_seam_only_shift(self):
        self.assertEqual(estimate(scene(0, 15, [0., .05])), (15, 0))

    def test_keeps_continuous_blank_short_or_capped_suggestions(self):
        lines = scene(24, 0, [.9, -.5, .3])
        self.assertIsNone(estimate(scene(0, 0, [.9, -.5, .3])))
        self.assertIsNone(estimate([Image.new("RGB", (120, 1400), "white")] * 2))
        # 页太短、两页沿缝长度相差太多或可加间距不足时不判断。
        self.assertIsNone(estimate([p.crop((0, 0, 120, 150)) for p in lines]))
        self.assertIsNone(estimate([lines[0].crop((0, 500, 120, 800)), lines[1]]))
        # 最可信的间距超出可加范围时，不改用只对上部分线条的次优组合。
        for limit in (0, 3, 20):
            with self.subTest(limit=limit):
                self.assertIsNone(estimate(lines, max_gap=limit))

    def test_lines_that_join_only_beyond_the_range_give_no_decision(self):
        # 真实间距超出可加范围时，范围内每种斜率的线各在不同位移处接上，任选一处都会让其余的线断开。
        for gap, slopes in ((50, [.6, -.6]), (55, [.9, -.5, .3]), (70, [.6, -.6]), (90, [.9, -.5, .3])):
            with self.subTest(gap=gap, slopes=slopes):
                self.assertIsNone(estimate(scene(gap, 0, slopes)))

    def test_periodic_tone_cut_at_the_seam_gives_no_decision(self):
        # 周期重复的网点和排线错开整数个周期也能接上，计票不能区分原位和错开后的位置。
        for step, degrees, hatch in ((7, 15, False), (8, 30, True), (8, 60, True)):
            with self.subTest(step=step, degrees=degrees, hatch=hatch):
                self.assertIsNone(estimate(tone(step, degrees, hatch)))

    def test_too_many_pairs_after_shifting_give_no_decision(self):
        # 网点只在第一页上部和第二页下部：原位配对约一千，沿缝错开作对照时两片网点相叠，配对上万。
        # 上限放在两者之间时，对照组同样受上限约束，不作判断。
        pages = [np.asarray(p.convert("L")) for p in scene(18, 6, [.9, -.5, .3])]
        y, x = np.mgrid[:1400, :120]
        dots = np.where((x % 4 < 2) & (y % 4 < 2), 40, 255).astype("uint8")
        pages[0] = np.vstack([np.minimum(pages[0][:560], dots[:560]), pages[0][560:]])
        pages[1] = np.vstack([pages[1][:840], np.minimum(pages[1][840:], dots[840:])])
        pages = [Image.fromarray(p).convert("RGB") for p in pages]
        self.assertIsNotNone(estimate(pages))
        with mock.patch.object(seam_joint, "_MAX_PAIRS", 5000):
            self.assertIsNone(estimate(pages))

    def test_accepts_pages_in_other_modes(self):
        for mode in ("RGBA", "L", "P"):
            with self.subTest(mode=mode):
                offset, gap = estimate([p.convert(mode) for p in scene(24, 0, [.9, -.5, .3])])
                self.assertLessEqual(abs(offset), 2)
                self.assertLessEqual(abs(gap - 24), 2)

    def test_missing_strip_gets_the_usual_gap(self):
        pages = blobs(60, 10)
        self.assertEqual(estimate(pages), (0, seam_joint.MISSING_GAP))
        self.assertEqual(estimate(pages, suggestion=(4, 0)), (4, seam_joint.MISSING_GAP))
        # 原建议已有间距，或可加间距不到常见宽度时不再留缝。
        self.assertIsNone(estimate(pages, suggestion=(0, 30)))
        self.assertIsNone(estimate(pages, max_gap=20))

    def test_missing_strip_needs_both_sides_and_long_range_structure(self):
        lines = scene(0, 0, [.9, -.5, .3])[0]
        y, x = np.mgrid[:1400, :120]
        dots = Image.fromarray(np.where((x % 6 < 3) & (y % 6 < 3), 40, 230).astype("uint8")).convert("RGB")
        for other in (Image.new("RGB", (120, 1400), "white"), Image.new("RGB", (120, 1400), (235,) * 3), dots):
            with self.subTest(other=other.getpixel((0, 0))):
                self.assertIsNone(estimate([lines, other]))
                self.assertIsNone(estimate([other, lines]))
        # 小块纹理几像素内就不再相似，原位对不上不能说明缺了整条装订边。
        for sigma in (3, 10):
            for gap in (0, 3, 6):
                with self.subTest(sigma=sigma, gap=gap):
                    self.assertIsNone(estimate(blobs(gap, sigma)))
        self.assertIsNone(estimate(blobs(60, 3)))

    def test_missing_strip_needs_the_same_picture_on_both_sides(self):
        # 一边是大块纹理，另一边是网点、细噪点或成排的线时，两页本是不同的画面，不是缺了一条。
        pages = blobs(27, 15)
        self.assertEqual(estimate(pages), (0, seam_joint.MISSING_GAP))
        y, x = np.mgrid[:1400, :400]
        others = {
            "dots": np.where((x % 6 < 3) & (y % 6 < 3), 40, 230),
            "diagonal dots": np.where(((x + y) % 6 < 3) & ((x - y) % 6 < 3), 40, 230),
            "noise": (128 + 40*np.random.RandomState(0).randn(1400, 400)).clip(0, 255),
            "rules": np.where(y % 40 < 2, 30, 235),
            "slanted rules": np.where((y - x // 4) % 300 < 2, 20, 235),
        }
        for name, pixels in others.items():
            other = Image.fromarray(pixels.astype("uint8")).convert("RGB")
            with self.subTest(other=name):
                self.assertIsNone(estimate([pages[0], other]))
                self.assertIsNone(estimate([other, pages[1]]))

    def test_missing_strip_must_hold_at_every_offset(self):
        # 第二页沿缝错开后，原位看两页相隔很远，换到实际位移就紧挨着，不能算缺条。
        field = gaussian_filter(np.random.RandomState(1).randn(1500, 800), 10)
        pixels = np.rint(235 - 200*(field > .6*field.std())).astype("uint8")
        for shift in (20, 30):
            with self.subTest(shift=shift):
                halves = [pixels[50:1450, :400], pixels[50 - shift:1450 - shift, 400:]]
                a, b = (_strip(Image.fromarray(h).convert("RGB"), False, i == 0, 0, 1400, 48)
                        for i, h in enumerate(halves))
                self.assertLess(seam_joint._apart(a, b), seam_joint._MIN_APART)
