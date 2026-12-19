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


def banners(shifts, rows=(200, 520, 830, 1150), stubs=(), grain=70):
    """几条横贯两页的黑带，第二页的各带沿缝下移 shifts 中对应的量；两页底下各铺一层互不相干、起伏为 grain 的细碎纹理。

    另有一组贴缝的短横线，只深入两页 12 像素，第二页的各线下移 stubs 中对应的量。
    """
    y, x = np.mgrid[:1400, :120]
    rs = np.random.RandomState(0)
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        dark = np.zeros((1400, 120), bool)
        for row, shift in zip(rows, shifts):
            dark |= (y + i*shift >= row) & (y + i*shift < row + 40)
        for row, shift in zip(range(60, 1400, 40), stubs):
            dark |= (y + i*shift >= row) & (y + i*shift < row + 2) & (depth < 12)
        noise = gaussian_filter(rs.randn(1400, 120), .7)
        pixels = np.where(dark, 20, 170 + grain*noise/noise.std()).clip(0, 255).astype("uint8")
        pages.append(Image.fromarray(pixels).convert("RGB"))
    return pages


def slants(gap, slope, rows=(200, 520, 830, 1150), grain=70):
    """几条斜率为 slope、宽 8 像素的黑线横跨两页，中间缺 gap 像素；两页底下各铺一层互不相干的细碎纹理。"""
    y, x = np.mgrid[:1400, :120]
    rs = np.random.RandomState(0)
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + gap + 1 if i else -depth
        dark = np.zeros((1400, 120), bool)
        for row in rows:
            dark |= (y - pos*slope >= row) & (y - pos*slope < row + 8)
        noise = gaussian_filter(rs.randn(1400, 120), .7)
        pixels = np.where(dark, 20, 170 + grain*noise/noise.std()).clip(0, 255).astype("uint8")
        pages.append(Image.fromarray(pixels).convert("RGB"))
    return pages


def blank_seam(shift, slopes, blank=10, reach=120, step=70):
    """几组斜率不同的跨缝直线，第二页下移 shift、间距 0，但第二页贴缝 blank 行是白纸（扫描歪斜留下的白边）。

    reach 为线条从缝向两页里伸进的深度。
    """
    y, x = np.ogrid[:1400, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + 1 if i else -depth
        ink = np.zeros((1400, 120))
        for row, slope in zip(range(120, 1300, step), slopes * 80):
            ink = np.maximum(ink, np.clip(2.1 - abs(y + i*shift - row - pos*slope), 0, 1))
        ink = np.where(depth < reach, ink, 0)
        if i:
            ink = np.where(depth < blank, 0, ink)
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages


def missing_strip():
    """让贴缝画面整体对不上、两侧轮廓相距较远，像缺了装订边。"""
    return (mock.patch.object(seam_joint, "_apart", return_value=41),
            mock.patch.object(seam_joint, "_CHANCE", np.inf), mock.patch.object(seam_joint, "_BROKEN", np.inf))


def few(gap, shift, slopes, rows=(120, 220, 320), length=500):
    """短页上寥寥几条斜率不同的跨缝直线，第二页下移 shift、中间缺 gap 像素。线少，领先量不足以推翻原有间距。"""
    y, x = np.ogrid[:length, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + gap + 1 if i else -depth
        ink = np.zeros((length, 120))
        for row, slope in zip(rows, slopes):
            ink = np.maximum(ink, np.clip(2.1 - abs(y + i*shift - row - pos*slope), 0, 1))
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages


def margins(pages, blank, margin=10):
    """两页贴缝各抹去 blank 像素成白纸（扫描歪斜留下的斜白纸），再在内缘外补 margin 像素宽、会被去掉的白边。"""
    out = []
    for i, (page, width) in enumerate(zip(pages, blank)):
        pixels = np.asarray(page.convert("L")).copy()
        if i:
            pixels[:, :width] = 235
        elif width:
            pixels[:, -width:] = 235
        white = np.full((pixels.shape[0], margin), 235, "uint8")
        out.append(Image.fromarray(np.hstack([white, pixels] if i else [pixels, white])).convert("RGB"))
    return out


def strokes(shift, blank=(8, 8), count=400, reach=28, seed=0):
    """许多斜率不一的短笔画跨缝，每笔只深入两页二三十像素，第二页下移 shift、间距 0；两页贴缝各留 blank 像素白纸。"""
    rs = np.random.RandomState(seed)
    rows = rs.uniform(40, 1560, count)
    slopes = rs.choice((.9, -.5, .3), count)
    ends = rs.uniform(.6, 1.4, (count, 2)) * reach
    y, x = np.ogrid[:1600, :120]
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + 1 if i else -depth
        ink = np.zeros((1600, 120))
        for row, slope, end in zip(rows, slopes, ends):
            ink = np.maximum(ink, np.where(depth < end[i], np.clip(1.6 - abs(y + i*shift - row - pos*slope), 0, 1), 0))
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return margins(pages, blank)


def tilted(top, bottom, blank=(8, 8), count=40, seed=0, margin=10):
    """几组斜率的跨缝长直线，间距 0；两页沿缝相对转了一点，第二页的位移从顶端 top 线性变到底端 bottom。"""
    rs = np.random.RandomState(seed)
    rows = rs.uniform(60, 1340, count)
    slopes = rs.choice((.9, -.5, .3), count)
    y, x = np.ogrid[:1400, :120]
    shift = top + (bottom - top) * y / 1399
    pages = []
    for i in range(2):
        depth = x if i else 119 - x
        pos = depth + 1 if i else -depth
        ink = np.zeros((1400, 120))
        for row, slope in zip(rows, slopes):
            ink = np.maximum(ink, np.clip(2.1 - abs(y + i*shift - row - pos*slope), 0, 1))
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return margins(pages, blank, margin)


def scaled(middle, scale, slopes=(1.1, 1.25, 1.4), white=(4, 16), count=60, length=2400, seed=3, other=False):
    """许多跨缝的陡直线，间距 0。第二页沿缝按 scale 缩放，在缝中点要下移 middle 才接上；第二页贴缝的白纸从
    white[0] 斜着变宽到 white[1] 像素（扫描歪斜）。other 为真时第二页换成另一组互不相干的线。"""
    rs = np.random.RandomState(seed)
    lines = [list(zip(rs.uniform(-200, length + 200, count), rs.choice(slopes, count))) for _ in range(2)]
    pages = []
    for i, size in enumerate((length, int(round(length * scale)))):
        y, x = np.mgrid[:size, :120].astype(np.float64)
        row = length / 2 + (y - size / 2 + middle) / scale if i else y
        pos = x - white[0] - (white[1] - white[0]) * y / (size - 1) + 1 if i else x - 119
        ink = np.zeros((size, 120))
        for start, slope in lines[1 if i and other else 0]:
            ink = np.maximum(ink, np.clip(2 - abs(row - start - pos*slope), 0, 1))
        ink = np.where(pos > 0, ink, 0) if i else ink
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages


def ruled(period, kind, white=(4, 16), length=2400, slope=1.2):
    """整幅跨缝连续的周期纹理：速度线、交叉排线或方格；第二页贴缝留一条斜白纸。"""
    y, x = np.mgrid[:length, :120].astype(np.float64)
    pages = []
    for i in range(2):
        pos = x - white[0] - (white[1] - white[0]) * y / (length - 1) + 1 if i else x - 119
        if kind == "grid":
            ink = ((y % period < 2) | (pos % period < 2)).astype(float)
        else:
            ink = np.clip(1.5 - abs((y - slope*pos) % period - period/2), 0, 1)
            if kind == "hatch":
                ink = np.maximum(ink, np.clip(1.5 - abs((y + slope*pos) % period - period/2), 0, 1))
        ink = np.where(pos > 0, ink, 0) if i else ink
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages


def framed(middle, drift, white=(4, 16), length=2400, seed=0):
    """两张并排的单页，只有贴着画面边的竖框和几条位置不规则的横向分镜框线。第二页的横框线在缝中点比第一页低
    middle 像素，并沿缝线性漂移 drift 像素；第二页贴缝留一条变宽的白纸。"""
    rows = np.sort(np.random.RandomState(seed).uniform(100, length - 100, 9))
    y, x = np.mgrid[:length, :120].astype(np.float64)
    pages = []
    for i in range(2):
        pos = x - white[0] - (white[1] - white[0]) * y / (length - 1) + 1 if i else 119 - x
        ink = np.clip(2 - abs(pos - 3), 0, 1)
        for row in rows + (middle + drift * (rows - length / 2) / length if i else 0):
            ink = np.maximum(ink, np.clip(2 - abs(y - row), 0, 1))
        ink = np.where(pos > 0, ink, 0) if i else ink
        pages.append(Image.fromarray(np.rint(235 - 200*ink).astype("uint8")).convert("RGB"))
    return pages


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

    def test_texture_on_one_depth_does_not_block_an_offset_only_fix(self):
        # 浅层几百条纹理线在偶然水平上投票，领先量不到 _SCALE_MARGIN；几条黑带的位移仍应采纳，间距不变。
        for shift in (-5, 4, 9, 12):
            with self.subTest(shift=shift):
                pages = banners([shift] * 4)
                self.assertEqual(estimate(pages), (shift, 0))
                # 要求两种深度都领先时会拒绝这一位移。
                with mock.patch.object(seam_joint, "_STRONG_MARGIN", np.inf):
                    self.assertIsNone(estimate(pages))

    def test_offset_only_fix_needs_consistent_lines_and_dense_agreement(self):
        # 各条黑带错开方向不一、错开不到 3 像素或没有黑带时不改。
        for shifts in ([6, 6, -6, -6], [8, -8, 8, -8], [2] * 4, [0] * 4):
            with self.subTest(shifts=shifts):
                self.assertIsNone(estimate(banners(shifts)))
        self.assertIsNone(estimate(banners([5] * 4, rows=())))
        # 贴缝的短线在原位对齐，密集相关的最高处不在黑带给出的位移上。
        self.assertIsNone(estimate(banners([5] * 4, stubs=[0] * 24)))

    def test_offset_only_fix_needs_the_deep_scale_to_lead(self):
        # 黑带一半在原位、一半在新位置对齐，深层分不出高下；只有浅层看得到的贴缝短线支持新位置时不改。
        self.assertIsNone(estimate(banners([0, 5, 0, 5], stubs=[5] * 24, grain=0)))
        self.assertEqual(estimate(banners([5] * 4, stubs=[5] * 24, grain=0)), (5, 0))

    def test_large_offset_only_fix_needs_lines_that_still_join_over_a_wider_gap(self):
        # 斜线隔着一条丢失的装订边，在错开二三十像素处也接得上；这时缺的是间距，不单独大幅改位移。
        for gap, slope in ((22, .8), (30, 1.2), (30, 1.5)):
            with self.subTest(gap=gap, slope=slope):
                pages = slants(gap, slope)
                self.assertIsNone(estimate(pages))
                with mock.patch.object(seam_joint, "_WIDE_SHIFT", np.inf):
                    offset, found = estimate(pages)
                self.assertGreater(abs(offset), seam_joint._WIDE_SHIFT)
                self.assertEqual(found, 0)
        # 横贯两页的黑带错开二三十像素时，放宽间距后照样接得上，仍只改位移。
        for shift in (20, 30):
            self.assertEqual(estimate(banners([shift] * 4)), (shift, 0))

    def test_lines_that_pin_the_gap_shift_across_blank_rows_at_the_seam(self):
        # 第二页贴缝十来行是白纸；几种斜率的线只在原间距同时接上，加宽间距票数明显下降，
        # 间距已由线条定下，只改位移，位移超过 15 像素也不必放宽间距后仍接得上。
        for slopes in ([.9, -.5, .3], [.6, -.6]):
            for shift in (20, -25, 40):
                with self.subTest(slopes=slopes, shift=shift):
                    pages = blank_seam(shift, slopes)
                    self.assertEqual(estimate(pages), (shift, 0))
                    self.assertEqual(estimate(pages, flipped=True), (-shift, 0))
                    # 只看各深度领先量时，移位超过 15 像素须放宽间距后仍接得上，这里接不上，不改。
                    with mock.patch.object(seam_joint, "_RIDGE_MARGIN", np.inf):
                        self.assertIsNone(estimate(pages))
                    # 像缺了装订边时，深层长线认可的脊线仍优先于补 27 像素的间距。
                    a, b, c = missing_strip()
                    with a, b, c:
                        self.assertEqual(estimate(pages), (shift, 0))
        # 白纸再宽两行，贴缝几行的密集相关看不到画面，由紧接着的下一段行印证。
        for shift in (20, -25):
            with self.subTest(blank=12, shift=shift):
                self.assertEqual(estimate(blank_seam(shift, [.9, -.5, .3], blank=12)), (shift, 0))
        # 白纸使计票最高处落在间距 4 附近时，位移取两组线的交点，不偏向原间距上的其中一组。
        for shift in (20, -30, 40):
            with self.subTest(blank=14, shift=shift):
                self.assertEqual(estimate(blank_seam(shift, [.6, -.6], blank=14)), (shift, 0))
        # 两侧内缘去掉过较宽的白边时同样只改位移。
        white = np.full((1400, 10, 3), 235, "uint8")
        first, second = (np.asarray(p) for p in blank_seam(20, [.9, -.5, .3]))
        pages = [Image.fromarray(np.hstack(x)) for x in ((first, white), (white, second))]
        self.assertEqual(seam_joint.choose_joint(pages, False, [10, 10], (0, 0), 96), (20, 0))

    def test_ridge_needs_dense_confirmation_and_deep_lines_across_a_missing_strip(self):
        pages = blank_seam(20, [.9, -.5, .3])
        flat = (np.full((len(seam_joint._OFFSETS), 46), .05), .05)
        # 贴缝画面在哪个位移都对不上时，脊线没有印证，不改；像缺了装订边则补间距。
        with mock.patch.object(seam_joint, "_dense_maps", return_value=flat):
            self.assertIsNone(estimate(pages))
            with mock.patch.object(seam_joint, "_apart", return_value=41):
                self.assertEqual(estimate(pages), (0, seam_joint.MISSING_GAP))
        # 线条只伸进缝边十来行时深层几乎没有票：平常仍只改位移，像缺了装订边时不凭浅层几笔移位。
        stubs = blank_seam(20, [.9, -.5, .3], blank=0, reach=12, step=35)
        self.assertEqual(estimate(stubs), (20, 0))
        a, b, c = missing_strip()
        with a, b, c:
            self.assertEqual(estimate(stubs), (0, seam_joint.MISSING_GAP))

    def test_offset_only_fix_needs_adjacent_inner_edges(self):
        # 扫描留下一两像素白边照常改位移；去掉较宽的白边后两侧画面原本不相邻，不单独改位移。
        pages = banners([5] * 4)
        self.assertEqual(seam_joint.choose_joint(pages, False, [1, 2], (0, 0), 96), (5, 0))
        self.assertIsNone(seam_joint.choose_joint(pages, False, [10, 0], (0, 0), 96))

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

    def test_lines_that_move_the_offset_drop_a_gap_they_do_not_support(self):
        # seam_fit 在错开的位置上量出一条宽缝。几种斜率的线只在另一位移、间距 0 处同时接上，领先量却不足以推翻原有间距；
        # 原间距上的线并不比偶然对上的多，就在新位移上重测间距，再按原规则复核。
        for shift in (-20, -12, 15):
            for suggestion in ((0, 20), (0, 30), (0, 40)):
                with self.subTest(shift=shift, suggestion=suggestion):
                    pages = few(0, shift, [.9, -.5, .3])
                    self.assertEqual(estimate(pages, suggestion), (shift, 0))
                    self.assertEqual(estimate(pages, suggestion, flipped=True), (-shift, 0))
        # 原间距由线条定下时照旧保留。
        for gap in (20, 30, 40):
            self.assertIsNone(estimate(few(gap, 0, [.9, -.5, .3]), (0, gap)))

    def test_short_strokes_beyond_a_blank_strip_at_both_seams(self):
        # 去过较宽白边后两页贴缝还各有一条白纸，短笔画只在白纸以外；从贴缝取样看不到画面，改从各自的画面边取样。
        for blank in ((8, 8), (12, 4)):
            for shift in (-20, 12, 25):
                with self.subTest(blank=blank, shift=shift):
                    offset, gap = seam_joint.choose_joint(strokes(shift, blank), False, [10, 10], (0, 0), 96)
                    self.assertLessEqual(abs(offset - shift), 1)
                    self.assertEqual(gap, 0)
                    # 只从贴缝取样时看不出。
                    with mock.patch.object(seam_joint, "_MIN_EDGE", np.inf):
                        self.assertIsNone(seam_joint.choose_joint(strokes(shift, blank), False, [10, 10], (0, 0), 96))
        # 贴缝取样判为缺了一条装订边，从画面边取样却接得上时，不是缺条；画面边也看不出时仍留缝。
        pages = strokes(12)
        decide = seam_joint._decide

        def missing_at_the_seam(a, b, old, max_gap, adjacent=True, respace=None, edges=(0, 0), whole=False):
            if any(edges):
                return decide(a, b, old, max_gap, adjacent, respace, edges)
            return old[0], seam_joint.MISSING_GAP

        with mock.patch.object(seam_joint, "_decide", missing_at_the_seam):
            self.assertEqual(seam_joint.choose_joint(pages, False, [10, 10], (0, 0), 96), (13, 0))
            with mock.patch.object(seam_joint, "_MIN_EDGE", np.inf):
                self.assertEqual(seam_joint.choose_joint(pages, False, [10, 10], (0, 0), 96),
                                 (0, seam_joint.MISSING_GAP))

    def test_tilted_scan_takes_the_offset_at_the_middle_of_the_seam(self):
        # 两页沿缝相对转了一点，各段要的位移从一端到另一端线性变化；单一位移只能折中，取缝中点的位移，两端错开一样多。
        for top, bottom in ((-16, -6), (-20, -10), (16, 6)):
            with self.subTest(top=top, bottom=bottom):
                pages = tilted(top, bottom)
                middle = (top + bottom) // 2
                self.assertEqual(seam_joint.choose_joint(pages, False, [10, 10], (0, 0), 96), (middle, 0))
                if top < 0:
                    flipped = [p.rotate(-90, expand=True) for p in pages]
                    self.assertEqual(seam_joint.choose_joint(flipped, True, [10, 10], (0, 0), 96), (-middle, 0))
                # 不按漂移折中时，计票最高处偏向一端。
                with mock.patch.object(seam_joint, "_DRIFT_COUNT", np.inf):
                    self.assertNotEqual(seam_joint.choose_joint(pages, False, [10, 10], (0, 0), 96), (middle, 0))
        # 内缘相邻（没去过较宽白边）的接缝不按漂移改动。
        pages = tilted(-16, -6, (0, 0), margin=0)
        found = estimate(pages)
        with mock.patch.object(seam_joint, "_DRIFT_COUNT", np.inf):
            self.assertEqual(estimate(pages), found)

    def test_kept_offset_is_balanced_along_a_tilted_seam(self):
        # seam_fit 的位移只照顾了接缝一端的线条，沿缝却在漂移：照用时取有线条的一截正中的位移。
        def kept(pages, offset, trim=(10, 10)):
            return seam_joint.choose_joint(pages, False, list(trim), (offset, 0), 96)

        for top, bottom, offset in ((-4, 8, 8), (-4, 8, 6), (16, 4, 4)):
            for seed in range(2):
                with self.subTest(top=top, bottom=bottom, offset=offset, seed=seed):
                    pages = tilted(top, bottom, seed=seed)
                    found = kept(pages, offset)
                    self.assertLessEqual(abs(found[0] - (top + bottom) / 2), 1)
                    self.assertEqual(found[1], 0)
                    with mock.patch.object(seam_joint, "_kept_drift", return_value=None):
                        self.assertIsNone(kept(pages, offset))
        # 下半截没有画面要接时，取上半截正中的位移，不按整条缝的中点折中。
        for top, bottom, offset, seed in ((20, -4, 8, 1), (-24, 0, -13, 0), (-24, 0, -13, 1)):
            with self.subTest(top=top, bottom=bottom, seed=seed):
                pages = tilted(top, bottom, count=60, seed=seed)
                for page in pages:
                    page.paste((235, 235, 235), (0, 760, *page.size))
                found = kept(pages, offset)
                self.assertLessEqual(abs(found[0] - (top + (bottom - top) * 380 / 1400)), 2)
                self.assertGreater(abs(found[0] - (top + bottom) / 2), 3)
        # 没有漂移、原位移已在正中，或内缘没去过较宽白边时不动。
        self.assertIsNone(kept(tilted(6, 6), 6))
        self.assertIsNone(kept(tilted(-4, 8), 2))
        pages = tilted(-4, 8, (0, 0), margin=0)
        self.assertEqual(kept(pages, 8, (0, 0)), estimate(pages, (8, 0)))
        with mock.patch.object(seam_joint, "_kept_drift") as drift:
            kept(pages, 8, (0, 0))
            drift.assert_not_called()

    def test_kept_offset_stays_when_only_part_of_the_seam_continues(self):
        # 上半截画面连着、没有漂移，下半截换成互不相干的画面。碰巧对上的几段不算漂移。
        for cut in (520, 690):
            for seed in range(6):
                with self.subTest(cut=cut, seed=seed):
                    first, second = tilted(6, 6, seed=seed)
                    other = tilted(6, 6, seed=seed + 1000)[1]
                    second.paste(other.crop((0, cut, *other.size)), (0, cut))
                    self.assertIsNone(seam_joint.choose_joint([first, second], False, [10, 10], (6, 0), 96))

    def test_slant_must_clearly_beat_the_kept_offset_and_other_lines(self):
        # 原位移为 6，每段一条线，votes 为各段在指定位移上的票数。
        length, sections = 1600, seam_joint._DRIFT_SECTIONS

        def slant(*votes, stretch=1):
            y = (((np.arange(len(votes)) % sections + .5) / sections - .5) * stretch + .5) * length
            ratio = np.ones((1, len(votes), len(seam_joint._OFFSETS)))
            for i, (offset, vote) in enumerate(votes):
                ratio[0, i, offset - seam_joint._OFFSETS[0]] = 1 + np.expm1(vote) / seam_joint._PRIOR
            return seam_joint._slant([(np.ones(len(votes)), ratio, 0, 0, 0, 0, y)], (6, 0), length)

        def line(middle, change, vote):
            return [(int(np.rint(middle + change * ((i + .5) / sections - .5))), vote) for i in range(sections)]

        def only(section, offset, vote):
            return [(-40, 0)] * section + [(offset, vote)] + [(-40, 0)] * (sections - 1 - section)

        drift = line(1, 16, 4)
        offset, change, clear, ahead = slant(*drift)
        self.assertEqual((clear, ahead), (True, True))
        self.assertLessEqual(abs(offset - 1), 1)
        self.assertGreaterEqual(change, 12)
        for name, votes in {
            "支持的段太少": drift[:3],
            "不到原位移的两倍": drift + line(6, 0, 2),
            "原位移上差两像素的线也算": drift + line(8, 0, 2),
            "另一条直线得票相近": line(1, 16, 8) + line(-11, 16, 6.25),
            "多出的票太少": line(1, 16, 1.2) + line(-11, 16, .7),
            "只在上端相近的直线也是对手": drift + line(-17, -20, 3.5),
            "只在下端相近的直线也是对手": drift + line(19, -20, 3.5),
            "在中点相交的直线也是对手": drift + line(1, -16, 3.5),
            "两端一样的直线也是对手": drift + line(-9, 0, 3.5),
            "没有倾斜": line(-2, 0, 4),
            "离原位移太远": line(36, 16, 4),
        }.items():
            with self.subTest(name), mock.patch.object(seam_joint, "_SLANT_HELD", 0):
                self.assertFalse(slant(*votes)[2])
        # 离原位移三像素的线不算原位移上的。
        self.assertTrue(slant(*drift, *line(9, 0, 2))[2])
        # 改从画面边取样时看的第四项：不及原位移或另一条直线时为假。
        self.assertFalse(slant(*line(6, 12, 4), *line(6, 0, 6))[3])
        self.assertFalse(slant(*drift, *line(-9, 0, 6))[3])
        # 最后两段在原位移上接得上，却不在这条直线上。同一段另有别的线落在直线上也不算保住。
        split = [(v - 12, 4) for v, _ in drift[:6]] + [(6, 2), (6, 2)]
        for votes in (split, split[:6] + [(8, 2), (8, 2)], split + [(v - 12, 4) for v, _ in drift]):
            self.assertFalse(slant(*votes)[2])
            with mock.patch.object(seam_joint, "_SLANT_HELD", 0):
                self.assertTrue(slant(*votes)[2])
        # 原位移上的票太少的段不算，保住一半以上即可。
        self.assertTrue(slant(*split[:6], (6, .5), (6, .5))[2])
        self.assertTrue(slant(*drift, *only(7, 5, 6))[2])
        self.assertFalse(slant(*drift, *only(7, 5, 12))[2])
        # 画面只在前五段，最后一段碰巧对上一条线：折中的位置仍在前五段正中。
        half = drift[:5] + [(-40, 0), (-40, 0)]
        stray = half + [(drift[7][0], 1.3)]
        middle = slant(*half)[0]
        self.assertTrue(slant(*stray)[2])
        self.assertLessEqual(abs(slant(*stray)[0] - middle), 1)
        with mock.patch.object(seam_joint, "_SLANT_TAIL", 0):
            self.assertGreaterEqual(slant(*stray)[0] - middle, 2)
        # 线在两页接缝上的位置可以越出页端。
        self.assertTrue(slant(*drift, stretch=1.2)[2])
        # 没有线条，或没有一段够票。同一段的几条线各偏各的，不能合起来算。
        self.assertIsNone(slant(*line(1, 16, .5)))
        self.assertIsNone(slant(*line(1, 16, .5), *line(3, 16, .4), *line(-1, 16, .4)))
        self.assertIsNone(seam_joint._slant([(np.zeros(0), np.ones((1, 0, 97)), 0, 0, 0, 0, np.zeros(0))], (6, 0), length))

    def test_kept_drift_needs_both_samplings_to_agree(self):
        def kept(*found, old=(6, 0)):
            with (mock.patch.object(seam_joint, "_crossing_vote", return_value=(None, None, None, None, [], None)),
                  mock.patch.object(seam_joint, "_slant", side_effect=found)):
                return seam_joint._kept_drift(*np.zeros((2, 64, 1600)), old, 45, (8, 8))

        # 改从画面边取样时只须胜过原位移和其他直线，位移仍用贴缝取样的。
        self.assertEqual(kept((1, 16, True, True), (3, 16, False, True)), (1, 0))
        self.assertIsNone(kept((1, 16, False, True), (1, 16, True, True)))
        for name, second in {"没有胜过": (1, 16, False, False), "位置不同": (5, 16, True, True), "方向相反": (1, -16, True, True)}.items():
            with self.subTest(name):
                self.assertIsNone(kept((1, 16, True, True), second))
        self.assertIsNone(kept((49, 16, True, True), (49, 16, True, True), old=(40, 0)))

    def test_kept_offset_outside_the_search_gives_no_error(self):
        pages = tilted(-4, 8)
        for offset, gap in ((-100, 0), (-51, 0), (50, 0), (100, 0), (8, 50)):
            seam_joint.choose_joint(pages, False, [10, 10], (offset, gap), 96)
        # 配对过多时没有可比较的线。
        with mock.patch.object(seam_joint, "_MAX_PAIRS", 0):
            self.assertIsNone(seam_joint.choose_joint(pages, False, [10, 10], (8, 0), 96))
        # 位移为零不是 seam_fit 找到的位置，不折中。
        with mock.patch.object(seam_joint, "_kept_drift") as drift:
            seam_joint.choose_joint(tilted(6, 6), False, [10, 10], (0, 0), 96)
            # 前面已有结论时也不折中。
            self.assertLessEqual(abs(seam_joint.choose_joint(tilted(14, 14), False, [10, 10], (5, 0), 96)[0] - 14), 1)
            drift.assert_not_called()

    def test_gap_of_a_few_pixels_beyond_a_blank_strip_falls_back_to_the_kept_gap(self):
        # 从画面边取样时白纸宽窄不匀，线条像是要留一两像素缝。间距不采用，位移改在原间距上再判断一次。
        for shift, trim in ((14, [10, 13]), (24, [10, 13])):
            with self.subTest(shift=shift):
                pages = strokes(shift, seed=1)
                offset, gap = seam_joint.choose_joint(pages, False, trim, (0, 0), 96)
                self.assertLessEqual(abs(offset - shift), 2)
                self.assertEqual(gap, 0)
                # 差得更多时不采用。
                with mock.patch.object(seam_joint, "_PIN_GAP", 0):
                    self.assertIsNone(seam_joint.choose_joint(pages, False, trim, (0, 0), 96))
        # 在原间距上的判断只做一次。
        decide, calls = seam_joint._decide, []

        def once(*args, **kwargs):
            calls.append(kwargs.get("pinned", False))
            self.assertLess(len(calls), 5)
            return decide(*args, **kwargs)

        with mock.patch.object(seam_joint, "_balanced", return_value=(14, 4)), mock.patch.object(seam_joint, "_decide", once):
            self.assertIsNone(seam_joint.choose_joint(strokes(14, seed=1), False, [10, 13], (0, 0), 96))
        self.assertEqual(calls.count(True), 1)
        # 线条支持的间距就在原间距附近时，不另测间距。
        with mock.patch.object(seam_joint, "_leads", return_value="regap"):
            strips = [seam_joint._strip(p, False, i == 0, cut, 1600, 64).mean(axis=2)
                      for i, (p, cut) in enumerate(zip(strokes(14, seed=1), (10, 13)))]
            self.assertEqual(seam_joint._crossing_vote(*strips, (0, 0), 45, False, (6, 6), pinned=True)[:2], (None, None))

    def test_scale_drift_across_a_slanted_blank_strip_takes_the_middle_of_the_seam(self):
        # 两页扫描比例差 1.5%，各段要的位移沿缝漂移约 36 像素；线都是陡线，第二页贴缝留着变宽的白纸。
        # 整条缝计票得不出结论，分段计票后取漂移直线在缝中点的位移，两个方向的漂移都一样。
        for scale, middle in ((.985, 35), (1.015, -30)):
            with self.subTest(scale=scale, middle=middle):
                pages = scaled(middle, scale)
                offset, gap = estimate(pages)
                self.assertLessEqual(abs(offset - middle), 1)
                self.assertEqual(gap, 0)
                with mock.patch.object(seam_joint, "_SEG_COUNT", np.inf):
                    self.assertIsNone(estimate(pages))
        offset, gap = estimate(scaled(35, .985), flipped=True)
        self.assertLessEqual(abs(offset + 35), 1)
        self.assertEqual(gap, 0)

    def test_scale_drift_needs_lines_that_join(self):
        # 跨缝连续的周期纹理沿缝错开后照样接得上，对照组和原位一样多票；两页互不相干时只有偶然的配对。都不按周期错开。
        for period, kind in ((13, "speed"), (9, "hatch"), (21, "grid")):
            with self.subTest(period=period, kind=kind):
                self.assertIsNone(estimate(ruled(period, kind)))
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertIsNone(estimate(scaled(-30, 1, (1.1, 1.3, -1.2, 2, -.5, .3), seed=seed, other=True)))
        # 并排的单页上两页各自的横框线在错开十几像素处碰巧对上，连成漂移直线也不按它们移位：水平的线没有斜率可比。
        for middle, drift in ((-12, 30), (15, -25), (8, 40)):
            for seed in (0, 1, 2):
                with self.subTest(middle=middle, drift=drift, seed=seed):
                    self.assertIsNone(estimate(framed(middle, drift, seed=seed)))
        # 原建议不是 (0, 0) 时不分段计票。
        with mock.patch.object(seam_joint, "_segments", wraps=seam_joint._segments) as segments:
            estimate(scaled(35, .985), (5, 0))
            segments.assert_not_called()
            estimate(scaled(35, .985))
            segments.assert_called_once()

    def test_accepts_pages_in_other_modes(self):
        for mode in ("RGBA", "L", "P"):
            with self.subTest(mode=mode):
                offset, gap = estimate([p.convert(mode) for p in scene(24, 0, [.9, -.5, .3])])
                self.assertLessEqual(abs(offset), 2)
                self.assertLessEqual(abs(gap - 24), 2)
                # 在新位移上重新测间距时也一样。
                self.assertEqual(estimate([p.convert(mode) for p in few(0, 12, [.9, -.5, .3])], (0, 20)), (12, 0))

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
