"""用合成像素验证按画面齐边去白边：许多笔画断在一条直线上时裁到这条线，斜的先摆正，线外像画面的一律保留。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from comicfix import neighbors, seam_edge, seam_joint, spread
from comicfix.ledger import stamp
from comicfix.viewer import read_page
from test_seam import encode

LENGTH, DEPTH, ART = 2400, 600, 60


def strokes(seed, start=0, stop=LENGTH, pitch=34):
    """一组长短粗细不同的横向笔画，返回 (起行, 高度, 斜率)。"""
    rng = np.random.default_rng(seed)
    return [(y + int(rng.integers(0, 12)), int(rng.integers(5, 16)), float(rng.uniform(-.5, .5)))
            for y in range(start + 20, stop - 40, pitch)]


def page(lean=0, art=ART, marks=(), seed=1, **kinds):
    """第二页：接缝在左边，画面从第 art 列起齐齐切断，沿缝往后再深 lean 列，线外是白纸。"""
    pixels = np.full((LENGTH, DEPTH), 255, np.uint8)
    edge = np.rint(art + lean * np.arange(LENGTH) / (LENGTH - 1)).astype(int)
    for top, high, slope in strokes(seed, **kinds):
        for y in range(high):
            x = np.arange(DEPTH)
            row = np.clip(top + y + (slope * x).astype(int), 0, LENGTH - 1)
            keep = x >= edge[row]
            pixels[row[keep], x[keep]] = 20
    for top, left, high, wide, value in marks:
        pixels[top:top + high, left:left + wide] = np.minimum(pixels[top:top + high, left:left + wide], value)
    return pixels


def image(pixels, first=False, vertical=False):
    # 第一页接缝在右边，竖拼时在下边，用同样的像素镜像过去。
    if first:
        pixels = pixels[:, ::-1]
    if vertical:
        pixels = pixels.T
    return Image.fromarray(np.ascontiguousarray(pixels)).convert("RGB")


def pair(left, right, vertical=False):
    return [image(left, True, vertical), image(right, False, vertical)]


# 钉孔、污渍、碎屑和划痕，散在白边各处，有的贴着画面。
DIRT = [(300, 10, 14, 12, 150), (700, 48, 12, 11, 130), (1100, 2, 16, 14, 160), (1500, 30, 4, 4, 90),
        (1900, 20, 3, 60, 205), (2200, 54, 16, 5, 140)]


class SeamEdgeTests(TestCase):
    def test_cut_to_the_line_through_dirt(self):
        for vertical in (False, True):
            for marks in ((), DIRT):
                with self.subTest(vertical=vertical, dirty=bool(marks)):
                    pages = pair(page(marks=marks), page(art=ART + 15, marks=marks, seed=2), vertical)
                    trim, bands, black = spread._join_edges(pages, vertical)
                    self.assertEqual((bands, black), ([], False))
                    for cut, art in zip(trim, (ART, ART + 15)):
                        self.assertIn(cut, range(art - 1, art + 2))
                    edges, lean = spread._cut_edges(pages, vertical)
                    self.assertEqual(lean, [0, 0])
                    for edge, art in zip(edges, (ART, ART + 15)):
                        self.assertAlmostEqual(edge, art, delta=1)

    def test_keep_whatever_looks_like_art_outside_the_line(self):
        # 画面伸出来的一笔、带纹理的文字、贴着纸边的一列小字。
        stroke = [(1200, 25, 14, 40, 20)]
        text = [(900 + 34 * i + 8 * j, 20, 4, 24, 40) for i in range(5) for j in range(3)]
        rim = [(900 + 10 * i, 2 * (i % 2), 6, 8, 120) for i in range(6)] + \
              [(900, 0, 60, 1, 190), (900, 4, 60, 1, 150)]
        for name, marks, limit in (("stroke", stroke, 25), ("text", text, 20), ("rim", rim, 1)):
            with self.subTest(name):
                cut = spread._join_edges(pair(page(), page(marks=marks)), False)[0][1]
                self.assertLessEqual(cut, limit)

    def test_a_few_pixels_of_one_tip_are_not_worth_a_white_strip(self):
        tip = [(1200, ART - 7, 6, 10, 20)]
        self.assertGreaterEqual(spread._join_edges(pair(page(), page(marks=tip)), False)[0][1], ART - 1)
        # 伸出的笔尖多了就是画面。
        many = [(300 + 200 * i, ART - 7, 10, 10, 20) for i in range(9)]
        self.assertLessEqual(spread._join_edges(pair(page(), page(marks=many)), False)[0][1], ART - 7)

    def test_frames_and_short_rules_are_not_a_cut_edge(self):
        # 一条画格边框和几处墨块也在同一条线上，断口太少，不能当作整幅画面被切断。
        frame = np.full((LENGTH, DEPTH), 255, np.uint8)
        frame[200:1000, ART:ART + 5] = frame[1200:2200, ART:ART + 5] = 20
        light = frame.T.astype(float)
        self.assertIsNone(seam_edge.find_edge(light < 200, light, np.zeros_like(light, bool), 255.))

    def test_panel_borders_are_judged_strictly(self):
        # 画格边框沿缝对齐，边框断断续续，断口很多。框外的笔锋、浅底和页码都是画面，钉孔仍可越过。
        def panels(lean=0, marks=()):
            pixels = np.full((LENGTH, DEPTH), 255, np.uint8)
            edge = np.rint(ART + lean * np.arange(LENGTH) / (LENGTH - 1)).astype(int)
            for y in range(200, 2200):
                if y % 30 > 1:
                    pixels[y, edge[y]:edge[y] + 4] = 20
            for top, left, high, wide, value in marks:
                pixels[top:top + high, left:left + wide] = value
            return pixels

        brush = [(700 + i, ART - 14 + i, 4, 30, 20) for i in range(14)]
        ground = [(1300, 0, 300, ART, 212)]
        number = [(900, 20 + 14 * i, 16, 8, 60) for i in range(2)]
        across = [(1500, 0, 14, 12, 130), (1505, 0, 4, 12, 20)]
        for name, marks, limit in (("clean", (), None), ("dirt", DIRT[:1], None), ("brush", brush, ART - 14),
                                   ("ground", ground, 0), ("number", number, 20), ("across", across, 0)):
            with self.subTest(name):
                pages = pair(page(), panels(marks=marks))
                cut = spread._join_edges(pages, False)[0][1]
                if limit is None:
                    self.assertAlmostEqual(cut, ART, delta=1)
                else:
                    self.assertLessEqual(cut, limit)
                self.assertIsNone(spread._cut_edges(pages, False)[0][1])
        self.assertEqual(spread._cut_edge(image(panels(lean=20)), False, False)[1], 0)

    def test_the_other_page_vouches_for_a_sparse_edge(self):
        # 留白多的一页断口只有十几处，单看它拿不准。另一页整幅画面被切断时才认。
        sparse, dense = page(stop=700, pitch=40), page(art=40, seed=2)
        self.assertEqual(spread._cut_edges(pair(sparse, sparse), False)[0], [None, None])
        for pages, expected in ((pair(dense, sparse), [40, ART]), (pair(sparse, dense), [ART, 40])):
            for depth, art in zip(spread._cut_edges(pages, False)[0], expected):
                self.assertAlmostEqual(depth, art, delta=1.5)

    def test_steps_are_not_a_slant(self):
        # 几列竖排字各自对齐、深浅不同，也能凑出一条斜线。
        steps = np.minimum(page(art=ART, stop=800), page(art=ART + 12, start=800, stop=1600, seed=2))
        steps = np.minimum(steps, page(art=ART + 24, start=1600, seed=3))
        self.assertEqual(spread._cut_edge(image(steps), False, False)[1], 0)

    def test_straighten_then_trim_flat(self):
        for vertical in (False, True):
            for leans in ((20, -12), (-26, 0), (9, 30)):
                with self.subTest(vertical=vertical, leans=leans):
                    pages = pair(page(leans[0], marks=DIRT[:4]), page(leans[1], seed=2), vertical)
                    edges, found = spread._cut_edges(pages, vertical)
                    for got, want in zip(found, leans):
                        self.assertAlmostEqual(got, want, delta=2)
                    level = spread._straighten(pages, vertical, found)
                    self.assertEqual([p.size for p in level], [p.size for p in pages])
                    # 摆正后不再有斜边，两侧都能裁到画面。
                    self.assertEqual(spread._cut_edges(level, vertical)[1], [0, 0])
                    for cut, edge in zip(spread._join_edges(level, vertical)[0], edges):
                        self.assertAlmostEqual(cut, edge, delta=2)

    def test_do_not_straighten_when_art_would_be_lost(self):
        art = [(400, 10, 60, 30, 20), (1500, 20, 8, 45, 20)]
        self.assertEqual(spread._cut_edges(pair(page(20, marks=art), page(1, seed=2)), False)[1], [0, 0])
        # 一端的画面一直印到纸边，齐边有一段在纸外。
        self.assertEqual(spread._cut_edge(image(page(-14, art=8)), False, False)[1], 0)
        # 只有一小段断口时斜度量不准。
        self.assertEqual(spread._cut_edge(image(page(24, stop=600, pitch=20)), False, False)[1], 0)

    def test_keep_the_original_when_straightening_cuts_less(self):
        pages = pair(page(16), page(-22, seed=2))
        flat, level = ([60, 60], [], False, [60, 60]), ([60, 20], [], False, [60, 20])
        for spec in ({}, dict(trim=[50, 50])):
            with self.subTest(spec=spec), patch.object(spread, "_find_trim", side_effect=lambda *a: level if a[2:] else flat):
                with patch.object(spread, "_join_edges", return_value=flat[:3]):
                    preview, _, trim = spread._fit_join(pages, dict(spec, vertical=False), 400)
            self.assertNotIn("lean", preview.info)
            self.assertEqual(trim, spec.get("trim", [60, 60]))
        # 摆正后直裁能裁得更多时不再分段。没有摆正的页面照旧。
        bands = [[496, 768, 1]]
        level = spread._straighten(pages, False, spread._cut_edges(pages, False)[1])
        with patch.object(spread, "_margin", side_effect=[(8, 11, 8, None), (2, 32, 2, None)] * 2), \
                patch.object(spread, "_sloped_seam", return_value=(1, bands)):
            self.assertEqual(spread._measure_edges(level, False), ([8, 3], bands, [11, 32], [8, 2]))
            self.assertEqual(spread._measure_edges(level, False, level=True), ([8, 2], [], [11, 32], [8, 2]))

    def test_never_round_up_to_the_limit(self):
        # 齐边比页宽的四分之一只差一像素，线外还有污点。补到上限反而会退回原来的窄裁量。
        pages = pair(*(page(art=99, marks=[(700, 40, 12, 11, 130)], seed=seed)[:, :400] for seed in (1, 2)))
        self.assertGreaterEqual(min(spread._join_edges(pages, False)[0]), 98)

    def test_slivers_have_no_edge(self):
        for width in (1, 2, 3):
            with self.subTest(width=width):
                pixels = np.full((300, width), 255, np.uint8)
                pixels[40:90] = 0
                self.assertEqual(spread._cut_edge(image(pixels), False, False), (None, 0, False))

    def test_shift_rows_without_resampling_and_shift_back(self):
        rng = np.random.default_rng(3)
        for vertical in (False, True):
            for first in (False, True):
                for lean in (-7, 5):
                    with self.subTest(vertical=vertical, first=first, lean=lean):
                        pixels = rng.integers(0, 255, (300, 80, 3), np.uint8)
                        pixels[:, :12] = 255
                        source = image(pixels[..., 0], first, vertical)
                        moved = seam_edge.lean_page(source, vertical, first, lean)
                        self.assertEqual((moved.size, moved.mode), (source.size, source.mode))
                        self.assertFalse(moved.tobytes() == source.tobytes())
                        shifts = seam_edge.lean_shifts(lean, 300)
                        self.assertEqual((shifts.min(), shifts.max()), (0, abs(lean) - 1 if lean > 0 else abs(lean)))
                        back = seam_edge.lean_page(moved, vertical, first, lean, undo=True)
                        self.assertTrue(back.tobytes() == source.tobytes())

    def test_spec_accepts_lean_only_with_trim(self):
        spec = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp="stamp")
        spread.validate(dict(spec, trim=[3, 0], lean=[-5, 0]))
        for fields in (dict(lean=[3, 0]), dict(lean=[3, 0], trim=[0, 0]), dict(lean=[0, 0], trim=[3, 0]),
                       *(dict(lean=lean, trim=[3, 0]) for lean in ([3], (3, 0), [True, 0], [1.5, 0], None, "3"))):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                spread.validate(dict(spec, **fields))

    def test_reject_records_with_impossible_lean(self):
        details = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp="stamp", trim=[10, 0],
                       positions=[1, 2], sizes=[[600, 1000]] * 2, retained="1.png", output_size=[1190, 1000],
                       boxes=[[0, 0, 590, 1000], [590, 0, 1190, 1000]])
        spread.check_details(details, "1.png")
        spread.check_details(dict(details, lean=[15, -16]), "1.png")
        with self.assertRaisesRegex(ValueError, "摆正"):
            spread.check_details(dict(details, lean=[0, 17]), "1.png")


class FlushTests(TestCase):
    def test_find_the_shift_of_touching_art(self):
        def art(seed):
            # 横向拉长的墨迹，粗细长短不一，像成片的笔触。
            field = gaussian_filter(np.random.default_rng(seed).normal(size=(1400, 400)), (4, 14))
            return np.where(field > .3 * field.std(), 20, 255).astype(np.uint8)

        whole, other = art(1), art(2)
        left = image(whole[70:1270, :200])
        # 只找位移，比自动推荐的 ±48 多找一倍，超出时不给结果。
        for shift in (0, 14, -23, 48, -70):
            with self.subTest(shift=shift):
                right = image(whole[70 + shift:1270 + shift, 200:])
                self.assertEqual(seam_joint.choose_flush([left, right], False, [0, 0]), shift)
        self.assertIsNone(seam_joint.choose_flush([left, image(other[70:1270, 200:])], False, [0, 0]))

    def test_another_estimate_nearby_settles_a_close_call(self):
        pages = [image(page(art=0), True), image(page(art=0))]
        zero = seam_joint.FLUSH_OFFSET
        maps = np.zeros((2 * zero + 1, 2))
        maps[zero - 9], maps[zero + 20] = .40, .33
        with patch.object(seam_joint, "_dense_maps", return_value=(maps,)):
            for guess, expected in ((None, None), (30, None), (-16, -9), (-9, -9)):
                with self.subTest(guess=guess):
                    self.assertEqual(seam_joint.choose_flush(pages, False, [0, 0], guess=guess), expected)

    def test_visible_paper_rules_out_a_slim_black_gap(self):
        wide, bleed = page(art=40), page(art=0, seed=2)
        # (右页, 联合估计, 附近的贴合峰值, 最后采用的位移和间距)
        cases = ((page(art=30, seed=2), (-16, 2), -9, (-9, 0)), (page(art=30, seed=2), (-8, 12), None, (-8, 0)),
                 (bleed, (41, 3), None, (41, 0)), (page(art=30, seed=2), (5, 30), None, (5, 30)))
        for right, found, shift, expected in cases:
            with self.subTest(found=found, shift=shift), \
                    patch.object(spread, "choose_joint", return_value=found) as joint, \
                    patch.object(spread, "choose_flush", side_effect=lambda *_, guess=None: guess and shift):
                info = spread._fit_join(pair(wide, right), dict(vertical=False), 400)[0].info
                self.assertEqual((info.get("offset", 0), info.get("gap", 0)), expected)
                # 右页看不出丢没丢，齐边又没有改变裁量时，不替联合估计断定没有缺条。
                self.assertEqual(joint.call_args.args[-1], right is not bleed)
        # 两页都印到扫描边缘时看不出有没有缺条，照旧补缝。
        with patch.object(spread, "choose_joint", return_value=(0, 12)) as joint:
            info = spread._fit_join(pair(page(art=0), bleed), dict(vertical=False), 400)[0].info
            self.assertEqual(info.get("gap"), 12)
            self.assertFalse(joint.call_args.args[-1])

    def test_cutting_into_the_art_keeps_the_shift_of_the_edge(self):
        pages = pair(page(), page(art=40, seed=2))
        edge = round(spread._cut_edges(pages, False)[0][0])
        for trim, expected in (([ART, 40], [[ART, 40]]), ([ART + 12, 40], [[edge, 40], [ART + 12, 40]])):
            with self.subTest(trim=trim), patch.object(spread, "choose_flush", return_value=None) as flush:
                spread._fit_join(pages, dict(vertical=False, trim=trim), 400)
                self.assertEqual([call.args[2] for call in flush.call_args_list], expected)
        with patch.object(spread, "choose_flush", return_value=-7) as flush:
            info = spread._fit_join(pages, dict(vertical=False, trim=[ART + 12, 40]), 400)[0].info
            self.assertEqual((flush.call_count, info["offset"], info.get("gap", 0)), (1, -7, 0))

    def test_a_few_extra_pixels_do_not_change_the_estimate(self):
        # (按齐边裁量估计, 按原裁量估计, 最后采用)，都是 (位移, 间距)。齐边多裁 4 像素，要从间距里扣掉。
        straight = (((0, 0), (-4, 27), (-4, 23)), ((0, 45), (9, 0), (9, 0)), ((0, 0), (-4, 0), (-4, 0)),
                    ((6, 0), (9, 7), (6, 0)), ((0, 0), (2, 0), (0, 0)), ((6, 25), (9, 27), (6, 25)))
        # 摆正搬动过画面，原裁量处的位移不可用，只能取消新冒出来的黑缝。
        levelled = (((0, 45), (9, 0), (0, 0)), ((0, 20), (9, 27), (0, 20)), ((0, 0), (-9, 27), (0, 0)))
        flat, slanted = pair(page(art=4), page(art=0, seed=2)), pair(page(16), page(-22, seed=2))
        for pages, cases in ((flat, straight), (slanted, levelled)):
            for more, less, expected in cases:
                with self.subTest(lean=pages is slanted, more=more, less=less):
                    trim, rough = [64, 60], [60, 60]
                    self.assertEqual(self.estimate(pages, trim, rough, more, less), (trim, *expected))
        # 多裁得太多，或用户自己定了裁量时，不再回头估计。
        self.assertEqual(self.estimate(flat, [100, 60], [60, 60], (0, 45), (9, 0)), ([100, 60], 0, 45))
        self.assertEqual(self.estimate(flat, [64, 60], [60, 60], (0, 45), (9, 0), trim=[64, 60]), ([64, 60], 0, 45))
        # 用户定好位移时只按原裁量核对间距。
        self.assertEqual(self.estimate(flat, [64, 60], [60, 60], (5, 0), (5, 27), offset=5), ([64, 60], 5, 23))

    def estimate(self, pages, cut, rough, more, less, **spec):
        found = lambda cuts: more if cuts == cut else less
        with patch.object(spread, "_find_trim", return_value=(cut, [], False, rough)), \
                patch.object(spread, "_levelled", return_value=True), \
                patch.object(spread, "choose_flush", return_value=None), \
                patch.object(spread, "choose_alignment", side_effect=lambda p, v, cuts: (found(cuts)[0], 0)), \
                patch.object(spread, "choose_spacing", side_effect=lambda p, v, cuts, *_, **k: (cuts, found(cuts)[1])), \
                patch.object(spread, "choose_joint", return_value=None):
            preview, _, got = spread._fit_join(pages, dict(spec, vertical=False), 400)
        self.assertEqual("lean" in preview.info, pages[0].tobytes() == image(page(16), True).tobytes())
        self.assertNotIn("suggested_trim", preview.info)
        return got, preview.info.get("offset", 0), preview.info.get("gap", 0)


class LeanBookTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src, self.dst = (Path(temp.name) / name for name in ("pages.cbz", "joined.cbz"))

    def book(self, pages, vertical, angles):
        self.originals = [p.rotate(a, expand=True) for p, a in zip(pages, angles)]
        names = ["2.png", "1.png"]
        with ZipFile(self.src, "w") as z:
            for name, page in zip(names, self.originals):
                z.writestr(name, encode(page))
        return dict(names=names, angles=angles, vertical=vertical, stamp=stamp(self.src))

    def test_preview_queue_write_and_split(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                leans = (16, -22)
                base = self.book(pair(page(leans[0]), page(leans[1], seed=2), vertical), vertical, [90, 270])
                preview, size, trim = spread.preview_join(self.src, base)
                lean = preview.info["lean"]
                for got, want in zip(lean, leans):
                    self.assertAlmostEqual(got, want, delta=2)
                spec = dict(base, trim=trim, lean=lean)
                _, _, details = spread.render_join(self.src, self.dst, spec)
                self.assertEqual((details["lean"], details["trim"]), (lean, trim))
                spread.check_details(details, "1.png")
                with ZipFile(self.src) as z, neighbors._queued_image(z, "1.png", spec) as queued, \
                        read_page(self.dst, "1.png", max_side=10000) as saved:
                    self.assertTrue(queued.tobytes() == saved.tobytes())
                    self.assertEqual(saved.size, size)
                    for i, original in enumerate(self.originals):
                        with spread.restore_part(saved, details, i) as part:
                            self.assertEqual(part.size, original.size)
                            self.assertTrue(part.tobytes() == original.tobytes())
                # 摆正幅度须与预览一致，不裁边就保留原页。
                with self.assertRaisesRegex(ValueError, "摆正"):
                    spread.render_join(self.src, self.dst, dict(spec, lean=[lean[0] + 1, lean[1]]))
                with ZipFile(self.src) as z, neighbors._queued_image(z, "1.png", base) as plain:
                    w, h = self.originals[0].size
                    self.assertEqual(plain.size, (h, 2 * w) if vertical else (2 * h, w))

    def test_manual_cut_of_straightened_pages_writes_back_and_splits(self):
        base = self.book(pair(page(18), page(-9, seed=2)), False, [0, 0])
        auto, _, trim = spread.preview_join(self.src, base)
        # 一侧多裁、一侧少裁，摆正幅度不变。
        final = [trim[0] + 25, trim[1] - 20]
        preview, size, given = spread.preview_join(self.src, dict(base, trim=final))
        self.assertEqual((given, preview.info["lean"]), (final, auto.info["lean"]))
        gap, offset = preview.info.get("gap", 0), preview.info.get("offset", 0)
        spec = dict(base, trim=final, lean=preview.info["lean"], offset=offset,
                    tuning=dict(model=spread.SEAM_VERSION, spacing=dict(auto=gap, final=gap, manual=False),
                                offset=dict(auto=offset, final=offset, manual=False),
                                trim=dict(auto=trim, final=final, manual=True)))
        if gap:
            spec.update(gap=gap, gap_color=preview.info["gap_color"])
        _, _, details = spread.render_join(self.src, self.dst, spec)
        level = spread._straighten(self.originals, False, spec["lean"])
        with read_page(self.dst, "1.png", max_side=10000) as saved:
            for i, original in enumerate(self.originals):
                with spread.restore_part(saved, details, i) as part:
                    self.assertEqual(part.size, original.size)
                    # 多裁掉的画面无法找回，其余像素都回到原位。
                    box = (0, 0, 600 - final[0], LENGTH) if i == 0 else (final[1], 0, 600, LENGTH)
                    with seam_edge.lean_page(part, False, i == 0, spec["lean"][i]) as again:
                        self.assertTrue(again.crop(box).tobytes() == level[i].crop(box).tobytes())
        # 两侧都调成 0 就是原页。
        self.assertNotIn("lean", spread.preview_join(self.src, dict(base, trim=[0, 0]))[0].info)

    def test_flat_edges_leave_the_pages_alone(self):
        base = self.book(pair(page(), page(seed=2)), False, [0, 0])
        with patch.object(spread, "lean_page", side_effect=AssertionError("不该搬动画面")):
            preview, _, trim = spread.preview_join(self.src, base)
        self.assertNotIn("lean", preview.info)
        self.assertTrue(all(trim))
