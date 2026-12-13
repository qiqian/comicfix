"""自动调距只在进入预览时计算。用已知缺口的斜线验证原像素距离。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from comicfix import seam_fit, spread
from comicfix.ledger import stamp


def pair(distance, black=False, rims=(6, 10)):
    """两段边缘之间实际空白为 sum(rims)，画线延长后相距 distance。"""
    pages = []
    y, x = np.mgrid[:512, :216]
    for i, cut in enumerate(rims):
        d = x if i else 215-x
        pos = d-cut+distance+1 if i else cut-d
        gray = np.full((512, 216), 255, np.uint8)
        for offset, slope in [(60, 1), (132, -1), (246, .5), (315, -.5), (408, 1), (464, -1)]:
            gray[np.abs(y - offset - np.rint(pos*slope)) <= 3] = 0
        gray[d < cut] = 0 if black else 255
        pages.append(Image.fromarray(gray).convert("RGB"))
    return pages


def spacing(pages, vertical=False, limit=spread.MAX_GAP):
    trim, bands, black = spread._join_edges(pages, vertical)
    cuts, gap = seam_fit.choose_spacing(pages, vertical, trim, bands, black=black, max_gap=limit)
    return gap - sum(cuts)


class SpacingTests(TestCase):
    def test_contract_keep_and_expand_on_both_axes(self):
        for distance in (0, 1, 2, 3, 8, 14, 15, 16, 17, 18, 19, 26, 44, 65):
            for black in (True, False):
                pages = pair(distance, black)
                for angle in (0, 90, 180, 270):
                    with self.subTest(distance=distance, black=black, angle=angle):
                        images = [p.rotate(-angle, expand=True) for p in pages]
                        if angle >= 180:
                            images.reverse()
                        # 白纸边先全裁，黑边才相对原图增减。只抹掉自动新增的 1、2 像素。
                        extra = distance-16 if black else distance
                        expected = (0 if extra in (1, 2) else min(extra, 45)) - (0 if black else 16)
                        self.assertEqual(spacing(images, bool(angle % 180)), expected)

    def test_can_expand_even_if_no_rim_detected(self):
        pages = pair(28, rims=(0, 0))
        self.assertEqual(spread._join_edges(pages, False)[0], [0, 0])
        self.assertEqual(spacing(pages), 28)
        self.assertEqual(spacing(pages, limit=0), 0)

    def test_three_scales_confirm_the_cap_despite_sparse_exact_peak(self):
        # 普通、细线、平滑三组的峰值分别为 60、77、50。只有两段恰好支持 60，
        # 其余长线也能确认至少要加 45。已有黑边时上限只限制新增量。
        def pairs(distances, parallel=False):
            y = np.arange(100, 1200, 200)
            slope = np.full(6, .44) if parallel else np.array([.43, -.36, .54, -.51, .68, -.66])
            weight = np.array([.17, .17, .12, .13, .14, .14])
            return [(y, y + slope * distances, slope, weight)]

        sides = [np.zeros((40, 1230, 3))] * 2
        sparse = [60, 60, 15, 30, 88, 100]
        for original, third, expected in ((0, 50, 45), (5, 50, 50), (0, 18, None)):
            with self.subTest(original=original, third=third):
                votes = [pairs(sparse), pairs(77), pairs(third)]
                with patch.object(seam_fit, "_line_pairs", side_effect=votes):
                    distance = seam_fit._inset_distance(sides, np.arange(97 + original), original)
                self.assertEqual(distance, expected)
        # 只有平行线时，三个峰值都要有充分支持才可忽略超限后的宽度分歧。
        for first, expected in ((sparse, None), (60, 45)):
            votes = [pairs(distance, parallel=True) for distance in (first, 77, 50)]
            with patch.object(seam_fit, "_line_pairs", side_effect=votes):
                self.assertEqual(seam_fit._inset_distance(sides, np.arange(97), 0), expected)

    def test_wide_binding_compares_original_outside_search_range(self):
        pages = []
        for i, page in enumerate(pair(0, rims=(0, 0))):
            padded = Image.new("RGB", (600, page.height), "white")
            padded.paste(page, (110 if i else 600 - 110 - page.width, 0))
            pages.append(padded)
        self.assertEqual(spacing(pages), -220)

    def test_blank_or_unrelated_edges_do_not_add_space(self):
        for color in ("white", "black"):
            self.assertEqual(spacing([Image.new("RGB", (216, 512), color)] * 2), 0)
        rng = np.random.default_rng(9)
        self.assertEqual(spacing([Image.fromarray(rng.integers(0, 256, (512, 216, 3), np.uint8))
                                  for _ in range(2)]), 0)

    def test_aligned_tips_take_priority_over_disconnected_strokes(self):
        pages = pair(30, rims=(0, 0))
        for i, tip in enumerate(pair(0, rims=(0, 0))):
            x = 0 if i else tip.width - 12
            pages[i].paste(tip.crop((x, 0, x+12, tip.height)), (x, 0))
        self.assertEqual(spacing(pages), 0)

    def test_white_margins_are_removed_before_spacing(self):
        with TemporaryDirectory() as folder:
            src, dst = (Path(folder) / name for name in ("before.cbz", "after.cbz"))
            for distance, expected in ((1, 0), (2, 0), (3, 3), (16, 16), (65, 45)):
                with ZipFile(src, "w") as archive:
                    for name, page in zip(("1.png", "2.png"), pair(distance)):
                        data = BytesIO()
                        page.save(data, "PNG")
                        archive.writestr(name, data.getvalue())
                spec = dict(names=["1.png", "2.png"], vertical=False, angles=[0, 0], stamp=stamp(src))
                image, size, trim = spread.preview_join(src, spec)
                self.assertTrue(image.info["base_trim"])
                self.assertEqual(trim, [6, 10])
                self.assertEqual(size, (416, 512))
                self.assertEqual(image.info.get("gap", 0), expected)
                spec["trim"] = trim
                if expected:
                    spec.update(gap=expected, gap_color=image.info["gap_color"])
                kept, _, details = spread.render_join(src, dst, spec)
                self.assertEqual(details["output_size"], [416 + expected, 512])
                with ZipFile(dst) as archive, Image.open(BytesIO(archive.read(kept))) as written:
                    self.assertEqual(written.tobytes(), image.info.get("spaced", image).tobytes())

    def test_only_preview_optimizes_and_manual_value_wins_on_write(self):
        with TemporaryDirectory() as folder:
            src, dst = (Path(folder) / name for name in ("before.cbz", "after.cbz"))
            for distance, expected in ((8, -8), (16, 0), (17, 0), (18, 0), (44, 28)):
                with ZipFile(src, "w") as archive:
                    for name, page in zip(("1.png", "2.png"), pair(distance, black=True)):
                        data = BytesIO()
                        page.save(data, "PNG")
                        archive.writestr(name, data.getvalue())
                spec = dict(names=["1.png", "2.png"], vertical=False, angles=[0, 0], stamp=stamp(src))
                with patch.object(spread, "choose_spacing", wraps=seam_fit.choose_spacing) as choose:
                    image, size, trim = spread.preview_join(src, spec)
                    self.assertEqual(trim, [6, 10])
                    self.assertEqual(size, (416, 512))
                    self.assertEqual(image.info["untrimmed"].size, (432, 512))
                    if expected < 0:
                        self.assertEqual(image.info["suggested_trim"], [3, 5])
                        self.assertEqual(image.info["adjusted"].size, (424, 512))
                    elif expected > 0:
                        self.assertEqual(image.info["gap"], expected)
                        self.assertEqual(image.info["spaced"].size, (460, 512))
                    else:
                        self.assertFalse(image.info["prefer_trim"])
                        self.assertNotIn("gap", image.info)
                    manual = {18: 2, 44: 96}.get(distance, 1)
                    _, _, details = spread.render_join(src, dst, dict(spec, gap=manual, gap_color="black"))
                    self.assertEqual(details["output_size"], [432 + manual, 512])
                    choose.assert_called_once()
