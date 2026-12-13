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
        for distance in (0, 1, 8, 15, 16, 17, 26, 44):
            for black in (True, False):
                pages = pair(distance, black)
                for angle in (0, 90, 180, 270):
                    with self.subTest(distance=distance, black=black, angle=angle):
                        images = [p.rotate(-angle, expand=True) for p in pages]
                        if angle >= 180:
                            images.reverse()
                        self.assertEqual(spacing(images, bool(angle % 180)), distance-16)

    def test_can_expand_even_if_no_rim_detected(self):
        pages = pair(28, rims=(0, 0))
        self.assertEqual(spread._join_edges(pages, False)[0], [0, 0])
        self.assertEqual(spacing(pages), 28)
        self.assertEqual(spacing(pages, limit=0), 0)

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

    def test_only_preview_optimizes_and_manual_value_wins_on_write(self):
        with TemporaryDirectory() as folder:
            src, dst = (Path(folder) / name for name in ("before.cbz", "after.cbz"))
            for distance, expected in ((8, -8), (16, 0), (44, 28)):
                with ZipFile(src, "w") as archive:
                    for name, page in zip(("1.png", "2.png"), pair(distance)):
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
                    _, _, details = spread.render_join(src, dst, dict(spec, gap=1, gap_color="black"))
                    self.assertEqual(details["output_size"], [433, 512])
                    choose.assert_called_once()
