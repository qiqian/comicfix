"""手动调节接缝只操作当前缩略图。"""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from comicfix import neighbors, spread


class NeighborSpacingTests(TestCase):
    def test_sloping_gap_follows_the_actual_cut_on_both_axes(self):
        from test_seam import complementary
        for vertical in (False, True):
            pages = complementary()
            if vertical:
                pages = [p.transpose(Image.Transpose.TRANSPOSE) for p in pages]
            trim, bands, _ = spread._join_edges(pages, vertical)
            self.assertTrue(bands)
            base, boxes = spread._assemble(pages, vertical, trim, bands)
            for gap in (1, 9):
                spaced, size = neighbors.space_preview(base, base.size, boxes[1][int(vertical)],
                                                       vertical, gap, "black", bands=bands)
                expected, _ = spread._assemble(pages, vertical, trim, bands, gap=gap)
                self.assertEqual(size, expected.size)
                self.assertEqual(spaced.tobytes(), expected.tobytes())

    def test_unequal_rotated_pages_match_assembly_on_both_axes(self):
        a = Image.new("RGB", (12, 19), "red").rotate(-90, expand=True)
        b = Image.new("RGB", (17, 15), "blue")
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                image, size = neighbors.spread_preview([a, b], [a.size, b.size], vertical)
                base = image.tobytes()
                extent = a.size[int(vertical)]
                for color in ("white", "black"):
                    spaced, actual = neighbors.space_preview(image, size, extent, vertical, 6, color)
                    expected, _ = spread._assemble([a, b], vertical, [0, 0], gap=6, gap_color=color)
                    self.assertEqual(actual, expected.size)
                    self.assertEqual(spaced.size, actual)
                    self.assertEqual(spaced.tobytes(), expected.tobytes())
                clipped, actual = neighbors.clip_preview(image, size, extent, vertical, [2, 4])
                expected, _ = spread._assemble([a, b], vertical, [2, 4])
                self.assertEqual(actual, expected.size)
                self.assertEqual(clipped.size, actual)
                self.assertEqual(clipped.tobytes(), expected.tobytes())
                self.assertEqual(image.tobytes(), base)

    def test_scaled_preview_preserves_outer_edges_and_reports_exact_original_pixels(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                image = Image.new("L", (1, 20) if vertical else (20, 1))
                image.putdata(range(1, 21))
                size = (5, 100) if vertical else (100, 5)
                args = image, size, 35, vertical
                with patch.object(Image.Image, "resize", side_effect=AssertionError):
                    clipped, actual = neighbors.clip_preview(*args, (5, 10))
                    self.assertEqual(actual, (5, 85) if vertical else (85, 5))
                    self.assertEqual(clipped.tobytes(), bytes([*range(1, 7), *range(10, 21)]))
                    for gap, width in ((1, 1), (15, 3), (96, 19)):
                        spaced, actual = neighbors.space_preview(*args, gap, "white")
                        self.assertEqual(actual, (5, 100 + gap) if vertical else (100 + gap, 5))
                        self.assertEqual(spaced.tobytes(), bytes(range(1, 8)) + b"\xff"*width + bytes(range(8, 21)))
                    reset, actual = neighbors.clip_preview(*args, (0, 0))
                    self.assertEqual(actual, size)
                    self.assertEqual(reset.tobytes(), image.tobytes())

    def test_invalid_gap_or_crop(self):
        args = Image.new("RGB", (20, 10)), (200, 100), 75, False
        for gap, color in ((0, "black"), (97, "white"), (True, "black"), (1, "red")):
            with self.assertRaises(ValueError):
                neighbors.space_preview(*args, gap, color)
        for trim in ([1], [1, -1], [1, 1.5], [75, 0], [0, 125]):
            with self.assertRaises(ValueError):
                neighbors.clip_preview(*args, trim)
