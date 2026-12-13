from io import BytesIO
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageOps, PngImagePlugin
from comicfix.rotation import FORMATS, prepare_image, rotate_image


def encode(image, fmt, **kwargs):
    output = BytesIO()
    image.save(output, format=fmt, **kwargs)
    return output.getvalue()


def pattern(size):
    # 各像素有不同的亮度，包含四角和最后一行、列。
    page = Image.new("L", size)
    page.putdata([(i * 7) % 251 for i in range(page.width * page.height)])
    return page


class RotationTests(unittest.TestCase):
    def test_full_page_and_edges(self):
        for fmt in FORMATS:
            data = encode(pattern((10, 20)), fmt, lossless=True, quality=95)
            self.assertIs(rotate_image(data, 0), data)
            original = prepare_image(data)
            for angle in (90, 180, 270):
                with self.subTest(fmt=fmt, angle=angle):
                    result = rotate_image(data, angle)
                    expected = original.rotate(-angle, expand=True)
                    with Image.open(BytesIO(result)) as saved:
                        self.assertEqual(saved.format, fmt)
                        self.assertEqual(saved.size, (10, 20) if angle == 180 else (20, 10))
                        diff = ImageChops.difference(expected, saved.convert("RGB"))
                        self.assertLessEqual(max(end for _, end in diff.getextrema()),
                                             4 if fmt == "JPEG" else 0)

    def test_exif_mirror_and_rotation_composition(self):
        for fmt, size in (("JPEG", (32, 48)), ("JPEG", (10, 20)), ("PNG", (10, 20))):
            for orientation in range(1, 9):
                exif = Image.Exif()
                exif[274] = orientation
                exif[256], exif[257] = size
                exif[34665] = {40962: size[0], 40963: size[1]}
                exif[315] = "artist"
                data = encode(pattern(size), fmt, exif=exif, quality=93, icc_profile=b"example")
                visible = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
                self.assertEqual(prepare_image(data), visible)
                for angle in (90, 180, 270):
                    with self.subTest(fmt=fmt, size=size, orientation=orientation, angle=angle):
                        expected = visible.rotate(-angle, expand=True)
                        result = rotate_image(data, angle)
                        with Image.open(BytesIO(result)) as saved:
                            self.assertEqual(saved.info["icc_profile"], b"example")
                            corrected = saved.getexif()
                            self.assertEqual(corrected.get(274, 1), 1)
                            self.assertEqual(corrected[315], "artist")
                            self.assertEqual((corrected[256], corrected[257]), expected.size)
                            nested = corrected.get_ifd(34665)
                            self.assertEqual((nested[40962], nested[40963]), expected.size)
                            self.assertEqual(saved.size, expected.size)
                            diff = ImageChops.difference(expected, saved.convert("RGB"))
                            self.assertLessEqual(max(end for _, end in diff.getextrema()),
                                                 4 if fmt == "JPEG" else 0)

    def test_jpeg_aligned_is_reversible(self):
        data = encode(pattern((32, 48)), "JPEG", comment=b"note", progressive=True)
        result = rotate_image(rotate_image(data, 90), 270)
        self.assertEqual(prepare_image(result), prepare_image(data))
        with Image.open(BytesIO(result)) as saved:
            self.assertEqual(saved.info["comment"], b"note")
            self.assertTrue(saved.info["progressive"])

    def test_grayscale_png_preserves_depth(self):
        page = Image.frombytes("I;16", (3, 1), bytes([0, 0, 0, 128, 255, 255]))
        data = encode(page, "PNG")
        self.assertEqual(prepare_image(data).getpixel((1, 0)), (128, 128, 128))
        with Image.open(BytesIO(rotate_image(data, 90))) as saved:
            self.assertEqual(saved.mode, "I;16")
            self.assertEqual(saved.size, (1, 3))
            self.assertEqual(saved.tobytes(), page.tobytes())

    def test_xmp_only(self):
        xmp = b'<example tiff:Orientation="6"/>'
        data = encode(pattern((32, 48)), "JPEG", xmp=xmp)
        self.assertEqual(prepare_image(data).size, (48, 32))
        result = rotate_image(data, 90)
        with Image.open(BytesIO(result)) as saved:
            self.assertEqual(saved.getexif().get(274, 1), 1)
            self.assertEqual(saved.size, (32, 48))

    def test_alpha_retained_and_ai_sees_white(self):
        page = pattern((10, 20)).convert("RGBA")
        page.putpixel((0, 0), (15, 2, 78, 0))
        page.putpixel((9, 19), (12, 4, 170, 123))
        for fmt in ("PNG", "WEBP"):
            info = PngImagePlugin.PngInfo()
            info.add_itxt("Title", "漫画标题")
            data = encode(page, fmt, pnginfo=info, lossless=True, exact=True)
            self.assertEqual(prepare_image(data).getpixel((0, 0)), (255, 255, 255))
            with Image.open(BytesIO(rotate_image(data, 90))) as saved:
                self.assertEqual(saved.convert("RGBA").tobytes(),
                                 page.transpose(Image.Transpose.ROTATE_270).tobytes())
                if fmt == "PNG":
                    self.assertEqual(saved.text["Title"], "漫画标题")

    def test_fail_closed(self):
        data = encode(pattern((10, 20)), "PNG")
        with self.assertRaises(ValueError):
            rotate_image(data, 45)
        with self.assertRaises(ValueError):
            prepare_image(b"invalid")
        with patch("comicfix.rotation.MAX_PIXELS", 199), self.assertRaises(ValueError):
            prepare_image(data)
        animated = encode(pattern((10, 20)), "GIF", save_all=True,
                          append_images=[Image.new("L", (10, 20))])
        with self.assertRaises(ValueError):
            rotate_image(animated, 90)


if __name__ == "__main__":
    unittest.main()
