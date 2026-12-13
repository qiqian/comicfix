"""用合成像素验证新拼接及旧拼接去白边。测试书只存在于临时目录。"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from comicfix import spread
from comicfix.ledger import stamp
from comicfix.viewer import read_page
from test_spread_epub import cover_sources, sources, FIRST, SECOND, KEPT, OPF


def encode(image, fmt="PNG"):
    buffer = BytesIO()
    image.save(buffer, fmt, quality=98)
    return buffer.getvalue()


def pair(vertical=False):
    first = Image.new("RGB", (122, 135), "black")
    second = Image.new("RGB", (104, 151), "navy")
    if vertical:
        first.paste("white", (0, 129, 122, 135))
        second.paste("white", (0, 0, 104, 5))
    else:
        first.paste("white", (116, 0, 122, 135))
        second.paste("white", (0, 0, 5, 151))
    # 外沿有白边也不能受影响。
    first.paste("white", (0, 0, 4, 4))
    return first, second


def complementary():
    # 每段的两张图都有画线一直延伸到纸边，纸边一边渐宽、一边渐窄。
    left = Image.new("RGB", (300, 600), "black")
    right = Image.new("RGB", (310, 600), "navy")
    for start, shift in ((0, 0), (200, 2), (400, 4)):
        left.paste("white", (290-shift, start, 300, start+200))
        right.paste("white", (0, start, 16-shift, start+200))
    return left, right


class SeamTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_rotated_pixel_roundtrip(self):
        path, saved = self.root / "test.cbz", self.root / "accepted.cbz"
        for vertical in (False, True):
            for angles in ([0, 90], [270, 180], [90, 270], [180, 0]):
                with self.subTest(vertical=vertical, angles=angles):
                    originals = [im.rotate(a, expand=True) for im, a in zip(pair(vertical), angles)]
                    names = ["02.png", "01.png"]
                    with ZipFile(path, "w") as z:
                        for name, im in zip(names, originals):
                            z.writestr(name, encode(im))
                    original_bytes = path.read_bytes()
                    spec = dict(names=names, angles=angles, vertical=vertical, stamp=stamp(path))
                    preview, size, trim = spread.preview_join(path, spec)
                    self.assertEqual(path.read_bytes(), original_bytes)
                    self.assertNotIn("seam", preview.info)
                    self.assertEqual(trim, [6, 5])
                    self.assertEqual(size, (122, 275) if vertical else (215, 151))
                    first, _, details = spread.render_join(path, saved, dict(spec, trim=trim))
                    self.assertEqual(first, names[1])
                    spread.check_details(details, first)
                    with read_page(saved, first) as result:
                        self.assertEqual(result.size, size)
                        self.assertEqual(result.tobytes(), preview.tobytes())
                        for i, expected in enumerate(originals):
                            with spread.restore_part(result, details, i) as restored:
                                self.assertEqual(expected.size, restored.size)
                                self.assertEqual(expected.tobytes(), restored.tobytes())
                        with self.assertRaisesRegex(ValueError, "未检测到"):
                            spread._trimmed(result, details)

    def test_avoid_nonwhite_and_large_margins(self):
        first, second = pair()
        first.putpixel((121, 80), (10, 10, 10))
        self.assertEqual(spread._detect((first, second), False), [0, 5])
        first.paste("white", (80, 0, 122, 135))
        second.paste((251, 245, 206), (0, 0, 5, 151))
        self.assertEqual(spread._detect((first, second), False), [0, 0])
        second.paste("white", (0, 0, 104, 151))
        self.assertEqual(spread._detect((first, second), False), [0, 0])
        first, second = pair(True)
        first.paste((246, 246, 246), (0, 129, 122, 135))
        self.assertEqual(spread._detect((first, second), True), [6, 5])
        compressed = [im.convert("RGB") for im in (Image.open(BytesIO(encode(page, "JPEG"))) for page in pair())]
        a, b = spread._detect(compressed, False)
        self.assertTrue(0 < a <= 6 and 0 < b <= 5)

    def test_wide_asymmetric_noisy_paper(self):
        first = Image.new("RGB", (3200, 1024), "black")
        second = Image.new("RGB", (1152, 960), "navy")
        rng = np.random.default_rng(74)
        paper = rng.normal(232, 4, (1024, 533, 3)).clip(0, 255).astype("uint8")
        paper[::79, 15::53] = 8
        paper[80:82, 489:491] = 40
        paper[127, -1] = 0
        first.paste(Image.fromarray(paper), (3200-533, 0))
        second.paste((248, 246, 242), (0, 0, 17, 960))
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                pages = [p.transpose(Image.Transpose.TRANSPOSE) if vertical else p
                         for p in (first, second)]
                trim = spread._detect(pages, vertical)
                self.assertEqual(trim, [533, 17])
                joined, boxes = spread._assemble(pages, vertical, trim)
                with joined:
                    split = boxes[1][int(vertical)]
                    for at, color in [(split-1, (0, 0, 0)), (split, (0, 0, 128))]:
                        self.assertEqual(joined.getpixel((512, at) if vertical else (at, 512)), color)
        path, saved = self.root / "wide.cbz", self.root / "joined.cbz"
        with ZipFile(path, "w") as z:
            z.writestr("1.png", encode(first))
            z.writestr("2.png", encode(second))
        spec = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp=stamp(path))
        preview, size, trim = spread.preview_join(path, spec, max_side=300)
        with preview:
            self.assertEqual(preview.width, 300)
            self.assertEqual(size, (3802, 1024))
            self.assertEqual(trim, [533, 17])
        _, _, details = spread.render_join(path, saved, dict(spec, trim=trim))
        self.assertEqual(details["output_size"], list(size))
        self.assertEqual(details["boxes"][1], [2667, 32, 3802, 992])

    def test_jpeg_color_bleed(self):
        for color, quality in [("black", 75), ("navy", 75), ("red", 90)]:
            with self.subTest(color=color, quality=quality):
                page = Image.new("RGB", (1024, 512), color)
                page.paste((239, 239, 239), (0, 0, 171, 512))
                buf = BytesIO()
                page.save(buf, "JPEG", quality=quality)
                with Image.open(buf) as compressed:
                    self.assertEqual(spread._detect([compressed, compressed], False), [0, 171])

    def test_scan_rim_at_corner_and_real_lines(self):
        for y, color, amount in ((899, (220,)*3, 44), (0, (220,)*3, 44),
                                 (898, (220,)*3, 0), (899, (0,)*3, 0),
                                 (0, (245, 230, 204), 0)):
            first = Image.new("RGB", (700, 900), "black")
            second = Image.new("RGB", (704, 900), "navy")
            first.paste("white", (656, 0, 700, 900))
            second.paste("white", (0, 0, 39, 900))
            first.paste(color, (656, y, 700, y+1))
            for vertical in (False, True):
                with self.subTest(y=y, color=color, vertical=vertical):
                    pages = [p.transpose(Image.Transpose.TRANSPOSE) if vertical else p
                             for p in (first, second)]
                    self.assertEqual(spread._plan(pages, vertical), ([amount, 39], []))
                    compressed = [spread.prepare_image(encode(p, "JPEG")) for p in pages]
                    self.assertEqual(spread._detect(compressed, vertical), [amount, 39])

    def test_slanted_seam_preview_restore_and_legacy(self):
        path, dest = self.root / "orig.cbz", self.root / "merged.cbz"
        names = ["1.png", "2.png"]
        for vertical in (False, True):
            for reverse in (False, True):
                with self.subTest(vertical=vertical, reverse=reverse):
                    pages = complementary()
                    if reverse:
                        pages = [p.transpose(Image.Transpose.FLIP_TOP_BOTTOM) for p in pages]
                    if vertical:
                        pages = [p.transpose(Image.Transpose.TRANSPOSE) for p in pages]
                    angles = [90, 270]
                    originals = [im.rotate(a, expand=True) for im, a in zip(pages, angles)]
                    with ZipFile(path, "w") as z:
                        for name, im in zip(names, originals):
                            z.writestr(name, encode(im))
                    spec = dict(names=names, angles=angles, vertical=vertical, stamp=stamp(path))
                    preview, size, trim = spread.preview_join(path, spec)
                    self.assertEqual(trim, [10, 16])
                    self.assertEqual(size, (600, 584) if vertical else (584, 600))
                    _, _, details = spread.render_join(path, dest, dict(spec, trim=trim))
                    spread.check_details(details, names[0])
                    self.assertEqual(len(details["seam"]), 2)
                    self.assertEqual(preview.info["seam"], details["seam"])
                    with read_page(dest, names[0]) as result:
                        self.assertEqual(preview.tobytes(), result.tobytes())
                        self.assertFalse((np.asarray(result) == 255).any())
                        for i, original in enumerate(originals):
                            with spread.restore_part(result, details, i) as part:
                                self.assertEqual(part.size, original.size)
                                self.assertEqual(part.tobytes(), original.tobytes())
                        with self.assertRaisesRegex(ValueError, "未检测到"):
                            spread._trimmed(result, details)
                    # 旧的直切已经把右页裁到笔尖，仅剩斜边和左页的白纸。
                    legacy, boxes = spread._assemble(pages, vertical, [4, 12])
                    prev = dict(details, trim=[4, 12], output_size=list(legacy.size), boxes=boxes)
                    del prev["seam"]
                    with legacy:
                        rejoined, updated = spread._trimmed(legacy, prev, trim)
                    with rejoined, preview:
                        self.assertEqual(updated, details)
                        self.assertEqual(rejoined.tobytes(), preview.tobytes())
        for invalid in ([], [[1, 3, -2]], [[2, 3, 17]], [[2, 601, 3]],
                        [[0, 100, 2], [99, 200, 3]], [[1, 3, True]]):
            with self.subTest(seam=invalid), self.assertRaisesRegex(ValueError, "接缝"):
                spread.check_details(dict(details, seam=invalid), names[0])

    def test_no_overlap_on_noncomplementary_edges(self):
        first, second = complementary()
        different_height = second.crop((0, 0, 310, 590))
        self.assertEqual(spread._plan((first, different_height), False), ([10, 12], []))
        for color in ((0, 0, 0), (248, 248, 248), (255, 252, 254)):
            # 即使只有一行两侧都没有可让出的白纸，也不能覆盖该行的笔尖。
            with first.copy() as marked:
                marked.putpixel((289, 501), color)
                self.assertEqual(spread._plan((marked, second), False), ([10, 12], []))

    def test_sloped_paper_across_whole_height(self):
        first = Image.new("RGB", (300, 600), "black")
        second = first.copy()
        for y in range(600):
            shift = y // 100
            first.paste("white", (290-shift, y, 300, y+1))
            second.paste("white", (0, y, 17-shift, y+1))
        trim, bands = spread._plan((first, second), False)
        self.assertEqual(trim, [10, 17])
        self.assertEqual(len(bands), 5)
        joined, _ = spread._assemble((first, second), False, trim, bands)
        with joined:
            self.assertIsNone(joined.getbbox())

    def test_keep_lines_pastels_and_gradients(self):
        first = Image.new("RGB", (800, 900), "black")
        second = Image.new("RGB", (800, 900), "navy")
        first.paste("white", (700, 0, 800, 900))
        second.paste("white", (0, 0, 100, 900))
        for line, color, cut in [((0, 80, 99, 179), "black", 0),
                                 ((13, 120, 94, 120), "black", 13),
                                 ((37, 530, 37, 560), (253, 248, 230), 37)]:
            with self.subTest(line=line), second.copy() as page:
                ImageDraw.Draw(page).line(line, fill=color)
                self.assertEqual(spread._detect([first, page], False), [100, cut])
                self.assertEqual(spread._detect([page, first], False), [0, 0])
        second.paste((255, 246, 240), (0, 0, 100, 900))
        self.assertEqual(spread._detect([first, second], False), [100, 0])
        for i in range(100):
            first.paste((255-i,)*3, (799-i, 0, 800-i, 900))
            second.paste((255, 255, 255-i), (i, 0, i+1, 900))
        self.assertEqual(spread._detect([first, second], False), [0, 0])

    def test_partial_legacy_trim_after_rotation(self):
        path, saved = self.root / "joined.cbz", self.root / "updated.cbz"
        first = Image.new("RGB", (2000, 504), "black")
        second = Image.new("RGB", (1200, 420), "navy")
        first.paste("white", (1594, 0, 2000, 504))
        second.paste("white", (0, 0, 95, 420))
        previous = [77, 95]
        old, boxes = spread._assemble([first, second], False, previous)
        details = dict(names=["2.png", "1.png"], retained="1.png", positions=[2, 1],
                       sizes=[[504, 2000], [420, 1200]], angles=[90, 270], stamp="legacy",
                       vertical=False, trim=previous, output_size=list(old.size), boxes=boxes)
        with old, ZipFile(path, "w") as z:
            z.writestr("1.png", encode(old.rotate(-90, expand=True)))
            preview, updated = spread._trimmed(old, details)
            self.assertEqual(updated["trim"], [406, 95])
            self.assertEqual(updated["boxes"], [[0, 0, 1594, 504], [1594, 42, 2699, 462]])
            with self.assertRaisesRegex(ValueError, "未检测到"):
                spread._trimmed(preview, updated)
        with self.assertRaisesRegex(ValueError, "预览不一致"):
            spread.render_trim(path, saved, details, 90, [405, 95])
        self.assertFalse(saved.exists())
        self.assertEqual(spread.render_trim(path, saved, details, 90, [406, 95]), updated)
        with preview, read_page(saved, "1.png", max_side=4000) as actual:
            self.assertEqual(actual.size, (504, 2699))
            self.assertEqual(actual.rotate(90, expand=True).tobytes(), preview.tobytes())
        # 裁过的部分也计入安全上限，且兼容旧版小图历史记录。
        first.paste("white", (1460, 0, 2000, 504))
        with first.crop((0, 0, 1900, 504)) as partial:
            self.assertEqual(spread._detect([partial, second], False, previous=[100, 0]), [100, 95])
        self.assertEqual(spread.layout([(16, 32)]*2, [0, 0], False, [8, 8])[0], [16, 32])

    def test_refuse_stale_or_changed_seam(self):
        path, saved = self.root / "test.zip", self.root / "accepted.zip"
        with ZipFile(path, "w") as z:
            for i, page in enumerate(pair()):
                z.writestr(f"{i}.png", encode(page))
        spec = dict(names=["0.png","1.png"], angles=[0,0], vertical=False, stamp="stale")
        with self.assertRaises(ValueError):
            spread.preview_join(path, spec)
        spec["stamp"] = stamp(path)
        for bad in ([6,6], [-1,0], [0], [True,0], None):
            with self.assertRaises(ValueError):
                spread.render_join(path, saved, dict(spec, trim=bad))
        self.assertFalse(saved.exists())

    def test_epub_resize_only_retained_page(self):
        for label, files in (("普通", sources()), ("保留封面", cover_sources()),
                             ("迁移封面", cover_sources(removed=True))):
            with self.subTest(label=label):
                self.check_epub_trim(files)

    def check_epub_trim(self, files):
        path = self.root / "test.epub"
        files[FIRST], files[SECOND] = map(encode, pair())
        with ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            for name, data in files.items():
                z.writestr(name, data)
        spec = dict(names=[FIRST, SECOND], angles=[0,0], vertical=False, stamp=stamp(path))
        joined, saved = self.root / "joined.epub", self.root / "trimmed.epub"
        _, _, details = spread.render_join(path, joined, spec)
        self.assertEqual(details["output_size"], [226,151])
        update = spread.render_trim(joined, saved, details, 0, [6,5])
        self.assertEqual(update["output_size"], [215,151])
        with ZipFile(joined) as src, ZipFile(saved) as dst:
            self.assertEqual(src.namelist(), dst.namelist())
            for name in (OPF, "OPS/nav.xhtml", "OPS/toc.ncx"):
                self.assertEqual(src.read(name), dst.read(name))
            page = ET.fromstring(dst.read(KEPT))
            self.assertEqual(page.find(".//{*}img").get("width"), "215")
            self.assertNotIn(SECOND, dst.namelist())
