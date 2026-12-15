"""只用临时书检验本机相邻页预览。"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import neighbors, viewer
from comicfix.neighbors import read_neighbors


def picture(value):
    buf = BytesIO()
    Image.new("L", (20, 40), value).save(buf, "PNG")
    return buf.getvalue()


def values(pair):
    return tuple(im.getpixel((0, 0))[0] if im else None for im in pair)


class NeighborTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.book = Path(temp.name) / "漫画.epub"

    def test_zip_natural_order_only_opens_adjacent_images(self):
        for suffix in (".zip", ".CBZ"):
            path = self.book.with_suffix(suffix)
            with ZipFile(path, "w") as z:
                for i in (10, 11, 2, 1):
                    z.writestr(f"{i}.png", picture(i))
                z.writestr("__MACOSX/3.png", picture(3))
                z.writestr("4.pdf", b"ignored")
            before = path.read_bytes()
            opened = []
            original = ZipFile.open

            def capture(archive, name, *args, **kwargs):
                opened.append(name)
                return original(archive, name, *args, **kwargs)

            with patch.object(ZipFile, "open", capture):
                result = read_neighbors(path, "2.png", max_side=16)
            self.assertEqual(opened, ["1.png", "10.png"])
            self.assertEqual(values(result), (1, 10))
            self.assertEqual([im.size for im in result], [(8, 16)] * 2)
            self.assertEqual(values(read_neighbors(path, "1.png")), (None, 2))
            self.assertEqual(values(read_neighbors(path, "11.png")), (10, None))
            with self.assertRaises(ValueError):
                read_neighbors(path, "bad.png")
            with self.assertRaises(ValueError):
                read_neighbors(path, "2.png", max_side=0)
            self.assertEqual(path.read_bytes(), before)

    def test_single_image_and_pdf_do_not_open_any_file(self):
        with patch("builtins.open", side_effect=AssertionError("不应读取任何散页或 PDF")):
            for ext in (".png", ".JPG", ".pdf", ".PDF"):
                self.assertEqual(read_neighbors(self.book.with_suffix(ext), "1"), (None, None))

    def epub(self, extra=""):
        with ZipFile(self.book, "w") as z:
            z.writestr("wrong.opf", "<broken>")
            z.writestr("META-INF/container.xml", """<container xmlns="urn:epub"><rootfiles>
                <rootfile full-path="OEBPS/book%20a.opf"/></rootfiles></container>""")
            z.writestr("OEBPS/book a.opf", f"""<package xmlns="urn:opf"><manifest>
                <item id="first" href="images/90.png"/>
                <item id="extra" href="images/2.png"/>
                <item id="text" href="text/doc.xhtml#start"/>
                <item id="svg" href="text/last.svg"/>
                </manifest><spine page-progression-direction="rtl">
                <itemref idref="first"/><itemref idref="extra" linear="no"/>
                <itemref idref="text"/><itemref idref="svg"/>{extra}</spine></package>""")
            z.writestr("OEBPS/text/doc.xhtml", """<html><body>
                <img src="https://example.invalid/cover.png"/><img src="../../../outside.png"/>
                <img src="../images/1%20p.png#one" kmoetag="rotate:1"/><img src="../images/1%20p.png#again"/>
                <svg:image xlink:href="../images/25.png"/><object data="nested.svg"/>
                </body></html>""")
            z.writestr("OEBPS/text/nested.svg", '<svg><image href="../images/10.png"/></svg>')
            z.writestr("OEBPS/text/last.svg", '<svg><image xlink:href="../images/5.png"/></svg>')
            for name, value in (("1 p", 1), ("2", 2), ("5", 5), ("10", 10), ("25", 25), ("90", 90)):
                z.writestr(f"OEBPS/images/{name}.png", picture(value))
            z.writestr("outside.png", picture(88))

    def test_epub_spine_content_overrides_filename_and_archive_order(self):
        self.epub()
        before = self.book.read_bytes()
        for name, expected in (("90", (None, 1)), ("1 p", (90, 25)), ("25", (1, 10)),
                               ("10", (25, 5)), ("5", (10, None))):
            with patch.object(viewer, "prepare_image", wraps=viewer.prepare_image) as decode:
                self.assertEqual(values(read_neighbors(self.book, f"OEBPS/images/{name}.png")), expected)
                self.assertEqual(decode.call_count, sum(i is not None for i in expected))
        for nonbody in ("OEBPS/images/2.png", "outside.png"):
            with self.assertRaisesRegex(ValueError, "无法确定 EPUB 的相邻页"):
                read_neighbors(self.book, nonbody)
        self.assertEqual(self.book.read_bytes(), before)

    def test_inline_epub_reuses_only_same_version_and_strict_order(self):
        self.epub()
        with patch.object(neighbors, "_spine", wraps=neighbors._spine) as parse:
            for name, expected in (("1 p", (90, 25)), ("25", (1, 10))):
                pair = read_neighbors(self.book, f"OEBPS/images/{name}.png", details=True, version="v1")
                self.assertEqual(values(pair.images), expected)
                self.assertEqual(pair.turn_notes[pair.names.index("OEBPS/images/1 p.png")], "书内标记右 90°")
            self.assertEqual(parse.call_count, 1)
            self.epub('<itemref idref="text"/>')
            with self.assertRaisesRegex(ValueError, "无法确定 EPUB 的相邻页"):
                read_neighbors(self.book, "OEBPS/images/1 p.png", details=True, version="v2")
            self.assertEqual(parse.call_count, 2)

    def test_epub_ambiguous_or_incomplete_never_falls_back_to_filename(self):
        for extra in ('<itemref idref="text"/>', '<itemref idref="missing"/>'):
            self.epub(extra)
            with self.assertRaisesRegex(ValueError, "无法确定 EPUB 的相邻页"):
                read_neighbors(self.book, "OEBPS/images/1 p.png")
        self.epub()
        with patch.object(viewer, "_SPINE_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "无法确定 EPUB 的相邻页"):
                read_neighbors(self.book, "OEBPS/images/1 p.png")
        for opf in (None, "<broken>", "<package><manifest/></package>"):
            with ZipFile(self.book, "w") as z:
                if opf:
                    z.writestr("book.opf", opf)
                for i in (1, 2, 3):
                    z.writestr(f"{i}.png", picture(i))
            with self.assertRaisesRegex(ValueError, "无法确定 EPUB 的相邻页"):
                read_neighbors(self.book, "2.png")

    def test_epub_declared_media_types_and_nested_svg_limit(self):
        for cycle in (False, True):
            with ZipFile(self.book, "w") as z:
                z.writestr("p.opf", """<package><manifest>
                    <item id="one" href="doc" media-type="application/xhtml+xml"/>
                    <item id="two" href="drawing" media-type="image/svg+xml"/>
                    <item id="three" href="second"/>
                    </manifest><spine><itemref idref="one"/><itemref idref="three"/></spine></package>""")
                z.writestr("doc", '<object data="drawing"/>')
                z.writestr("drawing", '<image href="drawing"/>' if cycle else '<image href="first"/>')
                z.writestr("first", picture(1))
                z.writestr("second", picture(2))
            if cycle:
                with self.assertRaisesRegex(ValueError, "无法确定 EPUB 的相邻页"):
                    read_neighbors(self.book, "second")
            else:
                self.assertEqual(values(read_neighbors(self.book, "second")), (1, None))
