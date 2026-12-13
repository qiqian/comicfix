from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import pymupdf
from PIL import Image

from comicfix.viewer import page_names, read_page


class ViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        buffer = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (10, 20), 128).save(buffer, "PNG", exif=exif)
        self.data = buffer.getvalue()

    def test_single(self):
        path = self.root / "测试.png"
        path.write_bytes(self.data)
        self.assertEqual(page_names(path), ["1"])
        self.assertEqual(read_page(path, "1").size, (20, 10))
        self.assertEqual(read_page(path, "1", 8).size, (8, 4))
        self.assertEqual(path.read_bytes(), self.data)

    def test_cbz(self):
        path = self.root / "a.cbz"
        with ZipFile(path, "w") as z:
            for name in ("10.png", "2.png", "3", "__MACOSX/._3.png"):
                z.writestr(name, self.data)
            z.writestr("ComicInfo.xml", "<info/>")
        original = path.read_bytes()
        self.assertEqual(page_names(path), ["2.png", "3", "10.png"])
        page = read_page(path, "3", 10)
        self.assertEqual((page.mode, page.size), ("RGB", (10, 5)))
        self.assertEqual(path.read_bytes(), original)

    def test_epub(self):
        path = self.root / "a.epub"
        with ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr("META-INF/container.xml", '<root><rootfile full-path="O/a.opf"/></root>')
            z.writestr("O/a.opf", """<package xmlns="urn:opf"><manifest>
                <item id="i" href="1.png"/><item id="h" href="text/2.xhtml"/>
                </manifest><spine><itemref idref="h"/><itemref idref="missing"/>
                <itemref idref="i"/></spine></package>""")
            z.writestr("O/text/2.xhtml", """<img src="../3%20p.png#fragment"/>
                       <svg:image xlink:href="../2.png"/><img src="../2.png"/>""")
            for name in ("O/1.png", "O/2.png", "O/3 p.png", "O/0.png"):
                z.writestr(name, self.data)
        self.assertEqual(page_names(path), ["O/3 p.png", "O/2.png", "O/1.png", "O/0.png"])
        self.assertEqual(read_page(path, "O/3 p.png").size, (20, 10))

    def test_missing_epub_order(self):
        path = self.root / "broken.epub"
        with ZipFile(path, "w") as z:
            z.writestr("index.opf", "<broken>")
            z.writestr("12.png", self.data)
            z.writestr("2.png", self.data)
        self.assertEqual(page_names(path), ["2.png", "12.png"])
        self.assertEqual(read_page(path, "2.png").size, (20, 10))

    def test_pdf(self):
        path = self.root / "a.pdf"
        with pymupdf.open() as doc:
            doc.new_page(width=100, height=200).set_rotation(90)
            doc.new_page()
            doc.save(path)
        original = path.read_bytes()
        self.assertEqual(page_names(path), ["1", "2"])
        page = read_page(path, "1", 180)
        self.assertEqual((page.mode, page.size), ("RGB", (180, 90)))
        with self.assertRaises(ValueError):
            read_page(path, "0")
        self.assertEqual(path.read_bytes(), original)
