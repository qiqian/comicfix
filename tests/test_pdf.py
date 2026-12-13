import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from comicfix.pdf import analyze_pdf, write_pdf


class PdfTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "合订本.pdf"
        self.output = Path(temp.name) / "校正.tmp"
        self.output.touch()
        with pymupdf.open() as doc:
            for index, rotation in enumerate((0, 90, 180, 270)):
                page = doc.new_page(width=200, height=300)
                page.draw_rect((0, 0, 75, 75), color=None, fill=(1, 0, 0))
                page.insert_text((25, 150), f"Page {index + 1}")
                page.set_rotation(rotation)
            doc.set_metadata({"title": "合订本"})
            doc.save(self.source)

    def test_all_pages_as_displayed_and_incremental_write(self):
        original = self.source.read_bytes()
        pages = []

        def classify(key, image):
            pages.append(key)
            self.assertEqual(image.mode, "RGB")
            self.assertLessEqual(max(image.size), 1280)
            x, y = ((10, 10), (-10, 10), (-10, -10), (10, -10))[int(key) - 1]
            self.assertEqual(image.getpixel((x, y)), (255, 0, 0))
            return (0, 270, 180, 90)[int(key) - 1]

        changes = analyze_pdf(self.source, classify)
        self.assertEqual(pages, ["1", "2", "3", "4"])
        self.assertEqual(changes, {"2": 270, "3": 180, "4": 90})
        write_pdf(self.source, self.output, changes)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertTrue(self.output.read_bytes().startswith(original))
        with pymupdf.open(self.output) as doc:
            self.assertEqual(doc.metadata["title"], "合订本")
            self.assertEqual(doc.page_count, 4)
            for index, page in enumerate(doc):
                self.assertEqual(page.rotation, 0)
                self.assertEqual(page.get_text().strip(), f"Page {index + 1}")
                self.assertEqual(page.get_pixmap().pixel(10, 10), (255, 0, 0))

    def test_invalid_inputs_never_modify_source(self):
        original = self.source.read_bytes()
        with self.assertRaises(ValueError):
            write_pdf(self.source, self.source, {"1": 180})
        with self.assertRaises(ValueError):
            write_pdf(self.source, self.output, {"5": 180})
        with self.assertRaises(ValueError):
            analyze_pdf(self.source, lambda *_: 45)
        self.assertEqual(self.source.read_bytes(), original)

    def test_incomplete_save_is_detected(self):
        with patch.object(pymupdf.Document, "saveIncr", return_value=None):
            with self.assertRaisesRegex(ValueError, "校验失败"):
                write_pdf(self.source, self.output, {"1": 90})

    def test_rejects_signature_and_encryption_even_without_user_password(self):
        for protection in ("signature", "user", "owner"):
            with self.subTest(protection):
                path = self.source.with_name(f"{protection}.pdf")
                with pymupdf.open(self.source) as doc:
                    if protection == "signature":
                        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<< /SigFlags 3 >>")
                        doc.save(path)
                    else:
                        doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner",
                                 user_pw="user" if protection == "user" else "")
                with self.assertRaisesRegex(ValueError, "加密|签名"):
                    analyze_pdf(path, lambda *_: self.fail("不得向分类器传入受保护文档"))
                with self.assertRaisesRegex(ValueError, "加密|签名"):
                    write_pdf(path, path.with_suffix(".tmp"), {"1": 90})


if __name__ == "__main__":
    unittest.main()
