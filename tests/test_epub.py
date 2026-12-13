import unittest
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from comicfix.epub import check_epub, rotation_hints


class EpubChecks(unittest.TestCase):
    def test_rotation_hints_preserve_archive_and_resolve_paths(self):
        stream = BytesIO()
        with ZipFile(stream, "w", ZIP_DEFLATED) as book:
            book.writestr("OPS/图/页 1.jpg", b"first")
            book.writestr("OPS/2.png", b"second")
            book.writestr("OPS/Text/a.XHTML", """
                <x:img src="../图/%E9%A1%B5%201.jpg?ref=1#cover" kmoetag="rotate:1"/>
                <IMG KMOETAG='rotate:0' SRC='../2.png'/>""")
            book.writestr("OPS/t.html", '<img kmoetag="rotate:1" src="图/页 1.jpg">')
        original = stream.getvalue()
        with ZipFile(stream) as book:
            self.assertEqual(rotation_hints(book), {"OPS/图/页 1.jpg": 90, "OPS/2.png": 0})
        self.assertEqual(stream.getvalue(), original)

    def test_conflicting_rotation_hints_are_not_actionable(self):
        with ZipFile(BytesIO(), "w") as book:
            book.writestr("a.jpg", b"data")
            for i, tag in enumerate((1, 0, 1)):
                book.writestr(f"{i}.html", f'<img src="a.jpg" kmoetag="rotate:{tag}"/>')
            self.assertEqual(rotation_hints(book), {})

    def test_skip_external_invalid_oversized_and_missing_hints(self):
        with ZipFile(BytesIO(), "w", ZIP_DEFLATED) as book:
            book.writestr("a.jpg", b"data")
            img = '<img src="a.jpg" kmoetag="rotate:1">'
            book.writestr("large.html", img + " " * (1024**2))
            book.writestr("base.xhtml", '<base href="https://example.org/">' + img)
            book.writestr("invalid.html", b"\xff" + img.encode())
            book.writestr("rest.htm", """
                <img src="a.jpg"><img src="a.jpg" kmoetag="rotate:2"/>
                <img src="a.jpg" kmoetag="rotate:0" kmoetag="rotate:1"/>
                <img src="https://example.org/a.jpg" kmoetag="rotate:1">
                <img src="//example.org/a.jpg" kmoetag="rotate:1">
                <img src="../a.jpg" kmoetag="rotate:1">
                <img src="%FF.jpg" kmoetag="rotate:1">
                <img src="A.jpg" kmoetag="rotate:1">
                <img src="absent.jpg" kmoetag="rotate:1">
                <!-- <img src="a.jpg" kmoetag="rotate:1"> -->
                <script>let test = '<img src="a.jpg" kmoetag="rotate:1">'</script>""")
            self.assertEqual(rotation_hints(book), {})

    def test_layout_untouched_even_with_nonstandard_mimetype(self):
        stream = BytesIO()
        with ZipFile(stream, "w", ZIP_DEFLATED) as book:
            book.writestr("page.xhtml", b'<img width="10" height="20" src="p.jpg"/>')
            book.writestr("mimetype", b"application/epub+zip")
        original = stream.getvalue()
        with ZipFile(stream) as book:
            self.assertIsNone(check_epub(book))
        self.assertEqual(stream.getvalue(), original)

    def test_protected_books(self):
        for name, reason in (
            ("META-INF/encryption.xml", "加密"),
            ("META-INF/signatures.xml", "签名"),
            (r".\meta-inf\SIGNATURES.XML", "签名"),
        ):
            with self.subTest(name=name), ZipFile(BytesIO(), "w") as book:
                book.writestr(name, b"")
                with self.assertRaisesRegex(ValueError, reason):
                    check_epub(book)

    def test_zip_encrypted_member(self):
        with ZipFile(BytesIO(), "w") as book:
            book.writestr("image/p.jpg", b"")
            book.getinfo("image/p.jpg").flag_bits |= 1
            with self.assertRaisesRegex(ValueError, "加密"):
                check_epub(book)
