"""EPUB 合页只使用临时内存书。正文顺序故意与图片名、清单顺序相反。"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from comicfix.spread import render_join
from comicfix.spread_epub import epub_plan, resize_plan
from comicfix.viewer import _spine


FIRST = "OPS/pics/90.png"
SECOND = "OPS/pics/01.png"
OPF = "OPS/pkg.opf"
KEPT = "OPS/text/z page.xhtml"
REMOVED = "OPS/text/a.xhtml"

HTML = """<?xml version="1.0" encoding="utf-8"?><!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>一</title><meta name="viewport" content="width = 600, height=900, initial-scale=1"/></head>
<body epub:type="bodymatter"><div style="width:600px;height:900px">
<img width="600" height="900" src="../pics/90.png" kmoetag="rotate:1"/></div></body></html>"""
SVG = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
width="100%" height="100%" viewBox="0 0 600 900">
<image xlink:href="../pics/01.png" width="600" height="900"/></svg>"""


def sources():
    return {
        "META-INF/container.xml": """<container xmlns="urn:ietf:params:xml:ns:opendocument:xmlns:container">
        <rootfiles><rootfile full-path="OPS/pkg.opf"/></rootfiles></container>""",
        OPF: """<package version="3.0" xmlns="http://www.idpf.org/2007/opf">
        <metadata><meta property="rendition:layout">pre-paginated</meta></metadata><manifest>
        <item id="n" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>
        <item id="toc" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
        <item id="b" href="text/a.xhtml" media-type="application/xhtml+xml"/>
        <item id="im2" href="pics/01.png" media-type="image/png"/>
        <item id="im1" href="pics/90.png" media-type="image/png"/>
        <item id="a" href="text/z%20page.xhtml" media-type="application/xhtml+xml"/>
        </manifest><spine toc="toc" page-progression-direction="rtl">
        <itemref idref="a" properties="page-spread-right rendition:orientation-portrait"/>
        <itemref idref="n" linear="no"/><itemref idref="b" properties="page-spread-left"/></spine>
        <guide><reference type="text" href="text/a.xhtml#here"/></guide></package>""",
        "OPS/nav.xhtml": '<html><body><a href="text/a.xhtml?use=1#old">二</a></body></html>',
        "OPS/toc.ncx": '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><content src="text/a.xhtml"/></ncx>',
        KEPT: HTML,
        REMOVED: "<html><body>" + SVG + "</body></html>",
        FIRST: b"image-1",
        SECOND: b"image-2",
    }


def cover_sources(*, removed=False, image_guide=False):
    """同一封面分别在 EPUB 3 标记、EPUB 2 元数据和 guide 中声明。"""
    files = sources()
    image_id, image, wrapper = (("im2", "pics/01.png", "text/a.xhtml") if removed else
                                ("im1", "pics/90.png", "text/z%20page.xhtml"))
    guide = image if image_guide else wrapper
    files[OPF] = (files[OPF]
                  .replace(f'id="{image_id}"', f'id="{image_id}" properties="cover-image"')
                  .replace("</metadata>", f'<meta name="cover" content="{image_id}"/></metadata>')
                  .replace("<guide>", f'<guide><reference type="cover" title="封面" href="{guide}?view=1"/>'))
    return files


def archive(entries):
    mem = BytesIO()
    with ZipFile(mem, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return ZipFile(mem)


def plan(entries, first=FIRST, second=SECOND):
    with archive(entries) as book:
        return epub_plan(book, first, second, 1200, 900)


class SpreadEpub(TestCase):
    def test_cover_and_navigation_always_resolve_to_surviving_resources(self):
        for removed_cover in (False, True):
            for image_guide in (False, True):
                with self.subTest(removed_cover=removed_cover, image_guide=image_guide):
                    files = cover_sources(removed=removed_cover, image_guide=image_guide)
                    self.check_merged_cover(files, image_guide)

    def check_merged_cover(self, files, image_guide):
        files["OPS/nav.xhtml"] = """<html xmlns="http://www.w3.org/1999/xhtml"
            xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><ol>
            <li><a href="text/a.xhtml?use=1#old">第二页</a></li>
            <li><a href="pics/01.png?zoom=1#old">查看插画</a></li>
            <li><a href="text/z%20page.xhtml#stay">第一页</a></li>
            </ol></nav></body></html>"""
        files[KEPT] = HTML.replace("<div ", '<a id="stay" href="a.xhtml#old"/><div ')
        edits, removed = plan(files)
        self.assertEqual(removed, {SECOND, REMOVED})
        contents = {k: v for k, v in (files | edits).items() if k not in removed}
        with archive(contents) as book:
            self.assertEqual(list(_spine(book, {FIRST}, strict=True)), [FIRST])
            package = ET.fromstring(book.read(OPF))
            manifest = {item.get("id"): item for item in package.find("./{*}manifest")}
            self.assertEqual(set(manifest), {"im1", "a", "toc", "n"})
            self.assertEqual(manifest["im1"].get("href"), "pics/90.png")
            self.assertEqual(manifest["a"].get("href"), "text/z%20page.xhtml")
            self.assertEqual(manifest["n"].get("properties"), "nav")
            self.assertEqual([uid for uid, node in manifest.items()
                              if "cover-image" in node.get("properties", "").split()], ["im1"])
            self.assertEqual(package.find(".//{*}meta[@name='cover']").get("content"), "im1")
            spine = package.find("./{*}spine")
            self.assertEqual([i.get("idref") for i in spine], ["a", "n"])
            self.assertEqual(spine.get("toc"), "toc")
            self.assertEqual(spine.get("page-progression-direction"), "rtl")
            cover, text = package.find("./{*}guide")
            self.assertEqual(cover.get("type"), "cover")
            self.assertEqual(cover.get("title"), "封面")
            expected = "pics/90.png" if image_guide else "text/z%20page.xhtml"
            self.assertEqual(cover.get("href"), expected + "?view=1")
            self.assertEqual(text.get("href"), "text/z%20page.xhtml")
            nav = ET.fromstring(book.read("OPS/nav.xhtml"))
            self.assertEqual([a.get("href") for a in nav.findall(".//{*}a")],
                             ["text/z%20page.xhtml?use=1", "pics/90.png?zoom=1",
                              "text/z%20page.xhtml#stay"])
            toc = ET.fromstring(book.read("OPS/toc.ncx"))
            self.assertEqual(toc.find(".//{*}content").get("src"), "text/z%20page.xhtml")
            body = ET.fromstring(book.read(KEPT))
            self.assertEqual(body.find(".//{*}a").get("href"), "z%20page.xhtml")
            self.assertEqual(body.find(".//{*}img").get("src"), "../pics/90.png")
            self.assertEqual(set(resize_plan(book, FIRST, 1184, 900)), {KEPT})

    def test_cover_markers_can_be_used_independently(self):
        for opf in (
            sources()[OPF].replace('id="im1"', 'id="im1" properties="cover-image"'),
            sources()[OPF].replace("</metadata>", '<meta name="cover" content="im1"/></metadata>'),
            sources()[OPF].replace('type="text" href="text/a.xhtml#here"',
                                   'type="cover" href="text/z%20page.xhtml"'),
        ):
            files = sources() | {OPF: opf}
            with self.subTest(opf=opf), archive(files) as book:
                self.assertEqual(set(resize_plan(book, FIRST, 580, 900)), {KEPT})
                self.assertEqual(plan(files)[1], {SECOND, REMOVED})

    def test_cover_does_not_allow_merging_navigation_or_fallback_content(self):
        files = cover_sources()
        for uid, attribute, reason in [
            ("a", 'properties="nav"', "导航"), ("b", 'properties="nav"', "导航"),
            ("a", 'fallback="n"', "替代内容"), ("im2", 'fallback="im1"', "替代内容"),
            ("b", 'fallback-style="n"', "替代内容"), ("toc", 'fallback="im2"', "替代内容"),
            ("a", 'media-overlay="n"', "媒体叠加"), ("b", 'media-overlay="n"', "媒体叠加"),
            ("im2", 'properties="cover-image"', "封面"),
        ]:
            opf = files[OPF].replace(f'id="{uid}"', f'id="{uid}" {attribute}')
            with self.subTest(uid=uid, attribute=attribute), self.assertRaisesRegex(ValueError, reason):
                plan(files | {OPF: opf})
        with self.assertRaisesRegex(ValueError, "导航"):
            plan(files | {KEPT: HTML.replace("</body>", "<nav/></body>")})
        marked_wrapper = sources()[OPF].replace('id="b"', 'id="b" properties="cover-image"')
        with self.assertRaisesRegex(ValueError, "封面"):
            plan(sources() | {OPF: marked_wrapper})
        with self.assertRaises(ValueError):
            plan(files | {"OPS/nav.xhtml": '<html><body><img src="pics/01.png"/></body></html>'})

    def test_resize_existing_join_edits_dimensions_only(self):
        files = sources()
        joined, removed = plan(files)
        pages = {k: v for k, v in (files | joined).items() if k not in removed}
        with archive(pages) as book:
            with patch.object(book, "read", wraps=book.read) as read:
                edits = resize_plan(book, FIRST, 1184, 900)
            self.assertNotIn(FIRST, [c.args[0] for c in read.call_args_list])
            self.assertEqual(set(edits), {KEPT})
            self.assertEqual(book.read(KEPT), pages[KEPT])
        page = ET.fromstring(edits[KEPT])
        self.assertEqual(page.find(".//{*}meta").get("content"), "width=1184, height=900, initial-scale=1")
        self.assertEqual(page.find(".//{*}div").get("style"), "width:1184px;height:900px")
        self.assertEqual(page.find(".//{*}img").get("width"), "1184")
        with archive(pages | edits) as book:
            self.assertEqual(list(_spine(book, {FIRST}, strict=True)), [FIRST])
            self.assertEqual(book.read(OPF), pages[OPF])
            self.assertEqual(book.read("OPS/nav.xhtml"), pages["OPS/nav.xhtml"])
            self.assertEqual(book.read("OPS/toc.ncx"), pages["OPS/toc.ncx"])

    def test_resize_changes_orientation_without_reordering_or_recentering(self):
        files = sources()
        with archive(files) as book:
            edits = resize_plan(book, FIRST, 928, 900)
        self.assertEqual(set(edits), {KEPT, OPF})
        spine = ET.fromstring(edits[OPF]).find("./{*}spine")
        self.assertEqual(spine[0].get("properties"), "page-spread-right rendition:orientation-landscape")
        self.assertEqual(spine[2].get("properties"), "page-spread-left")
        self.assertEqual([ref.get("idref") for ref in spine], ["a", "n", "b"])
        with archive(files | edits) as book:
            self.assertEqual(list(_spine(book, {FIRST, SECOND}, strict=True)), [FIRST, SECOND])

    def test_resize_checks_unsupported_layouts(self):
        for change in [
            {OPF: sources()[OPF].replace('id="a"', 'id="a" properties="nav"')},
            {OPF: sources()[OPF].replace('id="im1"', 'id="im1" fallback="im2"')},
            {KEPT: HTML.replace("</body>", '<img src="../pics/01.png"/></body>')},
            {KEPT: HTML.replace("width:600px", "transform:rotate(90deg)")},
            {KEPT: "<html><broken>"},
            {"OPS/other.xhtml": '<img src="pics/90.png"/>'},
            {"OPS/main.css": 'body{background:url("pics/90.png")}'},
            {"META-INF/encryption.xml": "protected"},
        ]:
            with self.subTest(change=list(change)), archive(sources() | change) as book, self.assertRaises(ValueError):
                resize_plan(book, FIRST, 580, 900)
        with archive(sources()) as book:
            for args in [("missing", 640, 900), (FIRST, 0, 900), (FIRST, 640, True)]:
                with self.subTest(args=args), self.assertRaises(ValueError):
                    resize_plan(book, *args)

    def test_render_reversed_placement_preserves_first_spine_name(self):
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "输入.epub", Path(tmp) / "输出.epub"
            files = sources()
            files[KEPT] = HTML.replace("</head>",
                "<style>body { width: 600px; line-height:15px; border-width:2px }</style></head>")
            for name, w, color in [(FIRST, 11, "red"), (SECOND, 10, "blue")]:
                with BytesIO() as buf, Image.new("RGB", (w, 20), color) as page:
                    page.save(buf, "PNG")
                    files[name] = buf.getvalue()
            with ZipFile(src, "w") as z:
                z.writestr("mimetype", b"application/epub+zip")
                for name, data in files.items():
                    z.writestr(name, data)
            before = src.read_bytes()
            result = render_join(src, out, {"names": [SECOND, FIRST], "angles": [0, 0],
                                             "vertical": False, "stamp": "test"})
            self.assertEqual(result[:2], (FIRST, SECOND))
            self.assertEqual(src.read_bytes(), before)
            with ZipFile(out) as z:
                self.assertNotIn(SECOND, z.namelist())
                self.assertNotIn(REMOVED, z.namelist())
                self.assertEqual(list(_spine(z, {FIRST}, strict=True)), [FIRST])
                page = ET.fromstring(z.read(KEPT))
                self.assertEqual(page.find(".//{*}meta").get("content"), "width=21, height=20, initial-scale=1")
                self.assertIn("width: 21px; line-height:15px; border-width:2px", page.find(".//{*}style").text)
                with Image.open(BytesIO(z.read(FIRST))) as joined:
                    self.assertEqual(joined.size, (21, 20))
                    self.assertEqual(joined.getpixel((9, 0)), (0, 0, 255))
                    self.assertEqual(joined.getpixel((10, 0)), (255, 0, 0))

    def test_reading_order_dimensions_navigation_and_preserved_namespaces(self):
        files = sources()
        with archive(files) as book:
            with patch.object(book, "read", wraps=book.read) as read:
                edits, removed = epub_plan(book, FIRST, SECOND, 1200, 900)
            self.assertFalse({FIRST, SECOND}.intersection(c.args[0] for c in read.call_args_list))
            self.assertEqual(list(_spine(book, {FIRST, SECOND}, strict=True)), [FIRST, SECOND])
            self.assertEqual(book.read(KEPT).decode(), HTML)
        self.assertEqual(removed, {SECOND, REMOVED})
        self.assertEqual(set(edits), {OPF, KEPT, "OPS/nav.xhtml", "OPS/toc.ncx"})
        package = ET.fromstring(edits[OPF])
        manifest = package.findall("./{*}manifest/{*}item")
        self.assertEqual({i.get("id") for i in manifest}, {"n", "toc", "im1", "a"})
        spine = package.find("./{*}spine")
        self.assertEqual(spine.get("page-progression-direction"), "rtl")
        self.assertEqual([i.get("idref") for i in spine], ["a", "n"])
        self.assertEqual(spine[0].get("properties"), "rendition:page-spread-center rendition:orientation-landscape")
        self.assertEqual(package.find(".//{*}reference").get("href"), "text/z%20page.xhtml")
        self.assertEqual(ET.fromstring(edits["OPS/nav.xhtml"]).find(".//a").get("href"), "text/z%20page.xhtml?use=1")
        self.assertEqual(ET.fromstring(edits["OPS/toc.ncx"]).find(".//{*}content").get("src"), "text/z%20page.xhtml")
        self.assertIn(b'xmlns:epub=', edits[KEPT])
        page = ET.fromstring(edits[KEPT])
        self.assertEqual(page.find(".//{*}meta").get("content"), "width=1200, height=900, initial-scale=1")
        self.assertEqual(page.find(".//{*}div").get("style"), "width:1200px;height:900px")
        self.assertEqual(page.find(".//{*}img").get("width"), "1200")
        self.assertEqual(page.find(".//{*}img").get("kmoetag"), "rotate:0")
        with archive({k: v for k, v in (files | edits).items() if k not in removed}) as joined:
            self.assertEqual(list(_spine(joined, {FIRST}, strict=True)), [FIRST])

    def test_svg_inline_and_external_wrappers(self):
        for mode in ("inline", "external", "spine"):
            files = sources()
            svg = SVG.replace("01.png", "90.png")
            target = KEPT
            if mode == "inline":
                files[KEPT] = "<html><body>" + svg + "</body></html>"
            else:
                target = "OPS/text/unit.svg"
                files[target] = svg
                if mode == "external":
                    files[KEPT] = '<html><body><object data="unit.svg"/></body></html>'
                    files[OPF] = files[OPF].replace("</manifest>",
                        '<item id="v" href="text/unit.svg" media-type="image/svg+xml"/></manifest>')
                else:
                    files.pop(KEPT)
                    files[OPF] = files[OPF].replace('text/z%20page.xhtml" media-type="application/xhtml+xml',
                                                      'text/unit.svg" media-type="image/svg+xml')
            edits, removed = plan(files)
            self.assertEqual(removed, {SECOND, REMOVED})
            root = ET.fromstring(edits[target])
            svg_node = root if mode != "inline" else root.find(".//{*}svg")
            self.assertEqual(svg_node.get("viewBox"), "0 0 1200 900")
            self.assertEqual(svg_node.get("width"), "100%")
            self.assertEqual(svg_node[0].get("width"), "1200")
            self.assertEqual(svg_node[0].get("{http://www.w3.org/1999/xlink}href"), "../pics/90.png")
            with archive({k: v for k, v in (files | edits).items() if k not in removed}) as book:
                resized = resize_plan(book, FIRST, 1165, 900)
            self.assertEqual(set(resized), {target, KEPT} if mode == "external" else {target})
            updated = ET.fromstring(resized[target])
            svg_node = updated if mode != "inline" else updated.find(".//{*}svg")
            self.assertEqual(svg_node.get("viewBox"), "0 0 1165 900")
            self.assertEqual(svg_node[0].get("width"), "1165")
            self.assertEqual(svg_node[0].get("height"), "900")

    def test_direct_image_spine(self):
        files = sources()
        files[OPF] = """<package><manifest><item id="a" href="pics/90.png"/><item id="b" href="pics/01.png"/>
            </manifest><spine><itemref idref="a"/><itemref idref="b"/></spine></package>"""
        files.pop(KEPT)
        files.pop(REMOVED)
        edits, removed = plan(files)
        self.assertEqual(removed, {SECOND})
        self.assertEqual(set(edits), {OPF})
        with archive({k: v for k, v in (files | edits).items() if k not in removed}) as book:
            self.assertEqual(resize_plan(book, FIRST, 1170, 900), {})

    def test_reject_ambiguous_or_destructive_plans(self):
        with self.assertRaisesRegex(ValueError, "相邻"):
            plan(sources(), SECOND, FIRST)
        for change in [
            {OPF: sources()[OPF].replace(' linear="no"', '')},
            {OPF: sources()[OPF].replace('</spine>', '<itemref idref="b"/></spine>')},
            {OPF: sources()[OPF].replace('id="im1"', 'id="im1" fallback="im2"')},
            {"OPS/extra.html": '<img src="pics/01.png"/>'},
            {"OPS/styles.css": 'div {background: url("pics/01.png")}'},
            {KEPT: HTML.replace('<body ', '<body xml:base="wrong/" ')},
            {KEPT: HTML.replace('</body>', '<img src="../pics/01.png"/></body>')},
            {REMOVED: SVG.replace('<image ', '<image href="../pics/other.png" ')},
            {REMOVED: sources()[REMOVED].replace("</body>", "<p>不能丢失的文字</p></body>")},
            {REMOVED: '<!DOCTYPE x [<!ENTITY y "test">]><img src="../pics/01.png"/>'},
            {REMOVED: '<html><broken>'},
            {"META-INF/signatures.xml": "signed"},
        ]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                plan(sources() | change)
