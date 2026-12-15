"""用临时书验证多对拼接共用一次打包，失败和恢复都以整批为单位。"""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory, SpooledTemporaryFile
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, spread, spread_epub
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.viewer import page_names
from comicfix.vision import digest


def picture(i):
    with Image.new("RGB", (10 + i, 20), (100 + i, 0, 0)) as image, BytesIO() as data:
        image.putpixel((i, 1), (1, 2, 3))
        image.save(data, "PNG")
        return data.getvalue()


class JoinBatch(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = Workspace(self.root / "state")
        self.path = self.root / "日漫" / "合批.cbz"
        self.path.parent.mkdir()
        self.names = ["1.png", "2.png", "3.png", "10.png", "11.png", "12.png"]
        with ZipFile(self.path, "w") as book:
            for i, name in reversed(list(enumerate(self.names))):
                book.writestr(name, picture(i))
            book.writestr("ComicInfo.xml", "<ComicInfo><PageCount>6</PageCount><Pages>" +
                          "".join(f'<Page Image="{i}" ImageWidth="0" ImageHeight="0" ImageSize="0" '
                                  f'DoublePage="false" Bookmark="{i}"/>' for i in range(6)) +
                          "</Pages></ComicInfo>")
        self.original = digest(self.path)

    def queue(self, db, *, invalid=False):
        signature = stamp(self.path)
        db.finish(self.path, signature, self.original, "checked",
                  Report(pages=6, review={"1.png": {}, "2.png": {}, "10.png": {}, "11.png": {}}))
        ids = {r["name"]: r["id"] for r in history.records(db, "inbox")}
        history.accept(db, ids["11.png"])
        # 先提交靠后的竖拼，再提交靠前的横拼。两对都是反向摆放，按原正文顺序登记页码。
        jobs.enqueue_neighbor_join(db, self.path, "10.png",
                                   dict(names=["11.png", "10.png"], angles=[90, 0], vertical=True, stamp=signature))
        jobs.enqueue_join(db, ids["1.png"], dict(names=["3.png" if invalid else "2.png", "1.png"],
                                                angles=[0, 180], vertical=False, stamp=signature))

    def drain(self, db):
        worker = jobs.RepairWorker(self.workspace, self.root, self.root, lambda: None)
        worker._first = None
        worker._drain(db)

    def check_results(self, db):
        self.assertEqual(jobs.status(db), (0, 0, ""))
        self.assertIsNone(db.pending(self.path))
        self.assertEqual(page_names(self.path), ["1.png", "3.png", "10.png", "12.png"])
        self.assertEqual(db.details(self.path, stamp(self.path))["pages"], 4)
        self.assertEqual(history.count(db, "inbox"), 0)
        rows = history.records(db, "joined")
        self.assertEqual([r["name"] for r in rows], ["1.png", "10.png"])
        self.assertEqual(rows[0]["event"], rows[1]["event"])
        self.assertEqual(json.loads(rows[1]["join_info"])["prior_kept"][0]["name"], "11.png")
        for row, i in zip(rows, [0, 3]):
            self.assertEqual(json.loads(row["join_info"])["positions"], [i + 2, i + 1])
            for n, restored in enumerate(history.join_comparison(row)[:2], i):
                with Image.open(BytesIO(picture(n))) as original:
                    self.assertEqual((restored.size, restored.tobytes()), (original.size, original.tobytes()))
        self.assertFalse(list((self.root / "work").iterdir()))

    def test_one_copy_one_package_and_comic_info(self):
        with self.workspace.use() as db:
            self.queue(db)
            with patch.object(history, "_copy", wraps=history._copy) as copy, \
                    patch.object(spread, "_write_package", wraps=spread._write_package) as package, \
                    patch.object(spread, "SpooledTemporaryFile",
                                 side_effect=lambda max_size, dir: SpooledTemporaryFile(max_size=1, dir=dir)):
                self.drain(db)
            self.check_results(db)
            copy.assert_called_once()
            package.assert_called_once()
        with ZipFile(self.path) as book:
            self.assertEqual(book.read("3.png"), picture(2))
            self.assertEqual(book.read("12.png"), picture(5))
            metadata = ET.fromstring(book.read("ComicInfo.xml"))
            self.assertEqual(metadata.findtext("PageCount"), "4")
            pages = metadata.findall("Pages/Page")
            self.assertEqual([p.get("Image") for p in pages], ["0", "1", "2", "3"])
            self.assertEqual([p.get("Bookmark") for p in pages], ["0", "2", "3", "5"])
            for p, name, w, h in ((pages[0], "1.png", 21, 20), (pages[2], "10.png", 20, 34)):
                self.assertEqual(p.get("DoublePage"), str(w > h).lower())
                self.assertEqual((p.get("ImageWidth"), p.get("ImageHeight")), (str(w), str(h)))
                self.assertEqual(int(p.get("ImageSize")), len(book.read(name)))

    def test_bad_pair_does_not_commit_other_pages(self):
        with self.workspace.use() as db:
            self.queue(db, invalid=True)
            self.drain(db)
            self.assertEqual(len(jobs.failed_joins(db)), 2)
            self.assertIn("3.png", jobs.status(db)[2])
            self.assertEqual(history.count(db, "joined"), 0)
            self.assertEqual(self.original, digest(self.path))
            self.assertIsNone(db.pending(self.path))

    def test_cancel_only_second_failed_join_in_same_book(self):
        self.workspace.precheck = True
        with self.workspace.use() as db:
            self.queue(db, invalid=True)
            self.drain(db)
            first, second = jobs.failed_joins(db)
            self.assertEqual(jobs.cancel_failed_join(db, second["id"]), 1)
            self.assertEqual(jobs.failed_joins(db), [first])
            self.assertEqual(history.count(db, "kept"), 1)
            self.assertEqual(jobs.cancel_failed_join(db, first["id"]), 1)
            self.assertEqual(history.count(db, "kept"), 1)
            self.assertEqual({r["review_stage"] for r in history.records(db, "inbox")}, {"waiting"})
            self.assertEqual(digest(self.path), self.original)

    def test_resume_before_replace(self):
        with self.workspace.use() as db:
            self.queue(db)
            with patch("comicfix.engine.os.replace", side_effect=OSError("模拟替换前中断")):
                self.drain(db)
            self.assertEqual(digest(self.path), self.original)
            self.assertIsNotNone(db.pending(self.path))
        with self.workspace.use() as db:
            self.assertEqual(jobs.retry(db), 2)
            self.drain(db)
            self.check_results(db)

    def test_resume_after_replace(self):
        with self.workspace.use() as db:
            self.queue(db)
            with patch.object(db, "finish", side_effect=OSError("模拟替换后中断")):
                self.drain(db)
            self.assertEqual(digest(self.path), db.pending(self.path)["expected"])
            job_id = db.conn.execute("SELECT id FROM repair_queue LIMIT 1").fetchone()[0]
            self.assertFalse(jobs.failed_joins(db))
            self.assertEqual(jobs.cancel_failed_join(db, job_id), 0)
        with self.workspace.use() as db:
            self.assertEqual(jobs.retry(db), 2)
            with patch.object(spread, "render_joins", side_effect=AssertionError("不能重复合成")):
                self.drain(db)
            self.check_results(db)

    def test_epub_spine_wrapper_and_shared_nav(self):
        from test_spread_epub import cover_sources, OPF, FIRST, SECOND, KEPT, REMOVED
        path, out = self.path.with_suffix(".epub"), self.root / "out.epub"
        files = cover_sources(removed=True)
        files[OPF] = files[OPF].replace("</manifest>", """
            <item id="c" href="text/c.xhtml" media-type="application/xhtml+xml"/>
            <item id="d" href="text/d.xhtml" media-type="application/xhtml+xml"/>
            <item id="im3" href="pics/88.png" media-type="image/png"/>
            <item id="im4" href="pics/02.png" media-type="image/png"/></manifest>""").replace(
            "</spine>", '<itemref idref="c"/><itemref idref="d"/></spine>')
        files["OPS/text/c.xhtml"] = files[KEPT].replace("90.png", "88.png").replace(
            "</body>", '<a href="a.xhtml#target"/></body>')
        files["OPS/text/d.xhtml"] = files[KEPT].replace("90.png", "02.png")
        files["OPS/nav.xhtml"] = files["OPS/nav.xhtml"].replace("</body>", '<a href="text/d.xhtml"/></body>')
        third, fourth = "OPS/pics/88.png", "OPS/pics/02.png"
        for i, name in enumerate([FIRST, SECOND, third, fourth]):
            files[name] = picture(i)
        with ZipFile(path, "w") as book:
            book.writestr("mimetype", "application/epub+zip")
            for name, data in files.items():
                book.writestr(name, data)
        specs = [dict(names=[fourth, third], angles=[90, 0], vertical=True, stamp=stamp(path)),
                 dict(names=[SECOND, FIRST], angles=[0, 0], vertical=False, stamp=stamp(path))]
        with patch.object(spread_epub, "_index", wraps=spread_epub._index) as index:
            result = spread.render_joins(path, out, specs)
        index.assert_called_once()
        self.assertEqual([d["positions"] for _, _, d in result], [[4, 3], [2, 1]])
        self.assertEqual(page_names(out), [FIRST, third])
        with ZipFile(out) as z:
            self.assertFalse({SECOND, fourth, REMOVED, "OPS/text/d.xhtml"}.intersection(z.namelist()))
            package = ET.fromstring(z.read(OPF))
            refs = package.findall("./{*}spine/{*}itemref")
            self.assertEqual([r.get("idref") for r in refs], ["a", "n", "c"])
            self.assertEqual(package.find(".//{*}meta[@name='cover']").get("content"), "im1")
            self.assertEqual(package.find(".//{*}reference[@type='cover']").get("href"), "text/z%20page.xhtml?view=1")
            self.assertEqual(package.find(".//{*}item[@properties='cover-image']").get("href"), "pics/90.png")
            nav = ET.fromstring(z.read("OPS/nav.xhtml"))
            self.assertEqual([a.get("href") for a in nav.findall(".//a")], ["text/z%20page.xhtml?use=1", "text/c.xhtml"])
            later = ET.fromstring(z.read("OPS/text/c.xhtml"))
            self.assertEqual(later.find(".//{*}a").get("href"), "z%20page.xhtml")
            self.assertEqual(later.find(".//{*}meta").get("content"), "width=20, height=33, initial-scale=1")
