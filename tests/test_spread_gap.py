"""在临时书中验证指定间距的原图拼接、排队预览及历史还原。"""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, neighbors, spread
from comicfix.engine import Engine
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.viewer import page_names, read_page
from comicfix.vision import digest


def picture(i):
    with Image.new("RGB", (15 + i, 30), (80, i, 20)) as image, BytesIO() as out:
        image.putpixel((i, 1), (1, 2, 3))
        image.save(out, "PNG")
        return out.getvalue()


class SpreadGapTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_only_gap_is_colored_and_boxes_exclude_it(self):
        pages = Image.new("RGB", (20, 23), "red"), Image.new("RGB", (10, 13), "blue")
        for vertical, size, boxes, strip, padding in (
                (False, (37, 23), [[0, 0, 20, 23], [27, 5, 37, 18]], (20, 0, 27, 23), (35, 0)),
                (True, (20, 43), [[0, 0, 20, 23], [5, 30, 15, 43]], (0, 23, 20, 30), (0, 35))):
            for color, value in (("black", 0), ("white", 255)):
                with self.subTest(vertical=vertical, color=color):
                    merged, actual = spread._assemble(pages, vertical, (0, 0), gap=7, gap_color=color)
                    self.assertEqual((merged.size, actual), (size, boxes))
                    self.assertEqual(merged.getpixel(padding), (255, 255, 255))
                    self.assertEqual(merged.crop(strip).getextrema(), ((value, value),) * 3)
                    for box, page in zip(boxes, pages):
                        self.assertEqual(merged.crop(box).tobytes(), page.tobytes())

    def test_invalid_spacing_is_rejected(self):
        spec = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp="stamp")
        spread.validate(spec)
        spread.validate(dict(spec, gap=1, gap_color="white", trim=[0, 0]))
        spread.validate(dict(spec, gap=4, gap_color="black", trim=[0, 1]))
        spread.validate(dict(spec, gap=96, gap_color="black"))
        for fields in [dict(gap=1), dict(gap_color="white"), dict(gap=5, gap_color="gray"),
                       dict(gap=4, gap_color="black", trim=[0, -1]),
                       *(dict(gap=g, gap_color="white") for g in (True, -1, 0, 1.5, "2", 97))]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                spread.validate(dict(spec, **fields))
        with self.assertRaises(ValueError):
            spread.layout([(20, 30)] * 2, [0, 0], False, [9, 0], gap=1)
        for gap in (0, 1):
            with self.subTest(gap=gap), self.assertRaises(ValueError):
                spread._assemble([Image.new("RGB", (20, 30))] * 2, True, [0, 0], [[0, 5, 1]], gap=gap)

    def test_signed_tuning_matches_confirmed_geometry(self):
        spacing = dict(auto=-7, final=-3, manual=True)
        offset = dict(auto=2, final=2, manual=False)
        tuning = dict(model=spread.SEAM_VERSION, spacing=spacing, offset=offset)
        spec = dict(names=["1.png", "2.png"], angles=[0, 0], vertical=False, stamp="stamp",
                    trim=[1, 2], offset=2)
        spread.validate(dict(spec, tuning=tuning))
        # 手调位移可超出自动搜索范围，自动值仍须在搜索范围内。
        spread.validate(dict(spec, offset=66, tuning=dict(tuning, offset=dict(offset, final=66, manual=True))))
        # 两页都裁到切断线时，自动位移可到 96。
        spread.validate(dict(spec, offset=-96, tuning=dict(tuning, offset=dict(offset, auto=-96, final=-96))))
        for bad in (None, {}, dict(tuning, spacing=dict(spacing, manual=1)),
                    dict(tuning, spacing=dict(spacing, final=-4)), dict(tuning, spacing=dict(spacing, final=1)),
                    dict(tuning, offset=dict(offset, auto=1)), dict(tuning, offset=dict(offset, auto=False)),
                    dict(tuning, offset=dict(offset, auto=-97, manual=True)),
                    dict(tuning, offset=dict(offset, final=3, manual=True))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spread.validate(dict(spec, tuning=bad))

    def test_trim_then_space_straight_and_sloping_edges(self):
        from test_seam import complementary, encode, pair
        path, dest = self.root / "book.cbz", self.root / "out.cbz"
        names = ["1.png", "2.png"]
        for sloping in (False, True):
            pages = complementary() if sloping else pair()
            trim = [10, 16] if sloping else [6, 5]
            # 给两侧贴缝的最后一列和第一列加标记，检查窄缝也没有盖掉画面。
            edges = [(100, 290), (300, 288), (500, 286)] if sloping else [(75, 116)]
            for y, split in edges:
                pages[0].putpixel((split - 1, y if sloping else y - 8), (200, 0, 0))
                pages[1].putpixel((split - pages[0].width + sum(trim), y), (0, 120, 0))
            with ZipFile(path, "w") as book:
                for name, page in zip(names, pages):
                    book.writestr(name, encode(page))
            for vertical in (False, True):
                base = dict(names=names, angles=[90, 90] if vertical else [0, 0],
                            vertical=vertical, stamp=stamp(path))
                for gap, color in ((1, "white"), (9, "black")):
                    with self.subTest(sloping=sloping, vertical=vertical, gap=gap):
                        spec = dict(base, trim=trim, gap=gap, gap_color=color)
                        _, _, details = spread.render_join(path, dest, spec)
                        spread.check_details(details, names[0])
                        self.assertEqual({k: details[k] for k in spec}, spec)
                        self.assertEqual(bool(details.get("seam")), sloping)
                        width, height = (584 + gap, 600) if sloping else (215 + gap, 151)
                        size = (height, width) if vertical else (width, height)
                        with ZipFile(path) as book, neighbors._queued_image(book, names[0], spec) as queued, \
                                read_page(dest, names[0]) as saved:
                            self.assertEqual((queued.size, saved.size), (size, size))
                            self.assertEqual(queued.tobytes(), saved.tobytes())
                            fill = (255, 255, 255) if color == "white" else (0, 0, 0)
                            for y, split in edges:
                                pixels = [saved.getpixel((height-1-y, x) if vertical else (x, y))
                                          for x in range(split-1, split+gap+1)]
                                self.assertEqual(pixels, [(200, 0, 0)] + [fill] * gap + [(0, 120, 0)])
                            for i, original in enumerate(pages):
                                with spread.restore_part(saved, details, i) as restored:
                                    self.assertEqual(restored.size, original.size)
                                    self.assertEqual(restored.tobytes(), original.tobytes())
                unsafe = [10, 13] if sloping else [6, 6]
                with self.subTest(sloping=sloping, vertical=vertical), self.assertRaisesRegex(ValueError, "裁量"):
                    spread.render_join(path, dest, dict(base, trim=unsafe, gap=9, gap_color="black"))

    def test_only_explicitly_adjusted_axes_become_targets(self):
        workspace = Workspace(self.root / "state")
        path = self.root / "日漫" / "微调.cbz"
        path.parent.mkdir()
        with ZipFile(path, "w") as book:
            for i in range(1, 7):
                book.writestr(f"{i}.png", picture(i))
        version = stamp(path)
        with workspace.use() as db:
            db.finish(path, version, digest(path), "checked", Report(pages=6))
            for i in (1, 3, 5):
                tuning = dict(model=spread.SEAM_VERSION,
                              spacing=dict(auto=6, final=0 if i == 1 else 6, manual=i == 1),
                              offset=dict(auto=2, final=-3 if i == 3 else 2, manual=i == 3))
                spec = dict(names=[f"{i}.png", f"{i+1}.png"], angles=[0, 0], vertical=i == 3,
                            stamp=version, offset=tuning["offset"]["final"], tuning=tuning)
                if i != 1:
                    spec.update(gap=6, gap_color="black")
                jobs.enqueue_neighbor_join(db, path, spec["names"][0], spec)
            worker = jobs.RepairWorker(workspace, self.root, self.root, lambda: None)
            worker._first = None
            worker._drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
        with workspace.use() as db:
            self.assertEqual(len(history.records(db, "joined")), 3)
            targets = {s["details"]["retained"]: s["targets"] for s in history.manual_tuning_samples(db)}
            self.assertEqual(targets, {"1.png": {"spacing": 0}, "3.png": {"offset": -3}})

    def test_queue_restart_both_axes_history_rotation_and_trim_guard(self):
        workspace = Workspace(self.root / "state")
        path = self.root / "日漫" / "合页.cbz"
        path.parent.mkdir()
        names = [f"{i}.png" for i in range(1, 6)]
        with ZipFile(path, "w") as book:
            for i, name in enumerate(names, 1):
                book.writestr(name, picture(i))
        version = stamp(path)
        specs = [
            dict(names=["2.png", "1.png"], angles=[90, 180], vertical=False,
                 stamp=version, gap=9, gap_color="black",
                 tuning=dict(model=spread.SEAM_VERSION, spacing=dict(auto=2, final=9, manual=True),
                             offset=dict(auto=-5, final=0, manual=True))),
            dict(names=["5.png", "4.png"], angles=[0, 270], vertical=True,
                 stamp=version, gap=13, gap_color="white"),
        ]
        with workspace.use() as db:
            db.finish(path, version, digest(path), "checked", Report(pages=5, review={"2.png": {}}))
            row, = history.records(db, "inbox")
            jobs.enqueue_join(db, row["id"], specs[0])
            jobs.enqueue_neighbor_join(db, path, "4.png", specs[1])
            self.assertEqual(history.manual_tuning_samples(db), [])
        with workspace.use() as db:
            queue = db.conn.execute("SELECT * FROM repair_queue").fetchall()
            projected = neighbors.read_neighbors(path, "3.png", version=version, queue=queue, details=True)
            self.assertEqual(projected.names, ("1.png", "3.png", "4.png"))
            self.assertEqual(projected.sizes, ((55, 30), (18, 30), (30, 62)))
            self.assertEqual(projected.images[0].getpixel((30, 1)), (0, 0, 0))
            self.assertEqual(projected.images[1].getpixel((1, 30)), (255, 255, 255))
            worker = jobs.RepairWorker(workspace, self.root, self.root, lambda: None)
            worker._first = None
            worker._drain(db)
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(page_names(path), ["1.png", "3.png", "4.png"])
            joined = {r["name"]: r for r in history.records(db, "joined")}
            self.assertEqual(len({r["event"] for r in joined.values()}), 1)
            for first, spec, preview in zip((1, 4), specs, projected.images):
                row = joined[f"{first}.png"]
                details = json.loads(row["join_info"])
                self.assertEqual({k: details[k] for k in spec}, spec)
                with read_page(path, row["name"]) as merged:
                    self.assertEqual((merged.size, merged.tobytes()), (preview.size, preview.tobytes()))
                with self.assertRaisesRegex(ValueError, "间距"):
                    spread.preview_trim(row)
                with self.assertRaisesRegex(ValueError, "间距"):
                    jobs.enqueue_trim(db, row["id"], dict(stamp=stamp(path), trim=[1, 1]))
                for bad in (dict(gap=2), dict(gap_color="red"), dict(trim=[1, 1])):
                    with self.assertRaises(ValueError):
                        spread.check_details(dict(details, **bad), row["name"])
            history.repair(Engine(db, self.root, None, None), self.root, joined["1.png"]["id"], 90)
        with workspace.use() as db:
            sample, = history.manual_tuning_samples(db)
            self.assertEqual(sample["targets"], {"spacing": 9, "offset": 0})
            self.assertEqual(sample["details"]["tuning"], specs[0]["tuning"])
            self.assertEqual(sample["details"]["names"], specs[0]["names"])
            self.assertEqual(sample["path"], str(path))
            for row in history.records(db, "joined"):
                first = int(Path(row["name"]).stem)
                self.assertEqual(row["current_total"], 90 if first == 1 else 0)
                for i, restored in enumerate(history.join_comparison(row)[:2], first):
                    with Image.open(BytesIO(picture(i))) as original:
                        self.assertEqual((restored.size, restored.tobytes()), (original.size, original.tobytes()))

    def test_epub_kept_wrapper_uses_width_including_gap(self):
        from test_spread_epub import FIRST, SECOND, KEPT, sources
        path, dest = self.root / "book.epub", self.root / "merged.epub"
        files = sources()
        files[FIRST], files[SECOND] = picture(1), picture(2)
        with ZipFile(path, "w") as book:
            book.writestr("mimetype", "application/epub+zip")
            for name, data in files.items():
                book.writestr(name, data)
        spec = dict(names=[SECOND, FIRST], angles=[0, 0], vertical=False, stamp=stamp(path),
                    gap=8, gap_color="white")
        _, _, details = spread.render_join(path, dest, spec)
        self.assertEqual(details["output_size"], [41, 30])
        self.assertEqual(page_names(dest), [FIRST])
        with ZipFile(dest) as book:
            page = ET.fromstring(book.read(KEPT))
            self.assertEqual(page.find(".//{*}meta").get("content"), "width=41, height=30, initial-scale=1")

    def test_sloping_seam_only_uses_bands_at_full_cut(self):
        from test_seam import complementary, encode
        path, dest = self.root / "book.cbz", self.root / "out.cbz"
        pages = complementary()
        names = ["1.png", "2.png"]
        with ZipFile(path, "w") as z:
            for page, name in zip(pages, names):
                z.writestr(name, encode(page))
        full, bands, _ = spread._join_edges(pages, False)
        self.assertEqual(full, [10, 16])
        self.assertEqual(spread.straight_limit(full, bands), [10, 12])
        self.assertEqual(spread.straight_limit(full, None), full)
        for vertical in (False, True):
            base = dict(names=names, angles=[90, 90] if vertical else [0, 0],
                        vertical=vertical, stamp=stamp(path))
            for trim in ([0, 0], [3, 5], [10, 12], full):
                with self.subTest(vertical=vertical, trim=trim):
                    spec = dict(base, trim=trim)
                    _, _, details = spread.render_join(path, dest, spec)
                    self.assertEqual("seam" in details, trim == full)
                    with ZipFile(path) as z, neighbors._queued_image(z, names[0], spec) as queued, \
                            read_page(dest, names[0]) as saved:
                        self.assertEqual(queued.tobytes(), saved.tobytes())
                        self.assertEqual(saved.size[int(vertical)], 610 - sum(trim))
                        for i, original in enumerate(pages):
                            with spread.restore_part(saved, details, i) as restored:
                                self.assertEqual(restored.tobytes(), original.tobytes())
            for unsafe in ([10, 13], [9, 16], [11, 11]):
                with self.subTest(vertical=vertical, unsafe=unsafe), self.assertRaisesRegex(ValueError, "裁量"):
                    spread.render_join(path, dest, dict(base, trim=unsafe))
