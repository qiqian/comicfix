"""用临时漫画通过正常扫描入口验证拼接补查和持久化去重。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image, ImageDraw

import correct
from comicfix import history, jobs, pairmodel, pairscan
from comicfix.engine import Engine, PreviewStopped
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


def hint():
    return dict(score=.95, angles=[0, 0], vertical=False, reverse=True, reason="跨页")


class BackfillTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "state"
        self.folder = self.root / "日漫"
        self.folder.mkdir()
        self.book = self.make_book("old.cbz")
        self.workspace = Workspace(self.state, precheck=True)
        with self.workspace.use() as db:
            db.finish(self.book, stamp(self.book), digest(self.book), "checked",
                      Report(pages=3, review={n: dict(guess=90, deferred_angle=90, score=.99)
                                              for n in ("1.png", "2.png", "3.png")}))
            self.ids = {r["name"]: r["id"] for r in history.records(db, "inbox")}
            history.accept(db, self.ids["1.png"])
            jobs.enqueue(db, self.ids["2.png"], 90, accept_after=True)
            self.drain(db)

    def drain(self, db):
        worker = jobs.RepairWorker(self.workspace, self.root, self.root, lambda: None)
        worker._first = None
        worker._drain(db)
        self.assertEqual(jobs.status(db), (0, 0, ""))

    def make_book(self, file, delta=0):
        path = self.folder / file
        with ZipFile(path, "w") as book:
            book.writestr("ComicInfo.xml", "<ComicInfo><Manga>YesAndRightToLeft</Manga></ComicInfo>")
            for i in range(1, 4):
                with Image.new("RGB", (200+i+delta, 300), "white") as im:
                    ImageDraw.Draw(im).rectangle((10, 10, 110, 100), fill="black")
                    buf = BytesIO()
                    im.save(buf, "PNG")
                    book.writestr(f"{i}.png", buf.getvalue())
        return path

    def scan(self, *args):
        # 和窗口相同的入口。每次重建 Workspace，保证跳过不依赖内存状态。
        workspace = Workspace(self.state, precheck=True)
        lines = []

        class Model:
            device = "test"

            def __call__(self, image):
                return Decision(0, 0, .99)

        with workspace.use():
            workspace.begin_scan()
            try:
                code = correct.main(["apply", *args, str(self.folder)], workspace=workspace,
                                    home=self.root, state=self.state, library=self.root,
                                    detector_factory=lambda device: Model(), output=lines.append)
            finally:
                workspace.end_scan()
        self.assertEqual(code, 0, lines)
        return "\n".join(lines)

    def original_records(self):
        with self.workspace.use() as db:
            return [list(map(tuple, db.conn.execute("SELECT * FROM " + table)))
                    for table in ("files", "edits", "history", "results", "questions WHERE pair_info IS NULL")]

    def test_restart_repeat_add_new_and_verify_never_redo_completed_book(self):
        before = self.original_records()
        original = self.book.read_bytes()
        with patch.object(pairscan, "scan", wraps=pairscan.scan) as check:
            with patch.object(pairmodel, "match", side_effect=[hint(), None]) as model:
                self.assertIn("已补查拼接 1", self.scan())
                first = model.call_args_list[0]
                self.assertEqual(first.kwargs["fixed"], (True, True))
                self.assertEqual(first.args[2], (0, 0))
                self.assertEqual(model.call_args_list[1].kwargs["fixed"], (True, False))
            self.assertEqual(check.call_count, 1)
            self.assertEqual(original, self.book.read_bytes())
            self.assertEqual(before, self.original_records())
            with self.workspace.use() as db:
                row, = [r for r in history.records(db, "inbox") if r["pair"]]
                self.assertEqual(row["pair"]["angles"], [0, 0])
            with patch("comicfix.engine._copy", side_effect=AssertionError("已完成书不应重读")):
                self.assertIn("已核验跳过 1", self.scan())
            self.assertEqual(check.call_count, 1)
            self.scan("--verify")
            self.assertEqual(check.call_count, 1)
            new = self.make_book("fresh.cbz", 11)
            self.assertIn("已核验跳过 1", self.scan())
            self.assertEqual([c.args[1] for c in check.call_args_list], [self.book, new])
            self.assertIn("已核验跳过 2", self.scan())
            self.assertEqual(check.call_count, 2)

    def test_previous_pair_scan_marker_is_reused_after_ui_upgrade(self):
        with self.workspace.use() as db, db.conn:
            db.conn.execute("""INSERT INTO pair_scans
                SELECT path_key,sha256,'pairs-1',1,'书内标记',1 FROM files""")
        with patch.object(pairscan, "scan") as check:
            self.assertIn("已核验跳过 1", self.scan())
            check.assert_not_called()

    def test_new_confirmation_during_scan_prevents_stale_rotation(self):
        with self.workspace.use() as db:
            engine = Engine(db, self.root, None, None)

            def confirm(x, y, angles, **kwargs):
                if not angles[1]:
                    return None
                history.accept(db, self.ids["3.png"])
                return dict(hint(), angles=[0, 90])

            with patch.object(pairmodel, "match", side_effect=confirm):
                with self.assertRaisesRegex(ValueError, "新的方向确认"):
                    engine.process(self.book, apply=True)
            self.assertTrue(pairscan.needed(db, self.book, digest(self.book)))
            self.assertEqual(history.count(db, "kept"), 2)

    def test_dismissed_pair_stays_dismissed_and_existing_keeps_id_after_upgrade(self):
        with patch.object(pairmodel, "match", side_effect=lambda *a, **k: hint()):
            self.scan()
            with self.workspace.use() as db:
                item, = [r for r in history.records(db, "inbox") if r["pair"]]
                history.dismiss_pair(db, item["id"])
                alt, = history.records(db, "inbox")
                self.assertEqual(alt["partner"], "3.png")
                with db.conn:
                    db.conn.execute("UPDATE pair_scans SET version='old'")
            self.scan()
            with self.workspace.use() as db:
                same, = history.records(db, "inbox")
                self.assertEqual(same["id"], alt["id"])
                history.dismiss_pair(db, same["id"])
                single, = history.records(db, "inbox")
                self.assertEqual(single["id"], self.ids["3.png"])
                self.assertEqual(history.count(db, "kept"), 1)
            self.assertIn("已核验跳过 1", self.scan())

    def test_stopped_book_retries_without_revoking_confirmation(self):
        stop = Event()
        before = self.original_records()
        with self.workspace.use() as db:
            engine = Engine(db, self.root, None, None)
            with patch.object(pairmodel, "match", side_effect=lambda *a, **k: stop.set()):
                with self.assertRaises(PreviewStopped):
                    engine.process(self.book, apply=True, stop=stop)
            self.assertTrue(pairscan.needed(db, self.book, digest(self.book)))
        self.assertEqual(before, self.original_records())
        with patch.object(pairmodel, "match", return_value=None):
            self.assertIn("已补查拼接 1", self.scan())
            self.assertIn("已核验跳过 1", self.scan())

    def test_joined_result_never_participates_again(self):
        with self.workspace.use() as db:
            jobs.enqueue_neighbor_join(db, self.book, "1.png",
                dict(names=["2.png", "1.png"], angles=[0, 0], vertical=False, stamp=stamp(self.book)))
            self.drain(db)
        original = self.book.read_bytes()
        with patch.object(pairmodel, "match") as check:
            self.assertIn("已补查拼接 1", self.scan())
            check.assert_not_called()
        self.assertEqual(self.book.read_bytes(), original)
        self.assertIn("已核验跳过 1", self.scan())
