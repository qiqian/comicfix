"""从临时书库回查已处理页，不启动窗口或读取真实漫画。"""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, precheck
from comicfix.engine import Engine
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.vision import digest


def keep(item, layout=None):
    decision = dict(token=item["token"], decision="keep", reason="原方向正确")
    if layout is not None:
        decision["layout"] = layout
        decision["join"] = "none"
    return decision


class SpreadReopenTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = self.root / "日漫" / "测试.cbz"
        self.book.parent.mkdir()
        self.workspace = Workspace(self.root / "进度", precheck=True)
        self.scan_id = precheck.dispatch(self.workspace, self.root, "status", {})["scan_id"]

    def call(self, method, **params):
        return precheck.dispatch(self.workspace, self.root, method, dict(params, scan_id=self.scan_id))

    def register(self, db, count, path=None):
        path = path or self.book
        names = [f"{n}.png" for n in range(1, count + 1)]
        with ZipFile(path, "w") as z:
            z.comment = path.name.encode()
            if path.suffix.lower() == ".epub":
                z.writestr("mimetype", b"application/epub+zip")
            for n, name in enumerate(names):
                buf = BytesIO()
                image = Image.new("RGB", (25+n, 51), (50+n, 20, 10))
                image.putpixel((0, 0), (255, 255, 255))
                image.save(buf, "PNG")
                z.writestr(name, buf.getvalue())
        db.finish(path, stamp(path), digest(path), "checked",
                  Report(pages=count, review={name: {} for name in names}))
        ids = {r["name"]: r["id"] for r in history.records(db, "review", path.name)}
        return [ids[name] for name in names]

    def write_queue(self, db):
        queued = [dict(row) for row in db.conn.execute("SELECT * FROM repair_queue ORDER BY id")]
        history.repair_batch(Engine(db, self.root, None, None), self.root, queued)

    def rotate(self, db, page, angle=90):
        jobs.enqueue(db, page, angle, accept_after=True)
        self.write_queue(db)
        return history.records(db, "accepted")[0]["id"]

    def queue_join(self, db, page, first):
        jobs.enqueue_join(db, page, dict(names=[f"{first}.png", f"{first+1}.png"],
                                         angles=[0, 0], vertical=False, stamp=stamp(self.book)))

    def test_once_keeps_original_ids_current_angle_and_normal_review_protocol(self):
        with self.workspace.use() as db:
            first, human, ai = self.register(db, 3)
            prior = self.rotate(db, first)
            current = self.rotate(db, prior, 180)
            history.accept(db, human)
            item, = self.call("next")["items"]
            self.call("submit", decisions=[keep(item, "panels")])
            before = self.book.read_bytes()
            self.assertEqual(precheck.reopen_spreads_once(db), 3)
            rows = history.records(db, "inbox")
            self.assertCountEqual([r["id"] for r in rows], [current, human, ai])
            self.assertTrue(current > 0 and human < 0 and ai < 0)
            self.assertTrue(all(r["layout_only"] == 1 and r["review_stage"] == "waiting" for r in rows))
            self.assertEqual([r["id"] for r in history.records(db, "accepted")], [prior])
            self.assertEqual(history.count(db, "kept"), 0)
            self.assertEqual(history.count(db, "inbox"), precheck.waiting(db))
            ordinary, = self.register(db, 1, self.book.with_name("新卷.zip"))
            batch = self.call("next")
            self.assertEqual((batch["in_flight"], batch["manual"], batch["inbox"]), (4, 0, 4))
            regular, = [i for i in batch["items"] if "layout_only" not in i]
            checks = [i for i in batch["items"] if i.get("layout_only") is True]
            self.assertEqual(len(checks), 3)
            with Image.open(BytesIO(b64decode(regular["jpeg"]))) as image:
                self.assertEqual(image.size, (25, 51))
            sizes = []
            for item in checks:
                with Image.open(BytesIO(b64decode(item["jpeg"]))) as image:
                    sizes.append(image.size)
            self.assertCountEqual(sizes, [(51, 25), (26, 51), (27, 51)])
            tokens = [i["token"] for i in batch["items"]]
            self.assertEqual(self.call("received", tokens=tokens)["received"], 4)
            decisions = [keep(regular, "blank")] + [keep(i, layout) for i, layout in
                                                     zip(checks, ["panels", "blank", "panels"])]
            result = self.call("submit", decisions=decisions)
            self.assertEqual((result["submitted"], result["inbox"]), (4, 0))
            self.assertEqual(self.call("submit", decisions=decisions)["stale"], 4)
        self.workspace = Workspace(self.workspace.state, precheck=True)
        with self.workspace.use() as db:
            self.assertEqual(precheck.reopen_spreads_once(db), 0)
            self.assertFalse(self.call("next")["items"])
            self.assertCountEqual([r["id"] for r in history.records(db, "kept")], [human, ai, ordinary])
            latest, earlier = history.records(db, "accepted")
            self.assertEqual((latest["id"], latest["total"], latest["current_total"]), (current, 270, 270))
            self.assertEqual((earlier["id"], earlier["replaced_by"]), (prior, current))
            self.assertEqual(self.book.read_bytes(), before)

    def test_correction_restores_layout_check_without_undoing_accepted_rotation(self):
        with self.workspace.use() as db:
            page, = self.register(db, 1)
            current = self.rotate(db, page)
            before = self.book.read_bytes()
            self.assertEqual(precheck.reopen_spreads_once(db), 1)
            item, = self.call("next")["items"]
            self.call("submit", decisions=[keep(item, "panels")])
            change = dict(keep(item, "spread"), join="horizontal", decision="right", reason="右边需确认")
            result = self.call("correct", decisions=[change])
            self.assertEqual((result["corrected"], result["manual"]), (1, 1))
            row, = history.records(db, "inbox")
            self.assertEqual((row["id"], row["layout_only"], row["total"]), (current, 1, 90))
            suggestion, = db.conn.execute("SELECT suggestion FROM questions WHERE spread_edit=?", (current,)).fetchone()
            self.assertEqual(suggestion, 0)
            self.assertEqual(self.call("correct", decisions=[keep(item, "panels")])["inbox"], 0)
            self.assertEqual(history.records(db, "accepted")[0]["id"], current)
            self.assertEqual(self.book.read_bytes(), before)

    def test_keep_on_ambiguous_layout_or_missing_classification_needs_human_join_check(self):
        with self.workspace.use() as db:
            first, *others = self.register(db, 5)
            current = self.rotate(db, first)
            for page in others:
                history.accept(db, page)
            before = self.book.read_bytes()
            self.assertEqual(precheck.reopen_spreads_once(db), 5)
            items = self.call("next", limit=5)["items"]
            with self.assertRaises(ValueError):
                self.call("submit", decisions=[keep(items[0], "panels"), keep(items[1], "unknown")])
            decisions = [keep(i, layout) for i, layout in
                         zip(items, ["single", "half", "spread", "unclear", None])]
            result = self.call("submit", decisions=decisions)
            self.assertEqual((result["submitted"], result["manual"], result["pending"]), (5, 5, 0))
            rows = history.records(db, "inbox")
            self.assertCountEqual([r["id"] for r in rows], [current, *others])
            for row in rows:
                self.assertEqual(row["review_stage"], "manual")
                self.assertIn("检查拼接", row["review_reason"])
            self.assertFalse(self.call("next")["items"])
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(self.book.read_bytes(), before)
            self.queue_join(db, current, 1)
            self.write_queue(db)
            merged, = history.records(db, "joined")
            left, right, _ = history.join_comparison(merged)
            self.assertEqual((left.size, right.size), ((51, 25), (26, 51)))
            self.assertEqual(history.count(db, "inbox"), 3)

    def test_human_accept_and_join_invalidate_both_kinds_of_token(self):
        with self.workspace.use() as db:
            first, partner, other = self.register(db, 3)
            current = self.rotate(db, first)
            other = self.rotate(db, other)
            history.accept(db, partner)
            self.assertEqual(precheck.reopen_spreads_once(db), 3)
            items = self.call("next")["items"]
            history.accept(db, other)
            self.queue_join(db, current, 1)
            self.assertEqual(self.call("received", tokens=[i["token"] for i in items])["stale"], 3)
            result = self.call("submit", decisions=[keep(i, "single") for i in items])
            self.assertEqual((result["submitted"], result["stale"], result["inbox"]), (0, 3, 0))
            self.assertEqual(precheck.waiting(db), 0)
            self.write_queue(db)
            self.assertEqual(history.count(db, "joined"), 1)

    def test_reopen_preserves_existing_lease_and_prevents_direction_rescan(self):
        with self.workspace.use() as db:
            first, kept, ordinary = self.register(db, 3)
            current = self.rotate(db, first)
            history.accept(db, kept)
            item, = self.call("next")["items"]
            self.assertNotIn("layout_only", item)
            with db.conn:
                db.conn.execute("UPDATE questions SET model='old'")
            self.assertEqual(precheck.reopen_spreads_once(db), 2)
            self.assertFalse(db.recheck(self.book, digest(self.book)))
            self.assertEqual(self.call("received", tokens=[item["token"]])["received"], 1)
            self.call("submit", decisions=[keep(item, "panels")])
            self.assertEqual([r["id"] for r in history.records(db, "kept")], [ordinary])
        self.workspace = Workspace(self.workspace.state, precheck=True)
        with self.workspace.use() as db:
            self.assertEqual(precheck.reopen_spreads_once(db), 0)
            self.assertCountEqual([r["id"] for r in history.records(db, "inbox")], [current, kept])
            self.assertEqual(len(self.call("next")["items"]), 2)

    def test_skip_previous_book_joined_pages_and_queued_pair(self):
        with self.workspace.use() as db:
            path = self.book.with_name("换书.cbz")
            old, = self.register(db, 1, path)
            self.rotate(db, old)
            with ZipFile(path, "a") as z:
                z.comment = b"new edition"
            db.finish(path, stamp(path), digest(path), "checked", Report(pages=1))
            previous, = history.records(db, "accepted")
            self.assertTrue(previous["other_book"])
            self.assertIsNone(previous["replaced_by"])
            a, _, b, _, c, d, e = self.register(db, 7)
            self.queue_join(db, a, 1)
            self.write_queue(db)
            self.queue_join(db, b, 3)
            self.write_queue(db)
            self.rotate(db, history.records(db, "joined")[0]["id"])
            c = self.rotate(db, c)
            history.accept(db, d)
            history.accept(db, e)
            self.queue_join(db, c, 5)
            self.assertEqual(precheck.reopen_spreads_once(db), 1)
            self.assertEqual([r["id"] for r in history.records(db, "inbox")], [e])
            self.assertEqual(history.count(db, "joined"), 2)
            self.assertEqual(jobs.status(db), (1, 0, ""))
            self.assertEqual(len(self.call("next")["items"]), 1)

    def test_failure_rolls_back_both_the_reset_and_startup_marker(self):
        with self.workspace.use() as db:
            first, kept = self.register(db, 2)
            self.rotate(db, first)
            history.accept(db, kept)
            before = self.book.read_bytes()
            db.conn.execute("""CREATE TEMP TRIGGER stop_reopen BEFORE INSERT ON questions
                WHEN NEW.spread_edit>0 BEGIN SELECT RAISE(ABORT,'interrupt'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "interrupt"):
                precheck.reopen_spreads_once(db)
            self.assertEqual(history.count(db, "kept"), 1)
            self.assertEqual(history.count(db, "accepted"), 1)
            self.assertEqual(precheck.waiting(db), 0)
            db.conn.execute("DROP TRIGGER stop_reopen")
            self.assertEqual(precheck.reopen_spreads_once(db), 2)
            self.assertEqual(precheck.reopen_spreads_once(db), 0)
            self.assertEqual(self.book.read_bytes(), before)

    def test_rotation_proposal_cannot_change_an_existing_decision(self):
        with self.workspace.use() as db:
            first, kept = self.register(db, 2)
            prior = self.rotate(db, first)
            history.accept(db, kept)
            before = self.book.read_bytes()
            self.assertEqual(precheck.reopen_spreads_once(db), 2)
            proposed = [dict(keep(i, "half"), decision="flip", join="both")
                        for i in self.call("next")["items"]]
            self.assertEqual(self.call("submit", decisions=proposed)["manual"], 2)
            rows = history.records(db, "inbox")
            self.assertEqual([(r["id"], r["total"], r.get("guess", 0)) for r in rows],
                             [(prior, 90, 0), (kept, 0, 0)])
            self.assertTrue(all("横拼竖拼" in r["review_reason"] for r in rows))
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertFalse(self.call("next")["items"])
            self.assertEqual(self.book.read_bytes(), before)

    def test_only_archive_formats_reopen_even_with_legacy_pdf(self):
        with self.workspace.use() as db:
            expected = []
            for suffix in (".ZIP", ".EPUB"):
                page, = self.register(db, 1, self.book.with_suffix(suffix))
                history.accept(db, page)
                expected.append(page)
            for suffix in (".PDF", ".png"):
                path = self.book.with_suffix(suffix)
                Image.new("RGB", (15, 30)).save(path)
                db.finish(path, stamp(path), digest(path), "checked", Report(pages=1, review={"1": {}}))
            # 旧版保留过 PDF，当前界面已禁止该操作。
            with db.conn:
                db.conn.execute("UPDATE questions SET confirmed_at=opened_at WHERE name='1'")
            self.assertEqual(precheck.reopen_spreads_once(db), 2)
            self.assertCountEqual([r["id"] for r in history.records(db, "inbox")], expected)
            self.assertEqual(history.count(db, "kept"), 2)
            self.assertEqual(len(self.call("next")["items"]), 2)
