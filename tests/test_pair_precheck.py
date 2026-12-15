"""只用临时书和临时进度验证相邻页 MCP，不读取用户书库。"""

import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, pairscan, precheck
from comicfix.engine import Engine
from comicfix.ledger import Workspace, key, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


class PairPrecheckTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = Workspace(self.root / "state", precheck=True)
        self.db = self.enterContext(self.workspace.use())
        self.book = self.root / "日漫" / "test.cbz"
        self.book.parent.mkdir()
        with ZipFile(self.book, "w") as z:
            for name, size, color in (("a.png", (800, 1200), "red"), ("b.png", (400, 1200), "blue"),
                                      ("c.png", (800, 1200), "green")):
                with Image.new("RGB", size, color) as image, BytesIO() as buf:
                    image.save(buf, format="PNG")
                    z.writestr(name, buf.getvalue())
        self.original = self.book.read_bytes()
        self.sha = digest(self.book)
        self.scan_id = self.call("status")["scan_id"]

    def publish(self, *, vertical=False, angles=(0, 0), review=None):
        self.db.finish(self.book, stamp(self.book), self.sha, "checked", Report(pages=3, review=review or {}))
        self.publish_pair(vertical, angles)

    def publish_pair(self, vertical, angles):
        pair = dict(first="a.png", second="b.png", names=["b.png", "a.png"], angles=list(angles),
                    score=.95, reason="测试候选", vertical=vertical)
        with self.db.guard, self.db.conn:
            pairscan.publish(self.db, key(self.book), pairscan.Result(self.sha, True, "default", [pair]))

    def call(self, method, **kw):
        if method != "status":
            kw["scan_id"] = self.scan_id
        return precheck.dispatch(self.workspace, self.root, method, kw)

    def submit(self, item, **changes):
        d = dict(token=item["token"], decision="keep", layout="panels", join="none", reason="两页各自完整")
        d.update(changes)
        return self.call("submit", decisions=[d])

    def legacy_dismissed_pair(self):
        self.publish()
        item, = self.call("next")["items"]
        self.submit(item, pair_clear=True)
        with self.db.conn:
            self.db.conn.execute("DELETE FROM review_undo")
            self.db.conn.execute("DELETE FROM pair_rejection_details")
        return dict(book=self.book.name, names=["b.png", "a.png"], angles=[0, 0],
                    join="horizontal", reason="右侧文字被切断")

    def test_reopen_legacy_pair_for_manual_review_in_original_book_order(self):
        args = self.legacy_dismissed_pair()
        result = self.call("reopen_pair", **args)
        self.assertEqual((result["reopened"], result["stale"], result["manual"], result["pending"]), (1, 0, 1, 0))
        for name in args["names"]:
            row, = history.records(self.db, "inbox", search=name)
            pair = row["pair"]
            self.assertEqual((row["name"], row["review_stage"]), (name, "manual"))
            self.assertEqual((pair["first"], pair["second"]), ("a.png", "b.png"))
            self.assertEqual((pair["names"], pair["angles"], pair["vertical"]), (args["names"], [0, 0], False))
            self.assertIn(args["reason"], row["review_reason"])
        replay = self.call("reopen_pair", **args)
        self.assertEqual((replay["reopened"], replay["stale"], replay["inbox"]), (0, 1, 1))
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_reopen_pair_needs_exact_book_adjacent_rejection_and_free_pages(self):
        args = self.legacy_dismissed_pair()
        with self.assertRaises(ValueError):
            self.call("reopen_pair", **dict(args, angles=[0]))
        with self.db.conn:
            self.db.conn.execute("INSERT INTO pair_rejections VALUES(?,?,?)", (key(self.book), "a.png", "c.png"))
        for changes in (dict(book="other.cbz"), dict(names=["c.png", "b.png"]), dict(names=["c.png", "a.png"])):
            result = self.call("reopen_pair", **dict(args, **changes))
            self.assertEqual((result["reopened"], result["stale"], result["inbox"]), (0, 1, 0))
        other = dict(first="b.png", second="c.png", names=["c.png", "b.png"], angles=[0, 0],
                     score=.9, reason="新配对", vertical=False)
        with self.db.conn:
            pairscan.publish(self.db, key(self.book), pairscan.Result(self.sha, True, "default", [other]))
        result = self.call("reopen_pair", **args)
        self.assertEqual((result["reopened"], result["stale"]), (0, 1))
        row, = history.records(self.db, "inbox")
        self.assertEqual(row["pair"], other)

    def rejected_after_turns(self):
        self.db.finish(self.book, stamp(self.book), self.sha, "checked",
                       Report(pages=3, review={"a.png": {}, "b.png": {}}))
        for row in history.records(self.db, "inbox"):
            jobs.enqueue(self.db, row["id"], 90, accept_after=True)
        batch = [dict(r) for r in self.db.conn.execute("SELECT * FROM repair_queue")]
        history.repair_batch(Engine(self.db, self.root, None, None), self.root, batch)
        self.sha = digest(self.book)
        self.publish_pair(True, (0, 0))
        item, = self.call("next")["items"]
        self.submit(item, pair_clear=True)
        rejected, = history.records(self.db, "noop")
        return rejected

    def test_reopen_after_accepted_turns_preserves_current_orientation(self):
        rejected = self.rejected_after_turns()
        edits = history.records(self.db, "accepted")
        self.assertEqual([e["total"] for e in edits], [90, 90])
        history.reopen_rejected(self.workspace, rejected)
        row, = history.records(self.db, "inbox")
        self.assertEqual(row["review_stage"], "manual")
        self.assertEqual(row["pair"], json.loads(rejected["saved_pair"]))
        self.assertEqual(row["pair"]["angles"], [0, 0])
        self.assertEqual(history.records(self.db, "accepted"), edits)
        self.assertEqual(history.count(self.db, "noop"), 0)
        self.assertEqual(digest(self.book), self.sha)
        jobs.enqueue_join(self.db, row["id"], dict(names=row["pair"]["names"], angles=[0, 0],
                                                   vertical=True, stamp=stamp(self.book)))
        batch = [dict(r) for r in self.db.conn.execute("SELECT * FROM repair_queue")]
        history.repair_batch(Engine(self.db, self.root, None, None), self.root, batch)
        self.assertEqual(history.count(self.db, "joined"), 1)

    def test_reopen_cannot_override_accepted_or_pending_turn(self):
        rejected = self.rejected_after_turns()
        args = dict(book=self.book.name, names=["b.png", "a.png"], join="vertical", reason="核对跨页")
        for angles in ([90, 0], [0, 90]):
            self.assertEqual(self.call("reopen_pair", **args, angles=angles)["stale"], 1)
        history.accept(self.db, history.records(self.db, "accepted")[0]["id"], False)
        with self.assertRaises(ValueError):
            history.reopen_rejected(self.workspace, rejected)
        self.assertEqual(history.records(self.db, "noop"), [rejected])
        self.assertEqual(digest(self.book), self.sha)

    def test_previous_receipt_cannot_undo_a_new_manual_rejection(self):
        self.publish()
        item, = self.call("next")["items"]
        self.submit(item, pair_clear=True)
        rejected, = history.records(self.db, "noop")
        history.reopen_rejected(self.workspace, rejected)
        pair, = history.records(self.db, "inbox")
        history.dismiss_pair(self.db, pair["id"])
        second, = history.records(self.db, "noop")
        self.assertNotEqual(second["id"], rejected["id"])
        with self.assertRaises(ValueError):
            history.reopen_rejected(self.workspace, rejected)
        result = self.call("restore", tokens=[item["token"]])
        self.assertEqual((result["restored"], result["stale"], result["inbox"]), (0, 1, 0))
        self.assertEqual(history.records(self.db, "noop"), [second])

    def test_restore_dismissed_pair_and_its_weak_singles_together(self):
        self.publish(review={"a.png": {}, "b.png": {}})
        item, = self.call("next")["items"]
        self.assertEqual(self.submit(item, pair_clear=True)["kept"], 2)
        records = history.records(self.db, "noop")
        self.assertEqual([r["action"] for r in records].count("rejected_pair"), 1)
        self.assertEqual([r["action"] for r in records].count("question"), 2)
        self.assertEqual(history.count(self.db, "noop", "b.png"), 2)
        result = self.call("restore", tokens=[item["token"]])
        self.assertEqual(history.count(self.db, "noop"), 0)
        self.assertEqual((result["restored"], result["kept"], result["pending"], result["inbox"]), (1, 0, 1, 1))
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM pair_rejections").fetchone())
        singles = self.db.conn.execute("""SELECT name FROM questions WHERE pair_info IS NULL
                                         AND precheck='waiting' AND confirmed_at IS NULL""")
        self.assertEqual({r[0] for r in singles}, {"a.png", "b.png"})
        fresh, = self.call("next")["items"]
        self.assertNotEqual(fresh["token"], item["token"])
        self.assertEqual((fresh["pair"], fresh["angles"], fresh["split"]), ("horizontal", [0, 0], 320))
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_restore_pair_cannot_override_a_new_lease_on_either_page(self):
        self.publish(review={"a.png": {"deferred_angle": 90}, "b.png": {}})
        item, = self.call("next")["items"]
        self.submit(item, pair_clear=True)
        single, = self.call("next")["items"]
        result = self.call("restore", tokens=[item["token"]])
        self.assertEqual((result["stale"], result["in_flight"], result["kept"]), (1, 1, 1))
        self.assertTrue(self.db.conn.execute("SELECT 1 FROM pair_rejections").fetchone())
        self.assertEqual(self.submit(single, decision="right")["submitted"], 1)

    def test_correct_legacy_manual_pair_with_original_reason(self):
        self.publish(review={"a.png": {}})
        item, = self.call("next")["items"]
        self.submit(item, decision="manual", join="vertical", reason="上下延伸")
        with self.db.conn:
            self.db.conn.execute("DELETE FROM review_undo")
        change = dict(token=item["token"], decision="keep", layout="panels", join="none",
                      pair_clear=True, reason="两边分镜完整")
        result = self.call("correct", decisions=[change], legacy_reasons=["上下延伸"])
        self.assertEqual((result["corrected"], result["inbox"], result["kept"]), (1, 0, 1))
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_correction_returns_untouched_replacement_pair_to_alternatives(self):
        import json
        self.publish()
        alt = dict(first="b.png", second="c.png", names=["c.png", "b.png"], angles=[0, 0],
                   score=.8, reason="备选", vertical=False)
        with self.db.conn:
            self.db.conn.execute("INSERT INTO pair_alternatives VALUES(?,?,?,?)",
                                 (key(self.book), "b.png", "c.png", json.dumps(alt)))
        item, = self.call("next")["items"]
        self.submit(item, pair_clear=True)
        self.assertEqual(self.db.conn.execute("SELECT partner FROM questions").fetchone()[0], "c.png")
        change = dict(token=item["token"], decision="manual", layout="spread", join="horizontal",
                      reason="分界两边的画面连续")
        result = self.call("correct", decisions=[change])
        self.assertEqual((result["corrected"], result["manual"], result["pending"]), (1, 1, 0))
        self.assertEqual(self.db.conn.execute("SELECT partner FROM questions").fetchone()[0], "b.png")
        self.assertEqual(json.loads(self.db.conn.execute("SELECT info FROM pair_alternatives").fetchone()[0]), alt)

    def test_correct_pair_between_clear_and_manual_updates_both_singles(self):
        self.publish(review={"a.png": {}, "b.png": {}})
        item, = self.call("next")["items"]
        self.submit(item, pair_clear=True)
        manual = dict(token=item["token"], decision="manual", layout="spread", join="horizontal",
                      reason="中缝两侧的轮廓相接")
        clear = dict(token=item["token"], decision="keep", layout="panels", join="none",
                     pair_clear=True, reason="两边分镜完整")
        result = self.call("correct", decisions=[manual])
        self.assertEqual((result["corrected"], result["manual"], result["kept"]), (1, 1, 0))
        pair, = history.records(self.db, "inbox")
        self.assertIn("可能横拼", pair["review_reason"])
        self.assertIn(manual["reason"], pair["review_reason"])
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM pair_rejections").fetchone())
        result = self.call("correct", decisions=[clear])
        self.assertEqual((result["corrected"], result["inbox"], result["kept"]), (1, 0, 2))
        self.assertTrue(self.db.conn.execute("SELECT 1 FROM pair_rejections").fetchone())
        self.assertEqual(self.call("restore", tokens=[item["token"]])["pending"], 1)
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_one_token_two_named_members_and_no_other_pages(self):
        self.publish()
        opened = []
        original = ZipFile.open

        def capture(z, name, *args, **kwargs):
            opened.append(name)
            return original(z, name, *args, **kwargs)

        with patch.object(ZipFile, "open", capture):
            self.assertEqual(self.call("status")["pending"], 1)
            self.assertFalse(opened)
            item, = self.call("next")["items"]
            self.assertEqual(set(item), {"token", "jpeg", "pair", "split", "angles"})
            self.assertEqual((item["pair"], item["angles"], item["split"]), ("horizontal", [0, 0], 320))
            with Image.open(BytesIO(base64.b64decode(item["jpeg"]))) as image:
                self.assertEqual(image.size, (960, 960))
                self.assertFalse(image.getexif())
                self.assertGreater(image.getpixel((300, 480))[2], 240)
                self.assertGreater(image.getpixel((340, 480))[0], 240)
            self.assertEqual(self.call("received", tokens=[item["token"]])["received"], 1)
            result = self.submit(item, pair_clear=True)
            self.assertEqual((result["submitted"], result["inbox"]), (1, 0))
            self.assertEqual(opened, ["b.png", "a.png"])
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_rotated_trial_cannot_clear_and_cannot_apply_one_angle_to_both(self):
        self.publish(vertical=True, angles=(90, 270))
        item, = self.call("next")["items"]
        self.assertEqual((item["pair"], item["angles"], item["split"]), ("vertical", [90, 270], 320))
        with Image.open(BytesIO(base64.b64decode(item["jpeg"]))) as image:
            self.assertEqual(image.size, (960, 960))
            self.assertGreater(image.getpixel((480, 300))[2], 240)
            self.assertGreater(image.getpixel((480, 340))[0], 240)
        result = self.submit(item, pair_clear=True)
        self.assertEqual((result["pending"], result["manual"]), (0, 1))
        row, = history.records(self.db, "inbox")
        self.assertIn("检查拼接", row["review_reason"])
        self.assertFalse(self.call("next")["items"])
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_unaware_client_cannot_silently_dismiss_trial(self):
        self.publish()
        item, = self.call("next")["items"]
        with self.assertRaises(ValueError):
            self.submit(item, pair_clear=1)
        self.assertEqual(self.submit(item)["manual"], 1)
        self.assertEqual(self.submit(item, pair_clear=True)["stale"], 1)
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM repair_queue").fetchone())

    def test_two_independent_turns_still_claim_one_pair(self):
        self.publish(vertical=True, angles=(90, 90),
                     review={name: {"deferred_angle": 90} for name in ("a.png", "b.png")})
        status = self.call("status")
        self.assertEqual((status["pending"], status["inbox"]), (1, 2))
        item, = self.call("next")["items"]
        self.assertEqual(item["angles"], [90, 90])
        self.assertEqual(self.submit(item, pair_clear=True)["inbox"], 2)
        self.assertFalse(self.call("next")["items"])

    def test_submitted_join_evidence_always_wins_over_keep(self):
        self.publish()
        item, = self.call("next")["items"]
        result = self.submit(item, join="vertical", layout="spread", pair_clear=True)
        self.assertEqual((result["manual"], result["kept"]), (1, 0))
        row, = history.records(self.db, "inbox")
        self.assertIn("可能竖拼", row["review_reason"])

    def test_pair_dismissal_preserves_existing_rotation_and_removes_only_weak_task(self):
        self.publish(review={"a.png": {"deferred_angle": 90, "score": .99}, "b.png": {}})
        self.assertEqual(self.call("status")["inbox"], 1)
        item, = self.call("next")["items"]
        result = self.submit(item, pair_clear=True)
        self.assertEqual((result["inbox"], result["pending"]), (1, 1))
        row, = history.records(self.db, "inbox")
        self.assertEqual((row["name"], row["suggestion"], row["pair"]), ("a.png", 90, None))
        kept, = history.records(self.db, "kept")
        self.assertEqual(kept["name"], "b.png")
        rotation, = self.call("next")["items"]
        result = self.submit(rotation, decision="right", reason="页码应右转")
        self.assertEqual((result["manual"], result["pending"]), (1, 0))
        self.assertEqual(history.records(self.db, "inbox")[0]["suggestion"], 90)
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM repair_queue").fetchone())
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_previously_submitted_rotation_survives_pair_review(self):
        self.db.finish(self.book, stamp(self.book), self.sha, "checked", Report(pages=3, review={"a.png": {}}))
        item, = self.call("next")["items"]
        self.assertEqual(self.submit(item, decision="left", reason="页码需左转")["manual"], 1)
        original, = history.records(self.db, "inbox")
        self.publish()
        pair, = self.call("next")["items"]
        self.assertEqual(self.submit(pair, pair_clear=True)["manual"], 1)
        restored, = history.records(self.db, "inbox")
        self.assertEqual(restored["id"], original["id"])
        self.assertEqual((restored["suggestion"], restored["review_reason"]), (270, "页码需左转"))
        self.assertFalse(self.call("next")["items"])
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_either_member_queued_protects_pair(self):
        self.publish()
        item, = self.call("next")["items"]
        with self.db.guard, self.db.conn:
            self.db.conn.execute("""INSERT INTO repair_queue(path_key,path,name,edit_id,angle,created_at)
                                    VALUES(?,?,?,1,90,'now')""", (key(self.book), str(self.book), "b.png"))
        self.assertEqual(self.call("received", tokens=[item["token"]])["stale"], 1)
        self.assertEqual(self.submit(item, pair_clear=True)["stale"], 1)
        self.assertEqual(self.call("status")["pending"], 0)
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM pair_rejections").fetchone())

    def test_pair_expiry_concurrent_claims_and_manual_takeover(self):
        self.publish()
        with ThreadPoolExecutor(max_workers=2) as pool:
            batches = list(pool.map(self.call, ["next", "next"]))
        old, = [item for b in batches for item in b["items"]]
        with self.db.guard, self.db.conn:
            self.db.conn.execute("UPDATE questions SET review_until=0 WHERE review_token=?", (old["token"],))
        fresh, = self.call("next")["items"]
        self.assertNotEqual(fresh["token"], old["token"])
        self.assertEqual(self.call("received", tokens=[old["token"]])["stale"], 1)
        self.assertEqual(self.submit(old, pair_clear=True)["stale"], 1)
        pair, = history.records(self.db, "inbox")
        history.dismiss_pair(self.db, pair["id"])
        self.assertEqual(self.submit(fresh, pair_clear=True)["stale"], 1)
        self.assertEqual(self.call("status")["inbox"], 0)

    def test_cancel_failed_pair_reclaims_with_new_token_only(self):
        self.publish(review={"a.png": {}, "b.png": {}})
        old, = self.call("next")["items"]
        self.call("received", tokens=[old["token"]])
        pair, = history.records(self.db, "inbox")
        job = jobs.enqueue_join(self.db, pair["id"], dict(
            names=pair["pair"]["names"], angles=[0, 0], vertical=False, stamp=stamp(self.book)))
        self.assertEqual(self.call("status")["in_flight"], 0)
        self.assertFalse(self.call("next")["items"])
        self.assertEqual(jobs.cancel_failed_join(self.db, job), 0)
        jobs._fail(self.db, [{"id": job}], "模拟失败")
        self.assertEqual(jobs.cancel_failed_join(self.db, job), 1)
        self.assertEqual(self.call("status")["pending"], 1)
        self.assertEqual(self.submit(old, pair_clear=True)["stale"], 1)
        fresh, = self.call("next")["items"]
        self.assertNotEqual(old["token"], fresh["token"])
        self.assertEqual(self.submit(fresh, pair_clear=True)["submitted"], 1)
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_expiry_during_delivery_returns_retry_without_image(self):
        self.publish()
        render = precheck._pair_thumbnail

        def expire(path, row):
            result = render(path, row)
            with self.db.guard, self.db.conn:
                self.db.conn.execute("UPDATE questions SET review_until=0 WHERE id=?", (row["id"],))
            return result

        with patch.object(precheck, "_pair_thumbnail", expire):
            result = self.call("next")
        self.assertEqual((result["items"], result["pending"], result["busy"]), ([], 1, True))
        self.assertEqual(len(self.call("next")["items"]), 1)

    def test_lease_bound_to_trial_order_and_angles(self):
        self.publish()
        item, = self.call("next")["items"]
        with self.db.guard, self.db.conn:
            row = self.db.conn.execute("SELECT * FROM questions WHERE review_token=?", (item["token"],)).fetchone()
            pair = json.loads(row["pair_info"])
            pair["names"].reverse()
            self.db.conn.execute("UPDATE questions SET pair_info=? WHERE id=?", (json.dumps(pair), row["id"]))
        self.assertEqual(self.call("received", tokens=[item["token"]])["stale"], 1)
        self.assertEqual(self.submit(item, pair_clear=True)["stale"], 1)
        self.assertEqual(self.call("status")["inbox"], 1)

    def test_mismatched_pair_names_are_forwarded_without_reading(self):
        self.publish()
        with self.db.guard, self.db.conn:
            self.db.conn.execute("""UPDATE questions SET pair_info=json_set(pair_info,'$.names[0]','c.png')
                                    WHERE pair_info IS NOT NULL""")
        with patch.object(precheck, "_package_image", side_effect=AssertionError("不能读取配对外的页面")):
            result = self.call("next")
        self.assertEqual((result["items"], result["forwarded"], result["manual"]), ([], 1, 1))

    def test_checked_single_only_when_no_join_evidence(self):
        self.publish(review={"c.png": {"deferred_angle": 90, "score": .99}})
        items = self.call("next")["items"]
        single, = [item for item in items if item.get("pair_checked")]
        pair, = [item for item in items if item.get("pair")]
        self.assertEqual(self.submit(single, layout="single")["kept"], 1)
        self.assertEqual(self.submit(pair, decision="right", layout="spread")["manual"], 1)
        self.assertEqual(self.book.read_bytes(), self.original)
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM repair_queue").fetchone())

    def test_half_allowed_only_for_covered_ordinary_page(self):
        self.publish(review={"c.png": {"deferred_angle": 90, "score": .99}})
        items = self.call("next")["items"]
        single, = [item for item in items if item.get("pair_checked")]
        pair, = [item for item in items if item.get("pair")]
        self.assertEqual(self.submit(single, layout="half", reason="上半页大格完整，页码正立")["kept"], 1)
        result = self.submit(pair, layout="half", pair_clear=True)
        self.assertEqual((result["manual"], result["kept"]), (1, 1))
        self.assertTrue(history.records(self.db, "inbox")[0]["pair"])
        self.assertEqual(self.book.read_bytes(), self.original)

    def test_half_coverage_is_per_page_and_never_overrides_join_or_rotation(self):
        review = {name: {} for name in ("a.png", "b.png", "c.png")}
        pairs = pairscan.Result(self.sha, True, "default", [], covered={"a.png", "b.png"})
        self.db.finish(self.book, stamp(self.book), self.sha, "checked", Report(pages=3, review=review), pairs=pairs)
        items = self.call("next", limit=3)["items"]
        first, second = [item for item in items if item.get("pair_checked")]
        other, = [item for item in items if not item.get("pair_checked")]
        with self.assertRaises(ValueError):
            self.submit(other, layout="half", pair_checked=True)
        self.submit(other, layout="half")
        self.submit(first, layout="half", join="horizontal", reason="对白被右边缘截断")
        result = self.submit(second, layout="half", decision="right", reason="页码需右转")
        self.assertEqual((result["manual"], result["kept"]), (3, 0))
        rows = history.records(self.db, "inbox")
        self.assertEqual(sorted(r["guess"] for r in rows), [0, 0, 90])
        self.assertTrue(any("可能横拼" in r["review_reason"] for r in rows))
        self.assertEqual(self.book.read_bytes(), self.original)
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM repair_queue").fetchone())

    def test_checked_big_panels_still_require_a_clear_direction_and_no_join(self):
        for layout in ("half", "single"):
            d = dict(layout=layout, join="none", decision="keep", reason="对白正立")
            self.assertFalse(precheck._recommendation(d, layout_only=True, pair_checked=True)[0])
            for change in (dict(decision="manual"), dict(join="vertical"), dict(join="both"),
                           dict(join="unclear"), dict(layout="spread"), dict(layout="unclear")):
                with self.subTest(layout=layout, change=change):
                    self.assertFalse(precheck._recommendation(d | change, layout_only=False, pair_checked=True)[0])

    def epub(self, refs, extra=()):
        path = self.book.with_suffix(".epub")
        with ZipFile(self.book) as src, ZipFile(path, "w") as out:
            out.writestr("mimetype", "application/epub+zip")
            names = ["a", "b", "createinfo", *extra]
            manifest = "".join(f'<item id="{n}" href="{n}.png" media-type="image/png"/>' for n in names)
            spine = "".join(f'<itemref idref="{n}"/>' for n in refs)
            out.writestr("book.opf", f"<package><manifest>{manifest}</manifest><spine>{spine}</spine></package>")
            for n in names:
                out.writestr(n + ".png", src.read(n + ".png" if n in ("a", "b") else "c.png"))
        return path

    def test_single_body_and_non_spine_art_need_direction_but_no_neighbor(self):
        path = self.epub(["a"])
        engine = Engine(self.db, self.root, None, lambda _: Decision(0, 0, .56, True))
        result = engine.process(path, apply=True)
        self.assertEqual(result.pairs.isolated, {"a.png", "b.png", "createinfo.png"})
        self.assertFalse(result.pairs.covered)
        items = self.call("next")["items"]
        self.assertEqual(len(items), 3)
        self.assertTrue(all(i.get("pair_checked") for i in items))
        self.submit(items[0], layout="single", decision="right")
        self.submit(items[1], layout="half", join="horizontal")
        self.submit(items[2], layout="single", reason="右下角标识正读")
        kept, = history.records(self.db, "kept")
        self.assertEqual(kept["name"], "createinfo.png")
        self.assertCountEqual([r["guess"] for r in history.records(self.db, "inbox")], [0, 90])

    def test_reused_or_unreadable_spine_not_proof_of_isolation(self):
        path = self.epub(["a", "b", "a"])
        engine = Engine(self.db, self.root, None, lambda _: Decision(0, 0, .56, True))
        result = engine.process(path, apply=True)
        self.assertEqual(result.pairs.isolated, {"createinfo.png"})
        self.assertEqual([bool(i.get("pair_checked")) for i in self.call("next")["items"]], [False, False, True])
        for refs in (["a", "missing"], []):
            with self.subTest(refs=refs):
                result = engine.process(self.epub(refs), apply=True)
                self.assertTrue(result.pairs.unavailable)
                self.assertFalse(result.pairs.isolated)
                self.assertFalse(any(i.get("pair_checked") for i in self.call("next")["items"]))

    def test_explicit_rescan_only_reopens_old_layout_fallback_for_ai(self):
        names = ("createinfo", "angle", "seam", "unclear", "done", "error", "leased")
        path = self.epub(["a", "b"], names[1:])
        sha = digest(path)
        old = pairscan.Result(sha, True, "default", [], order=["a.png", "b.png"], covered={"a.png", "b.png"})
        report = Report(pages=len(names)+2, review={n + ".png": {} for n in names})
        self.db.finish(path, stamp(path), sha, "checked", report, pairs=old)
        prefix = "检查拼接 · 整页无分镜且未确认已拼好，"
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET precheck='manual',review_reason=?",
                                 (prefix + "右下标识正读，未标记相邻页检查",))
            self.db.conn.execute("UPDATE questions SET suggestion=90 WHERE name='angle.png'")
            self.db.conn.execute("UPDATE questions SET confirmed_at='ok' WHERE name='done.png'")
            self.db.conn.execute("UPDATE questions SET precheck='waiting',review_reason='' WHERE name='leased.png'")
            self.db.conn.executemany("UPDATE questions SET review_reason=? WHERE name=?", [
                ("检查拼接 · 可能横拼，右侧被截断", "seam.png"), ("方向不确定", "unclear.png"),
                ("无法核验原书或读取缩略图，请检查文件。", "error.png")])
        leased, = self.call("next")["items"]
        engine = Engine(self.db, self.root, None, None)
        self.assertEqual(engine.process(path, apply=True).action, "skipped")
        self.assertEqual(engine.process(path, apply=True, explicit=True).action, "matched")
        self.assertEqual(history.count(self.db, "kept"), 1)
        self.assertEqual(self.submit(leased, decision="right")["submitted"], 1)
        item, = self.call("next")["items"]
        self.assertTrue(item["pair_checked"])
        self.submit(item, layout="single", reason="标志正向")
        self.assertCountEqual([r["name"] for r in history.records(self.db, "kept")], ["createinfo.png", "done.png"])
        self.assertEqual(history.count(self.db, "inbox"), 5)
        self.assertEqual(engine.process(path, apply=True, explicit=True).action, "skipped")
        self.assertEqual(digest(path), sha)

    def test_old_single_image_book_and_loose_picture_use_current_page_count(self):
        with ZipFile(self.book) as src:
            raw = src.read("a.png")
        loose = self.book.with_name("loose.png")
        loose.write_bytes(raw)
        book = self.book.with_name("only.cbz")
        with ZipFile(book, "w") as z:
            z.writestr("only.png", raw)
        for path, name in ((loose, "1"), (book, "only.png")):
            self.db.finish(path, stamp(path), digest(path), "checked", Report(pages=1, review={name: {}}))
        items = self.call("next")["items"]
        self.assertEqual(len(items), 2)
        for item in items:
            self.assertTrue(item["pair_checked"])
            self.submit(item, layout="single")
        self.assertEqual(history.count(self.db, "kept"), 2)
