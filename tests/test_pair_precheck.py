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

from comicfix import history, pairscan, precheck
from comicfix.ledger import Workspace, key, stamp
from comicfix.pages import Report
from comicfix.vision import digest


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
        self.assertEqual(precheck.release(self.db), 1)
        self.assertEqual(self.submit(fresh, pair_clear=True)["stale"], 1)
        self.assertEqual(self.call("status")["manual"], 1)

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
