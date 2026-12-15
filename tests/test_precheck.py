"""仅使用临时书库测试复核取图、并发领取、接管及已确认写回。"""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

import comic_review_mcp as server
from comicfix import history, jobs, precheck, review_bridge
from comicfix.engine import Engine
from comicfix.ledger import Workspace, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


def decision(item, action="keep"):
    return dict(token=item["token"], decision=action, layout="panels", join="none", reason="页码方向测试")


class PrecheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "进度"
        self.workspace = Workspace(self.state, precheck=True)
        self.book = self.root / "日漫" / "测试.cbz"
        self.book.parent.mkdir()
        with ZipFile(self.book, "w") as z:
            for i in range(6):
                buf = BytesIO()
                Image.new("RGB", (40+i, 1100), (10+i*30, 2, 3)).save(buf, format="PNG")
                z.writestr(f"{i}.png", buf.getvalue())
        self.before = self.book.read_bytes()
        self.workspace.begin_scan()
        with self.workspace.use() as db:
            decisions = iter([Decision(0, 0, .99)] +
                             [Decision(0, guess, .63, True) for guess in (90, 180, 270, 0, 180)])
            engine = Engine(db, self.root, None, lambda _: next(decisions))
            self.assertEqual(engine.process(self.book, apply=True).action, "checked")
            self.assertEqual(engine.process(self.book, apply=True).action, "skipped")
            self.assertEqual(history.count(db, "inbox"), 5)
            rows = history.records(db, "inbox")
            self.assertEqual([r["raw_guess"] for r in reversed(rows)], [90, 180, 270, 0, 180])
            self.assertTrue(all(r["guess"] == r["suggestion"] == 0 and
                                r["review_stage"] == "waiting" for r in rows))
        self.assertEqual(self.before, self.book.read_bytes())
        self.scan_id = self.call("status")["scan_id"]

    def call(self, method, **kw):
        if method != "status":
            kw.setdefault("scan_id", self.scan_id)
        return precheck.dispatch(self.workspace, self.root, method, kw)

    def test_restore_two_decisions_requeues_only_those_pages_with_fresh_tokens(self):
        items = self.call("next", limit=5)["items"]
        batch = [decision(i, action) for i, action in zip(items, ("keep", "keep", "left", "manual", "keep"))]
        self.call("submit", decisions=batch)
        tokens = [items[i]["token"] for i in (0, 2)]
        self.workspace = Workspace(self.state, precheck=True)
        result = self.call("restore", tokens=tokens)
        self.assertEqual((result["restored"], result["stale"], result["restored_indices"]), (2, 0, [0, 1]))
        self.assertEqual((result["pending"], result["manual"], result["kept"], result["in_flight"]), (2, 1, 2, 0))
        with self.workspace.use() as db:
            waiting = [r for r in history.records(db, "inbox") if r["review_stage"] == "waiting"]
            self.assertEqual({r["name"] for r in waiting}, {"1.png", "3.png"})
            self.assertTrue(all(not r["suggestion"] and not r["review_reason"] for r in waiting))
        self.assertEqual(self.call("restore", tokens=tokens)["stale"], 2)
        fresh = self.call("next")["items"]
        self.assertEqual(len(fresh), 2)
        self.assertTrue(set(tokens).isdisjoint(i["token"] for i in fresh))
        self.assertEqual(self.call("submit", decisions=[decision(i) for i in fresh])["submitted"], 2)
        # 同页再次提交相同理由后，旧凭据也不能借兼容入口撤销新结论。
        replay = self.call("restore", tokens=tokens, legacy_reasons=[batch[0]["reason"]]*2)
        self.assertEqual((replay["stale"], replay["kept"]), (2, 4))
        self.assertEqual(self.book.read_bytes(), self.before)

    def test_restore_skips_human_and_queued_pages_and_can_send_to_manual(self):
        items = self.call("next", limit=3)["items"]
        tokens = [i["token"] for i in items]
        with self.workspace.use() as db:
            ids = dict(db.conn.execute("SELECT review_token,-id FROM questions WHERE review_token IS NOT NULL"))
            self.call("submit", decisions=[decision(i, a) for i, a in zip(items, ("keep", "keep", "right"))])
            history.accept(db, ids[tokens[0]], False)
            jobs.enqueue(db, ids[tokens[2]], 90, accept_after=True)
            result = self.call("restore", tokens=tokens, target="manual")
            self.assertEqual((result["restored_indices"], result["stale"], result["pending"]), ([1], 2, 2))
            self.assertEqual(jobs.status(db)[0], 1)
            stages = {r["id"]: r["review_stage"] for r in history.records(db, "inbox")}
            self.assertEqual([stages[ids[t]] for t in tokens[:2]], ["manual", "manual"])
        self.assertEqual(self.book.read_bytes(), self.before)

    def legacy_keeps(self):
        first, second = self.call("next", limit=2)["items"]
        reason = "页码和文字端正"
        with self.workspace.use() as db, db.conn:
            db.conn.execute("""UPDATE questions SET confirmed_at='old', precheck='kept', review_reason=?,
                               review_token=NULL, review_sending=0, review_until=0 WHERE review_token IS NOT NULL""",
                            (reason,))
        return first, second, reason

    def test_restore_legacy_keep_requires_original_token_and_exact_reason(self):
        first, second, reason = self.legacy_keeps()
        for args in (dict(tokens=[first["token"]]), dict(tokens=[first["token"]], legacy_reasons=["不同理由"]),
                     dict(tokens=["0"*64], legacy_reasons=[reason])):
            self.assertEqual(self.call("restore", **args)["stale"], 1)
        result = self.call("restore", tokens=[second["token"]], legacy_reasons=[reason])
        self.assertEqual((result["restored"], result["kept"]), (1, 1))
        with self.workspace.use() as db:
            kept, = history.records(db, "kept")
            self.assertEqual(kept["name"], "1.png")

    def test_restore_rejects_invalid_batches_and_previous_scan(self):
        item, = self.call("next", limit=1)["items"]
        token = item["token"]
        self.call("submit", decisions=[decision(item)])
        for args in (dict(tokens=[]), dict(tokens=[token, token]), dict(tokens=["bad"]),
                     dict(tokens=[token], target="keep"), dict(tokens=[token], legacy_reasons=[])):
            with self.assertRaises(ValueError):
                self.call("restore", **args)
        self.workspace.end_scan()
        self.workspace.begin_scan()
        with self.assertRaises(ValueError):
            self.call("restore", tokens=[token])
        self.assertEqual(self.call("status")["kept"], 1)

    def test_correct_two_legacy_keeps_directly_without_reclaiming_or_writing(self):
        first, second, reason = self.legacy_keeps()
        changes = [dict(decision(first, "right"), reason="页码需右转"),
                   dict(decision(second, "left"), reason="对白需左转")]
        self.assertEqual(self.call("correct", decisions=changes, legacy_reasons=["错误"]*2)["stale"], 2)
        result = self.call("correct", decisions=changes, legacy_reasons=[reason]*2)
        self.assertEqual((result["corrected"], result["corrected_indices"], result["stale"]), (2, [0, 1], 0))
        self.assertEqual((result["manual"], result["kept"], result["pending"]), (2, 0, 3))
        with self.workspace.use() as db:
            manual = {r["name"]: (r["suggestion"], r["review_reason"]) for r in history.records(db, "inbox")
                      if r["review_stage"] == "manual"}
            self.assertEqual(manual, {"1.png": (90, "页码需右转"), "2.png": (270, "对白需左转")})
            self.assertEqual(jobs.status(db)[0], 0)
        self.assertEqual(self.book.read_bytes(), self.before)

    def test_correct_same_token_again_but_never_undo_a_human_choice(self):
        first, second = self.call("next", limit=2)["items"]
        self.call("submit", decisions=[decision(first, "manual"), decision(second, "flip")])
        self.assertEqual(self.call("correct", decisions=[decision(first), decision(second)])["kept"], 2)
        with self.workspace.use() as db:
            row = next(r for r in history.records(db, "kept") if r["name"] == "1.png")
            history.accept(db, row["id"], False)
        result = self.call("correct", decisions=[decision(first, "left"), decision(second, "flip")])
        self.assertEqual((result["corrected_indices"], result["stale"]), ([1], 1))
        restored = self.call("restore", tokens=[second["token"]])
        self.assertEqual((restored["restored"], restored["manual"], restored["pending"]), (1, 1, 4))
        self.assertEqual(self.call("correct", decisions=[decision(second)])["stale"], 1)

    def test_correct_old_manual_requires_full_reason_even_with_join_prefix(self):
        item, = self.call("next", limit=1)["items"]
        change = dict(decision(item, "left"), join="horizontal", layout="spread", reason="画面在右侧中断")
        self.call("submit", decisions=[change])
        with self.workspace.use() as db, db.conn:
            db.conn.execute("DELETE FROM review_undo")  # 模拟升级前的记录
        for reason in ("右侧中断", "画面在右侧"):
            self.assertEqual(self.call("correct", decisions=[decision(item)], legacy_reasons=[reason])["stale"], 1)
        result = self.call("correct", decisions=[decision(item)], legacy_reasons=[change["reason"]])
        self.assertEqual((result["corrected"], result["kept"], result["manual"]), (1, 1, 0))

    def test_correction_rejects_changed_book_and_rolls_back_if_replacement_fails(self):
        item, = self.call("next", limit=1)["items"]
        self.call("submit", decisions=[decision(item)])
        with patch.object(precheck, "_apply_decision", side_effect=RuntimeError("中断")):
            with self.assertRaises(RuntimeError):
                self.call("correct", decisions=[decision(item, "left")])
        self.assertEqual(self.call("status")["kept"], 1)
        self.book.write_bytes(b"changed")
        result = self.call("correct", decisions=[decision(item, "left")])
        self.assertEqual((result["corrected"], result["stale"], result["kept"]), (0, 1, 1))

    def test_correction_requires_layout_and_join_and_cannot_bypass_join_review(self):
        item, = self.call("next", limit=1)["items"]
        self.call("submit", decisions=[decision(item)])
        for key in ("layout", "join"):
            incomplete = decision(item)
            del incomplete[key]
            with self.assertRaises(ValueError):
                self.call("correct", decisions=[incomplete])
        change = dict(decision(item), join="horizontal", layout="spread", reason="右侧画面截断")
        result = self.call("correct", decisions=[change])
        self.assertEqual((result["corrected"], result["manual"], result["kept"]), (1, 1, 0))
        with self.workspace.use() as db:
            row = next(r for r in history.records(db, "inbox") if r["name"] == "1.png")
            self.assertIn("可能横拼", row["review_reason"])
            self.assertIn("右侧画面截断", row["review_reason"])

    def test_chat_checks_local_suggestions_without_writing_images(self):
        items = self.call("next", limit=5)["items"]
        self.call("submit", decisions=[decision(i) for i in items])
        with self.workspace.use() as db, ZipFile(self.book) as z:
            for i, angle in enumerate((90, 180, 270)):
                path = self.book.with_name(f"test{i}.png")
                path.write_bytes(z.read(f"{i}.png"))
                engine = Engine(db, self.root, None, lambda _: Decision(angle, angle, .98))
                outcome = engine.process(path, apply=True)
                self.assertEqual(outcome.report.review["1"]["deferred_angle"], angle)
                self.assertFalse(outcome.report.turned)
                self.assertEqual(history.records(db, "inbox")[0]["guess"], angle)
            self.assertEqual(self.call("status")["pending"], 3)
            items = self.call("next")["items"]
            self.assertEqual(len(items), 3)
            result = self.call("submit", decisions=[decision(i, action) for i, action in
                                                   zip(items, ["keep", "manual", "right"])])
            self.assertEqual((result["pending"], result["manual"], result["kept"]), (0, 2, 6))
            self.assertEqual([r["guess"] for r in history.records(db, "inbox")], [90, 0])
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertFalse(self.call("next")["items"])
            for i in range(3):
                self.assertEqual(self.book.with_name(f"test{i}.png").read_bytes(), z.read(f"{i}.png"))

    def test_model_update_does_not_reclaim_human_or_active_ai_pages(self):
        token = self.call("next", limit=1)["items"][0]["token"]
        with self.workspace.use() as db:
            with db.conn:
                db.conn.execute("UPDATE questions SET model='old'")
            self.assertEqual(len(db.recheck(self.book, digest(self.book))), 4)
            active = db.conn.execute("SELECT -id FROM questions WHERE review_token=?", (token,)).fetchone()[0]
            history.accept(db, active, False)
            self.assertEqual(len(db.recheck(self.book, digest(self.book))), 4)
            self.assertEqual(precheck.waiting(db), 4)
        self.assertEqual(self.call("received", tokens=[token])["stale"], 1)

    def test_spreads_on_either_axis_remain_manual_even_when_upright(self):
        items = self.call("next", limit=5)["items"]
        cases = [("single", "none", "keep"), ("half", "vertical", "keep"),
                 ("panels", "horizontal", "keep"), ("spread", "both", "left"),
                 ("panels", "none", "keep")]
        decisions = [dict(decision(item, action), layout=layout, join=join, reason="字" * 100)
                     for item, (layout, join, action) in zip(items, cases)]
        result = self.call("submit", decisions=decisions)
        self.assertEqual((result["pending"], result["manual"], result["kept"]), (0, 4, 1))
        self.assertFalse(self.call("next")["items"])
        with self.workspace.use() as db:
            rows = history.records(db, "inbox")[::-1]
            self.assertEqual([r["guess"] for r in rows], [0, 0, 0, 270])
            for r, hint in zip(rows, ("整页无分镜", "可能竖拼", "可能横拼", "横拼竖拼均可能")):
                self.assertEqual(r["review_stage"], "manual")
                self.assertIn(hint, r["review_reason"])
                self.assertIn("检查拼接", r["review_reason"])
                self.assertLessEqual(len(r["review_reason"]), 100)
            self.assertEqual(jobs.status(db), (0, 0, ""))
        self.assertEqual(self.book.read_bytes(), self.before)

    def test_layout_and_join_checks_are_both_needed_for_keep(self):
        items = self.call("next", limit=5)["items"]
        changes = [decision(item) for item in items]
        del changes[0]["layout"]
        del changes[1]["join"]
        changes[2].update(layout="blank", join="unclear")
        changes[3].update(layout="unclear")
        changes[4].update(layout="blank")
        result = self.call("submit", decisions=changes)
        self.assertEqual((result["pending"], result["manual"], result["kept"]), (0, 4, 1))
        self.assertFalse(self.call("next")["items"])

    def test_candidate_only_no_previous_or_regular_pages(self):
        opened = []
        original = ZipFile.open
        def capture(z, name, *args, **kwargs):
            opened.append(name)
            return original(z, name, *args, **kwargs)
        with patch.object(ZipFile, "open", capture):
            status = self.call("status")
            self.assertEqual((status["scanning"], status["pending"], status["inbox"]), (True, 5, 5))
            self.assertEqual(opened, [])
            first = self.call("next", limit=1)["items"][0]
            self.assertEqual(set(first), {"jpeg", "token"})
            self.assertEqual(opened, ["1.png"])
            with Image.open(BytesIO(base64.b64decode(first["jpeg"]))) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertEqual(max(im.size), 960)
                self.assertGreater(im.height, im.width)
                self.assertFalse(im.getexif())
            self.call("submit", decisions=[decision(first)])
            self.assertEqual(opened, ["1.png"])
        self.assertEqual(self.book.read_bytes(), self.before)

    def test_decisions_persist_only_explicit_human_accept_rotates(self):
        batch = self.call("next", limit=6)
        self.assertEqual((batch["in_flight"], batch["pending"]), (5, 0))
        self.assertFalse(self.call("next")["items"])
        decisions = [decision(item, action) for item, action in
                     zip(batch["items"], ["keep", "right", "left", "flip", "manual"])]
        self.workspace.end_scan()
        self.workspace = Workspace(self.state, precheck=True)
        status = self.call("submit", decisions=decisions)
        self.assertEqual((status["manual"], status["in_flight"], status["kept"], status["scanning"]),
                         (4, 0, 1, False))
        self.assertEqual(self.call("submit", decisions=decisions)["stale"], 5)
        self.assertFalse(self.call("next")["items"])
        with self.workspace.use() as db:
            rows = history.records(db, "inbox")
            self.assertEqual([r["guess"] for r in rows], [0, 180, 270, 90])
            self.assertTrue(all(r["review_reason"] and r["review_stage"] == "manual" for r in rows))
            self.assertEqual(jobs.status(db), (0, 0, ""))
            self.assertEqual(self.book.read_bytes(), self.before)
            history.accept(db, history.records(db, "kept")[0]["id"], False)
            self.assertEqual(precheck.waiting(db), 0)
            jobs.enqueue(db, rows[-1]["id"], 90, accept_after=True)
            queued = [dict(r) for r in db.conn.execute("SELECT * FROM repair_queue")]
            history.repair_batch(Engine(db, self.root, None, None), self.root, queued)
            self.assertEqual(history.count(db, "accepted"), 1)
        with ZipFile(self.book) as z:
            with Image.open(BytesIO(z.read("2.png"))) as image:
                self.assertEqual(image.size, (1100, 42))
        self.assertFalse(self.call("next")["items"])

    def test_parallel_clients_no_repeat_and_human_wins(self):
        with self.workspace.use() as db, ThreadPoolExecutor(max_workers=2) as pool:
            batches = list(pool.map(lambda _: self.call("next", limit=3), range(2)))
            self.assertEqual(sorted(len(b["items"]) for b in batches), [2, 3])
            tokens = [i for b in batches for i in b["items"]]
            self.assertEqual(len({i["token"] for i in tokens}), 5)
            rows = history.records(db, "inbox")
            self.assertTrue(all(r["review_stage"] == "sending" for r in rows))
            history.accept(db, rows[0]["id"])
            jobs.enqueue(db, rows[1]["id"], 270, accept_after=True)
            receipt = self.call("received", tokens=[i["token"] for i in tokens])
            self.assertEqual((receipt["received"], receipt["stale"], receipt["sending"]), (3, 2, 0))
            result = self.call("submit", decisions=[decision(i, "right") for i in tokens])
            self.assertEqual((result["submitted"], result["stale"], result["manual"]), (3, 2, 3))
            self.assertEqual(history.count(db, "kept"), 1)
            self.assertEqual(jobs.status(db)[0], 1)
            self.assertEqual(self.book.read_bytes(), self.before)

    def test_busy_head_does_not_block_later_books_or_lease_skipped_pages(self):
        # 首卷有五页，超过本批的三页。后两卷合起来填满该批，解锁后仍先取首卷。
        second, third = (self.book.with_name(name) for name in ("乙.cbz", "丙.cbz"))
        with self.workspace.use() as db:
            for path, names in [(second, ("0.png",)), (third, ("4.png", "5.png"))]:
                path.write_bytes(self.before)
                with ZipFile(path, "a") as z:
                    z.comment = path.name.encode()
                db.finish(path, stamp(path), digest(path), "checked",
                          Report(pages=6, review={name: {} for name in names}))
            with self.workspace.book(self.book), patch.object(
                    precheck, "_thumbnail", wraps=precheck._thumbnail) as thumb:
                batch = self.call("next", limit=3)
                self.assertFalse(batch["busy"])
                self.assertEqual([c.args for c in thumb.call_args_list],
                                 [(second, "0.png"), (third, "4.png"), (third, "5.png")])
                self.assertEqual((batch["pending"], batch["in_flight"], batch["sending"]), (5, 3, 3))
                self.assertFalse(self.workspace.book(second).locked())
                self.assertFalse(self.workspace.book(third).locked())
                self.call("submit", decisions=[decision(i) for i in batch["items"]])
                busy = self.call("next", limit=3)
                self.assertTrue(busy["busy"])
                self.assertEqual((busy["items"], busy["pending"], busy["in_flight"], busy["manual"]),
                                 ([], 5, 0, 0))
                self.assertEqual(thumb.call_count, 3)
                self.assertFalse(db.conn.execute("""SELECT 1 FROM questions WHERE confirmed_at IS NULL
                    AND (review_token IS NOT NULL OR review_sending OR review_until)""").fetchone())
            with patch.object(precheck, "_thumbnail", wraps=precheck._thumbnail) as thumb:
                resumed = self.call("next", limit=3)
                self.assertEqual([c.args for c in thumb.call_args_list],
                                 [(self.book, f"{i}.png") for i in (1, 2, 3)])
                self.assertEqual((resumed["pending"], resumed["in_flight"], resumed["kept"]), (2, 3, 3))

    def test_claim_failure_releases_book_locks(self):
        with patch.object(precheck, "_token", side_effect=RuntimeError("模拟领取失败")):
            with self.assertRaisesRegex(RuntimeError, "模拟领取失败"):
                self.call("next")
        self.assertFalse(self.workspace.book(self.book).locked())
        self.assertEqual(self.call("status")["pending"], 5)

    def test_expiry_scan_boundary_and_manual_takeover(self):
        old = self.call("next", limit=1)["items"][0]
        with self.workspace.use() as db, db.conn:
            db.conn.execute("UPDATE questions SET review_until=1 WHERE review_token=?", (old["token"],))
        new = self.call("next", limit=1)["items"][0]
        self.assertNotEqual(new["token"], old["token"])
        self.assertEqual(self.call("received", tokens=[old["token"]])["stale"], 1)
        self.assertEqual(self.call("submit", decisions=[decision(old)])["stale"], 1)
        self.workspace.end_scan()
        self.workspace.begin_scan()
        with self.assertRaises(ValueError):
            self.call("next")
        with self.assertRaises(ValueError):
            self.call("submit", decisions=[decision(new)])
        with self.assertRaises(ValueError):
            self.call("received", tokens=[new["token"]])
        self.scan_id = self.call("status")["scan_id"]
        with self.workspace.use() as db:
            page = history.records(db, "inbox")[0]
            history.accept(db, page["id"])
        self.assertEqual(self.call("submit", decisions=[decision(new)])["stale"], 1)
        self.assertEqual(self.call("status")["pending"], 4)
        self.assertEqual(len(self.call("next", limit=5)["items"]), 4)

    def test_received_once_delivery_and_ack_expire_independently(self):
        batch = self.call("next", limit=6)
        tokens = [entry["token"] for entry in batch["items"]]
        self.assertEqual((batch["in_flight"], batch["sending"], batch["pending"]), (5, 5, 0))
        with self.workspace.use() as db:
            left = [r[0] for r in db.conn.execute("SELECT review_until-unixepoch() FROM questions")]
            self.assertTrue(all(50 < n <= 60 for n in left))
        self.workspace = Workspace(self.state, precheck=True)
        with patch.object(precheck, "read_page", side_effect=AssertionError("回执不能再读图片")):
            for invalid in ([], tokens*2, tokens[:1]*2, ["bad"], [None], [{}], tokens[0]):
                with self.assertRaises(ValueError):
                    self.call("received", tokens=invalid)
            receipt = self.call("received", tokens=tokens[:2])
            self.assertEqual((receipt["received"], receipt["stale"], receipt["in_flight"],
                              receipt["sending"], receipt["pending"]), (2, 0, 5, 3, 0))
            with self.workspace.use() as db, db.conn:
                rows = history.records(db, "inbox")
                self.assertEqual([r["review_stage"] for r in rows], ["sending"]*3+["in_flight"]*2)
                clock = db.conn.execute("SELECT unixepoch()").fetchone()[0]
                self.assertTrue(all(590 < r["review_until"] - clock <= 600 for r in rows[-2:]))
                db.conn.execute("UPDATE questions SET review_until=review_until-65")
                before = dict(db.conn.execute("SELECT review_token,review_until FROM questions"))
            repeated = self.call("received", tokens=tokens)
            self.assertEqual((repeated["received"], repeated["stale"], repeated["in_flight"],
                              repeated["sending"], repeated["pending"]), (0, 5, 2, 0, 3))
            with self.workspace.use() as db:
                self.assertEqual(before, dict(db.conn.execute("SELECT review_token,review_until FROM questions")))
                rows = history.records(db, "inbox")
                self.assertEqual([r["review_stage"] for r in rows], ["waiting"]*3+["in_flight"]*2)
        retry = self.call("next", limit=6)
        self.assertEqual((len(retry["items"]), retry["sending"], retry["in_flight"]), (3, 3, 5))
        self.assertFalse(set(tokens).intersection(i["token"] for i in retry["items"]))
        with self.workspace.use() as db:
            current = retry["items"][0]["token"]
            page = db.conn.execute("SELECT -id FROM questions WHERE review_token=?", (current,)).fetchone()[0]
            history.accept(db, page)
        ack = self.call("received", tokens=[i["token"] for i in retry["items"]])
        self.assertEqual((ack["stale"], ack["received"], ack["in_flight"]), (1, 2, 4))

    def test_large_jpegs_respect_transport_budget_and_release_unsent(self):
        # 逼真高噪点图片，单页 Base64 超过 450 KiB。两页直接拼接会超出上限。
        noise = random.Random(31).randbytes(800*750*3)
        seen = []
        def read(path, name, max_side):
            seen.append(name)
            return Image.frombytes("RGB", (800, 750), noise)
        with patch.object(precheck, "read_page", read):
            result = self.call("next", limit=6)
            self.assertEqual(seen, ["1.png", "2.png"])
            self.assertEqual((len(result["items"]), result["sending"], result["pending"]), (1, 1, 4))
            response = server._result("next", result, {"limit": 6, "scan_id": self.scan_id})
            self.assertLess(len(json.dumps(response).encode()), 1024**2)
            jpeg = result["items"][0]["jpeg"]
            self.assertTrue(450*1024 < len(jpeg) <= 900*1024)
            with Image.open(BytesIO(base64.b64decode(jpeg))) as image:
                image.load()
                self.assertEqual(image.size, (800, 750))
            self.assertEqual(self.call("next", limit=1)["sending"], 2)
            self.assertEqual(seen[-1], "2.png")
            with patch.object(precheck, "MAX_IMAGE_BYTES", 400*1024):
                small = self.call("next", limit=1)
                self.assertEqual(seen[-1], "3.png")
                self.assertEqual(seen.count("3.png"), 1)
                thumb = small["items"][0]["jpeg"]
                self.assertLessEqual(len(thumb), 400*1024)
                with Image.open(BytesIO(base64.b64decode(thumb))) as image:
                    image.load()
                    self.assertEqual(image.size, (800, 750))

    def test_old_lease_survives_migration_without_extension(self):
        first = self.call("next", limit=1)["items"][0]
        con = sqlite3.connect(self.state / "records.sqlite3")
        try:
            con.executescript("""ALTER TABLE questions DROP COLUMN review_sending;
                              UPDATE questions SET review_until=unixepoch()+300 WHERE review_token IS NOT NULL;""")
            deadline = con.execute("SELECT max(review_until) FROM questions").fetchone()[0]
        finally:
            con.close()
        status = self.call("received", tokens=[first["token"]])
        self.assertEqual((status["received"], status["stale"], status["in_flight"], status["sending"]), (0, 1, 1, 0))
        with self.workspace.use() as db:
            row = history.records(db, "inbox")[-1]
            self.assertEqual((row["review_stage"], row["review_until"]), ("in_flight", deadline))
        self.assertEqual(self.call("submit", decisions=[decision(first)])["submitted"], 1)

    def test_manual_write_to_other_page_does_not_require_refetch(self):
        items = self.call("next", limit=6)["items"]
        with self.workspace.use() as db:
            first = history.records(db, "inbox")[-1]
            jobs.enqueue(db, first["id"], 90, accept_after=True)
            queued = [dict(r) for r in db.conn.execute("SELECT * FROM repair_queue")]
            history.repair_batch(Engine(db, self.root, None, None), self.root, queued)
        self.assertNotEqual(self.book.read_bytes(), self.before)
        with patch.object(precheck, "read_page", side_effect=AssertionError("不能重复读取同卷未改页")):
            result = self.call("submit", decisions=[decision(i) for i in items])
            self.assertEqual((result["stale"], result["submitted"], result["kept"]), (1, 4, 4))
            self.assertFalse(self.call("next")["items"])

    def test_stale_file_and_invalid_input(self):
        first = self.call("next", limit=1)["items"][0]
        with self.assertRaises(ValueError):
            self.call("submit", decisions=[decision(first)]*2)
        with self.assertRaises(ValueError):
            self.call("submit", decisions=[decision(first, "accept")])
        self.book.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.call("submit", decisions=[decision(first)])
        result = self.call("next")
        self.assertEqual((result["items"], result["forwarded"], result["kept"]), ([], 4, 0))
        self.assertEqual(self.book.read_bytes(), b"changed")

    def test_protocol_restart_with_real_isolated_db(self):
        def local(method, params):
            return review_bridge.request(method, params, state=self.state, home=self.root, library=self.root)
        with patch.object(server, "_request", local):
            tools = {t["name"]: t for t in server.TOOLS}
            r = server._call(tools["comic_review_next"], dict(scan_id=self.scan_id, limit=1))
            self.assertEqual([c["type"] for c in r["content"]], ["text", "text", "image"])
            self.assertNotIn(self.book.name, json.dumps(r, ensure_ascii=False))
            header = json.loads(r["content"][0]["text"])
            self.assertEqual(header["sending"], 1)
            token = r["content"][1]["text"].split("=")[1]
            receipt = server._call(tools["comic_review_received"], dict(scan_id=self.scan_id, tokens=[token]))
            self.assertEqual(len(receipt["content"]), 1)
            summary = json.loads(receipt["content"][0]["text"])
            self.assertEqual((summary["received"], summary["sending"], summary["in_flight"]), (1, 0, 1))
            result = server._call(tools["comic_review_submit"], dict(scan_id=self.scan_id,
                                  decisions=[decision({"token": token})]))
            self.assertEqual(len(result["content"]), 1)
            self.assertEqual(json.loads(result["content"][0]["text"])["kept"], 1)
            new = dict(decision({"token": token}, "manual"), layout="spread", join="horizontal",
                       reason="右边的人物被截断")
            reply = server._call(tools["comic_review_correct"], dict(scan_id=self.scan_id, decisions=[new]))
            summary = json.loads(reply["content"][0]["text"])
            self.assertEqual((summary["corrected_indices"], summary["kept"], summary["manual"]), ([0], 0, 1))
            with self.workspace.use() as db:
                saved = json.loads(db.conn.execute("SELECT decision FROM review_undo").fetchone()[0])
                self.assertEqual(saved, {k: v for k, v in new.items() if k != "token"})
            reply = server._call(tools["comic_review_restore"], dict(scan_id=self.scan_id, tokens=[token]))
            self.assertEqual(json.loads(reply["content"][0]["text"])["restored_indices"], [0])
            self.assertEqual(self.book.read_bytes(), self.before)

    def test_legacy_pending_stays_visible_without_pdf_or_confirmed(self):
        with self.workspace.use() as db:
            history.accept(db, history.records(db, "inbox")[0]["id"])
            pdf = self.book.with_suffix(".PDF")
            pdf.write_bytes(b"%PDF")
            db.finish(pdf, stamp(pdf), digest(pdf), "checked", Report(pages=1, review={"1": {}}))
        con = sqlite3.connect(self.state / "records.sqlite3")
        try:
            con.executescript("""
            DROP INDEX review_wait_idx;
            DROP INDEX review_token_idx;
            ALTER TABLE questions DROP COLUMN precheck;
            ALTER TABLE questions DROP COLUMN review_token;
            ALTER TABLE questions DROP COLUMN review_until;
            ALTER TABLE questions DROP COLUMN review_sending;
            ALTER TABLE questions DROP COLUMN review_reason;
            """)
        finally:
            con.close()
        self.assertEqual(self.call("status")["pending"], 4)
        with self.workspace.use() as db:
            self.assertEqual(history.count(db, "inbox"), 4)
            self.assertEqual(history.count(db, "kept"), 1)
        self.assertEqual(len(self.call("next", limit=6)["items"]), 4)
