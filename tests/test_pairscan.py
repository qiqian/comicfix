"""临时书与程序绘制的图形。覆盖扫描、补查、整书定向、侧画和确认边界。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image, ImageDraw

from comicfix import history, jobs, pairscan, pairmodel
from comicfix.engine import Engine, PreviewStopped
from comicfix.ledger import Ledger, key, stamp
from comicfix.pages import Report
from comicfix.vision import Decision, digest


NORMAL = Decision(0, 0, .99)


def hint(reverse=True, score=.94):
    return dict(score=score, angles=[0, 0], vertical=False, reverse=reverse, reason="跨页")


class BookScanTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "日漫").mkdir()
        self.path = self.root / "日漫" / "book.cbz"
        self.db = Ledger(self.root / "record.sqlite3")
        self.db.precheck_enabled = True
        self.addCleanup(self.db.close)
        self.engine = Engine(self.db, self.root, None, lambda im: NORMAL)

    def book(self, direction="rtl", names=("1", "2", "10"), *, epub=False):
        if epub:
            self.path = self.path.with_suffix(".epub")
        with ZipFile(self.path, "w") as z:
            if epub:
                z.writestr("mimetype", "application/epub+zip")
                files = ''.join(f'<item id="a{n}" href="{n}.png" media-type="image/png"/>' for n in names)
                refs = ''.join(f'<itemref idref="a{n}"/>' for n in names)
                z.writestr("content.opf", f'<package><manifest>{files}</manifest>'
                           f'<spine page-progression-direction="{direction}">{refs}</spine></package>')
            elif direction:
                tag = ("<Manga>YesAndRightToLeft</Manga>" if direction == "rtl" else
                       "<ReadingDirection>LeftToRight</ReadingDirection>")
                z.writestr("ComicInfo.xml", f"<ComicInfo>{tag}</ComicInfo>")
            for n in reversed(dict.fromkeys(names)):
                with Image.new("RGB", (200+int(n), 300), "white") as page:
                    ImageDraw.Draw(page).rectangle((10, 10, 110, 100), fill="black")
                    buf = BytesIO()
                    page.save(buf, "PNG")
                    z.writestr(n+".png", buf.getvalue())

    def scan(self):
        return self.engine.process(self.path, apply=True)

    def legacy_pair(self, version="pairs-1", model=None):
        self.book()
        with patch.object(pairmodel, "match", side_effect=[None, hint(score=.714)]):
            self.scan()
        with self.db.conn:
            self.db.conn.execute("UPDATE pair_scans SET version=?", (version,))
            self.db.conn.execute("UPDATE questions SET model=? WHERE pair_info IS NOT NULL", (model or version,))
        old, = history.records(self.db, "inbox")
        self.assertEqual(old["pair"]["names"], ["10.png", "2.png"])
        return old["id"]

    def test_old_unreviewed_pair_can_lose_to_stronger_neighbor_on_rescan(self):
        old_id = self.legacy_pair("pairs-2", model="pairs-1")
        before = digest(self.path)
        with patch.object(pairmodel, "match", side_effect=[hint(score=.814), hint(score=.714)]):
            self.assertEqual(self.scan().action, "matched")
        best, = history.records(self.db, "inbox")
        self.assertEqual(best["pair"]["names"], ["2.png", "1.png"])
        self.assertNotEqual(best["id"], old_id)
        self.assertEqual(self.scan().action, "skipped")
        # 换边不等于否决。若新建议被否决，旧建议仍能递补。
        history.dismiss_pair(self.db, best["id"])
        alternative, = history.records(self.db, "inbox")
        self.assertEqual(alternative["pair"]["names"], ["10.png", "2.png"])
        self.assertEqual(digest(self.path), before)

    def recheck(self, *hits):
        """按页宽认页。hits 是补查能接上的（先读页，后读页）。"""
        def check(first, second, rtl):
            names = tuple(str(p.shape[0] - 200) for p in (first, second))
            return hint(score=.30) if names in hits else None
        return patch.object(pairmodel, "recheck", side_effect=check)

    def test_recheck_only_adds_and_ranks_last(self):
        self.book()
        # 1、2 页已有建议，补出的 2、10 页共用第 2 页，只能作备选。
        with patch.object(pairmodel, "match", side_effect=[hint(score=.66), None]), self.recheck(("2", "10")) as check:
            self.scan()
        self.assertNotIn(("1", "2"), [tuple(str(p.shape[0]-200) for p in c.args[:2]) for c in check.call_args_list])
        best, = history.records(self.db, "inbox")
        self.assertEqual(best["pair"]["names"], ["2.png", "1.png"])
        history.dismiss_pair(self.db, best["id"])
        extra, = history.records(self.db, "inbox")
        self.assertEqual(extra["pair"]["names"], ["10.png", "2.png"])

    def pairs(self):
        return [r["pair"]["names"] for r in history.records(self.db, "inbox") if r["pair"]]

    def test_dismissing_unrelated_pair_preserves_tied_rechecks_and_ids(self):
        self.book(names=tuple("123456789"))
        hits = [(str(i), str(i + 1)) for i in range(1, 6)]
        with patch.object(pairmodel, "match", side_effect=[None] * 7 + [hint()]), self.recheck(*hits):
            self.scan()

        def listed():
            return {tuple(r["pair"]["names"]): r["id"] for r in history.records(self.db, "inbox")}

        expected = listed()
        last = expected.pop(("9.png", "8.png"))
        self.assertEqual(set(expected), {("2.png", "1.png"), ("4.png", "3.png"), ("6.png", "5.png")})
        history.dismiss_pair(self.db, last)
        self.assertEqual(listed(), expected)
        # 同分备选仍在。只有在两侧都腾出来之后才能递补。
        history.dismiss_pair(self.db, expected.pop(("2.png", "1.png")))
        self.assertEqual(listed(), expected)
        history.dismiss_pair(self.db, expected.pop(("4.png", "3.png")))
        self.assertEqual(set(listed()), {("3.png", "2.png"), ("6.png", "5.png")})
        self.assertEqual(listed()[("6.png", "5.png")], expected[("6.png", "5.png")])

    def test_rescan_does_not_replace_a_listed_recheck_with_an_earlier_tie(self):
        self.book()
        with patch.object(pairmodel, "match", return_value=None), self.recheck(("2", "10")):
            self.scan()
        original, = history.records(self.db, "inbox")
        self.assertEqual(original["pair"]["names"], ["10.png", "2.png"])
        with self.db.conn:
            self.db.conn.execute("UPDATE pair_scans SET version=''")
        with patch.object(pairmodel, "match", return_value=None), self.recheck(("1", "2"), ("2", "10")):
            self.scan()
        kept, = history.records(self.db, "inbox")
        self.assertEqual((kept["id"], kept["pair"]), (original["id"], original["pair"]))

    def test_listed_recheck_gives_way_after_dismissal_and_rescan(self):
        # 3、4 页的补漏项先占了位置。否决 1、2 页后，更可靠的 2、3 页仍要立即递补。
        self.book(names=tuple("1234"))
        with patch.object(pairmodel, "match", side_effect=[hint(), hint(score=.83), None]), self.recheck(("3", "4")):
            self.scan()
        self.assertCountEqual(self.pairs(), [["2.png", "1.png"], ["4.png", "3.png"]])
        first = next(r for r in history.records(self.db, "inbox") if r["pair"]["names"][1] == "1.png")
        history.dismiss_pair(self.db, first["id"])
        self.assertEqual(self.pairs(), [["3.png", "2.png"]])
        # 补漏项没有丢，仍是备选。
        second, = history.records(self.db, "inbox")
        history.dismiss_pair(self.db, second["id"])
        self.assertEqual(self.pairs(), [["4.png", "3.png"]])

    def test_rescan_prefers_new_match_over_listed_recheck(self):
        self.book()
        for manual, expected in ((False, ["10.png", "2.png"]), (True, ["2.png", "1.png"])):
            with self.subTest(manual=manual):
                with self.db.conn:
                    for table in ("questions", "pair_scans", "pair_alternatives"):
                        self.db.conn.execute(f"DELETE FROM {table}")
                with patch.object(pairmodel, "match", return_value=None), self.recheck(("1", "2")):
                    self.scan()
                self.assertEqual(self.pairs(), [["2.png", "1.png"]])
                with self.db.conn:
                    self.db.conn.execute("UPDATE pair_scans SET version=''")
                    if manual:
                        self.db.conn.execute("UPDATE questions SET precheck='manual'")
                with patch.object(pairmodel, "match", side_effect=[None, hint(score=.7)]), self.recheck(("1", "2")):
                    self.scan()
                self.assertEqual(self.pairs(), [expected])

    def test_recheck_hit_does_not_put_old_pair_up_for_replacement(self):
        for version in pairscan.PREVIOUS_VERSIONS:
            with self.subTest(version=version):
                with self.db.conn:
                    for table in ("questions", "pair_scans", "pair_alternatives"):
                        self.db.conn.execute(f"DELETE FROM {table}")
                old_id = self.legacy_pair(version)
                # 旧组合 2、10 页这次只剩放大复核命中，1、2 页即使分数更高也不能换掉它。
                with patch.object(pairmodel, "match", side_effect=[hint(score=.9), None]), self.recheck(("2", "10")):
                    self.scan()
                kept, = history.records(self.db, "inbox")
                self.assertEqual((kept["id"], kept["pair"]["names"]), (old_id, ["10.png", "2.png"]))
                self.assertEqual(kept["pair"]["score"], .714)

    def test_recheck_uses_book_direction(self):
        for direction, rtl in (("rtl", True), ("ltr", False)):
            self.book(direction)
            with self.subTest(direction=direction), patch.object(pairmodel, "match", return_value=None), \
                    self.recheck() as check:
                pairscan.scan(self.db, self.path, self.path, "test", None, {}, lambda m: None, lambda: None)
                self.assertEqual({c.args[2] for c in check.call_args_list}, {rtl})

    def test_recheck_ignores_edges_shared_by_the_whole_book(self):
        names = tuple(map(str, range(1, 9)))
        self.book(names=names)
        everywhere = {(a, b) for a in names for b in names}
        for hits, found in ((everywhere, 0), ({("3", "4")}, 1), ({("3", "4"), ("3", "6")}, 0),
                            ({("3", "4"), ("1", "4")}, 0), ({("3", "4"), ("4", "5")}, 1)):
            with self.subTest(hits=len(hits)), patch.object(pairmodel, "match", return_value=None), \
                    self.recheck(*hits):
                result = pairscan.scan(self.db, self.path, self.path, "test", None, {}, lambda m: None, lambda: None)
                self.assertEqual(len([m for m in result.matches if m["first"] == "3.png"]), found)

    def test_recheck_leaves_pages_with_turn_hints_alone(self):
        self.book()
        for name, left in (("1.png", ["2.png"]), ("2.png", []), ("10.png", ["1.png"])):
            turned = Report(3, 3, review={name: dict(angle=90, guess=90, score=.95)})
            with self.subTest(name=name), patch.object(pairscan, "advice", return_value=(90, 90)), \
                    patch.object(pairmodel, "match", return_value=None), self.recheck(("1", "2"), ("2", "10")):
                result = pairscan.scan(self.db, self.path, self.path, "test", turned, {},
                                       lambda m: None, lambda: None)
                self.assertEqual([m["first"] for m in result.matches], left)

    def test_old_pair_keeps_id_for_small_score_difference(self):
        old_id = self.legacy_pair("pairs-2")
        with patch.object(pairmodel, "match", side_effect=[hint(score=.73), hint(score=.714)]):
            self.assertEqual(self.scan().action, "matched")
        kept, = history.records(self.db, "inbox")
        self.assertEqual(kept["id"], old_id)
        self.assertEqual(self.scan().action, "skipped")

    def test_explicit_upgrade_does_not_displace_manual_pair(self):
        old_id = self.legacy_pair()
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET precheck='manual' WHERE id=?", (-old_id,))
        with patch.object(pairmodel, "match", side_effect=[hint(), hint(score=.714)]):
            result = self.engine.process(self.path, apply=True, explicit=True)
        self.assertEqual(result.pairs.published, 0)
        kept, = history.records(self.db, "inbox")
        self.assertEqual((kept["id"], kept["review_stage"]), (old_id, "manual"))
        history.dismiss_pair(self.db, old_id)
        new, = history.records(self.db, "inbox")
        self.assertEqual(new["pair"]["names"], ["2.png", "1.png"])

    def test_explicit_upgrade_preserves_single_page_claim_without_any_old_pair(self):
        self.book(names=("1", "2"))
        sha = digest(self.path)
        self.db.finish(self.path, stamp(self.path), sha, "checked", Report(pages=2, review={"1.png": {}}),
                       pairs=pairscan.Result(sha, True, "default", []))
        with self.db.conn:
            self.db.conn.execute("UPDATE pair_scans SET version='pairs-2'")
            self.db.conn.execute("UPDATE questions SET review_token='test',review_until=unixepoch()+300")
        with patch.object(pairmodel, "match", return_value=hint()):
            result = self.engine.process(self.path, apply=True, explicit=True)
        self.assertEqual(result.pairs.published, 0)
        row, = self.db.conn.execute("SELECT name,review_token FROM questions")
        self.assertEqual(tuple(row), ("1.png", "test"))

    def test_old_pair_claimed_during_scan_cannot_be_displaced(self):
        old_id = -self.legacy_pair()  # 待办使用负数 ID，直接查 questions 时还原数据库主键。
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET precheck='manual' WHERE id=?", (old_id,))
        self.assertEqual(self.scan().action, "skipped")
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET precheck='waiting' WHERE id=?", (old_id,))

        def claim(*args, **kwargs):
            with self.db.conn:
                self.db.conn.execute("""UPDATE questions SET review_token='test',review_until=unixepoch()+300
                    WHERE id=?""", (old_id,))
            return hint(score=.96 if args[0].shape[0] == 201 else .714)

        with patch.object(pairmodel, "match", side_effect=claim):
            self.assertEqual(self.scan().action, "matched")
        row, = self.db.conn.execute("SELECT id,review_token FROM questions WHERE pair_info IS NOT NULL")
        self.assertEqual(tuple(row), (old_id, "test"))

    def test_spine_first_both_normal_and_manual_override_persists(self):
        self.book("ltr", ("10", "1", "2"), epub=True)
        before = digest(self.path)
        seen = []

        def check(x, y, turns, *, rtl):
            seen.append((x.shape[0], y.shape[0], rtl))
            return hint(rtl) if x.shape[0] == 210 else None

        with patch.object(pairmodel, "match", side_effect=check):
            res = self.scan()
            self.assertEqual(seen, [(210, 201, False), (201, 202, False)])
            self.assertEqual((res.pairs.published, res.pairs.checked), (1, 2))
            row, = history.records(self.db, "inbox", search="1.png")
            self.assertEqual(row["pair"]["names"], ["10.png", "1.png"])
            self.assertEqual(row["reading_rtl"], 0)
            self.assertEqual(self.scan().action, "skipped")
            history.set_reading_direction(self.db, key(self.path), True)
            self.assertEqual(self.scan().action, "matched")
            self.assertEqual(seen[2:], [(210, 201, True), (201, 202, True)])
            fresh, = history.records(self.db, "inbox")
            self.assertEqual(fresh["pair"]["names"], ["1.png", "10.png"])
            self.assertEqual(fresh["reading_rtl"], 1)
            self.assertEqual(self.scan().action, "skipped")
            self.assertEqual(digest(self.path), before)

    def test_cbz_no_metadata_sample_once_fixed_across_order(self):
        self.book(None, tuple(str(i) for i in range(1, 42)))
        calls = []

        def vote(x, y, turns, *, rtl):
            calls.append(rtl)
            return hint(False) if rtl is None else None

        with patch.object(pairmodel, "match", side_effect=vote):
            result = self.scan().pairs
        self.assertEqual(calls, [None]*32 + [False]*40)
        self.assertFalse(result.rtl)
        self.assertEqual(result.source, "整书抽样")
        self.assertEqual(pairscan._direction(None, None, [], [], vote), (True, "默认"))
        self.assertEqual(pairscan._direction(None, None, [False], [], vote), (False, "本书拼接记录"))

    def test_weak_single_removed_after_pair_pass_only(self):
        self.book()
        plain = Decision(0, 90, .41, True, regular=True, document=(.38, .22, .14, .26))
        strong = Decision(270, 270, .98)
        self.engine.detector = lambda im: strong if im.width == 201 else plain
        with patch.object(pairmodel, "match", return_value=None):
            result = self.scan()
        self.assertEqual(result.pairs.quiet, 2)
        item, = history.records(self.db, "inbox")
        self.assertEqual((item["name"], item["suggestion"]), ("1.png", 270))
        self.assertFalse(result.report.turned)

    def test_uncertain_spine_never_falls_back_or_filters(self):
        self.book("ltr", ("1", "10", "1"), epub=True)
        self.engine.detector = lambda im: Decision(0, 0, .5, True, regular=True, document=(.4, .2, .2, .2))
        with patch.object(pairmodel, "match") as check:
            result = self.scan()
        check.assert_not_called()
        self.assertEqual(result.pairs.quiet, 0)
        self.assertEqual(history.count(self.db, "inbox"), 2)
        self.assertFalse(self.db.conn.execute("SELECT max(pair_checked) FROM review_candidates").fetchone()[0])

    def test_supplement_existing_book_preserves_earlier_choice_and_suggestion(self):
        self.book()
        self.db.finish(self.path, stamp(self.path), digest(self.path), "checked",
                       Report(pages=3, review={"1.png": {}, "2.png": {"deferred_angle": 90}}))
        rows = {r["name"]: r["id"] for r in history.records(self.db, "inbox")}
        history.accept(self.db, rows["1.png"])
        self.engine.detector = None
        with patch.object(pairmodel, "match", side_effect=[hint(), hint(score=.85)]):
            result = self.scan()
        self.assertEqual(result.action, "matched")
        self.assertEqual(result.pairs.published, 1)
        item, = history.records(self.db, "inbox")
        self.assertEqual(history.count(self.db, "kept"), 1)
        with self.assertRaises(ValueError):
            history.accept(self.db, item["id"])
        with self.assertRaises(ValueError):
            jobs.enqueue(self.db, item["id"], 90)
        self.assertEqual(self.db.details(self.path, stamp(self.path), visible=True)["review"], 1)
        history.dismiss_pair(self.db, item["id"])
        other, = history.records(self.db, "inbox")
        self.assertEqual(other["name"], "2.png")
        self.assertEqual(other["partner"], "10.png")
        history.dismiss_pair(self.db, other["id"])
        after, = history.records(self.db, "inbox")
        self.assertEqual((after["id"], after["suggestion"]), (rows["2.png"], 90))
        self.assertEqual(self.scan().action, "skipped")

    def test_joint_orientation_compensates_wrong_individual_guess(self):
        self.book(names=("1", "2"))
        self.engine.detector = lambda im: (Decision(0, 90, .74, True, regular=True) if im.width < im.height
                          else Decision(0, 270, .59, True, document=(.15,.52,.20,.13),
                                        lettering={"kind": "snippet", "angle": 270}))
        with patch.object(pairmodel, "match", return_value=hint()):
            self.scan()
        row, = history.records(self.db, "inbox")
        self.assertTrue(row["pair"]["vertical"])
        self.assertEqual(row["pair"]["names"], ["1.png", "2.png"])
        self.assertEqual(row["pair"]["angles"], [270, 270])
        self.assertTrue(row["reading_rtl"])

    def test_only_one_sideways_page_does_not_turn_its_upright_neighbor(self):
        self.book(names=("1", "2"))
        self.engine.detector = lambda im: (NORMAL if im.width == 202 else
            Decision(0, 90, .98, True, lettering={"angle": 90, "kind": "snippet"}))
        with patch.object(pairmodel, "match", return_value=hint()):
            self.scan()
        row, = history.records(self.db, "inbox")
        self.assertIsNone(row["pair"])
        self.assertEqual((row["name"], row["suggestion"]), ("1.png", 90))

    def test_weak_seam_does_not_hide_sideways_second_page_after_joint_detection(self):
        self.book(names=("1", "2"), epub=True)
        # 第一页原向，未到强正立门槛。第二页和临时合图都建议右转。
        self.engine.detector = lambda im: (Decision(0, 0, .82) if im.width == 201 else
                                           Decision(90, 90, .98))
        before = digest(self.path)
        with patch.object(pairmodel, "match", return_value=hint(score=.4625)):
            result = self.scan()
        self.assertEqual(result.pairs.checked, 1)
        self.assertEqual(result.pairs.matches, [])
        row, = history.records(self.db, "inbox")
        self.assertEqual((row["name"], row["suggestion"], row["pair"]), ("2.png", 90, None))
        self.assertEqual(digest(self.path), before)
        self.assertEqual(self.scan().action, "skipped")

    def test_shared_turn_filter_preserves_supported_and_mixed_pairs(self):
        match = dict(hint(score=.4625), vertical=True, angles=[270, 270])
        unsupported = pairscan._unsupported_shared_turn
        left = {"a": 270}
        self.assertTrue(unsupported("a", "b", match, left, {}))
        self.assertFalse(unsupported("a", "b", dict(match, score=.94), left, {}))
        self.assertFalse(unsupported("a", "b", dict(match, angles=[270, 0]), left, {}))
        self.assertFalse(unsupported("a", "b", match, {"a": 270, "b": 270}, {}))
        self.assertFalse(unsupported("a", "b", match, left, {"b": dict(guess=270, score=.75)}))

    def test_search_partner_can_confirm_just_its_single_turn(self):
        self.book(names=("10", "2"), epub=True)
        sha = digest(self.path)
        match = dict(first="10.png", second="2.png", names=["2.png", "10.png"],
                     angles=[90, 90], vertical=True, score=.4625, reason="试拼")
        self.db.finish(self.path, stamp(self.path), sha, "checked",
                       Report(pages=2, review={"2.png": dict(deferred_angle=90)}),
                       pairs=pairscan.Result(sha, True, "default", [match]))
        original, = history.records(self.db, "inbox")
        hit, = history.records(self.db, "inbox", " 2.PNG ")
        self.assertEqual((hit["id"], hit["pair"], hit["guess"]), (original["id"], match, 90))
        self.assertEqual((original["name"], original["guess"]), ("2.png", 90))
        first, = history.records(self.db, "inbox", "10.png")
        self.assertEqual((first["name"], first["guess"]), ("10.png", 0))
        self.assertEqual((hit["name"], hit["partner"], hit["single_turns"]), ("2.png", "10.png", {"2.png": 90}))
        self.assertEqual(history.records(self.db, "inbox", ".png"), [original])
        self.assertEqual(history.preview_row(self.db, hit)["name"], "2.png")
        with self.assertRaises(ValueError):
            history.preview_row(self.db, dict(hit, name="3.png"))
        with self.assertRaises(ValueError):
            jobs.enqueue_pair_turn(self.db, dict(hit, name="3.png"), 90)
        self.assertEqual(history.records(self.db, "inbox"), [original])
        jobs.enqueue_pair_turn(self.db, hit, 90)
        queued, = self.db.conn.execute("SELECT * FROM repair_queue")
        self.assertEqual((queued["name"], queued["angle"], queued["partner"]), ("2.png", 90, None))
        self.assertEqual(tuple(self.db.conn.execute("SELECT first,second FROM pair_rejections").fetchone()),
                         ("10.png", "2.png"))
        self.assertEqual(history.count(self.db, "inbox"), 0)
        self.assertEqual(digest(self.path), sha)

    def test_original_pair_defers_conflicting_flips_until_dismissed(self):
        self.book(names=("1", "2"))
        sha = digest(self.path)
        names = ["1.png", "2.png"]
        pair = dict(first=names[0], second=names[1], names=names[::-1], angles=[0, 0],
                    vertical=False, score=.91, reason="横拼")
        self.db.finish(self.path, stamp(self.path), sha, "checked",
                       Report(pages=2, review={n: dict(deferred_angle=180) for n in names}),
                       pairs=pairscan.Result(sha, True, "default", [pair], order=names))
        for search in ("", *names):
            (row,), count = history.inbox(self.db, search)
            self.assertEqual((count, row["guess"], row["single_turns"]), (1, 0, {}))
            self.assertEqual(row["name"], search or names[0])
            original, preview = history.comparison(history.preview_row(self.db, row))
            self.assertEqual(original.tobytes(), preview.tobytes())
        history.dismiss_pair(self.db, row["id"])
        rows, count = history.inbox(self.db)
        self.assertEqual((count, [r["guess"] for r in rows]), (2, [180, 180]))
        self.assertEqual(digest(self.path), sha)

    def test_two_turns_have_distinct_spine_rows_and_one_pair_action(self):
        self.book(names=("10", "2"), epub=True)
        sha = digest(self.path)
        names = ["10.png", "2.png"]
        pair = dict(first=names[0], second=names[1], names=names[::-1], angles=[90, 90],
                    vertical=True, score=.61, reason="旧版试拼")
        scan = pairscan.Result(sha, True, "default", [pair], order=names)
        self.db.finish(self.path, stamp(self.path), sha, "checked",
                       Report(pages=2, review={n: dict(deferred_angle=90) for n in names}), pairs=scan)
        rows, total = history.inbox(self.db)
        self.assertEqual((total, scan.combined, history.count(self.db, "inbox")), (2, 1, 2))
        self.assertEqual([r["name"] for r in rows], names)
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        self.assertEqual(rows[0]["source_id"], rows[1]["source_id"])
        self.assertEqual(self.db.details(self.path, stamp(self.path), visible=True)["review"], 2)
        for i, row in enumerate(rows):
            self.assertEqual(history.inbox(self.db, names[i]), ([row], 1))
            self.assertEqual(history.count(self.db, "inbox", names[i]), 1)
            self.assertEqual(history.inbox(self.db, limit=1, offset=i), ([row], 2))
            original, turned = history.comparison(history.preview_row(self.db, row))
            self.assertEqual(turned.tobytes(), original.transpose(Image.Transpose.ROTATE_270).tobytes())
        jobs.enqueue_pair_turn(self.db, rows[1], 90)
        left, = history.records(self.db, "inbox")
        self.assertEqual((left["name"], left["guess"], left["pair"]), (names[0], 90, None))
        self.assertEqual(tuple(self.db.conn.execute("SELECT name,angle FROM repair_queue").fetchone()),
                         (names[1], 90))
        self.assertEqual(digest(self.path), sha)

    def test_two_reduced_sideways_spreads_need_strong_vertical_seam(self):
        self.book(names=("1", "2"), epub=True)
        self.engine.detector = lambda im: Decision(90, 90, .99)
        vertical = dict(hint(score=.62), vertical=True, angles=[90, 90])
        with patch.object(pairmodel, "match", return_value=vertical), \
                patch.object(pairscan, "typical_size", return_value=(200, 270)):
            result = self.scan()
        self.assertEqual(result.pairs.matches, [])
        self.assertEqual([r["guess"] for r in history.records(self.db, "inbox")], [90, 90])
        self.assertFalse(pairscan._spread_size((135, 200), 90, (200, 270)))
        self.assertFalse(pairscan._spread_size((201, 300), 90, None))
        history.set_reading_direction(self.db, key(self.path), False)
        with patch.object(pairmodel, "match", return_value=dict(vertical, score=.96)), \
                patch.object(pairscan, "typical_size", return_value=(200, 270)):
            self.assertEqual(len(self.scan().pairs.matches), 1)

    def test_pair_turn_preserves_partner_and_rolls_back_if_queue_fails(self):
        self.book(names=("1", "2"))
        sha = digest(self.path)
        match = dict(first="1.png", second="2.png", names=["2.png", "1.png"],
                     angles=[90, 90], vertical=True, score=.9, reason="检测纵拼")
        self.db.finish(self.path, stamp(self.path), sha, "checked",
                       Report(pages=2, review={"2.png": dict(deferred_angle=180)}),
                       pairs=pairscan.Result(sha, True, "default", [match]))
        row, = history.records(self.db, "inbox", "1.png")
        for angle in (0, 45, 360):
            with self.assertRaises(ValueError):
                jobs.enqueue_pair_turn(self.db, row, angle)
        with self.assertRaises(ValueError):
            jobs.enqueue_pair_turn(self.db, dict(row, current_sha="old"), 90)
        with patch.object(jobs, "_queue_rotation", side_effect=ValueError("占用")):
            with self.assertRaises(ValueError):
                jobs.enqueue_pair_turn(self.db, row, 90)
        self.assertEqual(history.records(self.db, "inbox", "1.png"), [row])
        self.assertEqual(self.db.conn.execute("SELECT COUNT(*) FROM pair_rejections").fetchone()[0], 0)
        jobs.enqueue_pair_turn(self.db, row, 90)
        partner, = history.records(self.db, "inbox")
        self.assertEqual((partner["name"], partner["suggestion"]), ("2.png", 180))
        queued, = self.db.conn.execute("SELECT * FROM repair_queue")
        self.assertEqual((queued["name"], queued["angle"], queued["accept_after"], queued["partner"]),
                         ("1.png", 90, 1, None))
        self.assertEqual(digest(self.path), sha)
        self.assertEqual(jobs.deferred_count(self.db), 1)
        with self.assertRaises(ValueError):
            jobs.enqueue_pair_turn(self.db, row, 90)
        history.repair_batch(self.engine, self.root, [dict(queued)])
        self.assertEqual(history.count(self.db, "joined"), 0)
        self.assertEqual(history.records(self.db, "accepted")[0]["total"], 90)
        with ZipFile(self.path) as book:
            self.assertEqual(Image.open(BytesIO(book.read("1.png"))).size, (300, 201))
            self.assertEqual(Image.open(BytesIO(book.read("2.png"))).size, (202, 300))

    def test_stop_during_pairs_keeps_previous_book_unmarked(self):
        self.book()
        stop = Event()
        before = digest(self.path)
        with patch.object(pairmodel, "match", side_effect=lambda *a, **k: stop.set()):
            with self.assertRaises(PreviewStopped):
                self.engine.process(self.path, apply=True, stop=stop)
        self.assertFalse(self.db.current(self.path, stamp(self.path)))
        self.assertTrue(pairscan.needed(self.db, self.path, before))
        self.assertEqual(digest(self.path), before)
        with patch.object(pairmodel, "match", return_value=None):
            self.assertEqual(self.scan().pairs.checked, 2)
        self.assertFalse(pairscan.needed(self.db, self.path, before))


    def test_same_content_new_path_reuses_evidence_without_copying_decisions(self):
        self.book()
        self.db.finish(self.path, stamp(self.path), digest(self.path), "checked",
                       Report(pages=3, review={"2.png": {"deferred_angle": 90}}))
        history.set_reading_direction(self.db, key(self.path), False)
        new = self.path.with_name("copy.cbz")
        new.write_bytes(self.path.read_bytes())
        with patch.object(pairmodel, "match", side_effect=[hint(score=.56), None]) as model:
            self.engine.process(new, apply=True)
        self.assertEqual(model.call_args_list[0].args[2], (0, 90))
        row, = history.records(self.db, "inbox", search="copy.cbz")
        self.assertTrue(row["pair"])
        self.assertTrue(row["reading_rtl"])

    def test_direction_change_reopens_rejected_seam_and_rotation_invalidates_scan(self):
        self.book(names=("1", "2"))
        self.engine.detector = lambda im: Decision(90, 90, .99)
        with patch.object(pairmodel, "match", side_effect=[hint(), hint(False)]):
            self.scan()
            first, = history.records(self.db, "inbox", "2.png")
            history.dismiss_pair(self.db, first["id"])
            self.assertEqual(self.scan().action, "skipped")
            history.set_reading_direction(self.db, key(self.path), False)
            self.scan()
        second, = history.records(self.db, "inbox", "1.png")
        self.assertEqual(second["pair"]["names"], ["1.png", "2.png"])
        history.dismiss_pair(self.db, second["id"])
        row = history.records(self.db, "inbox")[0]
        history.repair(self.engine, self.root, row["id"], 90)
        self.assertTrue(pairscan.needed(self.db, self.path, digest(self.path)))
        self.assertFalse(self.db.conn.execute("SELECT 1 FROM pair_rejections").fetchone())

    def test_moderate_score_requires_other_evidence(self):
        self.book()
        with patch.object(pairmodel, "match", side_effect=[hint(score=.58), hint(score=.88)]):
            result = self.scan()
        self.assertEqual(result.pairs.checked, 2)
        row, = history.records(self.db, "inbox")
        self.assertEqual((row["name"], row["partner"]), ("2.png", "10.png"))
