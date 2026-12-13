"""只在临时库验证桌面待办的顺序、搜索及跟随定位。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from comicfix import history, inbox_order
from comicfix.ledger import Ledger, key
from comicfix.pages import Report


class OrderedInboxTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = Ledger(self.root / "test.sqlite3")
        self.addCleanup(self.db.close)

    def add_book(self, name, order, *, edits=(), indexed=True):
        path = self.root / name
        report = Report(pages=len(order), turned={n: {"angle": 90} for n in edits},
                        review={n: {} for n in reversed(order) if n not in edits})
        self.db.finish(path, "stamp", name, "corrected", report, original="before", backup="")
        if indexed:
            with self.db.conn:
                inbox_order.publish(self.db.conn, key(path), order)
        return key(path)

    def test_scan_order_mixed_signed_ids_and_filtered_pagination(self):
        order = ["z/9.png", "z/1.png", "a/7.png", "a/2.png"]
        first = self.add_book("乙9.epub", order, edits=[order[2], order[0]])
        second = self.add_book("甲1.cbz", ["3.png", "4.png"])
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET suggestion=270,guess=180 WHERE name='z/1.png'")
        rows, total = history.inbox(self.db)
        self.assertEqual(total, 6)
        self.assertEqual([r["path_key"] for r in rows], [first] * 4 + [second] * 2)
        self.assertEqual([r["name"] for r in rows], order + ["3.png", "4.png"])
        self.assertEqual([r["id"] > 0 for r in rows], [True, False, True, False, False, False])
        self.assertEqual((rows[1]["raw_guess"], rows[1]["guess"]), (180, 270))
        self.assertEqual([r["name"] for r in history.records(self.db, "all")], [order[0], order[2]])
        for term, hits in [("", rows), ("乙9", rows[:4]), (" Z/ ", rows[:2]), ("无匹配", [])]:
            for offset in range(0, len(hits) + 2):
                for limit in (0, 1, 3):
                    self.assertEqual(history.inbox(self.db, term, limit, offset=offset),
                                     (hits[offset:offset + limit], len(hits)))

    def test_search_partner_keeps_pair_position_and_unlocking_returns_to_anchor(self):
        names = ["8.png", "7.png", "4.png", "2.png"]
        pk = self.add_book("分镜.epub", names)
        with self.db.conn:
            self.db._questions(pk, {"pair": {}}, "stub", "2026-01-01T01:01:01+00:00")
            self.db.conn.execute("""UPDATE questions SET pair_info='{"vertical":false}',
                pair_anchor='7.png',partner='4.png' WHERE name='pair'""")
        before, total = history.inbox(self.db)
        self.assertEqual(total, 3)
        pair = before[1]
        (hit,), found = history.inbox(self.db, " 4.PNG ")
        self.assertEqual(found, 1)
        self.assertEqual((hit["name"], hit["partner"]), ("4.png", "7.png"))
        self.assertEqual(hit["inbox_key"], pair["inbox_key"])
        self.assertEqual(hit["inbox_key"][2], 2)
        with self.db.conn:
            self.db.conn.execute("DELETE FROM questions WHERE name='pair'")
        rows, total = history.inbox(self.db, limit=1, focus=pair["id"], anchor=pair["inbox_key"])
        self.assertEqual((total, len(rows)), (4, 2))
        pos = history.inbox_index(rows, pair["id"], pair["inbox_key"])
        self.assertEqual(rows[pos]["name"], "7.png")
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET confirmed_at='done' WHERE name='7.png'")
        rows, _ = history.inbox(self.db, limit=1, anchor=pair["inbox_key"])
        self.assertEqual(rows[history.inbox_index(rows, None, pair["inbox_key"])]["name"], "4.png")
        self.assertEqual(history.inbox_index(rows, None, None), 0)
        self.assertEqual(history.inbox_index([], None, pair["inbox_key"]), 0)

    def test_position_crosses_chunk_without_losing_focus(self):
        names = [f"img-{n}.jpg" for n in range(1100, 0, -1)]
        self.add_book("长卷.epub", names)
        (row,), total = history.inbox(self.db, limit=1, offset=1024)
        self.assertEqual((total, row["name"]), (1100, names[1024]))
        rows, _ = history.inbox(self.db, limit=1024, focus=row["id"])
        self.assertEqual((len(rows), rows[-1]), (1025, row))
        self.assertEqual(history.inbox_index(rows, row["id"], rows[0]["inbox_key"]), 1024)
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET confirmed_at='done' WHERE name=?", (row["name"],))
        rows, _ = history.inbox(self.db, limit=1024, focus=row["id"], anchor=row["inbox_key"])
        self.assertEqual(rows[-1]["name"], names[1025])

    def test_missing_index_distinct_from_ambiguous_or_single_image(self):
        pk = self.add_book("未知.epub", ["B.png", "A.png"], indexed=False)
        self.add_book("单图.png", ["1"], indexed=False)
        rows, _ = history.inbox(self.db)
        self.assertEqual([r["order_missing"] for r in rows], [True, True, False])
        with self.db.conn:
            inbox_order.publish(self.db.conn, pk, ["A.png", "B.png", "A.png"])
        rows, _ = history.inbox(self.db)
        self.assertEqual([r["name"] for r in rows], ["B.png", "A.png", "1"])
        self.assertFalse(any(r["order_missing"] for r in rows))
        self.assertEqual(rows[1]["inbox_key"][2], history.UNKNOWN_PAGE)

    def test_finishing_last_candidate_wraps_to_earliest_remaining_book(self):
        self.add_book("先.cbz", ["1.png", "2.png"])
        self.add_book("后.cbz", ["3.png"])
        before, _ = history.inbox(self.db)
        last = before[-1]
        with self.db.conn:
            self.db.conn.execute("UPDATE questions SET confirmed_at='done' WHERE name='3.png'")
        rows, total = history.inbox(self.db, limit=1, focus=last["id"], anchor=last["inbox_key"])
        self.assertEqual((total, rows), (2, before[:1]))
        self.assertEqual(history.inbox_index(before[:2], None, last["inbox_key"]), 0)


if __name__ == "__main__":
    unittest.main()
