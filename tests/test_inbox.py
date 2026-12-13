"""统一待办列表的排序、分页、跟随选择和逐页操作。只使用临时书库。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

from comicfix.engine import Engine
from comicfix.history import accept, comparison, count, position, records, repair
from comicfix.ledger import Ledger
from comicfix.vision import Decision


class InboxTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = Ledger(self.root / "state" / "records.sqlite3")
        self.addCleanup(self.db.close)
        self.folder = self.root / "日漫" / "测试合集"
        self.folder.mkdir(parents=True)
        choices = (Decision(90, 90, .99), Decision(0, 180, .52, True),
                   Decision(270, 270, .98), Decision(0, 0, .56, True))
        self.engine = Engine(self.db, self.root, self.root / "backup", lambda im: choices[im.width % 4])
        self.add_book("第1卷", 12)
        self.add_book("第2卷", 16)

    def add_book(self, title, width):
        path = self.folder / (title + ".cbz")
        with ZipFile(path, "w") as book:
            for i, name in enumerate(("Pair/1.png", "Pair/2.png", "附录/3.png", "附录/4.png")):
                image = Image.new("RGB", (width + i, 40), "white")
                image.putpixel((0, 0), (1, 2, 3))
                buf = BytesIO()
                image.save(buf, format="PNG")
                book.writestr(name, buf.getvalue())
        self.assertEqual(self.engine.process(path, apply=True).action, "corrected")

    def test_mixed_rows_search_and_pagination(self):
        with self.db.conn:
            self.db.conn.execute("""
                UPDATE questions SET priority=id%2,
                  suggestion=CASE id WHEN 4 THEN 270 WHEN 3 THEN 90 ELSE 0 END""")
        rows = records(self.db, "inbox")
        self.assertEqual([r["id"] for r in rows], [4, 3, 2, 1, -4, -3, -2, -1])
        self.assertEqual([(r["priority"], r["guess"]) for r in rows[4:]],
                         [(0, 270), (1, 90), (0, 0), (1, 0)])
        self.assertEqual(len(records(self.db, "all")), 4)
        self.assertEqual(count(self.db), 4)
        for search in ("", "第1卷", "  pAiR  ", "附录", "找不到"):
            questions = records(self.db, "review", search)
            self.assertTrue(all(r["raw_guess"] == r["guess"] for r in questions))
            expected = records(self.db, "pending", search)
            expected.extend(dict(r, guess=r["suggestion"]) for r in questions)
            for mode in ("inbox", "focus"):
                with self.subTest(search=search, mode=mode):
                    self.assertEqual(count(self.db, mode, search), len(expected))
                    for offset in range(len(expected) + 2):
                        for limit in (0, 1, 3):
                            self.assertEqual(records(self.db, mode, search, limit, offset),
                                             expected[offset:offset + limit])
                    for i, row in enumerate(expected):
                        self.assertEqual(position(self.db, row["id"], mode, search), i)

    def test_anchors_survive_inserts_and_removed_rows(self):
        edit, question = records(self.db, "inbox", "Pair", limit=2, offset=1)
        self.assertGreater(edit["id"], 0)
        self.assertLess(question["id"], 0)
        self.add_book("第3卷", 20)
        for row, expected in ((edit, 2), (question, 4)):
            offset = position(self.db, row["id"], "inbox", "Pair")
            self.assertEqual(offset, expected)
            self.assertEqual(records(self.db, "inbox", "Pair", 1, offset), [row])
        for row, expected in ((edit, 2), (question, 3)):
            accept(self.db, row["id"])
            self.assertEqual(position(self.db, row["id"], "inbox", "Pair"), expected)
        self.assertEqual(position(self.db, None, "inbox"), 0)
        self.assertEqual(position(self.db, 2000, "inbox"), 0)
        self.assertEqual(position(self.db, -2000, "inbox"), count(self.db, "pending"))
        self.assertEqual(position(self.db, -1, "inbox", "不存在"), 0)

    def test_accept_undo_and_empty(self):
        all_rows = records(self.db, "inbox")
        for row in all_rows:
            accept(self.db, row["id"])
        self.assertEqual(count(self.db, "inbox"), 0)
        self.assertEqual(records(self.db, "inbox"), [])
        self.assertEqual(count(self.db, "accepted"), 4)
        self.assertEqual(count(self.db, "kept"), 4)
        for row in reversed(all_rows):
            accept(self.db, row["id"], False)
        self.assertEqual(records(self.db, "inbox"), all_rows)

    def test_repair_moves_question_ahead_of_old_edits(self):
        edit, question = records(self.db, "inbox", "第1卷", 2, 1)
        before, suggested = comparison(question)
        self.assertEqual(before.size, suggested.size)
        new_id = repair(self.engine, self.root, question["id"], 90)
        rows = records(self.db, "inbox")
        self.assertEqual(len(rows), 8)
        self.assertEqual((rows[0]["id"], rows[0]["name"], rows[0]["action"]),
                         (new_id, question["name"], "manual"))
        self.assertEqual(count(self.db, "pending"), 5)
        self.assertEqual(count(self.db, "review"), 3)
        self.assertNotIn(question["id"], [r["id"] for r in rows])
        with self.assertRaises(ValueError):
            accept(self.db, question["id"])
        restored_id = repair(self.engine, self.root, edit["id"], 0)
        self.assertEqual(position(self.db, restored_id, "inbox"), 0)
        self.assertEqual(records(self.db, "inbox", limit=1)[0]["total"], 0)
        self.assertNotIn(edit["id"], [r["id"] for r in records(self.db, "inbox")])
        accept(self.db, new_id)
        self.assertEqual(count(self.db, "inbox"), 7)


if __name__ == "__main__":
    unittest.main()
