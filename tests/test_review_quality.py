"""误转、漏转和旧版记录迁移的回归测试。只写临时文件。"""

from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image

from comicfix.history import records, count, position
from comicfix.ledger import Ledger
from comicfix.lettering import TextReader
from comicfix.pages import Report, _combine_hints, typical_size, swapped_size, regular_size
from comicfix.vision import Decision, Detector, advice, mixed_layout, reconcile, verify_direction, verify_axis


class ReviewQualityTests(TestCase):
    def test_weak_visual_guess_stays_optional_and_a_conflict_has_no_direction(self):
        self.assertEqual(advice(dict(guess=90, score=.47)), (False, 0))
        self.assertEqual(advice(dict(guess=90, score=.92)), (True, 0))
        self.assertEqual(advice(dict(guess=90, score=.90, check=.88,
                                     document=[.1, .1, .1, .7])), (True, 90))
        self.assertEqual(advice(dict(guess=270, lettering=dict(kind="conflict"))), (True, 0))
        self.assertEqual(advice(dict(guess=270, lettering=dict(kind="margin", angle=270))), (True, 0))

    def test_reorient_text_and_stop_on_conflict(self):
        start = Decision(0, 0, .53, True)
        short = dict(kind="short", angle=0, lines=1, chars=3, score=.98, glyph=.92)
        for a in (90, 270):
            result = verify_direction(start, {a: short}.get, swapped=True)
            self.assertEqual((result.angle, result.review), (a, False))
        conflict = verify_direction(start, {90: short, 270: short}.get, swapped=True)
        self.assertEqual((conflict.angle, conflict.guess, conflict.review), (0, 0, True))
        original = verify_direction(Decision(180, 180, .93), {180: dict(short, angle=180)}.get)
        self.assertEqual((original.angle, original.review), (0, False))

    def test_two_independent_compact_boxes_and_no_weak_vote(self):
        page = Image.new("RGB", (240, 300))
        boxes = [(10, 10, 30, 50), (100, 10, 130, 50)]
        reader = TextReader.__new__(TextReader)
        first = np.tile([.91, .03, .03, .03], (4, 1))
        reader._glyphs = Mock(return_value=[first, first])
        self.assertIsNone(reader._compact_text(page, boxes[:1]))
        self.assertEqual(reader._compact_text(page, boxes)["angle"], 0)
        reader._glyphs.return_value = [first, np.roll(first, 2, axis=1)]
        self.assertIsNone(reader._compact_text(page, boxes))
        reader._glyphs.return_value = [np.tile([.70, .1, .1, .1], (4, 1))]*2
        self.assertIsNone(reader._compact_text(page, boxes))

    def test_axis_needs_independent_support_and_respects_conflicts(self):
        right = [.90, .03, .03, .04]
        opposite = [.03, .03, .90, .04]
        for swapped, expected in ((True, 270), (False, 180)):
            uncertain = Decision(0, 0, .54, True, swapped=swapped)
            turned = verify_axis(uncertain, opposite, [opposite]*3, opposite)
            self.assertEqual((turned.angle, turned.review), (expected, False))
            for scores in ((right, [opposite]*3, opposite), (opposite, [right]*3, opposite),
                           (opposite, [opposite]*3, right)):
                self.assertEqual(verify_axis(uncertain, *scores).angle, 0)
            blocked = Decision(0, 0, .5, True, lettering={"kind": "conflict"}, swapped=swapped)
            self.assertEqual(verify_axis(blocked, opposite, [opposite]*3, opposite), blocked)

    def test_swapped_single_page_gets_a_second_look_even_after_upright_guess(self):
        detector = Detector.__new__(Detector)
        page = Image.new("RGB", (600, 400))
        page.info["_comic_swapped"] = True
        detector.visual = Mock(return_value=Decision(0, 0, .92))
        detector.document_scores = Mock(return_value=np.full((10, 4), .25))
        detector.reader = Mock(return_value=None)
        result = detector(page)
        self.assertTrue(result.review)
        self.assertEqual(result.angle, 0)
        self.assertEqual(detector.reader.call_count, 3)

    def test_swapped_page_cannot_be_flipped_by_sideways_art_alone(self):
        detector = Detector.__new__(Detector)
        page = Image.new("RGB", (600, 400))
        page.info["_comic_swapped"] = True
        detector.visual = Mock(return_value=Decision(180, 180, .925, check=.923,
                                                    document=(.255, .267, .288, .190)))
        detector.reader = Mock(return_value=None)
        result = detector(page)
        self.assertEqual((result.angle, result.review, advice(vars(result))), (0, True, (True, 0)))
        self.assertEqual(advice(dict(swapped=True, guess=180, score=.99, check=.99,
                                     document=(.04, .03, .90, .03))), (True, 0))
        detector.reader.return_value = dict(kind="heading", angle=180, score=.99)
        self.assertEqual(detector(page).angle, 180)

    def test_wordless_flip_requires_independent_support_even_for_preview(self):
        page = Image.new("RGB", (400, 600), "white")
        detector = Detector.__new__(Detector)
        detector.visual = Mock()
        strong = (.05, .05, .85, .05)
        for score, check, doc in ((.95, .94, (.24, .13, .50, .13)),
                                  (.95, .94, (.30, .03, .64, .03)),
                                  (.74, .94, strong), (.95, .62, strong)):
            detector.visual.return_value = Decision(180, 180, score, check=check, document=doc)
            for reader in (None, Mock(return_value=None)):
                with self.subTest(score=score, check=check, doc=doc, reader=bool(reader)):
                    detector.reader = reader
                    result = detector(page)
                    self.assertEqual((result.angle, result.guess, result.review), (0, 180, True))
                    self.assertEqual(advice(vars(result)), (True, 0))
        detector.visual.return_value = Decision(180, 180, .97, check=.92, document=strong)
        self.assertEqual(detector(page).angle, 180)
        self.assertEqual(advice(vars(detector.visual.return_value)), (True, 180))
        self.assertEqual(advice(dict(deferred_angle=180)), (True, 180))

    def test_wordless_axis_recheck_rejects_weak_flip_without_affecting_sideways(self):
        whole = [.03, .03, .90, .04]
        doc = [.20, .16, .48, .16]
        uncertain = Decision(0, 180, .9, True, regular=True, document=doc, check=.9)
        self.assertEqual(verify_axis(uncertain, whole, [whole]*3, doc), uncertain)
        sideways = Decision(0, 270, .9, True, swapped=True)
        self.assertEqual(verify_axis(sideways, whole, [whole]*3, doc).angle, 270)

    def test_title_printed_sideways_does_not_force_sideways_art(self):
        for angle in (0, 90, 180, 270):
            sideways = angle in (90, 270)
            visual = Decision(0, angle, .68, True)
            label = (angle+270) % 360
            text = Decision(label, label, .68, lettering=dict(angle=label, lines=3, chars=26))
            result = mixed_layout(visual, text, not sideways, sideways)
            self.assertEqual((result.review, result.angle, result.guess), (True, 0, 0))
            self.assertEqual(result.lettering["kind"], "conflict")

    def test_two_characters_inside_a_tilted_panel_do_not_overturn_two_strong_views(self):
        for visual in (Decision(270, 270, .91, check=.92), Decision(0, 0, .91)):
            angle = (visual.guess+90) % 360
            short = Decision(0, angle, .91, lettering=dict(kind="short", angle=angle, chars=2))
            action = mixed_layout(visual, short, False, False)
            self.assertEqual((action.angle, action.review), (visual.angle, False))
            mark = Decision(0, angle, .91, lettering=dict(kind="folio", angle=angle, chars=2))
            self.assertIs(mixed_layout(visual, mark, False, False), mark)

    def test_epub_needs_matching_visual_glyph_and_book_evidence(self):
        for prior, visual, expect in ((3, 90, True), (0, 90, False), (3, 270, False)):
            decision = Decision(0, 90, .89, True, lettering=dict(kind="glyphs", angle=90,
                                lines=2, glyph=.81, visual_guess=visual))
            report = Report(review={"double.jpg": {}})
            _combine_hints(report, {"double.jpg": (decision, (1250, 1600))}, earlier=prior)
            self.assertEqual(report.changes, {"double.jpg": 90} if expect else {})
            self.assertEqual("double.jpg" in report.review, not expect)

    def test_regular_swapped_and_genuine_double_page(self):
        archive = BytesIO()
        with ZipFile(archive, "w") as z:
            for n, size in enumerate([(400, 600)]*9+[(800, 600), (600, 400)]):
                buf = BytesIO()
                Image.new("RGB", size).save(buf, "PNG")
                z.writestr(f"{n}.png", buf.getvalue())
        with ZipFile(archive) as z:
            self.assertIsNone(typical_size(z, z.infolist()[:8]))
            typical = typical_size(z, z.infolist())
        self.assertTrue(regular_size((397, 598), typical))
        self.assertTrue(swapped_size((600, 400), typical))
        self.assertFalse(swapped_size((800, 600), typical))
        self.assertTrue(regular_size((800, 600), typical))
        self.assertTrue(swapped_size((600, 800), typical))
        self.assertFalse(regular_size((600, 800), typical))
        self.assertFalse(swapped_size((600, 600), typical))
        self.assertFalse(swapped_size((600, 400), None))

    def test_sideways_snippet_out_of_step_with_book_and_art_is_discarded(self):
        page = Decision(0, 0, .59, True)
        text = dict(kind="snippet", angle=270, chars=3, score=.96, glyph=.87)
        result = mixed_layout(page, reconcile(page, text), True, False)
        self.assertEqual((result.angle, result.guess, result.lettering), (0, 0, None))
        self.assertTrue(result.review)
        self.assertEqual(advice(dict(guess=270, score=.88, regular=True)), (False, 0))
        self.assertEqual(advice(dict(guess=270, score=.88, swapped=True)), (True, 0))

    def test_punctuation_can_protect_but_a_mark_alone_cannot_turn_a_page(self):
        visual = Decision(0, 180, .74, True)
        exclamation = dict(kind="punctuation", angle=0, score=.85, glyph=.72, chars=1)
        keep = reconcile(visual, exclamation)
        self.assertEqual((keep.angle, keep.guess, keep.review), (0, 0, False))
        mark = dict(kind="marks", angle=180, lines=1, chars=0)
        result = reconcile(visual, mark)
        self.assertEqual((result.angle, result.guess, result.review), (0, 180, True))
        opposite = [.03, .03, .90, .04]
        self.assertEqual(verify_axis(result, opposite, [opposite]*3, opposite).angle, 180)
        self.assertEqual(verify_axis(result, opposite, [opposite]*3, [.90, .03, .03, .04]).angle, 0)
        # 辅助叹号与已足够的多视野证据一致时，不应降级成仅建议。
        full = [.15, .25, .35, .25]
        self.assertEqual(verify_axis(result, full, [opposite]*3, opposite).angle, 180)

    def test_upside_down_text_rechecked_on_borderline_upright_illustration(self):
        detector = Detector.__new__(Detector)
        page = Image.new("RGB", (400, 600))
        page.info["_comic_regular"] = True
        detector.visual = Mock(return_value=Decision(0, 0, .74))
        detector.reader = Mock(return_value=dict(kind="punctuation", angle=180, score=.85, glyph=.72))
        detector.document_scores = Mock(return_value=np.full((10, 4), .25))
        result = detector(page)
        self.assertEqual((result.angle, result.guess, result.review), (0, 180, True))
        self.assertEqual(advice(vars(result)), (True, 180))

    def test_epub_snippet_needs_consistent_book_and_visual(self):
        for support, raw, score, expected in [(3, 90, .89, 90), (0, 90, .89, 0),
                                               (3, 270, .89, 0), (3, 90, .79, 0)]:
            d = Decision(0, 90, score, True, lettering=dict(kind="snippet", angle=90,
                         visual_guess=raw, glyph=.72, score=.93, chars=3))
            report = Report(review={"page": {}})
            _combine_hints(report, {"page": (d, (1260, 1600))}, earlier=support)
            self.assertEqual(report.changes.get("page", 0), expected)

    def test_migrate_preserves_old_guesses_and_user_choices(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"state.sqlite3"
            book = Path(directory)/"卷.cbz"
            with closing(Ledger(path)) as db:
                db.finish(book, "old", "hash", "checked", Report(pages=3, model="prior", review={
                    "a": dict(guess=90, score=.52),
                    "b": dict(guess=90, score=.90, document=[.1, .1, .1, .7], check=.84),
                    "c": dict(guess=180, score=.51)}))
                db.conn.executescript("""
                    UPDATE questions SET confirmed_at='2026-01-01' WHERE name='c';
                    DROP VIEW temp.page_candidates;
                    DROP INDEX question_priority;
                    ALTER TABLE questions DROP COLUMN priority;
                    ALTER TABLE questions DROP COLUMN suggestion;
                """)
            for _ in range(2):
                with closing(Ledger(path)) as db:
                    self.assertEqual(count(db, "kept"), 1)
                    self.assertEqual(count(db, "focus"), 2)
                    items = records(db, "inbox")
                    self.assertEqual(items, records(db, "focus"))
                    self.assertEqual([(q["name"], q["guess"]) for q in items], [("b", 90), ("a", 0)])
                    self.assertEqual([q["raw_guess"] for q in items], [90, 90])
                    self.assertEqual([q["guess"] for q in records(db, "review")], [90, 90])
                    self.assertEqual(position(db, items[1]["id"], "inbox"), 1)
                    self.assertEqual(position(db, items[1]["id"], "focus"), 1)
                    self.assertEqual(db.recheck(book, "hash"), {"a", "b"})
                    exported = json.loads(db.details(book, "old")["report"])["review"]
                    self.assertEqual((exported["a"]["raw_guess"], exported["a"]["guess"]), (90, 0))
