"""在临时 CBZ 中核对偏移预览、队列、写回、二次去白边和拆页。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from comicfix import neighbors, spread
from comicfix.ledger import stamp
from comicfix.viewer import read_page
from test_seam import complementary, encode, pair
from test_seam_fit import pair as ruled_pair


class SpreadOffsetTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "pages.cbz"
        self.dst = Path(temp.name) / "joined.cbz"

    def book(self, pages, vertical=False):
        names, angles = ["2.png", "1.png"], [90, 270]
        self.originals = [p.rotate(a, expand=True) for p, a in zip(pages, angles)]
        with ZipFile(self.src, "w") as z:
            for name, page in zip(names, self.originals):
                z.writestr(name, encode(page))
        return dict(names=names, angles=angles, vertical=vertical, stamp=stamp(self.src))

    def assert_restored(self, image, details):
        spread.check_details(details, "1.png")
        for i, page in enumerate(self.originals):
            with spread.restore_part(image, details, i) as original:
                self.assertEqual(original.size, page.size)
                self.assertEqual(original.tobytes(), page.tobytes())

    def test_odd_centering_limits_and_legacy_details(self):
        self.assertEqual(spread.cross_layout(27, 20, 3), (27, 0, 6))
        self.assertEqual(spread.cross_layout(20, 27, 48), (72, 0, 45))
        self.assertEqual(spread.cross_layout(20, 27, -48), (71, 51, 0))
        spec = self.book(pair())
        # 手调位移可超出自动搜索范围。
        self.assertGreater(spread.MAX_SHIFT, spread.FLUSH_OFFSET)
        for good in (66, -spread.MAX_SHIFT, spread.MAX_SHIFT):
            spread.validate(dict(spec, offset=good))
        self.assertEqual(spread.cross_layout(20, 27, 66), (90, 0, 63))
        for bad in (-spread.MAX_SHIFT-1, spread.MAX_SHIFT+1, True, 0.0, "2", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spread.validate(dict(spec, offset=bad))
        first, _, legacy = spread.render_join(self.src, self.dst, spec)
        self.assertNotIn("offset", legacy)
        self.assertEqual(legacy["boxes"], [[0, 8, 122, 143], [122, 0, 226, 151]])
        spread.check_details(dict(legacy, offset=0), first)
        with self.assertRaises(ValueError):
            spread.check_details(dict(legacy, offset=1), first)

    def test_offset_is_applied_before_spacing_and_preserved_through_write(self):
        for vertical, offset, size, boxes, pad in (
                (False, 19, (215, 162), [[0, 0, 116, 135], [123, 11, 222, 162]], (221, 0)),
                (True, -16, (129, 275), [[7, 0, 129, 129], [0, 136, 104, 282]], (0, 0))):
            with self.subTest(vertical=vertical):
                spec = self.book(pair(vertical), vertical)
                with patch.object(spread, "choose_alignment", return_value=(offset, 0)) as align, \
                        patch.object(spread, "choose_spacing", return_value=([6, 5], 7)) as fit:
                    preview, actual, trim = spread.preview_join(self.src, spec)
                    self.assertEqual((actual, trim), (size, [6, 5]))
                    self.assertEqual(fit.call_args.kwargs["offset"], offset)
                    spaced = preview.info["spaced"]
                    self.assertEqual((preview.info["offset"], spaced.info["offset"]), (offset, offset))
                    spec.update(offset=offset, trim=trim, gap=7, gap_color="black")
                    first, _, details = spread.render_join(self.src, self.dst, spec)
                    with ZipFile(self.src) as z, neighbors._queued_image(z, first, spec) as queued, \
                            read_page(self.dst, first) as written:
                        self.assertEqual(details["boxes"], boxes)
                        self.assertEqual(written.getpixel(pad), (255, 255, 255))
                        self.assertEqual(written.tobytes(), spaced.tobytes())
                        self.assertEqual(written.tobytes(), queued.tobytes())
                        self.assert_restored(written, details)
                    align.assert_called_once()
                    fit.assert_called_once()

    def test_disable_trim_keeps_original_edges_with_offset_and_gap(self):
        for vertical, offset in ((False, 19), (True, -16)):
            with self.subTest(vertical=vertical):
                pages = pair(vertical)
                spec = self.book(pages, vertical)
                with patch.object(spread, "choose_alignment", return_value=(offset, 0)), \
                        patch.object(spread, "choose_spacing", return_value=([6, 5], 7)):
                    image, _, trim = spread.preview_join(self.src, spec)
                self.assertEqual(trim, [6, 5])
                raw = image.info["untrimmed"]
                self.assertEqual(raw.info["offset"], offset)
                adjusted, size = neighbors.space_preview(
                    raw, raw.size, pages[0].size[int(vertical)], vertical, 7, "black")
                spec.update(offset=offset, gap=7, gap_color="black")
                first, _, details = spread.render_join(self.src, self.dst, spec)
                self.assertNotIn("trim", details)
                with read_page(self.dst, first) as written:
                    self.assertEqual(written.size, size)
                    self.assertEqual(written.tobytes(), adjusted.tobytes())
                    self.assert_restored(written, details)

    def test_black_rim_alternatives_use_the_same_offset(self):
        spec = self.book(ruled_pair(8, black=True))
        with patch.object(spread, "choose_alignment", return_value=(-12, 0)), \
                patch.object(spread, "choose_spacing", return_value=([2, 5], 0)):
            image, size, trim = spread.preview_join(self.src, spec)
        self.assertEqual(size, (416, 524))
        for preview, cuts in ((image, trim), (image.info["untrimmed"], [0, 0]), (image.info["adjusted"], [2, 5])):
            first, _, details = spread.render_join(self.src, self.dst, dict(spec, offset=-12, trim=cuts))
            with read_page(self.dst, first) as written:
                self.assertEqual(preview.info["offset"], -12)
                self.assertEqual(preview.tobytes(), written.tobytes())
                self.assert_restored(written, details)

    def test_sloped_seams_and_straight_retrim(self):
        spec = self.book(complementary())
        with patch.object(spread, "choose_alignment") as align:
            preview, _, trim = spread.preview_join(self.src, spec)
            align.assert_not_called()
            self.assertTrue(preview.info["seam"])
        first, _, details = spread.render_join(self.src, self.dst, spec)
        self.assertNotIn("seam", details)
        with read_page(self.dst, first) as written:
            self.assertEqual(written.tobytes(), preview.info["untrimmed"].tobytes())
            self.assert_restored(written, details)
        with self.assertRaisesRegex(ValueError, "偏移"):
            spread.render_join(self.src, self.dst, dict(spec, trim=trim, offset=17))
        tuning = dict(model=spread.SEAM_VERSION, spacing=dict(auto=0, final=0, manual=False),
                      offset=dict(auto=0, final=17, manual=True))
        first, _, details = spread.render_join(self.src, self.dst, dict(spec, offset=17, trim=[4, 3], tuning=tuning))
        target = self.dst.with_name("trimmed.cbz")
        updated = spread.render_trim(self.dst, target, details, 0, [10, 12])
        self.assertEqual(updated["offset"], 17)
        self.assertEqual(updated["tuning"], tuning)
        self.assertNotIn("seam", updated)
        with read_page(target, first) as written:
            self.assertEqual(written.size, (588, 617))
            self.assert_restored(written, updated)

    def test_joint_estimate_replaces_horizontal_suggestion_within_pixel_limit(self):
        spec = self.book(pair())
        # 两页 215×151，移动 19 后高 162；上限为 222×162 时最多加 7 像素间距。
        for cap, gap, joint, expected in ((None, 3, (19, 7), (19, 7)), (222*162, 3, (19, 7), (19, 7)),
                                          (222*162, 3, (19, 8), (0, 3)), (215*151, 0, (19, 0), (0, 0))):
            with self.subTest(cap=cap, joint=joint), \
                    patch.object(spread, "MAX_PIXELS", cap or spread.MAX_PIXELS), \
                    patch.object(spread, "choose_alignment", return_value=(0, 0)), \
                    patch.object(spread, "choose_spacing", return_value=([6, 5], gap)), \
                    patch.object(spread, "choose_joint", return_value=joint) as choose:
                preview, _, trim = spread.preview_join(self.src, spec)
                self.assertEqual(choose.call_args.args[2:4], (trim, (0, gap)))
                self.assertEqual((preview.info.get("offset", 0), preview.info.get("gap", 0)), expected)
                if expected[1]:
                    self.assertEqual(preview.info["spaced"].info.get("offset", 0), expected[0])

    def test_joint_estimate_skips_fixed_offsets_vertical_black_and_sloped_seams(self):
        for pages, vertical, extra in ((pair(), False, {"offset": 4}), (pair(True), True, {}),
                                       (ruled_pair(8, black=True), False, {}), (complementary(), False, {})):
            with self.subTest(vertical=vertical, extra=extra), \
                    patch.object(spread, "choose_joint", return_value=(19, 7)) as choose:
                spread.preview_join(self.src, dict(self.book(pages, vertical), **extra))
                choose.assert_not_called()

    def test_pixel_limit_accounts_for_offset_before_gap(self):
        spec = self.book(pair())
        for cap, offset, gap_limit in ((215*151, 0, 0), (222*162, 19, 7)):
            with patch.object(spread, "MAX_PIXELS", cap), patch.object(spread, "choose_alignment", return_value=(19, 0)), \
                    patch.object(spread, "choose_spacing", return_value=([6, 5], 0)) as fit:
                preview, _, _ = spread.preview_join(self.src, spec)
                self.assertEqual(preview.info.get("offset", 0), offset)
                self.assertEqual(fit.call_args.kwargs["max_gap"], gap_limit)
                raw = preview.info["untrimmed"]
                self.assertLessEqual(raw.width * raw.height, cap)
                self.assertEqual(raw.info.get("offset", 0), offset)
                if offset:
                    self.assertEqual(raw.getpixel((raw.width-1, 0)), (255, 255, 255))
                    self.assertEqual(raw.getpixel((raw.width-1, 16)), (0, 0, 128))
