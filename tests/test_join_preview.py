"""拼接预览提速后的约束：结果逐像素不变，读完原书就归还书锁，同一组合只算一次。"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

import desktop
from comicfix import seam_joint, spread
from comicfix.ledger import Workspace, stamp


def pages(shift=0, margin=8):
    """七条横线穿过接缝，右页沿缝错开 shift，缝边各留 margin 列白纸。"""
    y, x = np.ogrid[:1000, :160]
    result = []
    for i in range(2):
        ink = np.zeros((1000, 160))
        for row in (108, 166, 225, 292, 370, 446, 610):
            ink = np.maximum(ink, np.clip(2.1 - abs(y + i*shift - row), 0, 1))
        art = np.rint(205 - 170*ink).astype(np.uint8)
        art[:, (x[0] if i else 159 - x[0]) < margin] = 255
        result.append(Image.fromarray(art).convert("RGB"))
    return result


def flat(result):
    image, size, trim = result

    def view(im):
        return im.mode, im.size, im.tobytes(), {k: view(v) if isinstance(v, Image.Image) else v
                                                for k, v in im.info.items()}
    return view(image), size, trim


class JoinPreviewTests(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.base / "书.cbz"

    def book(self, images, vertical=False, **extra):
        with ZipFile(self.path, "w") as z:
            for i, image in enumerate(images):
                with BytesIO() as buf:
                    image.save(buf, "PNG")
                    z.writestr(f"{i}.png", buf.getvalue())
        return dict(names=["0.png", "1.png"], angles=[0, 0], vertical=vertical, stamp=stamp(self.path), **extra)

    def test_background_and_sequential_thumbnails_are_identical(self):
        shifted = 0
        for images, vertical, extra in ((pages(), False, {}), (pages(-31), False, {}), (pages(margin=0), False, {}),
                                        (pages(), True, {}), (pages(), False, dict(offset=9)),
                                        ([Image.new("RGB", (200, 300), c) for c in ("red", "blue")], False, {})):
            spec = self.book(images, vertical, **extra)
            with self.subTest(vertical=vertical, extra=extra):
                quick = spread.preview_join(self.path, spec)
                with patch.object(spread, "_EAGER_PIXELS", 0):
                    self.assertEqual(flat(spread.preview_join(self.path, spec)), flat(quick))
                shifted += "offset" not in extra and "offset" in quick[0].info
        # 自动移位时先合成的居中缩略图不能用，要确实测到重做的分支。
        self.assertTrue(shifted)

    def test_loaded_is_called_once_after_book_is_closed(self):
        spec = self.book(pages())
        calls = []

        def loaded():
            # Windows 下文件仍打开时不能改名。
            calls.append(self.path.rename(self.base / "已改名.cbz"))

        expected = flat(spread.preview_join(self.path, spec))
        self.assertEqual(flat(spread.preview_join(self.path, spec, loaded=loaded)), expected)
        self.assertEqual(len(calls), 1)

    def test_changed_book_is_rejected_before_releasing_lock(self):
        spec = self.book(pages())
        with patch.object(spread, "_read_pair", side_effect=self.rewrite(spread._read_pair)):
            with self.assertRaisesRegex(spread.BookChanged, "变化"):
                spread.preview_join(self.path, spec, loaded=lambda: self.fail("版本不符时不能继续"))

    def rewrite(self, real):
        def read(*args):
            result = real(*args)
            stat = self.path.stat()
            os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
            return result
        return read

    def test_repeated_line_search_returns_read_only_arrays(self):
        gray = np.asarray(pages()[0].convert("L"))[:, ::-1].T
        depth = min(40, len(gray) - 12)
        first = seam_joint._crossings(gray, 2, depth, 1.)
        again = seam_joint._crossings(gray.copy(), 2, depth, 1.)
        self.assertIs(first, again)
        for value in first.values():
            with self.assertRaises(ValueError):
                value[...] = 0

    def test_book_lock_is_free_while_computing(self):
        workspace = Workspace(self.base / "state")
        lock = workspace.book(self.path)
        reading, read, computing, finish = (Event() for _ in range(4))
        for event in (read, finish):
            self.addCleanup(event.set)

        def work(value, *, loaded):
            reading.set()
            self.assertTrue(read.wait(5))
            loaded()
            loaded()
            computing.set()
            self.assertTrue(finish.wait(5))
            return value

        with ThreadPoolExecutor(1) as pool:
            future = desktop.book_preview(pool, workspace, self.path, work, "结果", release=True)
            self.assertTrue(reading.wait(5))
            self.assertFalse(lock.acquire(blocking=False))
            read.set()
            self.assertTrue(computing.wait(5))
            # 别的操作已经拿到锁，计算结束时不能把它放开。
            self.assertTrue(lock.acquire(timeout=1))
            finish.set()
            self.assertEqual(future.result(5), "结果")
            pool.submit(int).result(5)
            self.assertTrue(lock.locked())
            lock.release()

            def broken(*, loaded):
                raise ValueError("读取失败")

            with self.assertRaisesRegex(ValueError, "读取失败"):
                desktop.book_preview(pool, workspace, self.path, broken, release=True).result(5)
            pool.submit(int).result(5)
            self.assertFalse(lock.locked())

    def test_blocked_flag_only_when_lock_is_taken(self):
        workspace = Workspace(self.base / "state")
        with ThreadPoolExecutor(1) as pool:
            self.assertFalse(desktop.book_preview(pool, workspace, self.path, int).blocked)
            with workspace.book(self.path):
                future = desktop.book_preview(pool, workspace, self.path, int)
                with self.assertRaises(TimeoutError):
                    future.result(.4)
                self.assertTrue(future.blocked)
            self.assertEqual(future.result(5), 0)

    def test_previews_are_shared_by_pair_angle_axis_and_version(self):
        workspace = Workspace(self.base / "state")
        spec = self.book(pages())
        with ThreadPoolExecutor(1) as pool, \
                patch.object(spread, "preview_join", side_effect=lambda path, spec, **_: (dict(spec),)) as compute:
            joins = desktop.JoinPreviews(pool, pool, workspace, self.path)
            first = joins(spec).result(5)
            self.assertEqual(first, (spec,))
            again = joins(dict(spec, names=tuple(spec["names"]), vertical=0))
            self.assertIs(again.image, first[0])
            self.assertIs(again.result(5), first)
            others = [dict(spec, names=spec["names"][::-1]), dict(spec, angles=[0, 90]),
                      dict(spec, vertical=True), dict(spec, stamp="2")]
            for other in others:
                self.assertEqual(joins(other).result(5), (other,))
            self.assertEqual(compute.call_count, 5)
            # 只留最近用过的几组。
            self.assertEqual(len(joins.futures), joins.LIMIT)
            self.assertIsNot(joins(spec).result(5), first)
            # 已经算好的也要核对版本。
            os.utime(self.path, ns=(0, 0))
            stale = joins(spec)
            self.assertTrue(stale.image)
            with self.assertRaisesRegex(spread.BookChanged, "变化"):
                stale.result(5)

    def test_cancelled_or_failed_preview_is_not_reused(self):
        workspace = Workspace(self.base / "state")
        spec = dict(names=["0.png", "1.png"], angles=[0, 0], vertical=False, stamp="1")
        with ThreadPoolExecutor(1) as pool:
            joins = desktop.JoinPreviews(pool, pool, workspace, self.path)
            started, resume = Event(), Event()
            self.addCleanup(resume.set)

            def broken(path, spec, **_):
                started.set()
                self.assertTrue(resume.wait(5))
                raise ValueError("出错")

            with workspace.book(self.path), patch.object(spread, "preview_join", broken):
                queued = joins(spec, ahead=True)
                self.assertIs(joins(spec, ahead=True), queued)
                # 点开预览时，还在排队的提前计算撤下重排。
                failed = joins(spec)
                self.assertTrue(queued.cancelled())
                self.assertIsNot(failed, queued)
            with patch.object(spread, "preview_join", broken):
                self.assertTrue(started.wait(5))
                # 已经开始的不重复计算。
                self.assertIs(joins(spec), failed)
                resume.set()
                self.assertIsInstance(failed.exception(5), ValueError)
            self.assertFalse(desktop.finished(failed))
            self.assertIsNot(joins(spec), failed)
