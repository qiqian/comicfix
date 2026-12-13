"""在本机临时目录中核验，写回前验证网络盘上的原件和同目录临时文件。"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from . import pairscan
from .ledger import Ledger, key, stamp
from .pages import SUPPORTED, Report, analyze, render
from .vision import digest

REGIONS = ("国漫", "日漫", "美漫")


class PreviewStopped(Exception):
    """用户在写回前取消扫描、复制或页面核验。"""


def _check_stop(stop):
    if stop is not None and stop.is_set():
        raise PreviewStopped("已停止处理，未替换当前文件")


def _link(path):
    return path.is_symlink() or path.is_junction()


def _valid(path: Path):
    return path.suffix.lower() in SUPPORTED and not path.name.startswith("._")


def selection(library: Path, targets: list[str], *, progress=None, stop=None) -> list[Path]:
    """允许指定分类、子目录或单本。整批先验证，拒绝库外路径和链接。"""
    if not targets:
        raise ValueError("请明确指定要处理的目录或文件")
    roots = []
    library = library.absolute()
    for raw in targets:
        _check_stop(stop)
        path = Path(os.path.abspath(library / raw))
        if not path.is_relative_to(library) or not path.relative_to(library).parts:
            raise ValueError(f"目标不属于漫画目录，{raw}")
        parts = path.relative_to(library).parts
        if parts[0] not in REGIONS:
            raise ValueError(f"目标不属于漫画目录，{raw}")
        current = library
        for piece in parts:
            current /= piece
            if _link(current):
                raise ValueError(f"不能处理链接或目录联接，{current}")
        if not path.exists():
            raise ValueError(f"目标不存在，{path}")
        if path.is_file():
            if path.suffix.lower() == ".pdf":
                continue  # 旧任务或显式多选中的 PDF 不应阻断同行的漫画。
            if not _valid(path):
                raise ValueError(f"不支持的文件格式，{path}")
        roots.append(path)

    folder = library
    found = {}
    last = None

    def notify(folder, final=False):
        nonlocal last
        _check_stop(stop)
        if progress is not None:
            now = time.monotonic()
            if final or last is None or now - last >= 0.15:
                progress({"kind": "scan", "found": len(found), "folder": str(folder)})
                last = now
                _check_stop(stop)

    excluded = {"__MACOSX", ".recycle", "@eaDir", "#recycle", ".snapshot"}
    for root in roots:
        _check_stop(stop)
        if root.is_file():
            found[key(root)] = root
            folder = root.parent
            notify(folder)
            continue
        # scandir 逐项检查停止信号，无需等待整个网络目录枚举完毕。
        folders = [root]
        while folders:
            folder = folders.pop()
            notify(folder)
            with os.scandir(folder) as entries:
                for entry in entries:
                    notify(folder)
                    path = folder / entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in excluded and not _link(path):
                            folders.append(path)
                    elif _valid(path) and not _link(path):
                        found[key(path)] = path
    notify(folder, final=True)
    return [found[k] for k in sorted(found)]


def _copy(source: Path, destination: Path, *, progress=None, stop=None):
    checksum = hashlib.sha256()
    _check_stop(stop)
    with source.open("rb") as src, destination.open("wb") as dst:
        done = 0
        if progress is not None:
            total = os.fstat(src.fileno()).st_size
            progress({"kind": "copy", "done": 0, "total": total})
            last = time.monotonic()
            _check_stop(stop)
        while block := src.read(2 * 1024**2):
            dst.write(block)
            checksum.update(block)
            done += len(block)
            if progress is not None and (done == total or time.monotonic() - last >= 0.15):
                progress({"kind": "copy", "done": done, "total": total})
                last = time.monotonic()
            _check_stop(stop)
        dst.flush()
        os.fsync(dst.fileno())
    return checksum.hexdigest()


@contextmanager
def _sibling(folder: Path):
    fd, tmp = tempfile.mkstemp(prefix=".comicfix-", suffix=".tmp", dir=folder)
    os.close(fd)
    path = Path(tmp)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _unchanged(path: Path, signature, expected=None):
    if (_link(path) or stamp(path) != signature or
            (expected and (digest(path) != expected or stamp(path) != signature))):
        raise OSError("处理期间原件发生变化，取消本次写入")


@dataclass
class Outcome:
    action: str
    report: Report | None = None
    reused: bool = False
    pairs: pairscan.Result | None = None


class Engine:
    def __init__(self, ledger: Ledger, home: Path, backups: Path, detector):
        self.db = ledger
        self.work = home / "work"
        self.backups = backups
        self.detector = detector

    def _analyze(self, source, original, apply, progress, stop, only=None, cache=None):
        previous = self.db.partial(original) if apply else {}
        pending = {}

        def flush():
            nonlocal pending
            if pending:
                batch, pending = pending, {}
                self.db.checkpoint(original, batch)

        def remember(name, decision):
            pending[name] = decision
            if len(pending) >= 32:
                flush()

        try:
            earlier = self.db.earlier_turns(original) if only and source.suffix.lower() == ".epub" else ()
            return analyze(source, self.detector, only=only, progress=progress, earlier=earlier,
                           checkpoint=lambda: _check_stop(stop), previous=previous,
                           remember=remember if apply else None,
                           capture=(lambda n, im: pairscan.capture(cache, n, im)) if cache is not None else None)
        finally:
            # 用户停止或后续页损坏时，已核验的尾批也要保留。
            flush()

    def process(self, path: Path, *, apply=False, verify=False, explicit=False, progress=None, stop=None) -> Outcome:
        def stage(text):
            if progress is not None:
                progress({"kind": "stage", "text": text})

        _check_stop(stop)
        if path.suffix.lower() == ".pdf":
            return Outcome("skipped")
        if not _valid(path) or _link(path) or not path.is_file():
            raise ValueError("目标文件无效或已经移走")
        # 这本书可能正等着提交手动批次，甚至在替换后还未登记。
        # 只允许后台写回线程恢复该批次，避免自动扫描覆盖其暂存记录。
        if apply and self.db.queued(path):
            return Outcome("skipped")
        signature = stamp(path)
        pending = self.db.pending(path)
        if not pending and not verify:
            current = self.db.current(path, signature)
            if (current and not self.db.recheck(path, current["sha256"])
                    and not (apply and pairscan.needed(self.db, path, current["sha256"], explicit=explicit))):
                return Outcome("skipped")
        self.work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.work) as folder:
            source = Path(folder) / ("source" + path.suffix)
            original = _copy(path, source, progress=progress, stop=stop)
            _check_stop(stop)
            _unchanged(path, signature)
            if pending and pending["expected"] == original:
                report = Report(**json.loads(pending["report"]))
                if apply:
                    self.db.finish(path, signature, original, "recovered", report,
                                   pending["original"], pending["backup"])
                return Outcome("recovered" if apply else "pending", report)
            cache = {} if apply and pairscan.needed(self.db, path, original, explicit=explicit) else None

            def detect_pairs(report=None):
                if cache is None:
                    return None
                result = pairscan.scan(self.db, path, source, original, report, cache, stage,
                                       lambda: _check_stop(stop), detect=self.detector)
                result.revisit_isolated = explicit
                _check_stop(stop)
                _unchanged(path, signature)
                return result

            only = None
            if self.db.known(original):
                # 以实际读到的哈希重新核对。只重查已登记重扫的页和模型升级后需要复核的旧版疑难页。
                only = self.db.recheck(path, original)
                if not only:
                    pairs = detect_pairs()
                    if apply:
                        self.db.finish(path, signature, original, "matched", pairs=pairs)
                    return Outcome("matched", pairs=pairs)
                report = None
            elif pending and pending["original"] == original:
                # 旧原件若刚好在替换前被中断，沿用已核验的逐页决策。
                report = Report(**json.loads(pending["report"]))
            else:
                report = self.db.reused_report(original)
            reused = report is not None
            if report is None:
                stage(f"正在重新核验 {len(only)} 个未确认页面的朝向" if only else "正在逐页核验朝向")
                _check_stop(stop)
                report = self._analyze(source, original, apply, progress, stop, only, cache)
                if only and (report.pages != len(only) or report.rechecked != sorted(only)):
                    raise ValueError("待复核页与当前文件不一致，保留原书")
                if only and apply:
                    # 推理过程中用户仍可对同一册作决定。保留其他页的复核结果，
                    # 用户已保留或已排队的页从本次增量里剔除，提交时还会再核对。
                    active = only & self.db.recheck(path, original)
                    if not active:
                        return Outcome("skipped")
                    for name in only - active:
                        report.turned.pop(name, None)
                        report.review.pop(name, None)
                    report.pages, report.rechecked = len(active), sorted(active)
            _check_stop(stop)
            if not apply:
                return Outcome("preview", report, reused)
            if self.db.precheck_enabled and not report.manual:
                # 新扫描的明确旋转也仅作建议。用户确认后的后台写回另走手动提交路径。
                suggested = {name: dict(entry, angle=0, review=True, deferred_angle=entry["angle"])
                             for name, entry in report.turned.items()}
                report.review = suggested | report.review
                report.turned.clear()
            if not report.turned:
                pairs = detect_pairs(report)
                if pairs and not report.manual:
                    # 显式清空后重扫的页面按新书筛选。其余旧待办仍按原复核规则保留。
                    fresh = self.db.rescan_pages(path, original) if only else None
                    pairscan.reduce_weak(report, pairs, fresh)
                _unchanged(path, signature)
                self.db.finish(path, signature, original, "checked", report, pairs=pairs)
                return Outcome("checked", report, reused, pairs)

            # 开始写出后，继续完成整本校验、替换和数据库提交。
            output = Path(folder) / ("output" + path.suffix)
            stage("正在校正页面并校验输出")
            render(source, output, report)
            stage("正在写回并核对文件和页面方向")
            self.commit(path, signature, original, source, output, report)
            return Outcome("corrected", report, reused)

    def commit(self, path, signature, original, source, output, report):
        expected = digest(output)
        if original == expected:
            raise ValueError("写入前后内容相同，校正没有生效")
        # 旧版 pending.backup 不允许 NULL。空串表示只存角度，未完成的旧事务沿用原路径。
        backup = ""
        with _sibling(path.parent) as temp:
            if _copy(output, temp) != expected or digest(temp) != expected:
                raise OSError("同目录临时文件校验失败")
            self.db.stage(path, original, expected, backup, report)
            _unchanged(path, signature, original)
            # Windows 预览读取可能短暂占用原书。只重试共享冲突，重试前重新核对原件。
            for attempt in range(4):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError as exc:
                    if attempt == 3 or getattr(exc, "winerror", None) not in (5, 32, 33):
                        raise
                    time.sleep(.15 * (attempt+1))
                    _unchanged(path, signature, original)
        written = stamp(path)
        _unchanged(path, written, expected)
        self.db.finish(path, written, expected, "corrected", report, original, backup)
