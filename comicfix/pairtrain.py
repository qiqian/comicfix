"""只读回放已接受的拼接。训练需 scikit-learn，日常推理仅使用 NumPy。

不存样本、图片、书名或路径。每个正例从当前合并图按元数据拆回，
相邻的边界作为弱负例（仍可能有未发现的跨页，不能视为人工否决）。
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np

from . import PROJECT
from .ledger import stamp
from .pairmodel import Page, _match, _vector, features
from .spread import _order, check_details, restore_part
from .viewer import _package_image


@dataclass
class Sample:
    group: int
    first: Page
    second: Page
    positive: bool
    angles: tuple = (0, 0)
    vertical: bool = False
    reverse: bool = True


def _read_labels(state):
    uri = state.resolve().as_uri()
    if not uri.startswith("file:///"):  # Windows UNC，SQLite 的 URI 不接受远端 authority。
        uri = "file://" + uri[5:]
    with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as db:
        books = defaultdict(dict)
        for raw, name, version, data in db.execute("""
            SELECT f.path,e.name,f.stamp,e.join_info FROM edits e JOIN files f USING(path_key)
            WHERE e.join_info IS NOT NULL AND e.replaced_by IS NULL AND e.accepted_at IS NOT NULL
              AND e.total=0 AND NOT EXISTS (SELECT 1 FROM pending p WHERE p.path_key=f.path_key)
            ORDER BY e.id
        """):
            details = json.loads(data)
            check_details(details, name)
            books[Path(raw), version][name] = details
        return books


def _book_samples(task):
    path, version, edits, group = task
    if stamp(path) != version:
        raise ValueError("书籍版本已经改变，请先重新核对")
    examples = []
    with ZipFile(path) as z:
        pages = _order(z, path.suffix.lower() == ".epub")
        selected = {i + k for i, n in enumerate(pages) if n in edits for k in range(-2, 3)}
        prev = None
        for i, name in enumerate(pages):
            if i not in selected:
                prev = None
                continue
            with _package_image(z, name) as current:
                if name in edits:
                    d = edits[name]
                    if list(current.size) != d['output_size']:
                        raise ValueError("已拼接图片尺寸不一致")
                    indices = sorted(range(2), key=d["positions"].__getitem__)
                    pair = []
                    for index in indices:
                        with restore_part(current, d, index) as part:
                            pair.append(features(part))
                    first, last = pair
                    if first is not None and last is not None:
                        examples.append(Sample(group, first, last, True,
                                               tuple(d['angles'][k] for k in indices),
                                               d['vertical'], bool(indices[0])))
                else:
                    first = last = features(current)
                if prev is not None and first is not None:
                    examples.append(Sample(group, prev, first, False))
                prev = last
    if stamp(path) != version:
        raise ValueError("回放期间书籍变化")
    return examples


def samples(state=PROJECT / "records.sqlite3"):
    books = _read_labels(state)
    # 同一系列的分部子目录放在同一个折中。目录结构为盘符 / 分类 / 系列 / …
    groups = sorted({path.parent.parts[:3] for path, _ in books})
    tasks = [(path, version, edits, groups.index(path.parent.parts[:3]))
             for (path, version), edits in books.items()]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for chunk in workers.map(_book_samples, tasks):
            yield from chunk


def _augmentation(examples):
    """合成两边各缺不同宽度、上下轻微错位的正例，跟随原系列划分。"""
    random = np.random.default_rng(369)

    def shift(page, angle, vertical, trailing):
        a = np.rot90(page.image, -angle // 90)
        if vertical:
            a = a.T
        if trailing:
            a = a[:, ::-1]
        crop = int(random.integers(4, 25))
        a = np.pad(a[:, crop:], ((0, 0), (0, crop)), mode='edge')
        a = np.roll(a, int(random.integers(-4, 5)), 0)
        if trailing:
            a = a[:, ::-1]
        return Page(page.shape, a)

    for p in examples:
        if not p.positive:
            continue
        for _ in range(3):
            a = shift(p.first, p.angles[0], p.vertical, not p.reverse)
            b = shift(p.second, p.angles[1], p.vertical, p.reverse)
            yield _vector(a, b, (0, 0), False, p.reverse), 1, p.group, .3


def _dataset(examples):
    for p in examples:
        for vertical, reverse in ((False, True), (False, False), (True, True), (True, False)):
            label = int(p.positive and vertical == p.vertical and reverse == p.reverse)
            yield _vector(p.first, p.second, p.angles, vertical, reverse), label, p.group, 1.
    yield from _augmentation(examples)


def evaluate(examples):
    """系列分组交叉验证。评估的是检出相邻页的能力，不要求自动选对旋转角度。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    x, y, groups, weight = (np.asarray(k) for k in zip(*_dataset(examples)))

    def fit(indices):
        model = LogisticRegression(C=10, max_iter=500)
        model.fit(x[indices], y[indices], sample_weight=weight[indices])
        return np.round(model.coef_[0], 5).astype(np.float32), round(float(model.intercept_[0]), 6)

    total = sum(p.positive for p in examples)
    print(f"已拼接 {total} 对，邻近对照 {len(examples) - total} 对。对照中可能含漏检跨页。")
    hit = other = 0
    # 回放不传入用户最终选择的旋转角。只在训练阶段用这些角度构造监督信号。
    for train, test in GroupKFold(3).split(x, y, groups):
        held = set(groups[test])
        w, b = fit(train)
        for p in examples:
            if p.group in held and _match(p.first, p.second, (0, 0), True, w, b):
                hit += p.positive
                other += not p.positive
    print(f"系列分组验证检出 {hit}/{total} 对，另标出邻近对照 {other}/{len(examples) - total} 对。")
    w, b = fit(slice(None))
    print("系数", np.round(w.astype(float), 5).tolist())
    print("截距", b)


if __name__ == "__main__":
    evaluate(list(samples()))
