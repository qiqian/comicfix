"""手动拼接。按正文核对两张原图，再用整页像素构建一张新图。"""

from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
from tempfile import SpooledTemporaryFile
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .pages import MAX_ITEM, PACKAGES, _members, _write_package
from .rotation import MAX_PIXELS, _open, prepare_image
from .seam_edge import MAX_TILT, edge_cut, edge_flush, edge_lean, find_edge, lean_page
from .seam_fit import MAX_OFFSET, choose_alignment, choose_spacing
from .seam_joint import FLUSH_OFFSET, choose_flush, choose_joint
from .seam_rim import black_edges, clear_rim, faded_edges
from .viewer import _natural, _picture_names, _spine


MAX_GAP = 96
# 齐边外至少露出这么多像素白纸，裁到离齐边不超过这么多像素，就算整幅画面都还在。
_NEAR_EDGE = 5
# 手动裁进画面不超过这么多像素时，照常对齐。
_OVERCUT = 3
# 画面裁到了齐边、外面还有白纸时，不采纳联合估计给出的这么窄的黑缝。
_SLIM_GAP = 16
# 手调位移上限（原图像素）。自动推荐只在 ±MAX_OFFSET 内搜索，两页都裁到齐边时放宽到 ±FLUSH_OFFSET。
MAX_SHIFT = 300
# 间距、平移的推荐算法独立于单页转向模型。改变推荐逻辑时更新此版本。
SEAM_VERSION = "seam-9"
# 缩小图片时不占用解释器锁，可以和接缝计算同时进行。合成图超过这个像素数时改为逐一处理，免得占用过多内存。
_SHRINK = ThreadPoolExecutor(max_workers=3, thread_name_prefix="comicfix-preview")
_EAGER_PIXELS = 24_000_000
_REQUIRED = {"names", "angles", "vertical", "stamp"}
_OPTIONAL = {"trim", "lean", "gap", "gap_color", "offset", "tuning"}


def _check_gap(gap):
    if type(gap) is not int or not 0 <= gap <= MAX_GAP:
        raise ValueError("拼接间距无效")


def _check_offset(offset, limit=MAX_SHIFT):
    if type(offset) is not int or abs(offset) > limit:
        raise ValueError("拼接偏移量无效")


def _check_tuning(spec, recorded):
    tuning = spec["tuning"]
    if (type(tuning) is not dict or tuning.keys() - {"trim"} != {"model", "spacing", "offset"}
            or type(tuning["model"]) is not str or not tuning["model"]):
        raise ValueError("拼接微调记录不完整")
    for key in ("spacing", "offset"):
        item = tuning[key]
        if (type(item) is not dict or item.keys() != {"auto", "final", "manual"}
                or type(item["manual"]) is not bool
                or type(item["auto"]) is not int or type(item["final"]) is not int
                or (not item["manual"] and item["auto"] != item["final"])):
            raise ValueError("拼接微调数值或来源无效")
    _check_offset(tuning["offset"]["auto"], FLUSH_OFFSET)
    spacing = tuning["spacing"]
    if "trim" in tuning:
        item = tuning["trim"]
        if type(item) is not dict or item.keys() != {"auto", "final", "manual"} or item["manual"] is not True:
            raise ValueError("拼接裁边记录不完整")
        trim, final = spec.get("trim", [0, 0]), _trim_pair(item["final"])
        # 写回后还可能追加去白边，记录里的实际裁量只会比手调时更宽。
        same = all(a >= b for a, b in zip(trim, final)) if recorded else trim == final
        # 手动裁边时两侧各有裁量，间距只表示加缝，不再用负值表示裁边。
        if not same or _trim_pair(item["auto"]) == final or min(spacing["auto"], spacing["final"]) < 0:
            raise ValueError("拼接裁边记录与确认的预览不一致")
    # 先去白边再加缝时裁量与间距并存，历史上还可能追加去白边。
    if (not -MAX_PIXELS <= spacing["auto"] <= MAX_GAP
            or max(0, spacing["final"]) != spec.get("gap", 0)
            or -spacing["final"] > sum(spec.get("trim", ()))
            or tuning["offset"]["final"] != spec.get("offset", 0)):
        raise ValueError("拼接微调记录与确认的预览不一致")


def validate(spec, *, recorded=False):
    """recorded 表示核对已写回的记录，手动裁边后可能又追加过去白边。"""
    if not isinstance(spec, dict) or spec.keys() - _OPTIONAL != _REQUIRED:
        raise ValueError("拼接参数不完整")
    _trim_pair(spec.get("trim", [0, 0]))
    if "lean" in spec:
        lean = spec["lean"]
        # 摆正是去白边的一部分，不裁边就保留原样。
        if (type(lean) is not list or len(lean) != 2 or any(type(n) is not int for n in lean)
                or not any(lean) or not any(spec.get("trim", ()))):
            raise ValueError("接缝摆正参数无效")
    _check_offset(spec.get("offset", 0))
    if "gap" in spec or "gap_color" in spec:
        if not spec.get("gap") or spec.get("gap_color") not in ("black", "white"):
            raise ValueError("拼接间距或填色无效")
        _check_gap(spec["gap"])
    if "tuning" in spec:
        _check_tuning(spec, recorded)
    names, angles = spec["names"], spec["angles"]
    if (type(names) is not list or len(names) != 2 or names[0] == names[1]
            or any(type(n) is not str or not n or "\0" in n for n in names)
            or type(angles) is not list or len(angles) != 2
            or any(type(a) is not int or a not in (0, 90, 180, 270) for a in angles)
            or type(spec["vertical"]) is not bool or type(spec["stamp"]) is not str or not spec["stamp"]):
        raise ValueError("拼接页名、方向或预览版本无效")


def _order(z, epub, *, metadata=None):
    pictures = list(_picture_names(z, _members(z, epub)))
    if epub:
        # 与「看前后页」共用同一阅读顺序，写回时不能回退到文件名推断。
        return [name for name, _ in groupby(_spine(z, set(pictures), strict=True, metadata=metadata))]
    return sorted(pictures, key=_natural)


def _trim_pair(trim):
    if type(trim) is not list or len(trim) != 2 or any(type(n) is not int or n < 0 for n in trim):
        raise ValueError("接缝去白边参数无效")
    return trim


def _limit(length):
    # 只限制疑似刻意留白的比例，不按固定像素截断大图。兼容小图的旧裁切记录。
    return min(max(8, length // 4), length - 1)


def _ink_start(ink):
    """从缝向内找第一笔。孤立尘点可以跳过，但贴着画面的笔尖也要保留。"""
    dense = np.flatnonzero(ink.mean(axis=1) >= .02)
    if not dense.size or dense[0] == 0:
        return 0
    cut = int(dense[0])
    if not ink[:cut].any():
        return cut

    from scipy import ndimage
    # 只检查稀疏区域，避免把相邻尘点粘到整幅画面。按八邻域追踪细线和斜线。
    labels, count = ndimage.label(ink[:cut], structure=np.ones((3, 3)))
    span = min(5, 1 + ink.shape[1] // 200)
    boundary = cut
    for y, x in ndimage.find_objects(labels, max_label=count):
        width = max(y.stop-y.start, x.stop-x.start)
        if width >= span or (y.stop == boundary and width >= 2):
            cut = min(cut, y.start)
    return cut


def _skip_specks(ink, cut, light, colored, marks=None):
    """白边里散落的尘点、污渍会让第一笔停在缝边。逐块判断，只越过孤立、浅淡、紧凑的污点
    和贴着页端的扫描灰边，遇到像笔迹的墨块就停下。marks 是两页互相印证的透印和装订孔，
    统计空白行和成片墨迹时不计入。结果不小于 cut。"""
    length = ink.shape[1]
    if marks is None:
        marks = np.zeros_like(ink)
    counted = ink & ~marks
    # 页端几行常有扫描灰边贯穿整个白边，统计空白行时不计入。
    rim = max(2, length // 300)
    # 缝边很快就要出现几乎空白的纸，否则可能是画面本身而不是白边。
    quiet = np.flatnonzero(np.count_nonzero(counted[:length // 60 + 1, rim:-rim], axis=1) <= rim)
    if not quiet.size:
        return cut
    paper = int(quiet[0])
    # 白纸之后第一笔所在行已有成片墨迹，前面没有要越过的污点。
    if paper < cut and np.count_nonzero(counted[cut, rim:-rim]) >= .02 * length:
        return cut
    dense = np.flatnonzero(np.count_nonzero(counted[paper:, rim:-rim], axis=1) >= .02 * length)
    if not dense.size:
        return cut
    stop = paper + int(dense[0])
    gap = max(3, length // 300)
    if stop - cut <= gap:
        return cut

    from scipy import ndimage
    labels, count = ndimage.label(ink[:stop], structure=np.ones((3, 3)))
    # 碎块太多通常是网点或纹理，不逐块判断。
    if not count or count > 2000:
        return cut
    box = np.array([(d.start, d.stop, a.start, a.stop) for d, a in ndimage.find_objects(labels)])
    flat = labels.ravel()

    def total_of(values):
        return np.bincount(flat, values.ravel(), count + 1)[1:]

    area = np.bincount(flat, minlength=count + 1)[1:]
    deep, along = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]
    extent = np.maximum(deep, along)
    span = min(5, 1 + length // 200)
    big = max(span, length // 100)
    dust = extent < span
    # 污点是一团，细长的多半是线条。只有贴着缝边的浅条可以稍长，那是纸边的污渍。
    shape = ~dust & (((extent <= big) & (deep <= 2 * along) & (along <= 4 * deep)
                      & (area >= .25 * deep * along))
                     | ((box[:, 0] == 0) & (deep < 2 * span) & (along <= 2 * big)))
    # 印刷的页码、标点与画面一样黑，尘点和透印则明显更淡。极小的点不论深浅。
    drawing = light[stop:stop + 2 * span][ink[stop:stop + 2 * span]]
    black = np.percentile(drawing, 10) if drawing.size else 0
    window = light[:stop]
    dark = total_of(window <= black + 20) / area
    tint = total_of(colored[:stop])
    tiny = (extent <= length // 300) & (area <= (length // 400) ** 2)
    faint = ((dark <= .12) | tiny) & (tint == 0)
    page_rim = faint & (((box[:, 2] == 0) & (box[:, 3] <= rim))
                        | ((box[:, 3] == length) & (box[:, 2] >= length - rim)))
    # 网点、排线、雪花等成片出现。附近墨块多、不计微尘也多，或墨量大，就不算孤立。
    centre = (box[:, 2] + box[:, 3]) / 2

    def crowd(member):
        order = np.sort(centre[member])
        return (np.searchsorted(order, centre + 2 * big, "right")
                - np.searchsorted(order, centre - 2 * big, "left") - member)

    near, blobs = crowd(~page_rim), crowd(~page_rim & ~dust)
    # 对页同一位置也有的灰团是透印或装订孔，可以比普通污点大、深。成簇的仍按原规则判断。
    mirror = (total_of(marks[:stop]) > 0) & (blobs <= 2) & (tint == 0)
    shape |= mirror & ~dust
    faint |= mirror
    total = np.zeros((stop + 1, length + 1), np.int32)
    total[1:, 1:] = ink[:stop].cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    d0, d1 = np.maximum(box[:, 0] - big, 0), np.minimum(box[:, 1] + big, stop)
    a0, a1 = np.maximum(box[:, 2] - big, 0), np.minimum(box[:, 3] + big, length)
    cover = ((total[d1, a1] - total[d0, a1] - total[d1, a0] + total[d0, a0] - area)
             / ((d1 - d0) * (a1 - a0)))
    lone = (near <= 8) & (blobs <= 3) & (cover <= .15)
    # 句号、0、6、8、9 这类带孔的笔画即使印得浅，也不是污点。
    for i in np.flatnonzero(shape & faint & lone):
        spot = labels[box[i, 0]:box[i, 1], box[i, 2]:box[i, 3]] == i + 1
        filled = int(np.count_nonzero(ndimage.binary_fill_holes(spot)))
        if filled - area[i] >= max(9, .15 * filled):
            shape[i] = False
    speck = shape & faint & lone
    # 大小、深浅相近且沿缝对齐、向页内依次排开的几块像一行小字，都保留。
    pick = np.flatnonzero(speck)
    if 1 < pick.size <= 200:
        lo, hi, size = box[pick, 2], box[pick, 3], along[pick]
        mass, tone = area[pick], (total_of(window) / area)[pick]
        larger = np.maximum(size[:, None], size)
        smaller = np.minimum(size[:, None], size)
        apart = (np.maximum(box[pick, 0][:, None], box[pick, 0])
                 - np.minimum(box[pick, 1][:, None], box[pick, 1]))
        row = ((np.minimum(hi[:, None], hi) - np.maximum(lo[:, None], lo) >= .5 * smaller)
               & (smaller >= .5 * larger) & (apart <= larger)
               & (np.minimum(mass[:, None], mass) >= .25 * np.maximum(mass[:, None], mass))
               & (np.abs(tone[:, None] - tone) <= .15 * (np.median(light[0]) - black)))
        np.fill_diagonal(row, False)
        speck[pick[row.any(axis=1)]] = False
    skip = page_rim | (dust & lone) | speck
    # 伸到画面里的墨块是笔尖，不论大小都保留。对页印证的整团灰印与画面不相连，不算笔尖。
    solid = ~skip | ((box[:, 1] == stop) & (extent >= 2) & ~page_rim & ~(mirror & speck))
    start = int(box[solid, 0].min()) if solid.any() else stop
    keep = np.r_[False, ~skip]
    heavy = np.flatnonzero((counted[:stop] & keep[labels]).sum(axis=1) >= .02 * length)
    if heavy.size:
        start = min(start, int(heavy[0]))

    # 紧挨切线外侧笔迹的污点可能是笔迹的一部分，连同它一起保留。对页印证的灰印除外。
    def beside(i):
        a, b = max(0, box[i, 2] - big), box[i, 3] + big
        other = ink[start:start + gap, a:b].copy()
        own = labels[start:start + gap, a:b] == i + 1
        other[:len(own)] &= ~own
        return other.any()

    while True:
        hold = [i for i in np.flatnonzero(speck & ~mirror & (box[:, 0] < start) & (box[:, 1] > start - gap))
                if beside(i)]
        if not hold:
            break
        start = int(box[hold, 0].min())
    return max(cut, start)


def _grey_margin(ink, cut, light, colored, marks=None):
    """白边上满是对页透印的灰斑、灰尘和纸的切边时，逐块判断找不到空白行。只在画面黑线之前
    稀疏地散着发灰、成团的小块时，裁到画面第一笔；有任何疑似笔迹就不动。marks 是两页
    互相印证的透印和装订孔，给出时比普通污点大的灰团都要有对页印证。结果不小于 cut。"""
    length = ink.shape[1]
    alone = marks is None
    if alone:
        marks = np.zeros_like(ink)
    rim = max(2, length // 300)
    span = min(5, 1 + length // 200)
    big = max(span, length // 100)
    paper = float(np.median(light[0]))
    drawn = light[ink]
    if not drawn.size:
        return cut
    black = float(np.percentile(drawn, 5))
    if paper - black < 80:
        return cut
    # 画面从第一行成片的黑墨开始。最外几行是纸的切边，常有一串深色碎点；页端几行常有
    # 扫描灰边贯穿白边，都不算画面。
    strong = ink & (light <= black + .35 * (paper - black)) & ~colored
    rows = np.flatnonzero(np.count_nonzero(strong[3:, rim:-rim], axis=1) >= .02 * length)
    if not rows.size:
        return cut
    stop = 3 + int(rows[0])
    if stop - cut <= max(3, length // 300) or stop > len(ink) - 2:
        return cut
    # 网点、排线和灰色底纹会铺满白边，污点只占很少一部分。
    if np.count_nonzero((ink & ~marks)[:stop, rim:-rim]) > .03 * stop * (length - 2 * rim):
        return cut

    from scipy import ndimage
    # 多看画面里一段，区分伸进画面的笔尖和恰好压在画面边上的灰斑。
    depth = min(len(ink), stop + 2 * big)
    ink = ink[:depth].copy()
    pale = light[:depth] > black + .1 * (paper - black)
    # 页端最外一列在白边里连成不含黑墨、彩色的线，是扫描灰边，连同它模糊的内侧不参与判断。
    for side in (range(rim), range(-1, -rim - 1, -1)):
        need = .8
        for end in side:
            line = ink[:stop, end]
            if line[3:].mean() < need or not pale[:stop, end][line].all() or colored[:stop, end].any():
                break
            ink[:, end] = False
            need = .5
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    if not count or count > 4000:
        return cut
    box = np.array([(d.start, d.stop, a.start, a.stop) for d, a in ndimage.find_objects(labels)])
    front = box[:, 0] < stop
    if np.count_nonzero(front) > 2000:
        return cut
    flat = labels.ravel()

    def total_of(values):
        return np.bincount(flat, values.ravel(), count + 1)[1:]

    area = np.bincount(flat, minlength=count + 1)[1:]
    deep, along = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]
    extent = np.maximum(deep, along)
    window = light[:depth]
    darkest = ndimage.minimum(window, labels, np.arange(1, count + 1))
    tone = total_of(window) / area
    # 对页同一位置也有的灰团是透印或装订孔，可以比普通污点深一些。
    paired = (total_of(marks[:depth]) > 0) & (total_of(colored[:depth]) == 0)
    # 页码、文字与画面一样黑，透印和灰尘只在中心偶有几个黑点。
    grey = ((total_of(~pale) <= .15 * area) & (total_of(colored[:depth]) == 0)) | paired
    # 连到画面深处或与画面同样黑的是笔画本身。
    tip = front & ((box[:, 1] == depth) | (extent > 2 * big) | (~grey & (box[:, 1] > stop)))
    # 纸的切边只在最外三行，是一串浅灰的短段。
    edge = front & grey & (box[:, 0] == 0) & (deep <= 3) & (extent <= 2 * big)
    dust = front & (extent < span)
    # 灰斑成团、大小有限。细长的只有极淡时才当作发丝，否则可能是浅色线条。
    slim = (deep >= 4 * along) | (along >= 4 * deep)
    mark = (front & grey & ~tip & ~edge & ~dust & (area >= .2 * deep * along)
            & (~slim | (darkest >= paper - .35 * (paper - black))))
    # 两页一起判断时，比普通污点大的灰团只有对页同一位置也有才越过。
    if not alone:
        mark &= (extent <= big) | paired
    # 句号、0、6、8、9 这类带孔的笔画即使印得浅，也不是污点。
    for i in np.flatnonzero(mark):
        spot = labels[box[i, 0]:box[i, 1], box[i, 2]:box[i, 3]] == i + 1
        filled = int(np.count_nonzero(ndimage.binary_fill_holes(spot)))
        if filled - area[i] >= max(9, .15 * filled):
            mark[i] = False
    # 大小、深浅相近且沿缝对齐、向页内依次排开的几块像一行小字。
    pick = np.flatnonzero(mark)
    if 1 < pick.size <= 200:
        lo, hi, size = box[pick, 2], box[pick, 3], along[pick]
        mass = area[pick]
        larger = np.maximum(size[:, None], size)
        smaller = np.minimum(size[:, None], size)
        apart = (np.maximum(box[pick, 0][:, None], box[pick, 0])
                 - np.minimum(box[pick, 1][:, None], box[pick, 1]))
        row = ((np.minimum(hi[:, None], hi) - np.maximum(lo[:, None], lo) >= .5 * smaller)
               & (smaller >= .5 * larger) & (apart <= larger)
               & (np.minimum(mass[:, None], mass) >= .25 * np.maximum(mass[:, None], mass))
               & (np.abs(tone[pick][:, None] - tone[pick]) <= .15 * (paper - black)))
        np.fill_diagonal(row, False)
        mark[pick[row.any(axis=1)]] = False
    # 成簇的碎点附近总有别的小块，透印的灰斑彼此离得较远。
    loose = mark | dust
    centre = (box[:, 2] + box[:, 3]) / 2
    order = np.sort(centre[loose])
    near = (np.searchsorted(order, centre + 2 * big, "right")
            - np.searchsorted(order, centre - 2 * big, "left") - loose)
    skip = edge | (loose & (near <= 3))
    if (front & ~skip & ~tip).any():
        return cut

    # 几乎贴着保留笔迹的污点可能是笔迹断开的一部分，连同它一起保留。对页印证的灰印除外。
    while True:
        kept = ndimage.binary_dilation(np.r_[False, ~skip][labels], np.ones((5, 5)))
        hold = np.flatnonzero(skip & ~edge & ~paired & (total_of(kept) > 0))
        if not hold.size:
            break
        skip[hold] = False
    keep = front & ~skip
    start = int(box[keep, 0].min()) if keep.any() else stop
    return max(cut, min(start, stop))


def _pale_margin(ink, cut, light, colored, marks):
    """两页互相印证出装订孔或透印，或页端有几行扫描灰边时，白边是扫描出的纸，只比纸稍暗的
    细碎纹理也是纸。去掉这些浅色纹理重新找第一笔。结果不小于 cut。"""
    length = ink.shape[1]
    rim = max(2, length // 300)
    paper = float(np.median(light[0]))
    drawn = light[ink]
    if not drawn.size:
        return cut
    black = float(np.percentile(drawn, 5))
    # 纸和墨相差不到 80 时分不清浅色纹理和淡墨，不判断。
    if paper - black < 80:
        return cut
    from scipy import ndimage
    # 纸到墨的 35% 处。连同周围 3×3 一起看都比它浅的是纸色不匀和零星杂点。
    level = paper - .35 * (paper - black)
    around = ndimage.uniform_filter(light.astype(np.float32), 3)
    deep = ink & (around <= level)
    # 不含深色的墨块整块去掉，含深色、最多普通污点两倍大的小块整块保留。连成一大片的
    # 浅色纹理只保留深色和紧挨着的一圈，那是笔画浅色的外缘。
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    size = np.array([max(d.stop - d.start, a.stop - a.start) for d, a in ndimage.find_objects(labels)])
    span = min(5, 1 + length // 200)
    big = max(span, length // 100)
    whole = np.r_[False, (np.bincount(labels.ravel(), deep.ravel(), count + 1)[1:] > 0) & (size <= 2 * big)]
    # 比普通污点长、像素都比纸到墨的 35% 处还深的横线、竖线、斜线是画面里的细线，也保留。
    # 页端几行里的是扫描灰边，不算。
    shade = ink & (light <= level)
    shade[:, :rim] = shade[:, -rim:] = False
    line = np.zeros_like(shade)
    for stroke in (np.ones((big, 1)), np.ones((1, big)), np.eye(big), np.eye(big)[::-1]):
        line |= ndimage.binary_opening(shade, stroke.astype(bool))
    dark = ink & (whole[labels] | ndimage.binary_dilation(deep | line, np.ones((3, 3))) | colored)
    # 剩下的浅色里平均不到 4 像素粗，四周的浅色碎点又不比它自己多的，是淡线、发丝或笔尖的
    # 浅色末端，也保留。纸纹是密密一片的碎点和短纤维；贴着缝边顺缝走的是纸的切边，碰到页端
    # 的是扫描灰边，都不算。
    faint = ink & ~dark
    pieces, number = ndimage.label(faint, structure=np.ones((3, 3)))
    if number:
        boxes = np.array([(d.start, d.stop, a.start, a.stop) for d, a in ndimage.find_objects(pieces)])
        inward, along = boxes[:, 1] - boxes[:, 0], boxes[:, 3] - boxes[:, 2]
        reach = np.maximum(inward, along)
        mass = np.bincount(pieces.ravel(), minlength=number + 1)[1:]
        edge = ((boxes[:, 0] < span) & (along > inward)) | (boxes[:, 2] == 0) | (boxes[:, 3] == length)
        # 至少长 3 个 span（约 15 像素）才算线；印淡后断续、只剩十几像素、离画面还隔几像素的笔尖末端也在内。
        thin = (reach >= 3 * span) & (mass <= 4 * reach) & ~edge
        # 只数周围不成线的碎点，成排的浅色排线互相不算。
        crumbs = faint & ~np.r_[False, thin][pieces]
        total = np.zeros((faint.shape[0] + 1, length + 1), np.int32)
        total[1:, 1:] = crumbs.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
        d0, d1 = np.maximum(boxes[:, 0] - big, 0), np.minimum(boxes[:, 1] + big, len(faint))
        a0, a1 = np.maximum(boxes[:, 2] - big, 0), np.minimum(boxes[:, 3] + big, length)
        others = total[d1, a1] - total[d0, a1] - total[d1, a0] + total[d0, a0]
        dark |= np.r_[False, thin & (others <= mass)][pieces]
        faint = ink & ~dark
    start = _ink_start(dark)
    wider = max(start, _skip_specks(dark, start, light, colored, marks),
                _grey_margin(dark, start, light, colored, marks))
    # 裁线前几列里，连着裁线后墨迹、比纸和墨的正中还深的像素是笔尖或画面边上的墨点，
    # 裁线退到它前面。互相印证的透印和装订孔除外。
    strong = ink & (light <= (paper + black) / 2) & ~ndimage.binary_dilation(marks, np.ones((3, 3)))
    near = strong[max(0, wider - span):wider]
    held = np.intersect1d(labels[max(0, wider - span):wider][near], labels[wider:wider + 1])
    held = held[held > 0]
    if held.size:
        tips = np.isin(labels[max(0, wider - span):wider], held) & near
        wider = max(0, wider - span) + int(np.flatnonzero(tips.any(axis=1))[0])
    # 去掉的浅色在哪一列都只零星分布。成片的浅色可能是网点或底色，不动。
    if wider <= cut or faint[:wider, rim:-rim].mean(axis=1).max() > .25:
        return cut
    # 只多裁几列时，这几列里的墨迹都要只比纸稍暗。更深的是笔画外缘或画面边上的淡墨。
    extra = ink[cut:wider] & ~marks[cut:wider]
    if wider < cut + span and (light[cut:wider][extra] < level).any():
        return cut
    return wider


def _scan_rims(light, rgb):
    """扫描仪有时在最外一行留下浅灰线。仅豁免从角点开始、紧邻白纸的单像素段。"""
    if light.shape[1] < 200:
        return {}
    rims = {}
    for edge, neighbor in ((0, 1), (-1, -2)):
        gray = light[:, edge]
        if not 200 <= gray[0] < 239:
            continue
        strip = ((gray >= 200) & (np.ptp(rgb[:, edge], axis=1) <= 8)
                 & (light[:, neighbor] >= 239))
        length = int(np.logical_and.accumulate(strip).sum())
        if length >= 5 and (gray[:length] < 239).mean() >= .8:
            rims[edge] = length
    return rims


def _end_rims(light, rgb):
    """有的扫描灰边有好几行厚，在缝边白纸里整排发灰，内侧再模糊一行才露出纸。返回页端这些行。"""
    length = light.shape[1]
    rim = max(2, length // 300)
    span = min(5, 1 + length // 200)
    edge = light[:span]
    # 比纸暗又远不到黑墨的无彩色灰。
    grey = (edge >= 120) & (edge < 239) & (np.ptp(rgb[:span], axis=2) <= 8)
    found = []
    for ends in (range(rim + 2), range(-1, -rim - 3, -1)):
        rows = 0
        while rows <= rim and grey[:, ends[rows]].all():
            rows += 1
        # 至少两行、最多 rim 行贴着缝边整排发灰，更厚的可能是画面。
        if not 2 <= rows <= rim:
            continue
        # 内侧模糊的一行仍有一半发灰，再下一行在缝边露出白纸。
        blur = rows + int(grey[:, ends[rows]].mean() >= .5)
        if (edge[:, ends[blur]] >= 239).any():
            found += ends[:blur]
    return found


def _torn_corner(ink, light, colored):
    """缝边的页角撕掉或折起时露出扫描底色，断口的灰影从缝边斜着连到页端。返回断口到页角的像素。"""
    length = ink.shape[1]
    rim = max(2, length // 300)
    span = min(5, 1 + length // 200)
    big = max(span, length // 100)
    corner = np.zeros_like(ink)
    drawn = light[ink]
    if not drawn.size or len(ink) <= 2 * big or length < 10 * big:
        return corner
    black = float(np.percentile(drawn, 5))
    from scipy import ndimage
    # 页端几行常有贯穿白边的扫描灰边，从它内侧看起。灰影沿缝、向页内都不过普通污点的几倍大。
    window = np.s_[:2 * big + span, rim:rim + 4 * big]
    for view, shade, tinted, out in ((ink, light, colored, corner),
                                     (ink[:, ::-1], light[:, ::-1], colored[:, ::-1], corner[:, ::-1])):
        part = view[window]
        labels, count = ndimage.label(part, structure=np.ones((3, 3)))
        boxes = ndimage.find_objects(labels)
        # 既贴着缝边又连到页端、比普通污点大的一块。完全落在窗口里，更大的可能是画面。
        near = [i for i, (d, a) in enumerate(boxes)
                if d.start < span and a.start == 0 and d.stop <= 2 * big and big < a.stop < part.shape[1]]
        if len(near) != 1:
            continue
        shadow = labels == near[0] + 1
        # 灰影比画面的墨淡。
        if (shade[window][shadow] <= black + 20).mean() > .12:
            continue
        stop = boxes[near[0]][1].stop
        # 断口到缝边的距离越靠近页端越大，起伏不超过 3 像素。画面里的灰块没有这种斜口。
        outer = len(part) - shadow[::-1, :stop].argmax(axis=0)
        if not shadow[:, :stop].any(axis=0).all() or (outer < np.maximum.accumulate(outer[::-1])[::-1] - 3).any():
            continue
        torn = np.zeros_like(part)
        torn[:, :stop] = np.arange(len(part))[:, None] < outer
        # 灰影和断口外露出的底色都没有彩色。
        if tinted[window][torn].any():
            continue
        # 断口外须是干净的纸，紧邻处除尘点外没有别的墨迹。
        ring = ndimage.binary_dilation(torn, np.ones((3, 3)), iterations=rim) & ~torn
        around = np.unique(labels[ring & part])
        if any(max(d.stop - d.start, a.stop - a.start) >= span for d, a in (boxes[k - 1] for k in around)):
            continue
        out[window] |= torn
        out[:outer[0], :rim] = True
    return corner


def _jpeg_paper_end(light, tint, cut):
    """JPEG 振铃可能让第一笔提前。只在一个压缩块内找白纸到画面的明显跳变。"""
    if light.shape[1] < 256:
        return cut
    # 很短的明暗渐变会在第三、四列就达到墨色阈值，不能把起始几列当成纸。
    drop = -np.diff(light[:4].mean(axis=1))
    if len(drop) == 3 and np.all((drop >= 3) & (drop <= 12)):
        return 0
    dark = (light[cut:cut+10] < 208).mean(axis=1) >= .25
    steps = np.flatnonzero(dark[:-1] & dark[1:])
    if not steps.size or not steps[0]:
        return cut
    edge = cut + int(steps[0])
    if edge < 2 or light[edge].std() < 18:
        return cut
    start = max(0, edge-8)
    paper = light[start:edge]
    color = tint[start:edge]
    if (paper[:-1].mean(axis=1).min() < 247 or paper[:-1].min() < 210
            or np.median(color, axis=1).max() > 6 or np.median(paper[-1]) < 242):
        return cut
    # 贴画面的最后一列可以是白纸与相邻列的混色，不能是一条独立的浅灰线。
    x, y = 255. - light[edge], 255. - paper[-1]
    marks = paper < 235
    if y.mean() > 8 or y.max() > 45:
        dx, dy = x-x.mean(), y-y.mean()
        cov = (dx*dy).mean()
        if cov < .65 * x.std() * y.std() or not .04 <= cov / (dx*dx).mean() <= .30:
            return cut
        marks[-1] = y - .4*x > 20
    # 仅放过短小噪点。与下一列颜色或亮度不符的连贯笔迹仍保留。
    marks |= color > tint[edge].astype(int) + 16
    if (y - .4*x).max() > 36 or marks.mean(axis=1).max() >= .04:
        return cut
    if marks.any():
        from scipy import ndimage
        labels, count = ndimage.label(marks, structure=np.ones((3, 3)))
        for a, b in ndimage.find_objects(labels, max_label=count):
            if max(a.stop-a.start, b.stop-b.start) >= 4:
                return cut
    return edge


def _ink_map(light, rgb, jpeg, rims):
    """纸面亮度、色差分开估计，避免把浅色彩印当成低对比度的灰纸。缝边不是白纸时返回 None。"""
    paper = np.median(light[0])
    if paper < 224 or np.ptp(np.median(rgb[0], axis=0)) > 8:
        return None
    red, green, blue = rgb.transpose(2, 0, 1)
    tint = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
    # 边缘亮度下分位数和色差的中位绝对偏差对零散尘点不敏感。
    contrast = min(28, max(16, 3 * (paper - np.percentile(light[0], 10))))
    base = np.median(tint[0])
    saturation = min(34, max(20 if jpeg else 10, base + 6 * np.median(np.abs(tint[0] - base))))
    ink = (light < paper - contrast) | (tint > saturation)
    for edge, length in rims.items():
        ink[:length, edge] = False
    return paper, contrast, tint, base, saturation, ink


def _paper_width(light, rgb, jpeg, rims, marks=None, limit=None):
    """返回原有宽度、跳过污点后的宽度和其中不靠齐边的宽度。marks 是两页互相印证的透印和装订孔，limit 是可裁上限。"""
    found = _ink_map(light, rgb, jpeg, rims)
    if found is None:
        return 0, 0, 0
    paper, contrast, tint, base, saturation, ink = found

    def settle(cut):
        if jpeg and paper >= 248:
            cut = _jpeg_paper_end(light, tint, cut)
        if not cut:
            return 0
        clean = cut
        if jpeg:
            # JPEG 色度抽样可能把深色画面的颜色带进相邻亮纸像素。只放过位置吻合的窄色晕。
            for edge in range(cut, min(cut+3, len(ink))):
                dark = (light[edge] < paper - 48) & (tint[edge] > 48)
                halo = (light[cut:edge] >= paper - 24) & (tint[cut:edge] <= 64) & dark
                if dark.mean() >= .02 and np.all(~ink[cut:edge] | halo):
                    cut, clean = edge, max(0, edge-2)
                    break
        # 连续偏离纸色通常是渐变画面，只有个别行偏离则可能是 JPEG 振铃。
        shifted = ((np.abs(light[:clean].mean(axis=1) - paper) > contrast / 2) |
                   (tint[:clean].mean(axis=1) > base + .7 * (saturation - base)))
        if np.any(shifted[:-1] & shifted[1:]):
            return 0
        return cut

    cut = _ink_start(ink)
    plain = settle(cut)

    def widen(more):
        # 跳过污点只能在原有结果上加宽，已确认的拼接重新核对时不会变窄。
        return max(plain, settle(more)) if more > cut else plain

    colored = tint > saturation
    clear = ink
    wider = _skip_specks(ink, cut, light, colored)
    if wider <= cut:
        wider = _grey_margin(ink, cut, light, colored)
    result = widen(wider)
    # 页端几行厚的扫描灰边不是画面，只在加宽时不计入。
    ends = _end_rims(light, rgb)
    if ends:
        ink = ink.copy()
        ink[:, ends] = False
    paired = marks is not None and bool(marks.any())
    if ends or paired:
        if paired:
            # 两页互相印证出这是扫描的白边时，缝边撕掉的页角也不是画面。
            ink = ink & ~_torn_corner(ink, light, colored)
        else:
            # 两页一起判断时，比普通污点大的灰团都要有对页印证。
            marks = np.zeros_like(ink)
        start = _ink_start(ink)
        more = _skip_specks(ink, start, light, colored, marks)
        if more <= start:
            more = _grey_margin(ink, start, light, colored, marks)
        more = widen(max(wider, more, _pale_margin(ink, start, light, colored, marks)))
        # 对页印证和页端灰边只用来多裁，单页已能越过的污点不会因此挡住。裁到可裁上限的不采用，
        # 以免退回原有宽度、反比单页的结果少裁。
        if limit is None or more < limit:
            result = max(result, more)
    rough = result
    # 许多笔画齐齐断在一条直线上时，线外是纸边，直接裁到这条线。
    edge = find_edge(clear, light, colored, paper)
    more = edge_cut(edge)
    if more > result and (limit is None or more < limit):
        result = max(result, widen(more))
    if result > plain:
        flush = edge_flush(edge, result)
        if limit is None or flush < limit:
            result = flush
    return plain, result, rough


_MAX_BANDS = 16
_MAX_SLOPE = 16


def _strip(page, vertical, first, limit):
    """接缝一侧的条带，行按距缝由近到远。"""
    w, h = page.size
    end = min(limit + 5, h if vertical else w)
    if vertical:
        box = (0, h-end, w, h) if first else (0, 0, w, end)
    else:
        box = (w-end, 0, w, h) if first else (0, 0, end, h)
    with page.crop(box) as edge:
        light = np.asarray(edge.convert("L"))
        rgb = np.asarray(edge)
    if not vertical:
        light, rgb = light.T, rgb.swapaxes(0, 1)
    if first:
        light, rgb = light[::-1], rgb[::-1]
    jpeg = page.format == "JPEG" or "jfif" in page.info
    return light, rgb, jpeg, _scan_rims(light, rgb)


def _margin(page, vertical, first, limit, strip=None, marks=None):
    """测量直边，再逐行测量剩下的窄条白纸。没有发现可靠画面边界时不直切。"""
    if limit <= 0:
        return 0, 0, 0, None
    light, rgb, jpeg, rims = strip or _strip(page, vertical, first, limit)
    cut, wider, rough = _paper_width(light, rgb, jpeg, rims, marks, limit)
    if cut >= limit:
        cut = cut if cut == limit else 0
        return cut, cut, cut, None
    # 斜边额外让出的部分比普通纸边更严格，不能包含画线、彩色或尘点。
    band = rgb[cut:min(limit, cut + _MAX_SLOPE)]
    blank = (band.min(axis=2) >= (239 if jpeg else 255)) & (np.ptp(band, axis=2) <= 8)
    for edge, length in rims.items():
        blank[:max(0, length - cut), edge] = True
    wider, rough = (more if more < limit else cut for more in (wider, rough))
    return cut, wider, rough, np.logical_and.accumulate(blank, axis=0).sum(axis=0)


def _sloped_seam(left, right):
    """两侧同长且斜边互补时，选择每一行都能安全缩短的宽度，绝不拉伸或挤压画面。"""
    if left is None or right is None or len(left) != len(right) or len(left) < 200:
        return 0, []
    # 单侧直切量已经抵达第一笔。两侧都没有明确的笔画时不猜测斜度。
    if left.min() or right.min():
        return 0, []
    extra = int((left + right).min())
    if not extra:
        return 0, []
    # 两边笔画应向相反的端点伸出。覆盖范围用整条带估算，斜度只看靠外半带，
    # 否则连续斜坡两边都会覆盖几乎整幅图，反而会被判作方向相同。
    tips = [np.flatnonzero(width * 2 < extra) for width in (left, right)]
    if (min(np.count_nonzero(width < extra) for width in (left, right)) < len(left) * .02
            or min(map(len, tips)) < 5
            or abs(np.median(tips[0]) - np.median(tips[1])) < len(left) / 3):
        return 0, []
    # 把额外裁量计入右页。遇到右页有笔画的行，改由左页让出同等白纸。
    # 每段都满足 q <= left 且 extra-q <= right，记录仅保存切线折点。
    bands = []
    start = q = 0
    while start < len(left):
        q = int(min(left[start], max(q, extra - right[start])))
        breaks = np.flatnonzero((left[start:] < q) | (right[start:] < extra - q))
        stop = start + int(breaks[0]) if breaks.size else len(left)
        if q:
            bands.append([start, stop, q])
            if len(bands) > _MAX_BANDS:
                return 0, []
        start = stop
    return extra, bands


def _blots(strip, old):
    """缝边白纸里可能是透印或装订孔的灰团：与画面不相连、无彩色、紧凑、不带孔、不太黑。
    同一团常断成几块，相距几像素的合成一团。返回标号图、候选编号、候选外框（深度计入
    已裁的宽度）、面积和条带大小。"""
    if strip is None:
        return None
    light, rgb, jpeg, rims = strip
    found = _ink_map(light, rgb, jpeg, rims)
    if found is None:
        return None
    paper, tint, saturation, ink = found[0], found[2], found[4], found[5]
    length = ink.shape[1]
    rim = max(2, length // 300)
    span = min(5, 1 + length // 200)
    big = max(span, length // 100)
    drawn = light[ink]
    if not drawn.size:
        return None
    black = float(np.percentile(drawn, 5))
    # 纸和墨相差不到 80 时分不清灰团和画面，不找。
    if paper - black < 80:
        return None
    # 画面从成片的深色墨迹开始。只比纸稍暗的纹理不算，否则画面起点会被提前。
    strong = ink & (light <= (paper + black) / 2)
    # 一列里一成长度都是深色墨迹，才算画面成片开始。
    rows = np.flatnonzero(np.count_nonzero(strong[:, rim:-rim], axis=1) >= .1 * length)
    if not rows.size:
        return None
    art = int(rows[0])
    # 只看画面成片开始之前的白边，稍向内多取一点，让贴近画面的灰团完整。
    reach = min(len(ink), art + big)
    from scipy import ndimage
    labels, count = ndimage.label(ink[:reach], structure=np.ones((3, 3)))
    # 白边里有几千块墨迹是网点或底纹，不找灰团。
    if not count or count > 4000:
        return None
    box = np.array([(d.start, d.stop, a.start, a.stop) for d, a in ndimage.find_objects(labels)])
    flat = labels.ravel()
    tinted = np.bincount(flat, (tint[:reach] > saturation).ravel(), count + 1)[1:]
    extent = np.maximum(box[:, 1] - box[:, 0], box[:, 3] - box[:, 2])
    # 单块不贴页端、无彩色，最多是普通污点的两倍大。
    piece = ((box[:, 1] < reach) & (box[:, 2] > 0) & (box[:, 3] < length)
             & (extent <= 2 * big) & (tinted == 0))
    mask = np.r_[False, piece][labels]
    # 相距两像素以内的碎块合成一团。
    groups, count = ndimage.label(ndimage.binary_dilation(mask, np.ones((5, 5))), structure=np.ones((3, 3)))
    groups[~mask] = 0
    objects = ndimage.find_objects(groups)
    index = np.array([i for i, o in enumerate(objects) if o is not None], int)
    if not index.size:
        return None
    box = np.array([(objects[i][0].start, objects[i][0].stop, objects[i][1].start, objects[i][1].stop)
                    for i in index])
    flat = groups.ravel()
    area = np.bincount(flat, minlength=count + 1)[1:][index]
    # 与最黑的墨相差不到 20 的算黑点。
    dark = np.bincount(flat, (light[:reach] <= black + 20).ravel(), count + 1)[1:][index] / area
    deep, along = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]
    extent = np.maximum(deep, along)
    # 整团在普通污点到两倍大之间，不细长，至少填满外框的 15%。装订孔可能透出对页而带
    # 几个黑点，但黑点不超过四分之一，不能像笔画那样黑。
    pick = ((box[:, 1] < reach) & (extent >= span) & (extent <= 2 * big) & (deep <= 2 * along)
            & (along <= 4 * deep) & (area >= .15 * deep * along) & (dark <= .25))
    # 带孔的像句号或数字，不算。
    for i in np.flatnonzero(pick):
        spot = groups[box[i, 0]:box[i, 1], box[i, 2]:box[i, 3]] == index[i] + 1
        filled = int(np.count_nonzero(ndimage.binary_fill_holes(spot)))
        if filled - area[i] >= max(9, .15 * filled):
            pick[i] = False
    index = index[pick]
    return groups, index, box[pick] + [old, old, 0, 0], area[pick], ink.shape


# 两页互相印证的灰团至少要有两对。
_SET_OFF = 2


def _one_to_one(near):
    """只取双方在容差内都只有对方的配对。网点之类成片的小点彼此混淆，不算对上。"""
    one = near & (near.sum(axis=1, keepdims=True) == 1) & (near.sum(axis=0, keepdims=True) == 1)
    return list(zip(*np.nonzero(one)))


def _set_off(strips, previous):
    """合页时夹在两页之间的污渍在对页同一位置各留一团灰印，装订孔也穿透两页，画面不会。
    深度、大小相近，且沿缝能按同一错位一一对上的灰团才算。至少两对，只有两对时错位和
    深度差都要几乎相同。返回两页各自的透印像素。"""
    found = [_blots(strip, old) for strip, old in zip(strips, previous)]
    # 候选上百团多半是网点或底纹，不配对。
    if any(f is None or not _SET_OFF <= len(f[1]) <= 300 for f in found):
        return [None, None]
    (la, ia, ba, aa, sa), (lb, ib, bb, ab, sb) = found
    na, nb = sa[1], sb[1]
    # 沿缝的配对容差随页长放宽，至少 4 像素。
    tol = max(4, min(na, nb) // 200)
    # 沿缝先按拼接时的居中放置，再允许自动对齐范围内的错位，两页扫描略斜时差值会缓慢漂移。
    whole = max(na, nb)
    ca = (ba[:, 2] + ba[:, 3]) / 2 + (whole - na) // 2
    cb = (bb[:, 2] + bb[:, 3]) / 2 + (whole - nb) // 2
    shift = ca[:, None] - cb
    overlap = np.minimum(ba[:, 1, None], bb[:, 1]) - np.maximum(ba[:, 0, None], bb[:, 0])
    deep = np.minimum((ba[:, 1] - ba[:, 0])[:, None], bb[:, 1] - bb[:, 0])
    # 深度范围至少重叠一半，面积相差不到三倍。
    alike = ((overlap >= .5 * deep) & (np.minimum(aa[:, None], ab) >= np.maximum(aa[:, None], ab) / 3)
             & (np.abs(shift) <= MAX_OFFSET + tol))
    if np.count_nonzero(alike) < _SET_OFF:
        return [None, None]
    pairs = []
    for s in sorted(range(-MAX_OFFSET, MAX_OFFSET + 1), key=abs):
        hits = _one_to_one(alike & (np.abs(shift - s) <= tol))
        if len(hits) > len(pairs):
            pairs = hits
    if len(pairs) < _SET_OFF:
        return [None, None]
    ra, rb = np.array(pairs).T
    depth_a, depth_b = (ba[:, 0] + ba[:, 1]) / 2, (bb[:, 0] + bb[:, 1]) / 2
    # 同一错位下各对之间错位和深度差的容差，至少 3 像素。
    close = max(3, min(na, nb) // 400)
    # 只有两对时，两对的错位和深度差都要在半个容差内。
    if len(pairs) < 3 and (np.ptp(shift[ra, rb]) > close / 2
                           or np.ptp(depth_a[ra] - depth_b[rb]) > close / 2):
        return [None, None]
    # 已对上的灰团给出沿缝各处的错位和深度差。其余灰团在预计位置附近找到对应即可，
    # 一侧压得较淡时两团大小可以不同。
    order = np.argsort(ca[ra])
    where = ca[ra][order]
    expect = np.interp(ca, where, shift[ra, rb][order])
    sink = np.interp(ca, where, (depth_a[ra] - depth_b[rb])[order])
    extra = ((np.abs(shift - expect[:, None]) <= close)
             & (np.abs(depth_a[:, None] - depth_b - sink[:, None]) <= close))
    extra[ra] = False
    extra[:, rb] = False
    pairs += _one_to_one(extra)
    marks = []
    for labels, index, used, shape in ((la, ia, [a for a, _ in pairs], sa), (lb, ib, [b for _, b in pairs], sb)):
        mask = np.zeros(shape, bool)
        mask[:len(labels)] = np.isin(labels, index[used] + 1)
        marks.append(mask)
    return marks


def _measure_edges(pages, vertical, previous=(0, 0), level=False):
    """返回原有裁量、斜缝、跳过白边污点后的直切量，以及其中不靠画面齐边的直切量。level 表示两页已摆正。"""
    result, wider, rough, runs = [], [], [], []
    limits = [_limit(page.size[int(vertical)] + old) - old for page, old in zip(pages, previous)]
    strips = [_strip(page, vertical, i == 0, limit) if limit > 0 else None
              for i, (page, limit) in enumerate(zip(pages, limits))]
    marks = _set_off(strips, previous)
    for i, (page, old, limit) in enumerate(zip(pages, previous, limits)):
        amount, more, less, remaining = _margin(page, vertical, i == 0, limit, strips[i], marks[i])
        result.append(old + amount)
        wider.append(old + more)
        rough.append(old + less)
        runs.append(remaining)
    extra, bands = _sloped_seam(*runs) if all(result) else (0, [])
    if level and sum(result) + extra <= sum(wider):
        # 摆正后齐边与接缝平行，直裁能裁得更多时不必再分段。
        extra, bands = 0, []
    result[1] += extra
    return result, bands, wider, rough


def _plan(pages, vertical, previous=(0, 0)):
    # 斜缝只按原有直边判断，跳过污点不改变斜缝裁量。
    result, bands, wider, _ = _measure_edges(pages, vertical, previous)
    return (result, bands) if bands else (wider, bands)


def _detect(pages, vertical, previous=(0, 0)):
    return _plan(pages, vertical, previous)[0]


def _cut_edge(page, vertical, first):
    """画面齐边的深度（取最浅处）、它相对接缝斜了多少像素，以及是不是整幅画面都断在这里。
    找不到齐边或齐边是画格边框时深度为 None，不必摆正时斜度为 0。"""
    limit = _limit(page.size[int(vertical)])
    light, rgb, jpeg, rims = _strip(page, vertical, first, limit)
    found = _ink_map(light, rgb, jpeg, rims)
    if found is None:
        return None, 0, False
    paper, _, tint, _, saturation, ink = found
    edge = find_edge(ink, light, tint > saturation, paper)
    lean = edge_lean(edge)
    depth = float(edge.depth.min()) if edge and not edge.framed else None
    return depth, lean if abs(lean) <= limit else 0, bool(edge and edge.sliced)


def _cut_edges(pages, vertical):
    """两页齐边的深度和斜度。没有整幅画面的齐边时深度为 None。"""
    found = [_cut_edge(page, vertical, i == 0) for i, page in enumerate(pages)]
    # 留白多的一页断口少，单看它拿不准。另一页确是整幅画面被切断时，两页多半是同一幅跨页，也认它的齐边。
    sure = any(sliced for *_, sliced in found)
    return [depth if sure else None for depth, *_ in found], [lean for _, lean, _ in found]


def _straighten(pages, vertical, leans):
    """按齐边摆正两页，没有斜边的一页原样返回。"""
    return [lean_page(page, vertical, i == 0, lean) if lean else page
            for i, (page, lean) in enumerate(zip(pages, leans))]


def _find_trim(pages, vertical, level=False):
    """取可裁上限，沿用旧白边优先级，已入队的斜边参数不会改变。level 表示两页已摆正。
    返回裁量、分段、是否黑边，以及不靠画面齐边时的裁量。"""
    trim, bands, wider, rough = _measure_edges(pages, vertical, level=level)
    if bands:
        return trim, bands, False, trim
    least = 0
    if not any(trim):
        # 两侧的弱证据互相印证时才成立，先于只看单侧的清理。
        if faded_edges(pages, vertical):
            least = 1
        else:
            black = black_edges(pages, vertical)
            if any(black):
                return black, [], True, black
    # 跳过污点后的裁量与原有结果各自再清理纸边，取较宽者，保证不比原来少裁。
    clean, loose = [], []
    for i, (page, *cuts) in enumerate(zip(pages, trim, wider, rough)):
        rim = {cut: clear_rim(page, vertical, i == 0, cut) for cut in set(cuts)}
        old, cut, less = (rim[cut] for cut in cuts)
        clean.append(max(least, old, cut))
        loose.append(max(least, old, less))
    return clean, [], False, loose


def _join_edges(pages, vertical, level=False):
    """返回裁量、分段和是否黑边。"""
    return _find_trim(pages, vertical, level)[:3]


def cross_layout(first, second, offset=0):
    """沿接缝方向先居中，再移动第二页。返回包围两页的长度及各自起点。"""
    _check_offset(offset)
    length = max(first, second)
    a, b = (length-first)//2, (length-second)//2 + offset
    start = min(a, b)
    return max(a+first, b+second) - start, a - start, b - start


def layout(sizes, angles, vertical, trim=(0, 0), *, gap=0, offset=0):
    """返回画布尺寸和两张图的半开裁切框。以旋转后的原始像素计，框内不含间距。"""
    _check_gap(gap)
    (aw, ah), (bw, bh) = [size[::-1] if angle in (90, 270) else size
                           for size, angle in zip(sizes, angles)]
    if (trim[0] > _limit(ah if vertical else aw) or trim[1] > _limit(bh if vertical else bw)):
        raise ValueError("接缝去白边宽度超出范围")
    if vertical:
        ah -= trim[0]
        bh -= trim[1]
        w, ax, bx = cross_layout(aw, bw, offset)
        h, ay, by = ah + gap + bh, 0, ah + gap
    else:
        aw -= trim[0]
        bw -= trim[1]
        h, ay, by = cross_layout(ah, bh, offset)
        w, ax, bx = aw + gap + bw, 0, aw + gap
    return [w, h], [[ax, ay, ax+aw, ay+ah], [bx, by, bx+bw, by+bh]]


def check_details(details, first):
    """从操作记录恢复前核对像素边界，拒绝损坏的记录。"""
    validate({k: details[k] for k in _REQUIRED | _OPTIONAL if k in details}, recorded=True)
    sizes = details.get("sizes")
    positions = details.get("positions")
    if (not isinstance(sizes, list) or len(sizes) != 2
            or any(not isinstance(size, list) or len(size) != 2 or
                   any(type(n) is not int or n <= 0 for n in size) for size in sizes)
            or not isinstance(positions, list) or len(positions) != 2
            or any(type(n) is not int or n < 1 for n in positions)
            or abs(positions[0]-positions[1]) != 1
            or details["names"][positions.index(min(positions))] != first or details.get("retained") != first):
        raise ValueError("拼接记录的来源或尺寸无效")
    trim = details.get("trim", [0, 0])
    if "black_edge" in details and (details["black_edge"] is not True or not any(trim) or "seam" in details):
        raise ValueError("拼接记录的接缝边色无效")
    offset = details.get("offset", 0)
    size, boxes = layout(sizes, details["angles"], details["vertical"], trim,
                         gap=details.get("gap", 0), offset=offset)
    axis = int(details["vertical"])
    for box, cut, lean in zip(boxes, trim, details.get("lean", (0, 0))):
        width, length = box[2+axis] - box[axis] + cut, box[3-axis] - box[1-axis]
        if abs(lean) > min(length * MAX_TILT + 1, _limit(width)):
            raise ValueError("拼接记录的摆正幅度无效")
    if any(w*h > MAX_PIXELS for w,h in sizes):
        raise ValueError("拼接记录中的原图尺寸超出限制")
    if size != details.get("output_size") or boxes != details.get("boxes") or size[0]*size[1] > MAX_PIXELS:
        raise ValueError("拼接记录的页面位置无效")
    if "seam" in details:
        bands = details["seam"]
        axis = int(details["vertical"])
        length = size[1-axis]
        width = boxes[0][2+axis] + trim[0]
        cap = min(_MAX_SLOPE, trim[1], _limit(width) - trim[0])
        if (offset or type(bands) is not list or not 1 <= len(bands) <= _MAX_BANDS
                or not all(trim) or length < 200
                or any(box[3-axis] - box[1-axis] != length for box in boxes)):
            raise ValueError("拼接记录的接缝尺寸无效")
        end = 0
        for band in bands:
            if (type(band) is not list or len(band) != 3 or any(type(n) is not int for n in band)
                    or not end <= band[0] < band[1] <= length or not 1 <= band[2] <= cap):
                raise ValueError("拼接记录的接缝位置无效")
            end = band[1]


def validate_trim(details, trim):
    check_details(details, details["retained"])
    if details.get("gap"):
        raise ValueError("此拼接已保留指定间距，不能再次去白边")
    previous = details.get("trim", [0, 0])
    if _trim_pair(trim) == previous or details.get("seam") or any(a < b for a, b in zip(trim, previous)):
        raise ValueError("接缝处未检测到可安全去除的白边")
    layout(details["sizes"], details["angles"], details["vertical"], trim, offset=details.get("offset", 0))


def _seam_box(vertical, split, start, stop, shift):
    return ((start, split-shift, stop, split) if vertical
            else (split-shift, start, split, stop))


def restore_part(merged, details, index):
    """按框裁出原页，跳过新增间距，补回已去的边后逆转。"""
    amount = details.get("trim", (0, 0))[index]
    dx, dy = (0, amount) if details["vertical"] else (amount, 0)
    with ExitStack() as stack:
        page = stack.enter_context(merged.crop(details["boxes"][index]))
        if amount:
            color = "black" if details.get("black_edge") else "white"
            padded = stack.enter_context(Image.new("RGB", (page.width+dx, page.height+dy), color))
            padded.paste(page, (dx, dy) if index else (0, 0))
            page = padded
        vertical = details["vertical"]
        split = details["boxes"][1][int(vertical)]
        for band in details.get("seam", ()):
            # 基准缝左侧的这段属于右页。还原左页时补白，右页时取回原来的有效像素。
            if index:
                with merged.crop(_seam_box(vertical, split, *band)) as strip:
                    page.paste(strip, _seam_box(vertical, amount, *band))
            else:
                page.paste("white", _seam_box(vertical, split-details.get("gap", 0), *band))
        lean = details.get("lean", (0, 0))[index]
        if lean:
            page = stack.enter_context(lean_page(page, vertical, index == 0, lean, undo=True))
        return page.rotate(details["angles"][index], expand=True)


def _read_pair(z, spec, stack):
    images = []
    formats = {}
    sizes = []
    for name, angle in zip(spec["names"], spec["angles"]):
        data = z.read(name)
        with Image.open(BytesIO(data)) as header:
            formats[name] = header.format
            if header.mode == "I;16":
                raise ValueError("暂不支持拼接 16 位图片，以免降低位深")
        with prepare_image(data) as image:
            sizes.append(list(image.size))
            images.append(stack.enter_context(image.rotate(-angle, expand=True)))
    if "lean" in spec:
        # 排队预览与写回都从原页重新测量，原书或算法变过就不按旧的幅度搬动画面。
        _, leans = _cut_edges(images, spec["vertical"])
        if leans != spec["lean"]:
            raise ValueError("接缝摆正幅度与预览不一致，请重新预览")
        images = _straighten(images, spec["vertical"], spec["lean"])
    return images, sizes, formats


def _assemble(images, vertical, trim, bands=(), *, gap=0, gap_color="black", offset=0):
    # 分段让给右页的像素都取自第二页裁掉的那条。再次去白边时第一页可能已裁够，这次的裁量可以是 0。
    if gap_color not in ("black", "white") or any(band[2] > trim[1] for band in bands):
        raise ValueError("拼接间距或填色无效")
    if bands and offset:
        raise ValueError("分段接缝不支持偏移")
    size, boxes = layout([im.size for im in images], (0, 0), vertical, trim, gap=gap, offset=offset)
    if size[0]*size[1] > MAX_PIXELS:
        raise ValueError("拼接后像素超过单页上限，保留原书")
    joined = Image.new("RGB", tuple(size), "white")
    for i, (page, box, amount) in enumerate(zip(images, boxes, trim)):
        if not amount:
            joined.paste(page, tuple(box))
            continue
        bounds = [0, 0, page.width, page.height]
        if i == 0:
            bounds[2 + int(vertical)] -= amount
        else:
            bounds[int(vertical)] += amount
        with page.crop(bounds) as visible:
            joined.paste(visible, tuple(box))
    split = boxes[1][int(vertical)]
    if gap:
        # 间距只填在两张图之间，较短页居中留下的上下（左右）补白不染色。
        joined.paste(gap_color, _seam_box(vertical, split, 0, size[1-int(vertical)], gap))
    for band in bands:
        # 斜边把一段有效画面交给右页，实色间距也必须跟着切线移动。
        if gap:
            start, stop, shift = band
            joined.paste(gap_color, _seam_box(vertical, split-shift, start, stop, gap))
        with images[1].crop(_seam_box(vertical, trim[1], *band)) as strip:
            joined.paste(strip, _seam_box(vertical, split, *band))
    return joined, boxes


def _encode(joined, fmt):
    with BytesIO() as output:
        options = {"JPEG": dict(quality=98, subsampling=0), "WEBP": dict(lossless=True, exact=True)}
        joined.save(output, format=fmt, **options.get(fmt, {}))
        result = output.getvalue()
    if len(result) > MAX_ITEM:
        raise ValueError("拼接后的图片过大，保留原书")
    with _open(result) as check:
        if check.format != fmt or check.size != joined.size or check.getexif().get(274, 1) != 1:
            raise ValueError("拼接后的格式、尺寸或方向校验失败")
    return result


def straight_limit(trim, bands):
    """完整斜缝把额外裁量算在第二页。直裁须保留第一侧让给第二侧的最大宽度。"""
    return [trim[0], trim[1] - max((band[2] for band in bands or ()), default=0)]


def _manual_trim(spec):
    return "trim" in spec.get("tuning", ())


def _checked_edges(images, vertical, trim, manual=False, level=False):
    """排队预览与写回使用相同的边界。只核对选定裁量，不再调整用户选好的间距。"""
    if not any(trim):
        return [], False
    detected, bands, black = _join_edges(images, vertical, level)
    if manual:
        # 用户看着预览定的裁量不受检测结果约束，一律直裁，只由 layout 核对四分之一上限。
        return [], black
    if trim == detected:
        return bands, black
    if any(t > cap for t, cap in zip(trim, straight_limit(detected, bands))):
        raise ValueError("接缝裁量与预览不一致，请重新预览")
    return [], black


def _compose(z, first, spec):
    with ExitStack() as stack:
        images, sizes, formats = _read_pair(z, spec, stack)
        trim = spec.get("trim", [0, 0])
        bands, black = _checked_edges(images, spec["vertical"], trim, _manual_trim(spec), "lean" in spec)
        joined, boxes = _assemble(images, spec["vertical"], trim, bands, offset=spec.get("offset", 0),
                                  gap=spec.get("gap", 0), gap_color=spec.get("gap_color", "black"))
        with joined:
            return _encode(joined, formats[first]), *joined.size, sizes, boxes, bands, black


class BookChanged(ValueError):
    """预览所依据的原书已被改写，这个版本的拼接不能再提交。"""


def preview_join(path, spec, max_side=2200, *, loaded=None):
    """返回全裁预览及可裁上限。仅在本次预览附带原缝、自动调距缩略图和建议。
    spec 带 trim 时按指定裁量直裁，不检测白边，只重新对齐和调距。

    两页读进内存后调用 loaded。之后不再打开原书，调用方可以先放开书锁。
    """
    from .ledger import stamp

    validate(spec)
    # 每次都从原页重新测量要不要摆正，不沿用上一次预览的幅度。
    spec = {k: v for k, v in spec.items() if k != "lean"}
    path = Path(path)
    if path.suffix.lower() not in PACKAGES or stamp(path) != spec["stamp"]:
        raise BookChanged("原书已变化，请重新打开前后页")
    with ExitStack() as stack:
        with ZipFile(path) as z:
            _members(z, path.suffix.lower() == ".epub")
            images, _, _ = _read_pair(z, spec, stack)
        if stamp(path) != spec["stamp"]:
            raise BookChanged("预览期间原书已变化，请重新打开前后页")
        if loaded:
            loaded()
        return _fit_join(images, spec, max_side)


def _levelled(pages, vertical, leans, edges, found):
    """摆正是否让白边裁得更干净。found 是摆正后的裁量，edges 是齐边深度。"""
    trim, bands, black = found[:3]
    if black or not any(trim):
        return False
    if not bands and all(cut >= edge - _NEAR_EDGE for cut, edge, lean in zip(trim, edges, leans) if lean):
        return True
    # 没裁到齐边，说明线外有东西挡着，或这条斜线没认准。摆正本身平均每侧多去掉一半斜度的白纸，
    # 连同裁量合计仍不如原页裁得多时，保留原页。
    return sum(trim) + sum(map(abs, leans)) / 2 >= sum(_join_edges(pages, vertical)[0])


def _fit_join(images, spec, max_side):
    """按内存中的两页找出裁边、位移和间距，合成各种缩略图。"""
    vertical = spec["vertical"]
    given = list(spec["trim"]) if "trim" in spec else None
    # 画面齐边是斜的就先摆正，裁边、位移和间距都按摆正后的画面算。不裁边时保留原页。
    pages = images
    edges, lean = _cut_edges(pages, vertical)
    found = None
    if any(lean):
        images = _straighten(pages, vertical, lean)
        # 手动裁边时也按自动裁量决定要不要摆正，调裁量时画面不会忽斜忽正。
        if given is None or any(given):
            found = _find_trim(images, vertical, True)
        if found and not _levelled(pages, vertical, lean, edges, found):
            found = None
        if not found:
            images, lean = pages, [0, 0]
    if given is not None:
        trim, bands, black, rough = given, [], False, given
    else:
        trim, bands, black, rough = found or _find_trim(pages, vertical)
    sizes = [im.size for im in images]
    axis = int(vertical)
    base_trim = any(trim) and not black
    base = trim if base_trim else [0, 0]

    def thumbnail(source, cuts, seam, offset, **extra):
        with _assemble(source, vertical, cuts, seam, offset=offset, **extra)[0] as joined:
            size = joined.size
            joined.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if offset:
                joined.info["offset"] = offset
            return joined.copy(), size

    def alternate(source, cuts, offset):
        (w, h), boxes = layout(sizes, [0, 0], vertical, cuts, offset=offset)
        if w*h <= MAX_PIXELS:
            return thumbnail(source, cuts, (), offset)[0]
        # 未裁时可能超限。按原布局直接绘制缩略图，不分配原尺寸画布或丢掉偏移。
        scale = min(max_side / max(w, h), (MAX_PIXELS / (w*h)) ** .5)
        out = Image.new("RGB", (max(1, int(w*scale)), max(1, int(h*scale))), "white")
        for i, (page, box) in enumerate(zip(source, boxes)):
            x, y, r, b = (int(n*scale) for n in box)
            bounds = [0, 0, *page.size]
            if i == 0:
                bounds[axis + 2] -= cuts[0]
            else:
                bounds[axis] = cuts[1]
            with page.resize((max(1, r-x), max(1, b-y)), Image.Resampling.LANCZOS, box=bounds) as part:
                out.paste(part, (x, y))
        if offset:
            out.info["offset"] = offset
        return out

    guess = offset = spec.get("offset", 0)
    w, h = layout(sizes, [0, 0], vertical, offset=offset)[0]
    eager = w*h <= _EAGER_PIXELS

    def start(job, *args, **extra):
        """返回取结果的函数。图不大时立即在后台合成，图很大时等取结果时才逐一合成。"""
        return _SHRINK.submit(job, *args, **extra).result if eager else partial(job, *args, **extra)

    def views(offset):
        # 全裁图和未裁图只随位移变化，与间距无关。未裁图用原页，摆正过的另备一张，供手动裁边时立即显示。
        return (start(thumbnail, images, trim, bands, offset),
                start(alternate, pages, [0, 0], offset) if any(trim) else None,
                start(alternate, images, [0, 0], offset) if any(lean) else None)

    # 多数拼接最后都不移位。先按居中合成，与下面的计算同时进行，真要移位时再重做。
    ready = views(offset)
    # 齐边外露着白纸，说明扫描没有丢掉这一页的装订边。两页都是，裁到齐边后多半直接贴合即可。
    # 画面一直印到扫描边缘时看不出丢没丢，仍按原来的方法找。只为个别笔尖留下几像素时也算裁到了。
    paper = [edge is not None and edge >= _NEAR_EDGE and edge - cut <= max(_NEAR_EDGE, edge / 6)
             for edge, cut in zip(edges, trim)]
    complete = any(paper) and None not in edges
    # 只有一页露着白纸时，齐边还须改变裁量或摆正画面，才足以断定没有缺条。
    whole = all(paper) or complete and (any(lean) or trim != rough)
    # 横拼才把位移和间距放在一起估计，用户定好位移时不再改。
    free = not (bands or black or vertical or "offset" in spec)

    def room(offset):
        """错开 offset 后还能加多宽的间距，像素已经超限时为负。"""
        size, _ = layout(sizes, [0, 0], vertical, base, offset=offset)
        return MAX_PIXELS // size[1-axis] - size[axis]

    def estimate(cuts, offset):
        """按裁量 cuts 处的画面估计建议裁量、位移和间距。"""
        fallback_gap = 0
        if not bands and "offset" not in spec:
            offset, fallback_gap = choose_alignment(images, vertical, cuts)
            if offset and room(offset) < 0:
                # 自动建议不能让原本可用的拼接越过像素上限。
                offset, fallback_gap = 0, 0
        limit = max(0, min(MAX_GAP, room(offset)))
        suggested, gap = choose_spacing(images, vertical, cuts, bands, black=black, max_gap=limit, offset=offset,
                                        fallback_gap=fallback_gap)
        if free:
            # 联合估计只在有把握时改写，移动后仍须满足像素上限。
            joint = choose_joint(images, vertical, cuts, (offset, gap), limit, whole)
            if joint and complete and 0 < joint[1] <= _SLIM_GAP:
                # 看得出没有缺条，窄缝多半是位移没找准时凑出来的。附近有贴合的峰值就用它。
                shift = choose_flush(images, vertical, cuts, guess=joint[0])
                joint = joint[0] if shift is None else shift, 0
            if joint and joint[1] <= room(joint[0]):
                offset, gap = joint
        return suggested, offset, gap

    if "offset" in spec and offset and room(offset) < 0:
        raise ValueError("拼接后像素超过单页上限，保留原书")
    flush = None
    if free and all(paper):
        # 手动裁进画面时缝上缺了一条，两边不再对得上。先在齐边处量位移，量不出再按实际裁量找。
        edge = [min(cut, round(depth)) for cut, depth in zip(trim, edges)]
        if sum(trim) - sum(edge) > _OVERCUT:
            flush = choose_flush(images, vertical, edge)
        if flush is None:
            flush = choose_flush(images, vertical, trim)
    if flush is not None:
        suggested, offset, gap = list(trim), flush if room(flush) >= 0 else 0, 0
    else:
        suggested, offset, gap = estimate(trim, offset)
        extra = sum(trim) - sum(rough)
        if not (bands or black) and 0 < extra <= 2 * _SLIM_GAP:
            # 按齐边多裁一点不该让结论翻转。按原裁量再估计一遍，从间距里扣掉多裁的部分，相差明显时以它为准。
            # 摆正搬动过画面，只用来核对新冒出来的黑缝。
            _, shift, less = estimate(rough, guess)
            less = max(0, less - extra)
            if any(lean):
                gap = gap if less else 0
            elif abs(less - gap) >= _NEAR_EDGE or not offset and abs(shift) > _OVERCUT:
                offset, gap = shift, less

    if offset != guess:
        ready = views(offset)
    color = "black"
    spaced = start(thumbnail, images, base, bands, offset, gap=gap, gap_color=color) if gap else None
    whole, uncut, level = ready
    preview, size = whole()
    preview.info["prefer_trim"] = any(suggested)
    if given is not None:
        preview.info["given_trim"] = True
    if base_trim:
        preview.info["base_trim"] = True
    if level:
        preview.info.update(lean=lean, level=level())
    if gap:
        preview.info.update(gap=gap, gap_color=color, spaced=spaced()[0])
    if uncut:
        preview.info["untrimmed"] = uncut()
        if not base_trim and any(suggested) and suggested != trim:
            preview.info["adjusted"] = alternate(images, suggested, offset)
            preview.info["suggested_trim"] = suggested
    if bands:
        preview.info["seam"] = bands
    return preview, size, trim


def _trimmed(merged, details, requested=None):
    """用历史裁切框排除原有居中补白，沿原接缝检测，不重排两页。"""
    if list(merged.size) != details["output_size"]:
        raise ValueError("当前图片尺寸与拼接记录不一致")
    if details.get("gap"):
        raise ValueError("此拼接已保留指定间距，不能再次去白边")
    if details.get("black_edge"):
        raise ValueError("此拼接已调整黑边，不能重复去白边")
    if details.get("seam"):
        # 已按轮廓处理过的接缝两侧不再是独立矩形，不能再次按直线拆分裁切。
        raise ValueError("接缝处未检测到可安全去除的白边")
    vertical = details["vertical"]
    previous = details.get("trim", [0, 0])
    with ExitStack() as stack:
        pages = [stack.enter_context(merged.crop(box)) for box in details["boxes"]]
        trim, bands = _plan(pages, vertical, previous)
        offset = details.get("offset", 0)
        if offset and bands:
            # 错位的两页不再逐行互补，只能裁掉各页独立的直边。
            trim, bands = straight_limit(trim, bands), []
        validate_trim(details, trim)
        if requested is not None and requested != trim:
            raise ValueError("接缝白边与预览不一致，请重新预览")
        joined, boxes = _assemble(pages, vertical, [a-b for a, b in zip(trim, previous)], bands, offset=offset)
        updated = dict(details, boxes=boxes, output_size=list(joined.size), trim=trim)
        if bands:
            updated["seam"] = bands
        return joined, updated


def preview_trim(row, max_side=2200):
    from .history import _question_file
    from .viewer import read_page

    if (not row["join_info"] or row["other_book"] or row["absorbed"]
            or row["current_total"] not in (0, 90, 180, 270)):
        raise ValueError("原书版本或拼接记录已变化，无法去白边")
    details = json.loads(row["join_info"])
    check_details(details, row["name"])
    with ExitStack() as stack:
        merged = stack.enter_context(read_page(_question_file(row), row["name"], max_side=MAX_PIXELS))
        if row["current_total"]:
            merged = stack.enter_context(merged.rotate(row["current_total"], expand=True))
        joined, updated = _trimmed(merged, details)
        stack.callback(joined.close)
        size = joined.size
        joined.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        _question_file(row)
        if "seam" in updated:
            joined.info["seam"] = updated["seam"]
        if updated.get("offset"):
            joined.info["offset"] = updated["offset"]
        return joined.copy(), size, updated["trim"]


def _comic_info(z, count, sizes, *, remove=True):
    """ComicInfo 页索引从 0 开始。仅改写已有的页数、索引和拼接页尺寸。"""
    edits = {}
    deleted = sorted(i + 1 for i in sizes) if remove else []
    for name in z.namelist():
        if name.casefold() != "comicinfo.xml":
            continue
        if z.getinfo(name).file_size > 4*1024**2:
            raise ValueError("ComicInfo.xml 过大，保留原书")
        raw = z.read(name)
        if b"<!DOCTYPE" in raw.upper():
            raise ValueError("暂不支持带文档类型声明的 ComicInfo.xml")
        root = ET.fromstring(raw, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
        if root.tag.split("}")[-1] != "ComicInfo":
            raise ValueError("ComicInfo.xml 格式有误")
        total = root.find("./{*}PageCount")
        if remove and total is not None:
            total.text = str(count - len(deleted))
        pages = root.find("./{*}Pages")
        if pages is not None:
            for page in pages.findall("./{*}Page"):
                n = int(page.get("Image", "-1"))
                if not 0 <= n < count:
                    raise ValueError("ComicInfo.xml 页索引无效")
                earlier = bisect_left(deleted, n)
                if earlier < len(deleted) and deleted[earlier] == n:
                    pages.remove(page)
                    continue
                if earlier:
                    page.set("Image", str(n - earlier))
                if n in sizes:
                    w, h, size = sizes[n]
                    for attr, value in (("ImageWidth", w), ("ImageHeight", h), ("ImageSize", size),
                                        ("DoublePage", "true" if w > h else "false")):
                        if attr in page.attrib:
                            page.set(attr, str(value))
        if (remove and total is not None) or pages is not None:
            edits[name] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return edits


class _JoinedPages(Mapping):
    """按需交给打包器。大批次只在工作目录临时周转编码结果，不把整卷图像留在内存。"""

    def __init__(self, stream):
        self.stream = stream
        self.index = {}

    def add(self, name, data):
        self.index[name] = (self.stream.tell(), len(data), sha256(data).digest())
        self.stream.write(data)

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        return iter(self.index)

    def __contains__(self, name):
        return name in self.index

    def __getitem__(self, name):
        offset, length, expected = self.index[name]
        self.stream.seek(offset)
        data = self.stream.read(length)
        if sha256(data).digest() != expected:
            raise ValueError(f"拼接图临时数据校验失败，{name}")
        return data


def render_join(source: Path, destination: Path, spec):
    return render_joins(source, destination, [spec])[0]


def render_joins(source: Path, destination: Path, specs):
    """同一版本的所有拼接共用原始阅读顺序，各保留较早的页名，按用户选定的角度和布局合成。"""
    if not specs:
        raise ValueError("没有待拼接的页面")
    used = set()
    for spec in specs:
        validate(spec)
        if spec["stamp"] != specs[0]["stamp"] or used.intersection(spec["names"]):
            raise ValueError("同批拼接不能包含不同版本或重复页面")
        used.update(spec["names"])
    suffix = source.suffix.lower()
    if suffix not in PACKAGES or destination.exists() and destination.samefile(source):
        raise ValueError("拼接需要将整本漫画写入独立临时文件")
    epub = suffix == ".epub"
    results, sizes_by_index = [], {}
    with ZipFile(source) as z, SpooledTemporaryFile(max_size=32 * 1024**2, dir=destination.parent) as stream:
        images = _JoinedPages(stream)
        order = _order(z, epub)
        counts = Counter(order)
        positions = {name: i for i, name in enumerate(order)}
        for spec in specs:
            pair = "、".join(spec["names"])
            if any(counts[name] != 1 for name in spec["names"]):
                raise ValueError(f"两页不在正文中或出现多次，请刷新后重试，{pair}")
            start, end = sorted(positions[name] for name in spec["names"])
            if end != start + 1:
                raise ValueError(f"只允许拼接阅读顺序中相邻的两页，{pair}")
            first, second = order[start], order[end]
            try:
                result, w, h, sizes, boxes, bands, black = _compose(z, first, spec)
            except ValueError as exc:
                raise ValueError(f"{pair} 拼接失败，{exc}") from exc
            sizes_by_index[start] = (w, h, len(result))
            images.add(first, result)
            del result
            details = dict(spec, positions=[positions[name]+1 for name in spec["names"]],
                           sizes=sizes, boxes=boxes, output_size=[w, h], retained=first)
            if bands:
                details["seam"] = bands
            if black:
                details["black_edge"] = True
            check_details(details, first)
            results.append((first, second, details))
        dropped = {second for _, second, _ in results}
        if epub:
            from .spread_epub import epub_join_plan
            edits, removed = epub_join_plan(z, [(a, b, *d["output_size"]) for a, b, d in results])
            if removed.intersection(order) != dropped:
                raise ValueError("EPUB 拼接清单与所选页面不符")
        else:
            edits = _comic_info(z, len(order), sizes_by_index)
            removed = dropped
        _write_package(source, destination, {}, images, metadata=edits, removed=removed)
    with ZipFile(destination) as saved:
        if _order(saved, epub) != [name for name in order if name not in dropped]:
            raise ValueError("拼接后阅读顺序异常，保留原书")
    return results


def render_trim(source, destination, details, current_total, trim):
    """仅替换已拼接结果及对应排版尺寸，不再删除任何页。"""
    validate_trim(details, trim)
    name = details["retained"]
    suffix = source.suffix.lower()
    if (suffix not in PACKAGES or destination.exists() and destination.samefile(source)
            or current_total not in (0, 90, 180, 270)):
        raise ValueError("去白边需要有效方向并写入独立临时文件")
    epub = suffix == ".epub"
    with ZipFile(source) as z, ExitStack() as stack:
        order = _order(z, epub)
        if order.count(name) != 1:
            raise ValueError("未找到唯一的已拼接页，保留原书")
        data = z.read(name)
        with Image.open(BytesIO(data)) as header:
            fmt = header.format
            if header.mode == "I;16":
                raise ValueError("暂不支持 16 位图片去白边")
        merged = stack.enter_context(prepare_image(data))
        if current_total:
            merged = stack.enter_context(merged.rotate(current_total, expand=True))
        result, updated = _trimmed(merged, details, trim)
        stack.callback(result.close)
        check_details(updated, name)
        if current_total:
            result = stack.enter_context(result.rotate(-current_total, expand=True))
        encoded = _encode(result, fmt)
        if epub:
            from .spread_epub import resize_plan
            edits = resize_plan(z, name, *result.size)
        else:
            edits = _comic_info(z, len(order), {order.index(name): (*result.size, len(encoded))}, remove=False)
    _write_package(source, destination, {}, {name: encoded}, metadata=edits)
    with ZipFile(destination) as saved:
        if _order(saved, epub) != order:
            raise ValueError("去白边后阅读顺序异常，保留原书")
    return updated
