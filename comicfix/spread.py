"""手动拼接。按正文核对两张原图，再用整页像素构建一张新图。"""

from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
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
from .seam_fit import MAX_OFFSET, choose_alignment, choose_spacing
from .seam_joint import choose_joint
from .seam_rim import black_edges, clear_rim, faded_edges
from .viewer import _natural, _picture_names, _spine


MAX_GAP = 96
# 手调位移上限（原图像素）。自动推荐只在 ±MAX_OFFSET 内搜索。
MAX_SHIFT = 300
# 间距、平移的推荐算法独立于单页转向模型。改变推荐逻辑时更新此版本。
SEAM_VERSION = "seam-6"
_REQUIRED = {"names", "angles", "vertical", "stamp"}
_OPTIONAL = {"trim", "gap", "gap_color", "offset", "tuning"}


def _check_gap(gap):
    if type(gap) is not int or not 0 <= gap <= MAX_GAP:
        raise ValueError("拼接间距无效")


def _check_offset(offset, limit=MAX_SHIFT):
    if type(offset) is not int or abs(offset) > limit:
        raise ValueError("拼接偏移量无效")


def _check_tuning(spec):
    tuning = spec["tuning"]
    if (type(tuning) is not dict or tuning.keys() != {"model", "spacing", "offset"}
            or type(tuning["model"]) is not str or not tuning["model"]):
        raise ValueError("拼接微调记录不完整")
    for key in ("spacing", "offset"):
        item = tuning[key]
        if (type(item) is not dict or item.keys() != {"auto", "final", "manual"}
                or type(item["manual"]) is not bool
                or type(item["auto"]) is not int or type(item["final"]) is not int
                or (not item["manual"] and item["auto"] != item["final"])):
            raise ValueError("拼接微调数值或来源无效")
    _check_offset(tuning["offset"]["auto"], MAX_OFFSET)
    spacing = tuning["spacing"]
    # 先去白边再加缝时裁量与间距并存，历史上还可能追加去白边。
    if (not -MAX_PIXELS <= spacing["auto"] <= MAX_GAP
            or max(0, spacing["final"]) != spec.get("gap", 0)
            or -spacing["final"] > sum(spec.get("trim", ()))
            or tuning["offset"]["final"] != spec.get("offset", 0)):
        raise ValueError("拼接微调记录与确认的预览不一致")


def validate(spec):
    if not isinstance(spec, dict) or spec.keys() - _OPTIONAL != _REQUIRED:
        raise ValueError("拼接参数不完整")
    _trim_pair(spec.get("trim", [0, 0]))
    _check_offset(spec.get("offset", 0))
    if "gap" in spec or "gap_color" in spec:
        if not spec.get("gap") or spec.get("gap_color") not in ("black", "white"):
            raise ValueError("拼接间距或填色无效")
        _check_gap(spec["gap"])
    if "tuning" in spec:
        _check_tuning(spec)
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


def _skip_specks(ink, cut, light, colored):
    """白边里散落的尘点、污渍会让第一笔停在缝边。逐块判断，只越过孤立、浅淡、紧凑的污点
    和贴着页端的扫描灰边，遇到像笔迹的墨块就停下。结果不小于 cut。"""
    length = ink.shape[1]
    # 页端几行常有扫描灰边贯穿整个白边，统计空白行时不计入。
    rim = max(2, length // 300)
    # 缝边很快就要出现几乎空白的纸，否则可能是画面本身而不是白边。
    quiet = np.flatnonzero(np.count_nonzero(ink[:length // 60 + 1, rim:-rim], axis=1) <= rim)
    if not quiet.size:
        return cut
    paper = int(quiet[0])
    # 白纸之后第一笔所在行已有成片墨迹，前面没有要越过的污点。
    if paper < cut and np.count_nonzero(ink[cut, rim:-rim]) >= .02 * length:
        return cut
    dense = np.flatnonzero(np.count_nonzero(ink[paper:, rim:-rim], axis=1) >= .02 * length)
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
    # 伸到画面里的墨块是笔尖，不论大小都保留。
    solid = ~skip | ((box[:, 1] == stop) & (extent >= 2) & ~page_rim)
    start = int(box[solid, 0].min()) if solid.any() else stop
    keep = np.r_[False, ~skip]
    heavy = np.flatnonzero((ink[:stop] & keep[labels]).sum(axis=1) >= .02 * length)
    if heavy.size:
        start = min(start, int(heavy[0]))

    # 紧挨切线外侧笔迹的污点可能是笔迹的一部分，连同它一起保留。
    def beside(i):
        a, b = max(0, box[i, 2] - big), box[i, 3] + big
        other = ink[start:start + gap, a:b].copy()
        own = labels[start:start + gap, a:b] == i + 1
        other[:len(own)] &= ~own
        return other.any()

    while True:
        hold = [i for i in np.flatnonzero(speck & (box[:, 0] < start) & (box[:, 1] > start - gap))
                if beside(i)]
        if not hold:
            break
        start = int(box[hold, 0].min())
    return max(cut, start)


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


def _paper_width(light, rgb, jpeg, rims):
    """纸面亮度、色差分开估计，避免把浅色彩印当成低对比度的灰纸。返回原有宽度和跳过污点后的宽度。"""
    paper = np.median(light[0])
    if paper < 224 or np.ptp(np.median(rgb[0], axis=0)) > 8:
        return 0, 0
    red, green, blue = rgb.transpose(2, 0, 1)
    tint = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
    # 边缘亮度下分位数和色差的中位绝对偏差对零散尘点不敏感。
    contrast = min(28, max(16, 3 * (paper - np.percentile(light[0], 10))))
    base = np.median(tint[0])
    saturation = min(34, max(20 if jpeg else 10, base + 6 * np.median(np.abs(tint[0] - base))))
    ink = (light < paper - contrast) | (tint > saturation)
    for edge, length in rims.items():
        ink[:length, edge] = False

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
    wider = _skip_specks(ink, cut, light, tint > saturation)
    # 跳过污点只能在原有结果上加宽，已确认的拼接重新核对时不会变窄。
    return plain, max(plain, settle(wider)) if wider > cut else plain


_MAX_BANDS = 16
_MAX_SLOPE = 16


def _margin(page, vertical, first, limit):
    """测量直边，再逐行测量剩下的窄条白纸。没有发现可靠画面边界时不直切。"""
    if limit <= 0:
        return 0, 0, None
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
    rims = _scan_rims(light, rgb)
    cut, wider = _paper_width(light, rgb, jpeg, rims)
    if cut >= limit:
        cut = cut if cut == limit else 0
        return cut, cut, None
    # 斜边额外让出的部分比普通纸边更严格，不能包含画线、彩色或尘点。
    band = rgb[cut:min(limit, cut + _MAX_SLOPE)]
    blank = (band.min(axis=2) >= (239 if jpeg else 255)) & (np.ptp(band, axis=2) <= 8)
    for edge, length in rims.items():
        blank[:max(0, length - cut), edge] = True
    return cut, (wider if wider < limit else cut), np.logical_and.accumulate(blank, axis=0).sum(axis=0)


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


def _measure_edges(pages, vertical, previous=(0, 0)):
    """返回原有裁量、斜缝，以及跳过白边污点后的直切量。"""
    result, wider, runs = [], [], []
    for i, (page, old) in enumerate(zip(pages, previous)):
        limit = _limit(page.size[int(vertical)] + old) - old
        amount, more, remaining = _margin(page, vertical, i == 0, limit)
        result.append(old + amount)
        wider.append(old + more)
        runs.append(remaining)
    extra, bands = _sloped_seam(*runs) if all(result) else (0, [])
    result[1] += extra
    return result, bands, wider


def _plan(pages, vertical, previous=(0, 0)):
    # 斜缝只按原有直边判断，跳过污点不改变斜缝裁量。
    result, bands, wider = _measure_edges(pages, vertical, previous)
    return (result, bands) if bands else (wider, bands)


def _detect(pages, vertical, previous=(0, 0)):
    return _plan(pages, vertical, previous)[0]


def _join_edges(pages, vertical):
    """取可裁上限，沿用旧白边优先级，已入队的斜边参数不会改变。"""
    trim, bands, wider = _measure_edges(pages, vertical)
    if bands:
        return trim, bands, False
    least = 0
    if not any(trim):
        # 两侧的弱证据互相印证时才成立，先于只看单侧的清理。
        if faded_edges(pages, vertical):
            least = 1
        else:
            black = black_edges(pages, vertical)
            if any(black):
                return black, [], True
    # 跳过污点后的裁量与原有结果各自再清理纸边，取较宽者，保证不比原来少裁。
    clean = [max(least, *(clear_rim(page, vertical, i == 0, edge) for edge in {old, cut}))
             for i, (page, old, cut) in enumerate(zip(pages, trim, wider))]
    return clean, [], False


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
    validate({k: details[k] for k in _REQUIRED | _OPTIONAL if k in details})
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
    return images, sizes, formats


def _assemble(images, vertical, trim, bands=(), *, gap=0, gap_color="black", offset=0):
    if gap_color not in ("black", "white") or (bands and not all(trim)):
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


def _checked_edges(images, vertical, trim):
    """排队预览与写回使用相同的边界。只核对选定裁量，不再调整用户选好的间距。"""
    if not any(trim):
        return [], False
    detected, bands, black = _join_edges(images, vertical)
    if trim == detected:
        return bands, black
    if any(t > cap for t, cap in zip(trim, straight_limit(detected, bands))):
        raise ValueError("接缝裁量与预览不一致，请重新预览")
    return [], black


def _compose(z, first, spec):
    with ExitStack() as stack:
        images, sizes, formats = _read_pair(z, spec, stack)
        trim = spec.get("trim", [0, 0])
        bands, black = _checked_edges(images, spec["vertical"], trim)
        joined, boxes = _assemble(images, spec["vertical"], trim, bands, offset=spec.get("offset", 0),
                                  gap=spec.get("gap", 0), gap_color=spec.get("gap_color", "black"))
        with joined:
            return _encode(joined, formats[first]), *joined.size, sizes, boxes, bands, black


def preview_join(path, spec, max_side=2200):
    """返回全裁预览及可裁上限。仅在本次预览附带原缝、自动调距缩略图和建议。"""
    from .ledger import stamp

    validate(spec)
    path = Path(path)
    if path.suffix.lower() not in PACKAGES or stamp(path) != spec["stamp"]:
        raise ValueError("原书已变化，请重新打开前后页")
    with ZipFile(path) as z, ExitStack() as stack:
        _members(z, path.suffix.lower() == ".epub")
        images, _, _ = _read_pair(z, spec, stack)
        vertical = spec["vertical"]
        trim, bands, black = _join_edges(images, vertical)
        sizes = [im.size for im in images]
        axis = int(vertical)
        base_trim = any(trim) and not black
        base = trim if base_trim else [0, 0]
        offset = spec.get("offset", 0)
        fallback_gap = 0
        if not bands and "offset" not in spec:
            offset, fallback_gap = choose_alignment(images, vertical, trim)
        raw, _ = layout(sizes, [0, 0], vertical, base, offset=offset)
        if offset and raw[0]*raw[1] > MAX_PIXELS:
            if "offset" in spec:
                raise ValueError("拼接后像素超过单页上限，保留原书")
            # 自动建议不能让原本可用的拼接越过像素上限。
            offset, fallback_gap = 0, 0
            raw, _ = layout(sizes, [0, 0], vertical, base)
        available = MAX_PIXELS // raw[1-axis] - raw[axis]
        suggested, gap = choose_spacing(images, vertical, trim, bands, black=black,
                                        max_gap=max(0, min(MAX_GAP, available)), offset=offset,
                                        fallback_gap=fallback_gap)
        if not (bands or black or vertical or "offset" in spec):
            # 联合估计只在有把握时改写，移动后仍须满足像素上限。
            joint = choose_joint(images, vertical, trim, (offset, gap), max(0, min(MAX_GAP, available)))
            if joint:
                moved, _ = layout(sizes, [0, 0], vertical, base, offset=joint[0])
                if moved[0]*moved[1] <= MAX_PIXELS and joint[1] <= MAX_PIXELS // moved[1-axis] - moved[axis]:
                    offset, gap = joint

        def thumbnail(cuts, seam=(), **extra):
            # 逐一合成、缩小，窗口只同时保留当前组合的缩略图。
            with _assemble(images, vertical, cuts, seam, offset=offset, **extra)[0] as joined:
                size = joined.size
                joined.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                if offset:
                    joined.info["offset"] = offset
                return joined.copy(), size

        preview, size = thumbnail(trim, bands)
        preview.info["prefer_trim"] = any(suggested)
        if base_trim:
            preview.info["base_trim"] = True
        if gap:
            color = "black"
            spaced = thumbnail(base, bands, gap=gap, gap_color=color)[0]
            preview.info.update(gap=gap, gap_color=color, spaced=spaced)
        if any(trim):
            def alternate(cuts):
                (w, h), boxes = layout(sizes, [0, 0], vertical, cuts, offset=offset)
                if w*h <= MAX_PIXELS:
                    return thumbnail(cuts)[0]
                # 未裁时可能超限。按原布局直接绘制缩略图，不分配原尺寸画布或丢掉偏移。
                scale = min(max_side / max(w, h), (MAX_PIXELS / (w*h)) ** .5)
                out = Image.new("RGB", (max(1, int(w*scale)), max(1, int(h*scale))), "white")
                for i, (page, box) in enumerate(zip(images, boxes)):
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
            preview.info["untrimmed"] = alternate([0, 0])
            if not base_trim and any(suggested) and suggested != trim:
                preview.info["adjusted"] = alternate(suggested)
                preview.info["suggested_trim"] = suggested
        if stamp(path) != spec["stamp"]:
            raise ValueError("预览期间原书已变化，请重新打开前后页")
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
