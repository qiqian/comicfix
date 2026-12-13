"""识别拼接两侧最外沿的一像素灰边或整条黑边。"""

import numpy as np


def _similar_lengths(pages, vertical):
    a, b = (page.size[0 if vertical else 1] for page in pages)
    return min(a, b) >= 256 and abs(a - b) <= .03 * max(a, b)


def _rows(page, vertical, first, depth):
    """只看两页要拼的那一侧，按距缝由近到远排列。"""
    w, h = page.size
    if vertical:
        box = (0, h - depth, w, h) if first else (0, 0, w, depth)
    else:
        box = (w - depth, 0, w, h) if first else (0, 0, depth, h)
    with page.crop(box) as strip:
        pixels = np.asarray(strip)
    if not vertical:
        pixels = pixels.swapaxes(0, 1)
    return pixels[::-1] if first else pixels


def _faded(page, vertical, first):
    """外沿必须像内侧画线的淡化副本，不能含独立笔迹。"""
    if page.mode != "RGB" or page.size[int(vertical)] < 3:
        return False
    pixels = _rows(page, vertical, first, 2)
    if np.ptp(pixels, axis=2).max() > 8:
        return False
    edge, inner = pixels.mean(axis=2)
    if edge.min() < 160 or np.median(edge) < 232:
        return False
    # 容忍孤立的压缩噪声，遇到深色点或连续的独立线条则整侧不裁。
    excess = inner - edge
    marks = excess > 16
    if (excess.max() > 32 or marks.mean() > .002 or np.any(marks[:-1] & marks[1:])):
        return False
    # 大片纯色、平滑渐变或仅一处轮廓不足以证明外列来自白纸混色。
    dark = inner < 128
    if dark.mean() < .10 or (inner >= 224).mean() < .20 or np.count_nonzero(np.diff(dark)) < 4:
        return False
    # 以纯白为零点，检验外沿墨量是否稳定地按比例衰减。低相关或实线均不裁。
    x, y = 255 - inner, 255 - edge
    dx, dy = x - x.mean(), y - y.mean()
    covariance = (dx * dy).mean()
    slope = covariance / (dx * dx).mean()
    return bool(.10 <= slope <= .36 and abs(y.mean() - slope * x.mean()) <= 10
                and covariance >= .90 * x.std() * y.std())


def faded_edges(pages, vertical) -> bool:
    """只在接缝长度相近且两张图分别提供强证据时，允许各去掉一行或一列。"""
    return (_similar_lengths(pages, vertical) and _faded(pages[0], vertical, True)
            and _faded(pages[1], vertical, False))


def _black_width(page, vertical, first):
    # 不动细边线，也不猜大面积黑色背景。宽度须小于本页对应方向的十分之一。
    limit = (page.size[int(vertical)] - 1) // 10
    if page.mode != "RGB" or limit < 3:
        return 0
    pixels = _rows(page, vertical, first, limit + 2)
    # 不能越过白点、灰色笔迹或彩色边缘继续找黑边。
    boundary = np.flatnonzero(pixels.max(axis=(1, 2)) > 16)
    if not boundary.size or not 3 <= boundary[0] <= limit:
        return 0
    width = int(boundary[0])
    rim = pixels[:width]
    if rim.mean(axis=(1, 2)).max() > 6 or np.ptp(rim) > 10 or np.ptp(rim, axis=2).max() > 5:
        return 0
    # 紧接着的两行都要有清楚的明暗变化，排除渐变、白纸、单一轮廓和孤立亮点。
    content = pixels[width:width + 2].mean(axis=2)
    dark = content <= 80
    if ((content >= 128).mean(axis=1).min() < .15 or dark.mean(axis=1).min() < .02
            or np.count_nonzero(np.diff(dark, axis=1), axis=1).min() < 4):
        return 0
    return width


def black_edges(pages, vertical) -> list[int]:
    """只给出两侧都像黑色填边的候选宽度。采用前还须核对去边后画线是否延续。"""
    if _similar_lengths(pages, vertical):
        a = _black_width(pages[0], vertical, True)
        if a:
            b = _black_width(pages[1], vertical, False)
            if b:
                return [a, b]
    return [0, 0]


def _paper_end(light, tint):
    """白纸带上有灰尘或压缩杂点时，找到画面整片开始的那一列。没有明确起点返回 0。"""
    paper = np.median(light[0])
    if paper < 244 or np.median(tint[0]) > 8:
        return 0
    marks = (light < paper - 28) | (tint > 34)
    plain = ((light.mean(axis=1) >= paper - 8) & (marks.mean(axis=1) <= .035)
             & ((light < 110).mean(axis=1) <= .01))
    blocked = np.flatnonzero(~plain)
    if not blocked.size or not blocked[0]:
        return 0
    end = int(blocked[0])
    # 起点之后必须是成片的画面。零星笔画接着又是白纸，说明仍在页边内，不猜。
    if marks[end:end+4].mean(axis=1).max() < .06:
        return 0
    from scipy import ndimage
    # 连着画面的笔尖、清楚的短线和图案都保留。只放过小杂点，以及发虚、
    # 四周全是白纸的淡墨痕。它们是扫描脏迹，不是画面。
    labels, count = ndimage.label(marks[:end+1], structure=np.ones((3, 3)))
    speck, smear = max(4, light.shape[1] // 230), light.shape[1] // 24
    for index, (deep, along) in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        if deep.start >= end:
            continue
        rim = slice(deep.start, min(deep.stop, end)), along   # 不含画面起点那一列
        spot = labels[rim] == index
        faint = light[rim][spot].min() >= 110 and tint[rim][spot].max() <= 34
        if deep.stop > end:
            # 画面边上一两列淡淡的毛边可以去掉，两列以上的深色笔尖要留。
            if end - deep.start >= (3 if faint else 2):
                end = deep.start
            continue
        depth, width = deep.stop - deep.start, along.stop - along.start
        # 墨痕只沿页边浅浅一层。彩色的、向页内伸得较深的，都按画面保留。
        if depth > speck or width > (smear if faint else speck):
            end = deep.start
    return end


def _pale_copy(light, tint):
    """最外一列只是相邻一列与白纸的混色时返回真。含有自己的笔迹就保留。"""
    edge, inner = 255 - light[0], 255 - light[1]
    dark = inner > 128
    if dark.sum() < 24 or tint[:2].max() > 40:
        return False
    share = edge[dark].mean() / inner[dark].mean()
    # 正常画面相邻两列深浅接近。只有明显整列变淡才可能是扫描或缩放留下的混色。
    if not .04 <= share <= .65:
        return False
    # 变淡要出现在几乎所有深色处，不能只是某一块图案恰好在这里结束。
    faint = edge[dark] <= .80 * inner[dark]
    if faint.mean() < .93:
        return False
    extra = edge - np.maximum(inner, 255 - light[2]) * max(share, .35) > 64
    runs = np.flatnonzero(np.diff(np.r_[False, extra, False])).reshape(-1, 2)
    return not runs.size or (np.diff(runs).max() <= max(4, len(edge) // 160) and extra.mean() <= .03)


def clear_rim(page, vertical, first, cut):
    """在已确认的白边之后，再去掉带杂点的白纸和一列淡化边。只增不减，不确定就维持原值。"""
    axis = int(vertical)
    length, room = page.size[1-axis], page.size[axis]
    reach = min(32, max(8, length // 58))
    if page.mode != "RGB" or length < 256 or room < 4 * (cut + reach + 1):
        return cut
    pixels = _rows(page, vertical, first, cut + reach + 6)[cut:].astype(np.int16)
    light, tint = pixels.mean(axis=2), np.ptp(pixels, axis=2)
    end = _paper_end(light, tint)
    if end > reach:
        end = 0
    return cut + end + int(_pale_copy(light[end:], tint[end:]))
