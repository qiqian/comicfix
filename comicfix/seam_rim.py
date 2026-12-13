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
