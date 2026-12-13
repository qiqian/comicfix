"""邻页接缝的较高分辨率复核。只补充粗略比对漏掉的横向跨页，不否决已有结果。"""

from dataclasses import dataclass

import numpy as np
from PIL import Image


# 页高统一按 900 行比较，约为粗略比对的 3.5 倍，能看清单条画线。
ROWS = 900
_SHIFT = 20


@dataclass(frozen=True, eq=False)
class Side:
    """一侧页边。strip 是越过白边后贴着画面的 14 列，第 0 列最靠外。"""
    strip: np.ndarray
    inked: bool
    bleed: np.ndarray | None = None


def _bleed(gray):
    """扫描时带进来的邻页边条：最外有画面，接着整列白纸，再往里才是本页画面。返回边条宽度。"""
    reach = gray.shape[1] - 12
    ink = (gray < 200).mean(axis=0)
    inner = np.median(ink[reach:])
    blank = max(.004, .22 * inner)
    gaps = np.flatnonzero(ink[1:reach] <= blank)
    if inner < .06 or not gaps.size:
        return 0
    start = stop = int(gaps[0]) + 1
    while stop < reach and ink[stop] <= blank:
        stop += 1
    if (start < 2 or stop - start < 2 or stop >= reach or ink[:start].max() < max(.06, 3 * blank)
            or ink[stop:stop+8].max() < .06):
        return 0
    return start


def _side(image, right):
    w, h = image.size
    depth = max(48, round(160 * h / 1865))
    with image.crop((w-depth, 0, w, h) if right else (0, 0, depth, h)) as edge, edge.convert("L") as gray:
        native = np.asarray(gray)
        with gray.resize((80, ROWS), Image.Resampling.LANCZOS) as small:
            a = np.asarray(small)
    if right:
        native, a = native[:, ::-1], a[:, ::-1]
    width = _bleed(native[:, :max(10, round(24 * h / 1865)) + 12])
    outer = None
    if width:
        outer = native[:, :max(1, width-1)].mean(axis=1) / 255
        outer = np.interp(np.linspace(0, h-1, ROWS), np.arange(h), outer).astype(np.float32)
    found = np.flatnonzero((a[20:-20] < 204).mean(axis=0) >= .04)
    start = min(int(found[0]) + 1, 60) if found.size else 60
    return Side(a[:, start:start+14].copy(), bool(found.size and found[0] < 40), outer)


def edges(image):
    """（左缘，右缘）。横幅和小图不会是半张跨页。长条页横拼后超过两倍长宽比，也不参与。"""
    w, h = image.size
    return (_side(image, False), _side(image, True)) if 300 <= w < h <= 4 * w and h >= 600 else None


def _turns(rows):
    """每段里明显的明暗反复次数。一道分镜间隔只有一两次，真正的图案有很多次。"""
    out = []
    for row in rows:
        sign = np.sign(row) * (np.abs(row) > .03)
        out.append(np.count_nonzero(np.diff(sign[sign != 0])))
    return np.array(out)


def _bleed_match(a, b):
    """边条与另一页边缘逐段比对。要求多段各有细节且同时接上，纯色、渐变底色和分镜间隔不算图案。"""
    if a.bleed is None and b.bleed is None:
        return False
    from scipy.ndimage import gaussian_filter1d

    # 没有边条的一侧直接取最靠外的画面。
    x, y = (side.strip[:, :3].mean(axis=1) / 255 if side.bleed is None else side.bleed for side in (a, b))
    x, y = (gaussian_filter1d(v, 1.2) - gaussian_filter1d(v, 12) for v in (x, y))
    for shift in range(-4, 5):
        u, v = x[8:-8].reshape(-1, 68), y[8+shift:ROWS-8+shift].reshape(-1, 68)
        u, v = u - u.mean(axis=1, keepdims=True), v - v.mean(axis=1, keepdims=True)
        su, sv = np.sqrt((u * u).mean(axis=1)), np.sqrt((v * v).mean(axis=1))
        detailed = np.maximum(su, sv) > .03
        good = detailed & ((u * v).mean(axis=1) / (su * sv + 1e-4) > .35)
        if good.sum() < 4 or good.sum() < .6 * detailed.sum():
            continue
        if (np.minimum(_turns(u[good]), _turns(v[good])) >= 3).sum() >= 2:
            return True
    return False


def _profiles(side):
    """沿页边的明暗、稍宽的轮廓、向内几列的底色，以及明暗转折。"""
    from scipy.ndimage import gaussian_filter1d

    a = side.strip.astype(np.float32) / 255
    near, broad = a[:, :3].mean(axis=1), a[:, 3:10].mean(axis=1)
    return np.stack([gaussian_filter1d(near, 1.2), gaussian_filter1d(near, 3), gaussian_filter1d(broad, 3),
                     4 * gaussian_filter1d(np.diff(near, prepend=near[0]), 1.2)])


def _outline(first, second):
    """分段归一化相关。各段围绕同一错位小幅浮动，适应轻微变形。"""
    from scipy.ndimage import maximum_filter1d

    rows = []
    for s in range(_SHIFT, ROWS - _SHIFT - 90, 45):
        x = first[:, s:s+90]
        x = x - x.mean(axis=1, keepdims=True)
        y = np.lib.stride_tricks.sliding_window_view(second[:, s-_SHIFT:s+_SHIFT+90], 90, axis=1)
        y = y - y.mean(axis=2, keepdims=True)
        rows.append((2 * np.einsum("cw,ckw->ck", x, y)
                     / ((x * x).sum(axis=1)[:, None] + (y * y).sum(axis=2) + .35)).mean(axis=0))
    fit = np.maximum(np.array(rows), 0)
    near = maximum_filter1d(fit, 3, axis=1)
    weight = 1 - np.abs(np.arange(-_SHIFT, _SHIFT+1)) / 80

    def run(n):
        return (np.lib.stride_tricks.sliding_window_view(near, n, axis=0).mean(axis=2) * weight).max()

    whole = near.mean(axis=0)
    return np.array([(whole * weight).max(), run(4), run(7), run(10), (near > .55).sum(axis=0).max() / len(fit),
                     fit.max(axis=1).mean(), whole.max() - np.median(whole)])


def _gutters(side):
    """整段纯白或纯黑的行，即分镜之间的间隔。"""
    from scipy.ndimage import binary_opening

    a = side.strip.astype(np.float32) / 255
    mean = a.mean(axis=1)
    return binary_opening((np.ptp(a, axis=1) < .16) & ((mean > .9) | (mean < .12)), np.ones(5))


def _content(first, second, blank1, blank2):
    """两页分镜行恰好齐平时，间隔和框线也会对上。去掉共同的间隔，只比较画面本身。"""
    from scipy.ndimage import binary_dilation

    rows = np.arange(24, ROWS - 24)
    starts = np.arange(0, len(rows) - 70, 47)

    def windows(x):
        total = np.concatenate([np.zeros_like(x[..., :1]), np.cumsum(x, axis=-1)], axis=-1)
        return total[..., starts+94] - total[..., starts]

    best = None
    for shift in range(-_SHIFT, _SHIFT+1):
        g, h = blank1[rows], blank2[rows+shift]
        shared = binary_dilation(g & h, np.ones(5))
        keep = (~shared).astype(np.float64)
        x, y = first[:, rows] * keep, second[:, rows+shift] * keep
        count = windows(keep)
        used = count >= 30
        if not used.any():
            continue
        k = np.maximum(count, 1)
        sx, sy = windows(x), windows(y)
        vx, vy = windows(x * x) - sx * sx / k, windows(y * y) - sy * sy / k
        fit = (2 * (windows(x * y) - sx * sy / k) / (vx + vy + .35 * k / 94)).mean(axis=0)[used]
        fit, share = np.maximum(fit, 0), count[used] / 94
        score = (fit * share).sum() / share.sum() * (1 - abs(shift) / 80)
        if best is None or score > best[0]:
            n = min(6, len(fit))
            best = (score, np.convolve(fit, np.ones(n) / n, "valid").max(), (fit > .5).mean(), (g ^ h).mean(),
                    shared.mean(), share.sum() / len(starts), np.sort(fit)[-5:].mean())
    return np.array(best if best else [0.] * 7)


# 离线拟合的参数。正例是已拼好的横幅从中间切开，反例是同书不相邻的页和不同横幅的两半。
# 第一级只看轮廓，便宜，先筛掉绝大多数邻页。第二级才去掉共同的分镜间隔，逐个错位复核。
_OUTLINE = np.array([
    34.3370, 3.9144, -1.4065, 0.1262, 4.0934, -0.0302, -11.9209,
])
_OUTLINE_BIAS = -5.2608
_WEIGHTS = np.array([
    20.3943, 2.4669, -3.4191, -5.8860, 3.1707, 3.4695, -3.6711,
    13.8164, -0.4266, 4.8360, -9.6172, 3.3969, -0.2297, 1.6248,
])
_BIAS = -3.0877
_ENOUGH = 3.6


def confirm(right, left):
    """right 是右侧页的左缘，left 是左侧页的右缘。接得上时返回提示文字，否则返回 None。"""
    if _bleed_match(right, left):
        return "页边夹带的一条邻页画面与另一页接得上，请检查跨页"
    if not (right.inked and left.inked):
        return None
    first, second = _profiles(right), _profiles(left)
    outline = _outline(first, second)
    if outline @ _OUTLINE + _OUTLINE_BIAS <= 0:
        return None
    content = _content(first, second, _gutters(right), _gutters(left))
    if np.concatenate((outline, content)) @ _WEIGHTS + _BIAS <= _ENOUGH:
        return None
    return "放大后接缝两侧的画线能接上，请检查跨页"
