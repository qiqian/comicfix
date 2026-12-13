"""按真实阅读顺序比较邻页。每页只保留一份低分辨率灰度图，不写盘。"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from PIL import Image

from . import seamscan


_SIDE = 256


@dataclass(frozen=True, eq=False)
class Page:
    shape: tuple
    image: np.ndarray
    full_spread: bool = False
    edges: tuple | None = None


def features(image):
    """从 EXIF 纠正后的当前图提取轻量视觉输入，绝不原地旋转或缩放。"""
    if min(image.size) < 32:
        return None
    with image.convert('L') as gray, gray.resize((_SIDE, _SIDE), Image.Resampling.BOX) as small:
        a = np.asarray(small)
    # 纯噪点、整页网纹在单行上笔触非常丰富，却没有可对齐的大范围轮廓。
    # 比较 16×16 分块的平均亮度，避免把这些纹理学成一对相似的出血页。
    if int(a.max()) - int(a.min()) < 20 or a.reshape(16, 16, 16, 16).mean((1, 3)).std() < 4:
        return None
    # regular_size 同时认可普通竖页和同高、约两倍宽的完整跨页。
    # 必须先在原向判断；试转后两张大横页看起来也能组成比例正常的单页。
    full_spread = image.width > image.height and image.info.get("_comic_regular", False)
    return Page(image.size, a, full_spread, seamscan.edges(image))


@dataclass(frozen=True)
class Edge:
    profiles: np.ndarray
    metrics: np.ndarray
    fragment: np.ndarray | None


def _fragment(x):
    """窄画格有时只伸到邻页一小截，整页估白边会直接跨过它。保留实际外沿的笔迹。"""
    # 只允许跳过几列纯纸，不向页内搜寻恰好相似的分格框。
    active = np.flatnonzero((x[:, :6] > .12).sum(axis=0) >= 6)
    if not active.size:
        return None
    start = active[0]
    profile = x[:, start:start+2].mean(axis=1)
    ink = np.flatnonzero(profile > .12)
    if not (6 <= ink.size <= 64 and 18 <= ink[-1] - ink[0] <= 112):
        return None
    # 忽略纸色差异，限制特别粗的框线对结果的影响。
    return np.clip(profile - .04, 0, .52)


def _fragment_score(a, b, direct, coarse):
    """比较同一小段内的画线、转折和位置。空白或只有上下框相同不算跨页。"""
    if a.fragment is None or b.fragment is None:
        return 0.

    def similarity(x, y):
        return float(2 * (x @ y) / (x @ x + y @ y + .001))

    # 大面积留白时，树皮、碎石等局部纹理的细节不会逐像素重合。
    # 只在真实页边、相同高度核对外沿、窄带、近带、宽带和纹理，避免各自错开匹配。
    support = 0.
    if a.metrics[0] == b.metrics[0] == 0 and direct[:5].min() >= .45:
        support = min(.80, float((direct[:5] + coarse[:5]).mean()) / 2)
    best = 0.
    for shift in (0, -1, 1, -2, 2):
        x = a.fragment[2:-2]
        y = b.fragment[2+shift:_SIDE-2+shift]
        fit = similarity(x, y)
        if fit < .55:
            continue
        slope = similarity(np.diff(x), np.diff(y))
        if fit >= .77 and slope >= .60:
            score = (fit + slope) / 2 - .012 * abs(shift)
        elif not shift and support and slope >= .35:
            score = support
        else:
            continue
        # 首末两条往往是画框，框内还要有多处独立、非等间隔的笔迹相接。
        common = (x > .10) & (y > .10)
        groups = np.flatnonzero(np.diff(np.r_[False, common, False])).reshape(-1, 2)
        if len(groups) < 5 or np.ptp(np.diff(groups[:, 0])) < 3:
            continue
        # 密集网点在阈值附近反复穿越，不能把这些小起伏当成多条轮廓。
        if np.count_nonzero(groups[1:, 0] - groups[:-1, 1] >= 3) < 2:
            continue
        inner = slice(groups[0, 1]+2, groups[-1, 0]-2)
        if similarity(x[inner], y[inner]) >= .54:
            best = max(best, score)
    return best


@lru_cache(maxsize=32)
def _edge(page, angle, vertical, trailing):
    # 转到预览方位，纵向拼接转置后与横向共用比较器。
    a = np.rot90(page.image, -angle // 90)
    if vertical:
        a = a.T
    if trailing:
        a = a[:, ::-1]
    x = (255 - a[:, :72]).astype(np.float32) / 255
    # 从物理边缘寻找接触画面的窄带，允许白边、少数尘点、轻微斜切。
    extent = (x[6:-6] > .21).mean(0)
    active = np.flatnonzero(extent[:40] >= .035)
    margin = int(active[0]) if active.size else 40
    strip = x[:, margin:margin+32]
    narrow = strip[:, :3]
    near = strip[:, :9]
    # 黑色分格框线不能当作连续画面。在整张图的内、外部同时测量。
    frame = float(extent[margin:margin+5].max())
    edge = narrow.mean(axis=1)
    mid = near.mean(axis=1)
    broad = strip.mean(axis=1)
    texture = np.abs(np.diff(near, axis=1)).mean(axis=1)
    # 分通道描述笔触、黑白占用和灰阶纹理。4 种缩放范围不会依赖单个像素连上。
    taps = np.stack([strip[:, 0], edge, mid, broad, texture, (edge > .1), (mid > .55)]).astype(np.float32)
    stats = np.array([margin / 40, frame, edge.mean(), edge.std(),
                      (edge > .1).mean(), (edge > .5).mean(), texture.mean(),
                      (extent[:3].max()), extent[:15].mean(), mid.std(),
                      np.abs(edge[1:]-edge[:-1]).mean(), np.abs(mid-broad).mean(),
                      float(extent[margin:margin+4].max() - extent[margin+4:margin+12].mean()),
                      float((mid > .08).reshape(8, 32).mean(1).max()),
                      float((mid > .08).reshape(8, 32).mean(1).min())], dtype=np.float32)
    return Edge(taps.reshape(len(taps), -1, 2).mean(axis=-1), stats, _fragment(x))


_IDX = np.arange(8, 120)
_SHIFTS = _IDX[None, :] + np.arange(-7, 8)[:, None]


def _compare(edge1, edge2):
    # 舍掉上下外边缘，常见的统一页框和留白不能作为匹配信号。
    a = edge1.profiles[:, None, 8:120]
    b = edge2.profiles[:, _SHIFTS]
    # 8 个分区，一次得到多个偏移量和多个高度窗口的匹配程度。
    sa = a.reshape(len(a), 1, 8, 14).sum(-1)
    sb = b.reshape(len(a), 15, 8, 14).sum(-1)
    aa = (a*a).reshape(len(a), 1, 8, 14).sum(-1)
    bb = (b*b).reshape(len(a), 15, 8, 14).sum(-1)
    ab = (a*b).reshape(len(a), 15, 8, 14).sum(-1)
    def pooled(x):
        return np.stack([x.sum(-1), x[:, :, :4].sum(-1), x[:, :, 2:6].sum(-1),
                         x[:, :, 4:].sum(-1)], -1)
    lengths = np.array([112., 56., 56., 56.], dtype=np.float32)
    a_sum, b_sum = pooled(sa), pooled(sb)
    va = np.maximum(pooled(aa) - a_sum ** 2 / lengths, 0)
    vb = np.maximum(pooled(bb) - b_sum ** 2 / lengths, 0)
    cov = pooled(ab) - a_sum * b_sum / lengths
    # 分母正则化使空白对空白、纯色对纯色无法取得高相关。
    similarity = 2 * cov / (va + vb + .028)
    cost = np.abs(a - b).mean(axis=-1)
    penalty = np.abs(np.arange(-7, 8, dtype=np.float32)) * .016
    total = similarity[:, :, 0]
    best = (total - penalty).max(axis=1)
    partial = (similarity[:, :, 1:] - penalty[:, None]).max(axis=(1, 2))
    together = similarity.mean(0) - penalty[:, None]
    # 粗尺度轮廓。局部裁切会破坏细线，连续的大片背景仍可能接上。
    ac = sa[:, 0] - sa[:, 0].mean(axis=1, keepdims=True)
    bc = sb[:, 7] - sb[:, 7].mean(axis=1, keepdims=True)
    coarse = (2 * (ac*bc).sum(axis=1)) / ((ac*ac+bc*bc).sum(axis=1)+.5)
    direct = total[:, 7]
    return (np.concatenate((direct, best, partial, cost.min(1), coarse,
                            [together[:, 0].max(), together[:, 1:].max()])),
            _fragment_score(edge1, edge2, direct, coarse))


def _measure(first, second, angles, vertical, reverse):
    left = _edge(first, angles[0], vertical, not reverse)
    right = _edge(second, angles[1], vertical, reverse)
    comparison, local = _compare(left, right)
    return np.concatenate((np.minimum(left.metrics, right.metrics),
                           np.maximum(left.metrics, right.metrics), comparison)), local


def _vector(first, second, angles, vertical, reverse):
    return _measure(first, second, angles, vertical, reverse)[0]


# pairtrain 拟合出的逻辑回归参数。不需要 sklearn、原始样本、操作库或外部服务。
_WEIGHTS = np.array([
    1.62179, -3.44971, -2.09845, 7.81037, 3.80167, 1.91304, 5.22382, 3.65046, 2.8062,
    3.40666, 14.32612, -0.43377, 1.69978, -0.66161, 1.73522, -0.2006, 0.14731, 0.82899,
    -1.39839, -3.76456, -1.98728, -7.8761, -0.23767, -1.25432, -4.16859, -0.53924, -4.48347,
    -4.92428, -1.21153, 0.41944, -1.05479, 2.02738, -2.36361, -1.36805, -0.22019, -0.47891,
    -0.42795, 0.31118, 0.70331, 1.54348, 1.47015, 0.84079, 2.55417, 0.16642, 0.43521,
    0.40782, 0.88636, 0.98755, 0.80688, 0.10722, 0.74832, -6.19428, 4.46324, 0.96482,
    -3.28096, -5.11418, 3.03891, 0.95244, 0.67576, -0.47971, 0.0525, 0.09648, 0.33945,
    0.59704, 0.48488, -2.28849, -0.41198,
], dtype=np.float32)
_BIAS = -2.872098
# match 至少给 .31。放大复核补出的建议固定低于它，永远排在后面。
RECHECK_SCORE = .30


def _hypotheses(first, second, angles, rtl):
    if first.full_spread and second.full_spread:
        return
    # 优先采用本地模型给的角度。另测原向，以免错误建议掩盖原本连续的跨页。
    options = [angles] if angles == (0, 0) else [angles, (0, 0)]
    a, b = (p.shape[0] / p.shape[1] for p in (first, second))
    if min(a, b) < .90 and max(a, b) > 1.11 and .72 < a*b < 1.39:
        # 横竖各一张时连试两种单页转法，不能靠一张图的方向覆盖另一张。
        options.extend(((90, 0), (270, 0), (0, 90), (0, 270)))
    for pair in dict.fromkeys(options):
        (aw, ah), (bw, bh) = (p.shape[::-1] if angle % 180 else p.shape
                              for p, angle in zip((first, second), pair))
        for vertical in (False, True):
            # 原图旋转后按实际画布计算。整幅再转正只会交换宽高，
            # 长短边之比保持不变，不能用横竖互换绕过比例限制。
            if vertical:
                width, height = max(aw, bw), ah + bh
                length1, length2 = aw, bw
            else:
                width, height = aw + bw, max(ah, bh)
                length1, length2 = ah, bh
            if max(width, height) > 2 * min(width, height):
                continue
            ratio = min(length1, length2) / max(length1, length2)
            if ratio < .65:
                continue
            for reverse in ((True, False) if vertical or rtl is None else (rtl,)):
                yield pair, vertical, reverse, ratio


def match(first, second, angles=(0, 0), *, rtl=True, fixed=(False, False)):
    """按阅读顺序比较一对。分数只用于候选排序，绝不据此写回。"""
    return _match(first, second, angles, rtl, _WEIGHTS, _BIAS, fixed)


def recheck(first, second, rtl):
    """粗略比对没有结果时，用较高分辨率再看一次原向横拼。分数恒低于 match，排在已有建议之后。"""
    if first is None or second is None or first.edges is None or second.edges is None:
        return None
    heights = sorted(p.shape[1] for p in (first, second))
    if heights[0] < .96 * heights[1] or np.array_equal(first.image, second.image):
        return None
    right, left = (first, second) if rtl else (second, first)
    reason = seamscan.confirm(right.edges[0], left.edges[1])
    return reason and dict(score=RECHECK_SCORE, angles=[0, 0], vertical=False, reverse=rtl, reason=reason)


def _match(first, second, angles, rtl, weights, bias, fixed=(False, False)):
    if first is None or second is None or np.array_equal(first.image, second.image):
        return None
    angles = tuple(int(a) % 360 for a in angles)
    if len(angles) != 2 or any(a % 90 for a in angles):
        raise ValueError("需要两页各自的直角旋转量")
    angles = tuple(0 if locked else angle for locked, angle in zip(fixed, angles, strict=True))
    best = None
    for pair, vertical, reverse, ratio in _hypotheses(first, second, angles, rtl):
        if any(angle and locked for angle, locked in zip(pair, fixed)):
            continue
        # 局部证据只支持尺寸相近且朝向已知的组合，不据此推断另一页要旋转。
        v, local = _measure(first, second, pair, vertical, reverse)
        if pair == angles and ratio >= .97 and local and (best is None or local > best["score"]):
            best = dict(score=local, angles=list(pair), vertical=vertical, reverse=reverse,
                        reason=("纵向" if vertical else "横向") + "局部多处笔画在页边接续，请检查跨页")
        if v[3] < .025 or v[15] >= 1:
            continue
        if v[-2] < .10 and v[-1] < .27:
            continue
        logit = float(v @ weights) + bias
        # 拼接边长度差距、未经方向模型佐证的旋转都需要更强的图像证据。
        logit -= 5 * max(0., .96 - ratio)
        if pair != angles:
            logit -= .08 if pair == (0, 0) else .85
        score = 1. / (1. + math.exp(-logit))
        if score < (.61 if vertical and not any(pair) else .31):
            continue
        if best is not None and score <= best["score"]:
            continue
        # 同转时，原图横拼和转正后竖拼对接的是同一条边。采样及位移搜索
        # 略有方向差，即使原向分数略高也要保留外部给出的侧画方向。
        if not vertical and pair == (0, 0) and angles in ((90, 90), (270, 270)):
            pair, vertical = angles, True
            if angles[0] == 270:
                reverse = not reverse
        partial = v[-1] - v[-2] > .12
        reason = ("纵向" if vertical else "横向") + ("部分画格" if partial else "接缝两侧")
        reason += "的轮廓和纹理相似，请检查跨页"
        best = dict(score=score, angles=list(pair), vertical=vertical,
                    reverse=reverse, reason=reason)
    return best
