"""只在预览两页时，沿接缝两侧的笔画估计合适的留边量。"""

import numpy as np


def _strip(page, vertical, first, cut, length, depth):
    """由画面内缘向页内取样。按实际拼接的居中位置对齐，不拉伸两页。"""
    axis = int(vertical)
    box = [0, 0, *page.size]
    start = (page.size[1-axis] - length) // 2
    box[1-axis], box[3-axis] = start, start + length
    at = page.size[axis] - cut - depth if first else cut
    box[axis], box[axis+2] = at, at + depth
    with page.crop(box) as patch:
        rgb = np.asarray(patch, dtype=np.float32)
    if not vertical:
        rgb = rgb.swapaxes(0, 1)
    return (rgb[::-1] if first else rgb) / 255


def _tracks(strip, span=1):
    """追踪由明到暗、由暗到明的边缘，沿页内数列拟合直线，剔除交叉和弯折。"""
    gray = strip.mean(axis=2)
    # 柔化的外轮廓常跨数个像素。跨较宽的区间测明暗差，不比较左右页底色。
    grad = gray[:, span:] - gray[:, :-span]
    threshold = .20 if span == 1 else .10
    tracks = []
    for sign in (-1, 1):
        peaks = []
        for column in grad * sign:
            y = np.flatnonzero((column[1:-1] > threshold) & (column[1:-1] > column[:-2])
                               & (column[1:-1] >= column[2:])) + 1
            if not y.size:
                break
            # 灰阶抗锯齿边常跨两个像素。重心可以区分一像素的接缝差别。
            a, b = np.maximum(column[y-1], 0), np.maximum(column[y+1], 0)
            peaks.append(y + (b-a) / (a+b+column[y]))
        if len(peaks) != len(grad):
            tracks.append((np.empty(0), np.empty(0)))
            continue
        points = [peaks[0]]
        for line in peaks[1:]:
            if len(points) == 1:
                prediction = points[0]
            elif span == 1:
                prediction = 2 * points[-1] - points[-2]
            else:
                prediction = points[-1] + (points[-1] - points[0]) / (len(points)-1)
            idx = np.searchsorted(line, prediction)
            lo, hi = line[np.maximum(idx-1, 0)], line[np.minimum(idx, len(line)-1)]
            points.append(np.where(abs(lo-prediction) < abs(hi-prediction), lo, hi))
        y = np.stack(points)
        x = np.arange(len(y)) - (len(y)-1)/2
        slope = (x[:, None] * y).sum(axis=0) / (x*x).sum()
        origin = y.mean(axis=0) + slope * x[0]
        error = abs(y - (origin + np.arange(len(y))[:, None] * slope))
        ok = (error.max(axis=0) < (1.05 if span == 1 else 1.5)) & (abs(slope) < 3)
        order = np.argsort(origin[ok])
        tracks.append((origin[ok][order], slope[ok][order]))
    return tracks


def _alignment(left, right, gaps, span=1):
    """将两侧走向延伸到候选间距的中线，按同极性、近斜率、双向匹配计分。"""
    scores = np.zeros(len(gaps))
    total = 0
    for (a, u), (b, v) in zip(_tracks(left, span), _tracks(right, span)):
        total += max(len(a), len(b))
        if not len(a) or not len(b):
            continue
        # 接缝两侧分别向内采样，同一条直线的两个斜率应互为相反数。
        def distance(y, s, other, t):
            y, s = y[:, None], s[:, None]
            pos = y - s * (gaps + 1)
            idx = np.searchsorted(other, pos)
            def score(k):
                k = k.clip(0, len(other)-1)
                turn = abs(s + t[k])
                miss = abs(y - other[k] - (s-t[k]) * (gaps+1) * .5)
                if span > 1:
                    # 近平行于拼接轴的轮廓没有足够的斜度来区分不同间距。
                    direction = np.maximum(0, 1 - (turn/.38)**2) * (abs(s-t[k]) >= .50)
                    return direction * np.maximum(0, 1 - (miss/4)**2)
                return np.maximum(0, 1 - (turn/.5)**2) / (1 + (miss / 1.55)**2)
            return np.maximum(score(idx-1), score(idx)).sum(axis=0)
        scores += np.minimum(distance(a, u, b, v), distance(b, v, a, u))
    return scores / max(1, total), total


def _contour_distance(a, b, gaps, baseline):
    """稀疏图案单独检查轮廓。两种跨度、两种追踪长度需指向相近的缺口。"""
    if len(a) < 15:
        return None
    votes = []
    for span, depth in ((3, 12), (5, 15)):
        score, count = _alignment(a[:depth], b[:depth], gaps, span)
        peak = int(score.argmax())
        # 一根线的两侧、重复纹理中碰巧对上的一两处都不足以决定宽度。
        if score[peak] < .10 or score[peak] * count < 3:
            return None
        votes.append(score)
    s, t = votes
    if abs(int(gaps[s.argmax()] - gaps[t.argmax()])) > 3:
        return None
    combined = (s+t) / 2
    peak = int(combined.argmax())
    other = combined[abs(gaps-gaps[peak]) > 5]
    if other.size and other.max() > .75 * combined[peak]:
        return None
    if combined[peak] - combined[baseline] < .02:
        return int(gaps[baseline])
    return int(gaps[peak])


def _best_distance(a, b, gaps, original):
    """在可收窄和可增加的距离中找峰值。近处用短线，跨较大缺口时还要由长线验证。"""
    # 宽装订边可能超过逐像素搜索区，原缝会作为单独一个候选附在末尾。
    baseline = int(np.searchsorted(gaps, original))
    scores, count = _alignment(a[:9], b[:9], gaps)
    best = int(scores.argmax())
    if count >= 4 and scores[best] >= .50:
        if best and scores[best] > scores[0] + .08:
            return int(gaps[best]) if scores[best] > scores[baseline] + .08 else original
        if scores[baseline] > scores[0] + .04:
            return original
        if scores[0] >= .55:
            return 0
    # 密集斜线里会有偶然配对。多种取样深度都支持相近间距，且峰值明显
    # 好于原缝和其他候选距离时，才允许较少数的长线投票决定间距。
    if count >= 12 and len(a) >= 23:
        curves = [scores]
        for depth in (15, 23):
            curve, n = _alignment(a[:depth], b[:depth], gaps)
            if n < 12:
                break
            curves.append(curve)
        if len(curves) == 3:
            combined = np.mean(curves, axis=0)
            peak = int(combined.argmax())
            value = combined[peak]
            if (value >= .085 and value * n >= 4 and value > 1.8 * np.median(combined)
                    and value > combined[baseline] + .04
                    and all(abs(int(gaps[c.argmax()] - gaps[peak])) <= 9 for c in curves)):
                return int(gaps[peak])
    contour = _contour_distance(a, b, gaps, baseline)
    if contour is not None:
        return contour
    return original if (count >= 4 and scores[best] > scores[0] + .08) else None


def choose_spacing(pages, vertical, trim, bands=(), *, black=False, max_gap):
    """返回 (两侧裁量, 新增间距)。原缝为两侧可裁量之和，画线不充分时不加缝。"""
    keep = ([0, 0], 0)
    axis = int(vertical)
    lengths = [p.size[1-axis] for p in pages]
    length = min(lengths)
    depth = min(23, *(p.size[axis]-cut for p, cut in zip(pages, trim)))
    if length < 48 or length < max(lengths) * .85 or depth < 5:
        return keep
    sides = [_strip(p, vertical, i == 0, cut, length, depth)
             for i, (p, cut) in enumerate(zip(pages, trim))]
    # 排除成框的黑直线、上下页眉和整片纯色。空对白区不作为匹配证据。
    border = max(1, length // 40)
    a, b = [s[:, border:-border] for s in sides]
    for side in (a, b):
        light = side.mean(axis=2)
        if (light[:3] < .25).mean(axis=1).max() > .93 or np.ptp(light[:3]) < .10:
            return keep
    gap = sum(trim)
    # 不对很宽的装订空白进行无限外推。保留原缝这个候选，便于比较改善程度。
    gaps = np.unique(np.r_[np.arange(min(gap + max_gap, 192) + 1), gap])
    distance = _best_distance(a, b, gaps, gap)
    if distance is not None:
        if distance > gap:
            return [0, 0], distance - gap
        if distance == gap:
            return keep
        if not distance:
            return list(trim), 0
        if bands:
            return keep
        cut = gap - distance
        first = round(trim[0] * cut / gap)
        return [first, cut-first], 0
    # 少数粗轮廓可能没有足够的长直线。比较接缝前后的色彩变化与笔画分布，
    # 只有两侧纹理相符且原来被边条明显隔开，才采用全裁。
    if black or not gap:
        return keep
    x, y = a[:3].mean(axis=0), b[:3].mean(axis=0)
    if min(x.mean(axis=1).std(), y.mean(axis=1).std()) < .045:
        return keep
    dx, dy = x - x.mean(axis=0), y - y.mean(axis=0)
    similarity = 2 * (dx*dy).mean() / ((dx*dx + dy*dy).mean() + .001)
    after = abs(x-y).mean()
    rim = [_strip(p, vertical, i == 0, 0, length, 1)[0, border:-border]
           for i, p in enumerate(pages)]
    before = (abs(x-rim[0]) + abs(rim[0]-rim[1]) + abs(rim[1]-y)).mean()
    return (list(trim), 0) if similarity >= .65 and after < .14 and before-after > .045 else keep
