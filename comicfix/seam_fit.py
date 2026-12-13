"""只在预览两页时，沿接缝两侧的笔画估计合适的留边量。"""

import numpy as np


AUTO_MAX_GAP = 45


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


def _fit_edges(gray, span, threshold, *, smooth=False):
    """分明暗极性追踪梯度峰。返回边线在首列的位置、向内斜率、残差和强度。"""
    grad = gray[:, span:] - gray[:, :-span]
    for sign in (-1, 1):
        points, strengths = [], []
        for column in grad * sign:
            y = np.flatnonzero((column[1:-1] > threshold) & (column[1:-1] > column[:-2])
                               & (column[1:-1] >= column[2:])) + 1
            if not y.size:
                break
            a, b = column[y-1], column[y+1]
            if smooth:
                # 平滑后宽梯度峰用抛物线插值，避免网点改变斜率。
                line = y + span/2 + .5*(b-a)/(2*column[y]-a-b)
            else:
                a, b = np.maximum(a, 0), np.maximum(b, 0)
                line = y + (b-a) / (a+b+column[y])
            if not points:
                points.append(line)
                strengths.append(column[y])
                continue
            if len(points) == 1:
                prediction = points[0]
            elif span == 1:
                prediction = 2 * points[-1] - points[-2]
            else:
                prediction = points[-1] + (points[-1] - points[0]) / (len(points)-1)
            idx = np.searchsorted(line, prediction)
            lo, hi = np.maximum(idx-1, 0), np.minimum(idx, len(line)-1)
            nearest = np.where(abs(line[lo]-prediction) < abs(line[hi]-prediction), lo, hi)
            points.append(line[nearest])
            strengths.append(column[y[nearest]])
        if len(points) != len(grad):
            yield None
            continue
        y = np.stack(points)
        x = np.arange(len(y)) - (len(y)-1)/2
        slope = (x[:, None] * y).sum(axis=0) / (x*x).sum()
        origin = y.mean(axis=0) + slope * x[0]
        error = abs(y - (origin + np.arange(len(y))[:, None] * slope))
        yield origin, slope, error, np.mean(strengths, axis=0)


def _tracks(strip, span=1):
    """追踪贴近页边的笔画，剔除交叉和弯折。"""
    tracks = []
    for fit in _fit_edges(strip.mean(axis=2), span, .20 if span == 1 else .10):
        if fit is None:
            tracks.append((np.empty(0), np.empty(0)))
            continue
        origin, slope, error, _ = fit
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


def _best_distance(a, b, gaps, original, *, trimmed=False):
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
        if scores[0] >= .50:
            return 0
    # 去掉明确的纸边后，密集排线的少数巧合不能单独决定重新加缝。
    # 贴缝证据弱时，交给页内分段匹配，检查是否有多处独立支持。
    if trimmed and count >= 12 and len(a) >= 35:
        return None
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
    return _contour_distance(a, b, gaps, baseline)


def _inset_tracks(gray, offset, depth, sigma, span):
    """越过扫描白边，在页内拟合去网点后的轮廓，再延长至纸边。"""
    from scipy.ndimage import gaussian_filter

    softened = gaussian_filter(gray, (.75*sigma, sigma))
    for fit in _fit_edges(softened[offset:offset+depth], span, .17, smooth=True):
        if fit is None:
            yield None
            continue
        origin, slope, error, strength = fit
        rms = np.sqrt((error**2).mean(axis=0))
        idx = np.flatnonzero((rms < 1.05) & (abs(slope) < 3))
        # 限制极长页面或密集排线产生的匹配组合数。
        if len(idx) > 192:
            idx = idx[np.argsort(strength[idx])[-192:]]
        edge = origin - (offset + .5) * slope
        yield edge[idx], slope[idx], strength[idx], rms[idx]


def _matches(a, b, limit):
    """同极性、走向相近的轮廓在缺口中线相遇时所需的总间距。"""
    for scale in ((3, 15, 1, 4), (4, 20, 1.25, 5), (8, 17, 1.25, 5), (12, 23, 1.5, 6)):
        for left, right in zip(_inset_tracks(a, *scale), _inset_tracks(b, *scale)):
            if left is None or right is None:
                continue
            y, u, w, err = left
            z, v, r, dev = right
            # 两侧的斜率都朝页内量。接近水平的线无法区分不同间距。
            turn = abs(u[:, None] + v)
            i, j = np.nonzero((turn <= .55) & (abs(u[:, None] - v) >= .17))
            distance = 2 * (y[i]-z[j]) / (u[i]-v[j])
            weight = np.minimum(w[i], r[j])**1.5 / (1 + (turn[i, j]/.3)**2) / (1 + err[i] + dev[j])
            ok = (weight >= .06) & (distance >= -8) & (distance <= limit+8)
            if ok.any():
                yield np.stack((distance[ok], weight[ok], y[i[ok]], z[j[ok]]))


def _inset_distance(sides, gaps, original, *, trimmed=False):
    """只让多处独立轮廓共同支持的缺口改变间距，允许仅局部画格跨页。"""
    from scipy.ndimage import gaussian_filter1d

    a, b = [side.mean(axis=2) for side in sides]
    matches = list(_matches(a, b, min(gaps[-1], 192)))
    if not matches:
        return None
    dist, weight, y, z = np.concatenate(matches, axis=1)
    if len(dist) > 2048:
        return None  # 重复排线产生大量歧义配对，避免分配过大的评分矩阵。
    # 越远的外推允许越大的误差。每段只保留最强的一票，避免两条边、
    # 多种取样尺度或一团网点重复计分。两侧都必须有分散的支持。
    width = 1.65 + .08 * np.maximum(dist, 0)
    score = weight[:, None] * np.exp(-.5*((gaps-dist[:, None])/width[:, None])**2)
    votes = []
    for axis in (y, z):
        bins, ids = np.unique(np.rint((axis-a.shape[1]/2)/48), return_inverse=True)
        local = np.zeros((len(bins), len(gaps)))
        np.maximum.at(local, ids, score)
        votes.append(local)
    total = np.minimum(*(v.sum(axis=0) for v in votes))
    peak = int(total.argmax())
    value = total[peak]
    # 已有明确的白纸边时，需更强的轮廓证据才在刚裁净的画面中重新加缝。
    if value < (1 if trimmed else .5) or any(np.count_nonzero(v[:, peak] > .05) < 3 for v in votes):
        return None
    support = max(v.max(axis=1).sum() for v in votes)
    if value < (.55 if value >= 1 else .4) * support:
        return None  # 密集的独立排线可碰巧匹配很多次，但各段支持的间距并不一致。
    distance = int(gaps[peak])
    other = total[abs(gaps-distance) > max(6, .24*distance)]
    if other.size and other.max() > .85*value:
        return None
    if value < 1:
        # 轮廓较弱时检查粗略的明暗分布，排除不相关的两页碰巧对上线。
        x, y = [gaussian_filter1d(side[6:20].mean(axis=0), 20) for side in (a, b)]
        x, y = x-x.mean(), y-y.mean()
        if x @ y <= .1 * np.linalg.norm(x) * np.linalg.norm(y):
            return None
    if total[np.searchsorted(gaps, original)] >= .95*value:
        return original
    return distance


def choose_spacing(pages, vertical, trim, bands=(), *, black=False, max_gap):
    """先去白纸边，再按画线计算新增间距。黑边仍须由画线确认才裁。"""
    keep = ([0, 0] if black else list(trim), 0)
    axis = int(vertical)
    lengths = [p.size[1-axis] for p in pages]
    length = min(lengths)
    depth = min(40, *(p.size[axis]-cut for p, cut in zip(pages, trim)))
    if length < 48 or length < max(lengths) * .85 or depth < 5:
        return keep
    sides = [_strip(p, vertical, i == 0, cut, length, depth)
             for i, (p, cut) in enumerate(zip(pages, trim))]
    # 排除成框的黑直线、上下页眉和整片纯色。空对白区不作为匹配证据。
    border = max(1, length // 40)
    a, b = [s[:, border:-border] for s in sides]
    for side in (a, b):
        light = side.mean(axis=2)
        if (light[:3] < .25).mean(axis=1).max() > .93 or np.ptp(light) < .10:
            return keep
    gap = sum(trim) if black else 0
    # 不对很宽的装订空白进行无限外推。保留原缝这个候选，便于比较改善程度。
    gaps = np.unique(np.r_[np.arange(min(gap + max_gap, 192) + 1), gap])
    trimmed = not black and sum(trim) > 2
    distance = _best_distance(a, b, gaps, gap, trimmed=trimmed)
    if depth >= 35 and distance is None:
        distance = _inset_distance(sides, gaps, gap, trimmed=trimmed)
    if distance is None or distance == gap:
        return keep
    if distance > gap:
        # 先找完整峰值再限幅，避免大缺口在窄搜索区内被误判成零。
        extra = min(AUTO_MAX_GAP, distance - gap)
        return keep[0], extra if extra > 2 else 0
    # 仅有已识别的黑边可在原图和全裁之间收窄。
    cut = gap - distance
    first = round(trim[0] * cut / gap)
    return [first, cut-first], 0
