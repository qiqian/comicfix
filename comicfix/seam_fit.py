"""只在预览两页时，沿接缝两侧的笔画估计合适的留边量。"""

from typing import NamedTuple

import numpy as np


AUTO_MAX_GAP = 45
MAX_OFFSET = 48

# 起点、追踪长度、去网点的平滑尺度、求梯度的跨度（原图像素）。
_NORMAL = ((3, 15, 1, 4), (4, 20, 1.25, 5), (8, 17, 1.25, 5), (12, 23, 1.5, 6))
_FINE = ((2, 13, .8, 3), (4, 16, 1, 3), (7, 16, 1.1, 4), (11, 19, 1.25, 4))
_SOFT = ((5, 12, 1.6, 6), (7, 12, 2, 7), (11, 12, 1.3, 5))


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
        signed = grad * sign
        inner = signed[:, 1:-1]
        column, y = np.nonzero((inner > threshold) & (inner > signed[:, :-2]) & (inner >= signed[:, 2:]))
        stops = np.searchsorted(column, np.arange(len(grad) + 1))
        if not np.diff(stops).all():
            yield None
            continue
        y += 1
        a, peak, b = signed[column, y-1], signed[column, y], signed[column, y+1]
        if smooth:
            # 平滑后宽梯度峰用抛物线插值，避免网点改变斜率。
            lines = y + span/2 + .5*(b-a)/(2*peak-a-b)
        else:
            a, b = np.maximum(a, 0), np.maximum(b, 0)
            lines = y + (b-a) / (a+b+peak)
        points, strengths = [lines[:stops[1]]], [peak[:stops[1]]]
        for start, stop in zip(stops[1:-1], stops[2:]):
            line = lines[start:stop]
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
            strengths.append(peak[start:stop][nearest])
        y = np.stack(points)
        x = np.arange(len(y)) - (len(y)-1)/2
        slope = (x[:, None] * y).sum(axis=0) / (x*x).sum()
        origin = y.mean(axis=0) + slope * x[0]
        error = abs(y - (origin + np.arange(len(y))[:, None] * slope))
        yield origin, slope, error, np.mean(strengths, axis=0)


def _isolation(y, slope):
    """同极性的边线各算一次。保留单线和双线，成束的平行线分摊权重。"""
    count = np.empty(len(y), dtype=int)
    # 在追踪段的中点数邻线，避免外推误差把一组速度线拆开。
    for start in range(0, len(y), 192):
        part = slice(start, start+192)
        near = (abs(y[part, None]-y) < 26) & (abs(slope[part, None]-slope) < .22)
        count[part] = np.count_nonzero(near, axis=1)
    return 1 / np.maximum(1, count-1)


def _tracks(strip, span=1):
    """追踪贴近页边的笔画，剔除交叉和弯折。"""
    tracks = []
    for fit in _fit_edges(strip.mean(axis=2), span, .20 if span == 1 else .10):
        if fit is None:
            tracks.append((np.empty(0),) * 3)
            continue
        origin, slope, error, _ = fit
        ok = (error.max(axis=0) < (1.05 if span == 1 else 1.5)) & (abs(slope) < 3)
        order = np.argsort(origin[ok])
        y, s = origin[ok][order], slope[ok][order]
        tracks.append((y, s, _isolation(y + (len(strip)-1)/2*s, s)))
    return tracks


def _alignment(left, right, gaps, span=1):
    """将两侧走向延伸到候选间距的中线，按同极性、近斜率、双向匹配计分。"""
    scores = np.zeros(len(gaps))
    total = 0
    for (a, u, w), (b, v, r) in zip(_tracks(left, span), _tracks(right, span)):
        total += max(w.sum(), r.sum())
        if not len(a) or not len(b):
            continue
        # 接缝两侧分别向内采样，同一条直线的两个斜率应互为相反数。
        def distance(y, s, weights, other, t, other_weights):
            y, s = y[:, None], s[:, None]
            pos = y - s * (gaps + 1)
            idx = np.searchsorted(other, pos)
            def score(k):
                k = k.clip(0, len(other)-1)
                weight = weights[:, None] * other_weights[k]
                turn = abs(s + t[k])
                miss = abs(y - other[k] - (s-t[k]) * (gaps+1) * .5)
                if span > 1:
                    # 近平行于拼接轴的轮廓没有足够的斜度来区分不同间距。
                    direction = np.maximum(0, 1 - (turn/.38)**2) * (abs(s-t[k]) >= .50)
                    return weight * direction * np.maximum(0, 1 - (miss/4)**2)
                return weight * np.maximum(0, 1 - (turn/.5)**2) / (1 + (miss / 1.55)**2)
            return np.maximum(score(idx-1), score(idx)).sum(axis=0)
        scores += np.minimum(distance(a, u, w, b, v, r), distance(b, v, r, a, u, w))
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


def _inset_tracks(gray, offset, depth, sigma, span, threshold):
    """越过扫描白边，在页内拟合去网点后的轮廓，再延长至纸边。"""
    from scipy.ndimage import gaussian_filter

    softened = gaussian_filter(gray, (.75*sigma, sigma))
    for fit in _fit_edges(softened[offset:offset+depth], span, threshold, smooth=True):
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
        isolation = _isolation(origin[idx] + depth/2*slope[idx], slope[idx])
        yield edge[idx], slope[idx], strength[idx]**1.5 * isolation, rms[idx]


def _line_pairs(a, b, scales, threshold, min_weight, *, shallow=False):
    """把同极性、走向相近的轮廓延伸到纸边。斜率方向从第一页指向第二页。"""
    for scale in scales:
        for left, right in zip(_inset_tracks(a, *scale, threshold), _inset_tracks(b, *scale, threshold)):
            if left is None or right is None:
                continue
            y, u, w, err = left
            z, v, r, dev = right
            # 两侧取样方向相反，同一轮廓的两段斜率应互为相反数。
            turn = abs(u[:, None] + v)
            slope = (v - u[:, None]) / 2
            if shallow:
                valid = (turn < .30) & (abs(slope) < .22) & (abs(y[:, None]-z) <= MAX_OFFSET+16)
            else:
                valid = (turn <= .55) & (abs(slope) >= .085)
            i, j = np.nonzero(valid)
            weight = np.minimum(w[i], r[j]) / (1 + (turn[i, j]/.3)**2) / (1 + err[i] + dev[j])
            ok = weight >= min_weight
            if ok.any():
                yield y[i[ok]], z[j[ok]], slope[i[ok], j[ok]], weight[ok]


def _section_votes(y, z, score, length):
    """每段只留最强一票，避免同一笔的两条边、多种尺度或一团网点重复计分。"""
    votes = []
    for axis in (y, z):
        bins, ids = np.unique(np.rint((axis-(length-1)/2)/48), return_inverse=True)
        local = np.zeros((len(bins), *score.shape[1:]))
        np.maximum.at(local, ids, score)
        votes.append(local)
    return votes, np.minimum(*(v.sum(axis=0) for v in votes))


class _Peak(NamedTuple):
    distance: int
    value: float
    share: float
    sections: int
    scores: np.ndarray
    wide_support: bool = False


def _inset_peak(a, b, gaps, scales, threshold=.17, min_weight=.06, *, capped=False, original=0):
    matches = []
    for y, z, slope, weight in _line_pairs(a, b, scales, threshold, min_weight):
        distance = (z-y) / slope
        ok = (distance >= -8) & (distance <= min(gaps[-1], 192)+8)
        if ok.any():
            matches.append(np.stack((distance[ok], weight[ok], y[ok], z[ok], slope[ok])))
    if not matches:
        return None
    dist, weight, y, z, slope = np.concatenate(matches, axis=1)
    if len(dist) > 2048:
        return None  # 重复排线产生大量歧义配对，避免分配过大的评分矩阵。
    if capped:
        # 一根特别黑的线即使略有错配，也不应压过几处独立的细轮廓。
        weight = np.minimum(weight, .25)
    # 越远的外推允许越大的误差。两侧都必须有分散的支持。
    width = 1.65 + .08 * np.maximum(dist, 0)
    score = weight[:, None] * np.exp(-.5*((gaps-dist[:, None])/width[:, None])**2)
    votes, total = _section_votes(y, z, score, a.shape[1])
    peak = int(total.argmax())
    value = total[peak]
    sections = min(np.count_nonzero(v[:, peak] > .05) for v in votes)
    if sections < 2:
        return None
    support = max(v.max(axis=1).sum() for v in votes)
    # 超限的轮廓即使不在同一精确峰值上，也支持同一个预览。要求强线分散在
    # 接缝两端且斜率有正有负，避免一束平行线凭外推误差直接推到上限。
    limit = original + AUTO_MAX_GAP
    wide = (dist >= limit) & (weight >= .10)
    wide_support = (np.any(slope[wide] < -.2) and np.any(slope[wide] > .2)
                    and min(np.ptp(y[wide]), np.ptp(z[wide])) >= a.shape[1]/2)
    return _Peak(int(gaps[peak]), value, value/support, sections, total, bool(wide_support))


def _profile_similarity(a, b):
    """线索稀少时用沿缝的明暗起伏排除错配，底色不参与间距计算。"""
    from scipy.ndimage import gaussian_filter1d

    x, y = [gaussian_filter1d(side[6:20].mean(axis=0), 20) for side in (a, b)]
    x, y = x-x.mean(), y-y.mean()
    return (x @ y) / max(1e-9, np.linalg.norm(x) * np.linalg.norm(y))


def _confirm_expansion(a, b, gaps, original, peak):
    """精确峰值有歧义时，检查几种取样是否仍一致支持拉开。"""
    peaks = []
    for scales in (_NORMAL, _FINE, _SOFT):
        if scales != _NORMAL:
            peak = _inset_peak(a, b, gaps, scales, .11, .04, capped=True, original=original)
        if peak is None or peak.value < .20 or peak.share < .30:
            return None
        if peak.distance <= original + 2:
            return None
        # 超过限幅的候选会得到同样的预览，真正的反证是更窄的缝也能接好。
        extra = min(AUTO_MAX_GAP, peak.distance-original)
        narrower = peak.scores[gaps < original + 2*extra/3]
        if narrower.max(initial=0) > .85 * peak.value:
            return None
        peaks.append(peak)
    # 仅有两段时不能靠同一处的许多排线凑票。多段强轮廓可以跨越不同底色。
    strong = sum(p.sections >= 4 and p.share >= .5 for p in peaks)
    if strong < 2 and _profile_similarity(a, b) < .25:
        return None
    # 三个峰都达到上限时只需确认宽缝。精确峰较弱时，另查各尺度是否都有
    # 分散的超限轮廓，且至少两种尺度的峰值有多段支持，防止偶然错配。
    distances = sorted(p.distance for p in peaks)
    limit = original + AUTO_MAX_GAP
    if distances[0] >= limit:
        distributed = all(p.wide_support for p in peaks) and sum(p.sections >= 4 for p in peaks) >= 2
        if strong == len(peaks) or distributed:
            return limit
    if any(p.sections == 2 and p.share < .5 for p in peaks):
        return None
    # 线索稀少时不随外推距离放宽容差，两条近水平线的误差容易被成倍放大。
    tolerance = max(12, .20*distances[1]) if strong >= 2 else 12
    if distances[2]-distances[0] > tolerance:
        return None
    return distances[1]


def _inset_distance(sides, gaps, original, *, trimmed=False):
    """只让多处独立轮廓共同支持的缺口改变间距，允许仅局部画格跨页。"""
    a, b = [side.mean(axis=2) for side in sides]
    peak = _inset_peak(a, b, gaps, _NORMAL, capped=not trimmed, original=original)
    if peak is None or peak.scores[np.searchsorted(gaps, original)] >= .95*peak.value:
        return None
    other = peak.scores[abs(gaps-peak.distance) > max(6, .24*peak.distance)]
    if (peak.value >= 1 and peak.sections >= 3 and peak.share >= .55
            and other.max(initial=0) <= .85*peak.value):
        return peak.distance
    if trimmed:
        return None
    return _confirm_expansion(a, b, gaps, original, peak)


# 证据较弱时至少要移这么多像素才采用。几像素的移动在各取样的误差之内，还会让调距按斜线补出窄缝。
_WEAK_SHIFT = 4
# 只在贴合的一列里比较时竞争者少了间距这一自由度，远处的峰须更弱，以免重复纹理凑出错位。
_FLUSH_RIVAL = .65


class _Fit(NamedTuple):
    offset: int
    gap: int
    clear: bool  # 各项检验都通过
    flush: bool  # 最高票就在贴合处
    unique: bool  # 最高票在贴合处，且贴合的一列里位移明确


def _shallow_fit(a, b, scales):
    """用近平行于拼接方向的轮廓测错位，同时尝试多种间距，分离斜线引起的高差。
    返回选定的位移和间距及其可信程度，线索不足时返回 None。"""
    pairs = list(_line_pairs(a, b, scales, .12, .06, shallow=True))
    if not pairs:
        return None
    y, z, slope, weight = np.concatenate(pairs, axis=1)
    if not 4 <= len(y) <= 1024:
        return None
    offsets = np.arange(-MAX_OFFSET, MAX_OFFSET+1)
    gaps = np.arange(0, AUTO_MAX_GAP+1, 3)
    # 第二页沿缝移动 offset 后，轮廓连续的条件为 y + slope * gap = z + offset。
    expected = (y-z)[:, None] + slope[:, None]*gaps
    error = expected[:, None, :] - offsets[:, None]
    score = np.minimum(weight, .25)[:, None, None] * np.exp(-.5*(error/2)**2)
    votes, total = _section_votes(y, z, score, a.shape[1])
    support = max(v.max(axis=(1, 2)).sum() for v in votes)

    def clear(i, j, rivals, limit=.7):
        value = total[i, j]
        rival = rivals[abs(offsets-offsets[i]) > 6].max()
        return bool(value >= .65 and all(np.count_nonzero(v[:, i, j] > .06) >= 4 for v in votes)
                    and value >= .4 * support and rival <= limit*value)

    i, j = np.unravel_index(total.argmax(), total.shape)
    k = int(total[:, 0].argmax())
    # 斜率相近的一组线可以用少移位、加宽缝换一种解释。最高票本身就在贴合处（间距每 3 像素
    # 取一格，含相邻一格）时，远处的这种峰不说明位移含糊，可只在贴合的一列里比较位移。
    flush = bool(j <= 1)
    fit = _Fit(int(offsets[i]), int(gaps[j]), clear(i, j, total), flush,
               flush and clear(k, 0, total[:, 0], _FLUSH_RIVAL))
    # 平行线只能证明错位。贴合也能接得好时，间距仍交给斜轮廓判断。
    if total[:, 0].max() >= .85*total[i, j]:
        fit = fit._replace(offset=int(offsets[k]), gap=0)
    return fit


def choose_alignment(pages, vertical, trim):
    """返回相对于居中的位移及浅斜线共同支持的备选间距。"""
    axis = int(vertical)
    lengths = [p.size[1-axis] for p in pages]
    length = min(lengths)
    if (length < 192 or length < max(lengths)*.85
            or any(p.size[axis]-cut < 40 for p, cut in zip(pages, trim))):
        return 0, 0
    a, b = [_strip(p, vertical, i == 0, cut, length, 40).mean(axis=2)
            for i, (p, cut) in enumerate(zip(pages, trim))]
    fits = [_shallow_fit(a, b, scales) for scales in (_NORMAL, _FINE, _SOFT)]
    if None in fits:
        return 0, 0
    shifts, gaps = map(sorted, zip(*((fit.offset, fit.gap) for fit in fits)))
    if shifts[2]-shifts[0] > 3:
        return 0, 0
    # 线条较少时某种取样可能凑不够分段。未通过的取样最高票都在贴合处、同一位移，
    # 且至少两种明确时，仍可采用明显的移位。
    if not all(fit.clear for fit in fits) and (
            not all(fit.clear or fit.flush for fit in fits)
            or sum(fit.clear or fit.unique for fit in fits) < 2 or abs(shifts[1]) < _WEAK_SHIFT):
        return 0, 0
    # 浅斜率的微小误差会被外推放大，要求三次都支持拉开，且至少两次接近。
    agreed = gaps[0] and min(gaps[2]-gaps[1], gaps[1]-gaps[0]) <= 6
    return shifts[1], gaps[1] if agreed else 0


def _outlines(gray, scale):
    """外轮廓将两大片区域分开。细线若能勾出形状也保留，排线和轮廓内部的高光较弱。"""
    from scipy.ndimage import gaussian_filter1d

    start, depth, _, _ = scale
    x = np.arange(start, start+depth)
    across = np.arange(-72, 72)
    for sign, tracks in zip((-1, 1), _inset_tracks(gray, *scale, .12)):
        if tracks is None:
            continue
        for y, slope, strength, error in zip(*tracks):
            if strength < .12 or error > 1:
                continue
            center = np.rint(y + slope*(x+.5)).astype(int)
            if center.min() < 72 or center.max() >= gray.shape[1]-72:
                continue
            patch = gray[x[:, None], center[:, None] + across]
            contrast = sign*(patch[:, 72:].mean() - patch[:, :72].mean())
            if contrast < .30:
                continue
            # 密集排线最外侧也能形成反差，但横穿它会连续反复变亮变暗。
            profile = gaussian_filter1d(patch.mean(axis=0), 2)
            if np.abs(np.diff(profile)).sum() <= 7*contrast:
                yield sign, y, np.arctan(slope), np.sqrt(strength)*contrast/(1+error)


def _outline_distance(sides, suggested):
    """多处轮廓已确认跨页后，优先核对稳定的大形状，避免一排背景线主导间距。"""
    a, b = [side.mean(axis=2) for side in sides]
    estimates = []
    for scale in (_FINE[0], _NORMAL[0], _FINE[2], _SOFT[0], _SOFT[-1]):
        left, right = (list(_outlines(side, scale)) for side in (a, b))
        best = None
        for sign, y, u, w in left:
            for polarity, z, v, r in right:
                # 弧形轮廓的切线可转弯。用两端切线方向的角平分线估计连接两点的弦。
                angle = (v-u)/2
                if sign != polarity or u*v >= 0 or abs(u+v) > .80 or abs(angle) < .18:
                    continue
                distance = (z-y)/np.tan(angle)
                weight = min(w, r)
                if -4 <= distance <= 96 and weight >= .14 and (best is None or weight > best[0]):
                    best = weight, y, z, distance
        if best is not None:
            estimates.append(best[1:])
    # 不同取样深度都须指向同一处外轮廓。内部细节不一致时沿用多段投票。
    if len(estimates) >= 3:
        y, z, distance = np.median(estimates, axis=0)
        same = sum(abs(p-y) < 24 and abs(q-z) < 24 and abs(d-distance) <= max(5, .2*distance)
                   for p, q, d in estimates)
        if same >= 3 and abs(distance-suggested) > 4:
            return max(0, round(distance))
    return suggested


def choose_spacing(pages, vertical, trim, bands=(), *, black=False, max_gap, offset=0, fallback_gap=0):
    """先去白纸边，再按画线计算新增间距。黑边仍须由画线确认才裁。"""
    keep = ([0, 0] if black else list(trim), 0)
    axis = int(vertical)
    lengths = [p.size[1-axis] for p in pages]
    length = min(lengths)
    depth = min(40, *(p.size[axis]-cut for p, cut in zip(pages, trim)))
    if length-abs(offset) < 48 or length < max(lengths) * .85 or depth < 5:
        return keep
    sides = [_strip(p, vertical, i == 0, cut, length, depth)
             for i, (p, cut) in enumerate(zip(pages, trim))]
    if offset:
        sides = [sides[0][:, max(0, offset):length+min(0, offset)],
                 sides[1][:, max(0, -offset):length-max(0, offset)]]
        length -= abs(offset)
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
    if distance is None and not black:
        distance = min(max_gap, fallback_gap)
    if not black and depth >= 35 and distance:
        distance = min(max_gap, _outline_distance(sides, distance))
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
