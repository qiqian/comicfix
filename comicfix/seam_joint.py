"""联合估计拼接的位移和间距。只在有把握时改写 seam_fit 的建议。

一条直线穿过接缝时，位移 o、间距 g 满足 o = (y - z) + s*(g + 1)，其中 y、z 为线在两页内缘的位置，
s 为沿缝斜率。单看一条线只能确定一条直线上的 (o, g)，不同斜率的多条线才能同时定出两者。
先逐一检测两页内缘的跨缝直线，再对全部 (o, g) 计票。网点、排线错开整数个周期也能接上，
几组线各在一处接上时真实间距多半超出范围，这两种组合不唯一的情况不作判断。新组合可信后，
在同样接得上、原先接上的线大多不断开的组合里，取黑缝宽度和两页错开量中较大者最小的一个：
黑缝和错位都显眼，两者都不宜过大。
只改位移、间距不变时，浅层满是网点也不应否决深层几条长直线给出的位移，改由密集相关在原间距上印证；
位移超过十几像素时还要求放宽间距后仍接得上，否则多半是斜线隔着丢失的装订边碰巧接上。
贴缝十来行是白纸时浅层和贴缝的密集相关都看不到画面，这时看计票图的形状：票数在原间距附近集中于一个位移、
加宽间距后沿任何斜率都明显下降，说明间距已由线条定下，同样只改位移。
没有任何组合能接上、原位贴合又明显断开时，判为扫描丢了一条装订边，按常见宽度留缝。
这要求两页贴缝处都有线条、是同一片画面，而且画面在页内十几像素外仍相似，否则对不上不足为证。
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter, sobel

from .seam_fit import AUTO_MAX_GAP, MAX_OFFSET, _strip

_OFFSETS = np.arange(-MAX_OFFSET, MAX_OFFSET + 1)
_GAPS = np.arange(AUTO_MAX_GAP + 1)
_PAD = 24
# 首行、行数、平滑尺度。两种深度分别计票，都须支持新组合（只改位移时另见下文）。
_SCALES = ((1, 8, 1.0), (3, 24, 1.5))
_SLOPES = np.arange(-2.4, 2.41, .1)
_DEPTH = 48
_MIN_ROOM = 33
_MIN_LENGTH = 192

# 跨缝直线：梯度均值下限、相干度下限。
_THRESHOLD = .04
_COHERENCE = .6
# 配对：两侧斜率最大差、斜率差和两侧灰度差的容许尺度。
_MAX_TURN = .8
_TURN_SCALE = .5
_SHADE_SCALE = .3
_MIN_DENSITY = .5
# 预测落点的离散度，随间距增大。
_SPREAD = .7, .04
_SECTION = 64
_SECTION_FLOOR = .3
_PRIOR = .1
# 决策：每像素间距的代价、各尺度及总领先量、最小改动、原有间距时的总领先量、对照组领先量。
_GAP_COST = .1
_MAX_PAIRS = 40000
_SCALE_MARGIN = 3.0
_TOTAL_MARGIN = 8.0
_MIN_CHANGE = 8
_KEEP_GAP_MARGIN = 25.0
_NULL_MARGIN = 5.0
# 计票最高的间距上，相距至少 _MIN_CHANGE 的另一位移在两种深度都达到最高票的这一比例时，组合不唯一。
_RIVAL = 1 / 3

# 只改位移：计票最高处的间距与原建议相差不超过 _SHIFT_GAP、位移至少差 _MIN_SHIFT 时，不要求两种深度都领先。
# 满屏网点时浅层有几百条线在偶然水平上投票，它的领先量只是噪声，不应否决深层少数几条长直线给出的位移；
# 所以深层领先 _STRONG_MARGIN、浅层落后不超过 _OPPOSE 即可，对照组领先量也放宽到 _SHIFT_NULL。
# 只有浅层领先不算：几十处细碎边缘可能碰巧对齐，丢了一条装订边时斜线也会在错开的位移上接上。
# 再由密集相关作第二个独立证据：原间距上相关最高处与计票相差不超过 _SHIFT_AGREE，
# 相关度不低于 _SHIFT_DENSE，且比原位高出 _SHIFT_GAIN。
# 与原位比较时位移只取 ±1：新位置只差三五像素时，它的半边峰会落进原建议附近的 ±3 范围。
# 两页内缘去掉的白边超过 _SHIFT_TRIM 像素时，两侧画面原本隔着一段白纸，几条线隔空碰巧对齐不足为证。
_SHIFT_GAP = 6
_MIN_SHIFT = 3
_STRONG_MARGIN = 2.25
_OPPOSE = 1.0
_SHIFT_NULL = 2.5
_SHIFT_AGREE = 3
_SHIFT_DENSE = .3
_SHIFT_GAIN = .15
_SHIFT_TRIM = 3
# 只改位移超过 _WIDE_SHIFT 像素时，原间距再加 _SHIFT_SPAN 处同一位移的相关也须不低于 _SHIFT_DENSE。
# 近乎水平的线放宽间距后仍接得上；斜线隔着一条丢失的装订边、在错开十几像素处碰巧接上时，加宽间距就对不上。
# 这时缺的是间距，位移过大又不留缝观感差，不单独改位移。
_WIDE_SHIFT = 15
_SHIFT_SPAN = 10
# 只改位移的另一条路，看计票图的形状而不看各深度的领先量：计票最高处离原间距不超过 _SHIFT_GAP、
# 位移至少差 _MIN_CHANGE，原间距附近另一位移（含原位）和对照组都比它低 _RIDGE_MARGIN，
# 且间距再加宽 _SHIFT_SPAN 以上时沿任何斜率的票数都不到它的 _RIDGE_DROP。几种斜率的线只在这一间距同时接上，
# 间距就由线条定在原建议附近；同一斜率的线隔着缺条碰巧接上时，加宽间距票数不减。
# 扫描歪斜时贴缝十来行可能整段是白纸，浅层和贴缝几行都看不到画面，所以这条路不要求两种深度都领先、
# 也不要求内缘相邻；密集相关在贴缝几行或紧接着的下一段行上任一处与计票相符即可。
_RIDGE_MARGIN = 3.0
_RIDGE_DROP = .5

# 缺条判断：密集相关的取样行、平滑尺度、可外推的斜率上限、对照位移。
_DENSE_ROWS = 10
_DENSE_SIGMA = 1.5
_TENSOR_SIGMA = 3.0
_DENSE_SLOPE = 2.0
_SHIFTS = (.25, .5, .75)
# 原位相关度、原位配对比例、最佳组合超过对照组的幅度均低于下限时才留缝。
_BROKEN = .06
_MATCHED = .16
_CHANCE = .1
MISSING_GAP = 27
# 每页贴缝处线条权重下限（按每 64 像素一段计的覆盖比例）。
_MIN_SIDE = .1
# 剖面取第 2 行；起伏下限；两页剖面在任何位移下都至少相当于相隔 12 像素才算缺条，
# 且页内相隔这么远的两行沿缝错开 ±2 像素内的相关系数平均仍不低于 .2。
_LAG_ROW = 2
_LAG_SLACK = 2
_FLAT = .02
_MIN_APART = 12
_LONG = .2
# 每页剖面与相邻一行的相关系数下限，以及页内最不像的一行比两页之间至多像多少。
_NEAR = .5
_ALIKE = .5
# 观感取舍：计票得分不低于新组合的一半，且相关度比新组合所在间距至多低 .05，才算同样接得上。
_KEEP_VOTE = .5
_KEEP_DENSE = .05
# 断线：在新组合处落点相差 3 像素内的同伴算原同伴；换位置后错开超过 1.5 像素看得出，5 像素算完全断开。
_SUPPORT = 3
_BREAK = 1.5, 5
# 候选须保住新组合处配上的线的权重比例，以及这些线全部断开时折合的像素代价。
# 比例低于约 .75 时，几组斜率的线里权重较小的一组会为少留缝整组错开十几像素；
# 高于约 .8 又会排除实际页面上斜线稍有错开、观感却最好的小间距组合。
_KEEP_LINES = .75
_BREAK_COST = 26
# 每像素黑缝另计的代价，以及改用更大间距须降低的最少代价。
_GAP_TAX = .1
_MIN_GAIN = 1.5


def _parabolic(a, m, b):
    den = a - 2*m + b
    ok = den < -1e-9
    return np.where(ok, .5*(a - b) / np.where(ok, den, -1), 0).clip(-.5, .5)


def _refine(grad, pos, slope, rows, window=1.6, max_error=.9, share=.7):
    """逐行找梯度峰并拟合直线。不够直、缺行多或斜率不符的线丢弃。"""
    depth, length = grad.shape
    predicted = pos[None, :] + slope[None, :] * rows[:, None]
    index = np.clip(np.floor(predicted).astype(int)[:, :, None] + np.arange(-2, 4), 1, length - 2)
    r = np.arange(depth)[:, None, None]
    v, left, right = grad[r, index], grad[r, index - 1], grad[r, index + 1]
    peak = (v > left) & (v >= right) & (v > 0) & (abs(index - predicted[:, :, None]) <= window)
    best = np.where(peak, v, -np.inf).argmax(axis=2)[:, :, None]
    found = np.take_along_axis(peak, best, 2)[:, :, 0]
    x = (np.take_along_axis(index, best, 2)[:, :, 0]
         + _parabolic(*(np.take_along_axis(p, best, 2)[:, :, 0] for p in (left, v, right))))
    w = found.astype(np.float64)
    count = w.sum(0)
    n = np.maximum(count, 1)
    k = rows[:, None]
    k_mean = (w * k).sum(0) / n
    x_mean = (w * x).sum(0) / n
    var = (w * (k - k_mean)**2).sum(0)
    fitted = np.where(var > 0, (w * (k - k_mean) * (x - x_mean)).sum(0) / np.maximum(var, 1e-9), slope)
    start = x_mean - fitted * k_mean
    error = np.sqrt((w * (x - (start + fitted * k))**2).sum(0) / n)
    ok = (count >= share * depth) & (error < max_error) & (abs(fitted - slope) < .3)
    return start, fitted, ok


def _crossings(gray, start, depth, sigma):
    """用斜向叠加找跨缝直线，返回外推到第 0 行的位置、斜率、明暗极性、强度和两侧灰度。"""
    smooth = gaussian_filter(gray[:start + depth + 6], (.6*sigma, sigma))
    grad = np.zeros_like(smooth)
    grad[:, 1:-1] = (smooth[:, 2:] - smooth[:, :-2]) / 2
    band = grad[start:start + depth]
    length = band.shape[1]
    rows = np.arange(depth) - (depth - 1) / 2
    pad = int(np.ceil(abs(_SLOPES).max() * depth / 2)) + 2
    padded = np.pad(band, ((0, 0), (pad, pad)))
    magnitude = np.abs(padded)
    stack = np.empty((len(_SLOPES), length), np.float32)
    total = np.empty((len(_SLOPES), length), np.float32)
    for i, s in enumerate(_SLOPES):
        acc = np.zeros(length, np.float32)
        acc_abs = np.zeros(length, np.float32)
        for r in range(depth):
            shift = s * rows[r]
            f = int(np.floor(shift))
            t = shift - f
            at = pad + f
            acc += (1-t) * padded[r, at:at + length] + t * padded[r, at + 1:at + 1 + length]
            acc_abs += (1-t) * magnitude[r, at:at + length] + t * magnitude[r, at + 1:at + 1 + length]
        stack[i] = acc / depth
        total[i] = acc_abs / depth
    middle = smooth[start + depth // 2]
    p = np.arange(length, dtype=np.float32)
    found = []
    for sign in (1, -1):
        v = stack * sign
        peak = (v == maximum_filter(v, size=(3, 5), mode="nearest")) & (v > _THRESHOLD) & (v > _COHERENCE * total)
        si, pi = np.nonzero(peak)
        last = v.shape[0] - 1
        ds = _parabolic(v[np.clip(si - 1, 0, last), pi], v[si, pi], v[np.clip(si + 1, 0, last), pi])
        dp = _parabolic(v[si, np.clip(pi - 1, 0, length - 1)], v[si, pi], v[si, np.clip(pi + 1, 0, length - 1)])
        slope = _SLOPES[si] + ds * (_SLOPES[1] - _SLOPES[0])
        pos = pi + dp
        if si.size:
            pos, slope, ok = _refine(band * sign, pos, slope, rows)
            si, pi, pos, slope = si[ok], pi[ok], pos[ok], slope[ok]
        found.append((pos - slope * (start + (depth - 1) / 2), slope, np.full(si.size, sign, np.int8),
                      v[si, pi], np.interp(pos - 4, p, middle), np.interp(pos + 4, p, middle)))
    y, s, polarity, weight, low, high = (np.concatenate(x) for x in zip(*found))
    return dict(y=y, s=s, polarity=polarity, weight=weight, low=low, high=high)


def _pairs(a, b):
    """同极性、两侧斜率相符、两侧灰度相近的线才可能是同一条。"""
    sa, sb = -a["s"], b["s"]
    # 先按位置差粗筛，只比较可能在允许的位移和间距内相接的线，免得网点页两两比较。
    steep = max(abs(sa).max(initial=0), abs(sb).max(initial=0))
    reach = _OFFSETS[-1] + 10 + steep * (AUTO_MAX_GAP + 2)
    order = np.argsort(b["y"], kind="stable")
    lo = np.searchsorted(b["y"][order], a["y"] - reach, "left")
    count = np.searchsorted(b["y"][order], a["y"] + reach, "right") - lo
    i = np.repeat(np.arange(len(sa)), count)
    j = order[np.arange(count.sum()) - np.repeat(np.cumsum(count) - count - lo, count)]
    keep = np.lexsort((j, i))
    i, j = i[keep], j[keep]
    turn = abs(sa[i] - sb[j])
    s = (sa[i] + sb[j]) / 2
    d = a["y"][i] - b["y"][j]
    low = d + np.minimum(s, s * (AUTO_MAX_GAP + 2))
    high = d + np.maximum(s, s * (AUTO_MAX_GAP + 2))
    ok = ((a["polarity"][i] == b["polarity"][j]) & (turn < _MAX_TURN)
          & (high > _OFFSETS[0] - 10) & (low < _OFFSETS[-1] + 10))
    i, j, turn, s, d = i[ok], j[ok], turn[ok], s[ok], d[ok]
    shade = abs(a["low"][i] - b["low"][j]) + abs(a["high"][i] - b["high"][j])
    quality = np.exp(-(turn / _TURN_SCALE)**2) * np.exp(-(shade / _SHADE_SCALE)**2)
    return i, j, d, s, quality


def _ratios(i, j, d, s, quality, counts):
    """每条线在各组合下的同伴密度与偶然密度之比。"""
    width = len(_OFFSETS) + 2 * _PAD
    out = []
    for index, n in zip((i, j), counts):
        ratio = np.zeros((len(_GAPS), n, len(_OFFSETS)), np.float32)
        if len(index) and n:
            seen = np.maximum(1, np.bincount(index, minlength=n))
            window = 112 + (AUTO_MAX_GAP) * np.bincount(index, abs(s), minlength=n) / seen
            chance = np.maximum(np.bincount(index, quality, minlength=n), _MIN_DENSITY) / window
            for g in _GAPS:
                c = d + s * (g + 1) - _OFFSETS[0] + _PAD
                ok = (c >= 0) & (c < width - 1)
                c, q, k = c[ok], quality[ok], index[ok]
                f = np.floor(c).astype(int)
                t = c - f
                flat = k * width + f
                grid = (np.bincount(flat, q * (1-t), minlength=n * width + 1)[:n * width]
                        + np.bincount(flat + 1, q * t, minlength=n * width + 1)[:n * width]).reshape(n, width)
                spread = np.hypot(_SPREAD[0], _SPREAD[1] * (g + 1))
                ratio[g] = (gaussian_filter1d(grid, spread, axis=1, mode="constant", truncate=3)
                            [:, _PAD:_PAD + len(_OFFSETS)] / chance[:, None])
        out.append(ratio)
    return out


def _section_weights(lines, length):
    # 每 64 像素的权重归一，避免一片密集网点主导。
    k = np.floor(np.clip(lines["y"], 0, length - 1) / _SECTION).astype(int)
    total = np.bincount(k, lines["weight"], minlength=k.max() + 1 if k.size else 1)
    return lines["weight"] / np.maximum(_SECTION_FLOOR, total[k])


def _score(a, b, length):
    """返回 (配对, 各线的同伴比值, 计票图)。配对过多时返回 None：密集网点之类的纹理，配对既慢又不可靠。"""
    pairs = _pairs(a, b)
    if len(pairs[0]) > _MAX_PAIRS:
        return None
    ratios = _ratios(*pairs, (len(a["y"]), len(b["y"])))
    # 对数饱和，每条线大约只计一次，相当于软性的一一对应。偶然水平的同伴密度计 0。
    return pairs, ratios, sum(np.einsum("i,gio->go", _section_weights(lines, length), np.log1p(_PRIOR * (r - 1)))
                              for lines, r in zip((a, b), ratios))


def _shifted(lines, shift, length):
    return dict(lines, y=(lines["y"] + shift) % length)


def _leads(maps, gi, oi, old, og, oo, adjacent):
    """计票最高处 (gi, oi) 是否明显胜过原建议。返回 None（不胜过）、"joint"（联合改写）或 "shift"（只改位移）。"""
    if abs(_OFFSETS[oi] - old[0]) >= _MIN_CHANGE or abs(gi - old[1]) >= _MIN_CHANGE:
        # 新组合须在每种深度都明显胜过原建议附近（间距 ±6、位移 ±3）的最好组合。
        margins = [float(m[gi, oi] - maximum_filter(m, size=(13, 7), mode="nearest")[og, oo]) for m in maps]
        if (min(margins) >= _SCALE_MARGIN and sum(margins) >= _TOTAL_MARGIN
                and (old[1] == 0 or sum(margins) >= _KEEP_GAP_MARGIN)):
            return "joint"
    if not adjacent or abs(gi - og) > _SHIFT_GAP or abs(_OFFSETS[oi] - old[0]) < _MIN_SHIFT:
        return None
    near = slice(max(0, og - _SHIFT_GAP), og + _SHIFT_GAP + 1), slice(max(0, oo - 1), oo + 2)
    shallow, deep = (float(m[gi, oi] - m[near].max()) for m in maps)
    if (deep >= _STRONG_MARGIN and shallow >= -_OPPOSE
            and (old[1] == 0 or shallow + deep >= _KEEP_GAP_MARGIN)):
        return "shift"
    return None


def _ridge(full, total, gi, oi, old, og):
    """计票最高处 (gi, oi) 是否在原间距附近明显领先，且票数随间距加宽而下降。full 为不截间距的计票图。

    间距已近上限、量不出下降时不判断。
    """
    offset = _OFFSETS[oi]
    if abs(gi - og) > _SHIFT_GAP or abs(offset - old[0]) < _MIN_CHANGE:
        return False
    wider = np.arange(gi + _SHIFT_SPAN, len(_GAPS))
    if not len(wider):
        return False
    peak = total[gi, oi]
    rival = total[max(0, og - _SHIFT_GAP):og + _SHIFT_GAP + 1, abs(_OFFSETS - offset) >= _MIN_CHANGE].max()
    # 从峰出发沿任何斜率能到达的范围。
    reach = abs(_OFFSETS - offset) <= _SLOPES[-1] * (wider - gi)[:, None] + 1
    return peak - rival >= _RIDGE_MARGIN and full[wider][reach].max() < _RIDGE_DROP * peak


def _crossing_vote(a, b, old, max_gap, adjacent):
    """返回 (新组合或 None, 是否只改位移, 计票图, 原位配对比例, 各尺度两页的线权重、比值和配对, 脊线组合或 None)。

    adjacent 为假时两页内缘去掉过较宽的白边，不单独改位移；只改位移的组合还须由 _shift_offset 用密集相关确认。
    配对为本页线序号、位置差、平均斜率和两侧斜率之差，供 _held 推算各组合下的落点。
    脊线组合为 _ridge 认可时原间距上的 (位移, 原间距)，同样须由密集相关确认。
    """
    length = a.shape[1]
    scales, maps, lines, matched = [], [], [], None
    for start, depth, sigma in _SCALES:
        la, lb = _crossings(a, start, depth, sigma), _crossings(b, start, depth, sigma)
        voted = _score(la, lb, length)
        if voted is None:
            return None, False, None, None, None, None
        (i, j, d, s, _), ratios, votes = voted
        maps.append(votes)
        turn = abs(la["s"][i] + lb["s"][j])
        lines += [(_section_weights(x, length), r, k, d, s, turn) for x, r, k in zip((la, lb), ratios, (i, j))]
        scales.append((la, lb))
        if matched is None:
            matched = _matched_share(la, lb, ratios, length, old[0])
    full = sum(maps)
    gi, oi = np.unravel_index(np.argmax(full - _GAP_COST * _GAPS[:, None]), full.shape)
    maps = [m[:max_gap + 1] for m in maps]
    total = sum(maps)
    if gi > max_gap:
        # 最可信的间距超出可加范围时，范围内的次优点往往只对上部分线条。
        return None, False, total, matched, lines, None
    og = int(np.clip(old[1], 0, max_gap))
    oo = int(np.clip(old[0], _OFFSETS[0], _OFFSETS[-1])) - _OFFSETS[0]
    lead = _leads(maps, gi, oi, old, og, oo, adjacent)
    ridge = lead != "joint" and _ridge(full, total, gi, oi, old, og)
    if lead is None and not ridge:
        return None, False, total, matched, lines, None
    # 计票最高的组合所在间距上，另有位移也得到相当的票数，说明线条并不指向唯一的组合：
    # 网点、排线按周期重复，或几组斜率不同的线各在一处接上（真实间距超出可加范围）。
    # 不计间距代价：几组线在范围内相交时，交点票数最高且只有一处接得上。
    pg, po = np.unravel_index(np.argmax(total), total.shape)
    far = abs(_OFFSETS - _OFFSETS[po]) >= _MIN_CHANGE
    if all(m[pg, far].max() >= _RIVAL * m[pg, po] for m in maps):
        return None, False, total, matched, lines, None
    # 把第二页的线沿缝错开，得分须明显高于这种偶然配对。错开后配对过多时同样不作判断。
    chance = -np.inf
    for f in _SHIFTS:
        voted = [_score(la, _shifted(lb, f * length, length), length) for la, lb in scales]
        if any(v is None for v in voted):
            return None, False, total, matched, lines, None
        chance = max(chance, float(sum(votes for _, _, votes in voted)[:max_gap + 1].max()))
    if lead is not None and total[gi, oi] - chance < (_SHIFT_NULL if lead == "shift" else _NULL_MARGIN):
        lead = None
    if ridge and total[gi, oi] - chance >= _RIDGE_MARGIN:
        # 间距不变，位移取原间距上这条脊附近票数最高处。
        near = np.flatnonzero(abs(_OFFSETS - _OFFSETS[oi]) <= _SHIFT_AGREE)
        ridge = int(_OFFSETS[near[np.argmax(total[og, near])]]), og
    else:
        ridge = None
    new = None if lead is None else (int(_OFFSETS[oi]), int(gi))
    return new, lead == "shift", total, matched, lines, ridge


def _shift_offset(dense, new, old, span=True):
    """密集相关在原间距上的最高处与计票相符、明显高于原位时，返回 (该位移, 原间距)，否则返回 None。

    span 为假时计票已表明间距定在原建议附近，不再要求放宽间距后仍接得上。
    """
    row = dense[:, old[1]]
    best = int(np.argmax(row))
    offset = int(_OFFSETS[best])
    if (abs(offset - new[0]) > _SHIFT_AGREE or abs(offset - old[0]) < _MIN_SHIFT
            or row[best] < _SHIFT_DENSE or row[best] - row[old[0] - _OFFSETS[0]] < _SHIFT_GAIN):
        return None
    wider = dense[best, min(old[1] + _SHIFT_SPAN, dense.shape[1] - 1)]
    if span and abs(offset - old[0]) > _WIDE_SHIFT and wider < _SHIFT_DENSE:
        return None
    return offset, old[1]


def _matched_share(a, b, ratios, length, offset):
    """原位贴合（间距 0~2、位移 ±1）时找到同伴的线所占权重。任一页贴缝处线条太少时返回 None。"""
    weights = [_section_weights(lines, length) for lines in (a, b)]
    if min(w.sum() for w in weights) < _MIN_SIDE * length / _SECTION:
        return None
    total = sum(w.sum() for w in weights)
    o = offset - _OFFSETS[0]
    near = slice(max(0, o - 1), o + 2)
    return float(sum((w * (r[:3, :, near].max(axis=(0, 2)) > 3)).sum()
                     for w, r in zip(weights, ratios) if len(w)) / total)


def _orientations(strip, sign, first=1):
    """各像素沿自身走向外推到内缘的位置、斜率和沿缝梯度。取样行从第 first 行起。"""
    rows = min(strip.shape[0], first + _DENSE_ROWS + int(3 * _TENSOR_SIGMA) + 1)
    ink = gaussian_filter(1 - strip[:rows] @ np.float32([.299, .587, .114]), _DENSE_SIGMA, mode="nearest")
    across = sobel(ink, axis=0, mode="nearest") / 8
    along = sobel(ink, axis=1, mode="nearest") / 8
    jdd = gaussian_filter(across * across, _TENSOR_SIGMA, mode="nearest")
    jdt = gaussian_filter(across * along, _TENSOR_SIGMA, mode="nearest")
    jtt = gaussian_filter(along * along, _TENSOR_SIGMA, mode="nearest")
    slope = -jdt / (jtt + 1e-7)
    coherence = np.sqrt((jdd - jtt)**2 + 4 * jdt**2) / (jdd + jtt + 1e-7)
    # 第 0 行常有扫描或裁切痕迹。
    part = slice(first, min(first + _DENSE_ROWS - 1, rows))
    slope, coherence, along = slope[part], coherence[part], along[part]
    depth = np.arange(first, first + slope.shape[0], dtype=np.float32)[:, None]
    y = np.arange(strip.shape[1], dtype=np.float32)[None, :] - slope * depth
    s = sign * slope
    ok = np.abs(s) < _DENSE_SLOPE
    return y[ok], s[ok], (along * coherence)[ok]


def _splat(pos, value, n, pad):
    p = pos + pad
    i = np.floor(p).astype(np.int64)
    t = p - i
    ok = (i >= 0) & (i < n - 1)
    i, t, value = i[ok], t[ok], value[ok]
    out = np.bincount(i, value * (1-t), minlength=n)
    out[:n] += np.bincount(i + 1, value * t, minlength=n)[:n]
    return out[:n]


def _dense_maps(a, b, max_gap, first=1):
    """两页沿走向外推到缝中间后的归一化互相关，以及把第二页沿缝错开的对照组。"""
    length = a.shape[1]
    ya, sa, wa = _orientations(a, -1, first)
    yb, sb, wb = _orientations(b, 1, first)
    pad = MAX_OFFSET + int(np.ceil(_DENSE_SLOPE * (max_gap + 1) / 2)) + 8
    n = int(np.ceil((length + 2 * pad) / 64) * 64)
    ha = np.empty((max_gap + 1, n))
    hb = np.empty((max_gap + 1, n))
    for g in range(max_gap + 1):
        half = (g + 1) / 2
        ha[g] = _splat(ya + sa * half, wa, n, pad)
        hb[g] = _splat(yb - sb * half, wb, n, pad)
    energy = np.sqrt((ha * ha).sum(1).mean() * (hb * hb).sum(1).mean()) + 1e-12
    c = np.fft.irfft(np.fft.rfft(ha, axis=1) * np.conj(np.fft.rfft(hb, axis=1)), n=n, axis=1) / energy
    shifts = _OFFSETS
    score = c[:, shifts % n].T
    chance = max(float(c[:, (shifts + int(round(f * length))) % n].max()) for f in _SHIFTS)
    return score, chance


def _held(lines, new, choices):
    """新组合处配上的线（同伴比值大于 3）换到各候选组合时，返回未断开的权重比例和平均断开程度。

    原同伴的落点随间距按斜率移动，两侧斜率之差的一半说不准，不算错开；另有同伴落在候选处也算接上。
    """
    (g, o), (h, p) = new, np.array(choices).T
    kept, broken, base = np.zeros(len(h)), np.zeros(len(h)), 0.0
    for w, r, k, d, s, turn in lines:
        if not len(w):
            continue
        mine = r[g, :, max(0, o - 1):o + 2].max(axis=1) > 3
        on = mine[k]
        k, d, s, turn = k[on], d[on], s[on], turn[on]
        # 各配对在新组合处和各候选处的落点残差。
        here = d + s * (g + 1) - _OFFSETS[o]
        there = d + s * (h[:, None] + 1) - _OFFSETS[p][:, None]
        # 原同伴看落点的变化，其余同伴看残差；每条线取错开最小的同伴。
        moved = np.maximum(0, abs(there - here) - turn * abs(h - g)[:, None] / 2)
        miss = np.where(abs(here) <= _SUPPORT, np.minimum(moved, abs(there)), abs(there))
        off = np.full((len(h), len(w)), np.inf)
        np.minimum.at(off, (np.arange(len(h))[:, None], k), miss)
        off, weight = off[:, mine], w[mine]
        base += weight.sum()
        kept += (off < _BREAK[1]) @ weight
        broken += np.clip((off - _BREAK[0]) / (_BREAK[1] - _BREAK[0]), 0, 1) @ weight
    if base <= 0:
        return np.ones(len(h)), np.zeros(len(h))
    return kept / base, broken / base


def _apart(a, b):
    """两页贴缝剖面在任何位移下最像的程度相当于同一页内相隔多远的两行，折算成两页间缺的宽度。

    页内两行也取允许位移内最像的一处，与两页之间对等比较。
    纹理在十几像素内就不再相似时，对不上只说明缺口不止几像素，不能证明缺了整条装订边。
    缺条两侧是同一片画面，每页都由相邻行很像渐渐变得和两页之间差不多。逐行都不像的细噪点量不出距离；
    一路都比两页之间像得多的网点、横线、成排直线，说明两页本是不同的画面。
    任一页剖面没有起伏，或不满足上述条件时返回 None。
    """
    rows = [gaussian_filter1d(x.mean(axis=2), 1.0, axis=1) for x in (a, b)]
    if min(x[_LAG_ROW].std() for x in rows) < _FLAT:
        return None
    across = np.fmax.reduce(_similar(rows[0][_LAG_ROW], rows[1][_LAG_ROW])[0])
    depth = min(len(x) for x in rows)
    local = slice(MAX_OFFSET - _LAG_SLACK, MAX_OFFSET + _LAG_SLACK + 1)
    near, best = [], []
    for x in rows:
        c = _similar(x[_LAG_ROW + 1:depth], x[_LAG_ROW])
        near.append(np.fmax.reduce(c[:, local], axis=1))
        best.append(np.fmax.reduce(c, axis=1))
    near, best = np.array(near), np.array(best)
    if (near[:, 0] < _NEAR).any() or (np.fmin.reduce(best, axis=1) > across + _ALIKE).any():
        return None
    # 两页取平均，某页该行没有起伏时只看另一页。
    near, best = ((np.fmax(*w) + np.fmin(*w)) / 2 for w in (near, best))
    base = 2 * _LAG_ROW + 1
    if not near[base + _MIN_APART - 1] >= _LONG:
        return None
    lag = next((k for k, v in enumerate(best, 1) if v <= across), depth - _LAG_ROW)
    return lag - base


def _similar(p, q):
    """各条剖面 p 与剖面 q 在允许的各位移下重叠部分的相关系数（p 的 t 处对 q 的 t - 位移处）。

    重叠部分任一边没有起伏时为 nan。
    """
    p, q = (np.atleast_2d(x).astype(np.float64) for x in (p, q))
    length = q.shape[1]
    n = 1 << (length + MAX_OFFSET).bit_length()
    dot = np.fft.irfft(np.fft.rfft(p, n) * np.conj(np.fft.rfft(q, n)), n)[:, _OFFSETS % n]
    m = length - abs(_OFFSETS)

    def moments(x, start):
        s1 = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
        s2 = np.pad(np.cumsum(x * x, axis=1), ((0, 0), (1, 0)))
        total = s1[:, start + m] - s1[:, start]
        return total, s2[:, start + m] - s2[:, start] - total**2 / m

    sp, vp = moments(p, np.maximum(_OFFSETS, 0))
    sq, vq = moments(q, np.maximum(-_OFFSETS, 0))
    flat = np.minimum(vp, vq) < _FLAT**2 * m
    return np.where(flat, np.nan, (dot - sp * sq / m) / np.sqrt(np.maximum(vp * vq, 1e-30)))


def _balanced(votes, dense, new, lines):
    """沿新组合所在的接缝线比较观感：黑缝宽度和两页错开量取较大者，取最小的一处。

    线条近乎横穿时各间距的位移相同，自然不加缝；线条斜穿时才拿位移换间距，换到两者相当为止。
    不同斜率的线已定出组合时，换位置会让另一些线断开，所以候选须保住新组合处配上的大部分线，
    断开的程度也折成代价；新组合所在间距以及计票不低于新组合的候选接上的线并不比新组合少，不受此限。
    黑缝另计少量代价，换过去须明显更好，避免为一两像素的抖动多留缝。
    """
    o, g = new[0] - _OFFSETS[0], new[1]
    # 每种间距只看计票够格的位移中相关度最高的一个，即这条线在该间距下的位置。
    keep = votes >= _KEEP_VOTE * max(votes[g, o], 0)
    keep[g, o] = True
    masked = np.where(keep, dense.T, -np.inf)
    ridge = masked.argmax(axis=1)
    level = masked[np.arange(len(ridge)), ridge]
    gaps = np.flatnonzero(level >= level[g] - _KEEP_DENSE)
    # 1~2 像素的黑缝只是一条细黑线，不作为候选。
    gaps = gaps[(gaps == 0) | (gaps > 2) | (gaps == g)]
    held, broken = _held(lines, (g, o), [(h, ridge[h]) for h in gaps])
    fair = (votes[gaps, ridge[gaps]] >= votes[g, o]) | (gaps == g)
    cost = (np.maximum(gaps, abs(_OFFSETS[ridge[gaps]])) + _GAP_TAX * gaps
            + np.where(fair, 0, _BREAK_COST * broken))
    ok = fair | (held >= _KEEP_LINES)
    gaps, cost = gaps[ok], cost[ok]
    best = np.argmin(cost)
    if cost[0] - cost[best] < _MIN_GAIN:
        best = 0
    return int(_OFFSETS[ridge[gaps[best]]]), int(gaps[best])


def _decide(a, b, old, max_gap, adjacent=True):
    """a、b 为两页内缘条带（第 0 行贴缝，取值 0~1）。返回新组合，没有把握时返回 None。

    adjacent 为假时两页内缘去掉过较宽的白边，不单独改位移。
    """
    old = int(np.clip(old[0], -MAX_OFFSET, MAX_OFFSET)), int(np.clip(old[1], 0, max_gap))
    new, shift, votes, matched, lines, ridge = _crossing_vote(a.mean(axis=2), b.mean(axis=2), old, max_gap,
                                                              adjacent)
    strip = not old[1] and matched is not None and matched < _MATCHED and max_gap >= MISSING_GAP
    if new is None and ridge is None and not strip:
        return None
    dense, chance = _dense_maps(a, b, max_gap)
    if new is not None and not shift:
        return _balanced(votes, dense, new, lines)
    if strip and dense[old[0] - _OFFSETS[0], 0] < _BROKEN and dense.max() - chance < _CHANCE:
        apart = _apart(a, b)
        strip = apart is not None and apart >= _MIN_APART
    else:
        strip = False
    found = None if new is None or strip else _shift_offset(dense, new, old)
    if found is None and ridge is not None:
        # 密集相关只作印证，位移仍取计票：深处的行外推到缝上不如直线准。
        # 贴缝几行是白纸时，紧接着的下一段行仍看得到画面。
        if (_shift_offset(dense, ridge, old, span=False)
                or _shift_offset(_dense_maps(a, b, max_gap, _DENSE_ROWS)[0], ridge, old, span=False)):
            found = ridge
    if found is None and strip:
        return old[0], MISSING_GAP
    return found


def choose_joint(pages, vertical, trim, suggestion, max_gap):
    """在 seam_fit 的建议 (位移, 间距) 之上联合估计。返回新组合，没有把握时返回 None。"""
    axis = int(vertical)
    lengths = [p.size[1 - axis] for p in pages]
    length = min(lengths)
    room = min(p.size[axis] - cut for p, cut in zip(pages, trim))
    max_gap = min(AUTO_MAX_GAP, max_gap)
    # 两页沿缝长度相差太多时，居中对齐的两条条带本身就对不上。
    if length < _MIN_LENGTH or length < .85 * max(lengths) or room < _MIN_ROOM or max_gap < 0:
        return None
    strips = []
    for i, (page, cut) in enumerate(zip(pages, trim)):
        if page.mode != "RGB":
            with page.convert("RGB") as rgb:
                strips.append(_strip(rgb, vertical, i == 0, cut, length, min(_DEPTH, room)))
        else:
            strips.append(_strip(page, vertical, i == 0, cut, length, min(_DEPTH, room)))
    return _decide(*strips, suggestion, max_gap, max(trim) <= _SHIFT_TRIM)
