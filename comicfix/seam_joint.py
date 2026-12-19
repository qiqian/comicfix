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
原建议有间距、新组合又领先不到足以推翻它时，若原组合附近的票数并不比偶然配对高，原间距多半是在错开的位移上量出的，
就在新位移上重新测间距，再按上面的规则复核。
去过较宽白边的接缝，扫描歪斜时贴缝还留着一条斜白纸；贴缝取样看不出结果或判为缺条时，改从两页各自的画面边取样，
只采纳间距不变的结果，从画面边看接得上就不是缺条。
两页沿缝相对转了一点时各段要的位移线性漂移，取漂移直线在缝中点的位移，两端错开一样多。
原建议的位移照用时也这样检查，只是取有线条的那一截的中点。
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, maximum_filter, maximum_filter1d, minimum_filter1d,
                           sobel)

from .seam_fit import AUTO_MAX_GAP, MAX_OFFSET, _strip, choose_spacing

_OFFSETS = np.arange(-MAX_OFFSET, MAX_OFFSET + 1)
_GAPS = np.arange(AUTO_MAX_GAP + 1)
_PAD = 24
# 首行、行数、平滑尺度。两种深度分别计票，都须支持新组合（只改位移时另见下文）。
_SCALES = ((1, 8, 1.0), (3, 24, 1.5))
_SLOPES = np.arange(-2.4, 2.41, .1)
_DEPTH = 48
_MIN_ROOM = 33
_MIN_LENGTH = 192
# 去过较宽白边的页，扫描歪斜时贴缝仍会留一条斜白纸，贴缝几行看不到画面。这时跨缝直线和密集相关改从各页画面边起取样，
# 仍外推到贴缝，间距的含义不变。画面边的深度按以下几项估计：
# 灰度低于 _INK 算墨迹。
_INK = .6
# 沿缝每 _SECTION 像素一段，取段内第 _EDGE_SHALLOW 分位的起墨深度，即这段画面最靠缝的地方。
_EDGE_SHALLOW = 10
# 各段起墨深度的第 _EDGE_SHARE 分位作这页画面边：白纸宽窄不一，取宽处才能让大多数段都从画面里取样。
_EDGE_SHARE = 75
# 画面边不到 _MIN_EDGE 像素算贴缝就有画面，不另取样。
_MIN_EDGE = 4
# 白纸至多 _MAX_EDGE 像素宽，更深才起墨的段整段空白，不计；去过较宽白边的条带也多取这么多行。
_MAX_EDGE = 16

# 从画面边取样的结果与原间距相差不超过这么多像素时，多半是白纸宽窄不匀所致，改在原间距上再判断一次。
# 差得更多时，斜线在原间距上会偏开几像素，不采用。
_PIN_GAP = 3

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
# 贴缝画面像缺了装订边时，脊线在深层尺度上至少要有这么多票。
_RIDGE_DEEP = 3.0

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
# 扫描歪斜：去过较宽白边的接缝，两页沿缝相对转了一点时各段要的位移从一端到另一端线性变化，单一位移只能折中。
# 新组合沿缝分 _DRIFT_SECTIONS 段分别看。
_DRIFT_SECTIONS = 8
# 各段在定下的间距上取原位移 ±_DRIFT_REACH 内票数最高的位移。
_DRIFT_REACH = 24
# 票数不到 _DRIFT_VOTE 的段线条太少，不算。
_DRIFT_VOTE = 1.0
# 至少 _DRIFT_COUNT 段时才按票数加权拟合直线。
_DRIFT_COUNT = 4
# 偏离直线超过 _DRIFT_RESIDUAL 像素的段逐一剔除；直线两端相差至少 _MIN_CHANGE 像素时取直线在缝中点的位移，两端错开一样多。
_DRIFT_RESIDUAL = 4
# seam_fit 的位移照用时，比较两端位移相差至多 _SLANT_REACH 像素的各条直线。两端相差至少 _MIN_CHANGE、
# 在缝中点离原位移不超过 _DRIFT_REACH 的算倾斜的直线，其中得票最高的一条须至少有 _DRIFT_COUNT 段支持，得票不低于原位移（±_HOLD 像素）的 _SLANT_KEPT 倍、其他直线的 _SLANT_RIVAL 倍，且比其他直线多出
# _SLANT_MARGIN。两端都与它相差不到 _SLANT_APART 像素的不算其他直线。
# 原位移上接得上的段里，那几条线在这条直线上也须保住 _SLANT_HELD 的票数。
# 支持范围两头各舍去 _SLANT_TAIL 的票：远处独立的画面也会碰巧对上一两条线。两种取样得出的位移相差不超过 _SLANT_SAME 像素。
_SLANT_REACH = 30
_HOLD = 2
_SLANT_KEPT = 2
_SLANT_RIVAL = 1.4
_SLANT_MARGIN = 5
_SLANT_HELD = .5
_SLANT_APART = 8
_SLANT_TAIL = .1
_SLANT_SAME = 3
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

# 分段计票：两页扫描比例略有不同时各段要的位移沿缝线性漂移，线条又多是陡的速度线、按周期重复，
# 整条缝合起来计票既被摊薄、又不比偶然配对高。只在前面都没有结论、原建议为 (0, 0) 且贴缝留着白纸时，
# 改为每段单独计票，再拟合漂移直线。
# 条带深度：白纸最宽 _SEG_WHITE 像素，再留出两种深度取样的行数。
_SEG_DEPTH = 64
# 每段沿缝的长度；不足 _SEG_COUNT 段的短缝量不出漂移。
_SEG_LENGTH = 256
# 位移窗口比自动范围宽一倍，才量得出漂移两端；返回的位移仍不超过 MAX_OFFSET。
_SEG_OFFSETS = np.arange(-2 * MAX_OFFSET, 2 * MAX_OFFSET + 1)
# 白纸至多这么宽；更深才起墨的 64 像素段（对白框、空白处）按相邻段插值。
_SEG_WHITE = 32
# 白纸宽度取前后这么多个 64 像素段内最浅的起墨深度。
_SEG_NEAR = 2
# 贴合画面（间距 0）计票，另看加宽后的间距：加宽后明显更好时多半缺了画面，不按贴合定位移。
_SEG_GAPS = (0, 8, 16)
# 斜率绝对值不到这么多的近乎水平的线（分镜框、格线）没有斜率可比，两页各自的框线常在错开十几像素处碰巧对上：
# 它们可以为原位作证，单靠它们连成的漂移直线却不算，只用斜线再算一遍须得出相近的移位。
_SEG_FLAT = .05
# 配对上限放宽一倍：位移窗口宽了一倍。
_SEG_PAIRS = 2 * _MAX_PAIRS
# 对照组：第二页沿缝错开这些比例再计票。
_SEG_SHIFTS = (1/6, 1/3, 1/2, 2/3, 5/6)
# 各段取对照组票数的这一分位作偶然水平。
_SEG_CHANCE = 99
# 段内最高票须超出偶然水平这么多才算。
_SEG_FLOOR = .25
# 相距 _MIN_CHANGE 以上的次峰须不到最高票的这么多倍：排线、网点按周期重复时峰不唯一。
_SEG_UNIQUE = .6
# 每段至多计这么多票，一段很密的线不能独自撑起直线。
_SEG_CAP = 2.0
# 偏离漂移直线不超过这么多像素的段算支持。
_SEG_RESIDUAL = 6
# 漂移直线两端至多相差这么多像素（约 2% 的缩放）。
_SEG_DRIFT = 48
# 至少这么多段支持，且分布在缝中点两侧。
_SEG_COUNT = 4
# 两种深度各自也至少有这么多段落在直线上，即各自都连得出这条线，不靠单一深度的几处边缘撑起。
_SEG_EACH = 2
# 支持度须达到对照组和原位移附近直线的这么多倍，
_SEG_RATIO = 2.0
# 再加上这么多。
_SEG_MARGIN = 2.0
# 加宽间距后的直线支持度乘以这一比例仍超过贴合时，多半缺了画面，不按贴合定位移。
_SEG_KEEP = .75

# 两页都裁到画面的齐边时应当直接贴合，只剩位移未知，看两页边上的画面沿缝错开多少最像。取样从这两行起，
# 往里外推得远些，容许再偏 _FLUSH_DRIFT 像素；贴合处间距至多放宽到 _FLUSH_GAP，抵消裁切的误差。
_FLUSH_ROWS = 1, 11
_FLUSH_DRIFT = 2
_FLUSH_GAP = 3
# 间距已定，只找位移，范围可以放宽。整幅跨页两次扫描上下错开几十像素并不少见。
FLUSH_OFFSET = 2 * MAX_OFFSET
# 相似度的下限。不相干的两页在任何位移下都不到 .21。
_FLUSH_SCORE = .22
# 须达到相距 _MIN_CHANGE 以上的其他位移的这么多倍，横线等按周期重复的画面分不出是哪一个。
_FLUSH_RIVAL = 1.5
# 另有估计落在最高峰的这个范围内时，领先其他位移这么多倍即可。
_FLUSH_NEAR = 10
_FLUSH_LEAD = 1.1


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


def _shear(band, at, t, length):
    """band 各行按「斜率 × 行」错开 at + t 像素后取平均，返回各斜率在沿缝 length 处的均值。

    中间量用双精度，每加一行舍入回单精度。这一运算次序决定末位，改动会让临界的线时有时无。
    """
    wide = band.astype(np.float64)
    near, far = np.empty(length), np.empty(length)
    out = np.zeros((len(at), length), np.float32)
    for acc, starts, parts in zip(out, at, t):
        for row, i, part in zip(wide, starts, parts):
            np.multiply(row[i:i + length], 1 - part, out=near)
            np.multiply(row[i + 1:i + 1 + length], part, out=far)
            near += far
            acc += near
    out /= len(band)
    return out


def _shear_at(band, at, t, k, pos):
    """与 _shear 相同，只算第 k 种斜率在 pos 处的值。"""
    acc = np.zeros(len(k), np.float32)
    for r, row in enumerate(band):
        i, part = at[k, r] + pos, t[k, r]
        acc += (1 - part) * row[i] + part * row[i + 1]
    return acc / len(band)


def _crossings(gray, start, depth, sigma):
    """用斜向叠加找跨缝直线，返回外推到第 0 行的位置、斜率、明暗极性、强度和两侧灰度。"""
    # 换一组条件复核时常在同一条带上重找一遍，按内容记住最近的结果。
    rows = gray[:start + depth + 6]
    return _find_crossings(rows.tobytes(), rows.dtype.str, rows.shape, start, depth, sigma)


@lru_cache(maxsize=16)
def _find_crossings(data, dtype, shape, start, depth, sigma):
    smooth = gaussian_filter(np.frombuffer(data, dtype).reshape(shape), (.6*sigma, sigma))
    grad = np.zeros_like(smooth)
    grad[:, 1:-1] = (smooth[:, 2:] - smooth[:, :-2]) / 2
    band = grad[start:start + depth]
    length = band.shape[1]
    rows = np.arange(depth) - (depth - 1) / 2
    pad = int(np.ceil(abs(_SLOPES).max() * depth / 2)) + 2
    padded = np.pad(band, ((0, 0), (pad, pad)))
    shift = _SLOPES[:, None] * rows
    at = np.floor(shift).astype(int)
    part = shift - at
    at += pad
    stack = _shear(padded, at, part, length)
    magnitude = np.abs(padded)
    middle = smooth[start + depth // 2]
    p = np.arange(length, dtype=np.float32)
    found = []
    for sign in (1, -1):
        v = stack * sign
        si, pi = np.nonzero((v == maximum_filter(v, size=(3, 5), mode="nearest")) & (v > _THRESHOLD))
        # 相干度只需在少数候选处核对。
        ok = v[si, pi] > _COHERENCE * _shear_at(magnitude, at, part, si, pi)
        si, pi = si[ok], pi[ok]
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
    lines = dict(y=y, s=s, polarity=polarity, weight=weight, low=low, high=high)
    for x in lines.values():
        x.flags.writeable = False
    return lines


def _pairs(a, b, offsets=_OFFSETS):
    """同极性、两侧斜率相符、两侧灰度相近的线才可能是同一条。offsets 为要计票的位移。"""
    sa, sb = -a["s"], b["s"]
    # 先按位置差粗筛，只比较可能在允许的位移和间距内相接的线，免得网点页两两比较。
    steep = max(abs(sa).max(initial=0), abs(sb).max(initial=0))
    reach = offsets[-1] + 10 + steep * (AUTO_MAX_GAP + 2)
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
          & (high > offsets[0] - 10) & (low < offsets[-1] + 10))
    i, j, turn, s, d = i[ok], j[ok], turn[ok], s[ok], d[ok]
    shade = abs(a["low"][i] - b["low"][j]) + abs(a["high"][i] - b["high"][j])
    quality = np.exp(-(turn / _TURN_SCALE)**2) * np.exp(-(shade / _SHADE_SCALE)**2)
    return i, j, d, s, quality


def _ratios(i, j, d, s, quality, counts, offsets=_OFFSETS, gaps=_GAPS):
    """每条线在各组合（gaps 各间距、offsets 各位移）下的同伴密度与偶然密度之比。"""
    width = len(offsets) + 2 * _PAD
    out = []
    for index, n in zip((i, j), counts):
        ratio = np.zeros((len(gaps), n, len(offsets)), np.float32)
        if len(index) and n:
            seen = np.maximum(1, np.bincount(index, minlength=n))
            # 偶然密度按同伴可能落到的范围摊开：位移窗口两侧各加 8 像素，再加最宽间距上斜线带来的偏移。
            window = offsets[-1] - offsets[0] + 16 + AUTO_MAX_GAP * np.bincount(index, abs(s), minlength=n) / seen
            chance = np.maximum(np.bincount(index, quality, minlength=n), _MIN_DENSITY) / window
            for row, g in enumerate(gaps):
                c = d + s * (g + 1) - offsets[0] + _PAD
                ok = (c >= 0) & (c < width - 1)
                c, q, k = c[ok], quality[ok], index[ok]
                f = np.floor(c).astype(int)
                t = c - f
                flat = k * width + f
                grid = (np.bincount(flat, q * (1-t), minlength=n * width + 1)[:n * width]
                        + np.bincount(flat + 1, q * t, minlength=n * width + 1)[:n * width]).reshape(n, width)
                spread = np.hypot(_SPREAD[0], _SPREAD[1] * (g + 1))
                ratio[row] = (gaussian_filter1d(grid, spread, axis=1, mode="constant", truncate=3)
                              [:, _PAD:_PAD + len(offsets)] / chance[:, None])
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
    """计票最高处 (gi, oi) 是否明显胜过原建议。返回 None（不胜过）、"joint"（联合改写）、"shift"（只改位移）
    或 "regap"（改位移，间距须在新位移上重新测量）。"""
    regap = None
    if abs(_OFFSETS[oi] - old[0]) >= _MIN_CHANGE or abs(gi - old[1]) >= _MIN_CHANGE:
        # 新组合须在每种深度都明显胜过原建议附近（间距 ±6、位移 ±3）的最好组合。
        margins = [float(m[gi, oi] - _around(m, og, oo)) for m in maps]
        if min(margins) >= _SCALE_MARGIN and sum(margins) >= _TOTAL_MARGIN:
            if old[1] == 0 or sum(margins) >= _KEEP_GAP_MARGIN:
                return "joint"
            # 原有间距时领先不到 _KEEP_GAP_MARGIN，但位移也改了：原间距是在原位移上量出的，
            # 若原组合附近的票数本身不比偶然配对高（由 _crossing_vote 核对），就在新位移上重新测间距。
            if abs(_OFFSETS[oi] - old[0]) >= _MIN_CHANGE:
                regap = "regap"
    if not adjacent or abs(gi - og) > _SHIFT_GAP or abs(_OFFSETS[oi] - old[0]) < _MIN_SHIFT:
        return regap
    near = slice(max(0, og - _SHIFT_GAP), og + _SHIFT_GAP + 1), slice(max(0, oo - 1), oo + 2)
    shallow, deep = (float(m[gi, oi] - m[near].max()) for m in maps)
    if (deep >= _STRONG_MARGIN and shallow >= -_OPPOSE
            and (old[1] == 0 or shallow + deep >= _KEEP_GAP_MARGIN)):
        return "shift"
    return regap


def _around(votes, og, oo):
    """原建议附近（间距 ±6、位移 ±3）的最高票。"""
    return votes[max(0, og - 6):og + 7, max(0, oo - 3):oo + 4].max()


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


def _crossing_vote(a, b, old, max_gap, adjacent, edges=(0, 0), pinned=False):
    """返回 (新组合或 None, _leads 的判断, 计票图, 原位配对比例, 各尺度两页的线权重、比值和配对, 脊线组合或 None)。

    adjacent 为假时两页内缘去掉过较宽的白边，按领先量只改位移的组合不成立；只改位移的组合还须由 _shift_offset 用密集相关确认。
    edges 为两页画面边的深度，跨缝直线从那里起取样。pinned 为真时只看原间距上的最高处，
    整张计票图最高处的间距须与它相差不超过 _PIN_GAP。
    配对为本页线序号、位置差、平均斜率和两侧斜率之差，供 _held 推算各组合下的落点；另附各线沿缝的位置，供 _drift 分段。
    脊线组合为 _ridge 认可时的 (计票最高处的位移, 原间距, 深层票数)，不看内缘是否相邻，同样须由密集相关确认。
    """
    length = a.shape[1]
    scales, maps, lines, matched = [], [], [], None
    for start, depth, sigma in _SCALES:
        la, lb = _crossings(a, start + edges[0], depth, sigma), _crossings(b, start + edges[1], depth, sigma)
        voted = _score(la, lb, length)
        if voted is None:
            return None, None, None, None, None, None
        (i, j, d, s, _), ratios, votes = voted
        maps.append(votes)
        turn = abs(la["s"][i] + lb["s"][j])
        lines += [(_section_weights(x, length), r, k, d, s, turn, x["y"]) for x, r, k in zip((la, lb), ratios, (i, j))]
        scales.append((la, lb))
        if matched is None:
            matched = _matched_share(la, lb, ratios, length, old[0])
    full = sum(maps)
    gi, oi = np.unravel_index(np.argmax(full - _GAP_COST * _GAPS[:, None]), full.shape)
    maps = [m[:max_gap + 1] for m in maps]
    total = sum(maps)
    if gi > max_gap:
        # 最可信的间距超出可加范围时，范围内的次优点往往只对上部分线条。
        return None, None, total, matched, lines, None
    og = int(np.clip(old[1], 0, max_gap))
    oo = int(np.clip(old[0], _OFFSETS[0], _OFFSETS[-1])) - _OFFSETS[0]
    if pinned:
        if abs(gi - og) > _PIN_GAP:
            return None, None, total, matched, lines, None
        gi, oi = og, int(total[og].argmax())
    lead = _leads(maps, gi, oi, old, og, oo, adjacent)
    if pinned and lead == "regap":
        # 线条支持的间距就在原间距附近，不另测间距。
        return None, None, total, matched, lines, None
    ridge = lead != "joint" and _ridge(full, total, gi, oi, old, og)
    if lead is None and not ridge:
        return None, None, total, matched, lines, None
    # 计票最高的组合所在间距上，另有位移也得到相当的票数，说明线条并不指向唯一的组合：
    # 网点、排线按周期重复，或几组斜率不同的线各在一处接上（真实间距超出可加范围）。
    # 不计间距代价：几组线在范围内相交时，交点票数最高且只有一处接得上。
    pg, po = np.unravel_index(np.argmax(total), total.shape)
    far = abs(_OFFSETS - _OFFSETS[po]) >= _MIN_CHANGE
    if all(m[pg, far].max() >= _RIVAL * m[pg, po] for m in maps):
        return None, None, total, matched, lines, None
    # 把第二页的线沿缝错开，得分须明显高于这种偶然配对。错开后配对过多时同样不作判断。
    chance = -np.inf
    for f in _SHIFTS:
        voted = [_score(la, _shifted(lb, f * length, length), length) for la, lb in scales]
        if any(v is None for v in voted):
            return None, None, total, matched, lines, None
        chance = max(chance, float(sum(votes for _, _, votes in voted)[:max_gap + 1].max()))
    if lead == "regap" and sum(_around(m, og, oo) for m in maps) - chance >= _NULL_MARGIN:
        # 原组合附近的票数明显高于偶然配对，原间距是线条接上的结果，仍须领先 _KEEP_GAP_MARGIN 才改。
        lead = None
    if lead is not None and total[gi, oi] - chance < (_SHIFT_NULL if lead == "shift" else _NULL_MARGIN):
        lead = None
    if ridge and lead != "regap" and total[gi, oi] - chance >= _RIDGE_MARGIN:
        # 间距不变，位移取几种斜率的线的交点：原间距上各组线向两侧错开，该行的最高处只偏向其中一组。
        ridge = int(_OFFSETS[oi]), og, float(maps[-1][gi, oi])
    else:
        ridge = None
    new = None if lead is None else (int(_OFFSETS[oi]), int(gi))
    return new, lead, total, matched, lines, ridge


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


def _ink_depths(strip):
    """沿缝每 _SECTION 像素一段的起墨深度。"""
    gray = strip @ np.float32([.299, .587, .114])
    ink = gray < _INK
    first = np.where(ink.any(axis=0), ink.argmax(axis=0), gray.shape[0])
    count = len(first) // _SECTION
    return np.percentile(first[:count * _SECTION].reshape(count, _SECTION), _EDGE_SHALLOW, axis=1)


def _art_edge(strip):
    """贴缝白纸的宽度，即这页画面边的深度。"""
    shallow = _ink_depths(strip)
    shallow = shallow[shallow <= _MAX_EDGE]
    edge = int(np.percentile(shallow, _EDGE_SHARE)) if len(shallow) else 0
    # 跨缝直线最深的一种取样须仍在条带内。
    edge = min(edge, strip.shape[0] - max(start + depth for start, depth, _ in _SCALES) - 6)
    return edge if edge >= _MIN_EDGE else 0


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


def _dense_maps(a, b, max_gap, first=1, edges=(0, 0), offsets=_OFFSETS):
    """两页沿走向外推到缝中间后在 offsets 各位移上的归一化互相关，以及把第二页沿缝错开的对照组。

    各页从画面边再往里 first 行起取样。"""
    length = a.shape[1]
    ya, sa, wa = _orientations(a, -1, first + edges[0])
    yb, sb, wb = _orientations(b, 1, first + edges[1])
    pad = int(offsets[-1]) + int(np.ceil(_DENSE_SLOPE * (max_gap + 1) / 2)) + 8
    n = int(np.ceil((length + 2 * pad) / 64) * 64)
    ha = np.empty((max_gap + 1, n))
    hb = np.empty((max_gap + 1, n))
    for g in range(max_gap + 1):
        half = (g + 1) / 2
        ha[g] = _splat(ya + sa * half, wa, n, pad)
        hb[g] = _splat(yb - sb * half, wb, n, pad)
    energy = np.sqrt((ha * ha).sum(1).mean() * (hb * hb).sum(1).mean()) + 1e-12
    c = np.fft.irfft(np.fft.rfft(ha, axis=1) * np.conj(np.fft.rfft(hb, axis=1)), n=n, axis=1) / energy
    score = c[:, offsets % n].T
    chance = max(float(c[:, (offsets + int(round(f * length))) % n].max()) for f in _SHIFTS)
    return score, chance


def _held(lines, new, choices):
    """新组合处配上的线（同伴比值大于 3）换到各候选组合时，返回未断开的权重比例和平均断开程度。

    原同伴的落点随间距按斜率移动，两侧斜率之差的一半说不准，不算错开；另有同伴落在候选处也算接上。
    """
    (g, o), (h, p) = new, np.array(choices).T
    kept, broken, base = np.zeros(len(h)), np.zeros(len(h)), 0.0
    for w, r, k, d, s, turn, _ in lines:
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


def _drift(lines, found, length):
    """各段位移沿缝单调漂移时，返回漂移直线在缝中点的位移和原间距，否则原样返回 found。"""
    offset, gap = found
    bounds = np.linspace(0, length, _DRIFT_SECTIONS + 1)
    rows = np.zeros((_DRIFT_SECTIONS, len(_OFFSETS)))
    for w, r, _, _, _, _, y in lines:
        if len(w):
            part = np.clip(np.searchsorted(bounds, y, "right") - 1, 0, _DRIFT_SECTIONS - 1)
            np.add.at(rows, part, w[:, None] * np.log1p(_PRIOR * (r[gap] - 1)))
    rows[:, abs(_OFFSETS - offset) > _DRIFT_REACH] = -np.inf
    best = rows.argmax(axis=1)
    value = rows[np.arange(_DRIFT_SECTIONS), best]
    x = (bounds[:-1] + bounds[1:]) / 2 - length / 2
    y = _OFFSETS[best].astype(np.float64)
    ok = value >= _DRIFT_VOTE
    while ok.sum() >= _DRIFT_COUNT:
        slope, middle = np.polyfit(x[ok], y[ok], 1, w=np.sqrt(value[ok]))
        residual = np.where(ok, abs(y - middle - slope * x), -1)
        if residual.max() <= _DRIFT_RESIDUAL:
            return (int(round(middle)), gap) if abs(slope) * length >= _MIN_CHANGE else found
        ok[residual.argmax()] = False
    return found


def _slant(lines, old, length):
    """原位移 old 照用前，把各线的票沿「位移随缝线性变化」的各条直线合计，找出倾斜的直线中得票最高的一条。

    返回 (有线条支持的那一截正中的位移, 两端位移之差, 是否明显胜过原位移和其他直线, 是否胜过原位移和其他直线)，
    没有线条或没有哪一段支持时返回 None。"""
    offset, gap = old
    lines = [(w[:, None] * np.log1p(_PRIOR * (r[gap] - 1)), y / length - .5) for w, r, _, _, _, _, y in lines if len(w)]
    if not lines:
        return None
    votes, spot = (np.concatenate(v) for v in zip(*lines))
    # 各线在直线上的位移越出取值范围时不计票。
    padded = np.pad(votes, ((0, 0), (_SLANT_REACH, _SLANT_REACH)))
    each = np.arange(len(votes))[:, None]
    slants = np.arange(-_SLANT_REACH, _SLANT_REACH + 1, 2)
    places = np.arange(len(_OFFSETS)) + _SLANT_REACH
    total = np.stack([padded[each, places + np.rint(k * spot).astype(int)[:, None]].sum(axis=0) for k in slants])
    flat = total[len(slants) // 2]
    kept = flat[abs(_OFFSETS - offset) <= _HOLD].max()
    reach = (abs(slants) >= _MIN_CHANGE)[:, None] & (abs(_OFFSETS - offset) <= _DRIFT_REACH)
    i, j = np.unravel_index(np.where(reach, total, -np.inf).argmax(), total.shape)
    slant, middle, best = int(slants[i]), int(_OFFSETS[j]), total[i, j]
    # 对手是在接缝某一端与它相差 _SLANT_APART 像素以上的直线，两端一样的也算。
    apart = np.maximum(*(abs(_OFFSETS - middle + side * (slants[:, None] - slant) / 2) for side in (-1, 1)))
    rival = np.where(apart >= _SLANT_APART, total, -np.inf).max()
    # 沿缝哪几段有线条落在这条直线上，哪几段在原位移上接得上。一段之内按同一个偏差计票，各线各自凑近的不算。
    section = np.clip(((spot + .5) * _DRIFT_SECTIONS).astype(int), 0, _DRIFT_SECTIONS - 1)
    around = np.arange(-_HOLD, _HOLD + 1) + _SLANT_REACH - _OFFSETS[0]
    on = padded[each, np.clip(middle + np.rint(slant * spot).astype(int)[:, None] + around, 0, padded.shape[1] - 1)]
    stay = padded[:, offset + around]
    near, held = np.zeros((2, _DRIFT_SECTIONS, 2 * _HOLD + 1))
    np.add.at(near, section, on)
    np.add.at(held, section, stay)
    near, held = near.max(axis=1), held.max(axis=1)
    near[near < _DRIFT_VOTE] = 0
    if not near.any():
        return None
    # 取支持范围的正中，让两头错开一样多。
    ends = np.interp((_SLANT_TAIL, 1 - _SLANT_TAIL), np.cumsum([0, *near]) / near.sum(), np.arange(_DRIFT_SECTIONS + 1))
    centre = ends.mean() / _DRIFT_SECTIONS - .5
    # 原位移接得上的线不在这条直线上时，多半是两处各自独立的画面，不是漂移。
    both = np.bincount(section, np.clip(np.minimum(on.max(axis=1), stay.max(axis=1)), 0, None), _DRIFT_SECTIONS)
    clear = (np.count_nonzero(near) >= _DRIFT_COUNT and best >= _SLANT_KEPT * kept and best >= _SLANT_RIVAL * rival
             and best - rival >= _SLANT_MARGIN and (both >= _SLANT_HELD * held)[held >= _DRIFT_VOTE].all())
    return int(round(middle + slant * centre)), slant, bool(clear), bool(best >= max(kept, rival))


def _kept_drift(a, b, old, max_gap, edges):
    """seam_fit 的位移照用时，同样按沿缝的漂移折中，返回 (位移, 原间距)，不必改时返回 None。

    seam_fit 只看近乎水平的轮廓，这些线可能都挤在接缝的一端。另一截也可能是各自独立的分镜，没有画面要接，
    所以只在线条连得上的那一截里让两端错开一样多；独立的分镜和网点也会碰巧对上几段，
    倾斜的直线须明显胜过原位移和其他直线，改从画面边取样时也得出相近的位置。"""
    old = int(np.clip(old[0], -MAX_OFFSET, MAX_OFFSET)), int(old[1])
    found = []
    for start in dict.fromkeys([(0, 0), edges]):
        lines = _crossing_vote(a, b, old, max_gap, False, start)[4]
        slant = None if lines is None else _slant(lines, old, a.shape[1])
        if slant is None or not slant[2 if not found else 3]:
            return None
        found.append(slant)
    (offset, slant, *_), (other, tilt, *_) = found[0], found[-1]
    if slant * tilt < 0 or abs(offset - other) > _SLANT_SAME or abs(offset - old[0]) < _MIN_SHIFT:
        return None
    return (offset, old[1]) if abs(offset) <= MAX_OFFSET else None


def _white(strip):
    """沿缝各处贴缝白纸的宽度，返回各段中点和宽度。

    画面稀疏的段起墨较深，不等于白纸更宽：扫描歪斜留下的白纸沿缝缓慢变宽，取前后 _SEG_NEAR 段内最浅的起墨深度。
    前后都在 _SEG_WHITE 内没有画面的段不算，由相邻段插值。
    """
    depths = _ink_depths(strip)
    centre = (np.arange(len(depths)) + .5) * _SECTION
    depths = minimum_filter1d(np.where(depths <= _SEG_WHITE, depths, np.inf), 2 * _SEG_NEAR + 1, mode="nearest")
    ok = np.isfinite(depths)
    return centre[ok], depths[ok]


def _butted(lines, white):
    """把线外推到所在处的画面边，如同两页画面贴在一起：扫描歪斜留下的白纸宽窄不一，不是缺了画面。"""
    centre, width = white
    if not len(centre):
        return lines
    return dict(lines, y=lines["y"] + lines["s"] * np.interp(lines["y"], centre, width))


def _steep(lines):
    """只留斜率绝对值不小于 _SEG_FLAT 的线。"""
    keep = abs(lines["s"]) >= _SEG_FLAT
    return {k: v[keep] for k, v in lines.items()}


def _segment_votes(a, b, bounds, length):
    """各段在 _SEG_GAPS 各间距、_SEG_OFFSETS 各位移上的票数，每条线计入它所在的段。配对过多时返回 None。"""
    pairs = _pairs(a, b, _SEG_OFFSETS)
    if len(pairs[0]) > _SEG_PAIRS:
        return None
    ratios = _ratios(*pairs, (len(a["y"]), len(b["y"])), _SEG_OFFSETS, _SEG_GAPS)
    votes = 0
    for lines, r in zip((a, b), ratios):
        part = np.searchsorted(bounds, lines["y"], "right") - 1
        member = (np.clip(part, 0, len(bounds) - 2) == np.arange(len(bounds) - 1)[:, None]).astype(np.float32)
        votes = votes + np.einsum("kn,n,gno->gko", member, _section_weights(lines, length), np.log1p(_PRIOR * (r - 1)))
    return votes


def _segment_maps(a, b, edges, whites, bounds, length, steep=False):
    """两种深度分别的各段票数 (深度, 间距, 段, 位移)，以及第二页沿缝错开 _SEG_SHIFTS 的对照组
    (深度, 对照, 间距, 段, 位移)。steep 为真时只用斜线。配对过多时返回 None。"""
    real, control = [], []
    pick = _steep if steep else (lambda lines: lines)
    for start, depth, sigma in _SCALES:
        la, lb = (_butted(pick(_crossings(x, start + e, depth, sigma)), w) for x, e, w in zip((a, b), edges, whites))
        maps = [_segment_votes(la, other, bounds, length)
                for other in [lb] + [_shifted(lb, f * length, length) for f in _SEG_SHIFTS]]
        if any(m is None for m in maps):
            return None
        real.append(maps[0])
        control.append(maps[1:])
    return np.array(real), np.array(control)


def _segment_peaks(votes, chance):
    """各段票数最高的位移和权重。超出偶然水平不到 _SEG_FLOOR、或另有相距 _MIN_CHANGE 以上的相当的峰时权重为 0。"""
    excess = votes - chance[:, None]
    best = excess.argmax(axis=1)
    top = excess[np.arange(len(best)), best]
    far = abs(_SEG_OFFSETS - _SEG_OFFSETS[best][:, None]) >= _MIN_CHANGE
    rival = np.where(far, excess, -np.inf).max(axis=1)
    ok = (top >= _SEG_FLOOR) & (rival <= _SEG_UNIQUE * top)
    return _SEG_OFFSETS[best].astype(np.float64), np.where(ok, np.minimum(top, _SEG_CAP), 0)


def _drift_line(x, offset, weight, length, around=None):
    """在各段的峰上找漂移直线：任两段定一条线，偏离不超过 _SEG_RESIDUAL 的段为支持，按支持段加权重拟合两次。
    返回支持权重最大的 (支持权重和, 缝中点的位移, 每像素漂移, 支持段)；around 给定时只看中点位移离它不超过
    _SEG_RESIDUAL 的直线。没有可用的段时返回 None。"""
    rel = x - length / 2
    used = np.flatnonzero(weight > 0)
    limit = _SEG_DRIFT / length
    best = None
    for n, i in enumerate(used):
        for j in used[n:]:
            slope = 0. if i == j else (offset[j] - offset[i]) / (x[j] - x[i])
            if abs(slope) > limit:
                continue
            middle = offset[i] - slope * rel[i]
            for _ in range(2):
                inlier = (weight > 0) & (abs(offset - middle - slope * rel) <= _SEG_RESIDUAL)
                if inlier.sum() >= 2:
                    slope, middle = np.polyfit(rel[inlier], offset[inlier], 1, w=np.sqrt(weight[inlier]))
                    if abs(slope) > limit:
                        slope = np.sign(slope) * limit
                        middle = np.average(offset[inlier] - slope * rel[inlier], weights=weight[inlier])
            inlier = (weight > 0) & (abs(offset - middle - slope * rel) <= _SEG_RESIDUAL)
            if around is not None and abs(middle - around) > _SEG_RESIDUAL:
                continue
            score = float(weight[inlier].sum())
            if best is None or score > best[0]:
                best = score, float(middle), float(slope), inlier
    return best


def _segments(a, b, old, edges):
    """分段计票。a、b 为两页内缘条带（深 _SEG_DEPTH），edges 为两页画面边的深度。
    返回 (漂移直线在缝中点的位移, 原间距)，没有把握时返回 None。

    近乎水平的框线可以为原位作证，单靠它们却不移位：全部的线定出移位后，只用斜线再算一遍，须得出相近的移位。"""
    found = _segment_shift(a, b, old, edges)
    if found is None:
        return None
    steep = _segment_shift(a, b, old, edges, steep=True)
    if steep is None or abs(steep[0] - found[0]) >= _MIN_CHANGE:
        return None
    return found


def _segment_shift(a, b, old, edges, steep=False):
    """按各段的峰找漂移直线，返回 (直线在缝中点的位移, 原间距)，没有把握时返回 None。steep 为真时只用斜线。"""
    length = a.shape[1]
    count = int(round(length / _SEG_LENGTH))
    if count < _SEG_COUNT:
        return None
    bounds = np.linspace(0, length, count + 1)
    x = (bounds[:-1] + bounds[1:]) / 2
    maps = _segment_maps(a.mean(axis=2), b.mean(axis=2), edges, [_white(s) for s in (a, b)], bounds, length, steep)
    if maps is None:
        return None
    scales, controls = maps
    real, control = scales.sum(axis=0), controls.sum(axis=0)

    def chance(c, gap=0):
        # 每段的偶然水平：几处对照的该段票数合在一起取高分位。
        return np.percentile(c[:, gap].transpose(1, 0, 2).reshape(count, -1), _SEG_CHANCE, axis=1)

    peaks = _segment_peaks(real[0], chance(control))
    found = _drift_line(x, *peaks, length)
    if found is None:
        return None
    score, middle, slope, inlier = found
    if inlier.sum() < _SEG_COUNT or not x[inlier].min() < length / 2 < x[inlier].max():
        return None
    for votes, c in zip(scales, controls):
        offset, weight = _segment_peaks(votes[0], chance(c))
        if np.count_nonzero((weight > 0) & (abs(offset - middle - slope * (x - length / 2)) <= _SEG_RESIDUAL)) < _SEG_EACH:
            return None
    # 对照组用其余几处对照定偶然水平，同样找直线；原位移附近的直线也算对手。
    rivals = [_drift_line(x, *_segment_peaks(control[n, 0], chance(np.delete(control, n, axis=0))), length)
              for n in range(len(_SEG_SHIFTS))]
    rivals.append(_drift_line(x, *peaks, length, around=old[0]))
    if score < _SEG_RATIO * max((r[0] for r in rivals if r is not None), default=0) + _SEG_MARGIN:
        return None
    for gap in range(1, len(_SEG_GAPS)):
        wider = _drift_line(x, *_segment_peaks(real[gap], chance(control, gap)), length)
        if wider is not None and _SEG_KEEP * wider[0] > score:
            return None
    offset = int(round(middle))
    if abs(offset) > MAX_OFFSET or abs(offset - old[0]) < _MIN_CHANGE:
        return None
    return offset, old[1]


def _decide(a, b, old, max_gap, adjacent=True, respace=None, edges=(0, 0), pinned=False, whole=False):
    """a、b 为两页内缘条带（第 0 行贴缝，取值 0~1）。返回新组合，没有把握时返回 None。

    adjacent 为假时两页内缘去掉过较宽的白边，不按领先量单独改位移（脊线经密集相关印证后仍可只改位移），
    改位移时按沿缝的漂移折中。
    respace(位移) 返回在该位移上重新测得的间距；为 None 时原间距不受线条支持也不改位移。
    edges 为两页画面边的深度，跨缝直线和密集相关都从那里起取样。这时贴缝留着一条宽窄不一的白纸，
    两侧画面已隔开一段距离，线条要的黑缝多半随白纸宽窄而变，只采纳间距不变的结果（重测间距的除外）。
    结果只差几像素间距时，改在原间距上（pinned）再判断一次，同样须胜过原建议。
    whole 表示两页画面都完整印到纸边以内，扫描没有丢掉装订边，不判为缺条。
    """
    old = int(np.clip(old[0], -MAX_OFFSET, MAX_OFFSET)), int(np.clip(old[1], 0, max_gap))
    new, lead, votes, matched, lines, ridge = _crossing_vote(a.mean(axis=2), b.mean(axis=2), old, max_gap,
                                                             adjacent, edges, pinned)

    def settle(found):
        if found is None:
            return None
        if any(edges) and found[1] != old[1]:
            return None if pinned else _decide(a, b, old, max_gap, adjacent, respace, edges, pinned=True, whole=whole)
        return found if adjacent else _drift(lines, found, a.shape[1])

    if lead == "regap":
        if respace is None:
            return None
        # 新位移上重测间距，再按原规则复核一遍，如同 seam_fit 一开始就给出这个位移。
        offset = new[0] if adjacent else _drift(lines, new, a.shape[1])[0]
        moved = offset, int(np.clip(respace(offset), 0, max_gap))
        return _decide(a, b, moved, max_gap, adjacent, edges=edges, whole=whole) or moved
    shift = lead == "shift"
    strip = not whole and not old[1] and matched is not None and matched < _MATCHED and max_gap >= MISSING_GAP
    if new is None and ridge is None and not strip:
        return None
    dense, chance = _dense_maps(a, b, max_gap, edges=edges)
    if new is not None and not shift:
        return settle(_balanced(votes, dense, new, lines))
    if strip and dense[old[0] - _OFFSETS[0], 0] < _BROKEN and dense.max() - chance < _CHANCE:
        apart = _apart(a[:_DEPTH], b[:_DEPTH])
        strip = apart is not None and apart >= _MIN_APART
    else:
        strip = False
    found = None if new is None or strip else _shift_offset(dense, new, old)
    # 贴缝画面整体对不上、像缺了装订边时，脊线还须有深层的长线支持，浅层偶然对上的几笔不足以改成只移位。
    if found is None and ridge is not None and (not strip or ridge[2] >= _RIDGE_DEEP):
        # 密集相关只作印证，位移仍取计票：深处的行外推到缝上不如直线准。
        # 贴缝几行是白纸时，紧接着的下一段行仍看得到画面。
        if (_shift_offset(dense, ridge, old, span=False)
                or _shift_offset(_dense_maps(a, b, max_gap, _DENSE_ROWS, edges)[0], ridge, old, span=False)):
            found = ridge[:2]
    if found is None and strip:
        return None if any(edges) else (old[0], MISSING_GAP)
    return settle(found)


def choose_joint(pages, vertical, trim, suggestion, max_gap, whole=False):
    """在 seam_fit 的建议 (位移, 间距) 之上联合估计。返回新组合，没有把握时返回 None。

    whole 表示至少一页裁到了画面的齐边，线外还有白纸，看不出扫描丢了装订边。"""
    axis = int(vertical)
    lengths = [p.size[1 - axis] for p in pages]
    length = min(lengths)
    room = min(p.size[axis] - cut for p, cut in zip(pages, trim))
    spacing, max_gap = max_gap, min(AUTO_MAX_GAP, max_gap)
    # 两页沿缝长度相差太多时，居中对齐的两条条带本身就对不上。
    if length < _MIN_LENGTH or length < .85 * max(lengths) or room < _MIN_ROOM or max_gap < 0:
        return None
    pages = [p if p.mode == "RGB" else p.convert("RGB") for p in pages]
    adjacent = max(trim) <= _SHIFT_TRIM
    # 内缘去过较宽白边时多取几行，留出贴缝白纸的宽度。
    depth = min(_DEPTH if adjacent else _DEPTH + _MAX_EDGE, room)

    def take(depth):
        return [_strip(page, vertical, i == 0, cut, length, depth) for i, (page, cut) in enumerate(zip(pages, trim))]

    strips = take(depth)

    def respace(offset):
        # 与 seam_fit 一样测间距，只是位移改用联合估计给出的值。
        return choose_spacing(pages, vertical, trim, max_gap=spacing, offset=offset)[1]

    found = _decide(*strips, suggestion, max_gap, adjacent, respace, whole=whole)
    missing = found is not None and found[1] == MISSING_GAP and not suggestion[1]
    if (found is None or missing) and not adjacent:
        # 贴缝取样看不出结果、或看来缺了一条装订边时，可能是贴缝几行仍是白纸，改从两页各自的画面边起再看一次；
        # 从画面边看接得上，就不是缺条。
        edges = tuple(_art_edge(strip) for strip in strips)
        if any(edges):
            found = _decide(*strips, suggestion, max_gap, adjacent, respace, edges, whole=whole) or found
    if found is None and tuple(suggestion) == (0, 0) and room >= _SEG_DEPTH:
        # 都没有结论时，贴缝留着白纸的接缝再分段计票。
        deep = take(_SEG_DEPTH)
        edges = tuple(_art_edge(strip) for strip in deep)
        if any(edges):
            found = _segments(*deep, suggestion, edges)
    if found is None and suggestion[0] and not adjacent and suggestion[1] <= max_gap:
        edges = tuple(_art_edge(strip) for strip in strips)
        found = _kept_drift(*(strip.mean(axis=2) for strip in strips), tuple(map(int, suggestion)), max_gap, edges)
    return found


def choose_flush(pages, vertical, trim, guess=None):
    """两页都裁到画面的齐边时，按贴合处的画面定位移，没有把握时返回 None。

    guess 是另行估计的位移。最高峰就在它附近时互为印证，略高于其他峰即可。"""
    axis = int(vertical)
    lengths = [p.size[1 - axis] for p in pages]
    length = min(lengths)
    if (length < _MIN_LENGTH or length < .85 * max(lengths)
            or min(p.size[axis] - cut for p, cut in zip(pages, trim)) < _DEPTH):
        return None
    a, b = (_strip(page, vertical, i == 0, cut, length, _DEPTH) for i, (page, cut) in enumerate(zip(pages, trim)))
    offsets = np.arange(-FLUSH_OFFSET, FLUSH_OFFSET + 1)
    near, deep = (_dense_maps(a, b, _FLUSH_GAP, first, offsets=offsets)[0].max(axis=1) for first in _FLUSH_ROWS)
    score = (near + maximum_filter1d(deep, 2 * _FLUSH_DRIFT + 1)) / 2
    at = int(score.argmax())
    offset = int(offsets[at])
    rival = score[abs(offsets - offset) >= _MIN_CHANGE].max()
    lead = _FLUSH_RIVAL if guess is None or abs(offset - guess) > _FLUSH_NEAR else _FLUSH_LEAD
    if score[at] < max(_FLUSH_SCORE, lead * rival):
        return None
    return offset if abs(offset) >= _MIN_SHIFT else 0
