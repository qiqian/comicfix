"""按画面的齐边去白边。跨页画面印到装订侧时沿一条直线齐齐切断，许多笔画、黑块和网点都断在这条线上，
线外只有白纸和纸上的钉孔、污渍、划痕。有这样的直线作证，就不必逐块证明白边里的每个墨块都是污点，
只需确认线外没有像画面的东西。画格的边框对齐时也是一条直线，但框外可以有出格的笔锋、浅底和页码，
仍按普通白边从严判断，也不摆正。

扫描歪斜时这条线也是斜的，直裁后还留一条一头宽一头窄的白纸。把这页逐行平移整像素，让齐边与接缝平行，
白纸就能裁净。只搬动像素，不重新取样，拆分时可以原样移回。"""

from typing import NamedTuple

import numpy as np
from PIL import Image


# 齐边至多斜这么多（整条缝两端的深度差占缝长的比例），再斜就不像扫描歪斜。
MAX_TILT = .015
# 断在齐边上的长度至少占缝长的这个比例。
_SUPPORT = .06
# 断在齐边上的笔画至少有这么多段。
_BREAKS = 10
# 两端深度差不到缝长的这个比例时，直裁后剩下的白纸很窄，不必摆正。
_LEAN = .0015
# 核对斜度时把齐边分成这么多段，断在斜线上的位置至少要有各段自成竖直线时的这么多。
_PARTS = 8
_SLANT = .65
# 整条齐边外至少露出这么多像素白纸才摆正。
_CLEAR = 3
# 齐边上连成长段的框线占缝长的这个比例以上，就是画格边框，不是画面被切断。
_FRAME = .25
# 断口至多参差这么多像素。
_FRAY = 3
# 齐边至多弯曲缝长的这个比例。
_BOW = .0018
# 伸出齐边几像素的笔尖总共不超过缝长的这个比例（按像素数计）才算毛边。
_TIPS = .06
# 摆正后外侧空出的位置，取页边这么多像素的中位数补齐。
_RIM = 9


def _first(strong):
    """每个位置从缝向内第一处连着两像素以上的深色墨迹，没有时给一个很大的深度。"""
    pair = strong[:-1] & strong[1:]
    return np.where(pair.any(axis=0), pair.argmax(axis=0), 1 << 20)


def straight_edge(strong):
    """找断口最齐、外面又没有大块墨迹的直线。strong 是深色墨迹，行按距缝由近到远。
    返回沿缝各处的深度和断在线上的位置，没有明确的齐边返回 None。"""
    from scipy import ndimage

    depth, length = strong.shape
    reach = max(2, round(length * MAX_TILT))
    first = _first(strong)
    # 大块墨迹落在线外就说明这条线在画面里面。钉孔等小块另行判断。
    labels, _ = ndimage.label(strong, structure=np.ones((3, 3)))
    spans = ndimage.find_objects(labels)
    small = max(10, length // 50)
    large = np.r_[False, [max(d.stop - d.start, a.stop - a.start) > small for d, a in spans]]
    block = _first(large[labels])
    along = np.arange(length) - length / 2
    size = depth + 2 * reach
    best, found = 0, None
    for tilt in range(-reach, reach + 1):
        lean = tilt * along / length
        votes, inside = (np.bincount(np.rint(depths[depths < depth] - lean[depths < depth]).astype(int) + reach,
                                     minlength=size)[:size] for depths in (first, block))
        # 断口允许上下参差一像素。线外三像素以上的大块墨迹按两倍扣分。
        support = votes.copy()
        support[1:] += votes[:-1]
        support[:-1] += votes[1:]
        outside = np.cumsum(inside)
        score = support - 2 * np.r_[np.zeros(4, int), outside[:-4]]
        at = int(score.argmax())
        if score[at] > best and support[at] >= _SUPPORT * length:
            best, found = int(score[at]), at - reach + lean
    if found is None:
        return None
    return found, np.abs(first - found) <= 2


def _frame_share(strong, edge):
    """齐边上像画格边框的部分占缝长的比例：沿缝连着一长段深色，再往里几像素却不黑。"""
    from scipy import ndimage

    depth, length = strong.shape
    at, along = np.rint(edge).astype(int), np.arange(length)

    def line(step):
        return strong[np.clip(at + step, 0, depth - 1), along]

    labels, count = ndimage.label(ndimage.binary_closing(line(-1) | line(0) | line(1) | line(2), np.ones(3)))
    size = np.bincount(labels, minlength=count + 1)
    size[0] = 0
    # 框线有几像素粗，越过它再看里面。
    near = max(6, length // 160)
    inside = np.mean([line(step) for step in np.linspace(near, 2 * near, 4).astype(int)], axis=0)
    return np.count_nonzero((size[labels] >= max(30, length // 50)) & (inside < .5)) / length


class _Edge(NamedTuple):
    depth: np.ndarray  # 沿缝各处齐边的深度
    hits: np.ndarray   # 断在齐边上的位置
    first: np.ndarray  # 沿缝各处的第一笔
    framed: bool       # 这条线是画格边框
    sliced: bool       # 断口很多又不是画格边框，是整幅画面被切断
    stop: int          # 断口最浅处
    tops: np.ndarray   # 线外像画面的墨块各自离缝最近的深度
    beyond: np.ndarray # 这些墨块各自伸到齐边外多远


def find_edge(ink, light, colored, paper):
    """找画面的齐边，再逐块看线外的墨迹，拿不准时返回 None。ink 是比纸深的像素，行按距缝由近到远。"""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    depth, length = ink.shape
    drawn = light[ink]
    if length < 256 or depth < 3 or not drawn.size:
        return None
    black = float(np.percentile(drawn, 5))
    tone = paper - black
    # 纸和墨相差不到 80 时分不清灰斑和画面。
    if tone < 80:
        return None
    strong = ink & (light <= paper - .5 * tone)
    found = straight_edge(strong)
    if found is None:
        return None
    edge, hits = found
    # 一条画格边框或一整片黑底也齐，却只有几段。至少要有十处断口才算画面被切断；
    # 断口很多时整幅画面都断在这里，线外连淡淡的笔尖也不会有。
    # 线外的污点挡在前面时，看线上有没有墨，不算断口。
    inked = hits | strong[np.minimum(np.rint(edge).astype(int) + 1, depth - 1), np.arange(length)]
    breaks = min(np.count_nonzero(np.diff(on.astype(np.int8)) == 1) for on in (hits, inked))
    if breaks < _BREAKS:
        return None
    framed = _frame_share(strong, edge) >= _FRAME
    sliced = breaks >= 2 * _BREAKS and not framed
    first = _first(strong)
    stop = int(first[hits].min())

    # 逐块看线外的墨迹。页端几行常有横贯白边的扫描灰边，不是彩色就不看。
    span = min(5, 1 + length // 200)
    big = max(span, length // 100)
    rim = max(2, length // 300)
    reach = min(depth, int(edge.max()) + 1)
    ink, light, colored = ink[:reach], light[:reach], colored[:reach]
    away = edge - np.arange(reach)[:, None]
    out = ink & (away > 1.5)
    out[:, :rim] &= colored[:, :rim]
    out[:, -rim:] &= colored[:, -rim:]
    labels, count = ndimage.label(out, structure=np.ones((3, 3)))
    if not count:
        return _Edge(edge, hits, first, framed, sliced, stop, *np.zeros((2, 0), int))
    if count > 6000:
        return None
    box = np.array([(d.start, d.stop, a.start, a.stop) for d, a in ndimage.find_objects(labels)])
    flat, where = labels[out], np.nonzero(out)

    def total(values):
        return np.bincount(flat, values[out], count + 1)[1:]

    area = np.bincount(flat, minlength=count + 1)[1:]
    inward, along = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]
    extent, narrow = np.maximum(inward, along), np.minimum(inward, along)
    mean = total(light) / area
    dark = total(light <= black + .35 * tone) / area
    plain = total(colored) == 0
    beyond = np.zeros(count + 1)
    np.maximum.at(beyond, flat, away[where])
    beyond = beyond[1:]
    # 往里一像素仍是线内的墨，说明这里连着画面。
    joined = np.zeros_like(out)
    joined[:-1] = ink[1:] & ~out[1:]
    attached = total(joined)
    far = total(out & (away > 2.5))

    # 断口本身的毛边。断口很多时，纸面不平让齐边略微弯曲，也算毛边。
    fringe = beyond <= (max(2.5, length * _BOW) if sliced else 2.5)
    if sliced:
        # 顺着断口、没怎么连着画面的细墨痕也算。
        fringe |= (plain & (attached <= .3 * along) & (beyond <= 3 * span) & (inward <= 2 * span)
                   & (along >= 2 * inward) & (along <= 2 * big))
    # 纸的切边贴着缝，只有几行，顺着缝走。宽一些的须从页边往里都有墨，贴边的一列小字笔画间有空隙，不算。
    solid = total(np.logical_and.accumulate(ink, axis=0)) >= .8 * area
    cut = (box[:, 0] <= 1) & plain & (attached <= .3 * along) & (
        (inward <= span) | ((inward <= 2 * span) & (along >= 3 * inward) & (dark <= .35) & solid))
    # 纸纹、划痕和折痕只比纸稍暗，大小不限。画格边框外向页内伸的淡线可能是笔尖的末端，保留。
    tip = (inward >= 3 * span) & (inward >= 2 * along) & (area <= 4 * extent)
    # 从线内整片铺出来的是浅底的画面。
    ground = (attached > .3 * along) & (beyond > big) & (along > 2 * big)
    pale = (mean >= paper - .25 * tone) & (dark <= .02) & plain & (sliced | ~tip) & ~ground
    dust = (extent <= max(span, length // 400)) & plain & (attached == 0) & ~pale
    # 钉孔和污渍成团、发灰、大小有限。画面没有被切断时，连着线内笔画的是笔画的一头，
    # 印到页边的深色笔画是从对页伸过来的。
    stray = (attached == 0) & ((box[:, 0] > 1) | (dark <= .1))
    mark = (~pale & ~dust & plain & (sliced | stray) & (extent <= 2 * big) & (dark <= (.5 if sliced else .4))
            & (area >= .2 * inward * along) & ((extent < 4 * narrow) | (sliced & (dark <= .02))))
    # 句号、0、6、8、9 这类带孔的笔画即使印得浅，也不是污点。
    for i in np.flatnonzero(mark):
        spot = labels[box[i, 0]:box[i, 1], box[i, 2]:box[i, 3]] == i + 1
        filled = int(np.count_nonzero(ndimage.binary_fill_holes(spot)))
        if filled - area[i] >= max(9, .15 * filled):
            mark[i] = False
    # 大小相近、沿缝对齐、向页内依次排开的三块以上像一行小字，其中有的笔画细长，不像污渍。
    # 画面没有被切断时，两块墨色较深的排在一起就算，竖排的也算。
    text = mark | (plain & (attached == 0) & (extent <= 2 * big) & ~(fringe | cut | pale | dust))
    pick = np.flatnonzero(text & (sliced | (dark > .15)))
    least = 2 if sliced else 1
    if least < pick.size <= 300:
        def gap(at):
            lo, hi = box[pick, at], box[pick, at + 1]
            return np.maximum(lo[:, None], lo) - np.minimum(hi[:, None], hi)

        for across, step, size in ((2, 0, along[pick]), (0, 2, inward[pick]))[:1 if sliced else 2]:
            larger, smaller = np.maximum(size[:, None], size), np.minimum(size[:, None], size)
            row = (-gap(across) >= .5 * smaller) & (smaller >= .5 * larger) & (gap(step) <= larger)
            np.fill_diagonal(row, False)
            chain = row.sum(axis=1) >= least
            mark[pick[chain | (row & chain).any(axis=1)]] = False

    # 网点、雪花、碎屑成片出现，附近总有许多别的小块。断口旁的毛边和钉孔四周的碎屑不算。
    def crowd(member, others, distance):
        if not member.any() or not others.any():
            return np.zeros(np.count_nonzero(member), int)
        return cKDTree(centre[others]).query_ball_point(centre[member], distance, p=np.inf, return_length=True)

    centre = np.column_stack([box[:, :2].mean(axis=1), box[:, 2:].mean(axis=1)])
    apart = beyond > big / 2
    mark[mark] = crowd(mark, mark & apart, 2 * big) <= 5
    crumb = dust.copy()
    crumb[dust] = crowd(dust, mark, big) > 0
    dust[dust] = (crowd(dust, (dust & ~crumb | mark) & apart, 2 * big) <= 5) | crumb[dust]
    kept = ~(fringe | cut | pale | mark | dust)
    if sliced:
        # 个别笔尖会多伸几像素。总共只有一点点时不为它们留一整条白边，伸得更远或多处伸出时保留。
        tips = kept & (beyond <= max(4, length // 250))
        if far[tips].sum() <= _TIPS * length:
            kept &= ~tips
    return _Edge(edge, hits, first, framed, sliced, stop, box[kept, 0], beyond[kept])


def edge_cut(found):
    """按齐边可裁的深度，到断口最浅的一笔为止。"""
    return 0 if found is None else int(min((found.stop, *found.tops)))


def edge_flush(found, cut):
    """整幅画面的断口参差一两像素。已裁到最浅的一笔时再裁到齐边本身，缝上才不留一道白线。"""
    if found is None or not found.sliced:
        return cut
    edge = int(np.ceil(found.depth.min()))
    return edge if edge - _FRAY <= cut < edge and not (found.tops < edge).any() else cut


def _slant_share(found):
    """断在斜线上的位置数，与各段自成一条竖直线时之比。几段深浅不同的竖直断口也能凑出一条斜线，这时比值很低。"""
    slanted = upright = 0
    for part in np.array_split(np.arange(len(found.depth)), _PARTS):
        first, depth = found.first[part], found.depth[part]
        slanted += np.count_nonzero(np.abs(first - depth) <= _FRAY / 2)
        near = first[(first >= depth.min() - 4 * _FRAY) & (first <= depth.max() + 4 * _FRAY)]
        if near.size:
            upright += int(np.convolve(np.bincount(near), np.ones(_FRAY, int)).max())
    return slanted / max(1, upright)


def edge_lean(found):
    """齐边两端的深度差，正数表示沿缝越往后越深。斜得不多或没有把握时返回 0。"""
    if found is None or not found.sliced:
        return 0
    length = len(found.depth)
    lean = round(float(found.depth[-1] - found.depth[0]))
    at = np.flatnonzero(found.hits)
    nearest = found.depth.min()
    if abs(lean) < max(4, length * _LEAN) or np.ptp(np.percentile(at, (5, 95))) < .3 * length:
        return 0
    if _slant_share(found) < _SLANT:
        return 0
    # 画面有一端一直印到纸边时，扫描可能已经切掉一截，说不准是不是斜的，平移还会削掉画面。
    if nearest < _CLEAR:
        return 0
    # 线外还有画面时，这条线多半是画面里的格线。摆正时会挤掉的墨迹也须都是污渍。
    if found.beyond.size and found.beyond.max() > min(nearest, length // 100):
        return 0
    return lean


def lean_shifts(lean, length):
    """沿缝各处要往接缝平移的像素数，从 0 到 |lean|。"""
    shifts = lean * np.arange(length) // length
    return shifts - shifts.min()


def lean_page(page, vertical, first, lean, *, undo=False):
    """逐行平移整页，让斜 lean 像素的齐边与接缝平行。挤出接缝的是白纸，外侧空出的位置按页边原色补齐。
    undo 为真时移回原位，挤掉的白纸补白。"""
    axis = int(vertical)
    width, length = page.size[axis], page.size[1-axis]
    shifts = lean_shifts(lean, length)
    ends = np.flatnonzero(np.diff(shifts)) + 1
    out = page.copy()
    # 第一页的接缝在右（下）边，第二页在左（上）边，移回时方向相反。
    forward = first != undo

    def box(near, far, start, stop):
        return (start, near, stop, far) if vertical else (near, start, far, stop)

    for start, stop in zip([0, *ends], [*ends, length]):
        start, stop, shift = int(start), int(stop), int(shifts[start])
        if not shift:
            continue
        source = box(0, width-shift, start, stop) if forward else box(shift, width, start, stop)
        with page.crop(source) as part:
            out.paste(part, box(shift, width, start, stop) if forward else box(0, width-shift, start, stop))
        blank = box(0, shift, start, stop) if forward else box(width-shift, width, start, stop)
        if undo:
            out.paste("white", blank)
            continue
        # 取页边几像素的中位数，扫描留下的一两像素暗边不会被拉宽。
        rim = min(_RIM, width)
        with page.crop(box(0, rim, start, stop) if forward else box(width-rim, width, start, stop)) as edge:
            tone = np.median(np.asarray(edge), axis=1-axis, keepdims=True).astype(np.uint8)
        with Image.fromarray(np.repeat(tone, shift, axis=1-axis)) as fill:
            out.paste(fill, blank)
    return out
