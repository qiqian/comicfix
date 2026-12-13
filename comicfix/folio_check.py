"""优先正读孤立底边页码。证据不足时另按墨迹找回带横线的页码，做正反复读。"""

import numpy as np
from PIL import ImageOps


def _digit_count(crop):
    """只接收净空充足、分开的等高数字。允许首尾各有一条短横线。"""
    ink = np.asarray(crop.convert("L")) < 160
    runs = np.flatnonzero(np.diff(ink.sum(0) >= 2, prepend=False, append=False)).reshape(-1, 2)
    if not 2 <= len(runs) <= 6:
        return
    parts = []
    for l, r in runs:
        ys = np.flatnonzero(ink[:, l:r].any(1))
        parts.append((l, ys[0], r, ys[-1]+1))
    top = min(t for _, t, _, _ in parts)
    bottom = max(b for _, _, _, b in parts)
    h = bottom-top
    if (h < max(10, .35*crop.height) or min(parts[0][0], crop.width-parts[-1][2], top, crop.height-bottom) < .15*h
            or not .04 <= ink.mean() <= .42):
        return
    if all(.5*h <= r-l <= 1.6*h and b-t <= .2*h and abs(t+b-top-bottom) <= .35*h
           for l, t, r, b in (parts[0], parts[-1])):
        parts = parts[1:-1]
    if (2 <= len(parts) <= 4 and all(.78*h <= b-t and .10*h <= r-l <= 1.1*h for l, t, r, b in parts)
            and all(second[0]-first[2] <= .7*h for first, second in zip(parts, parts[1:]))):
        return len(parts)


def upright_folio(reader, page, boxes):
    """仅保护同卷正常竖页的原向。两种视野正读一致时不再倒读歧义数字。"""
    from .lettering import _expand, _footer_angle, _read_number

    if page.width >= page.height or not page.info.get("_comic_regular") or page.info.get("_comic_swapped"):
        return
    candidates = [box for box in dict.fromkeys(boxes) if _footer_angle(box, page.size) is not None]
    if len(candidates) != 1 or _footer_angle(candidates[0], page.size) != 0:
        return
    box = candidates[0]
    with page.crop(box) as first, _expand(page, box, .10) as second:
        count = _digit_count(second)
        if not count or first.size == second.size:
            return
        digits = None
        scores = []
        for crop in (first, second):
            text, score = reader._read(crop, forward_only=True)[0]
            number = _read_number(text)
            if (score < .97 or not number or len(number[0]) != count
                    or (digits and number[0] != digits)):
                return
            digits = number[0]
            scores.append(score)
    return box, dict(kind="folio", angle=0, lines=1, chars=count, score=round(min(scores), 4))


def _isolate(page, box, angle):
    from scipy import ndimage
    from .lettering import _expand, _folio_geometry

    # 扩展原框以找齐横线，剔除边缘可能混入的分格线。
    x, y, right, bottom = box
    unit = min(right-x, bottom-y)
    # 只框到数字时，两侧还需要容纳横线和净空。长边外扩，不引入更多画面内容。
    if max(right-x, bottom-y) < 3*unit:
        extra = unit // 2
        if angle in (0, 180):
            box = (x-extra, y, right+extra, bottom)
        else:
            box = (x, y-extra, right, bottom+extra)
    view = _expand(page, box, .75).rotate(-angle, expand=True)
    edge = round(.4*unit)
    # _expand 在纸张边缘会被截断。只收窄靠画面的一侧，保留纸边真实的留白。
    view = view.crop((0, edge, view.width, view.height))
    gray = np.asarray(view.convert("L"))
    ink = gray < 160
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    if not 4 <= count <= 80:
        return
    middle = int(.75*unit) - edge + unit / 2
    parts = sorted((x.start, y.start, x.stop, y.stop)
                   for y, x in ndimage.find_objects(labels)
                   if abs(y.start+y.stop-2*middle) <= .65*unit
                   and (y.stop-y.start)*(x.stop-x.start) >= .012*unit**2)
    if not 4 <= len(parts) <= 6:
        return
    (l, ly, a, lb), *digits, (b, ry, r, rb) = parts
    t = min(y for _, y, _, _ in digits)
    d = max(y for _, _, _, y in digits)
    h = d-t
    if (h < 10 or not .36*unit <= h <= unit or abs(ly-ry) > .13*h
            or not .75 <= (a-l)/(r-b) <= 1.33
            or any(not .55*h <= width <= 1.45*h or width < 4*thickness
                   for width, thickness in ((a-l, lb-ly), (r-b, rb-ry)))
            or any(first[2] >= second[0] for first, second in zip(parts, parts[1:]))):
        return
    pad = round(.3*h)
    if l < pad or t < pad or r+pad > view.width or d+pad > view.height:
        return
    if (ink[t-pad:d+pad, l-pad:r+pad].sum() - ink[t:d, l:r].sum() > 4
            or not _folio_geometry(gray[t:d, l:r], a-l, b-l)):
        return
    bare = view.crop((digits[0][0], t, digits[-1][2], d))
    marked = view.crop(((l+a+1)//2, t, (b+r)//2, d))
    return len(digits), bare, marked


def _views(bare, marked, compact=False):
    if compact:
        # 扫描页码常用等宽数字，细窄数字旁的大片空白容易被倒读为另一串数字。
        bare, marked = [img.resize((round(img.width*.65), img.height)) for img in (bare, marked)]
    a, b, c = (.20, 1/3, .20) if compact else (.27, .40, .40)
    return [ImageOps.expand(crop, round(crop.height*f), fill="white")
            for crop, f in ((bare, a), (bare, b), (marked, c))]


def _compact_check(reader, bare, marked, digits, reads, original):
    """原宽裸数字可靠，但倒读有疑义时，从另一种字宽验证，不以纸边位置作结论。"""
    from .lettering import _read_number

    if (len(digits) < 3 or bare.width < 2*bare.height
            or reads[2][0] < .90 or reads[2][1] > reads[2][0] + .03
            or any(s < .97 or s-rev < .08 or rev >= .92 for s, rev, _ in reads[:2])):
        return None
    ink = np.asarray(bare.convert("L")) < 160
    symmetry = (ink & ink[::-1, ::-1]).sum() / max(1, ink.sum())
    if symmetry >= .70:
        return None
    reverse = {n for _, _, n in reads if n}
    if reverse == {digits}:
        return None
    crops = _views(bare, marked, compact=True)
    if crops[0].size == crops[1].size:
        return None
    scores = []
    weak_reverse_gap = False
    for index, crop in enumerate(crops):
        (text, score), (back, other) = reader._read(crop)
        opposite = _read_number(back)
        if _read_number(text) != (digits, index == 2):
            return None
        if index == 2:
            # 带横线的完整读数仅用于核对页码内容，方向由两次裸数字和四向字形决定。
            if score < .95 or score-other < .10:
                return None
        elif score < .98 or score-other < .10 or (opposite and opposite[0] == digits):
            return None
        elif score-other < .20 or other >= .80:
            weak_reverse_gap = True
        if opposite:
            reverse.add(opposite[0])
        scores.append(score)
    if len(reverse) < 2:
        return None
    if not weak_reverse_gap:
        return crops, scores, .72
    # 裸数字倒读得分偏高时，只允许极高分且明显非对称的字形继续复核。
    # 要求三种带线视图都可正读、倒读不稳定、四向字形全部强一致。
    if (symmetry >= .50 or len(reverse) < 3 or digits in reverse
            or min(scores) < .99 or any(s < .99 or s-rev < .05 for s, rev, _ in reads)):
        return None
    extra = ImageOps.expand(marked, round(marked.height*.25), fill="white")
    if extra.size == original.size:
        return None
    (text, score), (back, other) = reader._read(extra)
    opposite = _read_number(back)
    if (_read_number(text) != (digits, True) or score < .99 or score-other < .10
            or (opposite and opposite[0] == digits)):
        return None
    return [original, extra, crops[2]], [reads[2][0], score, scores[2]], .80


def fallback_folio(reader, page, boxes):
    """只接收唯一且孤立的页边数字，裸数字、带横线读数和四方向字形均须一致。"""
    from .lettering import _footer_angle, _read_number

    candidate = None
    for box in dict.fromkeys(boxes):
        angle = _footer_angle(box, page.size)
        if angle is None:
            continue
        match = _isolate(page, box, angle)
        if match is None:
            continue
        if candidate is not None:
            return None
        candidate = angle, *match
    if not candidate:
        return None
    angle, length, bare, marked = candidate
    crops = _views(bare, marked)
    reads = []
    digits = None
    for index, crop in enumerate(crops):
        (text, score), (back, reverse) = reader._read(crop)
        number, opposite = _read_number(text), _read_number(back)
        if (not number or len(number[0]) != length or number[1] != (index == 2)
                or (digits and digits != number[0])):
            return None
        if index == 0:
            digits = number[0]
        # 这些字形倒置后也可能组成另一个有效页码。
        if not set(digits).difference("01689"):
            return None
        reads.append((score, reverse, opposite[0] if opposite else None))
    threshold = .72
    if all(s >= .94 and s-rev >= .18 and not (back and (back == digits or rev >= .80))
           for s, rev, back in reads):
        scores = [s for s, _, _ in reads]
    else:
        confirmed = _compact_check(reader, bare, marked, digits, reads, crops[2])
        if not confirmed:
            return None
        crops, scores, threshold = confirmed
    votes = reader._glyphs(crops)
    if len(votes) != 3 or any(not (v.argmax(1) == 0).all() or v[:, 0].mean() < threshold for v in votes):
        return None
    return dict(kind="folio_check", angle=angle, lines=1, chars=length,
                score=round(min(scores), 4), glyph=round(float(np.mean([v[:, 0] for v in votes])), 4))
