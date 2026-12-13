"""复核被插画或邻行拆散的横排章号。只在检测过文字的页角做局部定位。"""

import re
import unicodedata

from .lettering import _expand


_NUMBERED = re.compile(r"第[0-9零〇一二三四五六七八九十百千]{1,8}[回话話章卷]")


def _corners(size, boxes):
    """每个角最多复查一次。同一角的多片碎框给同一区域投票。"""
    w, h = size
    regions = {}
    for x, y, right, bottom in dict.fromkeys(boxes):
        u, v = (x+right)/(2*w), (y+bottom)/(2*h)
        dx, dy = min(u, 1-u), min(v, 1-v)
        if (min(dx, dy) > .20 or max(dx, dy) > .42
                or max(right-x, bottom-y) < .045*min(size)):
            continue
        # 先把最近的页边摆到下方。位于页首的标题还须在相反朝向检测。
        if dy <= dx:
            angle = 0 if v >= .5 else 180
            cw, ch = w-round(w*.5), h-round(h*.7)
        else:
            angle = 90 if u >= .5 else 270
            cw, ch = w-round(w*.7), h-round(h*.5)
        left, top = (0 if u < .5 else w-cw), (0 if v < .5 else h-ch)
        region = (angle, (left, top, left+cw, top+ch))
        regions[region] = regions.get(region, 0) + (right-x)*(bottom-y)
    return sorted(regions, key=regions.get, reverse=True)[:2]


def _rows(boxes):
    """拼回与章号同高的碎片。跨到第二行的首字只借用横坐标。"""
    for x, y, r, b in boxes:
        unit = b-y
        if unit < 10 or not 2*unit <= r-x <= 10*unit:
            continue
        left, right = x, r
        for l, t, end, low in boxes:
            # 第一字有时和下一行的第一字连成竖框，或与章号其余部分分离。
            if (abs(t-y) <= .40*unit and .50*unit <= low-t <= 3*unit
                    and (low-t <= 1.45*unit or end-l <= 1.6*unit)
                    and max(x-end, l-r) <= 2.6*unit):
                left, right = min(l, left), max(end, right)
            # 多行标题齐头，漏掉的「第」可以用下一行的起点补齐。
            if (.65*unit <= t-y <= 1.6*unit and end-l >= 2*unit
                    and 0 < x-l <= 1.2*unit):
                left = min(l, left)
        if 2.5*unit <= right-left <= 10*unit:
            yield left, y, right, b
        if (left, right) != (x, r) and r-x >= 2.5*unit:
            yield x, y, r, b
    # 有时仅章号首尾两个字独立成框，中间的数字与下面一行相连。
    # 两端等高、同行且中间确有墨字框时，补出一条供 _confirm 正反复读的候选。
    for x, y, r, b in boxes:
        unit = b-y
        if unit < 12 or not .45*unit <= r-x <= 1.35*unit:
            continue
        for l, t, end, low in boxes:
            if (.45*unit <= end-l <= 1.35*unit and 3*unit <= end-x <= 9*unit
                    and max(abs(t-y), abs(low-b)) <= .20*unit
                    and any(r-.2*unit <= u < v <= l+.2*unit and top < b and bottom > b+.40*unit
                            for u, top, v, bottom in boxes)):
                yield x, min(y, t), end, max(b, low)


def _confirm(reader, image, box):
    votes = []
    seen = set()
    for pad in (.04, .08, .20):
        strip = _expand(image, box, pad)
        if strip.size in seen:
            continue
        seen.add(strip.size)
        readings = reader._read(strip)
        forms = ["".join(unicodedata.normalize("NFKC", t).split()) for t, _ in readings]
        hits = [k for k, text in enumerate(forms) if _NUMBERED.fullmatch(text)]
        if len(hits) > 1:
            return None
        if hits:
            k = hits[0]
            score = readings[k][1]
            if score >= .92 and score-readings[1-k][1] >= .25:
                if votes and (k, forms[k]) != votes[0][:2]:
                    return None
                votes.append((k, forms[k], score))
                if len(votes) >= 2 and max(v[2] for v in votes) >= .93:
                    return dict(kind="heading", angle=180*k, lines=1, chars=len(forms[k]),
                                score=round(min(v[2] for v in votes), 4))
        if len(seen) == 2 and not votes:
            break
    return None


def chapter_direction(reader, page, boxes):
    findings = []
    for angle, region in _corners(page.size, boxes):
        corner = page.crop(region)
        for turn in (angle, (angle+180) % 360):
            view = corner.rotate(-turn, expand=True)
            glyphs = []
            lines = reader.locate(view, glyph_boxes=glyphs)
            pieces = list(dict.fromkeys(lines + glyphs))
            for box in list(dict.fromkeys(_rows(pieces)))[:4]:
                result = _confirm(reader, view, box)
                if result:
                    findings.append(dict(result, angle=(result["angle"]+turn) % 360))
                    break
            else:
                continue
            break
    if len({item["angle"] for item in findings}) > 1:
        return dict(kind="conflict", angle=0)
    if findings:
        return max(findings, key=lambda e: e["score"])
