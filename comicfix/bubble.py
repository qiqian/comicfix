"""对气泡中的竖排短对白复读。允许文字轴略倾斜，不能只靠标点定向。"""

import re
import unicodedata

import numpy as np
from PIL import Image
from scipy import ndimage

from .lettering import SLANTED


def _marks(ink, pairs):
    """在候选正向中查找末尾的叹号，沿竖笔中心线预测圆点的位置。"""
    h, w = ink.shape
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    if count > 3000:
        return
    # 画框周围的网点可能超过千个。只保留可能构成笔画或圆点的分量。
    objects = [(i, y, x) for i, (y, x) in enumerate(ndimage.find_objects(labels), 1)
               if y.start >= .36*h and min(y.stop-y.start, x.stop-x.start) >= 2]
    if count > 150:
        objects = [(i, y, x) for i, y, x in objects if min(y.stop-y.start, x.stop-x.start) >= .008*h]
    if len(objects) > 150:
        return
    for i, y, x in objects:
        length, width = y.stop-y.start, x.stop-x.start
        if not (y.start >= .36*h and y.stop >= .64*h and length >= 14
                and 2.2*width <= length <= 9*width and .16*w <= length <= .9*w):
            continue
        yy, xx = np.nonzero(labels[y, x] == i)
        weight = len(xx)/length
        if not 2.8 <= weight <= .32*length:
            continue
        slope = float(np.mean((yy-yy.mean())*(xx-xx.mean()))/yy.var())
        if abs(slope) > .28:
            continue
        center = x.start + xx.mean()
        for j, dy, dx in objects:
            dh, dw = dy.stop-dy.start, dx.stop-dx.start
            gap = dy.start-y.stop
            if not (0 < gap <= 1.4*weight and .7*weight <= dw <= 1.65*weight
                    and .7*dw <= dh <= 1.5*dw and dy.stop >= .77*h
                    and (labels[dy, dx] == j).mean() >= .58):
                continue
            dot = (dx.start+dx.stop-1)/2
            expected = center+slope*((dy.start+dy.stop-1)/2-y.start-yy.mean())
            if abs(dot-expected) > .38*weight:
                continue
            mark = y.start, dy.stop-y.start, center-slope*yy.mean(), slope
            for factor in (.16, .35):
                pad = max(1, round(weight*factor))
                left, right = min(x.start, dx.start)-pad, max(x.stop, dx.stop)+pad
                if left < 0 or right > w or dy.stop+pad > h:
                    break
                area = labels[y.start:dy.stop+pad, left:right]
                if np.any((area != 0) & (area != i) & (area != j)):
                    break
                if factor == .16:
                    pairs.append(mark)
                elif count <= 150 and 2.6*width <= length and .22*w <= length:
                    yield mark


def _double(reader, crop, marks):
    """双叹号须平行且等高。只沿共同斜率扶正 OCR 临时字条，避免连续相同字被合并。"""
    (y, size, x, slope), (t, other, u, tilt) = marks
    if (abs(size-other) > .1*size or abs(tilt-slope) > .06
            or not .22*size <= abs(u-x) <= .75*size
            or abs(t-y+(u-x)*slope) > .12*size):
        return None
    slope = (slope+tilt)/2
    size = (size+other)/2
    x, y = (x+u)/2, (y+t)/2
    cosine = (1+slope*slope)**-.5
    sine = -slope*cosine
    top = round(y/cosine)
    if not 2*size <= top <= 9*size:
        return None
    crops, reads = [], []
    for fraction in (.68, .85):
        w = round(size*fraction)
        line = crop.transform((2*w, top+round(1.1*size)), Image.Transform.AFFINE,
                              (cosine, -sine, x-cosine*w+sine*top,
                               sine, cosine, y-sine*w-cosine*top),
                              Image.Resampling.BILINEAR, fillcolor="white")
        (text, score), (back, reverse) = reader._read(line)
        text = "".join(unicodedata.normalize("NFKC", text).split())
        if (not re.fullmatch(r"[\u3400-\u9fff]{2,7}!!", text) or score < .92
                or score-reverse < .25 or "!" in unicodedata.normalize("NFKC", back)
                or reads and reads[0][0] != text):
            return None
        crops.append(line)
        reads.append((text, score))
    chars = len(text)-2
    if not _aligned(np.asarray(line.convert("L")) < 160, (top, size, w, 0), chars):
        return None
    return _verified(reader, crops, chars, min(s for _, s in reads))


def _aligned(ink, mark, chars):
    """按叹号的字号和斜率往回检查，文字应在同一列，不能只有一串孤立圆点。"""
    end, size, center, slope = mark
    if not .8*size*chars <= end <= 2*size*chars:
        return False
    for k in range(chars):
        y = end-(k+.5)*size*1.08
        x = center + (y-end)*slope
        if not (0 < y < ink.shape[0] and 0 < x < ink.shape[1]):
            return False
        r = round(.4*size)
        patch = ink[max(0, round(y)-r):round(y)+r, max(0, round(x)-r):round(x)+r]
        if patch.size < 2.6*r*r or not .12 <= patch.mean() <= .85:
            return False
    return True


def _check(reader, page, box, angle, ink, mark):
    from .lettering import _expand

    crops = [_expand(page, box, pad).rotate(-angle, expand=True) for pad in (0, .08)]
    if crops[0].size == crops[1].size:
        return None
    readings = []
    for crop in crops:
        (text, score), (back, other) = reader._read(crop)
        text = "".join(unicodedata.normalize("NFKC", text).split())
        if (not re.fullmatch(r"[\u3400-\u9fff]{1,6}!", text) or score < .83
                or score-other < .16 or "!" in unicodedata.normalize("NFKC", back)):
            return None
        if readings and readings[0][0] != text:
            return None
        readings.append((text, score))
    chars = len(text)-1
    score = min(s for _, s in readings)
    if (chars == 1 and score < .90) or not _aligned(ink, mark, chars):
        return None
    return _verified(reader, crops, chars, score)


def _verified(reader, crops, chars, score):
    # 倾斜竖排的字形分类常偏向横排。只否决明确的反证，不把弱票算作支持。
    probs = np.mean(reader._glyphs(crops), axis=(0, 1))
    if probs[2] > .40 or max(probs[1:]) > .70:
        return None
    return chars, score, float(probs[0])


def bubble_direction(reader, page, boxes):
    """仅在其他线索不足时使用。相反的气泡方向互相抵消。"""
    found = []
    for box in dict.fromkeys(boxes):
        x, y, r, b = box
        short, long = sorted((r-x, b-y))
        if short < 20 or not 1.5*short <= long <= 7.5*short or short*long > 600000:
            continue
        crop = page.crop(box)
        ink = np.asarray(crop.convert("L")) < 160
        for turns in ((0, 2) if b-y > r-x else (1, 3)):
            view = np.rot90(ink, -turns)
            pairs = []
            marks = list(_marks(view, pairs))
            if len(pairs) == 2:
                result = _double(reader, crop.rotate(-90*turns, expand=True), pairs)
            elif len(marks) == len(pairs) == 1:
                result = _check(reader, page, box, 90*turns, view, marks[0])
            else:
                continue
            if result:
                if found and found[0][0] != turns:
                    return None
                # 双叹号在复读前已扶正，权重仍按原图中叹号的实际斜率计算。
                slope = np.mean([mark[3] for mark in pairs])
                found.append((turns, *result, abs(float(np.degrees(np.arctan(slope))))))
    if found:
        evidence = dict(kind="bubble", angle=90*found[0][0], lines=len(found),
                        chars=sum(v[1] for v in found), score=round(min(v[2] for v in found), 4),
                        glyph=round(float(np.mean([v[3] for v in found])), 4))
        if min(v[4] for v in found) >= SLANTED:
            evidence["skew"] = round(min(v[4] for v in found), 1)
        return evidence
