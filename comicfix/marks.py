"""通过白底叹号辅助核对朝向。单独使用时不能作为旋转依据。"""

import numpy as np
from PIL import Image
from scipy import ndimage


def _question_partner(window, width, height, dot_top, dot_height, dot_width):
    """相邻的问号应有上弯钩、居中的窄尾和独立圆点，两枚标点的基线须一致。"""
    pad = 4 * width
    top = pad - width // 2
    bottom = dot_top + dot_height + width // 2
    side = width // 5
    for block in (window[top:bottom, :pad-side], window[top:bottom, pad+width+side:]):
        ink = block < 160
        labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
        if count != 2 or block[~ink].mean() < 212:
            continue
        (y, x), (dy, dx) = ndimage.find_objects(labels)
        w, h = x.stop-x.start, y.stop-y.start
        dw, dh = dx.stop-dx.start, dy.stop-dy.start
        if not (1.5*width <= w <= 3.3*width and .40*h <= w <= .96*h
                and x.start > 0 and x.stop < block.shape[1]
                and abs(top+y.start-pad) <= .30*width
                and abs(top+y.stop-pad-height) <= .30*width
                and 0 < dy.start-y.stop <= 1.25*width
                and abs(top+dy.start-dot_top) <= .30*width
                and .78*dot_width <= dw <= 1.25*dot_width
                and .78*dot_height <= dh <= 1.25*dot_height
                and abs(dx.start+dx.stop-x.start-x.stop) <= .55*width):
            continue
        dot = labels[dy, dx] == 2
        if not (.75*dw <= dh <= 1.35*dw and .60 <= dot.mean() <= .92):
            continue
        hook = labels[y, x] == 1
        # 上半段先分开为左右两笔，右笔再向内弯到圆点的上方。
        upper = hook[h//8:h//2]
        split = upper[:, :w//3].any(1) & upper[:, 2*w//3:].any(1) & ~upper[:, w//2]
        tail = hook[-(h//5):]
        if (split.mean() >= .40 and tail.mean() < .38
                and abs(2*(x.start+np.nonzero(tail)[1].mean())+1-dx.start-dx.stop) <= .50*width):
            return True
    return False


def _has_dot(window, width, height):
    """笔画已转成竖向，四周各留四倍笔宽。检查下圆点和向下收尖的竖笔。"""
    pad = 4 * width
    bottom = pad + height
    stem = window[pad:bottom, pad:pad+width]
    # 倒置的小写 i 也有下圆点，但通常笔画等宽。忽略两端圆弧后仍须明显收窄。
    thickness = (stem < 160).mean(axis=1)
    part = height // 4
    top = thickness[1:part+1].mean()
    tail = thickness[-part-1:-1].mean()
    if top < .72 or tail > top-.11 or thickness[part:-part].mean() < .48:
        return False
    # 仅当另一枚问号也成立时，允许外侧画线靠近叹号。单个叹号沿用原留白。
    return _dot_matches(window, stem) or _dot_matches(window, stem, paired=True)


def _dot_matches(window, stem, *, paired=False):
    # 只看竖笔正下方，圆点前后都要有留白。
    height, width = stem.shape
    pad = 4 * width
    margin = width // 2
    side = width // 5 if paired else margin
    strip = window[pad-margin:, pad-side:pad+width+side]
    dark = strip < 160
    below = dark[height+margin:]
    ys = np.flatnonzero(below.any(1))
    if not len(ys) or not 0 < ys[0] <= 1.3*width:
        return False
    start = ys[0]
    gaps = np.flatnonzero(~below[start:].any(1))
    if not len(gaps) or not .70*width <= gaps[0] <= 1.5*width:
        return False
    dot = below[start:start+gaps[0]]
    xs = np.flatnonzero(dot.any(0))
    dw = xs[-1]-xs[0]+1
    if not (.70*width <= dw <= 1.45*width and .70*dw <= len(dot) <= 1.45*dw
            and abs(xs[0]+xs[-1]+1-strip.shape[1]) <= .48*width
            and dot.mean()*dot.shape[1]/dw >= .60 and ndimage.label(dot)[1] == 1):
        return False
    end = height + margin + start + len(dot) + margin
    zone = strip[:end]
    other = dark[:end].sum() - (stem < 160).sum() - dot.sum()
    if other or zone[zone >= 160].mean() < 212:
        return False
    return not paired or _question_partner(window, width, height, pad+height+start, len(dot), dw)


def exclamation_marks(page):
    """查找独立叹号的方向，四边同等对待。仅返回方向一致的提示。"""
    gray = page.convert("L")
    gray.thumbnail((2100, 2100), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray)
    labels, count = ndimage.label(pixels < 160, structure=np.ones((3, 3)))
    if count > 100000:
        return None
    areas = np.bincount(labels.ravel())
    found = []
    for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        dx, dy = x.stop-x.start, y.stop-y.start
        width, height = sorted((dx, dy))
        if width < 5 or not 2.95*width <= height <= 8*width or areas[i] < .45*dx*dy:
            continue
        pad = 4*width
        if (x.start < pad or y.start < pad or
                x.stop+pad > gray.width or y.stop+pad > gray.height):
            continue
        crop = pixels[y.start-pad:y.stop+pad, x.start-pad:x.stop+pad]
        for turns in ((0, 2) if dy > dx else (1, 3)):
            if _has_dot(np.rot90(crop, -turns), width, height):
                if found and found[0] != turns:
                    return None
                found.append(turns)
    if found:
        return dict(kind="marks", angle=90*found[0], lines=len(found), chars=0)
