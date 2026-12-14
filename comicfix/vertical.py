"""用横向重排的字形交叉验证竖排对白。临时字条只用于本地识别。"""

import re
import unicodedata

import numpy as np
from PIL import Image, ImageOps

from .lettering import _expand, line_skew, skew_rank


def _letters(text):
    return "".join(re.findall("[一-鿿ぁ-ヿ]", text))


def original_boxes(boxes, clockwise, size):
    """将旋转副本的半开检测框映回原图。复读时只旋转字框，不保留整页副本。"""
    w, h = size
    for x, y, r, b in boxes:
        if clockwise == 90:
            yield y, h-r, b, h-x
        elif clockwise == 180:
            yield w-r, h-b, w-x, h-y
        elif clockwise == 270:
            yield w-b, x, w-y, r
        else:
            yield x, y, r, b


def _row(crop, count):
    """按等高字格切分竖排，字形不旋转，按阅读顺序横排供 OCR 复读。"""
    step = crop.height / count
    side = max(crop.width, round(step))
    line = Image.new("RGB", (side*count, side), "white")
    for i in range(count):
        top, bottom = round(i*step), round((i+1)*step)
        cell = crop.crop((0, top, crop.width, bottom))
        line.paste(cell, (i*side+(side-cell.width)//2, (side-cell.height)//2))
    return ImageOps.expand(line, round(side*.06), fill="white")


def _read_column(reader, page, box, *, allow_upright_reflow=False):
    crop = page.crop(box)
    # 原识别器将竖条逆时针转成水平输入。正反读只能确定字序，
    # 把字格重排后复读，才能排除本来横排、整页横置等歧义。
    readings = reader._read(crop)
    idx = int(readings[1][1] > readings[0][1])
    text, score = readings[idx]
    text = "".join(text.split())
    letters = _letters(text)
    if (len(set(letters)) < 2 or not 2 <= len(text) <= 14 or len(text)-len(letters) > 2
            or score < .82 or score-readings[1-idx][1] < .20):
        return None
    if any(c.isalnum() and c not in letters for c in text):
        return None
    angle = (0 if crop.height > crop.width else 90) + 180*idx
    upright = crop.rotate(-angle, expand=True)
    if not .55 <= upright.height/(upright.width*len(text)) <= 1.55:
        return None
    repeated = reader._read(_expand(page, box, .10))
    again, check = repeated[idx]
    if _letters(again) != letters or check < .82 or check-repeated[1-idx][1] < .18:
        return None
    row = _row(upright, len(text))
    (across, strength), (_, reverse) = reader._read(row)
    if _letters(across) != letters or strength < .87 or strength-reverse < .23:
        return None
    votes = reader._glyphs([upright])[0]
    glyph = float(votes[:, 0].mean())
    # 两字叹词需有清晰的正向字形和句末标点。较长对白的三次读数需稳定。
    if len(letters) == 2:
        if (glyph < .70 or not unicodedata.normalize("NFKC", text).endswith(("?", "!", "。", "..."))
                or (votes.argmax(1) == 0).sum() < 3):
            return None
    elif (min(score, check) < .88 or glyph < .40 or votes.mean(0).argmax() != 0):
        # 窄竖条常被字形模型判作横置。仅对无强转向证据的原图，核对重排后的字形。
        # 三次读到同样的长句，且三次正反读数都明显分开，才可保留原向。
        if (not allow_upright_reflow or angle or len(letters) < 4 or len(set(letters)) < 3
                or min(score, check, strength) < .90
                or min(score-readings[1][1], check-repeated[1][1], strength-reverse) < .30):
            return None
        votes = reader._glyphs([row])[0]
        glyph = float(votes[:, 0].mean())
        if glyph < .80 or (votes.argmax(1) == 0).sum() < 3:
            return None
    return dict(kind="vertical", angle=angle, lines=1, chars=len(letters), skew=line_skew(crop, len(letters)),
                score=round(min(score, check, strength), 4), glyph=round(glyph, 4))


def _independent_columns(boxes):
    """一个字框在不同检测列表里可能出现多次，重叠的框不能作两票。"""
    selected = []
    for x, y, r, b in dict.fromkeys(boxes):
        area = (r-x)*(b-y)
        if any(max(0, min(r, right)-max(x, left))*max(0, min(b, bottom)-max(y, top))
               > .2*min(area, (right-left)*(bottom-top)) for left, top, right, bottom in selected):
            continue
        selected.append((x, y, r, b))
    return selected


def upright_columns(reader, page, boxes):
    """单个侧向票与多行正立文字相冲突，要求两列以上不同的竖排对白能逐字横排复读。"""
    verified = []
    for box in _independent_columns(boxes)[:17]:
        x, y, r, b = box
        short, long = sorted((r-x, b-y))
        if short < 9 or short > .13*min(page.size) or not 1.65*short <= long <= 13*short:
            continue
        entry = _read_column(reader, page, box)
        if not entry:
            continue
        if entry["angle"] != 0:
            return None
        verified.append(entry)
    if (len(verified) < 2 or sum(e["chars"] for e in verified) < 8
            or not any(e["chars"] >= 4 and e["score"] >= .94 and e["glyph"] >= .75 for e in verified)):
        return None
    return dict(kind="columns", angle=0, lines=len(verified), chars=sum(e["chars"] for e in verified),
                score=min(e["score"] for e in verified), glyph=min(e["glyph"] for e in verified))


def upright_dotted_column(reader, page, boxes):
    """小字对白中连续省略号常使等分字格错位。按实际笔画拆字，只核验原向。"""
    if not 1 <= len(boxes) <= 3:
        return None
    columns = [b for b in boxes if 9 <= b[2]-b[0] <= .07*page.width
               and 4*(b[2]-b[0]) <= b[3]-b[1] <= 13*(b[2]-b[0])]
    if len(columns) != 1:
        return None
    box, = columns
    with page.crop(box) as crop:
        (text, score), (_, back) = reader._read(crop)
        letters = _letters(text)
        if (not 4 <= len(letters) <= 10 or len(set(letters)) < 3 or score < .93 or score-back < .20
                or not re.search(r"[.…。・·]{2,}", text) or any(c.isalnum() and c not in letters for c in text)):
            return None
        with _expand(page, box, .10) as expanded:
            (again, check), (_, other) = reader._read(expanded)
        if _letters(again) != letters or check < .93 or check-other < .20:
            return None
        votes = reader._glyphs([crop])[0].mean(0)
        if votes[0] < .45 or votes[0]-max(votes[1:]) < .18:
            return None
        ink = np.asarray(crop.convert("L")) < 128
        spans = np.flatnonzero(np.diff(ink.any(axis=1), prepend=False, append=False)).reshape(-1, 2)
        side = crop.width
        spans = [(int(a), int(b)) for a, b in spans
                 if .43*side < b-a <= side and ink[a:b].any(axis=0).sum() > .43*side]
        if len(spans) != len(letters):
            return None
        scores = []
        for extra in (0, 1):
            with Image.new("RGB", (side*len(spans), side), "white") as row:
                for i, (a, b) in enumerate(spans):
                    with crop.crop((0, max(0, a-extra), side, min(crop.height, b+extra))) as cell:
                        row.paste(cell, (i*side, (side-cell.height)//2))
                with ImageOps.expand(row, max(1, round(.07*side)), fill="white") as padded:
                    (across, strength), (_, reverse) = reader._read(padded)
            if _letters(across) != letters or strength < .87 or strength-reverse < .30:
                return None
            scores.append(strength)
        if max(scores) >= .90:
            return dict(kind="dotted_column", angle=0, lines=1, chars=len(letters),
                        score=round(min(scores), 4), glyph=round(float(votes[0]), 4))


def vertical_direction(reader, page, boxes, *, allow_upright_reflow=False):
    found = []
    for box in boxes[:10]:
        x, y, right, bottom = box
        short, long = sorted((right-x, bottom-y))
        if short < 9 or short > .13*min(page.size) or not 1.65*short <= long <= 13*short:
            continue
        entry = _read_column(reader, page, box, allow_upright_reflow=allow_upright_reflow)
        if entry:
            found.append(entry)
    if len({r["angle"] for r in found}) > 1:
        return dict(kind="conflict", angle=0)
    if found:
        return max(found, key=lambda r: (skew_rank(r.get("skew")), r["chars"], r["score"]))
