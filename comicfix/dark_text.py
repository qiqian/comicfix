"""针对大块暗底上的白色章名、待续标记和页码，补充边缘文字证据。"""
import re
import unicodedata

import numpy as np
from PIL import Image, ImageOps

from .lettering import _band_candidates, _folio_geometry, _read_number


def _title(text):
    text = "".join(unicodedata.normalize("NFKC", text).upper().split())
    if re.fullmatch(r"第[0-9零一二三四五六七八九十百千]{1,7}[回话話章卷]", text):
        return "heading", text
    if re.match(r"^TOBECONTINUED(?:IN|NO|[.·…!！－—-]|$)", text):
        return "ending", "TOBECONTINUED"
    return None


def _strips(gray):
    """仅检查四边孤立的浅色文字行。将候选边转到底部后再裁字。"""
    from scipy import ndimage

    for turns in range(4):
        view = np.rot90(gray, -turns)
        h, w = view.shape
        band = view[int(.62*h):, int(.04*w):int(.96*w)]
        light = band > 135
        if light.mean() > .20:
            continue
        labels, count = ndimage.label(light.sum(axis=1) >= max(4, w//300))
        if count > 35:
            continue
        for ys, in ndimage.find_objects(labels):
            height = ys.stop - ys.start
            if not max(8, h*.01) <= height <= .05*h or ys.start == 0 or ys.stop == len(band):
                continue
            cols = np.flatnonzero(light[ys].sum(axis=0) >= 2)
            if not len(cols):
                continue
            x, right = cols[0], cols[-1] + 1
            width = right - x
            # 末尾附期号的英文待续行可能特别长。额外的宽行只接受高分待续语。
            if not (3*height <= width <= 20*height and width >= .2*w):
                continue
            if not .07 <= light[ys, x:right].mean() <= .55:
                continue
            yield turns*90, Image.fromarray(255-band[ys, x:right]).convert("RGB")


def _read_strip(reader, strip, angle):
    wide = strip.width > 18*strip.height
    crops, scores = [], []
    title = None
    for padding in (.22, .38, .30):
        # 仅当两次待续语一致、一强一略弱时，才用中等留白补读。
        if padding == .30 and (len(scores) != 1 or scores[0] < .90):
            return None
        crop = ImageOps.expand(strip, round(strip.height*padding), fill="white")
        if any(old.size == crop.size for old in crops):
            return None
        (text, score), (reverse, other) = reader._read(crop)
        form = _title(text)
        if not form or _title(reverse) or score-other < .16 or (title and form != title):
            return None
        title = form
        kind, phrase = form
        if wide and kind != "ending":
            return None
        if score < (.94 if wide or kind == "heading" else .84):
            return None
        crops.append(crop)
        if score >= .86:
            scores.append(score)
            if len(scores) == 2:
                break
    if len(scores) != 2:
        return None
    votes = reader._glyphs(crops)
    if any(v[:, 0].mean() < .55 or v.mean(0).argmax() != 0 for v in votes):
        return None
    return dict(kind=kind, angle=angle, chars=len(phrase), lines=1,
                score=round(min(scores), 4),
                glyph=round(float(np.mean([v[:, 0] for v in votes])), 4))


def _confirm_number(reader, raw, digits, reads, angle):
    """倒读也像数字时，保留原字宽再读。只接受正读稳定、倒读不稳定的页码。"""
    if (not set(digits).difference("01689") or raw.width <= raw.height
            or min(s for s, _, _ in reads) < .97
            or max(s-other for s, other, _ in reads) < .20):
        return None
    ink = np.asarray(raw.convert("L")) < 160
    cols = np.flatnonzero(ink.sum(axis=0) >= 2)
    if (np.count_nonzero(np.diff(cols) > 1)+1 != len(digits)
            or (ink & ink[::-1, ::-1]).sum() >= .70*ink.sum()):
        return None
    crops = [ImageOps.expand(raw, round(raw.height*f), fill="white") for f in (.20, 1/3)]
    if crops[0].size == crops[1].size:
        return None
    for crop in crops:
        (text, score), (back, other) = reader._read(crop)
        opposite = _read_number(back)
        if (_read_number(text) != (digits, False) or score < .96 or other >= .80
                or score-other < .20 or (opposite and opposite[0] == digits)):
            return None
        reads.append((score, other, opposite[0] if opposite else None))
    if len({reverse for _, _, reverse in reads}) == 1:
        return None
    votes = reader._glyphs(crops)
    if len(votes) != 2 or any(v[:, 0].mean() < .70 or not (v.argmax(1) == 0).all() for v in votes):
        return None
    return dict(kind="folio", angle=angle, lines=1, chars=len(digits),
                score=round(min(s for s, _, _ in reads), 4),
                glyph=round(float(np.mean([v[:, 0] for v in votes])), 4))


def _number(reader, band, left, right, angle):
    if not _folio_geometry(band, left, right):
        return None
    digits = band[:, left:right]
    cols = np.flatnonzero((digits < 160).sum(axis=0) >= 2)
    if not len(cols):
        return None
    # 宽间距数字会被读成标点，横向压缩后以两种留白复读。
    raw = Image.fromarray(digits[:, cols[0]:cols[-1]+1]).convert("RGB")
    small = raw.resize((max(1, round(raw.width*.65)), raw.height))
    crops = [ImageOps.expand(small, round(raw.height*f), fill="white") for f in (.25, .30)]
    reads = []
    value = None
    for crop in crops:
        (text, score), (back, other) = reader._read(crop)
        number, opposite = _read_number(text), _read_number(back)
        if (not number or not 2 <= len(number[0]) <= 4 or (value and number[0] != value)
                or score < .87 or score-other < (.09 if opposite else .20)
                or (opposite and (other >= .90 or opposite[0] == number[0]))):
            return None
        value = number[0]
        reads.append((score, other, opposite[0] if opposite else None))
    if any(reverse for _, _, reverse in reads):
        return _confirm_number(reader, raw, value, reads, angle)
    if max(s for s, _, _ in reads) < .93:
        return None
    votes = reader._glyphs(crops)
    if any(v.mean(0).argmax() != 0 for v in votes) or np.mean([v[:, 0] for v in votes]) < .50:
        return None
    return dict(kind="folio", angle=angle, lines=1, chars=len(value),
                score=round(min(s for s, _, _ in reads), 4),
                glyph=round(float(np.mean([v[:, 0] for v in votes])), 4))


def dark_text(reader, page):
    """只在暗页上使用小块 OCR。返回顺时针转正角度，证据不足或相互矛盾时返回 None。"""
    if reader is None or min(page.size) < 96:
        return None
    thumb = page.resize((64, 64), Image.Resampling.NEAREST).convert("L")
    if (np.asarray(thumb) < 90).mean() < .48:
        return None
    gray = np.asarray(page.convert("L"))
    results = []
    for index, (angle, strip) in enumerate(_strips(gray)):
        if index >= 4:
            return None
        found = _read_strip(reader, strip, angle)
        if found:
            results.append(found)
    inverse = Image.fromarray(np.where(gray > 125, np.uint8(0), np.uint8(255)))
    for index, (angle, band, left, right) in enumerate(_band_candidates(inverse)):
        if index >= 3:
            return None
        found = _number(reader, band, left, right, angle)
        if found:
            results.append(found)
    if results and len({item["angle"] for item in results}) == 1:
        return results[0]
    return None
