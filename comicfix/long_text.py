"""以多列长正文中的小段字格核对方向，避免把整条竖排当成横排。"""

import numpy as np

from .lettering import STRAIGHT
from .vertical import _read_column


def _sample(page, box):
    """沿文字轴找到七个字距稳定的字格。只取一段，防止一整列重复投票。"""
    x, y, r, b = box
    with page.crop(box) as crop:
        ink = np.asarray(crop.convert("L")) < 150
    tall = b-y > r-x
    if not tall:
        ink = ink.T
    width = ink.shape[1]
    active = ink.sum(1) >= max(2, .06*width)
    runs = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    spans = [(int(a), int(z)) for a, z in runs if .34*width <= z-a <= .92*width
             and ink[a:z].any(0).sum() >= .34*width]
    pad = round(.12*width)
    for i in range(len(spans)-6):
        group = spans[i:i+7]
        gaps = np.diff([(a+z)/2 for a, z in group])
        if gaps.min() < .42*width or gaps.max() > min(1.08*width, 1.3*gaps.min()):
            continue
        start = max(0, group[0][0]-pad)
        stop = min(len(ink), group[-1][1]+pad)
        return (x, y+start, r, y+stop) if tall else (x+start, y, x+stop, b)


def long_columns(reader, page, boxes):
    """普通对白按短行读。仅对超出行长上限的大段正文做逐字横排复读。"""
    columns = []
    for x, y, r, b in boxes[:10]:
        short, long = sorted((r-x, b-y))
        tall = b-y > r-x
        if short < 9 or long <= 15*short or long < .30*(page.height if tall else page.width):
            continue
        # 同一列被拆成多个长框时，沿垂直于文字的轴去重。
        start, end = (x, r) if tall else (y, b)
        if any(tall == axis and start < hi and end > lo for axis, lo, hi, _ in columns):
            continue
        columns.append((tall, start, end, (x, y, r, b)))
    if len(columns) < 3:
        return None
    samples = [cut for _, _, _, box in columns if (cut := _sample(page, box))]
    if len(samples) < 3:
        return None
    votes = []
    for sample in samples:
        # 正反读、扩大留白重读及逐字横排复读均通过才算一票。原本的横排
        # 被当作竖排时，重排后的单字会横倒，还需四向字形支持才能计入。
        vote = _read_column(reader, page, sample)
        if (vote and vote["chars"] >= 6 and vote["score"] >= .92 and vote["glyph"] >= .70
                and vote["skew"] is not None and vote["skew"] <= STRAIGHT):
            votes.append(vote)
    if len(votes) < 3:
        return None
    if len({v["angle"] for v in votes}) != 1:
        return dict(kind="conflict", angle=0)
    return dict(kind="long_columns", angle=votes[0]["angle"], lines=len(votes),
                chars=sum(v["chars"] for v in votes), skew=max(v["skew"] for v in votes),
                score=round(sum(v["score"] for v in votes)/len(votes), 4),
                glyph=round(sum(v["glyph"] for v in votes)/len(votes), 4))
