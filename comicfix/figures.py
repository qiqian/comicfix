"""存疑页的局部构图和人物复核。可支持保留原向或预览建议，不能触发写回。"""

import numpy as np
from PIL import Image, ImageOps

from . import HOME


MODEL = HOME / "models" / "face_detect_v1.4_n.onnx"
SHA256 = "fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9"
SOURCE = ("deepghs/anime_face_detection/resolve/5cd298c0307a890c4762d50dcbfd7e62702c7476/"
          "face_detect_v1.4_n/model.onnx")


def _faces(raw, size):
    """合并同一张脸的候选框，映回原图，在原分辨率看脸部与周围构图。"""
    if raw.shape == (5, 8400):
        raw = raw.T
    if raw.shape != (8400, 5) or not np.isfinite(raw).all():
        raise ValueError("漫画人物检测输出异常")
    candidates = raw[raw[:, 4] >= .50]
    selected = []
    w, h = size
    scale = max(size)/640
    for i in np.argsort(-candidates[:, 4]):
        x, y, dx, dy, _ = map(float, candidates[i])
        if min(dx, dy) < 14 or not .45 <= dx/dy <= 2.2:
            continue
        if any(abs(x-cx) < .5*(width+dx) and abs(y-cy) < .5*(height+dy)
               for cx, cy, width, height in selected):
            continue
        cx, cy = (x-320)*scale+w/2, (y-320)*scale+h/2
        if 0 < cx < w and 0 < cy < h:
            selected.append((x, y, dx, dy))
            yield cx, cy, dx*scale, dy*scale
        if len(selected) >= 5:
            break


def _votes(page, face, predict):
    x, y, width, height = face
    for factor in (.8, 1.0):
        box = (max(0, round(x-factor*width)), max(0, round(y-factor*height)),
               min(page.width, round(x+factor*width)), min(page.height, round(y+factor*height)))
        with page.crop(box) as view:
            yield predict(view).mean(0)


def upright_faces(page, session, predict):
    image = ImageOps.pad(page, (640, 640), method=Image.Resampling.BILINEAR, color=(114, 114, 114))
    data = np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1)[None], dtype=np.float32)/255
    raw = session.run(None, {"images": data})[0][0]
    boxes = list(_faces(raw, page.size))
    if len(boxes) < 2:
        return False
    count = 0
    for face in boxes:
        scores = np.minimum.reduce(list(_votes(page, face, predict)))
        if scores[1:].max() >= .75:
            return False
        if scores[0] >= .75:
            count += 1
    return count >= 2


def upright_regions(page, predict):
    """至少两个互不重叠的方窗支持正立，并且九窗总体偏向正立。"""
    w, h = page.size
    side = min(w, h)//2
    tiles = []
    strong = []
    for y in (0, (h-side)//2, h-side):
        for x in (0, (w-side)//2, w-side):
            with page.crop((x, y, x+side, y+side)) as view:
                votes = predict(view).mean(0)
            if votes[1:].max() >= .85:
                return False
            tiles.append(votes)
            if votes[0] >= .80:
                strong.append((x, y))
    mean = np.mean(tiles, axis=0)
    separated = any(max(abs(x-l), abs(y-t)) >= side for x, y in strong for l, t in strong)
    return bool(separated and mean[0] >= .48 and mean[0]-max(mean[1:]) >= .20)


def sideways_hint(page, session, predict):
    """只给已确认长短边互换的页面找方向。两侧都有支持时不猜。"""
    candidates = []
    for angle in (90, 270):
        with page.rotate(-angle, expand=True) as view:
            if upright_faces(view, session, predict) or upright_regions(view, predict):
                candidates.append(angle)
    return candidates[0] if len(candidates) == 1 else 0
