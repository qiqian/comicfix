"""在原始分辨率上取文字行，结合 OCR 正反读数和字形方向验证漫画朝向。"""

from dataclasses import dataclass
import re
import unicodedata

import numpy as np
from PIL import Image, ImageOps

from . import HOME


REVISION = "d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a"
BASE = f"Kellenok/PP-OCRv6_manga/resolve/{REVISION}/"
SOURCES = {
    "manga_det.onnx": (BASE + "det/manga_det.onnx",
                       "97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172"),
    "manga_rec.onnx": (BASE + "rec/manga_rec.onnx",
                       "5288bd221a9a047c6b7d1ff56bb98de8c875fb613df98ebe8754946448bda540"),
    "ppocrv6_dict.txt": (BASE + "ppocrv6_dict.txt",
                         "4f0f8971ecb95e3a4d278985d6eaac154413e81fda0b4c941db17389580e9e9b"),
}


# 字形模型给出四个直角方向。另测字列相对横轴或纵轴的偏斜，留出扫描误差。
STRAIGHT = 5.
SLANTED = 10.


def skew_rank(skew):
    if skew is None:
        return 0
    return 1 if skew <= STRAIGHT else -1 if skew >= SLANTED else 0


def line_skew(crop, chars):
    """按实际字心拟合行方向，返回偏离最近排版轴的角度。无法测量时不算正。"""
    if not 2 <= chars <= 24:
        return None
    ink = np.asarray(crop.convert("L")) < 150
    if crop.width > crop.height:
        ink = ink.T
    size = min(ink.shape[1], ink.shape[0] / chars)
    if size < 9 or not .02 <= ink.mean() <= .5:
        return None
    # 跳过扫描散点和句末小圆点，避免短对白的标点拉歪整列。
    rows = np.flatnonzero(ink.sum(1) >= max(2, .06*size))
    spans = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
    spans = [s for s in spans if len(s) >= .30*size and ink[s].any(0).sum() >= .38*size]
    if not spans:
        return None
    if len(spans) != chars:
        # 笔画粘连或一个字被分段时，按已读出的字数划分字格。
        extent = np.arange(spans[0][0], spans[-1][-1]+1)
        if len(extent) < .45*size*chars:
            return None
        spans = np.array_split(extent, chars)
    centers = []
    for span in spans:
        cols = np.flatnonzero(ink[span].sum(0) >= max(1, .06*len(span)))
        if len(cols) < .30*size:
            return None
        centers.append(((span[0]+span[-1])/2, (cols[0]+cols[-1])/2))
    y, x = np.array(centers).T
    y -= y.mean()
    slope = (x @ y) / (y @ y)
    if np.std(x - slope*y) > .14*size:
        return None
    return round(float(np.degrees(np.arctan(abs(slope)))), 1)


@dataclass(frozen=True)
class Line:
    angle: int
    length: int
    score: float
    margin: float | None  # 只正读时没有反向分差
    glyph: float
    skew: float | None = None


def consensus(lines):
    """至少两条可读且相互独立的文字行。文字内容不写入数据库或运行报告。"""
    # 至少两行平直正文相互印证时，斜排的特效字不与正文等票。
    if sum(skew_rank(line.skew) > 0 for line in lines) >= 2:
        lines = [line for line in lines if skew_rank(line.skew) >= 0]
    if len(lines) < 2 or len({line.angle for line in lines}) != 1:
        return None
    chars = sum(line.length for line in lines)
    if chars < (6 if lines[0].angle == 0 else 7):
        return None
    skews = [line.skew for line in lines if line.skew is not None]
    return dict(angle=lines[0].angle, lines=len(lines), chars=chars,
                skew=float(np.median(skews)) if len(skews) >= 2 else None,
                score=round(sum(line.score for line in lines) / len(lines), 4),
                glyph=round(sum(line.glyph for line in lines) / len(lines), 4))


def _footer_angle(box, size):
    """横排页码通常在底边中间或角落。将该边移到底部需顺时针转多少度。"""
    x, y, right, bottom = box
    w, h = size
    dx, dy = right - x, bottom - y
    if dx >= dy:
        mid, edge = (x + right) / (2*w), (y + bottom) / (2*h)
        angle = 0 if edge > .5 else 180
    else:
        mid, edge = (y + bottom) / (2*h), (x + right) / (2*w)
        angle = 90 if edge > .5 else 270
        dx, dy, w, h = dy, dx, h, w
    if (min(edge, 1-edge) <= .065 and min(mid, abs(mid-.5), 1-mid) <= .16
            and 1.2*dy <= dx <= 8*dy and dx <= .23*w and dy <= .05*h):
        return angle
    return None


def _read_number(text):
    # 有些扫描件使用长短横线夹住页码。只接受整个区域为数字的情况。
    compact = "".join(unicodedata.normalize("NFKC", text).split())
    digits = compact.strip("-‐‑–—―−ー")
    if re.fullmatch("[0-9]{1,4}", digits) and int(digits) > 0:
        return digits, len(compact) > len(digits)
    return None


def _band_candidates(page):
    """只取四个边缘中央的孤立横线对，按可能的正向返回小块，不旋转整幅像素。"""
    from scipy import ndimage
    gray = np.asarray(page.convert("L"))
    for turns in range(4):
        view = np.rot90(gray, -turns)
        h, w = view.shape
        band = view[-round(h*.08):, round(w*.30):round(w*.70)]
        ink = band < 160
        blobs, count = ndimage.label(ink, structure=np.ones((3, 3)))
        if count > 500:
            continue
        dashes = [(x, y) for y, x in ndimage.find_objects(blobs)
                  if max(6, .008*w, 4*(y.stop-y.start)) <= x.stop-x.start <= .04*w]
        if not 2 <= len(dashes) <= 12:
            continue
        for left, ly in dashes:
            for right, ry in dashes:
                scale = left.stop-left.start
                mid = (ly.start + ly.stop + ry.start + ry.stop)//4
                if not (.75*scale <= right.stop-right.start <= 1.3*scale
                        and 1.4*scale <= right.start-left.stop <= 5*scale
                        and abs(ly.start-ry.start) <= .18*scale
                        and abs(left.start+right.stop-band.shape[1]) <= .2*w
                        and band.shape[0]-mid <= .065*h):
                    continue
                a, b = left.start, right.stop
                # 上下投影约束数字高度，四周必须有清晰的留白。
                if a < scale or b+scale > band.shape[1] or mid < scale:
                    continue
                y = mid-scale
                row = ink[y:mid+scale, a:b]
                ys = np.flatnonzero(row.sum(axis=1) >= 2)
                if len(ys) < 5:
                    continue
                top, bottom = y+ys[0], y+ys[-1]+1
                if not (.75*scale <= bottom-top <= 1.45*scale and
                        abs(top+bottom-2*mid) <= .45*scale):
                    continue
                pad = max(3, round(scale*.28))
                outer = ink[top-pad:bottom+pad, a-pad:b+pad]
                if outer.sum()-ink[top:bottom, a:b].sum() > 4:
                    continue
                yield 90*turns, band[top:bottom, a:b], left.stop-a, right.start-a


def _folio_geometry(band, left, right):
    """验证边缘横线之间有 2 至 4 个等高、彼此分开的字形。仅作辅助证据。"""
    from scipy import ndimage

    ink = band < 160
    digits = ink[:, left:right]
    height, width = digits.shape
    if height < 5 or not 1.7 * height <= width <= 4.5 * height:
        return False
    if not .10 <= digits.mean() <= .56:
        return False
    lrows = np.nonzero(ink[:, :left])[0]
    rrows = np.nonzero(ink[:, right:])[0]
    if not lrows.size or not rrows.size:
        return False
    mid = (lrows.mean() + rrows.mean() + 1) / (2 * height)
    if not .33 <= mid <= .72:
        return False
    labels, _ = ndimage.label(digits, structure=np.ones((3, 3)))
    count = 0
    for ys, xs in ndimage.find_objects(labels):
        w, h = xs.stop - xs.start, ys.stop - ys.start
        if w * h <= .08 * height**2:
            continue
        if h < .77 * height or not .09 * height <= w <= 1.1 * height:
            return False
        count += 1
    return 2 <= count <= 4


def _expand(page, box, factor):
    x, y, r, b = box
    pad = int(min(r-x, b-y) * factor)
    return page.crop((max(0, x-pad), max(0, y-pad), min(page.width, r+pad), min(page.height, b+pad)))


def _exclamation(ink):
    """正向字框末尾需有独立的长竖笔和下圆点。返回前面一至两个方形字的估计字数。"""
    from scipy import ndimage

    h, w = ink.shape
    vertical = h > w
    # 竖排以行间隙分离正文、竖笔和圆点。横排先分离最右的标点。
    parts = ndimage.find_objects(ndimage.label(ink.any(axis=1 if vertical else 0))[0])
    n = 2 if vertical else 1
    if len(parts) <= n:
        return 0
    end = parts[-n-1][0].stop
    start = parts[-n][0].start
    if vertical:
        char, mark = ink[:end], ink[start:]
    else:
        char, mark = ink[:, :end], ink[:, start:]
    span, unit = char.shape if vertical else char.shape[::-1]
    if not (.65*unit <= span <= 2.65*unit and .08 <= char.mean() <= .80
            and start-end <= .65*unit and .62*unit <= mark.shape[0] <= 1.4*unit):
        return 0
    chars = 1 if span < 1.5*unit else 2
    if chars == 2 and any(p.mean() < .08 for p in np.array_split(char, 2, axis=0 if vertical else 1)):
        return 0
    labels, count = ndimage.label(mark, structure=np.ones((3, 3)))
    if count != 2:
        return 0
    (stem, sx), (dot, dx) = ndimage.find_objects(labels)
    length, width = stem.stop-stem.start, sx.stop-sx.start
    dh, dw = dot.stop-dot.start, dx.stop-dx.start
    if (2.7*width <= length <= 13*width and .38*unit <= length <= 1.05*unit
            and .55*width <= dw <= 1.8*width and .6*dw <= dh <= 1.6*dw and dw >= 3
            and 0 < dot.start-stem.stop <= 1.9*dh
            and abs(sx.start+sx.stop-dx.start-dx.stop) <= .75*width
            and (not vertical or abs(sx.start+sx.stop-w) <= .42*w)
            and mark[stem, sx].mean() >= .48 and mark[dot, dx].mean() >= .5):
        return chars
    return 0


def _heading_boxes(prob, size, regions):
    """两行标题常被连成一框，首字还可能与下一行的首字单独成列。复用已有检测图。"""
    from scipy import ndimage
    height, width = prob.shape
    w, h = size
    for x, y, right, bottom in regions:
        dx, dy = right - x, bottom - y
        if not (1.2 * dy <= dx <= 3 * dy and dy >= 16 and
                (y < .3 * height or bottom > .7 * height)):
            continue
        ink = (prob[y:bottom, x:right] >= .5).mean(axis=1) >= .45
        bands = [s for s, in ndimage.find_objects(ndimage.label(ink)[0]) if s.stop-s.start >= .2*dy]
        if len(bands) != 2:
            continue
        for l, t, r, b in regions:
            if 0 <= x-r <= .6*dy and abs(t-y) <= .2*dy and abs(b-bottom) <= .2*dy:
                x = l
                break
        top = bands[0]
        pad = round(.7 * (top.stop - top.start))
        yield (max(0, round((x-pad)*w/width)), max(0, round((y+top.start-pad)*h/height)),
               min(w, round((right+pad)*w/width)), min(h, round((y+top.stop+pad)*h/height)))


def _boxes(prob, size, headings=None, glyph_boxes=None):
    from scipy import ndimage
    height, width = prob.shape
    w, h = size
    labels, count = ndimage.label(prob > .15, structure=np.ones((3, 3)))
    if count > 4000:
        return []
    candidates = []
    compact = []
    regions = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        dx, dy = xs.stop - xs.start, ys.stop - ys.start
        if min(dx, dy) < 3:
            continue
        score = float(prob[ys, xs][labels[ys, xs] == i].mean())
        if score < .50:
            continue
        if headings is not None:
            regions.append((xs.start, ys.start, xs.stop, ys.stop))
        pad = .7 * dx * dy / (dx + dy)
        box = (max(0, round((xs.start-pad)*w/width)), max(0, round((ys.start-pad)*h/height)),
               min(w, round((xs.stop+pad)*w/width)), min(h, round((ys.stop+pad)*h/height)))
        short, long = sorted((box[2]-box[0], box[3]-box[1]))
        if glyph_boxes is not None and score >= .58 and short >= 8 and min(dx, dy) >= 4:
            compact.append((score, box))
        if short >= 10 and (2 * short <= long <= 15 * short or _footer_angle(box, size) is not None):
            candidates.append((score * long * short, box))
    selected = []
    for _, (x, y, right, bottom) in sorted(candidates, reverse=True):
        # 小号页码容易被对话框挤出前 7 项，另留最多三个边缘位置。
        if len(selected) >= 7 and _footer_angle((x, y, right, bottom), size) is None:
            continue
        area = (right-x)*(bottom-y)
        if any(max(0, min(right, r)-max(x, l)) * max(0, min(bottom, b)-max(y, t))
               > .3 * min(area, (r-l)*(b-t)) for l, t, r, b in selected):
            continue
        selected.append((x, y, right, bottom))
        if len(selected) >= 10:
            break
    if headings is not None and len(selected) <= 4 and len(regions) <= 12:
        headings.extend(_heading_boxes(prob, size, regions))
    if glyph_boxes is not None:
        for _, (x, y, r, b) in sorted(compact, reverse=True):
            if any(max(0, min(r, right)-max(x, l))*max(0, min(b, bottom)-max(y, t))
                   > .2*min((r-x)*(b-y), (right-l)*(bottom-t)) for l,t,right,bottom in glyph_boxes):
                continue
            glyph_boxes.append((x, y, r, b))
            if len(glyph_boxes) == 10:
                break
    return selected


def upright_volume(reader, page, boxes):
    """仅为白底两行书名页补充原向证据。粗体英文的字形投票容易把上下混淆。"""
    w, h = page.size
    if w >= h or not 1 <= len(boxes) <= 4 or not any(
            r-x >= 1.5*(b-y) and y > .60*h for x, y, r, b in boxes):
        return False
    # 卷号可能漏框或与书名粘在同一检测框里。按整页墨迹分行，排除插画、页边和其他正文。
    gray = np.asarray(page.convert("L"))
    if np.count_nonzero(gray < 225) > .08*w*h:
        return False
    ink = gray < 160
    edges = np.flatnonzero(np.diff(ink.any(axis=1), prepend=False, append=False))
    if len(edges) != 4:
        return False
    a, b, c, d = map(int, edges)
    if not (.65*h < a and 12 <= b-a <= .12*h and 12 <= d-c <= b-a and c-b <= b-a):
        return False
    rows = []
    for top, bottom in ((a, b), (c, d)):
        xs = np.flatnonzero(ink[top:bottom].any(axis=0))
        x, r = int(xs[0]), int(xs[-1])+1
        if not 1.5*(bottom-top) <= r-x <= min(.85*w, 14*(bottom-top)):
            return False
        rows.append((x, top, r, bottom))
    x, _, r, _ = rows[0]
    left, _, right, _ = rows[1]
    if not (left >= x-.02*w and right <= r+.02*w and right-left < r-x):
        return False
    # 两档留白分别正反读。卷号中的 6、8 等倒读也可能高分，主要分差须由长书名提供。
    volume = re.compile(r"VOL(?:UME)?\.?[0-9]{1,4}")
    for index, box in enumerate(rows):
        words = []
        with page.crop(box) as line:
            for pad in (.15, .25):
                with ImageOps.expand(line, round(line.height*pad), fill="white") as crop:
                    (text, score), (back, reverse) = reader._read(crop)
                word, other = ("".join(unicodedata.normalize("NFKC", s).upper().split())
                               for s in (text, back))
                if score < .94 or score-reverse < (.04 if index else .16):
                    return False
                if index:
                    if not volume.fullmatch(word) or volume.fullmatch(other):
                        return False
                elif not re.fullmatch("[A-Z]{5,24}", word) or len(set(word)) < 3:
                    return False
                words.append(word)
        if words[0] != words[1]:
            return False
    return True


def upright_print(reader, page, boxes, visual):
    """只补充常规画幅的原向证据。此处不产生旋转建议，也不放宽通用字形阈值。"""
    # 封面美术字体常使文档字形模型失效。至少两处独立英文在不同留白下
    # 都能稳定正读、倒读明显较差时，允许 OCR 互相印证。
    words = {}
    for box in dict.fromkeys(boxes):
        x, y, r, b = box
        if not 2*(b-y) <= r-x <= 15*(b-y):
            continue
        forms = []
        for pad in (0, .15):
            with _expand(page, box, pad) as crop:
                (text, score), (_, reverse) = reader._read(crop)
            word = "".join(text.split())
            if score < .97 or score-reverse < .20 or not re.fullmatch("[a-zA-Z]{4,}", word):
                break
            forms.append(word.upper())
        if len(forms) == 2 and forms[0] == forms[1] and len(set(forms[0])) >= 3:
            for other, (top, bottom) in words.items():
                if (other != forms[0] and len(other)+len(forms[0]) >= 10
                        and max(y-bottom, top-b) > .10*page.height):
                    return "credits"
            words[forms[0]] = (y, b)
    # 单个数字正反可能相同。仅当整图及局部都更支持原向时，允许唯一的
    # 底边居中双横线页码作补证，裸数字两次复读必须一致。
    doc = visual.document
    if visual.guess or visual.score < .50 or not doc or doc[0] <= max(doc[1:]):
        return None
    candidates = iter(_band_candidates(page))
    first = next(candidates, None)
    if first is None or first[0] or next(candidates, None) is not None:
        return None
    _, band, left, right = first
    h = band.shape[0]
    if h < 10 or not .7*h <= right-left <= 1.65*h:
        return None
    digits = Image.fromarray(band[:, left:right]).convert("RGB")
    found = []
    for pad in (.15, .30):
        with ImageOps.expand(digits, round(h*pad), fill="white") as crop:
            (text, score), _ = reader._read(crop)
        if score < .97 or not re.fullmatch("[1-9]", text):
            return None
        found.append(text)
    return "footer" if found[0] == found[1] else None


class TextReader:
    def __init__(self, doc):
        import onnxruntime as ort
        from .vision import digest
        self.doc = doc
        folder = HOME / "models"
        for name, (_, expected) in SOURCES.items():
            if not (folder / name).is_file() or digest(folder / name) != expected:
                raise RuntimeError(f"本地漫画 OCR 文件 {name} 缺失或校验未通过，请运行 setup_local.py")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.det, self.rec = [ort.InferenceSession(str(folder / name), options,
                              providers=["CPUExecutionProvider"])
                              for name in ("manga_det.onnx", "manga_rec.onnx")]
        with (folder / "ppocrv6_dict.txt").open(encoding="utf-8") as fp:
            self.vocab = [""] + [line.rstrip("\r\n") for line in fp] + [" "]

    @staticmethod
    def _predict(session, data):
        inp = np.ascontiguousarray(data.transpose(0, 3, 1, 2), dtype=np.float32)
        out = session.run(None, {session.get_inputs()[0].name: inp})[0]
        if not np.isfinite(out).all():
            raise ValueError("漫画 OCR 推断结果异常")
        return out

    def locate(self, page, *, headings=None, glyph_boxes=None):
        size = tuple(32 * max(1, round(30 * n/max(page.size))) for n in page.size)
        image = page.resize(size, Image.Resampling.BILINEAR)
        bgr = np.asarray(image, dtype=np.float32)[:, :, ::-1] / 255
        data = (bgr - [.485, .456, .406]) / [.229, .224, .225]
        return _boxes(self._predict(self.det, data[None])[0, 0], page.size, headings, glyph_boxes)

    def _read(self, crop, *, forward_only=False):
        if crop.height > crop.width:
            crop = crop.transpose(Image.Transpose.ROTATE_90)
        size = (round(48 * crop.width / crop.height), 48)
        image = crop.resize(size, Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32)[:, :, ::-1] / 127.5 - 1
        batch = pixels[None] if forward_only else np.stack((pixels, pixels[::-1, ::-1]))
        predictions = self._predict(self.rec, batch)
        if predictions.shape[0] != len(batch) or predictions.shape[-1] != len(self.vocab):
            raise ValueError("漫画 OCR 输出与字典不匹配")
        results = []
        for scores in predictions:
            ids = scores.argmax(1)
            keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
            text = "".join(self.vocab[i] for i in ids[keep])
            confidence = float(scores[keep].max(1).mean()) if text else 0.
            results.append((text, confidence))
        return results

    def _glyphs(self, crops):
        # 保持文字原有方向，去掉人物、背景等干扰。四向检测后抵消人为旋转。
        from .vision import align
        images = np.stack([np.asarray(ImageOps.pad(c, (224, 224), color="white")) for c in crops])
        batch = np.stack([np.rot90(images, -i, axes=(1, 2)) for i in range(4)], axis=1)
        data = (batch.reshape(-1, 224, 224, 3).astype(np.float32) / 255 -
                [.485, .456, .406]) / [.229, .224, .225]
        return [align(group) for group in self._predict(self.doc, data).reshape(-1, 4, 4)]

    def _forward_lines(self, samples):
        """同卷常规版式上，两处正立且平直的正文可以直接保留原向。"""
        if any(angle for _, _, angle, _ in samples):
            return
        # _boxes 已排除重叠框。只读两个高置信框，任一不稳就恢复常规复核。
        strong = [(crop, glyph) for _, crop, _, glyph in samples if glyph >= .85]
        if len(strong) < 2:
            return
        lines = []
        for crop, glyph in strong[:2]:
            text, score = self._read(crop, forward_only=True)[0]
            letters = [ch for ch in text if ch.isalpha()]
            if score < .95 or len(letters) < 3 or len(set(letters)) < 2:
                return
            skew = line_skew(crop, len(letters))
            if skew_rank(skew) != 1:
                return
            lines.append(Line(0, len(letters), score, None, glyph, skew))
        return lines

    def lines(self, page, boxes=None, *, short=None):
        boxes = self.locate(page) if boxes is None else boxes
        boxes = boxes[:7]
        if not boxes or (len(boxes) < 2 and short is None):
            return []
        crops = [page.crop(box) for box in boxes]
        samples = []
        for box, crop, votes in zip(boxes, crops, self._glyphs(crops)):
            avg = votes.mean(0)
            label = int(avg.argmax())
            if avg[label] < .72 or (votes.argmax(axis=1) == label).sum() < 3:
                continue
            samples.append((box, crop, (-90 * label) % 360, float(avg[label])))
        if page.info.get("_comic_regular") and not page.info.get("_comic_swapped"):
            forward = self._forward_lines(samples)
            if forward:
                return forward
        lines = []
        for box, crop, angle, glyph in samples:
            # 竖排识别前会逆时针转 90°，因此不能直接拿 OCR 分数比较四个角度。
            # 用字形选定轴向，再比较同一框正读与倒读，二者必须同时支持该角度。
            reverse = (angle in (90, 180) if crop.height > crop.width else angle in (180, 270))
            readings = self._read(crop)
            text, score = readings[int(reverse)]
            opposite, other = readings[int(not reverse)]
            letters = [ch for ch in text if ch.isalpha()]
            if len(set(letters)) < 2 or score < .88 or score-other < .16 or text == opposite:
                continue
            skew = line_skew(crop, len(letters))
            if short is not None and angle == 0 and glyph >= .82 and score >= .90:
                short.append((score, box, "".join(letters), glyph, skew))
            if len(letters) >= 3 or (angle == 0 and score >= .93 and glyph >= .80):
                lines.append(Line(angle, len(letters), score, score - other, glyph, skew))
        return lines

    def _upright_line(self, page, candidates):
        """单行只支持保留。留白复读后，字形和正文都要稳定，排除单字及正反近似。"""
        def priority(candidate):
            score, _, _, _, skew = candidate
            return skew_rank(skew), score

        for score, box, letters, glyph, skew in sorted(candidates, key=priority, reverse=True)[:2]:
            crop = _expand(page, box, .12)
            (text, check), (opposite, other) = self._read(crop)
            if (check < .90 or max(score, check) < .94 or check-other < .16
                    or "".join(ch for ch in text if ch.isalpha()) != letters):
                continue
            floor = .80
            if text == opposite:
                # lines 已要求紧框正反异文。扩大留白后，弱倒读有时会猜中同一英文词。
                # 仅凭原图上平直且两次高分的横排词保留原向，试转视野不能据此提议旋转。
                word = letters.lower()
                if (page.info.get("_comic_trial") or page.info.get("_comic_swapped")
                        or crop.width <= crop.height or skew_rank(skew) != 1
                        or not letters.isascii() or len(word) < 4 or len(set(word)) < 3
                        or word == word[::-1] or min(score, check) < .97 or check-other < .25
                        or glyph < .85):
                    continue
                floor = .85
            votes = self._glyphs([crop])[0]
            if votes[:, 0].mean() >= floor and (votes.argmax(1) == 0).sum() >= 3:
                result = dict(kind="short", angle=0, lines=1, chars=len(letters), skew=skew,
                              score=round(min(score, check), 4),
                              glyph=round(min(glyph, float(votes[:, 0].mean())), 4))
                if (len(letters) == 2 and skew is not None and skew <= STRAIGHT
                        and result["score"] >= .95 and result["glyph"] >= .85):
                    # 竖排 OCR 会把整列转横，另按字格横排一次，核实字本身正立。
                    if crop.width >= crop.height:
                        result["verified"] = True
                    elif 2 <= len(text.strip()) <= 4:
                        from .vertical import _row
                        with page.crop(box) as column, _row(column, len(text.strip())) as row:
                            (across, strength), (_, reverse) = self._read(row)
                        result["verified"] = (strength >= .90 and strength-reverse >= .23
                                              and "".join(ch for ch in across if ch.isalpha()) == letters)
                return result
        return None

    def _folio(self, page, box, angle):
        # 正反识别同一页码，扩大视野复读，防止紧贴页边的数字或横线被截断。
        readings = []
        # 底边的短横线容易受分格线影响，另试两种较小的留白。其余方向维持原要求。
        for factor in ((0, .12, .30, .5, .6) if angle == 0 else (0, .5, .6)):
            # 紧框读不清时先少量留白，避免引入页码上方的分格线。
            if angle and factor == .5 and not readings:
                factor = .12
            crop = _expand(page, box, factor).rotate(-angle, expand=True)
            (text, score), (opposite, other) = self._read(crop)
            number = _read_number(text)
            if (number and score >= .82 and score - other >= .16
                    and (not _read_number(opposite) or _read_number(opposite)[0] != number[0])):
                readings.append((number, score, crop))
            if len(readings) >= 2 and max(row[1] for row in readings) >= .94:
                break
        if len(readings) < 2 or len({num for (num, _), _, _ in readings}) != 1:
            return None
        digits = readings[0][0][0]
        decorated = any(number[1] for number, _, _ in readings)
        if not decorated and (len(digits) < 2 or min(row[1] for row in readings) < .94):
            return None
        score = max(row[1] for row in readings)
        repeated = (angle == 0 and len(digits) >= 2 and len(readings) >= 3 and
                    all(number[1] for number, _, _ in readings) and score >= .90)
        if score < .94 and not repeated:
            return None
        directions = self._glyphs([row[2] for row in readings])
        floor = .82 if score < .94 else .70
        if any(v[:, 0].mean() < floor or (v.argmax(1) == 0).sum() < 3 for v in directions):
            return None
        return dict(kind="folio", angle=angle, lines=1, chars=len(digits),
                    score=round(score, 4), glyph=round(float(np.mean([v[:, 0] for v in directions])), 4))

    def _band_folio(self, page, margins=None):
        """最终兜底。两次裸数字和一次带横线的读数须相符，三幅字形都要支持正向。"""
        evidence = []
        for i, (angle, band, left, right) in enumerate(_band_candidates(page)):
            if i >= 4:
                if margins is not None:
                    margins.clear()
                return None
            if margins is not None and _folio_geometry(band, left, right):
                margins.append(angle)
            height = band.shape[0]
            full = Image.fromarray(band).convert("RGB")
            digits = full.crop((left, 0, right, height))
            crops = [ImageOps.expand(c, round(height*f), fill="white")
                     for c, f in ((digits, .20), (digits, .35), (full, .35))]
            found = []
            for crop in crops:
                (text, score), (opposite, other) = self._read(crop)
                number = _read_number(text)
                if not number or not 2 <= len(number[0]) <= 4:
                    break
                if found and number[0] != found[0][0]:
                    break
                found.append((number[0], score, score-other, number[1]))
            if len(found) != 3 or not found[2][3] or found[2][1] < .72:
                continue
            if (min(row[1] for row in found[:2]) < .90 or max(row[1] for row in found[:2]) < .94
                    or min(row[2] for row in found[:2]) < .06 or max(row[2] for row in found[:2]) < .16):
                continue
            votes = self._glyphs(crops)
            if any((v.argmax(1) == 0).sum() < 3 or v[:, 0].mean() < .70 for v in votes):
                continue
            evidence.append(dict(kind="folio", angle=angle, lines=1, chars=len(found[0][0]),
                                 score=round(min(row[1] for row in found[:2]), 4),
                                 glyph=round(float(np.mean([v[:, 0] for v in votes])), 4)))
        if len(evidence) == 1:
            return evidence[0]

    def _heading(self, page, box):
        # 只有章标题没有对白时，用两种视野复查可明确辨认的水平标题。
        x, y, right, bottom = box
        if (right-x < 2*(bottom-y) or
                (y > page.height*.3 and bottom < page.height*.7)):
            return None
        forms = []
        for factor in (0, .3):
            (text, score), (back, opposite) = self._read(_expand(page, box, factor))
            title = "".join(unicodedata.normalize("NFKC", text).upper().split())
            reverse = "".join(unicodedata.normalize("NFKC", back).upper().split())
            pattern = r"(?:CHAPTER|PART|VOLUME|BOOK)(?:[0-9]{1,4})?|第[0-9零一二三四五六七八九十百千]{1,7}[回话話章卷]"
            # 十、七、回倒看也容易被识别。只为两端有明确章回格式的高分读数放宽分差。
            margin = .08 if title.startswith("第") and score >= .98 else .20
            if (score < .93 or score-opposite < margin or not re.fullmatch(pattern, title)
                    or re.fullmatch(pattern, reverse)):
                return None
            forms.append((title, score))
        if forms[0][0] == forms[1][0]:
            return dict(kind="heading", angle=0, lines=1, chars=len(forms[0][0]),
                        score=round(min(s for _, s in forms), 4))

    def _chapter_end(self, page, box):
        """识别页脚的横排章名加“完”。最后一字、位置和字形都要相符。"""
        x, y, right, bottom = box
        dx, dy = right-x, bottom-y
        if dx >= 2.5*dy and (y > .85*page.height or bottom < .15*page.height):
            angle = 0 if y > .85*page.height else 180
        elif dy >= 2.5*dx and (x > .85*page.width or right < .15*page.width):
            angle = 90 if x > .85*page.width else 270
        else:
            return None
        reads = []
        crops = [_expand(page, box, f).rotate(-angle, expand=True) for f in (.10, .15)]
        for crop in crops:
            (text, score), (other, reverse) = self._read(crop)
            text = "".join(unicodedata.normalize("NFKC", text).upper().split())
            if (not re.fullmatch(r"[一-鿿]{2,12}[IVX0-9]{0,5}完", text) or "完" in other
                    or score < .85 or score-reverse < .22):
                return None
            reads.append((text, score))
        if reads[0][0] != reads[1][0] or max(s for _, s in reads) < .92:
            return None
        votes = self._glyphs(crops)
        if all(v[:, 0].mean() >= .60 and (v.argmax(1) == 0).sum() >= 3 for v in votes):
            return dict(kind="ending", angle=angle, chars=len(text), lines=1,
                        score=round(min(s for _, s in reads), 4),
                        glyph=round(float(np.mean([v[:, 0] for v in votes])), 4))
        return None

    def _compact_text(self, page, boxes, *, candidates=None):
        """短对白可能没有完整文字行。至少两个独立区域、各自四向复测且方向一致。"""
        if not boxes or (len(boxes) < 2 and candidates is None):
            return None
        labels, scores = set(), []
        for box, votes in zip(boxes, self._glyphs([page.crop(b) for b in boxes])):
            avg = votes.mean(0)
            label = int(avg.argmax())
            if avg[label] >= .65 and (votes.argmax(1) == label).sum() >= 3:
                labels.add(label)
                scores.append(float(avg[label]))
                if candidates is not None and avg[label] >= .68:
                    candidates.append((float(avg[label]), (-90*label) % 360, box))
        if len(labels) == 1 and len(scores) >= 2 and sum(scores)/len(scores) >= .75:
            return dict(kind="glyphs", angle=(-90*labels.pop()) % 360, lines=len(scores),
                        chars=0, glyph=round(sum(scores)/len(scores), 4))

    def _snippet(self, page, candidates):
        """复读短对白。单字须带问号或叹号，不能仅凭字形作决定。"""
        if len({angle for _, angle, _ in candidates}) != 1:
            return None
        for glyph, angle, box in sorted(candidates, reverse=True)[:2]:
            reads = []
            for factor in (0, .1, .2):
                crop = _expand(page, box, factor).rotate(-angle, expand=True)
                (text, score), (other, reverse) = self._read(crop)
                text = "".join(unicodedata.normalize("NFKC", text).split())
                other = "".join(unicodedata.normalize("NFKC", other).split())
                if score < .90 or score-reverse < .16 or text == other:
                    continue
                letters = set(ch for ch in text if ch.isalpha())
                if not (len(letters) >= 2 or re.fullmatch(r"[一-鿿ぁ-ヿ][!?]+|[12][0-9]{3}年", text)):
                    continue
                if reads and reads[0][0] != text:
                    break
                reads.append((text, score))
                if len(reads) >= 2 and max(s for _, s in reads) >= .95:
                    with page.crop(box) as original:
                        skew = line_skew(original, sum(ch.isalpha() for ch in text))
                    return dict(kind="snippet", angle=angle, lines=1, chars=len(text), skew=skew,
                                score=round(min(s for _, s in reads), 4), glyph=round(glyph, 4))

    def _punctuation(self, page, boxes):
        """单字不能定向。叹号结构、两次正反识别和两组四向字形必须一致。"""
        candidates = set()
        for x, y, r, b in dict.fromkeys(boxes):
            short, long = sorted((r-x, b-y))
            if short < 20 or not 1.15*short <= long <= 4*short:
                continue
            ink = np.asarray(page.crop((x, y, r, b)).convert("L")) < 160
            rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
            if not len(rows):
                continue
            top, bottom = int(rows[0]), int(rows[-1])+1
            left, right = int(cols[0]), int(cols[-1])+1
            tight = ink[top:bottom, left:right]
            for turns in range(4):
                chars = _exclamation(np.rot90(tight, -turns))
                if chars:
                    candidates.add((turns*90, (x+left, y+top, x+right, y+bottom), chars))
        if len({angle for angle, _, _ in candidates}) != 1:
            return None
        for angle, box, chars in sorted(candidates)[:2]:
            crops = [_expand(page, box, f).rotate(-angle, expand=True) for f in (.12, .22)]
            if crops[0].size == crops[1].size:
                continue
            readings = []
            for crop in crops:
                (text, score), (back, other) = self._read(crop)
                text = "".join(unicodedata.normalize("NFKC", text).split())
                if (len(text) != chars+1 or not text[:-1].isalpha() or text[-1] != "!"
                        or score < .80 or score-other < .20
                        or "!" in unicodedata.normalize("NFKC", back)):
                    break
                readings.append((text, score))
            if len(readings) != 2 or readings[0][0] != readings[1][0]:
                continue
            votes = self._glyphs(crops)
            if all(v[:, 0].mean() >= .65 and (v.argmax(1) == 0).all() for v in votes):
                return dict(kind="punctuation", angle=angle, lines=1, chars=chars,
                            score=round(min(score for _, score in readings), 4),
                            glyph=round(float(np.mean([v[:, 0] for v in votes])), 4))

    def __call__(self, page, *, fallback_boxes=None):
        from .folio_check import upright_folio

        headings = []
        glyph_boxes = []
        boxes = self.locate(page, headings=headings, glyph_boxes=glyph_boxes)
        if fallback_boxes is not None:
            fallback_boxes.extend(dict.fromkeys(glyph_boxes + boxes))
        footer = upright_folio(self, page, boxes)
        if footer:
            # 正读成立的页码不再混入正文的正反向判断。
            boxes = [box for box in boxes if box != footer[0]]
        short = []
        lines = self.lines(page, boxes, short=short)
        body = consensus(lines)
        if not body and len(glyph_boxes) >= 3:
            from .long_text import long_columns
            body = long_columns(self, page, glyph_boxes)
            if body and any(line.angle != body["angle"] for line in lines):
                return dict(kind="conflict", angle=0)
        if body and body["angle"] == 0:
            return body
        if footer:
            if body or any(line.angle for line in lines):
                return dict(kind="conflict", angle=0)
            return footer[1]
        for box in boxes:
            angle = _footer_angle(box, page.size)
            if angle is not None:
                mark = self._folio(page, box, angle)
                if mark:
                    if body and body["angle"] != angle:
                        return dict(mark, kind="conflict", angle=0)
                    return body or mark
        if not body and len(boxes) <= 4:
            for box in boxes + headings[:2]:
                title = self._heading(page, box) or self._chapter_end(page, box)
                if title:
                    if any(line.angle != title["angle"] for line in lines):
                        return dict(kind="conflict", angle=0)
                    return title
        if short and not any(line.angle for line in lines):
            upright = self._upright_line(page, short)
            if upright:
                return upright
        if body:
            return body
        margins = []
        candidates = []
        extra = self._band_folio(page, margins) or self._compact_text(page, glyph_boxes, candidates=candidates)
        if len(margins) == 1:
            if extra and margins[0] != extra["angle"]:
                return dict(kind="conflict", angle=0)
            if not extra:
                extra = dict(kind="margin", angle=margins[0])
        if not extra and not margins:
            extra = self._punctuation(page, glyph_boxes + boxes) or self._snippet(page, candidates)
        if extra and any(line.angle != extra["angle"] for line in lines):
            # 仅标明分歧来源。页码、标题、整段倒字等其他冲突不参与竖排复读。
            upright = [line for line in lines if line.angle == 0]
            sideways = [line for line in lines if line.angle in (90, 270)]
            if (not margins and extra["angle"] == 0 and extra.get("kind") in ("glyphs", "snippet", "punctuation")
                    and len(sideways) == 1 and len(upright) == len(lines)-1
                    and len(upright) >= 2 and sum(line.length for line in upright) >= 8):
                return dict(kind="conflict", angle=0, mixed_columns=True)
            # 竖排正文被当成横置时，可能只读出侧向行。标明有多处正向字形可供逐列复核。
            if (not margins and extra["angle"] == 0 and extra.get("kind") == "glyphs"
                    and extra.get("lines", 0) >= 4 and not any(line.angle == 180 for line in lines)):
                return dict(kind="conflict", angle=0, upright_glyphs=True)
            return dict(kind="conflict", angle=0)
        return extra
