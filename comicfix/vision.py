"""本地四向推断。所有缩放都局限在本模块的临时模型输入中。"""

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import HOME
from .lettering import SLANTED

MODEL = HOME / "models" / "tinylens-tanh.onnx"
MODEL_SHA256 = "6a468816c78190feb32a73cde7ab23400e4f84bd2af83a32653b9929ab4da207"
DOC_MODEL = HOME / "models" / "paddle.onnx"
DOC_SHA256 = "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92"
MODEL_VERSION = "tinylens-base-c508847/tanh+pplcnet-7330ab7/epub+mangaocr-d658389/review-v10.6"


def _strong_visual_flip(whole, local, document):
    # 无文字的倒置页很少见。整图和内裁可能同时被同一倒立人物误导，
    # 还要求独立的文档模型明显偏向倒置，不能只在四个接近的分数里排第一。
    return (whole >= .85 and local >= .70 and document is not None
            and document[2] >= .60 and document[0] < .25)


def advice(detail):
    """返回是否值得优先看、可供采用的角度。整图最高分本身不是旋转建议。"""
    if detail.get("deferred_angle") in (90, 180, 270):
        return True, detail["deferred_angle"]
    guess = detail.get("guess") or 0
    evidence = detail.get("lettering") or {}
    doc = detail.get("document") or (0, 0, 0, 0)
    regular = detail.get("regular")
    if detail.get("swapped") and guess == 180 and evidence.get("angle") != 180:
        return True, 0
    if (not evidence and detail.get("swapped") and guess in (90, 270)
            and detail.get("layout_hint") == guess):
        return True, guess
    if evidence:
        if (detail.get("hint") == guess == evidence.get("visual_guess") == 90
                and evidence.get("kind") == "glyphs" and evidence.get("chars") == 0
                and evidence.get("angle") == 0):
            return True, guess
        if (regular and evidence.get("kind") == "conflict" and evidence.get("visual_guess") == 0
                and evidence.get("angle") in (90, 270) and max(doc[1:]) < .60):
            return False, 0
        if evidence.get("kind") in ("conflict", "margin"):
            return True, 0
        if evidence.get("kind") == "marks" and not (detail.get("swapped") or
                (regular and guess == 180) or evidence.get("visual_guess") == guess):
            return True, 0
        if evidence.get("angle") == guess and guess:
            return True, guess
        return True, 0
    if "hint" in detail:
        return True, guess if guess and guess == detail["hint"] and detail.get("score", 0) >= .70 else 0
    center = detail.get("center") or (0, 0, 0, 0)
    label = (-guess // 90) % 4
    check = detail.get("check") or center[label]
    score = detail.get("score") or 0
    # 竖幅文件也可能是被横放的彩色插页。整图、中心和局部首选相同才给建议。
    if (regular and guess in (90, 270) and score >= .90 and check >= .90
            and doc[label] == max(doc) and doc[label] >= .30 and doc[0] < .35):
        return True, guess
    if (guess and (guess != 180 or _strong_visual_flip(score, check, doc))
            and doc[label] == max(doc) and doc[label] >= .45
            and score >= .70 and check >= .60 and doc[0] < .35):
        return True, guess
    # 同卷尺寸正常时，单凭构图或人物姿势不提供侧转建议。
    if regular and max(doc[1:]) < .55:
        return bool(guess == 180 and (score >= .90 or (doc[2] >= .40 and score >= .60))), 0
    # 分歧仍能在同一列表中查看。不能用整图的最大分数冒充转向成功率。
    priority = (detail.get("swapped") or max(doc[1:]) >= .55 or
                (guess and (score >= .85 or
                            (doc[label] >= .40 and (score >= .60 or check >= .65)))))
    return bool(priority), 0


@dataclass(frozen=True)
class Decision:
    angle: int             # 实际操作，顺时针
    guess: int             # 模型建议的顺时针角度
    score: float
    review: bool = False
    check: float | None = None
    document: tuple[float, ...] | None = None
    center: tuple[float, ...] | None = None
    lettering: dict | None = None
    swapped: bool = False
    regular: bool = False
    layout_hint: int = 0
    blank: bool = False


BLANK_PAGE = Decision(0, 0, 0., blank=True)


def is_blank_page(page: Image.Image) -> bool:
    """按原图判断，避免缩略图抹掉小字。仅扫描尺寸的灰度 JPEG 容许少量噪声。"""
    if page.mode == "1":
        low, high = page.getextrema()
        return high == 0 or low > 0
    if page.mode == "L":
        return page.getextrema() in ((0, 0), (255, 255))
    if page.mode != "RGB":
        return False
    jpeg = min(page.size) >= 320 and (page.format == "JPEG" or "jfif" in page.info)
    colors = page.getcolors(64 if jpeg else 1)
    if not colors:
        return False
    count, color = max(colors)
    if color not in ((0, 0, 0), (255, 255, 255)):
        return False
    if len(colors) == 1:
        return True
    area = page.width * page.height
    if count < .95*area or any(r != g or g != b for _, (r, g, b) in colors):
        return False
    # JPEG 块边界可能只差一两个灰阶。更明显的差异必须稀少，且不能有实色笔画。
    paper = color[0]
    differences = [(n, abs(rgb[0]-paper)) for n, rgb in colors]
    if sum(n for n, d in differences if d > 2) > min(256, area//6000):
        return False
    contrast = max(d for _, d in differences)
    if contrast <= 6:
        return True
    if contrast > 220:
        return False
    # 允许裁切边两像素内的残线和页边零星灰点。正文区有墨迹或页边有小字都继续检查。
    with page.getchannel(0) as channel:
        pixels = np.asarray(channel)
        ink = pixels < 231 if paper else pixels > 24
        dx, dy = page.width//20, page.height//20
        return np.count_nonzero(ink[2:-2, 2:-2]) <= 8 and not ink[dy:-dy, dx:-dx].any()


def _weak_visual_flip(result):
    return (result.angle == 180 and not result.lettering
            and (result.guess != 180 or not _strong_visual_flip(
                result.score, result.check or 0, result.document)))


def verify_direction(result, read, swapped=False, regular=False):
    """从多个视野取证。read(a) 在顺时针旋转 a 度的内存副本上读字。"""
    if not (result.review or result.angle or swapped):
        return result
    if swapped:
        result = replace(result, swapped=True)
    text = read(0)
    if text and text.get("kind") not in ("glyphs", "margin"):
        return reconcile(result, text)
    doc = result.document or (0, 0, 0, 0)
    if swapped:
        # 两个横置方向均读一次，避免仅用书的比例猜测左转还是右转。
        angles = [90, 270]
    else:
        angles = []
        best = max(range(4), key=doc.__getitem__)
        for a in (result.angle, result.guess, (-best*90)%360 if doc[best]>=.36 else 0,
                  180 if regular or doc[2] > doc[0] else 0):
            if a and a not in angles:
                angles.append(a)
    votes = {text["angle"]: text} if text else {}
    if text and text["angle"] == 0 and not result.angle and not swapped:
        return reconcile(result, text)
    for a in angles:
        candidate = read(a)
        if not candidate:
            continue
        if candidate.get("kind") == "conflict":
            return reconcile(result, candidate)
        angle = (candidate["angle"] + a) % 360
        if (angle not in votes or votes[angle].get("kind") == "margin"
                or (votes[angle].get("kind") == "glyphs" and candidate.get("kind") != "margin")):
            votes[angle] = dict(candidate, angle=angle, read_at=a)
    if len(votes) > 1:
        return reconcile(result, dict(kind="conflict", angle=0))
    if votes:
        return reconcile(result, next(iter(votes.values())))
    if swapped and not result.angle:
        # 宽高仅用于发现原本会漏掉的页面。必须有两套独立模型支持才写回。
        label = 1 if doc[1] > doc[3] else 3
        angle = (-90*label) % 360
        if (result.guess == angle and result.score >= .70 and doc[label] >= .46
                and doc[label] - max(doc[0], doc[2], doc[4-label]) >= .20):
            return replace(result, angle=angle, review=False)
        return replace(result, review=True)
    return result


def verify_axis(result, whole, tiles, document):
    """对同卷尺寸稳定的单页或跨页，分别比较整图、三个方窗和文档模型的上下判断。"""
    if not result.review or (result.lettering or {}).get("kind") == "conflict":
        return result
    # 输入已转到书中常见的宽高。只比较这一轴上的两个方向。
    label = 0 if document[0] > document[2] else 2
    if (result.lettering or {}).get("kind") in ("margin", "marks"):
        label = ((90 if result.swapped else 0) - result.guess) // 90 % 4
        if label not in (0, 2):
            return result
    opposite = 2 - label
    angle = ((90 if result.swapped else 0) - label*90) % 360
    local = np.mean(tiles, axis=0)
    def margin(scores):
        return (scores[label]-scores[opposite]) / max(1e-6, scores[label]+scores[opposite])
    doc, full, part = map(margin, (document, whole, local))
    supported = ((doc >= .20 and full >= .35 and part >= .60
                  and local[label] >= .50 and whole[label] >= .20) or
                 (doc >= .20 and full >= .70 and part >= .25
                  and local[label] >= .25 and whole[label] >= .25) or
                 (doc >= .04 and full >= .75 and part >= .90
                  and local[label] >= .65 and whole[label] >= .30) or
                 (result.swapped and doc >= .10 and full >= .60 and part >= .60
                  and whole[label] >= .13 and local[label] >= .30))
    if result.lettering:
        # 短句或两个不同字框有明确方向时，可用整图、分块结果作第二项支持。
        ev = result.lettering
        if (ev.get("kind") == "marks" and ev["angle"] == angle and angle
                and (supported or (doc >= -.15 and full >= .65 and part >= .65
                                   and whole[label] >= .30 and local[label] >= .50))):
            return replace(result, angle=angle, guess=angle, review=False)
        if (ev.get("kind") == "margin" and ev.get("angle") == angle and angle
                and doc >= -.05 and full >= .60 and part >= .65 and local[label] >= .5):
            return replace(result, angle=angle, guess=angle, review=False)
        if (ev.get("angle") == angle and angle and ev.get("kind") in
                ("short", "glyphs", "folio", "heading", "punctuation", "ending", "snippet")
                and (ev.get("score", 0) >= .93 or ev.get("glyph", 0) >= .78)
                and doc >= .08 and part >= .50 and (full >= .45 or doc >= .25)):
            return replace(result, angle=angle, guess=angle, review=False)
        return result
    if not angle and (supported or (doc >= .08 and full >= .4 and part >= .4)
                      or (doc >= .04 and full >= .65 and part >= .70 and local[label] >= .45)
                      or (doc >= .15 and full >= .15 and part >= .80 and local[label] >= .65)):
        return replace(result, guess=0, review=False)
    if angle and supported and (angle != 180 or _strong_visual_flip(whole[2], local[2], document)):
        return replace(result, angle=angle, guess=angle, review=False)
    return result


def mixed_layout(visual, checked, regular, swapped):
    """封面书名、作者行或个别气泡可能故意横置，避免跟着排字转动整幅图。"""
    text = checked.lettering or {}
    if not text or text.get("kind") == "conflict" or visual.guess == text["angle"]:
        return checked
    if (text.get("kind") == "snippet" and
            ((regular and text["angle"] in (90, 270)) or (swapped and text["angle"] in (0, 180)))):
        # 短对白若同时与整图和同卷版式不一致，丢弃该局部票，再比较整图和方窗。
        return replace(visual, angle=0, review=True, swapped=swapped)
    # 正常页幅内，字列平直、字形及复读一致的两字对白能排除构图造成的误转。
    if (text.get("kind") == "short" and text.get("chars", 0) == 2 and visual.score >= .90
            and (visual.guess == 0 or (visual.angle and (visual.check or 0) >= .90))):
        if regular and not swapped and text["angle"] == 0 and text.get("skew") is not None:
            if text.get("verified"):
                return checked
            # 略歪或逐字复读不一致时，保留人工核对，不把构图直接当作转向指令。
            return replace(checked, angle=0, guess=0, review=True, lettering=dict(text, kind="conflict"))
        return replace(visual, swapped=swapped, lettering=dict(text, kind="incidental"))
    # 可信单页尺寸和整图支持同一轴，但排字与它垂直。若中心也未能排除分歧，留待核对。
    visual_sideways = visual.guess in (90, 270)
    if ((regular and not visual_sideways or swapped and visual_sideways)
            and visual_sideways != (text["angle"] in (90, 270))
            and visual.score >= .60
            and (not visual.center or visual.center[(-visual.guess//90)%4] >= .65)):
        return replace(checked, angle=0, guess=0, review=True, lettering=dict(text, kind="conflict"))
    return checked


def reconcile(result: Decision, evidence: dict | None) -> Decision:
    """OCR 与字形共同表决，保留原图优先，主动旋转需要额外证据。"""
    if not evidence:
        return result
    evidence = dict(evidence, visual_guess=result.guess)
    angle = evidence["angle"]
    if evidence.get("kind") == "conflict":
        return replace(result, angle=0, guess=0, review=True, lettering=evidence)
    # 斜排文字可辅助已有判断，不能单独推翻整图方向。冲突时不指定旋转角度。
    if (evidence.get("skew") or 0) >= SLANTED and angle != (result.angle or result.guess):
        if not result.review and not result.angle:
            return result
        return replace(result, angle=0, guess=0, review=True, lettering=dict(evidence, kind="conflict"))
    if angle == 0 or result.angle == angle:
        return replace(result, angle=angle, guess=angle, review=False, lettering=evidence)
    label = (-angle // 90) % 4
    doc = result.document or (0, 0, 0, 0)
    kind = evidence.get("kind")
    if kind in ("margin", "marks"):
        # 页边结构或孤立叹号只能和其它方向证据一起使用。
        return replace(result, angle=0, guess=angle, review=True, lettering=evidence)
    if kind in ("folio", "short", "heading", "glyphs", "punctuation", "ending", "snippet",
                "vertical", "bubble", "folio_check"):
        # 单个页码、短句或章标题都不能单独触发旋转。
        aligned = result.guess == angle and result.score >= .55
        local = doc[label] >= .45 and doc[label] == max(doc)
        same_axis = result.swapped and angle in (90,270)
        if kind == "glyphs":
            reliable = evidence.get("glyph", 0) >= .78
        elif kind in ("vertical", "bubble"):
            reliable = (evidence["score"] >= .82 and
                        (aligned or local or (same_axis and
                         (evidence["glyph"] >= .65 or evidence["lines"] >= 2))))
        elif kind in ("punctuation", "ending"):
            # 这两种文字已同时核对排字结构、两份正反读数和字形。
            reliable = True
        elif kind == "snippet":
            reliable = (evidence.get("score", 0) >= .93 or
                        (aligned and result.score >= .70 and evidence.get("chars", 0) >= 3
                         and evidence.get("score", 0) >= .90 and evidence.get("glyph", 0) >= .70))
        else:
            reliable = evidence.get("score", 0) >= .93
        corroborated = (local and aligned or same_axis or
                        (kind == "folio" and local and doc[label] >= .55 and doc[0] < .25) or
                        (angle == 180 and (doc[2] - doc[0] >= .12 or aligned)))
        auto = (not result.angle and reliable and corroborated and
                not (doc[0] >= .50 or (result.guess != angle and result.score >= .85)))
        return replace(result, angle=angle if auto else 0, guess=angle, review=not auto, lettering=evidence)
    # 整图判成横置却分不清左右时，要求局部方向与长文字行一起指向同一侧。
    same_axis = (angle in (90, 270) and result.guess in (90, 270) and
                 result.document is not None and result.document[label] == max(result.document)
                 and result.document[label] >= .35 and evidence["chars"] >= 10
                 and evidence["glyph"] >= .87 and evidence["score"] >= .96)
    visual_support = (result.guess == angle or
                      same_axis or
                      (result.center is not None and result.center[label] >= .60) or
                      (result.document is not None and result.document[label] >= .50))
    strong = (evidence["score"] >= .93 and evidence["glyph"] >= .80 and
              (visual_support or evidence["lines"] >= 3))
    # 两种方向都很有把握时不直接覆盖。保留 OCR 候选，供界面核对。
    conflict = result.angle != 0 or (result.guess != angle and result.score >= .85)
    if (not result.angle and result.swapped and angle in (90, 270) and doc[label] >= .50
            and evidence["lines"] >= 2 and evidence["chars"] >= 10):
        conflict = False
    auto = strong and not conflict
    return replace(result, angle=angle if auto else 0, guess=angle, review=not auto, lettering=evidence)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(page: Image.Image, inset: bool = False) -> np.ndarray:
    if inset:
        # 换一个视野复核，避免页边广告、书脊等局部内容单独决定方向。
        dx, dy = page.width // 12, page.height // 12
        page = page.crop((dx, dy, page.width - dx, page.height - dy))
    scale = 224 / max(page.size)
    shape = tuple(max(1, round(s * scale)) for s in page.size)
    small = page.resize(shape, Image.Resampling.BICUBIC, reducing_gap=3.0)
    canvas = Image.new("RGB", (224, 224), (128, 128, 128))
    canvas.paste(small, ((224 - shape[0]) // 2, (224 - shape[1]) // 2))
    data = np.asarray(canvas, dtype=np.float32) / 255
    return np.ascontiguousarray(np.stack([np.rot90(data, -i) for i in range(4)]).transpose(0, 3, 1, 2))


def align(probs: np.ndarray) -> np.ndarray:
    if (probs.shape != (4, 4) or not np.isfinite(probs).all() or
            (probs < 0).any() or not np.allclose(probs.sum(1), 1, atol=0.001)):
        raise ValueError("模型输出异常，停止处理本文件")
    # 第 i 张人为顺时针转了 i 个直角，抵消这一步再表决。
    return np.stack([np.roll(row, -i) for i, row in enumerate(probs)])


class Detector:
    reader = None
    faces = None

    def __init__(self, device: str = "auto"):
        import onnxruntime as ort
        from .lettering import TextReader
        from . import figures
        for path, expected in [(MODEL, MODEL_SHA256), (DOC_MODEL, DOC_SHA256),
                               (figures.MODEL, figures.SHA256)]:
            if not path.is_file() or digest(path) != expected:
                raise RuntimeError(f"本地模型 {path.name} 缺失或校验失败，请运行 setup_local.py")
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 5
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.add_free_dimension_override_by_name("batch", 4)
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        self.session = ort.InferenceSession(str(MODEL), options, providers=providers)
        self.device = self.session.get_providers()[0]
        if device == "gpu" and self.device != "DmlExecutionProvider":
            raise RuntimeError("指定的 GPU 不可用")
        self.session.disable_fallback()
        doc_options = ort.SessionOptions()
        doc_options.intra_op_num_threads = 3
        doc_options.log_severity_level = 3
        doc_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.doc = ort.InferenceSession(str(DOC_MODEL), doc_options, providers=["CPUExecutionProvider"])
        self.faces = ort.InferenceSession(str(figures.MODEL), doc_options, providers=["CPUExecutionProvider"])
        self.reader = TextReader(self.doc)

    def document_scores(self, page):
        # 九个交叠方窗覆盖标题、气泡和边缘竖排文字，另加完整页面的中央区域。
        w, h = page.size
        side = min(w, h) // 2
        tiles = []
        for x in (0, (w - side) // 2, w - side):
            for y in (0, (h - side) // 2, h - side):
                tiles.append(page.resize((224, 224), Image.Resampling.BILINEAR,
                                         box=(x, y, x + side, y + side)))
        tiles.append(ImageOps.fit(page, (224, 224), method=Image.Resampling.BILINEAR))
        data = (np.stack(tiles).astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        batch = np.ascontiguousarray(data.transpose(0, 3, 1, 2), dtype=np.float32)
        scores = self.doc.run(None, {self.doc.get_inputs()[0].name: batch})[0]
        if scores.shape != (10, 4) or not np.isfinite(scores).all():
            raise ValueError("局部方向模型输出异常")
        return scores

    def predict(self, page: Image.Image, inset: bool = False) -> np.ndarray:
        scores = self.session.run(None, {"pixel_values": inputs(page, inset)})[0]
        return align(scores)

    def __call__(self, page: Image.Image) -> Decision:
        result = self.visual(page)
        if result.blank:
            return result
        if self.reader is None or min(page.size) < 96:
            if _weak_visual_flip(result):
                return replace(result, angle=0, review=True)
            return result
        swapped = bool(page.info.get("_comic_swapped"))
        if swapped and result.document is None:
            doc = tuple(map(float, self.document_scores(page).mean(0)))
            result = replace(result, document=doc)
        from .vertical import original_boxes
        fallback_boxes, alternate = [], []
        def read(angle):
            if not angle:
                from .dark_text import dark_text
                evidence = self.reader(page, fallback_boxes=fallback_boxes) or dark_text(self.reader, page)
                # 只在原图上补充正向证据。不能把旋转视野的结果拿来直接建议转动整页。
                if not swapped and not result.angle and fallback_boxes and not advice(vars(result))[1]:
                    doc = result.document or (0,)*4
                    # 先在原图逐字核验多列竖排对白，避免试转后的单个侧向票盖过正文。
                    mixed = (evidence or {}).get("mixed_columns")
                    if ((not result.guess or result.score < .70) and max(doc[1:]) < .55
                            and ((mixed and regular) or
                                 (doc[0] >= .45 and doc[0] == max(doc) and len(fallback_boxes) >= 3
                                  and (not evidence or mixed or evidence.get("upright_glyphs"))))):
                        from .vertical import upright_columns
                        verified = upright_columns(self.reader, page, fallback_boxes)
                        if verified:
                            return verified
                    if not evidence:
                        from .lettering import upright_volume
                        if upright_volume(self.reader, page, fallback_boxes):
                            return dict(kind="volume", angle=0)
                return evidence
            with page.rotate(-angle, expand=True) as view:
                # 试转后的页脚和正文不能沿用原页版式作为正向证据。
                view.info.pop("_comic_regular", None)
                view.info["_comic_trial"] = True
                boxes = []
                evidence = self.reader(view, fallback_boxes=boxes)
                alternate.extend(original_boxes(boxes, angle, page.size))
                return evidence
        regular = bool(page.info.get("_comic_regular"))
        from .headings import chapter_direction
        if regular and not (result.angle or result.review or swapped) and result.score >= .80:
            # 倒立人物可能让整图模型把倒置页判成正立。局部明显反对才检查章号，
            # 这种冲突只给复核建议，不能推翻高分整图自动写回。
            doc = result.document or tuple(map(float, self.document_scores(page).mean(0)))
            # 局部偏向同一侧、整图却认为正立时，先要求中心视野也支持正立。
            side_conflict = (doc[0] < .20 and max(doc[1::2]) >= .33
                             and abs(doc[1]-doc[3]) >= .10
                             and self.predict(page, inset=True).mean(0)[0] < .80)
            if side_conflict or (doc[2] >= .35 and doc[2] - doc[0] >= .075):
                evidence = read(0)
                if not evidence:
                    evidence = chapter_direction(self.reader, page, fallback_boxes)
                if evidence and evidence.get("kind") == "heading" and evidence["angle"] == 180:
                    retry = reconcile(replace(result, regular=True, document=doc), evidence)
                    return replace(retry, angle=0, review=True)
                if side_conflict and (not evidence or evidence.get("angle") or
                                      evidence.get("kind") in ("margin", "conflict")):
                    return replace(result, regular=True, review=True, document=doc)
            return result
        if regular and not (result.angle or result.review or swapped) and result.score < .80:
            # 整图刚过正向阈值时，检查容易被倒立人物遮蔽的明确反证。
            evidence = read(0)
            if not evidence and fallback_boxes:
                # 整图略偏正立时，可靠竖排文字或完整章号可以给出倒置复核建议。
                retry = self.recheck_text(page, fallback_boxes, replace(result, regular=True))
                if retry.lettering and not retry.review and not retry.angle:
                    return retry
                if retry.guess == 180 and (retry.lettering or {}).get("kind") in ("vertical", "bubble"):
                    return replace(retry, angle=0, review=True)
                if not retry.lettering:
                    evidence = chapter_direction(self.reader, page, fallback_boxes)
                    if evidence and evidence["angle"] == 180:
                        return replace(reconcile(result, evidence), angle=0, review=True)
            if (not evidence and result.score < .50 and result.document
                    and result.document[0] < .50):
                # 中心构图单独支持正向，但整图和全页局部都未过半。保留人工入口。
                return replace(result, regular=True, review=True)
            if not evidence or evidence.get("kind") not in ("punctuation", "heading", "ending", "folio", "snippet"):
                return result
            checked = reconcile(result, evidence)
        else:
            checked = verify_direction(result, read, swapped, regular)
        if (checked.review or checked.angle) and not checked.lettering and (fallback_boxes or alternate):
            heading = chapter_direction(self.reader, page, fallback_boxes + alternate)
            if heading:
                checked = reconcile(checked, heading)
        if checked.review and not checked.lettering:
            from .marks import exclamation_marks
            checked = reconcile(checked, exclamation_marks(page))
        checked = mixed_layout(result, checked, regular, swapped)
        # 宽高与同卷互换时，翻转 180° 无法恢复画幅。整页和中心可能都被
        # 躺卧人物误导，缺少倒置文字佐证时不自动翻转，也不给出翻转建议。
        if swapped and checked.angle == 180 and (checked.lettering or {}).get("angle") != 180:
            return replace(checked, angle=0, guess=0, review=True, swapped=True)
        if regular:
            checked = replace(checked, regular=True)
        if _weak_visual_flip(checked):
            checked = replace(checked, angle=0, review=True)
        elif (regular and checked.angle in (90, 270) and not checked.lettering and
                max((checked.document or (0,)*4)[1::2]) < .55):
            # 同卷正常竖幅若只有人物构图支持侧转，先留在核对列表中。
            checked = replace(checked, angle=0, review=True)
        elif (checked.review and (regular or swapped)
                and (checked.lettering or {}).get("kind") != "conflict"):
            with page.rotate(-90 if swapped else 0, expand=True) as portrait:
                checked = self.check_axis(portrait, checked)
        if checked.review and not checked.lettering and (fallback_boxes or alternate):
            retry = self.recheck_text(page, fallback_boxes, checked)
            if retry.lettering:
                return retry
            # 旋转后重新定位的框常能补回漏掉的行首和句末标点。遇到无其他
            # 视野的细长文字框，仅补跑一次倒置定位，避免再做整页方向推理。
            if not alternate and any(max(r-x, b-y) >= 2*min(r-x, b-y)
                                     for x, y, r, b in fallback_boxes):
                with page.rotate(180) as view:
                    boxes = []
                    boxes.extend(self.reader.locate(view, glyph_boxes=boxes))
                    alternate.extend(original_boxes(boxes, 180, page.size))
            extra = list(dict.fromkeys(b for b in alternate if b not in fallback_boxes))
            if extra:
                from .vertical import vertical_direction
                evidence = vertical_direction(self.reader, page, extra)
                if evidence:
                    angle = evidence["angle"]
                    if evidence["kind"] == "conflict":
                        return reconcile(checked, evidence)
                    if (not swapped or angle in (90, 270)) and (not regular or angle in (0, 180)):
                        retry = reconcile(checked, evidence)
                        return replace(retry, angle=0, review=True) if angle else retry
        if (checked.review and regular and not swapped and not checked.lettering
                and not advice(vars(checked))[0]):
            from .lettering import upright_print
            if ((checked.guess == 0 or checked.score < .60) and checked.document
                    and checked.document[0] == max(checked.document)):
                from .vertical import upright_dotted_column
                dotted = upright_dotted_column(self.reader, page, fallback_boxes)
                if dotted:
                    return reconcile(checked, dotted)
            support = upright_print(self.reader, page, fallback_boxes, checked)
            if support:
                return replace(checked, guess=0, review=False, lettering=dict(kind=support, angle=0))
            if self.faces is None:
                return checked
            # 只辅助判断弱证据页。不能用人物姿势否决文字或已有的旋转建议。
            from .figures import upright_faces, upright_regions
            if (upright_faces(page, self.faces, self.predict)
                    or ((checked.guess == 0 or checked.score < .70) and upright_regions(page, self.predict))):
                return replace(checked, guess=0, review=False)
        if (checked.review and swapped and not checked.lettering and self.faces is not None
                and not advice(vars(checked))[1] and checked.score < .85):
            # 已有同卷尺寸互换的证据时再比较左右两个方向，结果只供预览。
            from .figures import sideways_hint
            angle = sideways_hint(page, self.faces, self.predict)
            if angle:
                return replace(checked, guess=angle, layout_hint=angle)
        return checked

    def recheck_text(self, page, boxes, result):
        """只复查尚无结论的页面。保留各条文字的方向，排字相互冲突时不提交旋转。"""
        from .bubble import bubble_direction
        from .folio_check import fallback_folio
        from .vertical import vertical_direction
        findings = [e for fn in (fallback_folio, bubble_direction)
                    if (e := fn(self.reader, page, boxes))]
        allow_reflow = not result.swapped and not result.angle and not advice(vars(result))[0]
        column = vertical_direction(self.reader, page, boxes, allow_upright_reflow=allow_reflow)
        if column:
            findings.append(column)
        if not findings:
            return result
        if any(e["kind"] == "conflict" or e["angle"] != findings[0]["angle"] for e in findings):
            return reconcile(result, dict(kind="conflict", angle=0))
        evidence = findings[0]
        sideways = evidence["angle"] in (90, 270)
        if (result.swapped and not sideways) or (result.regular and sideways):
            return result
        return reconcile(result, evidence)

    def check_axis(self, portrait, result):
        docs = []
        for k in range(4):
            with portrait.rotate(-90*k, expand=True) as view:
                docs.append(np.roll(self.document_scores(view).mean(0), -k))
        document = np.mean(docs, axis=0)
        if (abs(document[0]-document[2]) < .04*(document[0]+document[2])
                and (result.lettering or {}).get("kind") not in ("margin", "marks")):
            return result
        side = min(portrait.size)
        tiles = []
        for offset in (0, .5, 1):
            x = round((portrait.width-side)*offset)
            y = round((portrait.height-side)*offset)
            with portrait.crop((x, y, x+side, y+side)) as region:
                tiles.append(self.predict(region).mean(0))
        return verify_axis(result, self.predict(portrait).mean(0), tiles, document)

    def visual(self, page: Image.Image) -> Decision:
        if is_blank_page(page):
            return BLANK_PAGE
        votes = self.predict(page)
        label = int(votes.mean(axis=0).argmax())
        guess = (-90 * label) % 360
        score = float(votes[:, label].mean())
        agree = int((votes.argmax(axis=1) == label).sum())
        if guess == 0 and score >= .70 and agree >= 3:
            return Decision(0, 0, score)
        if min(page.size) < 96:
            return Decision(0, guess, score, True)
        parts = self.document_scores(page)
        doc = parts.mean(axis=0)
        document = tuple(round(float(v), 4) for v in doc)
        straight = int((parts[:, 0] >= 0.82).sum())
        upright = doc[0] >= 0.40 or straight >= 2
        # 两模型都判为横置时，文字太少会使局部模型混淆左右。
        # 只有局部证据充分时才因这种 180° 分歧转入复核。
        other = int(doc.argmax())
        if guess == 0 or agree < 3 or score < .50 or other != label and doc[other] >= .60:
            # 全图投票不稳定时另看中心。局部文字要有至少四个窗口的支持，
            # 且中心视野同意，才能改写全图的首选方向。
            inset = self.predict(page, inset=True)
            center = inset.mean(axis=0)
            strong = int((parts[:, other] >= .70).sum())
            choice = (-90 * other) % 360
            if (choice and not upright and doc[other] >= .60 and strong >= 4
                    and center[other] >= .60 and int((inset.argmax(axis=1) == other).sum()) >= 3
                    and (score < .70 or other == label)):
                return Decision(choice, guess, score, False, float(center[other]), document,
                                tuple(map(float, center)))
            clear = guess == 0 and center[0] >= .60 and other == 0 and doc[0] >= .40
            return Decision(0, guess, score, not clear, float(center[label]), document,
                            tuple(map(float, center)))
        conflict = other != label and doc.max() >= (0.75 if abs(other - label) == 2 else 0.50)
        backed = int(doc.argmax()) == label and doc[label] >= 0.30
        # 插画构图不明确时，允许多个局部的强一致证据补足全图置信度。
        # 不能单独依靠文档模型，也不能忽略正立文字的反证。
        strong = int((parts[:, label] >= 0.70).sum())
        text_supported = (other == label and straight == 0 and
                          ((strong >= 4 and doc[label] >= 0.55) or
                           (strong >= 3 and doc[label] >= 0.45 and score >= 0.68)))
        visual = (agree == 4 and score >= 0.86 and float(votes[:, label].min()) >= 0.72
                  and (score >= 0.90 or backed))
        check = None
        ok = False
        if (visual or text_supported) and not upright and not conflict:
            confirm = self.predict(page, inset=True)
            check = float(confirm[:, label].mean())
            stable = check >= 0.70 and int((confirm.argmax(axis=1) == label).sum()) >= 3
            # 局部强支持时也要排除中央区域明确反向的情形。
            center = confirm.mean(axis=0)
            opposed = int(center.argmax()) != label and center.max() >= 0.65
            ok = (visual and stable) or (text_supported and not opposed and
                                         (doc[label] >= .55 or check >= .60))
        return Decision(guess if ok else 0, guess, score, not ok, check, document)
