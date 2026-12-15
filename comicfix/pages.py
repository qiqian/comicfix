"""只在内存里逐项解压。成员名从不作为磁盘路径使用。"""

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
import struct
import zipfile
from PIL import Image

from .epub import check_epub, rotation_hints
from .rotation import prepare_image, rotate_image
from .vision import BLANK_PAGE, MODEL_VERSION, is_blank_page

PACKAGES = {".cbz", ".zip", ".epub"}
PICTURES = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".webp", ".gif", ".bmp"}
UNSUPPORTED = {".avif", ".tif", ".tiff", ".jxl", ".heic", ".heif", ".jp2", ".jpx", ".apng"}
SUPPORTED = PACKAGES | PICTURES
MAX_ITEM = 256 * 1024**2


@dataclass
class Report:
    pages: int = 0
    turned: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)
    model: str = MODEL_VERSION
    manual: dict | None = None
    rechecked: list[str] | None = None

    @property
    def changes(self):
        return {name: entry["angle"] for name, entry in self.turned.items()}


def _members(z, epub):
    items = z.infolist()
    if not items or len(items) > 100_000 or sum(i.file_size for i in items) > 16 * 1024**3:
        raise ValueError("压缩包为空或超出安全限制")
    if any(i.flag_bits & 0x41 for i in items):
        raise ValueError("压缩包含加密条目")
    if any(i.file_size > MAX_ITEM for i in items):
        raise ValueError("压缩包含超过 256 MiB 的条目")
    if len({i.filename for i in items}) != len(items):
        raise ValueError("压缩包中有重名条目")
    if any("\0" in i.orig_filename for i in items):
        raise ValueError("压缩包成员名含空字符")
    if epub:
        check_epub(z)
        if "mimetype" not in z.namelist() or z.read("mimetype").strip() != b"application/epub+zip":
            raise ValueError("EPUB 类型标记缺失或异常")
    return items


def typical_size(z, items):
    """只读少量图片头。同卷单页尺寸一致时，识别宽高互换的异常页。"""
    images = [i for i in items if Path(i.filename).suffix.lower() in PICTURES and not i.is_dir()]
    if len(images) < 10:
        return None
    sizes = []
    n = min(21, len(images))
    for j in range(n):
        try:
            with z.open(images[j*(len(images)-1)//(n-1)]) as fp:
                header = fp.read(32768)
            with Image.open(BytesIO(header)) as im:
                if min(im.size) >= 320 and im.getexif().get(274, 1) == 1:
                    sizes.append(im.size)
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            continue
    if len(sizes) < .75*n:
        return None
    w, h = (median(axis) for axis in zip(*sizes))
    if not .46 < w/h < .86:
        return None
    if sum(abs(x/w-1)<.10 and abs(y/h-1)<.07 for x,y in sizes) >= .70*n:
        return w, h
    return None


def swapped_size(size, typical):
    if not typical:
        return False
    x, y = size
    w, h = typical
    return abs(x/h-1) < .07 and (
        (x > y and abs(y/w-1) < .10 and y < h*.9) or
        (x < .90*y and abs(y/(2*w)-1) < .10))


def regular_size(size, typical):
    if not typical:
        return False
    x, y = size
    w, h = typical
    return abs(y/h-1) < .07 and (abs(x/w-1) < .10 or
                                 (y < .90*x and abs(x/(2*w)-1) < .10))


def _is_picture(name: str, data: bytes) -> bool:
    path = Path(name)
    if path.name.startswith("._") or "__MACOSX" in path.parts:
        return False
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return False
    if suffix in UNSUPPORTED:
        raise ValueError(f"尚不支持此图片格式，保留整本书，条目为 {name}")
    return (suffix in PICTURES or data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n",
            b"GIF87a", b"GIF89a", b"BM")) or data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def _combine_hints(report, candidates, earlier=0):
    """只把同一卷内可信且相互印证的方向标记用作额外证据。"""
    # 书内的 rotate:1 往往指向被横过来的双页图。已经转正的图也可能保有旧标记。
    votes = [d for d, (w, h) in candidates.values() if h > w and d.score >= .75
             and (not d.lettering or d.angle == 90)]
    supporting = earlier + sum(d.angle == 90 for d in votes)
    consistent = supporting >= 2 and earlier + sum(d.guess == 90 for d in votes) >= .8 * (earlier + len(votes))
    for name, (d, (width, height)) in candidates.items():
        if d.lettering:
            evidence = d.lettering
            # 只有零散字形、没有读出文字时，原向票不能独自否决书内标记和两次视觉判断。
            # 保留字形分歧供复核，即便同卷方向一致也不自动写回。
            if (height > width >= 96 and evidence.get("kind") == "glyphs"
                    and evidence.get("chars") == 0 and evidence.get("angle") == 0
                    and evidence.get("visual_guess") == 90 and d.score >= .90 and (d.check or 0) >= .85
                    and (not d.document or max(d.document[:3]) < .60)):
                report.review[name] = dict(asdict(d), angle=0, guess=90, review=True, hint=90)
                continue
            # 整图、多处字形或二次复读的对白、同卷方向及本页标记须一致。
            matching_text = (
                (evidence.get("kind") == "glyphs" and evidence.get("lines", 0) >= 2
                 and evidence.get("glyph", 0) >= .78) or
                (evidence.get("kind") == "snippet" and evidence.get("score", 0) >= .90
                 and evidence.get("glyph", 0) >= .68 and d.score >= .85))
            if (d.review and consistent and height > width >= 96 and d.score >= .80
                    and matching_text
                    and evidence.get("visual_guess") == evidence.get("angle") == d.guess == 90
                    and (not d.document or max(d.document[:3]) < .60)):
                report.review.pop(name, None)
                report.turned[name] = dict(asdict(d), angle=90, review=False, hint=90,
                                           supporting_pages=supporting)
            elif d.angle not in (0, 90):
                report.turned.pop(name, None)
                report.review[name] = dict(asdict(d), angle=0, review=True, hint=90)
            continue
        if d.angle == 90 or (d.guess == 0 and d.score >= .80 and not d.review and height <= width):
            continue
        # 遇到冲突绝不能把本来已正立的版权页、横版图强行转过来。
        portrait = height > width and width >= 96
        opposed = d.document and max(d.document[:3]) >= .60
        agree = d.guess == 90 and d.score >= .50
        uncertain = (d.guess == 0 and d.score < .60 and d.center
                     and d.center[3] == max(d.center) and d.center[3] >= .45)
        if portrait and not opposed and ((agree and (consistent or d.score >= .80)) or
                                         (uncertain and consistent and d.review)):
            report.review.pop(name, None)
            report.turned[name] = dict(asdict(d), angle=90, review=False, hint=90,
                                       supporting_pages=supporting)
        else:
            report.turned.pop(name, None)
            report.review[name] = dict(asdict(d), angle=0, review=True, hint=90)


def analyze(source: Path, detector, *, progress=None, checkpoint=None, previous=None, remember=None,
            only=None, earlier=(), capture=None) -> Report:
    report = Report(rechecked=sorted(only) if only is not None else None)
    previous = previous or {}
    hints, candidates = {}, {}
    typical = None
    total = len(only) if only is not None else 0

    def classify(name, image):
        if checkpoint:
            checkpoint()
        cached = name in previous
        if cached:
            result = previous[name]
        elif is_blank_page(image):
            # 在延迟加载模型之前跳过。仍计页、保存断点，保留原始阅读顺序。
            result = BLANK_PAGE
        else:
            try:
                result = detector(image)
            except Exception as exc:
                raise ValueError(f"{name} 核验失败，{exc}") from exc
        if result.angle not in (0, 90, 180, 270) or (result.angle and result.review):
            raise ValueError("校正角度无效")
        if capture is not None and (image is not None or result.blank):
            # None 占住该页的位置，不能隔着空白页拼接，也不用再解码一次。
            capture(name, None if result.blank else image)
        if remember is not None and not cached:
            remember(name, result)
        report.pages += 1
        if not result.blank and hints.get(name) == 90:
            candidates[name] = result, image.size
        if hints.get(name) == 0:
            # 原向标记与明确旋转建议冲突时保持可见，不覆盖原页。
            # 局部文字和原向标记相互印证时，过滤低把握的横置猜测。
            if result.angle:
                result = replace(result, angle=0, review=True)
            elif (result.review and not result.lettering and result.document and result.document[0] >= .50
                  and (result.guess == 0 or result.score < .70 or result.document[0] >= .65)):
                result = replace(result, review=False)
        if result.review or result.angle:
            detail = asdict(result)
            detail["score"] = round(result.score, 5)
            if result.check is not None:
                detail["check"] = round(result.check, 5)
            if result.review:
                report.review[name] = detail
            else:
                report.turned[name] = detail
        if progress is not None:
            progress({"kind": "page", "done": report.pages, "total": total, "name": name,
                      "angle": int(result.angle), "guess": int(result.guess),
                      "score": float(result.score), "review": bool(result.review),
                      "check": result.check, "document": result.document, "cached": cached})
        if checkpoint:
            checkpoint()
        return result.angle

    def picture(name, data):
        if only is not None and name not in only:
            return
        if name in previous and (previous[name].blank or hints.get(name) != 90):
            classify(name, None)
            return
        try:
            image = prepare_image(data)
        except Exception as exc:
            raise ValueError(f"{name} 核验失败，{exc}") from exc
        with image:
            # 只传递分析提示，原始字节及写回尺寸不变。
            image.info["_comic_swapped"] = swapped_size(image.size, typical)
            image.info["_comic_regular"] = regular_size(image.size, typical)
            classify(name, image)

    suffix = source.suffix.lower()
    if suffix in PACKAGES:
        with zipfile.ZipFile(source) as z:
            items = _members(z, suffix == ".epub")
            typical = typical_size(z, items)
            if suffix == ".epub":
                hints = rotation_hints(z)
            if progress is not None and only is None:
                # 无扩展名的图片也计入总数。仅为可疑条目读取格式签名。
                for info in items:
                    if checkpoint:
                        checkpoint()
                    if info.is_dir():
                        continue
                    header = b""
                    if Path(info.filename).suffix.lower() not in PICTURES:
                        with z.open(info) as fp:
                            header = fp.read(12)
                    total += int(_is_picture(info.filename, header))
            for info in items:
                if checkpoint:
                    checkpoint()
                if only is not None and info.filename not in only:
                    continue
                data = z.read(info)  # 完整读出并校验每个条目的 CRC
                if not info.is_dir() and _is_picture(info.filename, data):
                    picture(info.filename, data)
            _combine_hints(report, candidates, sum(hints.get(n) == 90 for n in earlier))
    elif suffix in PICTURES:
        total = 1
        if source.stat().st_size > MAX_ITEM:
            raise ValueError("单张图片文件过大")
        picture("1", source.read_bytes())
    else:
        raise ValueError("不支持的文件格式")
    if only is not None and report.pages != len(only):
        raise ValueError("待复核清单与当前文件的页面不一致")
    if report.pages == 0:
        raise ValueError("未找到可核验的图片")
    return report


class _Member(zipfile.ZipInfo):
    """保留未标 UTF-8 的旧 CBZ 中的文件名字节，包括 GBK、Big5。"""

    def __init__(self, original):
        super().__init__(original.orig_filename, original.date_time)
        self.utf8 = original.flag_bits & 0x800
        for attr in ("compress_type", "comment", "create_system", "create_version",
                     "extract_version", "internal_attr", "external_attr"):
            setattr(self, attr, getattr(original, attr))
        # 旧包的 Zip64 大小与偏移已失效，由 zipfile 按新位置生成。
        extra = original.extra
        while extra:
            if len(extra) < 4:
                raise ValueError("ZIP 扩展字段不完整")
            kind, length = struct.unpack_from("<HH", extra)
            if 4 + length > len(extra):
                raise ValueError("ZIP 扩展字段长度异常")
            if kind != 1:
                self.extra += extra[:4 + length]
            extra = extra[4 + length:]
        if self.compress_type == zipfile.ZIP_DEFLATED:
            self.compress_level = 1

    def _encodeFilenameFlags(self):
        return (self.orig_filename.encode("utf-8" if self.utf8 else "cp437"),
                self.flag_bits | self.utf8)


def _write_package(source, destination, changes, replacements=None, *, metadata=None, removed=()):
    replacements = replacements or {}
    metadata = metadata or {}
    removed = set(removed)
    epub = source.suffix.lower() == ".epub"
    hashes = {}
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(destination, "w") as new:
        members = _members(old, epub)
        if epub:
            members.sort(key=lambda i: i.filename != "mimetype")
        targets = changes.keys() | replacements.keys() | metadata.keys()
        if (targets | removed) - set(old.namelist()) or targets & removed:
            raise ValueError("校正清单与原书不一致")
        new.comment = old.comment
        for info in members:
            name = info.filename
            data = old.read(info)
            if name in removed:
                continue
            if name in metadata:
                if _is_picture(name, data) or name == "mimetype":
                    raise ValueError("排版变更目标无效")
                data = metadata[name]
            elif name in replacements:
                if not _is_picture(name, data):
                    raise ValueError("替换目标不是图片")
                data = replacements[name]
            elif name in changes:
                if not _is_picture(name, data):
                    raise ValueError("校正目标不是图片")
                data = rotate_image(data, changes[name])
            out = _Member(info)
            if epub and name == "mimetype":
                out.compress_type = zipfile.ZIP_STORED
                out.extra = b""
            new.writestr(out, data)
            hashes[name] = sha256(data).digest()
    with zipfile.ZipFile(destination) as saved:
        if metadata or removed:
            _members(saved, epub)
        if saved.namelist() != list(hashes) or saved.comment != old.comment:
            raise ValueError("重打包后条目或顺序发生变化")
        if epub and saved.infolist()[0].compress_type != zipfile.ZIP_STORED:
            raise ValueError("EPUB 类型标记压缩异常")
        for item in saved.infolist():
            if sha256(saved.read(item)).digest() != hashes[item.filename]:
                raise ValueError(f"重打包后内容校验失败，条目为 {item.filename}")


def render(source: Path, destination: Path, report: Report):
    changes = report.changes
    if not changes or (destination.exists() and destination.samefile(source)):
        raise ValueError("必须将校正结果写入独立临时文件")
    suffix = source.suffix.lower()
    if suffix in PACKAGES:
        _write_package(source, destination, changes)
    elif suffix in PICTURES:
        destination.write_bytes(rotate_image(source.read_bytes(), changes["1"]))
    else:
        raise ValueError("不支持的文件格式")
