"""只读预览。书内路径只在 ZIP 中查找，不访问外部资源。"""

import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .epub import _Hints, _target, check_epub
from .pages import MAX_ITEM, PACKAGES, PICTURES, _is_picture, _members
from .rotation import prepare_image


def _preview_members(z: ZipFile, suffix: str):
    # 只读预览允许 EPUB 缺失 mimetype 等排版信息，写回仍由 pages 严格检查。
    items = _members(z, False)
    if suffix == ".epub":
        check_epub(z)
    return items


_SPINE_BYTES = 32 * 1024**2
_MARKUP = {".xhtml", ".xht", ".html", ".htm", ".svg", ".xml"}


class _Images(_Hints):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        keys = {"img": ("src",), "image": ("href", "xlink:href"), "object": ("data",)}
        attrs = dict(attrs)
        for key in keys.get(tag.split(":")[-1], ()):
            if attrs.get(key):
                self.links.append(attrs[key])
                break


def _spine(z: ZipFile, pictures: set[str], *, strict=False, metadata=None, hints=None):
    """按正文出现次序列图。保留跨页重复引用，方便相邻页查询识别歧义。"""
    remaining = _SPINE_BYTES
    documents_left = 4096
    media = {}

    def document(name):
        nonlocal remaining, documents_left
        if not name or name not in z.NameToInfo or name in pictures:
            raise ValueError("书脊文档无效")
        size = z.getinfo(name).file_size
        if not documents_left or size > min(remaining, 4 * 1024**2):
            raise ValueError("书脊文档超出预览上限")
        documents_left -= 1
        remaining -= size
        return z.read(name)

    def references(name, level=0):
        if name in pictures:
            yield name
            return
        markup = media.get(name) in {"application/xhtml+xml", "image/svg+xml", "text/html"}
        if level > 2 or (not markup and Path(name).suffix.lower() not in _MARKUP):
            raise ValueError("不支持的书脊页面引用")
        html = _Images()
        html.feed(document(name).decode("utf-8-sig"))
        html.close()
        if html.has_base:
            raise ValueError("页面使用了自定义基址")
        if hints is not None:
            for src, angle in html.images:
                target = _target(name, src)
                if target in pictures and hints.setdefault(target, angle) != angle:
                    hints[target] = None
        for link in html.links:
            target = _target(name, link)
            if not target:  # 不访问外部资源、跨出书根的链接或文内锚点
                continue
            if target in pictures:
                yield target
            elif target.lower().endswith(".svg") or media.get(target) == "image/svg+xml":
                yield from references(target, level + 1)
            elif strict:
                raise ValueError("正文引用的图片缺失或不受支持")

    opfs = [n for n in z.namelist() if n.lower().endswith(".opf")]
    opf = opfs[0] if len(opfs) == 1 else None
    if "META-INF/container.xml" in z.NameToInfo:
        root = ET.fromstring(document("META-INF/container.xml"))
        entry = root.find(".//{*}rootfile")
        if entry is not None:
            opf = _target("", entry.get("full-path", ""))
    package = ET.fromstring(document(opf))
    if metadata is not None:
        spine = package.find("./{*}spine")
        if spine is not None:
            metadata["direction"] = spine.get("page-progression-direction", "").strip().lower()
    manifest = {}
    for item in package.findall("./{*}manifest/{*}item"):
        key = item.get("id")
        if not key or key in manifest:
            raise ValueError("书脊清单的标识不唯一")
        name = _target(opf, item.get("href", ""))
        manifest[key] = name
        if name:
            media[name] = item.get("media-type", "").lower()
    last = None
    for ref in package.findall("./{*}spine/{*}itemref"):
        if ref.get("linear", "").strip().lower() == "no":
            continue
        name = manifest.get(ref.get("idref"))
        if not name:
            if strict:
                raise ValueError("书脊缺失正文引用")
            continue
        if name == last:
            continue
        last = name
        yield from references(name)


def _natural(name):
    return [int(part) if part.isdecimal() else part for part in re.split(r"(\d+)", name.casefold())]


def _picture_names(z, items):
    for info in items:
        suffix = Path(info.filename).suffix.lower()
        if info.is_dir() or suffix in _MARKUP or suffix in {".pdf", ".opf", ".ncx", ".css"}:
            continue
        header = b""
        if suffix not in PICTURES:
            with z.open(info) as f:
                header = f.read(12)
        if _is_picture(info.filename, header):
            yield info.filename


def _package_image(z, name):
    data = z.read(name)
    if not _is_picture(name, data):
        raise ValueError("指定条目不是图片")
    return prepare_image(data)


def page_names(path: Path) -> list[str]:
    """列出所有可预览图名。EPUB 按书脊顺序，未被引用的图片追加到末尾。"""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from .pdf import _open_pdf
        with _open_pdf(path) as doc:
            return [str(i + 1) for i in range(doc.page_count)]
    if suffix in PICTURES:
        return ["1"]
    if suffix not in PACKAGES:
        raise ValueError("不支持的预览文件格式")

    with ZipFile(path) as z:
        pictures = sorted(_picture_names(z, _preview_members(z, suffix)), key=_natural)
        if suffix == ".epub":
            try:
                ordered = dict.fromkeys(_spine(z, set(pictures)))
            except (ET.ParseError, ValueError, LookupError, AssertionError):
                return pictures
            ordered.update(dict.fromkeys(pictures))
            return list(ordered)
        return pictures


def read_page(path: Path, name: str, max_side: int = 1800) -> Image.Image:
    """返回 RGB 预览图。尺寸限制仅对内存中的预览副本生效。"""
    if not isinstance(max_side, int) or max_side < 1:
        raise ValueError("预览最长边必须为正整数")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from .pdf import _open_pdf, pymupdf
        with _open_pdf(path) as doc:
            if not name.isdecimal() or not 1 <= int(name) <= doc.page_count:
                raise ValueError("PDF 页码超出范围")
            page = doc[int(name) - 1]
            rect = page.rect
            side = max(rect.width, rect.height)
            if rect.is_empty or rect.is_infinite or not math.isfinite(side):
                raise ValueError("PDF 页面尺寸无效")
            scale = min(max_side, 7680) / side
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    elif suffix in PACKAGES:
        with ZipFile(path) as z:
            _preview_members(z, suffix)
            image = _package_image(z, name)
    elif suffix in PICTURES:
        if name != "1" or path.stat().st_size > MAX_ITEM:
            raise ValueError("图片页码异常或文件过大")
        image = prepare_image(path.read_bytes())
    else:
        raise ValueError("不支持的预览文件格式")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image
