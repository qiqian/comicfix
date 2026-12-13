"""只读检查 EPUB 保护标记和页面方向提示，不修改排版和元数据。"""

from collections import Counter
from html.parser import HTMLParser
import posixpath
import re
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZipFile


_MAX_HTML = 1024 * 1024


class _Hints(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.has_base = False

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        tag = tag.rsplit(":", 1)[-1]
        if tag == "base" or "xml:base" in data:
            self.has_base = True
        if tag != "img" or len(data) != len(attrs) or not data.get("src"):
            return
        angle = {"rotate:0": 0, "rotate:1": 90}.get(data.get("kmoetag"))
        if angle is not None:
            self.images.append((data["src"], angle))


def _target(page: str, src: str) -> str | None:
    try:
        link = urlsplit(src)
        if link.scheme or link.netloc or not link.path or src.startswith("//"):
            return None
        if re.search(r"%(?![0-9a-fA-F]{2})", link.path):
            return None
        path = unquote(link.path, errors="strict")
    except ValueError:
        return None
    if "\\" in path or ":" in path or "\0" in path or path.startswith("//"):
        return None
    name = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)).lstrip("/")
    if name.startswith("../") or name in (".", ".."):
        return None
    return name


def rotation_hints(z: ZipFile) -> dict[str, int]:
    """返回精确匹配书内图片的 Kmoe 方向提示。标签可能已经过期，不能据此直接旋转。"""
    names = Counter(z.namelist())
    hints = {}
    for member in z.infolist():
        page = member.filename
        if (not page.lower().endswith((".html", ".htm", ".xhtml")) or names[page] != 1
                or member.file_size > _MAX_HTML or member.flag_bits & 0x41):
            continue
        try:
            data = z.read(member)
            if b"kmoetag" not in data.lower():
                continue
            parser = _Hints()
            parser.feed(data.decode("utf-8-sig"))
            parser.close()
        except (ValueError, BadZipFile, AssertionError):
            continue
        if parser.has_base:
            continue
        for src, angle in parser.images:
            name = _target(page, src)
            if name and names[name] == 1 and hints.setdefault(name, angle) != angle:
                hints[name] = None  # 一旦冲突，后续标签不能覆盖冲突状态。
    return {name: angle for name, angle in hints.items() if angle is not None}


def check_epub(archive: ZipFile) -> None:
    """拒绝加密或带数字签名的书，避免重打包使签名失效。"""
    for member in archive.infolist():
        name = posixpath.normpath("/" + member.filename.replace("\\", "/")).lower()
        if member.flag_bits & 0x41 or name == "/meta-inf/encryption.xml":
            # 字体混淆也会使用此文件。保守地跳过整本，不尝试解密。
            raise ValueError("EPUB 含加密或混淆标记，保留原文件")
        if name == "/meta-inf/signatures.xml":
            raise ValueError("EPUB 带数字签名，保留原文件")
