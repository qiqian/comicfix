"""窗口按需查看现书的前后页。仅在本机打开，不加入聊天复核。"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .pages import PACKAGES
from .rotation import FORMATS, ORIENTATION
from .viewer import _natural, _package_image, _picture_names, _preview_members, _spine


def _adjacent(pages, name):
    pairs = {(pages[i - 1] if i else None, pages[i + 1] if i + 1 < len(pages) else None)
             for i, page in enumerate(pages) if page == name}
    if not pairs:
        raise ValueError("未在正文中找到当前页")
    if len(pairs) > 1:
        raise ValueError("当前图片在多个位置出现，前后页不同")
    return pairs.pop()


@dataclass(frozen=True)
class NeighborPages:
    images: tuple[Image.Image | None, Image.Image | None]
    names: tuple[str | None, str, str | None]
    sizes: tuple[tuple[int, int] | None, tuple[int, int], tuple[int, int] | None]


def _body(z):
    pictures = set(_picture_names(z, _preview_members(z, ".epub")))
    # 同页内重复引用只算一张。未引用的封面、插图不能按文件名补入。
    return tuple(page for page, _ in groupby(_spine(z, pictures, strict=True)))


@lru_cache(maxsize=8)
def _body_by_version(path, version):
    # 列表连续换页时复用已核验的书脊，避免每页重新解析整本 EPUB 的正文。
    # 只缓存文件名，拼接、旋转写回改变版本后必须重新读取。
    with ZipFile(path) as z:
        return _body(z)


def read_neighbors(path: Path, name: str, max_side: int = 1600, *, details=False, version=None):
    """返回前后两张 RGB 预览副本。首尾留空，散页和 PDF 不跨文件查找。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in PACKAGES:
        return None, None
    if type(max_side) is not int or max_side < 1:
        raise ValueError("预览最长边必须为正整数")
    with ZipFile(path) as z:
        if suffix == ".epub":
            try:
                pages = _body_by_version(path, version) if version else _body(z)
                before, after = _adjacent(pages, name)
            except (ET.ParseError, ValueError, LookupError, AssertionError) as exc:
                raise ValueError(f"无法确定 EPUB 的相邻页，{exc}") from exc
        else:
            pictures = _picture_names(z, _preview_members(z, suffix))
            before, after = _adjacent(sorted(pictures, key=_natural), name)

        sizes = {}

        def preview(member):
            if member is None:
                return None
            image = _package_image(z, member)
            sizes[member] = image.size
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return image

        images = preview(before), preview(after)
        if not details:
            return images
        # 中图复用主窗口的预览，只需读尺寸和 EXIF。三个缩略图的缩放比例可能不同。
        with z.open(name) as fp, Image.open(fp, formats=FORMATS) as page:
            size = page.size[::-1] if page.getexif().get(ORIENTATION, 1) >= 5 else page.size
        return NeighborPages(images, (before, name, after), (sizes.get(before), size, sizes.get(after)))


def spread_preview(images, sizes, vertical, max_side=2200):
    """按源图旋转后的实际像素比例拼两张缩略图，只缩放预览。"""
    from .spread import layout
    (width, height), _ = layout(sizes, (0, 0), vertical)
    scale = min(1, max_side / max(width, height))
    # 先计算每张图占据的整像素宽高，然后累加，接缝处不留空隙。
    scaled = [(max(1, round(w * scale)), max(1, round(h * scale))) for w, h in sizes]
    canvas, boxes = layout(scaled, (0, 0), vertical)
    out = Image.new("RGB", tuple(canvas), "white")
    for image, size, box in zip(images, scaled, boxes):
        out.paste(image.resize(size, Image.Resampling.LANCZOS), tuple(box))
    return out, (width, height)
