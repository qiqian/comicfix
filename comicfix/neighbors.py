"""窗口按需查看现书的前后页。仅在本机打开，不加入聊天复核。"""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
import json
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
    reserved: tuple[str, str, str] = ("", "", "")
    turn_notes: tuple[str, str, str] = ("", "", "")
    queued: tuple[int, int, int] = (0, 0, 0)  # 待写回的转向。两侧预览已按它转好。


def _body(z):
    pictures = set(_picture_names(z, _preview_members(z, ".epub")))
    # 同页内重复引用只算一张。未引用的封面、插图不能按文件名补入。
    hints = {}
    pages = tuple(page for page, _ in groupby(_spine(z, pictures, strict=True, hints=hints)))
    return pages, frozenset(name for name, angle in hints.items() if angle == 90)


@lru_cache(maxsize=8)
def _body_by_version(path, version):
    # 列表连续换页时复用已核验的书脊，避免每页重新解析整本 EPUB 的正文。
    # 只缓存文件名及正文方向标记，拼接、旋转写回改变版本后必须重新读取。
    with ZipFile(path) as z:
        return _body(z)


def _project_queue(pages, center, queue, version):
    """只合并当前版本中唯一、相邻的两页，沿用真正写回时保留的较早页名。"""
    from . import spread
    reserved, previews, removed = {}, {}, set()
    if not queue:
        return pages, reserved, previews
    positions = {page: i for i, page in enumerate(pages)}
    counts = Counter(pages)
    for job in queue:
        name, partner = job["name"], job["partner"]
        for member in (name, partner):
            if member:
                reserved[member] = "写回失败" if job["error"] else "已排队"
        if job["error"]:
            continue
        if not partner:
            if job["delta"] and not job["join_info"]:
                previews[name] = job["delta"]
                reserved[name] = "已排队旋转"
            continue
        if (counts[name] != 1 or counts[partner] != 1
                or abs(positions[name] - positions[partner]) != 1):
            continue
        first, second = sorted((name, partner), key=positions.get)
        if center == second:  # 从旧操作记录查看原始页时保留原书位置。
            continue
        try:
            spec = json.loads(job["join_info"])
            spread.validate(spec)
        except (TypeError, ValueError):
            continue
        if spec["stamp"] == version and set(spec["names"]) == {first, second}:
            removed.add(second)
            reserved[first] = "已排队拼接"
            previews[first] = spec
    return [p for p in pages if p not in removed], reserved, previews


def _queued_image(z, member, plan):
    if not isinstance(plan, dict):
        image = _package_image(z, member)
        if not plan:
            return image
        with image:
            return image.rotate(-plan, expand=True)
    # 只合成落到两侧的已确认页，不缓存整卷或向登记库写入图片。
    from . import spread
    with ExitStack() as stack:
        images, _, _ = spread._read_pair(z, plan, stack)
        trim, vertical = plan.get("trim", [0, 0]), plan["vertical"]
        bands, _ = spread._checked_edges(images, vertical, trim, spread._manual_trim(plan), "lean" in plan)
        return spread._assemble(images, vertical, trim, bands, gap=plan.get("gap", 0),
                                gap_color=plan.get("gap_color", "black"), offset=plan.get("offset", 0))[0]


def read_neighbors(path: Path, name: str, max_side: int = 1600, *, details=False, version=None, queue=()):
    """返回前后两张 RGB 预览副本。首尾留空，散页和 PDF 不跨文件查找。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in PACKAGES:
        return None, None
    if type(max_side) is not int or max_side < 1:
        raise ValueError("预览最长边必须为正整数")
    marked = ()
    with ZipFile(path) as z:
        if suffix == ".epub":
            try:
                pages, marked = _body_by_version(path, version) if version else _body(z)
                pages, reserved, previews = _project_queue(pages, name, queue, version)
                before, after = _adjacent(pages, name)
            except (ET.ParseError, ValueError, LookupError, AssertionError) as exc:
                raise ValueError(f"无法确定 EPUB 的相邻页，{exc}") from exc
        else:
            pictures = _picture_names(z, _preview_members(z, suffix))
            pages, reserved, previews = _project_queue(sorted(pictures, key=_natural), name, queue, version)
            before, after = _adjacent(pages, name)

        sizes = {}

        def preview(member):
            if member is None:
                return None
            image = _queued_image(z, member, previews.get(member))
            sizes[member] = image.size
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return image

        images = preview(before), preview(after)
        if not details:
            return images
        # 中图复用主窗口的预览，只需读尺寸和 EXIF。三个缩略图的缩放比例可能不同。
        with z.open(name) as fp, Image.open(fp, formats=FORMATS) as page:
            size = page.size[::-1] if page.getexif().get(ORIENTATION, 1) >= 5 else page.size
        names = (before, name, after)
        sizes[name] = size
        notes = tuple("书内标记右 90°" if n in marked and n not in reserved and sizes[n][0] < sizes[n][1]
                      else "" for n in names)
        return NeighborPages(images, names, (sizes.get(before), size, sizes.get(after)),
                             tuple(reserved.get(n, "") for n in names), notes,
                             tuple(previews[n] if type(previews.get(n)) is int else 0 for n in names))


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


def _seam_preview(image, size, first_extent, vertical, trim, gap, color, bands=()):
    """始终从未调整的预览取两侧，按拼接轴换算缩略图位置，避免多次调节累积误差。"""
    axis = int(vertical)
    full, pixels = size[axis], image.size[axis]
    if (type(first_extent) is not int or not 0 < first_extent < full or
            trim[0] >= first_extent or trim[1] >= full - first_extent):
        raise ValueError("预览接缝超出页面范围")
    actual = list(size)
    actual[axis] += gap - sum(trim)
    scale = pixels / full
    # 两个边界都从同一原点换算。小于一个缩略图像素的间距仍画一条线以便看清填色。
    end = max(1, min(pixels - 1, round((first_extent - trim[0]) * scale)))
    start = max(end, min(pixels - 1, round((first_extent + trim[1]) * scale)))
    space = max(1, round(gap * scale)) if gap else 0
    preview = list(image.size)
    preview[axis] += end - start + space
    out = Image.new(image.mode, tuple(preview), color)
    first = [0, 0, *image.size]
    second = first.copy()
    first[axis + 2], second[axis] = end, start
    with image.crop(first) as part:
        out.paste(part, (0, 0))
    with image.crop(second) as part:
        out.paste(part, (0, end + space) if vertical else (end + space, 0))
    if bands:
        # 零间距预览中，基准缝左侧的一部分图像实际属于右页。
        # 每次微调都从这张缓存图搬移对应条带，不重新读取原书。
        from .spread import _seam_box
        cross_scale = image.size[1-axis] / size[1-axis]
        for a, b, shift in bands:
            lo, hi = round(a*cross_scale), round(b*cross_scale)
            width = min(end, round(shift*scale))
            if not width or lo >= hi:
                continue
            with image.crop(_seam_box(vertical, end, lo, hi, width)) as strip:
                out.paste(strip, _seam_box(vertical, end+space, lo, hi, width))
            out.paste(color, _seam_box(vertical, end+space-width, lo, hi, space))
    return out, tuple(actual)


def space_preview(image, size, first_extent, vertical, gap, gap_color, *, bands=()):
    """仅为缩略图插入黑色或白色间距。gap 和返回的画布尺寸均以原图像素计。"""
    from .spread import MAX_GAP
    if type(gap) is not int or not 1 <= gap <= MAX_GAP or gap_color not in ("black", "white"):
        raise ValueError("拼接间距或填色无效")
    return _seam_preview(image, size, first_extent, vertical, (0, 0), gap, gap_color, bands)


def clip_preview(image, size, first_extent, vertical, trim):
    """从左、右页或上、下页各自靠近接缝的一边直裁，保留外缘和居中补白。"""
    if (not isinstance(trim, (tuple, list)) or len(trim) != 2 or
            any(type(n) is not int or n < 0 for n in trim)):
        raise ValueError("接缝裁切参数无效")
    return _seam_preview(image, size, first_extent, vertical, trim, 0, "white")


def offset_preview(image, size, first_extent, vertical, lengths, source, target):
    """平移缓存的无缝缩略图。原图尺寸与写回共用布局，缩略图仅按比例平移。"""
    from .spread import cross_layout
    axis = int(vertical)
    cross = 1-axis
    _, *before = cross_layout(*lengths, source)
    length, *after = cross_layout(*lengths, target)
    full, pixels = size[axis], image.size[axis]
    split = max(1, min(pixels-1, round(first_extent * pixels / full)))
    scale = image.size[cross] / size[cross]
    actual, preview = list(size), list(image.size)
    actual[cross], preview[cross] = length, max(1, round(length * scale))
    out = Image.new(image.mode, tuple(preview), "white")
    for i, (start, stop) in enumerate(((0, split), (split, pixels))):
        box = [0, 0, *image.size]
        box[axis], box[axis+2] = start, stop
        shift = round(after[i] * scale) - round(before[i] * scale)
        with image.crop(box) as page:
            out.paste(page, (shift, start) if vertical else (start, shift))
    return out, tuple(actual)
