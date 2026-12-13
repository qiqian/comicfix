"""按阅读器所见逐页判断朝向。只在临时副本上追加 PDF 页面旋转属性。"""

import math
import shutil
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import RLock

import pymupdf
from PIL import Image

PDF_LOCK = RLock()


@contextmanager
def _open_pdf(path: Path, *, many=False):
    # viewer 单次只取一页，默认保护其完整调用。批处理在每次访问文档时单独加锁。
    with PDF_LOCK:
        doc = pymupdf.open(path)
    try:
        with PDF_LOCK:
            if not doc.is_pdf:
                raise ValueError("文件内容不是 PDF")
            if doc.needs_pass or doc.is_encrypted or doc.xref_get_key(-1, "Encrypt")[0] != "null":
                raise ValueError("加密 PDF 无法安全修改")
            if doc.is_repaired or not doc.page_count:
                raise ValueError("PDF 已损坏或没有页面")
            catalog = doc.pdf_catalog()
            if doc.get_sigflags() > 0 or any(
                doc.xref_get_key(catalog, key)[0] != "null" for key in ("AcroForm", "Perms")
            ):
                raise ValueError("跳过带签名、权限限制或交互表单的 PDF")
        with nullcontext() if many else PDF_LOCK:
            yield doc
        with PDF_LOCK:
            if doc.is_repaired:
                raise ValueError("PDF 读取时发生自动修复，取消处理")
    finally:
        with PDF_LOCK:
            doc.close()


def _preview(page: pymupdf.Page) -> pymupdf.Pixmap:
    rect = page.rect
    if rect.is_empty or rect.is_infinite or not all(map(math.isfinite, rect)):
        raise ValueError(f"PDF 第 {page.number + 1} 页的尺寸异常")
    # rect 已经包含页面原有的 /Rotate。留一像素以容纳浮点舍入。
    scale = 1279 / max(rect.width, rect.height)
    pymupdf.TOOLS.mupdf_warnings(reset=True)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
    warning = pymupdf.TOOLS.mupdf_warnings(reset=True)
    if warning or min(pix.width, pix.height) < 1:
        raise ValueError(f"PDF 第 {page.number + 1} 页无法可靠渲染，{warning or '页面为空'}")
    return pix


def analyze_pdf(source: Path, classify: Callable[[str, Image.Image], int], *,
                on_total=None, checkpoint=None, only=None) -> dict[str, int]:
    """页码从 1 开始，返回相对于当前可见方向的顺时针校正角度。"""
    changes = {}
    with _open_pdf(source, many=True) as doc:
        with PDF_LOCK:
            total = doc.page_count
        if on_total:
            on_total(total)
        for index in range(total):
            if checkpoint:
                checkpoint()
            key = str(index + 1)
            if only is not None and key not in only:
                continue
            with PDF_LOCK:
                pix = _preview(doc[index])
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                del pix
            angle = classify(key, image)
            if angle not in (0, 90, 180, 270):
                raise ValueError(f"PDF 第 {key} 页的旋转角度无效")
            if angle:
                changes[key] = int(angle)
    return changes


def write_pdf(source: Path, destination: Path, changes: dict[str, int]) -> None:
    """复制到空临时文件，增量保存后重开并验证全部页序、角度和渲染。"""
    if destination.exists() and (destination.stat().st_size or destination.samefile(source)):
        raise ValueError("PDF 输出必须是独立的空临时文件")
    shutil.copyfile(source, destination)
    expected = []
    with _open_pdf(destination, many=True) as doc:
        with PDF_LOCK:
            if not doc.can_save_incrementally():
                raise ValueError("该 PDF 无法安全增量保存")
            total = doc.page_count
        if changes.keys() - {str(i + 1) for i in range(total)}:
            raise ValueError("PDF 校正页码超出范围")
        for index in range(total):
            angle = changes.get(str(index + 1), 0)
            if angle not in (0, 90, 180, 270):
                raise ValueError(f"PDF 第 {index + 1} 页的旋转角度无效")
            with PDF_LOCK:
                page = doc[index]
                rotation = (page.rotation + int(angle)) % 360
                expected.append((page.xref, rotation))
                if angle:
                    page.set_rotation(rotation)
                del page
        with PDF_LOCK:
            if doc.is_dirty:
                doc.saveIncr()
    with _open_pdf(destination, many=True) as doc:
        with PDF_LOCK:
            if doc.page_count != len(expected):
                raise ValueError("写入后 PDF 页数有变")
        for index, (xref, rotation) in enumerate(expected):
            with PDF_LOCK:
                page = doc[index]
                if page.xref != xref or page.rotation != rotation:
                    raise ValueError(f"PDF 第 {index + 1} 页的页序或旋转角度校验失败")
                _preview(page)
                del page
