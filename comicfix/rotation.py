"""按阅读器中的显示方向校正。所有变换在内存里进行，原图不被覆盖。"""

from io import BytesIO
import re

from PIL import ExifTags, Image, ImageOps, PngImagePlugin
import turbojpeg


FORMATS = ("JPEG", "PNG", "WEBP", "GIF", "BMP")
MAX_PIXELS = 60_000_000
ORIENTATION = ExifTags.Base.Orientation

# EXIF 1..8 对应的操作。两组各按顺时针 90° 排列，包含镜像的情况。
_ROTATIONS = (1, 6, 3, 8)
_MIRRORED = (2, 7, 4, 5)
_JPEG_OPS = {
    1: turbojpeg.NONE, 2: turbojpeg.HFLIP, 3: turbojpeg.ROT180, 4: turbojpeg.VFLIP,
    5: turbojpeg.TRANSPOSE, 6: turbojpeg.ROT90, 7: turbojpeg.TRANSVERSE, 8: turbojpeg.ROT270,
}
_PIL_OPS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90,
}


def _open(data: bytes) -> Image.Image:
    try:
        page = Image.open(BytesIO(data), formats=FORMATS)
        if page.width * page.height > MAX_PIXELS:
            raise ValueError("单页像素超过安全限制")
        if getattr(page, "n_frames", 1) != 1:
            raise ValueError("多帧图片无法按单页校正")
        # PNG 的 IHDR 第 9 字节为位深。Pillow 读取 16 位多通道时会静默降为 8 位。
        if page.format == "PNG" and data[24] == 16 and page.mode != "I;16":
            raise ValueError("无法保持多通道 16 位 PNG 的原始位深")
        page.load()
        if page.getexif().get(ORIENTATION, 1) not in range(1, 9):
            raise ValueError("图片的 EXIF 方向标记无效")
        return page
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏、过大或格式不受支持") from exc


def prepare_image(data: bytes) -> Image.Image:
    """输出与阅读器一致的整页 RGB 图像，透明区域用白色填充。"""
    with _open(data) as source:
        page = ImageOps.exif_transpose(source)
        if page.mode == "I;16":
            return page.convert("I").point(lambda x: x * (1 / 257) + 0.5).convert("RGB")
        if page.has_transparency_data:
            rgba = page.convert("RGBA")
            page = Image.new("RGB", rgba.size, "white")
            page.paste(rgba, mask=rgba.getchannel("A"))
        return page if page.mode == "RGB" else page.convert("RGB")


def _clean_xmp(value: bytes) -> bytes:
    value = re.sub(rb"""tiff:Orientation\s*=\s*["'][0-9]["']""", b'tiff:Orientation="1"', value)
    return re.sub(rb"<tiff:Orientation>\s*[0-9]\s*</tiff:Orientation>",
                  b"<tiff:Orientation>1</tiff:Orientation>", value)


def _metadata(page: Image.Image, size: tuple[int, int]) -> dict:
    options = {k: page.info[k] for k in ("dpi", "icc_profile", "comment", "progressive")
               if k in page.info}
    if "xmp" in page.info:
        options["xmp"] = _clean_xmp(page.info["xmp"])
    if "exif" in page.info:
        exif = page.getexif()
        changed = exif.get(ORIENTATION, 1) != 1
        if changed:
            exif[ORIENTATION] = 1
        sub = exif.get_ifd(ExifTags.IFD.Exif) if ExifTags.IFD.Exif in exif else {}
        for fields, tags in ((exif, (256, 257)), (sub, (40962, 40963))):
            for tag, length in zip(tags, size):
                if tag in fields and fields[tag] != length:
                    changed = True
                    fields[tag] = length
        options["exif"] = exif.tobytes() if changed else page.info["exif"]
    if page.format == "PNG":
        info = PngImagePlugin.PngInfo()
        for key, value in page.text.items():
            if key == "Raw profile type exif":
                continue
            if key == "XML:com.adobe.xmp":
                value = _clean_xmp(value.encode()).decode()
                info.add_itxt(key, value)
            else:
                info.add_text(key, value)
        options["pnginfo"] = info
    return options


def _app1(payload: bytes) -> bytes:
    return b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload


def _lossless_jpeg(data: bytes, operation: int, options: dict) -> bytes | None:
    # 非整块边缘无法保证完全变换时，改用整幅像素旋转。禁止裁边或留下未旋转的边条。
    try:
        result = turbojpeg.transform(data, op=_JPEG_OPS[operation], perfect=True, trim=False,
                                     progressive=bool(options.get("progressive")))
    except RuntimeError as exc:
        if "not perfect" in str(exc):
            return None
        raise ValueError("JPEG 无损变换失败") from exc

    # libjpeg 会照抄方向标签。仅替换已解析到的 APP1 段，保留其它段和压缩图像。
    if "exif" in options or "xmp" in options:
        with Image.open(BytesIO(result)) as transformed:
            for kind, segment in transformed.applist:
                if kind != "APP1":
                    continue
                if segment.startswith(b"Exif\x00\x00"):
                    replacement = options["exif"]
                elif segment.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                    replacement = _clean_xmp(segment)
                else:
                    continue
                marker = _app1(segment)
                if result.count(marker) != 1:
                    raise ValueError("JPEG 元数据段存在歧义")
                result = result.replace(marker, _app1(replacement), 1)
    return result


def rotate_image(data: bytes, clockwise: int) -> bytes:
    """按 AI 看到的画面顺时针旋转，保留文件格式。零度原样返回。"""
    if clockwise == 0:
        return data
    if clockwise not in (90, 180, 270):
        raise ValueError("仅支持顺时针旋转 0、90、180、270 度")
    with _open(data) as page:
        orientation = page.getexif().get(ORIENTATION, 1)
        group = _ROTATIONS if orientation in _ROTATIONS else _MIRRORED
        operation = group[(group.index(orientation) + int(clockwise) // 90) % 4]
        visible_size = page.size[::-1] if orientation >= 5 else page.size
        size = visible_size[::-1] if clockwise in (90, 270) else visible_size
        fmt = page.format
        options = _metadata(page, size)
        result = _lossless_jpeg(data, operation, options) if fmt == "JPEG" else None
        if result is None:
            # 方向标签和校正角度合成为同一个变换，整页宽高直接互换，不缩放。
            rotated = page if operation == 1 else page.transpose(_PIL_OPS[operation])
            if fmt == "JPEG":
                options.update(quality=98, subsampling=0, optimize=True)
            elif fmt == "WEBP":
                options.update(lossless=True, exact=True)
            output = BytesIO()
            rotated.save(output, format=fmt, **options)
            result = output.getvalue()
        with _open(result) as check:
            if check.size != size or check.format != fmt or check.getexif().get(ORIENTATION, 1) != 1:
                raise ValueError("校正后的图片格式、尺寸或方向校验失败")
        return result
