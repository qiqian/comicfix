"""仅生成 EPUB 合页的排版修改计划。只读书内 XML 与样式，不读取图片或访问外部资源。"""

from collections import defaultdict
import posixpath
import re
from urllib.parse import quote, urlsplit
from xml.dom import minidom
from xml.parsers.expat import ExpatError
from zipfile import ZipFile

from .epub import _target, check_epub


_XML = {".xhtml", ".xht", ".html", ".htm", ".svg", ".ncx", ".smil", ".xml"}
_MARKUP = {"application/xhtml+xml", "text/html", "image/svg+xml", "application/x-dtbncx+xml",
           "application/smil+xml", "application/xml", "text/xml"}
_EMBEDS = {("img", "src"), ("image", "href"), ("object", "data")}
_LINKS = {("a", "href"), ("area", "href"), ("reference", "href"), ("content", "src")}
_CONTAINER = "META-INF/container.xml"
_MAX_DOC = 4 * 1024**2


def _text(z, name):
    if not name or name not in z.NameToInfo or z.getinfo(name).file_size > _MAX_DOC:
        raise ValueError("EPUB 排版文件缺失或过大，不能安全合页")
    return z.read(name).decode("utf-8-sig")


def _xml(z, name):
    text = _text(z, name)
    # 容许常见 XHTML / NCX 外部 DOCTYPE，禁止自定义实体和内部 DTD。
    if "\x00" in text or re.search(r"<!ENTITY|<!DOCTYPE[^>]*\[", text, re.I):
        raise ValueError("EPUB 包含不支持的 XML 声明")
    doc = minidom.parseString(text)
    if any(e.localName == "base" or e.hasAttribute("xml:base")
           for e in doc.getElementsByTagName("*")):
        doc.unlink()
        raise ValueError("EPUB 使用自定义基址，无法确认链接")
    return doc


def _children(node, name):
    return [e for e in node.childNodes if e.nodeType == e.ELEMENT_NODE and e.localName == name]


def _one(node, name):
    result = _children(node, name)
    if len(result) != 1:
        raise ValueError("EPUB 缺少唯一的 " + name)
    return result[0]


def _package(z):
    with _xml(z, _CONTAINER) as container:
        entry = _one(_one(container.documentElement, "rootfiles"), "rootfile")
        return _target("", entry.getAttribute("full-path"))


def _manifest(opf, package):
    items, names = {}, {}
    for item in _children(_one(package, "manifest"), "item"):
        uid, uri = item.getAttribute("id"), item.getAttribute("href")
        name = _target(opf, uri)
        if not uid or uid in names or not name or name in items:
            raise ValueError("EPUB 清单的标识或路径无效或重复")
        items[name], names[uid] = item, name
    refs = {}
    order = []
    for ref in _children(_one(package, "spine"), "itemref"):
        name = names.get(ref.getAttribute("idref"))
        if not name or name in refs:
            raise ValueError("EPUB 书脊含重复或无效页面")
        refs[name] = ref
        if ref.getAttribute("linear").strip().lower() != "no":
            order.append(name)
    return items, refs, order


def _references(doc, name):
    for element in doc.getElementsByTagName("*"):
        tag = element.localName
        if tag == "script" or element.hasAttribute("srcset"):
            raise ValueError("EPUB 含动态脚本或候选图集，无法安全改写引用")
        for attr in element.attributes.values():
            if attr.localName in {"src", "href", "data", "poster", "background", "longdesc"}:
                target = _target(name, attr.value.strip())
                if target:
                    yield element, attr, target


def _css_urls(text, source):
    for link in re.findall(r"""url\(\s*['"]?([^'")]+)['"]?\s*\)""", text, re.I):
        yield _target(source, link.strip())


def _index(z, items, opf):
    # 逐份读取、立即释放 DOM。只保留引用关系和文件名，避免整卷 XML 同时驻留内存。
    parents, incoming = defaultdict(list), defaultdict(set)
    styles = set()
    remaining = 32 * 1024**2
    for name in z.namelist():
        if name in (opf, _CONTAINER):
            continue
        ext = posixpath.splitext(name)[1].lower()
        media = items[name].getAttribute("media-type").lower() if name in items else ""
        css = ext == ".css" or media == "text/css"
        if not css and ext not in _XML and media not in _MARKUP:
            continue
        remaining -= z.getinfo(name).file_size
        if remaining < 0:
            raise ValueError("EPUB 排版文件总量超出安全上限")
        if css:
            styles.update(_css_urls(_text(z, name), name))
            continue
        with _xml(z, name) as doc:
            seen = set()
            for e, a, target in _references(doc, name):
                incoming[target].add(name)
                if (e.localName, a.localName) in _EMBEDS and (e, target) not in seen:
                    parents[target].append(name)
                    seen.add((e, target))
            for e in doc.getElementsByTagName("*"):
                if e.localName == "style":
                    styles.update(_css_urls(_content(e), name))
                if e.hasAttribute("style"):
                    styles.update(_css_urls(e.getAttribute("style"), name))
    return parents, incoming, styles


def _chain(image, parents, items, refs, order):
    # 从实际图片反向找到唯一正文页，可能经过内嵌 SVG 或独立 SVG 文件。
    chain = [image]
    while True:
        name = chain[-1]
        if name not in items:
            raise ValueError("EPUB 图片或页面不在清单中")
        item = items[name]
        media = item.getAttribute("media-type").lower()
        if "nav" in item.getAttribute("properties").split() or media == "application/x-dtbncx+xml":
            raise ValueError(f"不能将导航文档本身作为漫画页处理，{name}")
        if item.hasAttribute("media-overlay"):
            raise ValueError(f"页面带有媒体叠加（media-overlay），无法安全改写，{name}")
        if item.hasAttribute("fallback") or item.hasAttribute("fallback-style"):
            raise ValueError(f"页面含替代内容（fallback），无法安全改写，{name}")
        if name == image and (posixpath.splitext(name)[1].lower() in _XML or media in _MARKUP
                              or (media and not media.startswith("image/"))):
            raise ValueError("EPUB 选中的条目不是普通图片")
        users = parents.get(name, [])
        if name in refs:
            if users or name not in order:
                raise ValueError("EPUB 图片重复使用或不在正文中")
            return chain
        if len(users) != 1 or users[0] in chain or len(chain) >= 3:
            raise ValueError("EPUB 图片缺少唯一的正文引用或被多处使用")
        chain.append(users[0])


def _content(node):
    return "".join(n.data for n in node.childNodes if n.nodeType in (n.TEXT_NODE, n.CDATA_SECTION_NODE))


def _style(text, dims):
    if re.search(r"\b(?:transform|rotate|clip-path|background-image)\s*:", text, re.I):
        raise ValueError("EPUB 页面样式包含图层或变换，不能安全合页")
    # 限定在属性开头，不能误改 line-height、border-width 等。
    return re.sub(r"((?:^|[;{])\s*(?:(?:min|max)-)?(width|height)\s*:\s*)\d+(?:\.\d+)?px\b",
                  lambda m: m[1] + dims[m[2].lower()] + "px", text, flags=re.I)


def _dimensions(e, width, height):
    dims = {"width": str(width), "height": str(height)}
    if e.localName == "meta" and e.getAttribute("name").lower() == "viewport":
        value = re.sub(r"\b(width|height)\s*=\s*\d+(?:\.\d+)?(?:px)?\b",
                       lambda m: m[1] + "=" + dims[m[1].lower()], e.getAttribute("content"), flags=re.I)
        e.setAttribute("content", value)
    if e.localName == "svg":
        e.setAttribute("viewBox", f"0 0 {width} {height}")
    for key, new in dims.items():
        old = e.getAttribute(key).strip()
        if re.fullmatch(r"\d+(?:\.\d+)?(?:px)?", old):
            e.setAttribute(key, new + ("px" if old.endswith("px") else ""))
        elif not old and e.localName == "image":
            e.setAttribute(key, new)
    if e.hasAttribute("style"):
        e.setAttribute("style", _style(e.getAttribute("style"), dims))
    if e.localName == "style":
        for child in e.childNodes:
            if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
                child.data = _style(child.data, dims)
    if e.hasAttribute("kmoetag"):
        e.setAttribute("kmoetag", "rotate:0")


def _page(doc, name, target, width, height):
    root = doc.documentElement
    content = _one(root, "body") if root.localName == "html" else root
    visuals = []
    for e in [content, *content.getElementsByTagName("*")]:
        if e.localName == "nav":
            raise ValueError(f"页面包含导航目录，不能作为单图页处理，{name}")
        if (e.localName not in {"body", "div", "p", "span", "section", "main", "figure", "center",
                                "a", "br", "img", "svg", "image", "object", "g", "title", "desc"}
                or (_content(e).strip() and e.localName not in {"title", "desc"})
                or e.hasAttribute("transform") or e.hasAttribute("clip-path")
                or re.search(r"\b(?:transform|rotate|clip-path|background-image)\s*:", e.getAttribute("style"), re.I)):
            raise ValueError("EPUB 页面包含其他正文、图层或变换，不能安全合页")
        if e.localName in {"img", "image", "object"}:
            visuals.append(e)
        if e.localName in {"image", "svg"} and any(
                not re.fullmatch(r"0+(?:\.0+)?(?:px|%)?", e.getAttribute(k).strip())
                for k in ("x", "y") if e.hasAttribute(k)):
            raise ValueError("EPUB 使用偏移或裁切图片，无法安全合页")
    if len(visuals) != 1 or {dest for e, a, dest in _references(doc, name)
                             if e is visuals[0] and (e.localName, a.localName) in _EMBEDS} != {target}:
        raise ValueError("EPUB 需要每个正文页只含一幅图片")
    if width:
        for e in doc.getElementsByTagName("*"):
            _dimensions(e, width, height)


def _redirect(doc, name, replacements):
    changed = False
    for e, attr, target in _references(doc, name):
        if target not in replacements:
            continue
        if (e.localName, attr.localName) not in _LINKS:
            raise ValueError("待移除页仍被其他资源引用，不能安全合页")
        # 已删除页的锚点不能原样复制到保留页。链接指向合页顶部，保留原有查询参数。
        path = posixpath.relpath(replacements[target], posixpath.dirname(name) or ".")
        query = urlsplit(attr.value).query
        attr.value = quote(path, safe="/-._~") + ("?" + query if query else "")
        changed = True
    return changed


def _move_cover(doc, opf, items, pairs, replacements):
    """保留侧封面沿用原标记。被移除的封面跨页合成后，封面身份随图片转移。"""
    covers = [name for name, item in items.items() if "cover-image" in item.getAttribute("properties").split()]
    names = {item.getAttribute("id"): name for name, item in items.items()}
    markers = set(covers)
    metadata = []
    for e in doc.getElementsByTagName("*"):
        if e.localName == "meta" and e.getAttribute("name").strip().lower() == "cover":
            name = names.get(e.getAttribute("content").strip())
            if name:
                markers.add(name)
                metadata.append((e, name))
        if e.localName == "reference" and e.getAttribute("type").strip().lower() == "cover":
            # guide 可以直接指向图片，也可以指向封面正文。链接统一交给 _redirect。
            target = _target(opf, e.getAttribute("href").strip())
            if target:
                markers.add(target)
    if not markers.intersection(replacements):
        return
    images = {name: before[0] for before, after, _, _ in pairs for name in before + after}
    if len(covers) > 1 or len({images.get(name, name) for name in markers}) != 1:
        raise ValueError("EPUB 存在互相冲突的封面标记，无法安全转移封面")
    for name in covers:
        if name in replacements:
            if not any(name == after[0] for _, after, _, _ in pairs):
                raise ValueError(f"待删除的封面标记不在图片上，无法安全转移，{name}")
            retained = items[images[name]]
            props = retained.getAttribute("properties").split()
            retained.setAttribute("properties", " ".join([*props, "cover-image"]))
    for meta, name in metadata:
        if name in replacements:
            meta.setAttribute("content", items[images[name]].getAttribute("id"))


def _orient_ref(ref, width, height, *, center):
    props = ref.getAttribute("properties").split()
    updated = []
    for prop in props:
        if center and prop in {"page-spread-left", "page-spread-right", "rendition:page-spread-left",
                               "rendition:page-spread-right"}:
            prop = "rendition:page-spread-center"
        if prop in {"rendition:orientation-portrait", "rendition:orientation-landscape"}:
            prop = "rendition:orientation-" + ("landscape" if width > height else "portrait")
        updated.append(prop)
    if updated == props:
        return False
    ref.setAttribute("properties", " ".join(dict.fromkeys(updated)))
    return True


def _edit_package(doc, opf, items, refs, pairs, replacements):
    _move_cover(doc, opf, items, pairs, replacements)
    removed = []
    for left, right, width, height in pairs:
        removed.append(refs[right[-1]])
        removed.extend(items[name] for name in right)
        _orient_ref(refs[left[-1]], width, height, center=True)
    deleted_ids = {e.getAttribute("id") for e in removed if e.hasAttribute("id")}
    for e in removed:
        e.parentNode.removeChild(e)
    for e in doc.getElementsByTagName("*"):
        for attr in e.attributes.values():
            value = attr.value.strip()
            if value in deleted_ids:
                if attr.localName in {"fallback", "fallback-style"}:
                    raise ValueError(f"其他资源将待删除的页面用作替代内容（fallback），{value}")
                if attr.localName == "media-overlay":
                    raise ValueError(f"媒体叠加（media-overlay）仍引用待删除的标识，{value}")
                if attr.localName in {"idref", "handler", "toc", "content"}:
                    raise ValueError("EPUB 的其他元数据仍引用待删除的标识")
            if attr.localName in {"refines", "href"} and value.startswith("#") and value[1:] in deleted_ids:
                raise ValueError("EPUB 的其他元数据仍引用待删除的标识")
    _redirect(doc, opf, replacements)


def _check_targets(archive, targets, sizes):
    check_epub(archive)
    if (not targets or len(set(targets)) != len(targets) or any(name not in archive.NameToInfo for name in targets)
            or any(type(v) is not int or v < 1 for size in sizes for v in size)
            or len(archive.infolist()) != len(archive.NameToInfo)):
        raise ValueError("EPUB 图片、目标尺寸或文件名不合法")


def resize_plan(z: ZipFile, name: str, w: int, h: int) -> dict[str, bytes]:
    """更新已拼接图片的实际显示尺寸，保留现有书脊位置、导航与图片引用。"""
    _check_targets(z, (name,), [(w, h)])
    try:
        opf = _package(z)
        with _xml(z, opf) as doc:
            items, refs, order = _manifest(opf, doc.documentElement)
            parents, _, styles = _index(z, items, opf)
            chain = _chain(name, parents, items, refs, order)
            if styles.intersection(chain):
                raise ValueError("EPUB 样式表引用了待去白边的页面")
            edits = {}
            if _orient_ref(refs[chain[-1]], w, h, center=False):
                edits[opf] = doc.toxml(encoding="utf-8")
            for wrapper, target in zip(chain[1:], chain):
                with _xml(z, wrapper) as page:
                    _page(page, wrapper, target, w, h)
                    edits[wrapper] = page.toxml(encoding="utf-8")
            return edits
    except (ExpatError, UnicodeError, RecursionError, LookupError) as exc:
        raise ValueError("EPUB 排版文件无法安全解析，已取消去白边") from exc


def epub_plan(archive: ZipFile, first: str, second: str, width: int, height: int) -> tuple[dict[str, bytes], set[str]]:
    """first/second 必须按书脊阅读顺序传入。保留 first，图片编码由调用方写入。"""
    return epub_join_plan(archive, [(first, second, width, height)])


def epub_join_plan(archive, joins):
    """以原书脊为准一次处理多对相邻页。共享的目录、导航和正文链接只改写一次。"""
    targets = [name for first, second, _, _ in joins for name in (first, second)]
    _check_targets(archive, targets, [(w, h) for _, _, w, h in joins])
    try:
        opf = _package(archive)
        with _xml(archive, opf) as doc:
            items, refs, order = _manifest(opf, doc.documentElement)
            parents, incoming, styles = _index(archive, items, opf)
            used, pairs, kept, replacements = set(), [], {}, {}
            for first, second, width, height in joins:
                before = _chain(first, parents, items, refs, order)
                after = _chain(second, parents, items, refs, order)
                if order.index(after[-1]) != order.index(before[-1]) + 1:
                    raise ValueError(f"请按 EPUB 正文阅读顺序选择相邻两页，{first}、{second}")
                if used.intersection(before + after) or styles.intersection(before + after):
                    raise ValueError(f"EPUB 页面重复使用或被样式表引用，{first}、{second}")
                used.update(before + after)
                pairs.append((before, after, width, height))
                # 两页可以使用不同的包装层。目录链接到正文，图片链接到保留的图片。
                replacements.update(dict.fromkeys(after, before[-1]))
                if len(after) > 1:
                    replacements[second] = first
                for name, target in zip(after[1:], after):
                    with _xml(archive, name) as page:
                        _page(page, name, target, None, None)
                for name, target in zip(before[1:], before):
                    kept[name] = (target, width, height)
            _edit_package(doc, opf, items, refs, pairs, replacements)
            edits = {opf: doc.toxml(encoding="utf-8")}
            sources = set(kept).union(*(incoming[name] for name in replacements))
            for name in sources.difference(replacements):
                with _xml(archive, name) as page:
                    if name in kept:
                        _page(page, name, *kept[name])
                    if _redirect(page, name, replacements) or name in kept:
                        edits[name] = page.toxml(encoding="utf-8")
            return edits, set(replacements)
    except (ExpatError, UnicodeError, RecursionError, LookupError) as exc:
        raise ValueError("EPUB 排版文件无法安全解析，已取消合页") from exc
