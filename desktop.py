"""漫画校正桌面程序。本机扫描和按需复核共用待处理列表，用户接受后才写回旋转。"""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from threading import Event
import time
import tkinter as tk
from tkinter import messagebox, ttk

from comicfix import HOME, LIBRARY, PROJECT
from comicfix import history, inbox_order, jobs, neighbors, precheck, spread, theme
from comicfix.ledger import Busy, Workspace, key, stamp
from comicfix.pages import PACKAGES
from comicfix.review_bridge import Bridge
from comicfix.viewer import page_names
from launcher import Window
from PIL import Image, ImageTk

MODES = {"待处理": "inbox", "已接受": "accepted", "不操作": "noop"}
TURNS = {0: "原向", 90: "右 90°", 180: "180°", 270: "左 90°"}
AI_STAGES = {"waiting": "等 AI 复核", "sending": "传输中", "in_flight": "AI 已取图"}
AI_TIMED = ("sending", "in_flight")
CHUNK = 1024


@lru_cache(maxsize=12)
def numbers(path, signature):
    # 拼接改变同一路径下的页数，缓存键必须包括书的版本。
    return {name: i for i, name in enumerate(page_names(path), 1)}


def pictures(workspace, row):
    def pair(source):
        if source.get("join_info"):
            earlier, later, result = history.join_comparison(source)
            return (later, earlier), result
        return history.comparison(source, original=True)

    with workspace.use() as db:
        source = history.preview_row(db, row)
        try:
            before, after = pair(source)
        except (OSError, ValueError):
            # 这一页读取期间，后台可能刚完成同书另一页的替换。
            updated = history.preview_row(db, row)
            if updated == source:
                raise
            source = updated
            before, after = pair(source)
    skip_number = source["action"] == "rejected_pair" or Path(source["path"]).suffix.lower() == ".epub"
    number = "" if skip_number else page_number(source)
    return before, after, number, source


def clockwise_label(angle):
    return f"右 {angle}°" if angle else "原向 0°"


def reading_rtl(row):
    return row.get("reading_rtl") != 0


def spread_label(row):
    if row.get("accepted_at") or row.get("replaced_by"):
        return ""
    if pair := row.get("pair"):
        return "建议纵拼" if pair["vertical"] else "建议横拼"
    reason = row.get("review_reason") or ""
    if reason.startswith("检查拼接 · 可能横拼"):
        return "检查横拼"
    if reason.startswith("检查拼接 · 可能竖拼"):
        return "检查竖拼"
    if reason.startswith("检查拼接 · 横拼竖拼"):
        return "检查横竖拼"
    if reason.startswith("检查拼接") or row.get("layout_only"):
        return "检查拼接"
    return ""


def join_check(row):
    """单页复核只指出可疑边缘，没有指定要配对的邻页。"""
    if not row or row.get("pair") or Path(row.get("path", "")).suffix.lower() not in PACKAGES:
        return ""
    return spread_label(row)


def direction_check(row):
    return bool(row and row.get("action") == "question" and not row.get("pair") and not row.get("accepted_at")
                and row.get("review_stage") == "manual" and row.get("review_reason") and not row["guess"]
                and not row["review_reason"].startswith("无法核验") and not join_check(row))


def check_axis(label, delta):
    # 检查方向相对复核时的图片。中图试转四分之一圈，横纵接缝也会互换。
    vertical = {"检查横拼": False, "检查竖拼": True}.get(label)
    return None if vertical is None else vertical ^ bool(delta % 180)


def single_action(row, delta):
    if join_check(row):
        return "不拼接·" + ("接受转向" if delta else "保留现状" if row["total"] else "保留原向")
    if direction_check(row):
        return "接受转向" if delta else "保留原向"
    return "接受"


def review_evidence(row):
    # 结构化提示已体现在标题和操作里，理由只保留画面依据。
    reason = row.get("review_reason") or ""
    if reason.startswith("检查拼接 · "):
        reason = reason.removeprefix("检查拼接 · ")
        for prefix in (*precheck.JOINS.values(), *precheck.LAYOUTS.values()):
            reason = reason.removeprefix(prefix + "，")
    return reason


def trim_widths(trim, seam=None):
    """两侧裁量之和恒定。斜边的实际裁量随位置变化。"""
    shift = max((band[2] for band in seam or ()), default=0)
    a, b = trim
    if shift:
        return f"{a}–{a + shift}", f"{b - shift}–{b}"
    return str(a), str(b)


def offset_label(vertical, offset):
    if vertical:
        movement = "下页左移" if offset < 0 else "下页右移"
    else:
        movement = "右页上移" if offset < 0 else "右页下移"
    return f"{movement} {abs(offset)} 像素"


def join_summary(row, *, detail=False):
    spec = json.loads(row["join_info"])
    trim = spec.get("trim", [0, 0])
    edge_color = "黑" if spec.get("black_edge") else "白"
    gap_color = "白" if spec.get("gap_color") == "white" else "黑"
    gap = spec.get("gap", 0)
    offset = spec.get("offset", 0)
    widths = trim_widths(trim, spec.get("seam"))
    lean = spec.get("lean", [0, 0])
    positions = ("上", "下") if spec["vertical"] else ("左", "右")
    parts = []
    for i, (where, name) in enumerate(zip(positions, spec["names"])):
        title = name if detail else Path(name).name
        item = f"{where} · 第 {spec['positions'][i]} 页 {title}  {clockwise_label(spec['angles'][i])}"
        if detail:
            w, h = spec["sizes"][i]
            item += f"  ({w} × {h})"
            if trim[i] or spec.get("seam"):
                edge = (("下", "上") if spec["vertical"] else ("右", "左"))[i]
                item += f"  ·  旋转后去除{edge}边 {widths[i]} 像素"
            if lean[i]:
                item += f"  ·  按画面斜边摆正 {abs(lean[i])} 像素"
        parts.append(item)
    w, h = spec["output_size"]
    if detail:
        parts.extend(("", f"拼接结果    {spec['retained']}  ({w} × {h})"))
        if "tuning" in spec:
            if "trim" in spec["tuning"]:
                auto, final = ("、".join(f"{where} {n}" for where, n in zip(positions, spec["tuning"]["trim"][k]))
                               for k in ("auto", "final"))
                parts.append(f"裁边    自动建议 {auto} 像素 → 手调 {final} 像素")
            for key, label in (("spacing", "间距"), ("offset", "位移")):
                item = spec["tuning"][key]
                value = f"自动建议 {item['auto']} 像素"
                if item["manual"]:
                    value += f" → 手调 {item['final']} 像素"
                parts.append(f"{label}    {value}")
        parts.extend(("", "两个原页预览由合并图拆分并反向旋转，仅在窗口内显示。"))
        if spec.get("seam"):
            parts.append(f"沿斜边分段拼接，两页合计去除 {sum(trim)} 像素。")
        if any(lean):
            parts.append("摆正只逐行平移像素、不缩放，拆分预览时已移回，挤掉的白纸补白。")
        if any(trim):
            parts.append(f"预览会在已去除的边缘补回{edge_color}色，不能恢复原像素。")
        if gap:
            parts.append(f"接缝新增{gap_color}色间距 {gap} 像素，拆分预览时已移除。")
        if offset:
            parts.append(f"拼接时{offset_label(spec['vertical'], offset)}，拆分时按原页位置取图。")
        return "\n".join(parts)
    change = f"    ·    接缝已去{edge_color}边 {sum(trim)} 像素" if any(trim) else ""
    if gap:
        change += f"    ·    接缝新增{gap_color}色间距 {gap} 像素"
    if offset:
        change += f"    ·    {offset_label(spec['vertical'], offset)}"
    return "    |    ".join(parts) + f"    →    {w} × {h}" + change


def page_number(row):
    try:
        sequence = numbers(Path(row["path"]), row["current_stamp"])
        return f"第 {sequence[row['name']]} / {len(sequence)} 张"
    except Exception:
        return ""


def pair_page_names(row):
    """列表按正文顺序显示两页。完整成员名见各自的预览标题。"""
    a, b = Path(row["name"]), Path(row["partner"])
    if a.suffix.lower() == b.suffix.lower():
        if a.stem.isdecimal() and b.stem.isdecimal():
            return f"{a.stem} / {b.stem}"
        if len(a.name) + len(b.name) > 10:
            return f"{a.stem} / {b.stem}"
    return f"{a.name} / {b.name}"


def record_labels(row):
    book = Path(row["path"]).name
    if row["action"] == "queued_turn":
        state = "写回失败" if row["error"] is not None else "待写回"
        return (book, Path(row["name"]).name, state, TURNS[row["angle"]]), "question"
    if row["action"] == "rejected_pair":
        return (book, pair_page_names(row), "不拼接", "—"), "done"
    question = row["action"] == "question"
    tag = ("old" if row["replaced_by"] else "done" if row["accepted_at"] else
           "question" if question else
           "repaired" if row["action"] == "manual" else "auto")
    rotation = (TURNS.get(row["single_turns"].get(row["name"]), spread_label(row)) if row.get("pair") else
                ("纵向拼接" if json.loads(row["join_info"])["vertical"] else "横向拼接")
                if row.get("join_info") else
                "已恢复" if row["action"] == "manual" and not row["total"] else
                "—" if direction_check(row) or (join_check(row) and not row.get("guess")) else
                TURNS[row["guess"] if question else row["total"]])
    state = ("已合入" if row.get("absorbed") else "已替代" if row["replaced_by"] else
             ("已保留" if question else "已接受") if row["accepted_at"] else
             AI_STAGES.get(row.get("review_stage"), "待处理") if row.get("pair") else
             "方向待确认" if direction_check(row) else
             AI_STAGES.get(row.get("review_stage")) or join_check(row) or
             ("待处理" if question else "已写回"))
    return (book, Path(row["name"]).name, state, rotation), tag


def job_counts(db):
    queued, failed, error = jobs.status(db)
    return queued, failed, error, jobs.failed_joins(db), jobs.deferred_count(db) if queued else 0


def history_task(workspace, mode, search, limit, action=None,
                 edit_id=None, angle=None, focus=None, wake=None, *, join_spec=None, neighbor=None, turn_row=None,
                 anchor=None, rejected=None):
    if action == "reopen_rejected":
        # 先取书锁并核对现书，再进登记库刷新列表，避免与后台写回反向拿锁。
        history.reopen_rejected(workspace, rejected)
    elif action == "change_turn":
        jobs.change_turn(workspace, *neighbor, angle)
        wake()
    # 保存操作只需短暂持有数据库锁。耗时的整本复制和校验交给写回线程。
    with workspace.use() as db, db.guard:
        if action in ("join", "trim"):
            if action == "join" and neighbor:
                path, center = neighbor
                jobs.enqueue_neighbor_join(db, path, center, join_spec)
            else:
                enqueue = jobs.enqueue_trim if action == "trim" else jobs.enqueue_join
                enqueue(db, edit_id, join_spec)
            wake()
        elif action == "pair_turn":
            jobs.enqueue_pair_turn(db, turn_row, angle)
            wake()
        elif action == "neighbor_turn":
            jobs.enqueue_neighbor_turn(db, *neighbor, angle)
            wake()
        elif action in ("repair", "confirm"):
            jobs.enqueue(db, edit_id, angle, accept_after=action == "confirm")
            wake()
        elif action == "accept":
            history.accept(db, edit_id)
        elif action == "dismiss_pair":
            history.dismiss_pair(db, edit_id)
        elif action == "undo":
            history.accept(db, edit_id, False)
        if mode == "inbox":
            rows, total = history.inbox(db, search, limit, focus, anchor)
            full = pending = history.count(db, "inbox") if search.strip() else total
        elif mode == "accepted":
            pending = history.count(db, "inbox")
            rows, total, full = history.accepted_page(db, search, limit, focus)
        else:
            pending = history.count(db, "inbox")
            full = history.count(db, mode)
            total = history.count(db, mode, search) if search.strip() else full
            if focus is not None and total > limit:
                limit = max(limit, history.position(db, focus, mode, search) + 1)
            rows = history.records(db, mode, search, limit, 0)
        return rows, total, pending, full, job_counts(db), precheck.waiting(db)


class Zoom:
    def __init__(self, root, image, label):
        self.original = image
        win = tk.Toplevel(root)
        theme.window(win)
        win.title(label + "    ·    滚轮缩放    拖动平移    Esc 关闭")
        win.geometry(f"{int(root.winfo_screenwidth() * .82)}x{int(root.winfo_screenheight() * .82)}")
        self.canvas = tk.Canvas(win, bg=theme.CANVAS, highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        win.bind("<Escape>", lambda e: win.destroy())
        self.canvas.bind("<ButtonPress-1>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<B1-Motion>", lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))
        self.canvas.bind("<MouseWheel>", self.wheel)
        win.update_idletasks()
        self.scale = min(self.canvas.winfo_width()/image.width, self.canvas.winfo_height()/image.height)
        self.draw(.5, .5)
        win.focus_set()

    def draw(self, x, y):
        c = self.canvas
        w, h = (max(1, round(v*self.scale)) for v in self.original.size)
        self.photo = ImageTk.PhotoImage(self.original.resize((w, h), Image.Resampling.BILINEAR))
        c.delete("all")
        cw, ch = c.winfo_width(), c.winfo_height()
        w, h = max(cw, w), max(ch, h)
        c.create_image(w/2, h/2, image=self.photo)
        c.configure(scrollregion=(0, 0, w, h))
        c.xview_moveto(x - cw/2/w)
        c.yview_moveto(y - ch/2/h)

    def wheel(self, event):
        self.scale = min(3, max(.1, self.scale * (1.25 if event.delta > 0 else .8)))
        self.draw(sum(self.canvas.xview())/2, sum(self.canvas.yview())/2)


def fit_picture(canvas, image, *, dim=False):
    w, h = canvas.winfo_width(), canvas.winfo_height()
    ratio = min(max(1, w-14)/image.width, max(1, h-14)/image.height)
    size = tuple(max(1, round(x*ratio)) for x in image.size)
    shown = image.resize(size, Image.Resampling.LANCZOS)
    if dim:
        shown = shown.point(lambda v: v * 2 // 5)
    photo = ImageTk.PhotoImage(shown, master=canvas)
    canvas.create_image(w/2, h/2, image=photo)
    return photo


def book_preview(pool, workspace, path, read, *args, release=False):
    """在独立预览线程等书锁。换页、放弃预览和关闭窗口都可以取消等待。

    release 表示 read 读完原书会调用 loaded 提前还锁，之后的计算不挡同书的写回和其他预览。
    """
    result = Future()
    result.blocked = False  # 书锁被写回、扫描或其他读取占着，供窗口说明在等什么。
    lock = workspace.book(path)

    def run():
        while not result.cancelled():
            if not lock.acquire(timeout=.15):
                result.blocked = True
                continue
            held = True

            def loaded():
                nonlocal held
                if held:
                    held = False
                    lock.release()

            try:
                if result.set_running_or_notify_cancel():
                    result.set_result(read(*args, **({"loaded": loaded} if release else {})))
            except Exception as exc:
                result.set_exception(exc)
            finally:
                loaded()
            return

    pool.submit(run)
    return result


def finished(future):
    """已经算出结果，可以直接显示。"""
    return future.done() and not future.cancelled() and future.exception() is None


class JoinPreviews:
    """一次三页对照里算过的拼接。两页、朝向、位置和指定裁量都相同时只算一次，来回切换直接取用。"""
    LIMIT = 4
    TRIMMED = 2

    def __init__(self, pool, ahead_pool, workspace, path):
        self.pool, self.ahead_pool, self.workspace, self.path = pool, ahead_pool, workspace, path
        self.futures = {}

    def __call__(self, spec, *, ahead=False):
        trim = tuple(spec["trim"]) if "trim" in spec else None
        key = trim, tuple(spec["names"]), tuple(spec["angles"]), bool(spec["vertical"]), spec["stamp"]
        future = self.futures.pop(key, None)
        if future and not ahead:
            # 提前计算还在排队就撤下来，改为立即开始。已经开始或算完的不受影响。
            future.cancel()
        if future is None or future.done() and not finished(future):
            future = book_preview(self.ahead_pool if ahead else self.pool, self.workspace, self.path,
                                  spread.preview_join, self.path, spec, release=True)
        self.futures[key] = future
        # 手动裁量每停一次就多一份结果。分开计数，免得把自动结果挤掉。
        kept = [k for k in self.futures if (k[0] is None) == (trim is None)]
        if len(kept) > (self.LIMIT if trim is None else self.TRIMMED):
            del self.futures[kept[0]]
        return self.recheck(future, spec["stamp"]) if finished(future) and not ahead else future

    def recheck(self, future, signature):
        """算好的画面马上可用，但原书可能已被改写。核对版本要访问书库所在的网络盘，放在后台。"""
        def check():
            if stamp(self.path) != signature:
                raise spread.BookChanged("原书已变化，请重新打开前后页")
            return future.result()

        checked = self.pool.submit(check)
        checked.image = future.result()[0]
        return checked


def load_neighbors(workspace, path, name, signature):
    if stamp(path) != signature:
        raise ValueError("书已变更，请刷新后重新打开前后页")
    # 解码前一次取出本书的队列和方向记录。解码时窗口可能关闭，之后不能重新打开登记库。
    with workspace.use() as db, db.guard:
        pk = key(path)
        queue = db.conn.execute("""
            SELECT q.name, q.partner, q.join_info, q.error,
                   CASE WHEN q.angle=0 THEN (360-e.total)%360 ELSE q.angle END AS delta
            FROM repair_queue q LEFT JOIN edits e ON e.id=q.edit_id WHERE q.path_key=?""",
                                (pk,)).fetchall()
        turns = dict(db.conn.execute("""
            SELECT name, CASE WHEN confirmed_at IS NULL AND spread_edit IS NULL THEN suggestion ELSE 0 END
            FROM questions WHERE path_key=? AND pair_info IS NULL
            UNION ALL SELECT name,0 FROM edits WHERE path_key=? AND replaced_by IS NULL
            """, (pk, pk)))
    options = {"version": signature} if path.suffix.lower() == ".epub" or queue else {}
    if queue:
        options["queue"] = queue
    pages = neighbors.read_neighbors(path, name, details=True, **options)
    if stamp(path) != signature:
        raise ValueError("书已变更，请刷新后重新打开前后页")
    # 邻页仍按现书展示。已复核或改过的页不再提示可能过时的书内标记。
    notes = tuple(note if n not in turns else f"单页建议{TURNS[turns[n]]}" if turns[n] else ""
                  for n, note in zip(pages.names, pages.turn_notes))
    return replace(pages, turn_notes=notes)


def trim_result(trim, vertical, seam=None, *, label="接缝去白边"):
    first, second = ("上", "下") if vertical else ("左", "右")
    a, b = trim_widths(trim, seam)
    return f"{label}   ·   {first}页 {a} 像素，{second}页 {b} 像素"


def _popup_workarea(parent):
    """取得父窗口所在屏幕的工作区，坐标可为负，排除任意一侧的任务栏。"""
    if os.name == "nt":
        from ctypes import wintypes as wt

        class MonitorInfo(ctypes.Structure):
            _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT),
                        ("work", wt.RECT), ("flags", wt.DWORD)]

        try:
            user = ctypes.windll.user32
            user.MonitorFromWindow.restype = wt.HMONITOR
            hwnd = wt.HWND(int(parent.wm_frame(), 0))
            monitor = user.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
            info = MonitorInfo(ctypes.sizeof(MonitorInfo))
            if monitor and user.GetMonitorInfoW(wt.HMONITOR(monitor), ctypes.byref(info)):
                r = info.work
                return r.left, r.top, r.right, r.bottom
        except (AttributeError, OSError, ValueError, tk.TclError):
            pass
    return 0, 0, parent.winfo_screenwidth(), parent.winfo_screenheight()


def _fit_popup(win, *, opening=False, trim=False):
    """初次相对父窗口居中，切换预览只纠正超出工作区的部分。"""
    if not opening and (not win.winfo_ismapped() or win.state() != "normal"):
        return
    left, top, right, bottom = _popup_workarea(win.master)
    ref = win.master if opening else win
    scale = max(1, win.winfo_fpixels("1i") / 96)
    gap = round(8 * scale)
    # Tk 的坐标指向窗口外框，宽高却是客户区。按实际边框和标题栏留出空间。
    border = ref.winfo_rootx() - ref.winfo_x()
    title = ref.winfo_rooty() - ref.winfo_y()
    if border <= 0 or title <= 0:
        border, title = gap, round(35 * scale)
    x0, y0 = left + gap, top + gap
    max_w = max(1, right - left - 2 * gap - 2 * border)
    max_h = max(1, bottom - top - 2 * gap - title - border)
    min_w = min(max_w, 750 if trim else 850)
    min_h = min(max_h, 430 if trim else 455)
    win.minsize(min_w, min_h)
    x, y = ref.winfo_x(), ref.winfo_y()
    w, h = ref.winfo_width(), ref.winfo_height()
    if opening:
        width = max(min_w, int(max_w * (.83 if trim else .92)))
        height = max(min_h, int(max_h * (.82 if trim else .84)))
        x += (w - width) // 2
        y += (h - height) // 2
    else:
        width, height = min(max_w, max(min_w, w)), min(max_h, max(min_h, h))
    x = max(x0, min(x, x0 + max_w - width))
    y = max(y0, min(y, y0 + max_h - height))
    # 保留显式的 + 号，令 Tk 将负坐标理解为虚拟桌面绝对位置。
    win.geometry(f"{width}x{height}+{x}+{y}")


class PageComparison:
    """待处理和历史弹窗共用。下标始终是上、当、下，阅读方向只改变布局。"""
    PAGES = ("上一页", "当前页", "下一页")
    REALIGN_DELAY = 500  # 连续调裁边时不逐次重算，停手后才开始。
    JOIN_STATES = {
        "busy": ("正在计算拼接…", theme.AMBER, theme.NOTICE),
        "blocked": ("等本书空闲再计算…", theme.AMBER, theme.NOTICE),
        "realign": ("正在重新对齐…", theme.AMBER, theme.NOTICE),
        "done": ("✓ 已算完，可手动调整", theme.TEXT, theme.DONE),
        "unaligned": ("没能重新对齐", theme.AMBER, theme.NOTICE),
        "failed": ("没算出来，按原边拼接", theme.AMBER, theme.NOTICE),
        "refused": ("图太大，不能拼接", theme.AMBER, theme.NOTICE),
        "stale": ("本书已更新，预览作废", theme.AMBER, theme.NOTICE),
    }

    def __init__(self, win, *, order_host=None, on_order=None):
        self.win = win
        self.inline = order_host is not None
        self.on_order = on_order
        self.enabled = False
        self.future = self.submit = self.detect = None
        self.detection = self.detection_poll = None
        self.computing = False
        self.join_state = self.progress = None
        self.spacing_choice = self.spacing_views = None
        self.trim_enabled = True
        self.uncut_view = None
        self.offset_choice = None
        self.trim_choice = None  # 手动指定的两侧裁量，None 按自动结果。
        self.trim, self.trim_limits = [0, 0], [0, 0]
        self.aligned = self.entry_valid = True
        self.spacing_valid = True
        self.images = [None] * 3
        self.angles = [0] * 3
        self.messages = [""] * 3
        self.canvases, self.photos, self.headers, self.turns = [], {}, [], []
        self.rotate_buttons = []
        self.labels = list(self.PAGES)
        self.join_buttons = {}
        self.rtl = True
        self.pages = self.spread = self.spec = None
        self.spread_angle = 0
        self.redraw = self.poll_id = None

        self.panes = panes = ttk.Frame(win)
        panes.pack(fill="both", expand=True)
        self.stacked = False
        panes.bind("<Configure>", self.layout_joins)
        panes.rowconfigure(1, weight=1)
        padding = (3, 2) if self.inline else (8, 6)
        for i in range(3):
            panes.columnconfigure(i, weight=1, uniform="pages")
            header = ttk.Label(panes, width=1, anchor="center", padding=3 if self.inline else 6,
                               foreground=theme.ACCENT if i == 1 else theme.TEXT,
                               background=theme.TINT if i == 1 else theme.PANEL)
            self.headers.append(header)
            canvas = tk.Canvas(panes, bg=theme.CANVAS, width=1, height=1, highlightthickness=0)
            canvas.bind("<Configure>", self.resize)
            canvas.bind("<Button-1>", lambda e, n=i: self.zoom(n))
            self.canvases.append(canvas)
            actions = ttk.Frame(panes)
            self.turns.append(actions)
            actions.columnconfigure((0, 1), weight=1, uniform="turns")
            rotate = ttk.Button(actions, text="右转90°", width=0, padding=padding, command=lambda k=i: self.turn(k))
            rotate.grid(row=0, column=0, columnspan=2, sticky="ew", padx=1)
            self.rotate_buttons.append(rotate)
            if i != 1:
                for col, label in enumerate(("横向拼接", "纵向拼接")):
                    vertical = bool(col)
                    button = ttk.Button(actions, text=label, width=0, padding=padding,
                                        command=lambda k=i, v=vertical: self.preview(k, v))
                    self.join_buttons[i, vertical] = button
                    button.grid(row=1, column=col, sticky="ew", padx=1, pady=(4, 0))
        if not self.inline:
            order_host = ttk.Frame(panes, padding=(6, 6))
            order_host.grid(row=3, column=0, columnspan=3, sticky="ew")
            ttk.Button(order_host, text="关闭", width=0, command=self.close).pack(side="right")
            ttk.Label(order_host, text="阅读顺序").pack(side="left", padx=(0, 6))
        self.order_buttons = {}
        for rtl, label in ((True, "从右往左"), (False, "从左往右")):
            btn = ttk.Button(order_host, text=label, width=0, padding=padding,
                             command=lambda r=rtl: self.choose_order(r))
            btn.pack(side="left", padx=(0, 3))
            self.order_buttons[rtl] = btn
        self.make_preview()

    def show(self, current, angle, signature, future, submit, detect, *, trial=None):
        self.clear()
        self.trial = trial if future else None
        self.signature = signature
        self.submit, self.detect = submit, detect
        self.enabled = True
        self.images[1], self.angles[1] = current, angle
        self.future = future
        if future is None:
            self.messages[0] = self.messages[2] = "散图没有相邻页"
        else:
            self.messages = ["正在读取上一页…", "", "正在读取下一页…"]
            self.poll()
        self.resize()

    def clear(self):
        """换页时取消旧图和接缝的回调，正在执行的磁盘读取即使完成也不再显示。"""
        self.enabled = False
        self.cancel_detection()
        if self.future:
            self.future.cancel()
        self.future = self.submit = self.detect = None
        for callback in (self.redraw, self.poll_id):
            if callback:
                self.win.after_cancel(callback)
        self.redraw = self.poll_id = None
        if self.spread is not None:
            self.preview_pane.pack_forget()
            self.panes.pack(fill="both", expand=True)
        self.spread = self.spec = self.pages = self.trial = None
        self.spread_angle = 0
        self.images = [None] * 3
        self.angles = [0] * 3
        self.messages = [""] * 3
        self.photos.clear()
        self.spacing_choice = self.offset_choice = self.trim_choice = None
        for canvas in (*self.canvases, self.join_canvas):
            canvas.delete("all")
        self.confirm_button.configure(state="disabled")
        self.update_controls()

    def layout_joins(self, event=None):
        # 三栏等宽。窄屏或大字号时上下排，避免横拼和纵拼按钮的文字被截断。
        required = self.join_buttons[0, False].winfo_reqwidth()
        if self.inline:
            required = max(required, self.toggle_button.winfo_reqwidth(), self.rotate_buttons[1].winfo_reqwidth(),
                           self.side_accept[0].winfo_reqwidth())
        width = event.width if event else self.panes.winfo_width()
        stacked = width // 3 < 2 * (required + 2) + 3
        if self.stacked != stacked:
            self.stacked = stacked
            for (_, vertical), button in self.join_buttons.items():
                button.grid_configure(row=2 if stacked and vertical else 1,
                                      column=0 if stacked else int(vertical),
                                      columnspan=2 if stacked else 1)
            if self.inline:
                self.layout_center()

    def choose_order(self, rtl):
        self.arrange(rtl)
        if self.on_order:
            self.on_order(rtl)

    def arrange(self, rtl):
        self.rtl = rtl
        for active, button in self.order_buttons.items():
            button.configure(style="Primary.TButton" if rtl == active else "TButton")
        for i in range(3):
            column = 2 - i if rtl else i
            pad = (3 if column else 0, 0)
            self.headers[i].grid(row=0, column=column, sticky="ew", padx=pad)
            self.canvases[i].grid(row=1, column=column, sticky="nsew", padx=pad)
            self.turns[i].grid(row=2, column=column, sticky="new", padx=pad, pady=(4, 0))
        self.resize()

    def make_preview(self):
        self.preview_pane = frame = ttk.Frame(self.win)
        header = ttk.Frame(frame)
        # 算没算完固定显示在左上角。各状态等宽，切换时右边的标题不会跟着挪动。
        self.join_status = ttk.Label(header, width=19, anchor="center", padding=3 if self.inline else 7)
        self.join_status.pack(side="left")
        self.show_state("busy")
        self.preview_title = ttk.Label(header, width=1, anchor="center", padding=3 if self.inline else 7,
                                       foreground=theme.ACCENT, background=theme.TINT)
        self.preview_title.pack(side="left", fill="x", expand=True)
        self.join_canvas = tk.Canvas(frame, bg=theme.CANVAS, width=1, height=1,
                                     highlightthickness=0, cursor="hand2")
        self.join_canvas.bind("<Configure>", self.resize)
        self.join_canvas.bind("<Button-1>", lambda e: Zoom(
            self.win, self.spread, "拼接草图（还没算完）" if self.computing else "拼接预览"))
        padding = (3, 2) if self.inline else (8, 6)
        actions = ttk.Frame(frame, padding=(4, 2) if self.inline else (6, 5))
        actions.columnconfigure(3, weight=1)
        actions.bind("<Configure>", self.layout_preview)
        self.axis_buttons = {}
        for vertical, text in ((False, "横向拼接"), (True, "纵向拼接")):
            btn = ttk.Button(actions, text=text, width=0, padding=padding, command=lambda v=vertical: self.set_axis(v))
            btn.grid(row=0, column=int(vertical), padx=(0, 4))
            self.axis_buttons[vertical] = btn
        self.swap_button = ttk.Button(actions, width=0, padding=padding, command=self.swap)
        self.swap_button.grid(row=0, column=2, padx=(0, 4))
        self.option_row = row = ttk.Frame(actions)
        row.grid(row=0, column=3, sticky="ew")
        row.columnconfigure(1, weight=1)
        self.options = options = ttk.Frame(row)
        options.grid(row=0, column=0)
        ttk.Label(options, text="间距").pack(side="left", padx=4)
        self.spacing_minus = ttk.Button(options, text="−", width=2, padding=padding,
                                        command=lambda: self.adjust_spacing(-1))
        self.spacing_minus.pack(side="left")
        self.spacing_text = tk.StringVar(master=self.win)
        self.spacing_entry = ttk.Entry(options, textvariable=self.spacing_text, width=5, justify="center")
        self.spacing_entry.pack(side="left", padx=2)
        self.spacing_entry.configure(validate="key",
                                     validatecommand=(self.spacing_entry.register(self.edit_spacing), "%P"))
        self.spacing_plus = ttk.Button(options, text="+", width=2, padding=padding,
                                       command=lambda: self.adjust_spacing(1))
        self.spacing_plus.pack(side="left")
        self.offset_page = ttk.Label(options, text="右页")
        self.offset_page.pack(side="left", padx=(10, 4))
        # 箭头换向后字宽不同，固定按钮宽度，横拼放得下时切到竖拼也放得下。
        self.offset_minus = ttk.Button(options, text="↑", width=2, padding=(3, 2), command=lambda: self.adjust_offset(-1))
        self.offset_minus.pack(side="left")
        self.offset_text = tk.StringVar(master=self.win)
        self.offset_entry = ttk.Entry(options, textvariable=self.offset_text, width=4, justify="center")
        self.offset_entry.pack(side="left", padx=2)
        self.offset_entry.configure(validate="key",
                                    validatecommand=(self.offset_entry.register(self.edit_offset), "%P"))
        self.offset_plus = ttk.Button(options, text="↓", width=2, padding=(3, 2), command=lambda: self.adjust_offset(1))
        self.offset_plus.pack(side="left")
        self.trim_auto = ttk.Button(options, text="自动", width=0, padding=padding, command=self.reset_spacing)
        self.trim_auto.pack(side="left", padx=(6, 0))
        self.trim_status = ttk.Label(row, width=32, anchor="e", foreground=theme.ACCENT)
        self.trim_status.grid(row=0, column=1, sticky="ew", padx=4)
        footer = ttk.Frame(frame, padding=(4, 2) if self.inline else (6, 3, 6, 7))
        footer.columnconfigure(5, weight=1)
        footer.bind("<Configure>", self.layout_footer)
        self.discard_button = ttk.Button(footer, text="放弃", width=0, padding=padding, command=self.back)
        self.discard_button.grid(row=1, column=0)
        self.confirm_button = ttk.Button(footer, text="接受拼接", width=0, style="Primary.TButton",
                                         padding=padding, command=self.confirm)
        self.confirm_button.grid(row=1, column=1, padx=(4, 0))
        self.rotate_spread_button = ttk.Button(footer, text="整图右转90°", width=0, padding=padding,
                                               command=self.rotate_spread)
        self.rotate_spread_button.grid(row=1, column=2, padx=(8, 0))
        self.trim_toggle = ttk.Button(footer, text="关闭裁边", width=0, padding=padding, command=self.toggle_trim)
        self.trim_toggle.grid(row=1, column=3, padx=(6, 0))
        self.trim_box = box = ttk.Frame(footer)
        self.trim_above = None
        self.trim_names, self.trim_texts, self.trim_controls = [], [], []
        for side in range(2):
            name = ttk.Label(box, text="右页裁" if side else "左页裁")
            name.pack(side="left", padx=(10 if side else 4, 4))
            text = tk.StringVar(master=self.win)
            # Tab 按创建顺序走，与显示的「− 数字框 +」一致。
            minus = ttk.Button(box, text="−", width=2, padding=padding, command=lambda k=side: self.adjust_trim(k, -1))
            entry = ttk.Entry(box, textvariable=text, width=4, justify="center")
            plus = ttk.Button(box, text="+", width=2, padding=padding, command=lambda k=side: self.adjust_trim(k, 1))
            entry.configure(validate="key", validatecommand=(
                entry.register(lambda value, k=side: self.edit_trim(k, value)), "%P"))
            for event, step in (("<Up>", 1), ("<Down>", -1), ("<Shift-Up>", 10), ("<Shift-Down>", -10)):
                entry.bind(event, lambda e, k=side, n=step: self.adjust_trim(k, n))
            minus.pack(side="left")
            entry.pack(side="left", padx=2)
            plus.pack(side="left")
            self.trim_names.append(name)
            self.trim_texts.append(text)
            self.trim_controls.append((minus, entry, plus))
        self.spacing_hint = ttk.Label(footer, width=1, anchor="center", foreground=theme.AMBER)
        self.spacing_hint.grid(row=1, column=5, sticky="ew", padx=4)
        # pack 先为操作区留位置，再让图像使用剩余高度。
        footer.pack(side="bottom", fill="x")
        actions.pack(side="bottom", fill="x")
        header.pack(fill="x")
        self.join_canvas.pack(fill="both", expand=True)

    def layout_preview(self, event):
        buttons = (*self.axis_buttons.values(), self.swap_button)
        options, status = self.options.winfo_reqwidth(), self.trim_status.winfo_reqwidth()
        if event.width < sum(b.winfo_reqwidth() + 4 for b in buttons) + options + status + 20:
            self.option_row.grid_configure(row=1, column=0, columnspan=4)
        else:
            self.option_row.grid_configure(row=0, column=3, columnspan=1)
        # 状态里有两侧裁量和可输入的范围，剩下的位置放不下大半句时另起一行，不能被挤没。
        if event.width < options + .75 * status:
            self.trim_status.grid_configure(row=1, column=0, columnspan=2)
            self.trim_status.configure(anchor="w")
        else:
            self.trim_status.grid_configure(row=0, column=1, columnspan=1)
            self.trim_status.configure(anchor="e")

    def layout_footer(self, event):
        # 两侧裁量与按钮同排后，说明文字还要有两个按钮宽的位置，否则另起一行。
        buttons = self.discard_button, self.confirm_button, self.rotate_spread_button, self.trim_toggle
        width = sum(b.winfo_reqwidth() + 8 for b in buttons) + self.trim_box.winfo_reqwidth()
        above = event.width < width + 2 * self.trim_toggle.winfo_reqwidth()
        if above == self.trim_above:
            return
        self.trim_above = above
        # 叠放次序就是 Tab 次序，换行时一并调整，保持从上到下、从左到右。
        if above:
            self.trim_box.grid(row=0, column=0, columnspan=6, sticky="w", pady=(0, 3), padx=0)
            self.trim_box.lower(self.discard_button)
        else:
            self.trim_box.grid(row=1, column=4, columnspan=1, sticky="w", pady=0, padx=(6, 0))
            self.trim_box.lift(self.trim_toggle)

    def resize(self, event=None, *, delay=60):
        if self.redraw:
            self.win.after_cancel(self.redraw)
        self.update_controls()
        self.redraw = self.win.after(delay, self.draw)

    def page_title(self, i):
        return self.PAGES[i] + "  ·  " + clockwise_label(self.angles[i])

    def reserved(self, i):
        return self.pages and self.pages.reserved[i]

    def can_turn(self, i):
        return not self.reserved(i)

    def update_controls(self):
        available = self.enabled and self.spread is None
        for i, title in enumerate(self.PAGES):
            if self.images[i]:
                title = self.page_title(i) if self.can_turn(i) else f"{title}  ·  {self.reserved(i)}"
                if self.pages:
                    title += "  ·  " + Path(self.pages.names[i]).name
            self.labels[i] = title
            self.headers[i].configure(text=title)
            rotate = available and self.images[i] and self.can_turn(i)
            self.rotate_buttons[i].configure(state="normal" if rotate else "disabled")
        for (i, _), button in self.join_buttons.items():
            can_join = available and self.images[i] and self.submit and not (self.reserved(1) or self.reserved(i))
            button.configure(state="normal" if can_join else "disabled")
        for button in self.order_buttons.values():
            button.configure(state="normal" if available else "disabled")
        for button in (*self.axis_buttons.values(), self.swap_button,
                       self.rotate_spread_button, self.discard_button):
            button.configure(state="normal" if self.enabled and self.spread else "disabled")
        if self.join_state == "done":
            # 安全停止期间全部按钮禁用，不能仍说可以调整。
            self.join_status.configure(text=self.JOIN_STATES["done"][0] if self.enabled else "✓ 已算完，暂不能调整")
        adjustable = self.enabled and self.spacing_views
        self.trim_toggle.configure(text="关闭裁边" if self.trimming else "开启裁边",
                                   state="normal" if adjustable and self.trimmable else "disabled")
        for (minus, entry, plus), cut, limit in zip(self.trim_controls, self.trim, self.trim_limits):
            entry.configure(state="normal" if self.can_trim else "disabled")
            minus.configure(state="normal" if self.can_trim and cut > 0 else "disabled")
            plus.configure(state="normal" if self.can_trim and cut < limit else "disabled")
        self.spacing_entry.configure(state="normal" if adjustable else "disabled")
        self.spacing_minus.configure(state="normal" if adjustable and self.spacing > self.spacing_min else "disabled")
        self.spacing_plus.configure(state="normal" if adjustable and self.spacing < spread.MAX_GAP else "disabled")
        movable = adjustable and self.can_offset
        self.offset_entry.configure(state="normal" if movable else "disabled")
        self.offset_minus.configure(state="normal" if movable and self.offset > -spread.MAX_SHIFT else "disabled")
        self.offset_plus.configure(state="normal" if movable and self.offset < spread.MAX_SHIFT else "disabled")
        auto = self.spacing_choice is self.offset_choice is self.trim_choice is None and self.spacing_valid
        self.trim_auto.configure(state="normal" if adjustable and not auto else "disabled",
                                 style="Primary.TButton" if auto else "TButton")
        if not self.enabled:
            self.confirm_button.configure(state="disabled")

    def poll(self):
        if not self.future.done():
            self.poll_id = self.win.after(70, self.poll)
            return
        self.poll_id = None
        try:
            self.pages = self.future.result()
            self.images[0], self.images[2] = self.pages.images
            self.messages[0], self.messages[2] = "已是第一页", "已是最后一页"
        except Exception as error:
            self.messages[0] = self.messages[2] = f"无法读取前后页\n{error}"
        trial, self.trial = self.trial, None
        if self.inline and self.pages:
            self.restore_neighbors(trial)
        self.resize()
        if self.inline and (self.review.current.get("pair") or join_check(self.review.current)):
            self.review.preview_labels()
            self.plan_ahead()

    def turn(self, index):
        if self.enabled and self.images[index] and not self.spread and self.can_turn(index):
            self.images[index] = self.images[index].transpose(Image.Transpose.ROTATE_270)
            self.angles[index] = (self.angles[index] + 90) % 360
            self.update_controls()
            self.draw_page(index)

    def preview(self, partner, vertical, *, order=None, spread_angle=0, spacing_choice=None, offset_choice=None,
                trim_choice=None, trim_enabled=True):
        if (not self.enabled or self.spread or not self.submit or not self.pages or not self.images[partner]
                or self.reserved(1) or self.reserved(partner)):
            return
        self.panes.pack_forget()
        self.preview_pane.pack(fill="both", expand=True)
        self.spacing_choice = spacing_choice  # None 按当前接缝自动判断，手动值仅跟随本次预览。
        self.spread_angle = spread_angle
        self.trim_enabled = trim_enabled
        if order:
            self.pair, self.vertical = list(order), vertical
            self.compose(offset_choice=offset_choice, trim_choice=trim_choice)
        else:
            self.pair = [1, partner]
            self.vertical = None
            self.set_axis(vertical)
        if self.inline:
            self.review.preview_labels()

    def set_axis(self, vertical):
        if self.vertical == vertical:
            return
        if not self.inline:
            _fit_popup(self.win)
        self.vertical = vertical
        self.pair.sort(reverse=self.rtl and not vertical)
        self.compose()

    def swap(self):
        self.pair.reverse()
        self.compose()

    def rotate_spread(self):
        if not self.enabled or self.spread is None:
            return
        # 右转后左页到上方，上页到右侧。整图试转不改变三页对照中的角度或本书阅读方向。
        if self.vertical:
            self.pair.reverse()
        self.vertical = not self.vertical
        self.spread_angle = (self.spread_angle + 90) % 360
        self.compose()

    def join_spec(self, order, angles, vertical):
        return dict(names=[self.pages.names[i] for i in order], angles=list(angles), vertical=vertical,
                    stamp=self.signature)

    def compose(self, *, offset_choice=None, trim_choice=None):
        self.cancel_detection()
        self.offset_choice, self.trim_choice = offset_choice, trim_choice
        self.confirm_button.configure(state="disabled")
        sizes, angles, labels = [], [], []
        for i in self.pair:
            angle = (self.angles[i] + self.spread_angle) % 360
            angles.append(angle)
            labels.append(f"{self.PAGES[i]} {clockwise_label(angle)}")
            size = self.pages.sizes[i]
            sizes.append(size[::-1] if angle % 180 else size)
        self.spec = self.join_spec(self.pair, angles, self.vertical)
        self.sizes = sizes
        self.first_extent = sizes[0][int(self.vertical)]
        self.cross_lengths = tuple(size[1-int(self.vertical)] for size in sizes)
        self.trim_limits = [spread._limit(size[int(self.vertical)]) for size in sizes]
        for active, button in self.axis_buttons.items():
            button.configure(style="Primary.TButton" if self.vertical == active else "TButton")
        self.swap_button.configure(text="交换上下" if self.vertical else "交换左右")
        self.offset_page.configure(text="下页" if self.vertical else "右页")
        self.offset_minus.configure(text="←" if self.vertical else "↑")
        self.offset_plus.configure(text="→" if self.vertical else "↓")
        first, second = ("上", "下") if self.vertical else ("左", "右")
        self.heading = f"{first}侧 {labels[0]}  |  {second}侧 {labels[1]}"
        for name, side in zip(self.trim_names, (first, second)):
            name.configure(text=f"{side}页裁")
        for text in (self.spacing_text, self.offset_text, *self.trim_texts):
            text.set("")
        self.spacing_hint.configure(text="接受后书中只保留拼接页。")
        try:
            # 后台只读选中两页，按实际旋转方向和原始尺寸计算接缝。
            self.detection = self.detect(self.spec)
        except Exception as error:
            self.trim_failed(error)
            return
        ready = self.detection.result()[0] if finished(self.detection) else getattr(self.detection, "image", None)
        if ready:
            # 已经算好，核对过版本就显示最终画面，不再闪一下草图。
            self.spread = ready
            self.update_controls()
            self.grace = time.monotonic() + .2
        else:
            self.show_sketch()
        self.detection_poll = self.win.after(1, self.check_detection, self.detection)

    def show_sketch(self):
        # 先用现有缩略图响应换向、换位。压暗并盖上进度，免得把草图当成结果。
        self.computing = True
        self.show_state("busy")
        self.show_result(*self.sketch())
        self.trim_status.configure(text="算完后可调整裁边、间距和位移", foreground=theme.AMBER)

    def sketch(self):
        """按现有缩略图直接相接，未去白边、未对齐。"""
        images = [self.images[i] for i in self.pair]
        if self.spread_angle:
            images = [image.rotate(-self.spread_angle, expand=True) for image in images]
        return neighbors.spread_preview(images, self.sizes, self.vertical)

    def show_state(self, state):
        if state != self.join_state:
            self.join_state = state
            text, color, background = self.JOIN_STATES[state]
            self.join_status.configure(text=text, foreground=color, background=background)
            return True

    def show_result(self, image, size):
        # 重绘完成前仍可能看到上一张图，不允许按已切换的新参数确认。
        self.confirm_button.configure(state="disabled")
        self.spacing_valid = size[0] * size[1] <= spread.MAX_PIXELS
        if not self.spacing_valid:
            self.trim_status.configure(text="拼接图过大，请减小间距或偏移", foreground=theme.AMBER)
        self.spread = image
        self.preview_title.configure(text=f"{self.heading}  ·  {size[0]} × {size[1]}")
        if self.redraw and "join" in self.photos:
            # 按住方向键时系统连发比重绘的等待还密。已排好的一次照常执行，否则松手才换图。
            # 刚进预览时画布还没排好版，仍要重新等。
            self.update_controls()
        else:
            self.resize()

    def cancel_detection(self):
        self.computing = False
        self.progress = None
        self.spacing_views = self.uncut_view = None
        self.aligned = self.entry_valid = self.spacing_valid = True
        self.stop_waiting()

    def stop_waiting(self):
        if self.detection_poll:
            self.win.after_cancel(self.detection_poll)
            self.detection_poll = None
        if self.detection:
            self.detection.cancel()
            self.detection = None

    def trim_failed(self, error):
        # 显示未裁的草图；原书的版本与相邻关系仍由提交路径核验。
        if not self.computing:
            self.show_result(*self.sketch())
        self.computing = False
        for text in (self.spacing_text, self.offset_text, *self.trim_texts):
            text.set("0")
        state, status = "failed", "检测失败，保留原边（裁 0 像素）"
        if isinstance(error, spread.BookChanged):
            # 按旧版本提交一定会被退回，不再让人接受。
            self.spec = None
            state, status = "stale", "请重新打开前后页"
        elif not self.spacing_valid:
            state, status = "refused", "拼接图过大"
        self.show_state(state)
        self.trim_status.configure(text=status, foreground=theme.AMBER)
        if state != "failed":
            self.spacing_hint.configure(text="")
        self.preview_title.configure(text=f"无法检查接缝    ·    {error}")
        self.resize()

    def check_detection(self, future):
        if future is not self.detection:
            return
        if not future.done():
            if not self.computing:
                # 正在核对原书版本，通常几毫秒就好。网络盘迟迟没有回应时才显示等待状态。
                if time.monotonic() < self.grace:
                    self.detection_poll = self.win.after(5, self.check_detection, future)
                    return
                self.show_sketch()
            waiting = getattr(future, "blocked", False) and not future.running()
            if self.show_state("blocked" if waiting else "busy") and self.progress:
                self.resize(delay=1)
            self.move_progress()
            self.detection_poll = self.win.after(25, self.check_detection, future)
            return
        # 换向、交换、退出都会撤销旧轮询，只有当前组合可以更新预览和提交参数。
        self.detection = self.detection_poll = None
        try:
            image, size, trim = future.result()
        except Exception as error:
            self.trim_failed(error)
            return
        self.computing = False
        self.detected = any(trim)
        self.auto_seam = self.read_seam(image, size, trim)
        self.use_seam(self.auto_seam)
        self.auto_trim = list(self.spacing_views[self.recommended][2])
        if self.trim_choice is None:
            self.show_state("done")
            self.apply_trim_mode()
        else:
            # 面板刷新后恢复的手动裁量，按新书版本重新对齐。
            self.change_trim(list(self.trim_choice), delay=1)
        if "join" in self.photos:
            # 画布已经排好版，不必等防抖，算完立即换上最终画面。
            self.resize(delay=1)

    def read_seam(self, image, size, trim):
        """把一次计算结果整理成各档画面、可调范围和建议。自动结果和手动裁量各有一套，切换时整套替换。"""
        # 白边先裁，间距 0 对应裁后贴合；无白边时从原图微调。裁量和间距均按原图像素计。
        axis = int(self.vertical)
        info = image.info
        base_size = list(size)
        # 同一结果切换回来时还要再用，只读取附带的缩略图，不从中取走。
        uncut, level = (image, tuple(size), [0, 0]), None
        if any(trim):
            uncut_size = list(size)
            uncut_size[axis] += sum(trim)
            uncut = info.get("untrimmed") or self.sketch()[0], tuple(uncut_size), [0, 0]
            if "level" in info:
                level = info["level"], *uncut[1:]
        if info.get("base_trim"):
            base_trim = trim
            least, limit = 0, [0, 0]
            views = {0: (image, size, base_trim)}
            hint = ("按手动裁量直裁，" if info.get("given_trim") else "先去白边，") + "间距 0 直接贴合，正值加缝。"
            if info.get("lean"):
                hint = "扫描歪斜，已摆正。" + hint
        else:
            base_trim = [0, 0]
            base_size[axis] += sum(trim)
            least, limit = -sum(trim), spread.straight_limit(trim, info.get("seam"))
            views = {0: uncut}
            if any(trim):
                views[least] = image, size, trim
            hint = "间距" + ("负值裁边，" if any(trim) else " ") + "0 保留原样，正值加缝。"
        sloped = bool(info.get("seam"))
        if sloped:
            hint += "斜边分段拼接时不能平移。"
        recommended = least if info.get("prefer_trim") else 0
        adjusted, suggested = info.get("adjusted"), info.get("suggested_trim")
        spaced, gap = info.get("spaced"), info.get("gap", 0)
        if gap and spaced is not None:
            recommended = gap
            gap_size = base_size.copy()
            gap_size[axis] += gap
            views[gap] = spaced, tuple(gap_size), base_trim
        elif recommended and adjusted is not None and suggested:
            recommended = -sum(suggested)
            adjusted_size = base_size.copy()
            adjusted_size[axis] -= sum(suggested)
            views[recommended] = adjusted, tuple(adjusted_size), list(suggested)
        return dict(spacing_views=views, uncut_view=uncut, level_view=level, lean=info.get("lean"),
                    trim_min=least, straight_limit=limit, sloped=sloped, auto_offset=info.get("offset", 0),
                    recommended=recommended, trim_hint=hint, gap_color=info.get("gap_color", "black"))

    def use_seam(self, seam):
        for name, value in seam.items():
            setattr(self, name, value)

    @property
    def trimmable(self):
        return bool(self.spacing_views and (self.detected or any(self.trim_choice or ())))

    @property
    def trimming(self):
        # 没有可裁的边时开关不可用，之前关着也按开着处理，否则两侧裁量会被锁住。
        return bool(self.trim_enabled or self.spacing_views and not self.trimmable)

    @property
    def can_trim(self):
        # 关闭裁边时保留手动裁量但不能改。
        return bool(self.enabled and self.spacing_views and self.trimming)

    def toggle_trim(self):
        if self.enabled and self.trimmable:
            self.trim_enabled = not self.trim_enabled
            self.apply_trim_mode()

    def edit_trim(self, side, text):
        if not self.can_trim:
            return False
        try:
            value = int(text)
        except ValueError:
            value = None
        limit = self.trim_limits[side]
        if value is None or not 0 <= value <= limit:
            self.reject_entry(f"{self.trim_names[side]['text']}请输入 0 至 {limit}，0 不裁")
        else:
            self.set_trim(side, value, editing=side)
        return True

    def adjust_trim(self, side, step):
        if self.can_trim:
            self.set_trim(side, max(0, min(self.trim_limits[side], self.trim[side] + step)))
        return "break"

    def set_trim(self, side, value, *, editing=None):
        trim = [value if k == side else cut for k, cut in enumerate(self.trim)]
        if trim == self.trim:
            # 到头了或重输了原来的数值，不算手动修改，也不必重算。
            self.apply_spacing(editing=editing)
        else:
            self.change_trim(trim, editing=editing)

    def change_trim(self, trim, *, editing=None, delay=REALIGN_DELAY):
        """裁量一变就用缓存的未裁图显示新裁法，停手后才在后台重新对齐和调距。"""
        self.stop_waiting()
        if not self.trimmable:
            self.trim_enabled = True
        if (self.spacing_choice or 0) < 0:
            # 负间距是另一种裁法，两侧分别指定裁量后不再适用。
            self.spacing_choice = None
        # 两侧都调回自动裁量就是自动结果，斜边分段和负间距也一并恢复。靠负间距裁边的接缝手调过间距时，自动是不裁。
        auto = self.auto_trim if self.spacing_choice is None or not self.auto_seam["trim_min"] else [0, 0]
        if trim == auto:
            self.trim_choice, self.aligned = None, True
            self.use_seam(self.auto_seam)
            self.show_state("done")
        else:
            # 摆正幅度与裁量无关，摆正过的画面继续摆正着调。
            image, size, _ = (any(trim) and self.level_view) or self.uncut_view
            view = neighbors.clip_preview(image, size, self.first_extent, self.vertical, trim)
            # 在算出新建议之前沿用当前的位移和间距。原来靠负间距裁边时从 0 起。
            self.use_seam(dict(spacing_views={0: (*view, trim)}, trim_min=0, straight_limit=[0, 0], sloped=False,
                               recommended=max(0, self.recommended), trim_hint="正在按新裁量重新对齐。"))
            self.trim_choice, self.aligned = trim, False
            self.show_state("realign")
            self.detection_poll = self.win.after(delay, self.realign)
        self.apply_trim_mode(editing=editing)

    def realign(self):
        self.detection_poll = None
        spec = {k: self.spec[k] for k in ("names", "angles", "vertical", "stamp")}
        try:
            self.detection = self.detect(dict(spec, trim=self.trim_choice))
        except Exception as error:
            self.realign_failed(error)
            return
        self.check_realign(self.detection)

    def check_realign(self, future):
        if future is not self.detection:
            return
        if not future.done():
            waiting = getattr(future, "blocked", False) and not future.running()
            self.show_state("blocked" if waiting else "realign")
            self.detection_poll = self.win.after(25, self.check_realign, future)
            return
        self.detection = self.detection_poll = None
        try:
            seam = self.read_seam(*future.result())
        except Exception as error:
            self.realign_failed(error)
            return
        self.use_seam(seam)
        self.finish_realign("done")

    def realign_failed(self, error):
        if isinstance(error, spread.BookChanged):
            # 按旧版本提交一定会被退回，不再让人接受或调整。
            self.spec = self.spacing_views = None
            self.confirm_button.configure(state="disabled")
            self.trim_status.configure(text="请重新打开前后页", foreground=theme.AMBER)
            self.spacing_hint.configure(text="")
            self.show_state("stale")
            self.resize()
            return
        self.trim_hint = f"没能重新对齐，位移和间距未变，可手动调整。{error}。"
        self.finish_realign("unaligned")

    def finish_realign(self, state):
        self.aligned = True
        self.show_state(state)
        self.update_range()
        if self.entry_valid:
            self.apply_spacing()
        else:
            # 输入框里还是无效数值，等改成有效值再换画面，不能因算完就允许接受。
            self.update_controls()

    def reject_entry(self, message):
        self.entry_valid = self.spacing_valid = False
        self.confirm_button.configure(state="disabled")
        self.trim_status.configure(text=message, foreground=theme.AMBER)
        self.update_controls()

    def apply_trim_mode(self, *, editing=None):
        self.update_range()
        self.apply_spacing(editing=editing)

    def update_range(self):
        # 只切换本次预览的画面基准，不重新读书。负间距是裁量，关闭时暂按 0 处理。
        self.spacing_min = self.trim_min if self.trimming else 0
        self.straight_min = -sum(self.straight_limit) if self.trimming else 0
        self.can_offset = not (self.trimming and self.sloped)
        hint = self.trim_hint if self.trimming else "裁边已关闭，保留两页原边。"
        self.spacing_hint.configure(text=hint + "接受后书中只保留拼接页。")

    def edit_spacing(self, text):
        # 允许清空输入框和单独输入负号，但未输入合法值时不能沿用旧预览提交。
        if not self.enabled or not self.spacing_views:
            return False
        try:
            value = int(text)
        except ValueError:
            value = None
        if value != self.spacing_min and (value is None or not self.straight_min <= value <= spread.MAX_GAP):
            slope = f"，或斜裁 {self.spacing_min}" if self.spacing_min < self.straight_min else "，0 直接贴合"
            self.reject_entry(f"请输入 {self.straight_min} 至 {spread.MAX_GAP}{slope}")
        else:
            self.spacing_choice = value
            self.apply_spacing(editing="spacing")
        return True

    def adjust_spacing(self, step):
        if self.enabled and self.spacing_views:
            # 斜裁比直裁多出的像素不能直接压到第二页上，跳过会裁到正文的中间档位。
            value = self.spacing + step
            if self.spacing_min < value < self.straight_min:
                value = self.spacing_min if step < 0 else self.straight_min
            self.spacing_choice = value
            self.apply_spacing()

    def edit_offset(self, text):
        if not self.enabled or not self.spacing_views or not self.can_offset:
            return False
        try:
            value = int(text)
        except ValueError:
            value = None
        if value is None or abs(value) > spread.MAX_SHIFT:
            self.reject_entry(f"偏移请输入 {-spread.MAX_SHIFT} 至 {spread.MAX_SHIFT}，0 居中")
        else:
            self.offset_choice = value
            self.apply_spacing(editing="offset")
        return True

    def adjust_offset(self, step):
        if self.enabled and self.spacing_views and self.can_offset and abs(self.offset + step) <= spread.MAX_SHIFT:
            self.offset_choice = self.offset + step
            self.apply_spacing()

    def reset_spacing(self):
        if self.enabled and self.spacing_views:
            self.spacing_choice = self.offset_choice = None
            if self.trim_choice is None:
                self.apply_spacing()
            else:
                self.change_trim(self.auto_trim)

    def spacing_view(self, value):
        # 手调位移时先移无缝缩略图，再填整条缝，避免缩放取整截断接缝。
        moved = self.offset != self.auto_offset
        if not self.trimming:
            key = 0
            base, base_size, base_trim = self.uncut_view
        else:
            key = value if value in self.spacing_views and not (moved and value > 0) else 0
            base, base_size, base_trim = self.spacing_views[key]
        if moved:
            base, base_size = neighbors.offset_preview(base, base_size, self.first_extent-base_trim[0],
                                                       self.vertical, self.cross_lengths, self.auto_offset, self.offset)
        if key == value:
            return base, base_size, base_trim
        args = base, base_size, self.first_extent - base_trim[0], self.vertical
        if value > 0:
            options = {"bands": base.info["seam"]} if any(base_trim) and base.info.get("seam") else {}
            return (*neighbors.space_preview(*args, value, self.gap_color, **options), base_trim)
        # 在可裁范围内按两边的实际宽度分摊，确保两边之和等于输入的像素数。
        first = round(value * self.straight_limit[0] / self.straight_min)
        trim = [first, -value - first]
        return (*neighbors.clip_preview(*args, trim), trim)

    def apply_spacing(self, *, editing=None):
        self.entry_valid = True
        self.confirm_button.configure(state="disabled")
        automatic = self.spacing_choice is None
        # 交换、换轴、整图旋转后重算范围，不能将上一个接缝的裁量套到新画面上。
        self.spacing = max(self.spacing_min, self.recommended if automatic else self.spacing_choice)
        if self.spacing_min < self.spacing < self.straight_min:
            self.spacing = self.straight_min
        self.offset = self.auto_offset if self.offset_choice is None or not self.can_offset else self.offset_choice
        if editing != "spacing":
            self.spacing_text.set(str(self.spacing))
        if editing != "offset":
            self.offset_text.set(str(self.offset))
        image, size, trim = self.spacing_view(self.spacing)
        self.trim = list(trim)
        for side, (text, cut) in enumerate(zip(self.trim_texts, trim)):
            if editing != side:
                text.set(str(cut))
        mode = "自动" if automatic else "手动"
        self.spec = {k: v for k, v in self.spec.items() if k not in ("trim", "lean", "gap", "gap_color", "offset")}
        if self.offset:
            self.spec["offset"] = self.offset
        if any(trim):
            self.spec["trim"] = trim
            if self.lean:
                self.spec["lean"] = list(self.lean)
        color = "白" if self.gap_color == "white" else "黑"
        if self.spacing > 0:
            self.spec.update(gap=self.spacing, gap_color=self.gap_color)
        manual = self.trim_choice is not None
        if manual or any(trim) and self.spacing >= 0:
            sides = "、".join(f"{where} {cut}" for where, cut in zip(
                ("上", "下") if self.vertical else ("左", "右"), trim_widths(trim, image.info.get("seam"))))
            gap = f"{mode}加{color}缝 {self.spacing} 像素" if self.spacing else "直接贴合"
            status = f"{'手动裁边' if manual else '自动去白边'} {sides} 像素，{gap}"
        elif any(trim):
            label = "自动调距" if automatic else "手动去边"
            status = trim_result(trim, self.vertical, image.info.get("seam"), label=label)
        elif self.spacing:
            status = f"{mode}增距 · 新增{color}边 {self.spacing} 像素"
        else:
            status = f"{mode}保留原边 · 不加缝，裁 0 像素"
        if not self.trimming:
            status = "不裁边 · " + (f"加{color}缝 {self.spacing} 像素" if self.spacing else "直接贴合")
        if self.offset or (self.can_offset and self.offset_choice is not None):
            shift_mode = "自动" if self.offset_choice is None else "手动"
            movement = offset_label(self.vertical, self.offset) if self.offset else "居中"
            status += f" · {shift_mode}{movement}"
        changed = self.spacing or any(trim) or self.offset
        self.trim_status.configure(text=status, foreground=theme.ACCENT if changed else theme.SECONDARY)
        self.show_result(image, size)

    def dismiss(self, event=None):
        if self.spread is not None:
            self.back()
        else:
            self.close()

    def back(self):
        self.cancel_detection()
        self.spacing_choice = self.offset_choice = self.trim_choice = None
        self.spread = self.spec = None
        self.spread_angle = 0
        if not self.inline:
            _fit_popup(self.win)
        self.confirm_button.configure(state="disabled")
        self.preview_pane.pack_forget()
        self.panes.pack(fill="both", expand=True)
        self.resize()
        if self.inline:
            self.review.preview_labels()

    def confirm(self):
        if (self.enabled and self.spec and self.spacing_valid and self.aligned and not self.detection
                and self.confirm_button.instate(["!disabled"])):
            # 只在接受时记录当前预览。零值在实际合图参数中可以省略，在手调记录中必须保留。
            spec = self.spec.copy()
            if self.spacing_views:
                spec["tuning"] = dict(
                    model=spread.SEAM_VERSION,
                    spacing=dict(auto=self.recommended, final=self.spacing,
                                 manual=self.spacing_choice is not None or self.spacing != self.recommended),
                    offset=dict(auto=self.auto_offset, final=self.offset,
                                manual=self.can_offset and self.offset_choice is not None),
                )
                if self.trimming and self.trim_choice not in (None, self.auto_trim):
                    spec["tuning"]["trim"] = dict(auto=self.auto_trim, final=self.trim_choice, manual=True)
            self.submit(self, spec)

    def draw(self):
        self.redraw = self.progress = None
        self.photos.clear()
        if self.spread:
            self.join_canvas.delete("all")
            self.photos["join"] = fit_picture(self.join_canvas, self.spread, dim=self.computing)
            if self.computing:
                self.draw_progress()
            if self.enabled and self.spec and self.aligned and not self.detection and self.spacing_valid:
                self.confirm_button.configure(state="normal")
            # 上屏要等空闲，按键连发占满事件循环时一直轮不到，画好就立即显示。
            self.join_canvas.update_idletasks()
            return
        for i in range(3):
            self.draw_page(i)

    def draw_progress(self):
        """草图上盖一块说明和来回移动的进度条。画布太矮时只留进度条。"""
        canvas = self.join_canvas
        w, h = canvas.winfo_width(), canvas.winfo_height()
        unit = canvas.winfo_fpixels("1p")
        width = min(w - 8*unit, 330*unit)
        if width < 40*unit or h < 10*unit:
            return
        title, detail = "正在计算拼接", "正在去白边、对齐、调间距。"
        ending = "底下只是草图，算完会自动换成最终画面，之后可以手动调整。"
        if self.join_state == "blocked":
            title, detail = "正在等本书空闲", "同书的写回、扫描或读取结束后自动计算。"
            if not self.inline:
                # 待处理里的三页对照会随写回自动刷新，独立窗口不会。
                ending = "底下只是草图。如果本书被改写，要重新打开前后页。"
        lines = []
        top = h/2
        for text, size, color in ((title, 15, theme.AMBER), (f"{detail}\n{ending}", 10, theme.TEXT)):
            item = canvas.create_text(w/2, top, text=text, anchor="n", justify="center", fill=color,
                                      width=width - 28*unit, font=("Microsoft YaHei UI", size))
            lines.append(item)
            top = canvas.bbox(item)[3] + 8*unit
        # 先排好再整体居中。放不下时从说明开始去掉。
        while lines and top - h/2 + 30*unit > h:
            top = canvas.bbox(lines[-1])[1]
            canvas.delete(lines.pop())
        shift = -(top - h/2 + 4*unit) / 2
        for item in lines:
            canvas.move(item, 0, shift)
        x, y, bar = w/2 - width/2 + 14*unit, top + shift + 2*unit, 4*unit
        card = canvas.create_rectangle(w/2 - width/2, h/2 + shift - 12*unit, w/2 + width/2, y + bar + 12*unit,
                                       fill=theme.PANEL, outline=theme.AMBER, width=max(1, round(unit)))
        for item in lines:
            canvas.tag_raise(item, card)
        length = width - 28*unit
        canvas.create_rectangle(x, y, x + length, y + bar, fill=theme.WELL, width=0)
        item = canvas.create_rectangle(x, y, x, y + bar, fill=theme.AMBER, width=0)
        self.progress = item, x, y, length, bar
        self.move_progress()

    def move_progress(self):
        if self.progress:
            item, x, y, length, bar = self.progress
            place = abs(time.monotonic() * .8 % 2 - 1) * length * .7
            self.join_canvas.coords(item, x + place, y, x + place + length * .3, y + bar)

    def draw_page(self, index):
        # 试转时立即重绘这一页，避免连点时标题和图像短暂显示不同的方向。
        canvas, image = self.canvases[index], self.images[index]
        canvas.delete("all")
        canvas.configure(cursor="hand2" if image else "")
        if image:
            self.photos[index] = fit_picture(canvas, image)
        else:
            w, h = canvas.winfo_width(), canvas.winfo_height()
            canvas.create_text(w/2, h/2, text=self.messages[index], width=max(1, w-36),
                               justify="center", fill=theme.SECONDARY)

    def zoom(self, index):
        if self.images[index]:
            Zoom(self.win, self.images[index], self.labels[index])


class NeighborWindow(PageComparison):
    """从历史双栏打开的独立对照窗口。"""

    def __init__(self, root, path, name, current, angle, signature, future, submit, detect,
                 *, rtl=True, on_order=None):
        win = tk.Toplevel(root)
        theme.window(win)
        win.title(f"前后页对照    ·    {path.name}    /    {name}")
        _fit_popup(win, opening=True)
        win.protocol("WM_DELETE_WINDOW", self.dismiss)
        win.bind("<Escape>", self.dismiss)
        super().__init__(win, on_order=on_order)
        self.arrange(rtl)
        footer = self.order_buttons[True].master
        hint = ("拼接会先显示预览，点「接受拼接」才写回。" if submit else
                "当前页已经拼接，不能再与第三页合并。")
        ttk.Label(footer, text=hint, width=1, style="Subtle.TLabel").pack(
            side="left", padx=8, fill="x", expand=True)
        self.show(current, angle, signature, future, submit, detect)

    def close(self):
        if self.win.winfo_exists():
            self.clear()
            self.win.destroy()


@dataclass(frozen=True)
class PageTrial:
    original: Image.Image
    current: Image.Image
    pages: neighbors.NeighborPages | None
    angles: tuple
    pair: tuple
    vertical: bool
    spacing_choice: int | None
    spread_angle: int = 0
    offset_choice: int | None = None
    trim_choice: tuple | None = None
    trim_enabled: bool = True
    signature: str | None = None


class InlinePages(PageComparison):
    """待办选择锚定不变，箭头按屏幕左右移动三页对照。"""
    AHEAD_DELAY = 150  # 快速翻列表时不为一闪而过的记录计算。

    def __init__(self, review, host, order_host):
        self.review = review
        self.move_future = self.move_poll = None
        self.ahead, self.ahead_poll = [], None
        self.trial_angles = {}
        super().__init__(host, order_host=order_host,
                         on_order=lambda rtl: review.set_order(review.current, rtl))
        self.arrows = {}
        for side, label in ((-1, "←"), (1, "→")):
            arrow = ttk.Button(self.panes, text=label, width=3, padding=(5, 2),
                               command=lambda direction=side: self.move(direction))
            arrow.grid(row=0, column=1 + side, sticky="w" if side < 0 else "e")
            self.arrows[side] = arrow
        middle = self.turns[1]
        self.rotate_buttons[1].grid_configure(columnspan=1)
        self.toggle_button = ttk.Button(middle, text="建议朝向", width=0, padding=(3, 2),
                                        command=self.toggle)
        self.accept = ttk.Button(middle, text="接受", width=0, padding=(3, 2),
                                 style="Primary.TButton", command=self.accept_page)
        self.dismiss_button = ttk.Button(middle, text="不拼接", width=0, padding=(3, 2),
                                         command=self.dismiss_pair)
        self.suggested_button = ttk.Button(middle, text="按建议预览", width=0, padding=(3, 2),
                                           style="Primary.TButton", command=self.preview_suggestion)
        self.side_accept = {
            i: ttk.Button(self.turns[i], text="接受转向", width=0, padding=(3, 2),
                          style="Primary.TButton", command=lambda k=i: self.accept_partner(k))
            for i in (0, 2)
        }
        self.pair_mode = False
        self.pair_turn = False
        self.hide_toggle = False
        self.turn_sides = ()
        self.layout_center()
        self.arrange(True)
        self.clear()

    def layout_center(self):
        stacked = self.stacked
        secondary, primary = self.toggle_button, self.accept
        hidden = self.dismiss_button, self.suggested_button
        if self.pair_mode:
            (secondary, primary), hidden = hidden, (secondary, primary)
        for button in hidden:
            button.grid_remove()
        self.rotate_buttons[1].grid_configure(columnspan=2 if stacked or self.hide_toggle else 1)
        if self.hide_toggle:
            secondary.grid_remove()
        else:
            secondary.grid(row=int(stacked), column=0 if stacked else 1, sticky="ew", padx=1,
                           columnspan=2 if stacked else 1, pady=(4 if stacked else 0, 0))
        primary.grid(row=2 if stacked and not self.hide_toggle else 1, column=0,
                     columnspan=1 if self.pair_turn and not stacked else 2,
                     sticky="ew", padx=1, pady=(4, 0))
        if self.pair_turn:
            self.accept.grid(row=3 if stacked else 1, column=0 if stacked else 1, columnspan=2 if stacked else 1,
                             sticky="ew", padx=1, pady=(4, 0))
        for i, button in self.side_accept.items():
            show = i in self.turn_sides
            self.rotate_buttons[i].grid_configure(columnspan=1 if show and not stacked else 2)
            if show:
                button.grid(row=3 if stacked else 0, column=0 if stacked else 1, columnspan=2 if stacked else 1,
                            sticky="ew", padx=1, pady=(4 if stacked else 0, 0))
            else:
                button.grid_remove()

    def clear(self):
        if self.move_poll:
            self.win.after_cancel(self.move_poll)
        if self.move_future:
            self.move_future.cancel()
        self.move_future = self.move_poll = None
        if self.ahead_poll:
            self.win.after_cancel(self.ahead_poll)
        self.ahead_poll = None
        while self.ahead:
            self.ahead.pop().cancel()
        self.trial_angles.clear()
        super().clear()

    @property
    def shifted(self):
        return bool(self.pages and self.pages.names[1] != self.review.current["name"])

    def queued_turn(self, i):
        """尚未写回的转向在侧栏或移到中间后仍可改正。画面已按这个角度转好，试转在此基础上累加。"""
        return self.pages.queued[i] if self.pages and self.pages.names[i] != self.review.current["name"] else 0

    def can_turn(self, i):
        return super().can_turn(i) or bool(self.queued_turn(i))

    def turn_angle(self, i):
        """该页试转后相对现书的角度。"""
        return (self.queued_turn(i) + self.angles[i]) % 360

    def turn_action(self, i):
        return "保留原向" if self.queued_turn(i) and not self.turn_angle(i) else "接受转向"

    def side_index(self, direction):
        # direction 是按钮的物理位置。阅读顺序只决定该位置现在是哪一页。
        return 1 - direction if self.rtl else 1 + direction

    def arrange(self, rtl):
        super().arrange(rtl)
        for direction, button in self.arrows.items():
            width = button.winfo_reqwidth() + 3
            pad = (width, 0) if direction < 0 else (3, width)
            self.headers[self.side_index(direction)].grid_configure(padx=pad)

    def move(self, direction):
        """平移只读取现书。新邻页就绪前保留已经显示的三页，换记录时丢弃迟到结果。"""
        review = self.review
        if (not self.enabled or review.busy or review.app.closing or not self.pages
                or self.spread or self.move_future):
            return
        if direction:
            index = self.side_index(direction)
            target, middle = self.pages.names[index], self.images[index]
        else:
            target, middle = review.current["name"], review.images[1]
        if not target or not middle:
            return
        for name, angle in zip(self.pages.names, self.angles):
            if name:
                self.trial_angles[name] = angle
        path = Path(review.current["path"])
        future = book_preview(review.neighbor_pool, review.app.workspace, path,
                              load_neighbors, review.app.workspace, path, target, self.signature)
        self.move_future = future
        self.update_controls()
        review.notice.set(f"正在读取 {Path(target).name} 的前后页…")

        def finish():
            if future is not self.move_future:
                return
            if not future.done():
                self.move_poll = self.win.after(40, finish)
                return
            self.move_future = self.move_poll = None
            try:
                pages = future.result()
                if pages.names[1] != target:
                    raise ValueError("页名不符，请重新选择记录")
            except Exception as exc:
                review.notice.set(f"无法切换，仍显示原来的三页。{exc}")
                self.update_controls()
                return
            self.pages = pages
            self.images = [pages.images[0], middle, pages.images[1]]
            # 排队的转向在翻页期间写回失败时，画面退回现书方向，也不能再转，之前的试转不再适用。
            self.angles = [self.trial_angles.get(name, 0) if self.can_turn(i) else 0
                           for i, name in enumerate(pages.names)]
            for i, name in enumerate(pages.names):
                if name == review.current["name"]:
                    self.images[i] = review.images[1]
                    self.angles[i] = review.book_delta()
                elif i != 1 and self.angles[i]:
                    self.images[i] = self.images[i].rotate(-self.angles[i], expand=True)
            # 新中图直接沿用刚才那一侧已经试转的画面，不重复旋转。
            if self.redraw:
                self.win.after_cancel(self.redraw)
            self.update_controls()
            self.draw()
            review.describe(review.current)
            review.preview_labels()

        self.move_poll = self.win.after(20, finish)

    def snapshot(self):
        if self.shifted:
            # 整书版本改变时回到列表锚点，绝不能把浏览中的另一页当成原待办。
            return PageTrial(self.review.images[0], self.review.images[1], None,
                             (0, self.review.book_delta(), 0), (), False, None)
        # 同书其它页写回会更新整本书的版本。仅暂存画面和试转，不复用旧拼接参数。
        return PageTrial(self.review.images[0], self.images[1], self.pages, tuple(self.angles),
                         tuple(self.pair) if self.spread else (), bool(self.spread and self.vertical),
                         self.spacing_choice, self.spread_angle, self.offset_choice,
                         self.trim_choice and tuple(self.trim_choice), self.trim_enabled, self.signature)

    def neighbor_default(self, i):
        if i not in self.suggested_order():
            return 0
        return self.review.current.get("single_turns", {}).get(self.pages.names[i], 0)

    def restore_neighbors(self, trial):
        # 三页对照只用各页的独立建议。按拼接建议转图要等用户点预览。
        for k, i in enumerate((0, 2)):
            source = self.pages.images[k]
            if not self.can_turn(i) or not source:
                continue
            same = (trial and trial.pages and trial.pages.names[i] == self.pages.names[i]
                    and trial.pages.sizes[i] == self.pages.sizes[i])
            # 排队的转向刚写入现书时，画面方向没变，未提交的改转仍适用。重新编码后像素会有出入，不再比较。
            written = (same and trial.pages.queued[i] and not self.pages.queued[i]
                       and trial.signature != self.signature)
            same = same and (written or trial.pages.queued[i] == self.pages.queued[i]
                             and trial.pages.images[k] == source)
            self.angles[i] = trial.angles[i] if same else self.neighbor_default(i)
            if self.angles[i]:
                self.images[i] = source.rotate(-self.angles[i], expand=True)
            if same and i in trial.pair and trial.current is self.images[1]:
                # 只恢复仍相邻且画面未变的组合，按新书版本重新检测接缝。
                self.preview(i, trial.vertical, order=trial.pair, spread_angle=trial.spread_angle,
                             spacing_choice=trial.spacing_choice, offset_choice=trial.offset_choice,
                             trim_choice=trial.trim_choice, trim_enabled=trial.trim_enabled)

    def suggested_order(self):
        """按书内完整路径匹配两个位置。平移或邻页变动时不套用旧建议。"""
        pair = self.review.current and self.review.current.get("pair")
        if not pair or not self.pages or self.shifted:
            return ()
        names = self.pages.names
        if any(not name or names.count(name) != 1 for name in pair["names"]):
            return ()
        order = tuple(names.index(name) for name in pair["names"])
        if set(order) not in ({0, 1}, {1, 2}) or any(not self.images[i] or self.reserved(i) for i in order):
            return ()
        return order

    def plan_ahead(self):
        """停在有拼接建议的记录上时，趁用户看图提前算好，点预览直接出最终画面。"""
        if self.pages and self.submit:
            self.ahead_poll = self.win.after(self.AHEAD_DELAY, self.compute_ahead)

    def compute_ahead(self):
        self.ahead_poll = None
        if not self.enabled or not self.pages or self.spread or self.move_future or self.review.app.closing:
            return
        specs = []
        if order := self.suggested_order():
            pair = self.review.current["pair"]
            specs.append(self.join_spec(order, pair["angles"], pair["vertical"]))
        elif not self.shifted and not self.reserved(1):
            # 复核已指明方向时，高亮的就是两侧这个方向的预览按钮。
            vertical = check_axis(join_check(self.review.current), self.angles[1])
            for i in (0, 2):
                if vertical is not None and self.images[i] and not self.reserved(i):
                    order = sorted((1, i), reverse=self.rtl and not vertical)
                    specs.append(self.join_spec(order, [self.angles[k] for k in order], vertical))
        for spec in specs:
            self.ahead.append(self.detect(spec, ahead=True))

    def dismiss_pair(self):
        if self.review.deferred_list:
            self.review.load()
        else:
            self.review.modify("dismiss_pair")

    def preview_suggestion(self):
        order = self.suggested_order()
        if (not order or not self.enabled or not self.submit or self.move_future or self.spread
                or self.review.busy or self.review.app.closing):
            return
        pair = self.review.current["pair"]
        # 建议角度相对现书，不能叠加到试转上。退回三页后可在此基础上继续调整。
        for i, angle in zip(order, pair["angles"]):
            source = self.review.images[0] if i == 1 else self.pages.images[i // 2]
            self.images[i] = source.rotate(-angle, expand=True) if angle else source
            self.angles[i] = angle
        self.review.images = self.review.images[0], self.images[1]
        self.review.preview_delta = (self.angles[1] + self.review.current["total"] - self.review.initial_angle()) % 360
        self.preview(next(i for i in order if i != 1), pair["vertical"], order=order)

    def page_title(self, i):
        if self.queued_turn(i):
            change = f"  ·  改为{clockwise_label(self.turn_angle(i))}" if self.angles[i] else ""
            return f"{self.PAGES[i]}  ·  {self.reserved(i)}{change}"
        if self.shifted and self.pages.names[i] == self.review.current["name"]:
            return "待办页  ·  " + clockwise_label(self.angles[i])
        order = self.suggested_order()
        if i in order:
            row = self.review.current
            pair = row["pair"]
            k = order.index(i)
            side = ("上下" if pair["vertical"] else "左右")[k]
            single = row.get("single_turns", {}).get(self.pages.names[i])
            hint = f"单页建议{TURNS[single]}" if single else f"拼接建议{side}侧 {TURNS[pair['angles'][k]]}"
            return f"{super().page_title(i)}  ·  {hint}"
        if i != 1 or self.shifted:
            note = self.pages.turn_notes[i] if self.pages else ""
            return super().page_title(i) + ("  ·  " + note if note else "")
        angle = self.review.display_angle()
        if not angle:
            return "当前页  ·  原向 0°" + ("（待判断）" if direction_check(self.review.current) else "")
        source = ("试转" if self.review.preview_delta else
                  "建议" if self.review.current["action"] == "question" else "已写回")
        return f"当前页  ·  {source} {clockwise_label(angle)}"

    def can_confirm_neighbor(self, i):
        if not self.pages or not self.images[i] or not self.angles[i] or not self.can_turn(i):
            return False
        row = self.review.current
        name = self.pages.names[i]
        if not name or name == row["name"]:
            return False
        return name != row.get("partner") or i in self.suggested_order()

    def update_controls(self):
        super().update_controls()
        available = self.enabled and self.spread is None and not self.move_future
        row = self.review.current
        pair = row and row.get("pair")
        pair_mode = bool(pair and not self.shifted)
        pair_turn = bool(pair_mode and self.angles[1])
        order = self.suggested_order()
        turn_sides = tuple(i for i in (0, 2) if self.can_confirm_neighbor(i))
        check = join_check(row) if not self.shifted else ""
        hide_toggle = bool((check or (not self.shifted and direction_check(row)))
                           and not self.angles[1] and not self.review.initial_angle())
        layout = pair_mode, pair_turn, turn_sides, hide_toggle
        if (self.pair_mode, self.pair_turn, self.turn_sides, self.hide_toggle) != layout:
            self.pair_mode, self.pair_turn, self.turn_sides, self.hide_toggle = layout
            self.layout_center()
        axis = check_axis(check, self.angles[1])
        for (_, vertical), button in self.join_buttons.items():
            highlight = (check and not button.instate(["disabled"]) and not self.move_future
                         and (axis is None or vertical == axis))
            label = ("预览纵拼" if vertical else "预览横拼") if highlight else ("纵向拼接" if vertical else "横向拼接")
            button.configure(text=label, style="Primary.TButton" if highlight else "TButton")
        for i in (0, 2):
            self.side_accept[i].configure(text=self.turn_action(i),
                                          state="normal" if available and i in turn_sides else "disabled")
            self.headers[i].configure(background=theme.TINT if i in order else theme.PANEL,
                                      foreground=theme.ACCENT if i in order else theme.TEXT)
        for direction, button in self.arrows.items():
            image = self.images[self.side_index(direction)]
            button.configure(state="normal" if available and self.pages and image else "disabled")
        if self.move_future:
            for button in (*self.rotate_buttons, *self.join_buttons.values(), *self.order_buttons.values()):
                button.configure(state="disabled")
        active = available and self.images[1] and not self.shifted and not self.reserved(1)
        if row and Path(row.get("path", "")).suffix.lower() not in PACKAGES:
            for button in self.order_buttons.values():
                button.configure(state="disabled")
        action = ("接受转向" if pair_turn else self.turn_action(1) if self.shifted else
                  single_action(row, self.angles[1]))
        can_accept = available and self.can_confirm_neighbor(1) if self.shifted else active and (not pair or pair_turn)
        self.accept.configure(text=action, style="TButton" if check else "Primary.TButton",
                              state="normal" if can_accept else "disabled")
        self.dismiss_button.configure(state="normal" if active and pair else "disabled")
        self.suggested_button.configure(state="normal" if active and order and self.submit else "disabled")
        if pair_mode:
            self.toggle_button.configure(state="disabled")
            self.dismiss_button.configure(text="返回列表" if self.review.deferred_list else "不拼接")
            axis = "纵拼" if pair["vertical"] else "横拼"
            self.suggested_button.configure(text=f"预览{axis}")
            return
        angle = self.review.display_angle() if active else 0
        target = self.review.initial_angle() if active else 0
        label = ("返回待办" if self.shifted else "原图" if angle else "已写回朝向" if target and
                 self.review.current["action"] != "question" else "建议朝向")
        changed = self.toggle_button["text"] != label
        can_toggle = available and (self.shifted or angle or target)
        self.toggle_button.configure(text=label, state="normal" if can_toggle else "disabled")
        if changed:
            self.layout_joins()

    def turn(self, index):
        if index == 1 and not self.shifted:
            self.review.turn(90)
        else:
            super().turn(index)
            if self.shifted and self.pages.names[index] == self.review.current["name"]:
                # 原待办在侧栏时也可试转，返回时保持同一画面。
                review = self.review
                review.preview_delta = (self.angles[index] + review.current["total"] - review.initial_angle()) % 360
                review.images = review.images[0], self.images[index]
            self.review.preview_labels()

    def toggle(self):
        if self.shifted:
            self.move(0)
            return
        angle = self.review.display_angle()
        target = 0 if angle else self.review.initial_angle()
        self.review.turn((target - angle) % 360)

    def accept_partner(self, i):
        review = self.review
        if (not self.enabled or self.move_future or self.spread is not None or review.busy
                or not self.can_confirm_neighbor(i)):
            return
        name = self.pages.names[i]
        if i in self.suggested_order():
            review.modify("pair_turn", self.angles[i], turn_name=name)
        elif (review.table.selection() == (str(review.current["id"]),)
              and review.preview_stamp == self.signature):
            target = Path(review.current["path"]), name, self.signature
            if queued := self.queued_turn(i):
                review.load("change_turn", self.turn_angle(i), neighbor=(*target, queued))
            else:
                review.load("neighbor_turn", self.angles[i], neighbor=target)

    def accept_page(self):
        if self.shifted:
            self.accept_partner(1)
            return
        if (self.enabled and self.images[1] and self.spread is None and not self.shifted
                and not self.move_future and not self.reserved(1)):
            # 角度相对现书。0° 时只登记接受，未写回的原图会归到「不操作」。
            delta = self.angles[1]
            if self.review.current.get("pair"):
                if delta:
                    self.review.modify("pair_turn", delta)
            elif delta:
                self.review.modify("confirm", delta)
            else:
                self.review.modify("accept")


class TrimWindow:
    """已拼接页的去白边预览。只在明确接受并且显示新图时提交原记录。"""

    def __init__(self, root, row, before, future, submit):
        self.future = future
        self.submit = submit
        self.signature = row["current_stamp"]
        self.details = json.loads(row["join_info"])
        self.before, self.after = before, None
        self.after_size = self.trim = self.photo = None
        self.poll_id = self.redraw = None
        self.preview = False
        self.win = win = tk.Toplevel(root)
        theme.window(win)
        win.title(f"接缝去白边    ·    {Path(row['path']).name}    /    {row['name']}")
        _fit_popup(win, opening=True, trim=True)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", self.close)
        self.heading = ttk.Label(win, padding=7, anchor="center", width=1,
                                 foreground=theme.ACCENT, background=theme.TINT)
        self.canvas = tk.Canvas(win, bg=theme.CANVAS, width=1, height=1,
                                highlightthickness=0, cursor="hand2")
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Button-1>", self.zoom)
        self.status = ttk.Label(win, text="正在检查接缝…", width=1, anchor="center", padding=6)
        footer = ttk.Frame(win, padding=(6, 3, 6, 7))
        self.confirm_button = ttk.Button(footer, text="接受去白边", width=0, command=self.confirm,
                                         style="Primary.TButton", state="disabled")
        self.confirm_button.pack(side="right")
        self.discard_button = ttk.Button(footer, text="放弃", width=0, command=self.close)
        self.discard_button.pack(side="left")
        self.compare_button = ttk.Button(footer, text="查看原图", width=0, command=self.toggle, state="disabled")
        self.compare_button.pack(side="left", padx=4)
        ttk.Label(footer, text="仅更新拼接页，页数不变。点击图片可放大。", width=1,
                  anchor="center", style="Subtle.TLabel").pack(side="left", fill="x", expand=True)
        footer.pack(side="bottom", fill="x")
        self.status.pack(side="bottom", fill="x")
        self.heading.pack(fill="x")
        self.canvas.pack(fill="both", expand=True)
        self.resize()
        self.poll()

    def poll(self):
        if not self.future.done():
            self.poll_id = self.win.after(50, self.poll)
            return
        self.poll_id = None
        try:
            self.after, self.after_size, self.trim = self.future.result()
        except Exception as error:
            self.status.configure(text=f"{error}    ·    未写回", foreground=theme.AMBER)
            self.discard_button.configure(text="关闭")
            return
        delta = [new-old for new, old in zip(self.trim, self.details.get("trim", [0, 0]))]
        self.status.configure(text=trim_result(delta, self.details["vertical"], self.after.info.get("seam")),
                              foreground=theme.ACCENT)
        self.compare_button.configure(state="normal")
        self.toggle()

    def toggle(self):
        _fit_popup(self.win, trim=True)
        self.preview = not self.preview
        self.compare_button.configure(text="看去除前" if self.preview else "看去除后")
        self.confirm_button.configure(state="disabled")
        self.draw()

    def resize(self, event=None):
        if self.redraw:
            self.win.after_cancel(self.redraw)
        self.redraw = self.win.after(60, self.draw)

    def draw(self):
        if self.redraw:
            self.win.after_cancel(self.redraw)
            self.redraw = None
        label = "去白边预览（未写回）" if self.preview else "原拼接页"
        w, h = self.after_size if self.preview else self.details["output_size"]
        self.heading.configure(text=f"{label}    ·    {w} × {h} 像素")
        self.canvas.delete("all")
        self.photo = fit_picture(self.canvas, self.after if self.preview else self.before)
        if self.preview:
            self.confirm_button.configure(state="normal")

    def zoom(self, event):
        Zoom(self.win, self.after if self.preview else self.before, self.heading["text"])

    def confirm(self):
        if self.preview and self.confirm_button.instate(["!disabled"]):
            self.submit(self, dict(stamp=self.signature, trim=self.trim))

    def close(self, event=None):
        if self.future is None:
            return
        self.future.cancel()
        self.future = self.before = self.after = self.photo = None
        for callback in (self.redraw, self.poll_id):
            if callback:
                self.win.after_cancel(callback)
        self.win.destroy()


class Review:
    def __init__(self, app, host):
        self.app = app
        self.root = app.root
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.order_saves = set()
        # 旧库补正文顺序时，仍可独立查询正在预览的 EPUB 页码。
        self.index_pool = ThreadPoolExecutor(max_workers=2)
        self.order_future = None
        self.order_skipped = set()
        self.neighbor_pool = ThreadPoolExecutor(max_workers=1)
        # 拼接计算不占用读邻页的线程。一组还没算完就换到另一组时也不用排队。
        self.join_pool = ThreadPoolExecutor(max_workers=3)
        # 提前计算逐个进行，不和用户点开的预览抢线程。
        self.ahead_pool = ThreadPoolExecutor(max_workers=1)
        self.neighbor_window = None
        self.trim_window = None
        self.preview_stamp = None
        self.index_future = None
        self.future = None
        self.total = 0
        self.limit = CHUNK
        self.more_pending = False
        self.rows = []
        self.current = None
        self.images = None
        self.preview_delta = 0
        self.page_label = ""
        self.photos = []
        self.redraw = None
        self.mode = tk.StringVar(value="待处理")
        self.search = tk.StringVar()
        self.query = ""
        self.headline = tk.StringVar(value="选择左侧记录，查看页面对照")
        self.details = tk.StringVar()
        self.info = tk.StringVar()
        self.busy = False
        self.live_pending = False
        self.live_running = False
        self.failed_jobs = 0
        self.deferred_list = False
        self.next_expiry = 0
        self.clock_second = 0
        self.generation = 0
        self.requested = None
        host.configure(padding=(14, 12))
        bar = ttk.Frame(host)
        bar.pack(fill="x", pady=(0, 10))
        modes = ttk.Combobox(bar, state="readonly", textvariable=self.mode, values=list(MODES), width=10)
        modes.pack(side="left")
        modes.bind("<<ComboboxSelected>>", lambda e: self.reset_filter())
        ttk.Label(bar, text="书名 / 页名").pack(side="left", padx=(6, 5))
        entry = ttk.Entry(bar, textvariable=self.search, width=18)
        entry.pack(side="left")
        entry.bind("<Return>", lambda e: self.load())
        entry.bind("<Escape>", lambda e: None if self.inline.spread else self.reset_filter())
        self.root.bind("<Escape>", self.escape, add="+")
        ttk.Button(bar, text="查找", width=6, command=self.load).pack(side="left", padx=4)
        ttk.Button(bar, text="清除筛选", width=8, command=self.reset_filter).pack(side="left")
        self.first = ttk.Button(bar, text="回到首条", width=9, command=self.load)
        self.first.pack(side="right")
        ttk.Label(bar, textvariable=self.info, anchor="e").pack(side="right", padx=8)

        container = ttk.Panedwindow(host, orient="horizontal")
        container.pack(fill="both", expand=True)
        left = ttk.Frame(container, width=340)
        right = ttk.Frame(container, padding=(12, 0, 0, 0))
        container.add(left, weight=0)
        container.add(right, weight=1)
        columns = ("file", "page", "status", "turn")
        self.table = ttk.Treeview(left, columns=columns, show="headings", selectmode="browse", height=10)
        for col, title, size in zip(columns, ("漫画文件", "页码 / 图片", "状态", "方向"), (148, 99, 88, 68)):
            self.table.column(col, width=round(size * app.scale), minwidth=45)
            self.table.heading(col, text=title, anchor="w")
        scroll = ttk.Scrollbar(left, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=lambda a, b: self.scrolled(scroll, a, b))
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.select)
        self.table.tag_configure("done", foreground=theme.SECONDARY)
        self.table.tag_configure("repaired", foreground=theme.ACCENT)
        self.table.tag_configure("old", foreground=theme.MUTED)
        self.table.tag_configure("question", foreground=theme.AMBER)

        summary = ttk.Frame(right)
        summary.pack(fill="x")
        self.order_bar = ttk.Frame(summary)
        titles = ttk.Frame(summary)
        titles.pack(side="left", fill="x", expand=True)
        ttk.Label(titles, textvariable=self.headline, font=("Microsoft YaHei UI", 11, "bold"),
                  width=1).pack(fill="x")
        ttk.Label(titles, textvariable=self.details, width=1, style="Subtle.TLabel").pack(fill="x", pady=(4, 8))
        self.notice = tk.StringVar(value="点击任意预览图可放大对照")
        ttk.Label(right, textvariable=self.notice, width=1, style="Subtle.TLabel").pack(
            side="bottom", fill="x", pady=7)
        self.inline = InlinePages(self, ttk.Frame(right), self.order_bar)
        self.split = split = ttk.Frame(right)
        self.canvases = []
        self.before_canvases, self.before_headers = [], []
        self.captions = [tk.StringVar(value=v) for v in ("原图", "修改后")]
        actions = []
        for i, label in enumerate(self.captions):
            pane = ttk.Frame(split)
            pane.grid(row=0, column=i, sticky="nsew", padx=(0 if not i else 3, 0))
            split.columnconfigure(i, weight=1, uniform="preview")
            ttk.Label(pane, textvariable=label, anchor="center", background=theme.TINT if i else theme.PANEL,
                      foreground=theme.ACCENT if i else theme.TEXT, padding=6).pack(fill="x")
            controls = ttk.Frame(pane)
            controls.pack(side="bottom", fill="x", pady=(8, 0))
            actions.append(controls)
            canvas = tk.Canvas(pane, bg=theme.CANVAS, width=1, height=1, highlightthickness=0,
                               cursor="hand2")
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", self.resize)
            canvas.bind("<Button-1>", lambda e, n=i: self.zoom(n))
            self.canvases.append(canvas)
            if i == 0:
                self.before_pane = pair = ttk.Frame(pane)
                pair.rowconfigure(1, weight=1)
                for k in range(2):
                    pair.columnconfigure(k, weight=1, uniform="before")
                    header = ttk.Label(pair, width=1, anchor="center", padding=3, style="Subtle.TLabel")
                    header.grid(row=0, column=k, sticky="ew")
                    item = tk.Canvas(pair, bg=theme.CANVAS, width=1, height=1, highlightthickness=0,
                                     cursor="hand2")
                    item.grid(row=1, column=k, sticky="nsew", padx=(2 if k else 0, 0))
                    item.bind("<Configure>", self.resize)
                    item.bind("<Button-1>", lambda e, n=k: self.zoom_origin(n))
                    self.before_canvases.append(item)
                    self.before_headers.append(header)
        split.rowconfigure(0, weight=1)

        self.original = ttk.Button(actions[0], text="保留原图", width=12,
                                   command=self.keep_original)
        self.original.pack(side="left")
        self.neighbor_button = ttk.Button(actions[0], text="看前后页", command=self.show_neighbors)
        self.neighbor_button.pack(side="left", padx=6)
        self.fixes = []
        for i, (label, angle) in enumerate((("左转90°", 270), ("右转90°", 90), ("转180°", 180))):
            btn = ttk.Button(actions[1], text=label, width=1, padding=(1, 6),
                             command=lambda a=angle: self.turn(a))
            btn.grid(row=0, column=i, sticky="ew", padx=(0, 3))
            actions[1].columnconfigure(i, weight=3, uniform="turn")
            self.fixes.append(btn)
        actions[1].columnconfigure(3, weight=4, uniform="turn")
        self.accept = ttk.Button(actions[1], text="接受修改", width=1, padding=(1, 6),
                                 style="Primary.TButton", command=self.accept_right)
        self.accept.grid(row=0, column=3, sticky="ew")
        self.trim_button = ttk.Button(actions[1], text="尝试去白边", command=self.show_trim)
        self.trim_button.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        self.layout(True)
        self.buttons(False)
        # 分隔条可以自由拖动，但应给右侧三栏各留一个完整按钮的宽度，预览里两侧裁量也要放得下。
        self.protecting = None

        def protect_buttons():
            # 微调控件的宽度要等排好版才知道，不能提前算。说明文字可以被截短。
            self.protecting = None
            p, width = self.inline, right.winfo_width()
            minimum = max(4 * p.join_buttons[0, False].winfo_reqwidth() + 24, p.trim_box.winfo_reqwidth() + 20,
                          p.options.winfo_reqwidth() + 28)
            if width < minimum:
                container.sashpos(0, max(80, container.sashpos(0) + width - minimum))

        def resized(event):
            # 拖动时 ttk 还在排版，立即改分隔条会被它冲掉，等排完再按实际宽度调整一次。
            if not self.protecting:
                self.protecting = right.after_idle(protect_buttons)
        right.bind("<Configure>", resized)

    def layout(self, inbox):
        self.inbox = inbox
        if inbox:
            self.split.pack_forget()
            self.order_bar.pack(side="right")
            self.inline.win.pack(fill="both", expand=True)
        else:
            self.inline.win.pack_forget()
            self.order_bar.pack_forget()
            self.split.pack(fill="both", expand=True)

    def escape(self, event):
        if (self.inline.spread and not self.busy and not self.app.closing and
                self.app.tabs.select() == str(self.app.history_tab)):
            self.inline.back()
            return "break"

    def reset_filter(self):
        self.search.set("")
        self.load()

    def reset(self):
        self.mode.set("待处理")
        self.reset_filter()

    def open_edits(self):
        self.app.tabs.select(self.app.history_tab)
        self.reset()

    def scrolled(self, scroll, first, last):
        scroll.set(first, last)
        if float(last) >= .92 and len(self.rows) < self.total and not self.more_pending:
            self.more_pending = True
            self.root.after_idle(self.load_more)

    def load_more(self):
        self.more_pending = False
        if (not self.app.closing and len(self.rows) < self.total
                and self.table.yview()[1] >= .92 and self.limit <= len(self.rows)):
            self.limit = len(self.rows) + max(CHUNK, len(self.rows) // 4)
            self.refresh_live()

    def prepare_order(self):
        """旧库首次打开待处理时按书补页序。不要占用读图和保存操作的线程。"""
        workspace = self.app.workspace
        changed = Event()
        self.order_skipped = skipped = set()
        busy = []

        def skip(pk):
            lock = workspace.book(pk)
            if lock.locked():
                busy.append(lock)
                return
            skipped.add(pk)
            changed.set()

        def read():
            with workspace.use() as db:
                while not self.app.closing:
                    busy.clear()
                    inbox_order.backfill(db, stopped=lambda: self.app.closing,
                                         book_lock=workspace.book, on_book=changed.set, on_skip=skip)
                    if not busy:
                        return
                    # 扫描或写回占用的卷留到解锁后再补；等待期间不读库，也不持有书锁。
                    while not self.app.closing and all(lock.locked() for lock in busy):
                        time.sleep(.2)

        self.order_future = future = self.index_pool.submit(read)

        def update():
            if self.app.closing or future is not self.order_future:
                return
            if future.done():
                self.refresh_live()
            else:
                if changed.is_set():
                    changed.clear()
                    self.refresh_live()
                self.root.after(400, update)
        self.root.after(60, update)

    def ordered_prefix(self, rows, focus):
        # 先看已经排好的卷，其余卷依次追加。忙碌卷要等解锁，确实无法读取的仍列出。
        for i, row in enumerate(rows):
            if not row["order_missing"] or row["path_key"] in self.order_skipped:
                continue
            if self.order_future is None:
                self.prepare_order()
            while i and rows[i-1]["path_key"] == row["path_key"]:
                i -= 1
            if focus is None or not any(r["id"] == focus for r in rows[i:]):
                return rows[:i]
            break  # 不能因为后台补页序而移除正在试转、拼接的条目。
        return rows

    def comparison_labels(self, question, guess=0):
        self.captions[0].set("原图")
        self.captions[1].set(("修改后 · 建议效果（未写回）" if guess else "修改后 · 原向（未写回）")
                             if question else "修改后（已写回）")

    def set_order(self, row, rtl):
        """即时调整本书的三页布局。与列表的读写排在同一线程，防止旧快照覆盖。"""
        if self.app.closing:
            return
        key = row["path_key"]
        self.generation += 1
        for item in self.rows:
            if item["path_key"] == key:
                item["reading_rtl"] = int(rtl)
        if self.current and self.current["path_key"] == key:
            self.current["reading_rtl"] = int(rtl)
            if self.inbox and self.inline.rtl != rtl:
                self.inline.arrange(rtl)
            if self.current.get("join_info"):
                self.arrange_originals(self.current)
            order = "从右往左" if rtl else "从左往右"
            self.notice.set(f"本书{order}。现有建议保留原顺序，下次扫描按新方向重新检测。")

        def save():
            with self.app.workspace.use() as db:
                history.set_reading_direction(db, key, rtl)

        future = self.pool.submit(save)
        self.order_saves.add(future)

        def finish():
            if not future.done():
                self.root.after(45, finish)
                return
            self.order_saves.discard(future)
            if error := future.exception():
                messagebox.showerror("漫画校正", f"本书阅读方向未保存，{error}", parent=self.root)
                if not self.app.closing:
                    self.refresh_live()

        self.root.after(45, finish)

    def arrange_originals(self, row):
        # 拼接历史中的拆分图与标签始终按「后页、前页」绑定，只调换屏幕位置。
        rtl = reading_rtl(row)
        direction = "从右往左" if rtl else "从左往右"
        self.captions[0].set(f"拼接前 · 从结果还原（{direction}）")
        self.captions[1].set("拼接结果（已写回）")
        meta = json.loads(row["join_info"])
        names = sorted(zip(meta["positions"], meta["names"]), reverse=True)
        for i, (position, name) in enumerate(names):
            column = i if rtl else 1 - i
            self.before_headers[i].configure(text=f"第 {position} 页  ·  {Path(name).name}")
            self.before_headers[i].grid_configure(column=column)
            self.before_canvases[i].grid_configure(column=column, padx=(2 if column else 0, 0))

    def keep_original(self):
        row = self.current
        if row["action"] == "queued_turn":
            return
        if row["action"] == "rejected_pair":
            self.modify("reopen_rejected")
            return
        if row.get("join_info"):
            messagebox.showinfo("拼接详情", join_summary(row, detail=True), parent=self.root)
            return
        if row["total"]:
            self.modify("repair", 0)
        else:
            self.modify("undo" if row["accepted_at"] else "accept")

    def initial_angle(self):
        row = self.current
        return row["guess"] if row["action"] == "question" else row["total"]

    def display_angle(self):
        # 单页标题相对首次原图；拼接参数、后台写回只作用于现书。
        return (self.initial_angle() + self.preview_delta) % 360

    def book_delta(self):
        return (self.display_angle() - self.current["total"]) % 360

    def adjusting(self):
        return self.preview_delta or (self.inbox and (
            self.inline.shifted or self.inline.move_future is not None or self.inline.spread is not None
            or any(self.inline.angles[i] != self.inline.neighbor_default(i) for i in (0, 2))))

    def turn(self, angle):
        if (self.busy or self.app.closing or not self.images or self.current.get("replaced_by")
                or self.current["action"] in ("rejected_pair", "queued_turn")
                or self.inline.spread is not None or self.inline.shifted or self.inline.move_future):
            return
        # 仅转动内存预览。数据库中的建议和已写回角度保持不变。
        left, right = self.images
        self.images = left, right.rotate(-angle, expand=True)
        self.preview_delta = (self.preview_delta + angle) % 360
        self.preview_labels()
        self.draw()
        self.buttons(True)

    def preview_labels(self):
        row = self.current
        if row["action"] == "queued_turn":
            text = ("转向已保存，同书待办处理完会自动写回。无需重复确认。" if row["error"] is None else
                    f"转向已保存，可点「重试失败」。{row['error']}")
            self.notice.set(f"{self.page_label}    {text}".strip())
            return
        if row["action"] == "rejected_pair":
            text = "点击原页可放大。退回待处理后可重新试拼。"
            if reason := row.get("review_reason"):
                text += "    依据 · " + reason
            self.notice.set(text)
            return
        question = row["action"] == "question"
        initial = self.initial_angle()
        if self.preview_delta:
            total = self.display_angle()
            self.captions[1].set(f"旋转预览 · 相对原图{TURNS[total]}（未提交）")
            text = "仅预览，可继续旋转。点「接受修改」确认右图，切换页面会放弃预览。"
        else:
            self.comparison_labels(question, initial)
            text = "旋转只预览，点「接受修改」确认右图。点击图片可放大。"
            if question and row["accepted_at"]:
                text = "已保留原图。可退回待处理，也可试转后点「接受修改」。"
            elif not initial:
                text = "原图正确可点「保留原图」。旋转只预览，点「接受修改」才写回。"
            if row.get("review_reason"):
                text = "AI 复核 · " + row["review_reason"]
            elif row.get("layout_only") and row.get("review_stage") not in AI_TIMED:
                text = "仅回查拼接，保留已确认的方向。可点「看前后页」核对横拼和竖拼。"
            elif row.get("review_stage") == "waiting":
                text = "在聊天中说「复核漫画」，或直接处理。点「接受修改」才会写回旋转。"
            elif row.get("review_stage") == "sending":
                text = "等待 AI 确认收到缩略图，超时后可重新领取。你可以直接处理。"
            elif row.get("review_stage") == "in_flight":
                text = "AI 已确认收到缩略图，正在复核。你仍可直接操作，确认后以你的选择为准。"
            if row.get("join_info"):
                self.arrange_originals(row)
                joined = json.loads(row["join_info"])
                text = "点击原页可分别放大。两张预览均由拼接结果按记录拆分还原。"
                if row.get("trim_pending"):
                    text = "该页已有后台操作，写回后将刷新预览。"
                elif any(joined.get("trim", [])):
                    color = "黑" if joined.get("black_edge") else "白"
                    gap = f"已移除新增的 {joined['gap']} 像素间距，" if joined.get("gap") else ""
                    text = f"接缝已去{color}边。左侧预览{gap}在裁切处补回{color}色，点击可放大。"
                elif joined.get("gap"):
                    text = f"左侧预览已移除接缝新增的 {joined['gap']} 像素间距，点击可放大。"
        if self.inbox:
            if self.inline.shifted:
                center = Path(self.inline.pages.names[1]).name
                pending = Path(row["name"]).name
                text = ("中图已排队，可继续翻页或点「返回待办」。" if not self.inline.can_turn(1) else
                        "只提交预览中的两页，按 Esc 返回。" if self.inline.spread else
                        "中图的转向还没写回。方向不对就继续右转，再点该页的"
                        f"「{self.inline.turn_action(1)}」。点「返回待办」回到原页。" if self.inline.queued_turn(1) else
                        "试转后点该页的「接受转向」只提交这一页。点「返回待办」回到原页。")
                self.notice.set(f"中图 {center}  ·  待办 {pending}  ·  {text}")
                return
            if self.inline.spread is not None:
                text = "检查两页的顺序、方向和接缝。点「接受拼接」直接提交，按 Esc 返回。"
            elif pair := row.get("pair"):
                order = self.inline.suggested_order()
                preview = "预览纵拼" if pair["vertical"] else "预览横拼"
                dismiss = "返回列表" if self.deferred_list else "不拼接"
                if self.inline.pages and not order:
                    text = "建议的两页已不相邻或暂时不能拼接，请核对后重新扫描本书。"
                elif self.book_delta() or any(i in order for i in self.inline.turn_sides):
                    text = f"只改一页，点该页「接受转向」并取消配对。要合并，点「{preview}」按配对方向试拼。"
                    if len(row.get("single_turns", {})) == 2:
                        text += "另一页仍可单独确认。"
                else:
                    text = f"点中间的「{preview}」核对接缝。两页各自完整就点「{dismiss}」。"
                    if order and not pair["vertical"] and (order[0] > order[1]) != self.inline.rtl:
                        text += "中间按钮沿用原建议顺序，两侧按钮按当前阅读方向预览。"
                if evidence := review_evidence(row) or pair.get("reason"):
                    text += "    依据 · " + evidence
            elif check := join_check(row):
                delta = self.book_delta()
                axis = check_axis(check, delta)
                preview = "预览横拼或纵拼" if axis is None else "「预览纵拼」" if axis else "「预览横拼」"
                action = single_action(row, delta)
                if self.inline.future and not self.inline.poll_id and not self.inline.pages:
                    text = f"无法读取相邻页。请检查原书，或点「{action}」只处理当前页。"
                elif self.inline.pages and not (self.inline.images[0] or self.inline.images[2]):
                    text = f"没有相邻页，点「{action}」只处理当前页。"
                else:
                    text = f"选与中图连贯的邻页，点该页下方的{preview}。不连贯就点「{action}」。"
                if evidence := review_evidence(row):
                    text += "    依据 · " + evidence
            elif direction_check(row):
                text = ("试转未提交。方向正确点「接受转向」，也可点「原图」还原预览。" if self.book_delta() else
                        "中图方向正确就点「保留原向」。需要调整时先右转，再点「接受转向」。")
                text += "    依据 · " + review_evidence(row)
            elif self.preview_delta:
                text = "试转未提交。点「接受」只确认中间页的当前朝向。"
            elif question and initial and row.get("review_reason"):
                text = "中图已按建议试转。方向正确点「接受」，想看原向点「原图」。    依据 · " + review_evidence(row)
            elif not row.get("review_reason") and row.get("review_stage") not in AI_TIMED:
                if row.get("layout_only"):
                    text = "仅回查拼接，默认沿用现书方向。"
                elif Path(row["path"]).suffix.lower() in PACKAGES:
                    text = "点「接受」只确认中间页。拼接请点相邻页下方的按钮，预览后再确认。"
                else:
                    text = "散图只处理当前页。试转后点「接受」确认当前朝向。"
            order = self.inline.suggested_order()
            sides = [self.inline.turn_action(i) for i in self.inline.turn_sides if i not in order]
            if sides and not self.inline.spread:
                actions = "或".join(f"「{action}」" for action in dict.fromkeys(sides))
                text = f"邻页试转未提交，点该页的{actions}只提交这一页。    " + text
        self.notice.set(f"{self.page_label}    {text}".strip())

    def accept_right(self):
        row = self.current
        if not row or row["action"] in ("rejected_pair", "queued_turn"):
            return
        if row["action"] == "question":
            angle = (row["guess"] + self.preview_delta) % 360
            if angle:
                self.modify("confirm", angle)
            elif self.preview_delta and not row["accepted_at"]:
                self.modify("accept")
        elif self.preview_delta:
            # 已写回的页以当前方向为基准，队列负责合并之前的累计角度。
            self.modify("confirm", self.preview_delta)
        elif row["total"]:
            self.modify("undo" if row["accepted_at"] else "accept")

    def buttons(self, enabled):
        row = self.current
        enabled = enabled and not self.app.stopping
        queued = bool(row and row["action"] == "queued_turn")
        active = bool(enabled and not self.app.closing and row and not queued and not row["replaced_by"] and self.images)
        rejected = bool(row and row["action"] == "rejected_pair")
        enable_inline = active and self.inbox and not rejected
        if self.inline.enabled != enable_inline:
            self.inline.enabled = enable_inline
            self.inline.resize()
        active = active and not self.inbox and not row.get("pair")
        turned = bool(row and row.get("total"))
        undo = rejected or bool(row and row.get("accepted_at"))
        joined = row and row.get("join_info")
        self.original.configure(text="现书方向" if queued else "拼接详情" if joined else "恢复原图" if turned else
                                "退回待处理" if undo else "保留原图",
                                state="normal" if active or joined and not self.app.closing else "disabled")
        active = active and not rejected
        can_compare = active and Path(row["path"]).suffix.lower() in PACKAGES
        self.neighbor_button.configure(state="normal" if can_compare else "disabled")
        if joined:
            # 整张转向过的拼接记录仍可去白边，按原拼接轴裁切后恢复现书角度。
            can_trim = (enabled and not self.app.closing and self.images and not self.preview_delta
                        and not row.get("trim_pending") and not row["absorbed"] and not row["other_book"]
                        and row["current_total"] in TURNS)
            if can_trim:
                details = json.loads(joined)
                can_trim = not (details.get("gap") or details.get("black_edge"))
            self.trim_button.grid()
            self.trim_button.configure(state="normal" if can_trim else "disabled")
        else:
            self.trim_button.configure(state="disabled")
            self.trim_button.grid_remove()
        can_accept = bool(active and (turned or row.get("guess") or self.preview_delta))
        if can_accept and undo and row["action"] == "question" and not (row["guess"] + self.preview_delta) % 360:
            can_accept = False
        self.accept.configure(text="已确认转向" if queued else
                              "退回待处理" if undo and turned and not self.preview_delta else "接受修改",
                              state="normal" if can_accept else "disabled")
        for btn in self.fixes:
            btn.configure(state="normal" if active else "disabled")

    def task(self, function, callback, saving=False, *, page=None):
        self.busy = True
        self.generation += 1
        self.buttons(False)
        future = self.pool.submit(function)
        self.future = future

        def finish():
            if self.future is not future:
                return
            if not future.done():
                self.root.after(45, finish)
                return
            self.busy = False
            if page is not None and self.table.selection() != (str(page),):
                # 包括读图失败的情况。用户已经换页，旧结果和错误提示都不能覆盖新选择。
                self.select()
                self.after_task()
                return
            try:
                result = future.result()
            except Exception as exc:
                if saving and self.app.stopping:
                    self.app.stop_save_error = "最后一次操作未能确认保存，请核对待处理记录"
                self.notice.set(f"操作失败，{exc}")
                if not self.app.closing:
                    messagebox.showerror("漫画校正", str(exc), parent=self.root)
                elif saving:
                    messagebox.showerror("漫画校正", f"关闭前未能确认最后一次操作已保存，请重开后核对。\n{exc}",
                                         parent=self.root)
                self.buttons(True)
                self.after_task()
                return
            callback(result)
            self.after_task()
        self.root.after(30, finish)

    def after_task(self):
        if self.busy or self.app.closing:
            return
        if self.requested is not None:
            self.requested = None
            self.load()
        elif self.live_pending:
            self.root.after_idle(self.refresh_live)

    def refresh_live(self):
        self.live_pending = True
        if (self.busy or self.live_running or self.app.closing or
                self.app.tabs.select() != str(self.app.history_tab)):
            return
        self.live_pending = False
        self.load(live=True)

    def update_expiry(self):
        # 倒计时只用已有记录。最早一条过期时再异步更新，避免轮询网络盘。
        if not self.next_expiry:
            return
        now = int(time.time())
        if now >= self.next_expiry:
            self.next_expiry = 0
            self.refresh_live()
        elif now != self.clock_second:
            self.clock_second = now
            if not self.deferred_list and self.current and self.current.get("review_stage") in AI_TIMED:
                self.describe(self.current)

    def load(self, action=None, angle=None, live=False, *, join=None, neighbor=None, turn_name=None):
        if self.app.closing or (self.app.stopping and action):
            return
        if self.busy:
            if not action:
                self.requested = True
            return
        index = self.table.index(self.table.selection()[0]) if self.table.selection() else 0
        edit = self.current["id"] if self.current else None
        if not live and not action:
            self.limit = CHUNK
            self.query = self.search.get().strip()
        query = self.query
        mode = MODES[self.mode.get()]
        inbox = mode == "inbox"
        side_turn = action in ("neighbor_turn", "change_turn")
        focus = edit if live or side_turn or action == "trim" else None
        # 当前条目消失后，按原书的正文位置续看。不沿用旧列表的下一条 ID，
        # 否则会越过刚从配对中恢复的方向建议，或在 AI 同时移除条目时跳页。
        anchor = self.current.get("inbox_key") if inbox and self.current and (action or live) else None
        # 去白边直接更新已有拼接记录，保留正在查看的列表及筛选。
        writing = side_turn or action in ("repair", "confirm", "join", "pair_turn")
        turn_row = (history.focus_pair(self.current, turn_name or self.current["name"])
                    if action == "pair_turn" else None)
        rejected = self.current if action == "reopen_rejected" else None
        if action in ("undo", "reopen_rejected") and mode in ("accepted", "noop") and index+1 < len(self.rows):
            focus = self.rows[index+1]["id"]
        join_spec = None
        if join:
            # 对照期间主列表可能已刷新或换页，仅提交打开窗口时的记录和书版本。
            target, join_spec = join
            if target != edit or (neighbor and self.current["name"] not in join_spec["names"]):
                # 浏览到其它两页拼接，原待办没有参与时仍保留该选择。
                focus = edit
            edit = target
        if writing and not inbox:
            mode, query, index = "inbox", "", 0
        limit = self.limit
        if not (live or action) and self.order_future and self.order_future.done():
            self.order_future = None  # 主动刷新时可以再试一次之前被占用的书。
            self.order_skipped.clear()
        preparing = mode == "inbox" and (not self.order_future or not self.order_future.done())
        if not live:
            self.notice.set("正在保存操作…" if action else "正在读取修改记录…")

        def display(result):
            rows, total, pending, full, queue_status, waiting = result
            self.app.show_pending(pending, waiting)
            if action == "change_turn" and not angle:
                # 队列因此清空时没有写回任何内容，不能提示写回完成。
                self.app.cancel_notice = f"已撤下 {Path(neighbor[1]).name} 的转向，原书未改动"
            self.app.show_jobs(queue_status)
            loaded = len(rows)
            if preparing and not self.app.closing:
                rows = self.ordered_prefix(rows, focus)
            sorting = len(rows) < loaded
            if writing and not inbox and not self.requested:
                self.mode.set("待处理")
                self.query = ""
                self.search.set("")
            summary = f"待处理 {pending}" if mode == "inbox" else f"全部 {full}"
            if query:
                summary += f"  ·  筛选后 {total}"
            if sorting:
                summary += "  ·  正在整理页序"
            elif mode == "inbox" and any(row["order_missing"] for row in rows):
                summary += "  ·  部分页序未取得"
            elif total > len(rows):
                summary += f"  ·  已加载 {len(rows)}"
            self.info.set(summary)
            self.first.configure(state="normal" if total else "disabled")
            self.next_expiry = min((row["review_until"] for row in rows
                                    if row.get("review_stage") in AI_TIMED), default=0)
            # 重试或撤回失败拼接不改变书的时间戳，侧栏仍要恢复成正确的页数。
            reload_sides = (self.failed_jobs != queue_status[1] and self.inline.pages
                            and any(self.inline.pages.reserved))
            self.failed_jobs = queue_status[1]
            if live and not reload_sides and rows and rows == self.rows and total == self.total:
                return
            if (live and self.inbox and self.current and self.adjusting()
                    and self.current.get("review_stage") in AI_STAGES
                    and not any(row["id"] == self.current["id"] for row in rows)):
                # AI 在试转或拼接时保留了当前页。保留这次操作，换页或提交时再同步列表。
                self.deferred_list = True
                self.info.set(summary + "  ·  当前页仍可手动确认")
                if self.current.get("pair"):
                    self.headline.set("配对已从待办移除，仍可按预览手动确认拼接")
                    self.inline.update_controls()
                else:
                    self.headline.set("AI 已保留当前页，你仍可按预览提交本次操作")
                return
            self.deferred_list = False
            old = {r["id"]: r for r in self.rows}
            top = round(self.table.yview()[0] * len(self.rows))
            top_id = self.rows[top]["id"] if top < len(self.rows) else None
            self.rows, self.total = rows, total
            self.limit = max(self.limit, len(rows))
            fallback = min(index, len(rows)-1) if action or live else 0
            positions = {r["id"]: i for i, r in enumerate(rows)}
            if mode == "inbox":
                index_in_list = history.inbox_index(rows, focus, anchor)
                if anchor and self.current.get("pair") and focus not in positions:
                    # 递补配对有可能从原配对的前一页开始，优先留在原来这两页附近。
                    members = self.current["name"], self.current["partner"]
                    index_in_list = next((i for i, row in enumerate(rows)
                                          if row["path_key"] == self.current["path_key"]
                                          and (row["name"] in members or row.get("partner") in members)),
                                         index_in_list)
            else:
                index_in_list = positions.get(focus, fallback)
            same = (live and rows and self.current and self.images and
                    all(self.current.get(k) == rows[index_in_list].get(k) for k in
                        ("id", "accepted_at", "replaced_by", "name", "path", "angle", "total",
                         "basis", "join_info", "pair", "partner", "display_names")))
            keep = (same and not reload_sides and self.preview_stamp == rows[index_in_list].get("current_stamp")
                    and self.current.get("single_turns") == rows[index_in_list].get("single_turns"))
            untouched = (neighbor and rows and self.current
                         and (side_turn or self.current["name"] not in join_spec["names"])
                         and self.current["id"] == rows[index_in_list]["id"])
            trial = self.inline.snapshot() if self.inbox and (untouched or same and not keep and self.adjusting()) else None
            if not keep:
                self.current = self.images = None
                self.preview_delta = 0
                self.inline.clear()
                self.layout(mode == "inbox")
                self.draw()
                self.buttons(False)
            # 项目 ID 来自 SQLite，新增和移除页面不会让其余行改变身份。
            removed = old.keys() - positions.keys()
            if removed:
                self.table.delete(*map(str, removed))
            for row in rows:
                key = row["id"]
                if old.get(key) == row:
                    continue
                values, tag = record_labels(row)
                if key in old:
                    self.table.item(str(key), values=values, tags=(tag,))
                else:
                    self.table.insert("", "end", iid=str(key), values=values, tags=(tag,))
            if rows:
                self.table.set_children("", *map(str, positions))
                selected = str(rows[index_in_list]["id"])
                if keep:
                    old_guess = self.current.get("guess")
                    self.current = rows[index_in_list]
                    if self.inbox and self.inline.rtl != reading_rtl(self.current):
                        self.inline.arrange(reading_rtl(self.current))
                    if self.current["action"] == "question" and self.current["guess"] != old_guess:
                        # 试转任一页或检查接缝期间保留中图，避免预览和实际提交出现偏差。
                        guess = self.current["guess"]
                        if self.adjusting():
                            self.preview_delta = (old_guess + self.preview_delta - guess) % 360
                        else:
                            left = self.images[0]
                            self.images = left, left.rotate(-guess, expand=True)
                        self.draw()
                    self.describe(self.current)
                    self.preview_labels()
                    self.buttons(True)
                    if self.inbox:
                        # AI 可能只改变了待办类型，角度和选中页都没变。
                        self.inline.update_controls()
                self.table.selection_set(selected)
                self.table.focus(selected)
                if live and keep and top_id in positions:
                    self.table.yview_moveto(positions[top_id] / len(rows))
                else:
                    if not action:
                        self.table.yview_moveto(0)
                    self.table.see(selected)
                if not keep:
                    self.select(trial=trial)
            elif sorting:
                self.headline.set("正在按阅读顺序整理待办…")
                self.details.set("先显示最早扫描的书，按正文页序逐卷加载。")
                self.notice.set("只读取书内目录和正文引用，不重新检测漫画。")
            else:
                self.captions[0].set("原图")
                self.captions[1].set("修改后")
                empty = {"inbox": "目前没有待处理的页面",
                         "accepted": "没有已接受的修改", "noop": "暂无不操作记录"}
                self.headline.set("没有匹配的记录" if query else empty[mode])
                if query:
                    self.details.set("点击“清除筛选”清空搜索条件。")
                    self.notice.set("可以按书名、路径或页名查找。")
                elif mode == "noop":
                    self.details.set("这里显示已保留的单页和选择不拼接的两页。")
                    self.notice.set("可按任一页名查找，也可将记录退回待处理。")
                elif mode == "accepted":
                    self.details.set("已接受的修改和拼接结果会出现在这里。")
                    self.notice.set("可以按拼接前任一页的页名查找拼接结果。")
                else:
                    self.details.set("需要你确认方向的页面会出现在这里。")
                    self.notice.set("处理过的页面仍可在“已接受”或“不操作”中查阅。")

        def fetch():
            return history_task(self.app.workspace, mode, query, limit, action, edit, angle,
                                focus, self.app.worker.wake, join_spec=join_spec, neighbor=neighbor,
                                turn_row=turn_row, anchor=anchor, rejected=rejected)
        if not live:
            self.task(fetch, display, saving=bool(action))
            return
        # 自动刷新不锁定任何按钮。用户先切换页面或执行操作时丢弃旧快照。
        generation = self.generation
        self.live_running = True
        future = self.pool.submit(fetch)
        def finish():
            if not future.done():
                self.root.after(55, finish)
                return
            self.live_running = False
            if self.app.closing:
                return
            if generation == self.generation:
                try:
                    display(future.result())
                except Exception as exc:
                    self.notice.set(f"更新列表失败，{exc}")
            else:
                self.live_pending = True
            self.after_task()
        self.root.after(30, finish)

    def modify(self, action, angle=None, *, turn_name=None):
        if (self.busy or not self.current or not self.images
                or self.table.selection() != (str(self.current["id"]),)):
            return
        if self.current["action"] == "queued_turn":
            return
        if (self.current["action"] == "rejected_pair") != (action == "reopen_rejected"):
            return
        if bool(self.current.get("pair")) != (action in ("dismiss_pair", "pair_turn")):
            return
        self.load(action, angle, turn_name=turn_name)

    def describe(self, row):
        if row["action"] == "queued_turn":
            status = "写回失败" if row["error"] is not None else "待写回"
            turn = TURNS[row["angle"]]
            self.headline.set(f"已接受转向   ·   {turn}   ·   {status}   ·   {row['time']}")
            self.details.set(f"{row['path']}    /    {row['name']}")
            self.captions[0].set("现书方向")
            self.captions[1].set(f"已确认转向 · {turn}（{status}）")
            return
        if row["action"] == "rejected_pair":
            parts = ("不拼接", row.get("source_label"), row["time"])
            self.headline.set("   ·   ".join(filter(None, parts)))
            self.details.set(row["path"])
            for label, name in zip(self.captions, row["display_names"]):
                label.set("原页 · " + name)
            return
        if self.inbox and self.inline.shifted:
            center = self.inline.pages.names[1]
            self.headline.set(f"查看相邻页   ·   {Path(center).name}   ·   原待办 {Path(row['name']).name}")
            self.details.set(f"{row['path']}    /    {center}")
            return
        question = row["action"] == "question"
        if pair := row.get("pair"):
            sides = "上下" if pair["vertical"] else "左右"
            parts = [f"{side} {Path(name).name} {TURNS[angle]}"
                     for side, name, angle in zip(sides, pair["names"], pair["angles"])]
            title = "   ·   ".join([spread_label(row), *parts])
            if row.get("single_turns"):
                title = "可单独转向，也可预览" + title
            status = "未写回"
        elif question:
            status = "已保留" if row["accepted_at"] else "未写回"
            if row["accepted_at"] and row.get("source_label"):
                status += "   ·   " + row["source_label"]
            guess = row["guess"]
            title = {0: "原向" if row["accepted_at"] else "待处理 · 暂无旋转建议",
                     90: "建议右转 90°", 180: "建议旋转 180°",
                     270: "建议左转 90°（顺时针 270°）"}[guess]
        else:
            status = ("已被后续拼接替代" if row.get("absorbed") else
                      "已被修复" if row["replaced_by"] else "已接受" if row["accepted_at"] else "已写回")
            source = "手动修复" if row["action"] == "manual" else "自动校正"
            change = ("两页已拼接" if row.get("join_info") else
                      "已恢复原图" if not row["total"] else f"相对原图顺时针 {row['total']}°")
            title = f"{source}   ·   {change}"
            if row.get("join_info"):
                method = "纵向拼接" if json.loads(row["join_info"])["vertical"] else "横向拼接"
                title = f"{method}   ·   {Path(row['path']).name}"
        if label := join_check(row):
            title = f"{label} · 请选择相邻页试拼" if not row.get("guess") else f"{label} · 先核对中图方向，再选邻页试拼"
        elif direction_check(row):
            title = "方向不确定 · 请核对中间页"
        stage = row.get("review_stage")
        if stage in AI_STAGES:
            status = AI_STAGES[stage]
            if stage in AI_TIMED:
                left = max(0, row["review_until"] - int(time.time()))
                status += f" · 剩余 {left // 60}:{left % 60:02d}"
            status += " · 可手动处理"
        self.headline.set(f"{title}   ·   {status}   ·   {row['time']}")
        self.details.set(join_summary(row) if row.get("join_info") else f"{row['path']}    /    {row['name']}")

    def select(self, event=None, *, trial=None):
        if self.app.closing or not self.table.selection():
            return
        if self.busy:
            return
        idx = self.table.index(self.table.selection()[0])
        if idx >= len(self.rows):
            return
        row = self.rows[idx]
        if self.current and self.current["id"] == row["id"] and self.images:
            return
        if self.deferred_list:
            self.live_pending = True
            self.deferred_list = False
        self.inline.clear()
        rejected = row["action"] == "rejected_pair"
        self.layout(self.mode.get() == "待处理" and not row.get("join_info") and not rejected)
        self.current = row
        if self.inbox:
            self.inline.arrange(reading_rtl(row))
        self.images = None
        self.preview_delta = 0
        self.page_label = ""
        self.buttons(False)
        self.draw()
        self.describe(row)
        if not rejected and row["action"] != "queued_turn":
            self.comparison_labels(row["action"] == "question", row.get("guess"))
        if row.get("join_info"):
            self.arrange_originals(row)
        if row.get("absorbed"):
            self.notice.set("这条记录已被后续拼接替代，请在「已接受」查看最新拼接结果。")
            return
        if Path(row["path"]).suffix.lower() == ".pdf":
            self.notice.set("PDF 仅保留历史记录，不再读取或修改。")
            return
        self.notice.set("正在读取两张原页…" if rejected else
                        "正在读取当前页…" if self.inbox else "正在读取原图与修改效果…")

        def show(result):
            if self.app.closing:
                return
            if isinstance(result, str):
                self.preview_labels()
                self.notice.set(f"{self.notice.get()}    {result}")
                return
            a, b, number, source = result
            if rejected or source["action"] == "queued_turn" or source.get("join_info"):
                self.current = source
                self.describe(source)
            self.images = (a, b)
            self.preview_stamp = source["current_stamp"]
            self.page_label = number
            if self.inbox:
                if trial and a == trial.original:
                    self.images = a, trial.current
                    self.preview_delta = (trial.angles[1] + row["total"] - self.initial_angle()) % 360
                    self.start_comparison(self.inline, trial=trial)
                else:
                    self.start_comparison(self.inline)
            self.preview_labels()
            self.draw()
            self.buttons(True)
            if not rejected and not number and not self.app.closing and Path(row["path"]).suffix.lower() == ".epub":
                # 扫描 EPUB 书脊可能需要几百次网络读取，先显示图片和操作按钮。
                if self.index_future:
                    self.index_future.cancel()
                future = self.index_pool.submit(page_number, source)
                self.index_future = future
                def fill():
                    if self.app.closing or future is not self.index_future or not self.current or self.busy:
                        return
                    if self.current["id"] != row["id"]:
                        return
                    if not future.done():
                        self.root.after(100, fill)
                    elif not future.cancelled():
                        self.page_label = future.result()
                        self.preview_labels()
                self.root.after(100, fill)
        def read():
            try:
                return pictures(self.app.workspace, row)
            except (OSError, ValueError, KeyError) as exc:
                # 打开队列预览时，后台可能刚替换现书。由队列通知刷新，避免弹窗打断操作。
                if row["action"] != "queued_turn":
                    raise
                return str(exc)

        self.task(read, show, page=row["id"])

    def resize(self, event):
        if self.redraw:
            self.root.after_cancel(self.redraw)
        self.redraw = self.root.after(100, self.draw)

    def draw(self):
        if self.redraw:
            self.root.after_cancel(self.redraw)
            self.redraw = None
        self.photos = []
        if self.inbox and self.images:
            if self.inline.shifted:
                return
            self.inline.images[1] = self.images[1]
            self.inline.angles[1] = self.book_delta()
            self.inline.update_controls()
            if self.inline.spread is None:
                self.inline.draw_page(1)
            return
        pair = bool(self.images and self.current and self.current.get("join_info"))
        if pair and not self.before_pane.winfo_manager():
            self.canvases[0].pack_forget()
            self.before_pane.pack(fill="both", expand=True)
        elif not pair and self.before_pane.winfo_manager():
            self.before_pane.pack_forget()
            self.canvases[0].pack(fill="both", expand=True)
        for i, canvas in enumerate(self.before_canvases):
            canvas.delete("all")
            if pair:
                self.photos.append(fit_picture(canvas, self.images[0][i]))
        for i, canvas in enumerate(self.canvases):
            canvas.delete("all")
            if self.images and (i or not pair):
                self.photos.append(fit_picture(canvas, self.images[i]))

    def zoom_origin(self, index):
        if self.images and self.current.get("join_info"):
            Zoom(self.root, self.images[0][index], self.before_headers[index]["text"])

    def zoom(self, i):
        if self.images and (i or not self.current.get("join_info")):
            Zoom(self.root, self.images[i], self.captions[i].get())

    def show_neighbors(self):
        if self.busy or self.app.closing or not self.images or self.neighbor_button.instate(["disabled"]):
            return
        if self.neighbor_window:
            self.neighbor_window.close()
        self.start_comparison()

    def start_comparison(self, inline=None, *, trial=None):
        row = self.current
        path, name = Path(row["path"]), row["name"]
        # 中图已经可操作。邻页异步读取，独立书锁和线程不占用列表或单页提交。
        future = None
        if path.suffix.lower() in PACKAGES:
            future = book_preview(self.neighbor_pool, self.app.workspace, path,
                                  load_neighbors, self.app.workspace, path, name, self.preview_stamp)

        detect = JoinPreviews(self.join_pool, self.ahead_pool, self.app.workspace, path)

        def submit(window, spec):
            if self.app.closing:
                return
            if self.app.stopping:
                messagebox.showinfo("漫画校正", "正在安全停止，请完成后再点「接受拼接」。", parent=window.win)
                return
            if inline:
                if (self.busy or not self.current or self.current["id"] != row["id"]
                        or self.table.selection() != (str(row["id"]),)
                        or self.preview_stamp != spec["stamp"]):
                    return
            elif window is not self.neighbor_window:
                return
            elif self.busy:
                messagebox.showinfo("漫画校正", "正在保存其他操作，请稍后再点「接受拼接」。", parent=window.win)
                return
            # AI 可能已取消配对，此时手动确认仍以用户预览过的现书位置和版本为准。
            detached = inline and (window.shifted or row.get("pair") and
                                   (self.deferred_list or name != row["pair"]["first"]))
            neighbor = (path, window.pages.names[1]) if detached else None
            self.load("join", join=(row["id"], spec), neighbor=neighbor)
            if not inline:
                window.close()

        args = (self.images[1], self.book_delta(), self.preview_stamp, future,
                None if row.get("join_info") else submit, detect)
        if inline:
            inline.show(*args, trial=trial)
        else:
            self.neighbor_window = NeighborWindow(self.root, path, name, *args, rtl=reading_rtl(row),
                                                  on_order=lambda rtl: self.set_order(row, rtl))

    def show_trim(self):
        if (self.busy or self.app.closing or not self.images or not self.current.get("join_info")
                or self.trim_button.instate(["disabled"])):
            return
        if self.trim_window:
            self.trim_window.close()
        row = self.current
        path = Path(row["path"])
        future = book_preview(self.neighbor_pool, self.app.workspace, path, spread.preview_trim, row)

        def submit(window, spec):
            if self.app.closing or window is not self.trim_window:
                return
            if self.app.stopping:
                messagebox.showinfo("漫画校正", "正在安全停止，请完成后再点「接受去白边」。", parent=window.win)
                return
            if self.busy:
                messagebox.showinfo("漫画校正", "正在保存其他操作，请稍后再点「接受去白边」。", parent=window.win)
                return
            self.load("trim", join=(row["id"], spec))
            window.close()

        self.trim_window = TrimWindow(self.root, row, self.images[1], future, submit)


class App:
    def __init__(self, root, state=PROJECT, home=HOME, library=LIBRARY, *, precheck=False):
        self.root, self.state, self.home, self.library = root, state, home, library
        self.workspace = Workspace(state, precheck=precheck)
        self.resources = ExitStack()
        self.job_changed = Event()
        self.worker = jobs.RepairWorker(self.workspace, home, library, self.job_changed.set, defer_inbox=True)
        self.bridge = (Bridge(self.workspace, home, library, self.job_changed.set)
                       if precheck and os.name == "nt" else None)
        self.bridge_warning = ""
        self.waiting_count = 0
        self.job_future = None
        self.had_jobs = False
        self.queued_jobs = 0
        self.stopping = None
        self.close_after_stop = self.scan_error = False
        self.stop_save_error = ""
        self.detector_factory = None
        self.closing = self.closed = False
        self.scale = max(1, min(root.winfo_fpixels("1i")/96, root.winfo_screenwidth()/1350, 2))
        theme.apply(root, self.scale)
        self.tabs = ttk.Notebook(root)
        self.run_tab, self.history_tab = ttk.Frame(self.tabs), ttk.Frame(self.tabs)
        self.tabs.add(self.run_tab, text="  扫描校正  " if precheck else "  自动校正  ")
        self.tabs.add(self.history_tab, text="  修改记录  ")
        self.run = Window(root, self.run_tab, self)
        ttk.Label(root, textvariable=self.run.live, anchor="w", width=1, padding=(14, 7),
                  background=theme.WELL, foreground=theme.SECONDARY).pack(side="bottom", fill="x")
        strip = ttk.Frame(root, padding=(14, 3))
        strip.pack(side="bottom", fill="x")
        self.job_text = tk.StringVar(value="正在读取后台写回队列…")
        self.retry_button = ttk.Button(strip, text="重试失败", state="disabled", command=self.retry_jobs)
        self.retry_button.pack(side="right")
        self.failed_tasks = {}
        self.cancel_notice = ""
        self.stop_queue_error = None
        self.failure_bar = ttk.Frame(root, padding=(14, 3))
        ttk.Label(self.failure_bar, text="失败任务").pack(side="left")
        self.cancel_joins = ttk.Button(self.failure_bar, text="撤回所选任务", state="disabled",
                                       command=self.cancel_failed_join)
        self.cancel_joins.pack(side="right")
        self.failed_choice = ttk.Combobox(self.failure_bar, state="readonly", width=1)
        self.failed_choice.pack(side="left", fill="x", expand=True, padx=8)
        self.failed_choice.bind("<<ComboboxSelected>>", self.update_cancel_button)
        self.job_label = ttk.Label(strip, textvariable=self.job_text, width=1, anchor="w")
        self.job_label.pack(side="left", fill="x", expand=True)
        self.tabs.pack(fill="both", expand=True)
        self.review = Review(self, self.history_tab)
        self.tabs.bind("<<NotebookTabChanged>>", self.tab_changed)
        root.protocol("WM_DELETE_WINDOW", self.close)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(round(1320 * self.scale), sw-40)
        h = min(round(850 * self.scale), sh-105)
        # 高 DPI 小屏上仍为拼接预览的四行操作按钮和图像留出高度。
        min_h = max(round(560 * self.scale), 430 + round(156 * root.winfo_fpixels("1i") / 96))
        root.minsize(min(round(1000 * self.scale), w), min(min_h, h))
        root.geometry(f"{w}x{h}+{(sw-w)//2}+{max(0, (sh-h-55)//2)}")

        self.restore_targets()
        self.job_poll = root.after(120, self.poll_jobs)

    def restore_targets(self):
        if self.closing:
            return
        def read():
            # 窗口存续期间共用同一连接，避免在网络盘上为每次点击重新打开数据库。
            db = self.resources.enter_context(self.workspace.use())
            with db.guard:
                return db.resume(), history.count(db, "inbox"), job_counts(db), precheck.waiting(db)
        self.restore = self.review.pool.submit(read)
        def display():
            if self.closing:
                return
            if not self.restore.done():
                self.root.after(60, display)
                return
            try:
                targets, pending, status, waiting = self.restore.result()
            except Busy:
                # 复核服务在窗口复核桥就绪前会直接占用登记库，每次只占几秒。取得后复核请求改由窗口代办。
                self.run.live.set("记录库正被另一个窗口、校正任务或复核服务使用，释放后自动载入…")
                self.root.after(1000, self.restore_targets)
                return
            except Exception as exc:
                self.run.live.set(f"无法读取上次进度，{exc}")
                self.show_job_error(exc)
                return
            self.show_jobs(status)
            self.worker.start()
            if self.bridge:
                self.bridge.start()
            if not self.run.busy:
                self.show_pending(pending, waiting)
                if targets and not self.run.touched:
                    self.run.add(targets)
                    if self.run.targets:
                        self.run.status.set("已载入上次未完成的任务，点击“开始校正”继续")
            else:
                self.job_changed.set()
        self.root.after(50, display)

    def show_job_error(self, error):
        self.job_label.configure(foreground=theme.ERROR)
        self.job_text.set(f"无法处理后台队列，{error}")
        self.retry_button.configure(state="disabled" if self.stopping else "normal")

    def show_failed_tasks(self, rows):
        tasks = {}
        for row in rows:
            pages = (f"拼接  {row['name']}  +  {row['partner']}" if row["partner"] is not None
                     else f"去白边  {row['name']}")
            label = f"#{row['id']}  ·  {Path(row['path']).name}  ·  {pages}  ·  {row['path']}"
            tasks[label] = row
        if tasks == self.failed_tasks:
            self.update_cancel_button()
            return
        selected = self.failed_choice.get()
        self.failed_tasks = tasks
        self.failed_choice.configure(values=list(tasks))
        self.failed_choice.set(selected if selected in tasks else "请选择要撤回的任务")
        if tasks:
            self.failure_bar.pack(side="bottom", fill="x", before=self.tabs)
        else:
            self.failure_bar.pack_forget()
        self.update_cancel_button()

    def update_cancel_button(self, event=None):
        enabled = (not self.closing and not self.stopping and not self.job_future
                   and self.failed_choice.get() in self.failed_tasks)
        self.cancel_joins.configure(state="normal" if enabled else "disabled")

    def show_jobs(self, status):
        queued, failed, error, cancellable, deferred = status
        changed = bool(self.queued_jobs) != bool(queued)
        self.queued_jobs = queued
        if changed:
            self.run.refresh()
        self.show_failed_tasks(cancellable)
        if self.worker.last_error:
            self.show_job_error(self.worker.last_error)
            return
        self.retry_button.configure(state="normal" if failed and not self.stopping else "disabled")
        self.job_label.configure(foreground=theme.ERROR if failed else theme.ACCENT)
        if queued or failed:
            self.cancel_notice = ""
            self.had_jobs = True
            text = f"后台写回  ·  剩余 {queued} 项"
            if deferred and not self.stopping:
                text += f"  ·  {deferred} 项已保存，等同书待办处理完自动写回，或点「安全停止」"
            if failed:
                text += f"  ·  失败 {failed} 项，操作已保留  ·  {error}"
            elif self.stopping:
                text += "  ·  正在完成已确认的操作"
            elif not deferred:
                text += "  ·  操作已保存，关闭后下次打开会继续"
        elif self.cancel_notice:
            text = self.cancel_notice
        elif self.had_jobs:
            text = "后台写回完成  ·  可在“修改记录”查看结果"
        else:
            text = "旋转只预览。点「接受」确认中间页，点「接受拼接」合并预览中的两页。"
        self.job_text.set(text)

    def retry_jobs(self):
        if self.closing or self.stopping or self.job_future:
            return
        self.retry_button.configure(state="disabled")
        if not self.worker.is_alive():
            self.restore_targets()
            return
        self.read_jobs(retry=True)

    def cancel_failed_join(self):
        label = self.failed_choice.get()
        task = self.failed_tasks.get(label)
        if task is None or self.closing or self.stopping or self.job_future:
            return
        if not messagebox.askyesno("撤回所选任务", f"只撤回以下任务？\n\n{label}\n\n其他任务保持不变。",
                                   parent=self.root, default=messagebox.NO):
            return
        # 确认框打开期间后台可能刷新列表，绝不按列表下标改选其他任务。
        if self.closing or self.stopping:
            return
        if self.job_future or self.failed_choice.get() != label or self.failed_tasks.get(label) != task:
            messagebox.showinfo("撤回所选任务", "任务列表正在更新或选择已变化，请重新确认。", parent=self.root)
            return
        self.cancel_joins.configure(state="disabled")
        self.read_jobs(cancel_id=task["id"])

    def read_jobs(self, retry=False, cancel_id=None):
        def read():
            with self.workspace.use() as db, db.guard:
                notice = ""
                if cancel_id is not None:
                    if jobs.cancel_failed_join(db, cancel_id):
                        notice = f"已撤回任务 #{cancel_id}，原书未改动"
                    else:
                        notice = f"任务 #{cancel_id} 状态已变化，未撤回"
                elif retry:
                    jobs.retry(db)
                    self.worker.last_error = ""
                    self.worker.wake()
                return history.count(db, "inbox"), job_counts(db), precheck.waiting(db), notice
        self.job_future = self.review.pool.submit(read)

    def begin_stop(self):
        # 先停扫描并等前台最后一次确认入库，再排空持久队列。不接管未确认的待办。
        self.stopping = "saving"
        self.scan_error = False
        self.stop_save_error = ""
        self.review.buttons(False)
        self.retry_button.configure(state="disabled")
        self.cancel_joins.configure(state="disabled")
        self.run.phase = "正在保存扫描进度…" if self.run.busy else "正在完成已确认的写回…"
        self.run.status.set(self.run.phase)
        self.run.live.set(self.run.phase)

    def advance_stop(self):
        if self.stopping == "saving":
            if self.run.busy or self.review.busy or not self.restore.done():
                return
            if not self.worker.is_alive():
                if self.restore.exception() or self.worker.ident is not None:
                    self.finish_stop("无法读取写回队列，请重试")
                    self.retry_button.configure(state="normal")
                return  # 读取上次进度成功后，窗口回调才会启动工作线程。
            self.stopping = "flushing"
            self.worker.flush()
        elif self.stopping == "flushing" and not self.worker.flushing():
            # 最后一笔的通知可能与旧的队列计数交错，必须重新查库才可提示完成。
            self.stopping = "checking"
            self.read_jobs()

    def finish_stop(self, error=""):
        self.stopping = None
        if self.stop_save_error:
            error = "  ·  ".join(filter(None, (error, self.stop_save_error)))
        if error:
            self.run.phase = error
        elif self.scan_error:
            self.run.phase = "已确认的操作已写回，扫描有错误，请查看明细"
        else:
            self.run.phase = "已安全停止，已确认的操作已写回，未确认的页面仍保留"
        self.run.finished = True
        self.run.status.set(self.run.phase + self.run.review_summary)
        self.run.live.set(self.run.status.get())
        self.run.refresh()
        self.review.buttons(not self.review.busy)
        if self.close_after_stop:
            self.close_after_stop = False
            if error:
                self.root.title("漫画朝向校正")
            else:
                self.root.after_idle(self.close)

    def poll_jobs(self):
        if self.closing:
            return
        self.review.update_expiry()
        if self.bridge and self.bridge.last_error and not self.bridge_warning:
            self.bridge_warning = "  ·  AI 连接失败，可手动处理"
            self.job_changed.set()
        if self.job_future and self.job_future.done():
            future, self.job_future = self.job_future, None
            try:
                pending, status, waiting, notice = future.result()
            except Exception as exc:
                if self.stopping == "checking":
                    self.finish_stop("无法确认后台写回结果，请重试")
                self.show_job_error(exc)
            else:
                if self.stopping == "checking":
                    queued, failed = status[:2]
                    issue = ("无法确认后台写回结果，请重试" if self.worker.last_error else
                             f"还有 {queued + failed} 项未写回，其中 {failed} 项失败，操作已保存，请重试"
                             if queued or failed else "")
                    self.finish_stop(issue)
                    self.stop_queue_error = issue if issue and self.run.phase == issue else None
                if notice:
                    self.cancel_notice = notice
                    if self.stop_queue_error and self.run.phase == self.stop_queue_error:
                        self.run.phase = f"{notice}  ·  仍有 {sum(status[:2])} 项未写回"
                        self.stop_queue_error = self.run.phase if any(status[:2]) else None
                self.show_jobs(status)
                if notice and any(status[:2]):
                    self.job_text.set(f"{notice}  ·  {self.job_text.get()}")
                self.show_pending(pending, waiting)
                self.review.refresh_live()
        if self.stopping and not self.job_future:
            self.advance_stop()
        if not self.job_future and self.job_changed.is_set():
            self.job_changed.clear()
            self.read_jobs()
        self.job_poll = self.root.after(120, self.poll_jobs)

    def show_pending(self, pending, waiting=None):
        if waiting is not None:
            self.waiting_count = waiting
        counts = f"待处理 {pending}  ·  其中等 AI 复核 {self.waiting_count}"
        self.tabs.tab(self.history_tab, text=f"  修改记录  ·  {counts}{self.bridge_warning}  ")
        self.run.update_counts(pending, self.waiting_count)

    def tab_changed(self, event):
        if self.tabs.select() == str(self.history_tab):
            if self.review.search.get() or self.review.query:
                self.review.reset_filter()
            else:
                self.review.refresh_live()

    def committed(self, pending):
        if not self.workspace.precheck:
            self.show_pending(pending)
        # 合并快速连续的扫描提交，刷新两项计数及当前列表。
        self.job_changed.set()

    def close(self):
        if self.closing:
            return
        if self.stopping:
            self.close_after_stop = True
            self.root.title("正在完成已确认的写回，完成后自动关闭")
            return
        self.closing = True
        self.review.inline.clear()
        if self.review.neighbor_window:
            self.review.neighbor_window.close()
        if self.review.trim_window:
            self.review.trim_window.close()
        self.review.neighbor_pool.shutdown(wait=False, cancel_futures=True)
        self.review.join_pool.shutdown(wait=False, cancel_futures=True)
        self.review.ahead_pool.shutdown(wait=False, cancel_futures=True)
        if self.bridge:
            self.bridge.stop()
        self.worker.stop()
        self.root.after_cancel(self.job_poll)
        self.retry_button.configure(state="disabled")
        self.cancel_joins.configure(state="disabled")
        self.job_text.set("正在保存进度并完成当前写回，其余操作下次打开时继续")
        if self.run.busy:
            self.run.request_stop()
        self.run.start_button.configure(state="disabled")
        self.review.buttons(False)
        self.wait_for_close()

    def wait_for_close(self):
        if (self.run.busy or self.review.busy or self.review.live_running or self.review.order_saves
                or (self.review.order_future and not self.review.order_future.done())
                or not self.restore.done()
                or (self.bridge and self.bridge.is_alive())
                or self.worker.is_alive() or (self.job_future and not self.job_future.done())):
            self.root.title("正在保存进度，完成后自动关闭")
            self.root.after(100, self.wait_for_close)
        else:
            self.root.after_cancel(self.run.poll_id)
            if self.review.redraw:
                self.root.after_cancel(self.review.redraw)
            self.review.index_pool.shutdown(wait=False, cancel_futures=True)
            self.review.pool.shutdown(wait=False)
            self.resources.close()
            self.closed = True
            self.root.destroy()


def main():
    if os.name == "nt":
        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    if sys.argv[1:] == ["--self-test"]:
        root.withdraw()
        from tests_ui import check
        check(root, App)
        if sys.stdout is not None:
            print("桌面程序自测通过")
        return
    app = App(root, precheck=True)
    if sys.argv[1:]:
        app.run.add(sys.argv[1:])
    root.mainloop()


if __name__ == "__main__":
    main()
