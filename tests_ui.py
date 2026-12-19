"""独立窗口自测。用临时图片和登记库检查并发及无备份的方向恢复。"""

from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import time
import tkinter as tk
from tkinter import ttk
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from comicfix import history, jobs, neighbors, pairscan, precheck, spread
from comicfix.engine import Engine
from comicfix.ledger import Ledger, stamp
from comicfix.pages import Report
from comicfix.review_bridge import request
from comicfix.vision import Decision, digest


def check_dark_theme(app, comparison):
    """检查隐藏窗口实际使用的 Tk 颜色和 ttk 状态，不绑定具体色值。"""
    style = ttk.Style(app.root)

    def luminance(color):
        channels = [c / 65535 for c in app.root.winfo_rgb(str(color))]
        linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in channels]
        return sum(a * b for a, b in zip(linear, (.2126, .7152, .0722)))

    def check(name, bg, fg=None, *, dark=True, minimum=4.5):
        if dark:
            assert luminance(bg) <= .18, f"{name} 背景过亮 {bg}"
        if fg is not None:
            low, high = sorted((luminance(bg), luminance(fg)))
            ratio = (high + .05) / (low + .05)
            assert ratio >= minimum, f"{name} 文字对比度 {ratio:.2f}，背景 {bg}，前景 {fg}"

    def styled(name, *states, field="background"):
        bg = style.lookup(name, field, states)
        fg = style.lookup(name, "foreground", states)
        disabled = "disabled" in states
        check(f"{name} {states}", bg, fg, dark=disabled or name != "Primary.TButton",
              minimum=3 if disabled else 4.5)
        return bg, fg

    def style_name(widget):
        return str(widget["style"]) or widget.winfo_class()

    def children(parent):
        for widget in parent.winfo_children():
            yield widget
            yield from children(widget)

    for win in (app.root, comparison.win.winfo_toplevel()):
        check(win.title(), win["background"])
    for canvas in (*app.review.canvases, *comparison.canvases):
        check("图片画布", canvas["background"])
    for widget in (app.run.listbox, app.run.log):
        check(widget, widget["background"], widget["foreground"])
        check(f"{widget} 选中", widget["selectbackground"], widget["selectforeground"])
    for widget in children(app.root):
        if isinstance(widget, ttk.Label):
            name = style_name(widget)
            check(widget, widget["background"] or style.lookup(name, "background"),
                  widget["foreground"] or style.lookup(name, "foreground"))
        elif isinstance(widget, ttk.Frame):
            check(widget, style.lookup(style_name(widget), "background"))

    controls = list(children(app.history_tab))
    combo = next(w for w in controls if isinstance(w, ttk.Combobox))
    entry = next(w for w in controls if isinstance(w, ttk.Entry) and w is not combo)
    assert combo.instate(["readonly"])
    styled(style_name(combo), "readonly", field="fieldbackground")
    styled(style_name(combo), "readonly", "focus", field="fieldbackground")
    styled(style_name(entry), field="fieldbackground")
    styled(style_name(entry), "focus", field="fieldbackground")
    for button in (app.run.controls[0], app.run.start_button, app.review.accept, app.review.inline.accept):
        name = style_name(button)
        assert styled(name) != styled(name, "disabled")
        styled(name, "active")
    tab = style_name(app.tabs) + ".Tab"
    assert styled(tab) != styled(tab, "selected")
    table = app.review.table
    name = style_name(table)
    row_bg, _ = styled(name)
    styled(name, "selected")
    styled(name + ".Heading")
    check("表格空白处", style.lookup(name, "fieldbackground"))
    for tag in ("done", "repaired", "old", "question"):
        color = table.tag_configure(tag).get("foreground")
        if color:
            check(f"表格 {tag}", row_bg, color)


def check(root, app_class):
    errors = []
    root.report_callback_exception = lambda kind, error, trace: errors.append(error)

    def compare(expected='接受'):
        assert panel.inbox and panel.inline.win.winfo_manager() and not panel.split.winfo_manager()
        assert panel.neighbor_button.instate(["disabled"]) and panel.neighbor_window is None
        assert panel.inline.accept.master is panel.inline.turns[1]
        assert panel.inline.accept["text"] == expected, panel.inline.accept["text"]
        assert panel.inline.accept.instate(["!disabled"])
        return panel.inline

    def rotate(steps=1):
        for _ in range(steps):
            panel.inline.rotate_buttons[1].invoke()

    def wait(condition):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            root.update()
            if errors:
                raise AssertionError(errors)
            if condition():
                return
            time.sleep(.02)
        raise RuntimeError(f"窗口等待超时，{panel.notice.get()}，{panel.total}，{app.job_text.get()}，"
                           f"{app.run.log.get('1.0', 'end')}")

    def fail(title, message, **kw):
        errors.append(message)

    def flush_confirmed():
        # 这些场景特意留下同书未确认页。扫描已停止也能排空已确认任务。
        wait(lambda: not panel.busy and app.queued_jobs and app.run.cancel.instate(["!disabled"]))
        app.run.cancel.invoke()
        wait(lambda: not app.stopping)

    def assert_pending(total):
        tab = app.tabs.tab(app.history_tab, "text")
        assert f"待处理 {total}" in tab, tab
        assert not hasattr(panel, "optional_toggle") and not hasattr(panel, "show_optional")
        for text in (tab, panel.info.get(), panel.headline.get(), panel.details.get(),
                     panel.notice.get(), app.run.status.get(), app.run.live.get()):
            assert "可选" not in text and "优先核对" not in text, text

    blocked, release, third = Event(), Event(), Event()
    writing, allow_write = Event(), Event()
    repair_batch = history.repair_batch
    def slow_write(*args):
        writing.set()
        if not allow_write.wait(35):
            raise RuntimeError("后台写回时操作无响应")
        return repair_batch(*args)

    def detect(im):
        if im.width == 11:
            blocked.set()
            if not release.wait(45):
                raise RuntimeError("列表或按钮无响应")
        if im.width == 12:
            third.set()
            if not app.run.stop.wait(20):
                raise RuntimeError("关闭请求没有通知校正线程")
        return Decision(90, 90, .92)

    with tempfile.TemporaryDirectory() as location, patch("tkinter.messagebox.showerror", fail), \
            patch("comicfix.history.repair_batch", slow_write), \
            patch.object(jobs.RepairWorker, "QUIET_SECONDS", .15), \
            patch("correct.Detector", return_value=detect):
        base = Path(location)
        state = base / "state"
        folder = base / "国漫"
        folder.mkdir()
        paths = [folder / f"{i}.png" for i in range(3)]
        for i, path in enumerate(paths):
            sample = Image.new("RGB", (10+i, 20), "red")
            sample.putpixel((0, 0), (1, 2, 3))
            sample.save(path, compress_level=0)
        raw = paths[0].read_bytes()
        # 两个真实待复核条目位于本次扫描范围外，复核期间另一册仍在推理。
        review = base / "美漫"
        review.mkdir()
        questions = [review / "建议左转.png", review / "方向不确定.png"]
        with closing(Ledger(state / "records.sqlite3")) as db:
            for i, path in enumerate(questions):
                sample = Image.new("RGB", (14 + i, 20), "blue")
                sample.putpixel((0, 0), (1, 2, 3))
                sample.save(path)
                result = (Decision(0, 270, .85, True, .72, (.10, .68, .10, .12)) if i == 0
                          else Decision(0, 0, .55, True, .4, (.4, .2, .2, .2)))
                Engine(db, base, state / "原件备份", lambda im: result).process(path, apply=True)
        originals = [p.read_bytes() for p in questions]

        # 试转并接受后不等下一帧就关窗。重开时先模拟文件被占用，重试后只能旋转一次。
        resume_state = base / "重启测试"
        sample = review / "重启.png"
        sample.write_bytes(originals[0])
        with closing(Ledger(resume_state / "records.sqlite3")) as db:
            Engine(db, base, resume_state / "原件备份",
                   lambda _: Decision(0, 270, .85, True, .72, (.10, .68, .10, .12))).process(sample, apply=True)

        # 多次打开隐藏窗口时，让 Tk 变量留在主线程，避免后台线程触发旧窗口的析构。
        windows = []
        def open_test(test_state=resume_state, *, precheck=False):
            window = tk.Toplevel(root)
            window.withdraw()
            instance = app_class(window, state=test_state, home=base, library=base, precheck=precheck)
            windows.append(instance)
            instance.review.open_edits()
            return instance

        # 预览必须照用这两张现书页的绝对角度与顺序，不叠加试转，也不能暗中确认单页。
        for vertical in (False, True):
            pair_state = base / f"配对{vertical}"
            pair_book = review / f"配对{vertical}.cbz"
            with ZipFile(pair_book, "w") as archive:
                for n in range(3):
                    archive.writestr(f"{n}.png", originals[n % 2])
            unchanged = pair_book.read_bytes()
            sha = digest(pair_book)
            match = dict(first="1.png", second="2.png", names=["2.png", "1.png"], angles=[270, 90],
                         vertical=vertical, score=.95, reason="两页构图连续")
            with closing(Ledger(pair_state / "records.sqlite3")) as db:
                db.finish(pair_book, stamp(pair_book), sha, "checked",
                          Report(pages=3, review={"1.png": dict(deferred_angle=180)}),
                          pairs=pairscan.Result(sha, True, "default", [match]))
            with patch("comicfix.history.repair_batch", repair_batch):
                app = open_test(pair_state)
                panel, window = app.review, app.review.inline
                try:
                    wait(lambda: not panel.busy and window.pages and app.worker.is_alive())
                    assert panel.total == 1 and panel.current["pair"] == match
                    assert window.rtl and window.suggested_order() == (2, 1)
                    assert ("建议纵拼" if vertical else "建议横拼") in panel.headline.get()
                    assert "两页构图连续" in panel.notice.get() and "建议" in window.labels[2]
                    assert "建议" not in window.labels[0]
                    assert window.angles == [0, 180, 0] and not panel.preview_delta
                    assert window.accept.winfo_manager() and window.accept.instate(["!disabled"])
                    rotate(2)
                    assert window.accept.instate(["disabled"]) and not window.accept.winfo_manager()
                    assert window.dismiss_button.winfo_manager() and window.suggested_button.winfo_manager()
                    rotate(2)
                    window.rotate_buttons[0].invoke()
                    window.rotate_buttons[2].invoke()
                    assert window.angles == [90, 180, 90]
                    assert window.accept.winfo_manager() and window.accept.instate(["!disabled"])
                    assert window.accept["text"] == "接受转向"
                    rotate(2)
                    assert window.angles == [90, 0, 90] and not window.accept.winfo_manager()
                    rotate(2)
                    assert not panel.busy
                    window.order_buttons[False].invoke()
                    assert not window.rtl and "下次扫描" in panel.notice.get()
                    window.join_buttons[2, False].invoke()
                    assert window.spec["names"] == ["1.png", "2.png"] and window.spec["angles"] == [180, 90]
                    window.discard_button.invoke()
                    window.suggested_button.invoke()
                    wait(lambda: window.confirm_button.instate(["!disabled"]) and not panel.order_saves)
                    for key in ("names", "angles", "vertical"):
                        assert window.spec[key] == match[key]
                    assert window.angles == [90, 90, 270]
                    window.rotate_spread_button.invoke()
                    assert window.spec["vertical"] != vertical
                    assert window.spec["names"] == (["1.png", "2.png"] if vertical else ["2.png", "1.png"])
                    assert window.spec["angles"] == ([180, 0] if vertical else [0, 180])
                    window.discard_button.invoke()
                    assert window.spread_angle == 0 and window.angles == [90, 90, 270]
                    assert pair_book.read_bytes() == unchanged
                    with app.workspace.use() as db:
                        assert jobs.status(db) == (0, 0, "")
                        assert history.records(db, "inbox")[0]["reading_rtl"] == 0
                    if not vertical:
                        window.dismiss_button.invoke()
                        wait(lambda: not panel.busy and window.pages and not panel.current.get("pair"))
                        assert panel.total == 1 and panel.current["name"] == "1.png"
                        assert not compare().rtl and window.angles == [0, 180, 0]
                        assert pair_book.read_bytes() == unchanged
                        with app.workspace.use() as db:
                            assert history.count(db, "kept") == history.count(db, "joined") == 0
                        panel.mode.set("不操作")
                        panel.reset_filter()
                        wait(lambda: not panel.busy and panel.images and panel.total == 1)
                        assert not panel.inbox and panel.current["action"] == "rejected_pair"
                        assert "人工" in panel.headline.get() and "不拼接" in panel.headline.get()
                        assert "两页构图连续" not in panel.notice.get()
                        # 即便之前按 270°、90° 试拼过，也要按记录顺序展示两张未旋转的原页。
                        for i, name in enumerate(match["names"]):
                            assert name in panel.captions[i].get()
                            with Image.open(BytesIO(originals[int(name[0]) % 2])) as image:
                                assert panel.images[i].size == image.size
                        assert_pending(1)
                    else:
                        window.suggested_button.invoke()
                        assert window.spec["angles"] == match["angles"]
                        window.rotate_spread_button.invoke()
                        wait(lambda: window.confirm_button.instate(["!disabled"]))
                        preview = window.spread.tobytes()
                        window.confirm_button.invoke()
                        wait(lambda: not panel.busy and panel.total == 0 and "后台写回完成" in app.job_text.get())
                        with ZipFile(pair_book) as archive:
                            assert archive.namelist() == ["0.png", "1.png"]
                            assert archive.read("0.png") == originals[0]
                            assert Image.open(BytesIO(archive.read("1.png"))).tobytes() == preview
                        panel.mode.set("已接受")
                        panel.reset_filter()
                        wait(lambda: not panel.busy and panel.images and panel.total == 1)
                        details = json.loads(panel.current["join_info"])
                        assert not details["vertical"] and details["names"] == ["1.png", "2.png"]
                        assert details["angles"] == [180, 0]
                        assert "从左往右" in panel.captions[0].get()
                        panel.neighbor_button.invoke()
                        popup = panel.neighbor_window
                        popup.win.withdraw()
                        assert not popup.rtl
                        popup.order_buttons[True].invoke()
                        assert "从右往左" in panel.captions[0].get()
                finally:
                    app.close()
                    wait(lambda: app.closed)
            with closing(Ledger(pair_state / "records.sqlite3")) as db:
                assert history.records(db, "accepted" if vertical else "inbox")[0]["reading_rtl"] == int(vertical)

        # 配对仅是建议。中图试转后可以只确认转向，左右试转不提交。
        turn_state = base / "配对只转中图"
        turn_book = review / "只转中图.cbz"
        with ZipFile(turn_book, "w") as archive:
            for n in range(3):
                archive.writestr(f"{n}.png", originals[n % 2])
        sha = digest(turn_book)
        with closing(Ledger(turn_state / "records.sqlite3")) as db:
            db.finish(turn_book, stamp(turn_book), sha, "checked", Report(pages=3),
                      pairs=pairscan.Result(sha, True, "default", [match]))
        with patch("comicfix.history.repair_batch", repair_batch):
            app = open_test(turn_state)
            panel, window = app.review, app.review.inline
            try:
                wait(lambda: not panel.busy and window.pages)
                window.rotate_buttons[2].invoke()
                assert not window.accept.winfo_manager()
                rotate()
                assert window.accept["text"] == "接受转向" and window.accept.winfo_manager()
                assert digest(turn_book) == sha
                window.accept.invoke()
                wait(lambda: not panel.busy and panel.total == 0 and "后台写回完成" in app.job_text.get())
                with ZipFile(turn_book) as archive:
                    assert archive.read("0.png") == archive.read("2.png") == originals[0]
                    assert Image.open(BytesIO(archive.read("1.png"))).size == (20, 15)
                with app.workspace.use() as db:
                    assert history.count(db, "joined") == 0
                    assert history.records(db, "accepted")[0]["total"] == 90
            finally:
                app.close()
                wait(lambda: app.closed)

        # 只有第二页有单页建议时默认在中间预览。搜索第一页时仍可从侧栏直接确认第二页。
        for search_partner in (False, True):
            single_state = base / f"单页建议{search_partner}"
            book = review / f"单页建议{search_partner}.cbz"
            names = ["0.png", "1-anchor.png", "moe-008081.png"]
            with ZipFile(book, "w") as archive:
                for n, name in enumerate(names):
                    archive.writestr(name, originals[n % 2])
            sha = digest(book)
            pair = dict(first=names[1], second=names[2], names=names[2:0:-1],
                        angles=[90, 90], vertical=True, score=.4625, reason="试拼")
            with closing(Ledger(single_state / "records.sqlite3")) as db:
                db.finish(book, stamp(book), sha, "checked",
                          Report(pages=3, review={names[2]: dict(deferred_angle=90)}),
                          pairs=pairscan.Result(sha, True, "default", [pair]))
            with patch("comicfix.history.repair_batch", repair_batch):
                app = open_test(single_state)
                panel, window = app.review, app.review.inline
                try:
                    wait(lambda: not panel.busy and window.pages)
                    assert panel.total == 1 and panel.current["name"] == names[2]
                    assert "单页建议右 90°" in window.labels[1] and "接受转向" in panel.notice.get()
                    assert window.suggested_order() == (1, 0) and window.angles == [0, 90, 0]
                    assert window.images[1].size == (20, 14) and not window.side_accept[0].winfo_manager()
                    panel.search.set("8081" if search_partner else "anchor")
                    panel.load()
                    target = names[2] if search_partner else names[1]
                    wait(lambda: not panel.busy and window.pages and window.pages.names[1] == target)
                    if search_partner:
                        values = panel.table.item(panel.table.selection()[0], "values")
                        assert values[1] == names[2] and values[3] == "右 90°"
                        assert window.angles == [0, 90, 0]
                        button = window.accept
                    else:
                        assert window.angles == [0, 0, 90] and "单页建议右 90°" in window.labels[2]
                        assert window.images[2].size == (20, 14)
                        window.rotate_buttons[0].invoke()
                        assert window.side_accept[0].winfo_manager() and window.side_accept[0].instate(["!disabled"])
                        button = window.side_accept[2]
                    assert button.winfo_manager() and button.instate(["!disabled"])
                    with app.workspace.use() as db:
                        assert history.count(db, "inbox") == 1
                        assert not db.conn.execute("SELECT 1 FROM repair_queue").fetchone()
                    assert digest(book) == sha
                    button.invoke()
                    wait(lambda: not panel.busy and panel.total == 0 and "后台写回完成" in app.job_text.get())
                    with ZipFile(book) as archive:
                        assert [archive.read(name) for name in names[:2]] == list(originals[:2])
                        assert Image.open(BytesIO(archive.read(names[2]))).size == (20, 14)
                    with app.workspace.use() as db:
                        record, = history.records(db, "accepted")
                        assert record["name"] == names[2] and record["total"] == 90
                        assert not history.count(db, "joined")
                finally:
                    app.close()
                    wait(lambda: app.closed)

        # 同一配对中两条独立转向建议。试拼按配对绝对角度处理，退出、刷新和逐条确认均不重复旋转。
        dual_state = base / "双页建议"
        book = review / "双页建议.cbz"
        with ZipFile(book, "w") as archive:
            for n in range(3):
                archive.writestr(f"{n}.png", originals[n % 2])
        sha = digest(book)
        pair = dict(first="1.png", second="2.png", names=["2.png", "1.png"],
                    angles=[0, 180], vertical=True, score=.95, reason="试拼")
        turns = {"1.png": 90, "2.png": 270}
        with closing(Ledger(dual_state / "records.sqlite3")) as db:
            db.finish(book, stamp(book), sha, "checked",
                      Report(pages=3, review={name: dict(deferred_angle=a) for name, a in turns.items()}),
                      pairs=pairscan.Result(sha, True, "default", [pair]))
        with patch("comicfix.history.repair_batch", repair_batch):
            app = open_test(dual_state)
            panel, window = app.review, app.review.inline
            try:
                wait(lambda: not panel.busy and window.pages)
                assert panel.total == 2 and [r["name"] for r in panel.rows] == list(turns)
                assert window.angles == [0, 90, 270] and not panel.adjusting()
                assert window.accept.winfo_manager() and window.side_accept[2].winfo_manager()
                window.suggested_button.invoke()
                wait(lambda: window.confirm_button.instate(["!disabled"]))
                assert window.spec["angles"] == [0, 180]
                window.discard_button.invoke()
                assert window.angles == [0, 180, 0] and panel.book_delta() == 180
                panel.start_comparison(window, trial=window.snapshot())
                wait(lambda: window.pages)
                assert window.angles == [0, 180, 0] and window.images[2].size == (14, 20)
                panel.table.selection_set(str(panel.rows[1]["id"]))
                wait(lambda: not panel.busy and window.pages and window.pages.names[1] == "2.png")
                assert window.angles == [90, 270, 0] and not panel.preview_delta
                assert digest(book) == sha
                window.accept.invoke()
                wait(lambda: not panel.busy and window.pages and panel.total == 1)
                assert panel.current["name"] == "1.png" and not panel.current.get("pair")
                assert window.angles[1] == 90
                window.accept.invoke()
                wait(lambda: not panel.busy and panel.total == 0 and "后台写回完成" in app.job_text.get())
                with ZipFile(book) as archive:
                    assert archive.read("0.png") == originals[0]
                    for name, angle in turns.items():
                        expected = Image.open(BytesIO(originals[int(name[0]) % 2])).rotate(-angle, expand=True)
                        assert Image.open(BytesIO(archive.read(name))).tobytes() == expected.tobytes()
                with app.workspace.use() as db:
                    assert not history.count(db, "joined")
                    assert {r["name"]: r["total"] for r in history.records(db, "accepted")} == turns
            finally:
                app.close()
                wait(lambda: app.closed)

        # 左右按钮始终选择屏幕上的对应一侧。EPUB 正文顺序故意与文件名排序不同。
        browse_state = base / "翻页测试"
        browse_book = review / "正文.epub"
        body = ["90.png", "01.png", "07.png", "03.png"]
        with ZipFile(browse_book, "w") as archive:
            archive.writestr("mimetype", b"application/epub+zip")
            items = "".join(f'<item id="p{i}" href="{name}"/>' for i, name in enumerate(body))
            order = "".join(f'<itemref idref="p{i}"/>' for i in range(len(body)))
            archive.writestr("book.opf", f"<package><manifest>{items}</manifest><spine>{order}</spine></package>")
            for n, name in enumerate(body):
                archive.writestr(name, originals[n % 2])
        with closing(Ledger(browse_state / "records.sqlite3")) as db:
            db.finish(browse_book, stamp(browse_book), digest(browse_book), "checked",
                      Report(pages=4, review={name: {} for name in body}))
        app = open_test(browse_state)
        panel = app.review
        started, resume_move = Event(), Event()
        try:
            wait(lambda: not panel.busy and panel.images and panel.inline.pages)
            ids = {r["name"]: r["id"] for r in panel.rows}
            assert list(ids) == body and panel.current["name"] == body[0]
            panel.table.selection_set(str(ids["01.png"]))
            wait(lambda: not panel.busy and panel.inline.pages and panel.current["name"] == "01.png")
            window = compare()
            assert window.pages.names == tuple(body[:3])
            window.arrows[-1].invoke()
            wait(lambda: not window.move_future)
            assert window.shifted and window.pages.names == tuple(body[1:])
            assert "返回待办" in panel.notice.get() and window.accept.instate(["disabled"])
            window.arrows[1].invoke()
            wait(lambda: not window.move_future)
            assert not window.shifted and window.pages.names == tuple(body[:3])
            real_neighbors = neighbors.read_neighbors
            def paused_neighbors(*args, **kwargs):
                started.set()
                assert resume_move.wait(10)
                return real_neighbors(*args, **kwargs)
            with patch.object(neighbors, "read_neighbors", paused_neighbors):
                window.arrows[1].invoke()
                wait(started.is_set)
                assert not panel.busy and all(b.instate(["disabled"]) for b in window.arrows.values())
                assert window.accept.instate(["disabled"])
                panel.table.selection_set(str(ids["03.png"]))
                wait(lambda: not panel.busy and panel.images and panel.current["name"] == "03.png")
                resume_move.set()
                wait(lambda: not window.poll_id and window.pages)
                assert window.pages.names == ("07.png", "03.png", None) and not window.shifted
                assert window.arrows[-1].instate(["disabled"]) and window.arrows[1].instate(["!disabled"])
                assert window.accept.instate(["!disabled"])
            with app.workspace.use() as db:
                assert history.count(db, "inbox") == 4 and jobs.status(db) == (0, 0, "")
        finally:
            resume_move.set()
            app.close()
            wait(lambda: app.closed)

        # 0085 是唯一待办，移到 0084 后，可选 0083 或 0085 拼接，绝不能误处理未选页。
        for include_pending in (False, True):
            move_state = base / f"移位拼接{include_pending}"
            moved_book = review / ("移位含待办.cbz" if include_pending else "移位独立拼接.epub")
            with ZipFile(moved_book, "w") as archive:
                if moved_book.suffix == ".epub":
                    archive.writestr("mimetype", b"application/epub+zip")
                    archive.writestr("META-INF/container.xml",
                                     '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
                    items = order = ""
                    for n in range(82, 88):
                        items += (f'<item id="img{n}" href="{n:04}.png" media-type="image/png"/>'
                                  f'<item id="p{n}" href="{n}.xhtml" media-type="application/xhtml+xml"/>')
                        order += f'<itemref idref="p{n}"/>'
                        archive.writestr(f"{n}.xhtml", f'<html><body><img src="{n:04}.png"/></body></html>')
                    archive.writestr("book.opf", f"<package><manifest>{items}</manifest><spine>{order}</spine></package>")
                for n in range(82, 88):
                    archive.writestr(f"{n:04}.png", originals[n % 2])
            unchanged = moved_book.read_bytes()
            with closing(Ledger(move_state / "records.sqlite3")) as db:
                db.finish(moved_book, stamp(moved_book), digest(moved_book), "checked",
                          Report(pages=6, review={"0085.png": {}}))
            with patch("comicfix.history.repair_batch", repair_batch):
                app = open_test(move_state)
                panel = app.review
                try:
                    wait(lambda: not panel.busy and panel.inline.pages and app.worker.is_alive())
                    window = compare()
                    anchor = panel.current["id"]
                    def move(side, center):
                        button = window.arrows[side] if side else window.toggle_button
                        assert button.instate(["!disabled"])
                        button.invoke()
                        wait(lambda: not window.move_future)
                        assert window.pages.names[1] == f"{center:04}.png"
                        assert panel.current["id"] == anchor and panel.table.selection() == (str(anchor),)
                        assert window.shifted == (center != 85)
                        enabled = not window.shifted or window.angles[1]
                        assert window.accept.instate(["!disabled" if enabled else "disabled"])

                    for i in range(3):
                        for _ in range(i+1):
                            window.rotate_buttons[i].invoke()
                    assert window.angles == [90, 180, 270]
                    move(1, 84)
                    assert window.pages.names == ("0083.png", "0084.png", "0085.png")
                    assert window.angles == [0, 90, 180]
                    assert window.accept["text"] == "接受转向"
                    window.rotate_buttons[1].invoke()
                    window.rotate_buttons[2].invoke()
                    assert window.angles == [0, 180, 270]
                    move(-1, 85)
                    assert window.angles == [180, 270, 270] and panel.preview_delta == 270
                    move(1, 84)
                    move(1, 83)
                    move(1, 82)
                    assert window.arrows[1].instate(["disabled"]) and window.arrows[-1].instate(["!disabled"])
                    move(0, 85)
                    assert window.angles == [180, 270, 270]
                    window.order_buttons[False].invoke()
                    move(1, 86)
                    move(1, 87)
                    assert window.arrows[1].instate(["disabled"])
                    move(0, 85)
                    move(-1, 84)
                    window.order_buttons[True].invoke()
                    assert moved_book.read_bytes() == unchanged
                    with app.workspace.use() as db, db.guard, db.conn:
                        assert history.count(db, "inbox") == 1 and jobs.status(db) == (0, 0, "")
                        db.conn.execute("UPDATE questions SET suggestion=90 WHERE name='0085.png'")
                    panel.refresh_live()
                    wait(lambda: not panel.live_running and panel.current["guess"] == 90)
                    assert window.pages.names[1] == "0084.png" and window.angles == [0, 180, 270]
                    window.rotate_buttons[0].invoke()
                    partner = 2 if include_pending else 0
                    window.join_buttons[partner, False].invoke()
                    wait(lambda: window.confirm_button.instate(["!disabled"]))
                    expected = ["0085.png", "0084.png"] if include_pending else ["0084.png", "0083.png"]
                    assert window.spec["names"] == expected
                    assert window.spec["angles"] == ([270, 180] if include_pending else [180, 90])
                    window.discard_button.invoke()
                    assert window.shifted and window.angles == [90, 180, 270]
                    window.join_buttons[partner, False].invoke()
                    wait(lambda: window.confirm_button.instate(["!disabled"]))
                    preview_pixels = window.spread.tobytes()
                    with patch.object(jobs, "enqueue_neighbor_join", wraps=jobs.enqueue_neighbor_join) as enqueue:
                        window.confirm_button.invoke()
                        if not include_pending:
                            flush_confirmed()
                        wait(lambda: not panel.busy and "后台写回完成" in app.job_text.get())
                        assert enqueue.call_count == 1 and enqueue.call_args.args[1:3] == (moved_book, "0084.png")
                    wait(lambda: not panel.live_running and not panel.busy
                         and (include_pending or (panel.images and panel.inline.pages and panel.preview_stamp == stamp(moved_book))))
                    with ZipFile(moved_book) as archive:
                        assert sum(name.endswith(".png") for name in archive.namelist()) == 5
                        assert expected[0] not in archive.namelist()
                        assert Image.open(BytesIO(archive.read(expected[1]))).tobytes() == preview_pixels
                        if not include_pending:
                            assert archive.read("0085.png") == originals[1]
                            assert "84.xhtml" not in archive.namelist() and "83.xhtml" in archive.namelist()
                            assert window.pages.names == ("0083.png", "0085.png", "0086.png")
                            assert panel.current["id"] == anchor and not window.shifted
                            assert window.angles[1] == 270 and panel.preview_delta == 180
                    with app.workspace.use() as db:
                        assert history.count(db, "inbox") == int(not include_pending)
                        assert history.count(db, "joined") == 1 and jobs.status(db) == (0, 0, "")
                finally:
                    app.close()
                    wait(lambda: app.closed)

        # 只用临时书验证拼接的预览、单次确认、后台提交和重开后的双原页还原。
        join_state = base / "拼接测试"
        joined = review / "拼接.cbz"
        report = Report(pages=3)
        with ZipFile(joined, "w") as z:
            for n in range(3):
                z.writestr(f"{n}.png", originals[n % 2])
                report.review[f"{n}.png"] = dict(guess=0, score=.5)
        with closing(Ledger(join_state / "records.sqlite3")) as db:
            db.finish(joined, stamp(joined), digest(joined), "checked", report)
        with patch("comicfix.history.repair_batch", repair_batch):
            app = open_test(join_state)
            panel = app.review
            try:
                wait(lambda: not panel.busy and panel.images and panel.total == 3 and app.worker.is_alive())
                # 未写回的失败操作可安全撤回，两页都回到待处理。
                with patch("comicfix.history.repair_batch", side_effect=ValueError("模拟不支持拼接")):
                    original_book = joined.read_bytes()
                    window = compare()
                    wait(lambda: not window.poll_id and not window.redraw)
                    window.join_buttons[2, False].invoke()
                    wait(lambda: not window.redraw and window.confirm_button.instate(["!disabled"]))
                    window.confirm_button.invoke()
                    flush_confirmed()
                    assert "失败" in app.run.live.get()
                    wait(lambda: app.failure_bar.winfo_manager() and not app.job_future and not panel.busy)
                    assert "模拟不支持拼接" in app.job_text.get()
                    assert app.cancel_joins.instate(["disabled"]) and app.failed_choice.current() == -1
                    app.failed_choice.current(0)
                    app.failed_choice.event_generate("<<ComboboxSelected>>")
                    wait(lambda: app.cancel_joins.instate(["!disabled"]))
                    with patch("tkinter.messagebox.askyesno", return_value=False) as confirm:
                        app.cancel_joins.invoke()
                        assert confirm.call_args.kwargs["default"] == "no"
                        assert joined.name in confirm.call_args.args[1] and not app.job_future
                        confirm.return_value = True
                        app.cancel_joins.invoke()
                    wait(lambda: not app.failure_bar.winfo_manager() and not panel.busy and panel.total == 3)
                    assert "已撤回任务" in app.job_text.get() and "写回完成" not in app.job_text.get()
                    assert "已撤回任务" in app.run.live.get() and "失败 1 项" not in app.run.live.get()
                    assert joined.read_bytes() == original_book
                panel.table.selection_set(panel.table.get_children()[1])
                wait(lambda: not panel.busy and panel.images and panel.current["name"] == "1.png")
                window = compare()
                wait(lambda: not window.poll_id and not window.redraw)
                assert [int(c.grid_info()["column"]) for c in window.canvases] == [2, 1, 0]
                assert all([btn["text"] for btn in group.grid_slaves() if "转" in btn["text"]]
                           == ["右转90°"] for group in window.turns)
                for i, count in enumerate((2, 1, 3)):
                    for _ in range(count):
                        window.rotate_buttons[i].invoke()
                assert window.angles == [180, 90, 270]
                with patch.object(jobs, "enqueue_join") as enqueue:
                    for action in ("discard", "escape"):
                        window.join_buttons[2, False].invoke()
                        wait(lambda: not window.redraw and window.confirm_button.instate(["!disabled"]))
                        assert window.discard_button["text"] == "放弃"
                        assert window.confirm_button["text"] == "接受拼接"
                        if action == "discard":
                            window.discard_button.invoke()
                        else:
                            assert panel.escape(None) == "break"
                        assert window.win.winfo_exists() and window.panes.winfo_manager()
                        assert window.angles == [180, 90, 270] and not window.spec and not window.spread
                        assert window.confirm_button.instate(["disabled"]) and panel.total == 3
                    enqueue.assert_not_called()
                window.join_buttons[2, True].invoke()
                window.swap_button.invoke()
                wait(lambda: not window.redraw and window.confirm_button.instate(["!disabled"]))
                assert window.spec["angles"] == [270, 90]
                assert window.spec["names"] == ["2.png", "1.png"]
                assert window.spread.size == (20, 29)
                preview_pixels = window.spread.tobytes()
                with ZipFile(joined) as z:
                    assert z.namelist() == ["0.png", "1.png", "2.png"]
                with patch.object(jobs, "enqueue_join", wraps=jobs.enqueue_join) as enqueue:
                    window.confirm_button.invoke()
                    assert panel.busy and window.confirm_button.instate(["disabled"])
                    window.confirm_button.invoke()
                    flush_confirmed()
                    wait(lambda: not panel.busy and panel.total == 1 and "后台写回完成" in app.job_text.get()
                         and "第 1 / 2 张" in panel.page_label)
                    assert enqueue.call_count == 1
                with ZipFile(joined) as z:
                    assert z.namelist() == ["0.png", "1.png"]
                    assert z.read("0.png") == originals[0]
                    assert Image.open(BytesIO(z.read("1.png"))).tobytes() == preview_pixels
            finally:
                app.close()
                wait(lambda: app.closed)

        app = open_test(join_state)
        panel = app.review
        try:
            wait(lambda: not panel.busy and panel.images and panel.total == 1)
            panel.mode.set("已接受")
            panel.reset_filter()
            wait(lambda: not panel.busy and panel.images and panel.current.get("join_info"))
            assert panel.current["accepted_at"] and panel.total == 1
            assert panel.split.winfo_manager() and not panel.inline.win.winfo_manager()
            assert "纵向拼接" in panel.headline.get() and "从结果还原" in panel.captions[0].get()
            assert panel.trim_button.winfo_manager() and panel.trim_button.instate(["!disabled"])
            panel.trim_button.invoke()
            trimming = panel.trim_window
            trimming.win.withdraw()
            wait(lambda: not trimming.poll_id)
            assert "未检测到" in trimming.status["text"] and trimming.confirm_button.instate(["disabled"])
            trimming.close()
            assert "右 270°" in panel.details.get() and "右 90°" in panel.details.get()
            assert "180°" not in panel.details.get()
            assert "2.png" in panel.details.get() and "1.png" in panel.details.get()
            assert panel.images[1].tobytes() == preview_pixels
            assert panel.before_pane.winfo_manager() and not panel.canvases[0].winfo_manager()
            for i, before in enumerate(panel.images[0]):
                assert before.tobytes() == Image.open(BytesIO(originals[i])).tobytes()
                with patch.object(sys.modules[app_class.__module__], "Zoom") as zoom:
                    panel.zoom_origin(i)
                    assert zoom.call_args.args[1] is before
            panel.search.set("2.png")
            panel.load()
            wait(lambda: not panel.busy and panel.images and panel.total == 1)
            panel.open_edits()
            wait(lambda: not panel.busy and panel.images and panel.current["name"] == "0.png")
            assert panel.canvases[0].winfo_manager() and not panel.before_pane.winfo_manager()
            assert not panel.trim_button.winfo_manager()
        finally:
            app.close()
            wait(lambda: app.closed)

        # 默认右侧是上一页。三页角度不同，只把右侧和当前页的角度写入横向合页。
        right_state = base / "右边拼接测试"
        right_book = review / "右边拼接.cbz"
        with ZipFile(right_book, "w") as z:
            for n in range(3):
                z.writestr(f"{n}.png", originals[n % 2])
        with closing(Ledger(right_state / "records.sqlite3")) as db:
            db.finish(right_book, stamp(right_book), digest(right_book), "checked", report)
        with patch("comicfix.history.repair_batch", repair_batch):
            app = open_test(right_state)
            panel = app.review
            try:
                wait(lambda: not panel.busy and panel.images and panel.total == 3 and app.worker.is_alive())
                panel.table.selection_set(panel.table.get_children()[1])
                wait(lambda: not panel.busy and panel.images and panel.current["name"] == "1.png")
                window = compare()
                wait(lambda: not window.poll_id and not window.redraw)
                assert [int(c.grid_info()["column"]) for c in window.canvases] == [2, 1, 0]
                for i, count in enumerate((3, 2, 1)):
                    for _ in range(count):
                        window.rotate_buttons[i].invoke()
                assert window.angles == [270, 180, 90]
                window.join_buttons[0, False].invoke()
                wait(lambda: not window.redraw and window.confirm_button.instate(["!disabled"]))
                assert window.spec["angles"] == [180, 270]
                # 拼接预览期间建议变化，仍应按正在看的两张图提交，不得旋转第三张。
                before = window.spread
                with app.workspace.use() as db, db.guard, db.conn:
                    db.conn.execute("UPDATE questions SET suggestion=90 WHERE name='1.png'")
                panel.refresh_live()
                wait(lambda: not panel.live_running and panel.current["guess"] == 90)
                assert window.spread is before and window.angles == [270, 180, 90]
                assert panel.preview_delta == 90 and window.spec["angles"] == [180, 270]
                assert window.spec["names"] == ["1.png", "0.png"] and not window.spec["vertical"]
                assert window.spread.size == (35, 20)
                preview_pixels = window.spread.tobytes()
                # 模拟同书其他页完成后台操作，当前两图没变。重验后必须恢复交换顺序和角度。
                old = window.spec["stamp"]
                window.swap_button.invoke()
                window.rotate_spread_button.invoke()
                stat = right_book.stat()
                os.utime(right_book, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
                latest = stamp(right_book)
                assert old != latest
                with app.workspace.use() as db, db.guard, db.conn:
                    db.conn.execute("UPDATE files SET stamp=?", (latest,))
                panel.refresh_live()
                wait(lambda: not panel.live_running and not panel.busy and window.spec
                     and window.spec["stamp"] == latest and window.confirm_button.instate(["!disabled"]))
                assert window.angles == [270, 180, 90] and window.spec["angles"] == [0, 270]
                assert window.spread_angle == 90 and window.spec["vertical"]
                assert window.spec["names"] == ["0.png", "1.png"]
                for _ in range(3):
                    window.rotate_spread_button.invoke()
                assert window.spec["angles"] == [270, 180] and not window.spec["vertical"]
                window.swap_button.invoke()
                wait(lambda: window.confirm_button.instate(["!disabled"]))
                assert window.spread.tobytes() == preview_pixels
                window.confirm_button.invoke()
                flush_confirmed()
                wait(lambda: not panel.busy and panel.total == 1 and "后台写回完成" in app.job_text.get()
                     and "第 2 / 2 张" in panel.page_label)
                assert panel.current["name"] == "2.png" and not panel.preview_delta
                assert window.images[1] is panel.images[1] and window.angles == [0, 0, 0]
                assert not window.spread and not window.spec
                with ZipFile(right_book) as z:
                    assert z.namelist() == ["0.png", "2.png"]
                    assert z.read("2.png") == originals[0]
                    assert Image.open(BytesIO(z.read("0.png"))).tobytes() == preview_pixels
            finally:
                app.close()
                wait(lambda: app.closed)

        # 红蓝块之间的白边先裁掉。缺少跨缝线索时直接贴合，也可在裁后加缝。
        for case, gap in (("直接贴合", 0), ("手动加缝", 7), ("旧版未裁", None)):
            trim_state = base / f"接缝白边{case}"
            book = review / f"白边{case}.cbz"
            trim_report = Report(pages=2)
            with ZipFile(book, "w") as z:
                for i, (color, bounds) in enumerate((("red", (0, 0, 6, 90)), ("blue", (96, 0, 100, 90)))):
                    page = Image.new("RGB", (100, 90), color)
                    page.paste("white", bounds)
                    out = BytesIO()
                    page.save(out, format="PNG")
                    z.writestr(f"{i}.png", out.getvalue())
                    trim_report.review[f"{i}.png"] = dict(guess=0, score=.5)
            with closing(Ledger(trim_state / "records.sqlite3")) as db:
                db.finish(book, stamp(book), digest(book), "checked", trim_report)
            with patch("comicfix.history.repair_batch", repair_batch):
                app = open_test(trim_state)
                panel = app.review
                allow_detection = Event()
                try:
                    wait(lambda: not panel.busy and panel.images and panel.total == 2 and app.worker.is_alive())
                    window = compare()
                    wait(lambda: not window.poll_id and not window.redraw)
                    started = Event()
                    detect_join = spread.preview_join
                    def slow_detect(*args, **kw):
                        started.set()
                        assert allow_detection.wait(10)
                        return detect_join(*args, **kw)

                    with patch.object(spread, "preview_join", slow_detect):
                        window.join_buttons[2, False].invoke()
                        wait(lambda: started.is_set() and not window.redraw)
                        assert window.confirm_button.instate(["disabled"])
                        assert window.spacing_entry.instate(["disabled"]) and window.spacing_plus.instate(["disabled"])
                        previous = window.detection
                        window.swap_button.invoke()
                        # 切换至外侧无白边，新旧点击的结果不能混用。
                        allow_detection.set()
                        wait(lambda: window.confirm_button.instate(["!disabled"]))
                        window.check_detection(previous)  # 旧回调迟到，不能把已换边的画面改回去。
                        assert "trim" not in window.spec and window.spread.size == (200, 90)
                        assert "裁 0 像素" in window.trim_status["text"] and window.spacing_minus.instate(["disabled"])
                        assert window.spacing_plus.instate(["!disabled"])
                    window.swap_button.invoke()
                    wait(lambda: window.confirm_button.instate(["!disabled"]))
                    assert window.spacing_entry.get() == "0" and window.spacing_minus.instate(["disabled"])
                    assert "去白边 左 4、右 6 像素，直接贴合" in window.trim_status["text"]
                    assert window.spec["trim"] == [4, 6] and window.spread.size == (190, 90)
                    assert "gap" not in window.spec and "gap_color" not in window.spec
                    assert window.spread.getpixel((95, 8)) == (0, 0, 255)
                    assert window.spread.getpixel((96, 8)) == (255, 0, 0)
                    if gap:
                        window.spacing_entry.delete(0, "end")
                        window.spacing_entry.insert(0, str(gap))
                        assert window.confirm_button.instate(["disabled"]) and not window.detection
                        wait(lambda: window.confirm_button.instate(["!disabled"]))
                        assert window.spec["trim"] == [4, 6] and window.spec["gap"] == gap
                        assert window.spread.size == (190 + gap, 90)
                        assert window.spread.getpixel((95, 8)) == (0, 0, 255)
                        assert window.spread.getpixel((96 + gap, 8)) == (255, 0, 0)
                        fill = Image.new("RGB", (gap, 90), window.spec["gap_color"])
                        assert window.spread.crop((96, 0, 96 + gap, 90)).tobytes() == fill.tobytes()
                    expected = window.spread.tobytes()
                    rotated = window.spread
                    for step in range(1, 5):
                        rotated = rotated.transpose(Image.Transpose.ROTATE_270)
                        window.rotate_spread_button.invoke()
                        assert window.confirm_button.instate(["disabled"])
                        wait(lambda: window.confirm_button.instate(["!disabled"]))
                        assert window.spec["trim"] == ([6, 4] if step in (2, 3) else [4, 6])
                        assert window.spec.get("gap", 0) == (gap or 0)
                        assert window.spread.size == rotated.size and window.spread.tobytes() == rotated.tobytes()
                    if gap is None:
                        # 只模拟旧版预览未检出白边，真实写回、拆页和历史去白边流程照常执行。
                        window.discard_button.invoke()
                        legacy = neighbors.spread_preview([window.images[2], window.images[1]], [(100, 90)] * 2, False)
                        window.detect.futures.clear()  # 同一组合已算过，清掉后才会重新计算。
                        with patch.object(spread, "preview_join", return_value=(*legacy, [0, 0])):
                            window.join_buttons[2, False].invoke()
                            wait(lambda: window.confirm_button.instate(["!disabled"]))
                        assert "trim" not in window.spec and window.spread.size == (200, 90)
                    window.confirm_button.invoke()
                    wait(lambda: not panel.busy and panel.total == 0 and "后台写回完成" in app.job_text.get())
                    panel.mode.set("已接受")
                    panel.search.set("0.png")
                    panel.load()
                    wait(lambda: not panel.busy and panel.images and panel.total == 1)
                    if gap is None:
                        previous_file = book.read_bytes()
                        assert panel.images[1].size == (200, 90)
                        for accept in (False, True):
                            panel.trim_button.invoke()
                            trimming = panel.trim_window
                            trimming.win.withdraw()
                            wait(lambda: trimming.confirm_button.instate(["!disabled"]))
                            assert trimming.after.tobytes() == expected
                            trimming.compare_button.invoke()
                            assert not trimming.preview and trimming.confirm_button.instate(["disabled"])
                            trimming.compare_button.invoke()
                            assert trimming.preview and trimming.confirm_button.instate(["!disabled"])
                            if not accept:
                                trimming.discard_button.invoke()
                                assert not trimming.win.winfo_exists() and book.read_bytes() == previous_file
                                with app.workspace.use() as db:
                                    assert jobs.status(db) == (0, 0, "")
                                continue
                            trimming.confirm_button.invoke()
                            wait(lambda: not panel.busy and panel.images and panel.images[1].size == (190, 90))
                    assert panel.mode.get() == "已接受" and panel.search.get() == "0.png" and panel.total == 1
                    assert panel.images[1].tobytes() == expected
                    details = json.loads(panel.current["join_info"])
                    assert details["trim"] == [4, 6] and details.get("gap", 0) == (gap or 0)
                    assert "接缝已去白边 10 像素" in panel.details.get()
                    if gap:
                        assert f"色间距 {gap} 像素" in panel.details.get()
                    assert [im.size for im in panel.images[0]] == [(100, 90), (100, 90)]
                    assert panel.images[0][0].getpixel((99, 0)) == (255, 255, 255)
                    assert panel.images[0][1].getpixel((0, 0)) == (255, 255, 255)
                    with ZipFile(book) as z:
                        assert z.namelist() == ["0.png"]
                        assert Image.open(BytesIO(z.read("0.png"))).tobytes() == expected
                finally:
                    allow_detection.set()
                    app.close()
                    wait(lambda: app.closed)

        # 已登记的旧书首次选中时自动补查拼接，第二次跳过。启动和补查都保留既有确认。
        recheck_state = base / "拼接回查"
        prior_book = review / "拼接回查.cbz"
        with ZipFile(prior_book, "w") as archive:
            for i, data in enumerate(originals):
                archive.writestr(f"{i}.png", data)
        with closing(Ledger(recheck_state / "records.sqlite3")) as db:
            db.finish(prior_book, stamp(prior_book), digest(prior_book), "checked",
                      Report(pages=2, review={"0.png": {}, "1.png": {}}))
            kept, edit = history.records(db, "inbox")
            history.accept(db, kept["id"])
            approved = history.repair(Engine(db, base, None, None), base, edit["id"], 90)
            history.accept(db, approved)
            db.remember([str(folder)])
        saved_book = prior_book.read_bytes()
        app = open_test(recheck_state, precheck=True)
        panel, run = app.review, app.run
        try:
            wait(lambda: app.worker.is_alive() and not panel.busy and not panel.live_running)
            assert not panel.total and not app.waiting_count and run.targets == [str(folder)]
            detect.device = "窗口补查自测"
            app.detector_factory = lambda device: detect
            run.clear()
            assert not run.targets and run.start_button.instate(["disabled"])
            run.start()
            assert not run.busy
            run.add([prior_book])
            with patch.object(pairscan, "scan", wraps=pairscan.scan) as scan_pairs:
                for _ in range(2):
                    assert run.start_button.instate(["!disabled"])
                    run.start_button.invoke()
                    assert run.busy and run.start_button.instate(["disabled"])
                    wait(lambda: not run.busy)
                    assert "校正已完成" in run.status.get(), run.log.get("1.0", "end")
                    scan_pairs.assert_called_once()
                    assert scan_pairs.call_args.args[1] == prior_book
                    assert prior_book.read_bytes() == saved_book
            assert run.targets == [str(prior_book)]
            with app.workspace.use() as db:
                assert not db.resume() and not history.count(db, "inbox")
                assert history.records(db, "accepted")[0]["id"] == approved
                assert history.records(db, "kept")[0]["id"] == kept["id"]
                assert jobs.status(db) == (0, 0, "")
        finally:
            app.close()
            wait(lambda: app.closed)
        assert prior_book.read_bytes() == saved_book

        # 旧版本已退回的拼接疑点仍可手工处理。在临时库模拟旧版状态，启动不再自动退回。
        if sys.platform == "win32":
            with closing(Ledger(recheck_state / "records.sqlite3")) as db:
                assert precheck.reopen_spreads_once(db) == 2
            for turn in (1, 2):
                app = open_test(recheck_state, precheck=True)
                panel = app.review
                try:
                    wait(lambda: app.bridge.ready.is_set() and panel.images and not panel.busy)
                    assert panel.current["id"] == approved and panel.current["total"] == 90
                    assert panel.images[0].size == (14, 20) and panel.images[1].size == (20, 14)
                    window = compare("不拼接·保留现状")
                    wait(lambda: not window.poll_id and window.pages)
                    assert window.angles[1] == 0 and panel.display_angle() == 90
                    assert window.toggle_button["text"] == "原图" and "已写回" in window.labels[1]
                    window.toggle_button.invoke()
                    assert window.images[1].tobytes() == panel.images[0].tobytes()
                    assert window.angles[1] == 270 and panel.display_angle() == 0
                    assert window.toggle_button["text"] == "已写回朝向"
                    partner = 0 if window.images[0] else 2
                    window.join_buttons[partner, True].invoke()
                    assert window.spec["angles"][window.spec["names"].index(panel.current["name"])] == 270
                    window.discard_button.invoke()
                    window.toggle_button.invoke()
                    assert not window.angles[1] and not panel.preview_delta
                    assert window.images[1].tobytes() == panel.images[0].rotate(-90, expand=True).tobytes()
                    if turn == 1:
                        assert_pending(2)
                        def review_request(method, **params):
                            return request(method, params, state=recheck_state, home=base, library=base)
                        scan_id = review_request("status")["scan_id"]
                        batch = review_request("next", scan_id=scan_id)["items"]
                        assert len(batch) == 2 and all(i["layout_only"] for i in batch)
                        wait(lambda: "传输中" in panel.headline.get())
                        # 用户试转时，AI 把另一页移出列表。选中页及邻页角度都保留。
                        window.rotate_buttons[partner].invoke()
                        review_request("submit", scan_id=scan_id, decisions=[
                            dict(token=batch[0]["token"], decision="keep", layout="panels", join="none",
                                 reason="分镜完整，四边无延伸"),
                            dict(token=batch[1]["token"], decision="keep", layout="half", join="vertical",
                                 reason="右半页的画面向下延伸")])
                        wait(lambda: not panel.live_running and panel.total == 1 and "检查竖拼" in panel.headline.get())
                        assert window.angles[partner] == 90 and not window.angles[1]
                    assert_pending(1)
                    assert panel.table.set(str(approved), "status") == "检查竖拼"
                    assert "右半页" in panel.notice.get() and "检查拼接 ·" not in panel.notice.get()
                    assert "预览纵拼" in panel.notice.get() and "不拼接·保留现状" in panel.notice.get()
                    assert window.join_buttons[partner, True]["text"] == "预览纵拼"
                    assert window.join_buttons[partner, False]["text"] == "横向拼接"
                    assert app.waiting_count == 0
                    if turn == 2:
                        window.accept.invoke()
                        wait(lambda: not panel.busy and not panel.total)
                        assert_pending(0)
                finally:
                    app.close()
                    wait(lambda: app.closed)
            assert prior_book.read_bytes() == saved_book

            ai_state = base / "复核测试"
            ai_folder = base / "日漫"
            ai_folder.mkdir()
            sources = {}
            for n in range(5):
                page = ai_folder / f"测试{n}.png"
                image = Image.new("RGB", (18 + n, 33), "blue")
                image.putpixel((0, 0), (1, 2, 3))
                image.save(page)
                sources[page] = page.read_bytes()
            paused, resume = Event(), Event()
            def infer(image):
                if image.width == 19:
                    paused.set()
                    assert resume.wait(25)
                return Decision(90, 90, .92)
            infer.device = "窗口复核自测"
            def call(method, **params):
                return request(method, params, state=ai_state, home=base, library=base)

            def select_ai_page(n):
                path = str(ai_folder / f"测试{n}.png")
                row = next(r for r in panel.rows if r["path"] == path)
                panel.table.selection_set(str(row["id"]))
                wait(lambda: not panel.busy and panel.images and panel.current["id"] == row["id"])

            app = open_test(ai_state, precheck=True)
            panel = app.review
            try:
                wait(lambda: app.bridge.ready.is_set() and not panel.busy)
                assert not app.bridge.last_error
                before = call("status")
                app.detector_factory = lambda device: infer
                app.run.add([ai_folder])
                app.run.start_button.invoke()
                wait(lambda: paused.is_set() and app.waiting_count == 1 and panel.images and not panel.busy)
                status = call("status")
                scan = status["scan_id"]
                assert status["scanning"] and scan != before["scan_id"]
                assert "等 AI 复核 1" in app.tabs.tab(app.history_tab, "text")
                assert_pending(1)
                assert "等 AI 复核" in panel.headline.get() and panel.current["review_stage"] == "waiting"
                assert panel.current["guess"] == 90
                window = compare()
                assert not window.future and "散图" in window.messages[0]
                assert all(b.instate(["disabled"]) for b in window.join_buttons.values())
                first = call("next", scan_id=scan, limit=1)["items"][0]
                wait(lambda: "传输中" in panel.headline.get())
                assert "剩余" in panel.headline.get() and "等待 AI 确认" in panel.notice.get()
                assert window.toggle_button.instate(["!disabled"]) and window.accept.instate(["!disabled"])
                assert call("received", scan_id=scan, tokens=[first["token"]])["received"] == 1
                wait(lambda: "AI 已取图" in panel.headline.get())
                assert "剩余" in panel.headline.get() and "已确认收到" in panel.notice.get()
                assert window.toggle_button.instate(["!disabled"]) and window.accept.instate(["!disabled"])
                window.toggle_button.invoke()
                current_id = panel.current["id"]
                call("submit", scan_id=scan, decisions=[
                    dict(token=first["token"], layout="panels", join="none", decision="keep", reason="原向测试")])
                wait(lambda: app.waiting_count == 0 and panel.deferred_list and not panel.live_running)
                assert panel.current["id"] == current_id and not window.angles[1]
                assert window.accept.instate(["!disabled"]) and "AI 已保留" in panel.headline.get()
                # 主动刷新，认可 AI 的原向决定。
                panel.reset_filter()
                wait(lambda: not panel.busy and not panel.total)
                resume.set()
                wait(lambda: not app.run.busy and app.waiting_count == 4 and panel.total == 4
                     and panel.images and not panel.busy)
                assert not call("status")["scanning"]
                select_ai_page(1)
                second = call("next", scan_id=scan, limit=1)["items"][0]
                call("submit", scan_id=scan, decisions=[
                    dict(token=second["token"], decision="left", reason="建议左转测试")])
                wait(lambda: app.waiting_count == 3 and "建议左转测试" in panel.notice.get())
                assert_pending(4)
                assert panel.current["guess"] == 270 and "建议左转测试" in panel.notice.get()
                assert [x.size for x in panel.images] == [(19, 33), (33, 19)]
                assert panel.images[1].getpixel((0, 18)) == (1, 2, 3)
                select_ai_page(2)
                sample_token = call("next", scan_id=scan, limit=1)["items"][0]["token"]
                rotate(2)
                right = panel.images[1].tobytes()
                call("submit", scan_id=scan, decisions=[
                    dict(token=sample_token, decision="flip", reason="倒置测试")])
                wait(lambda: app.waiting_count == 2 and panel.current["guess"] == 180)
                assert panel.preview_delta == 90 and panel.images[1].tobytes() == right
                select_ai_page(3)
                stale = call("next", scan_id=scan, limit=1)["items"][0]["token"]
                call("received", scan_id=scan, tokens=[stale])
                wait(lambda: panel.current["review_stage"] == "in_flight" and not panel.busy)
                window.toggle_button.invoke()
                assert window.angles[1] == 0 and window.images[1].tobytes() == panel.images[0].tobytes()
                window.accept.invoke()
                wait(lambda: app.waiting_count == 1 and panel.total == 3 and panel.images and not panel.busy)
                result = call("submit", scan_id=scan, decisions=[
                    dict(token=stale, decision="flip", reason="迟到的建议")])
                assert result["stale"] == 1 and not result["submitted"]
                select_ai_page(4)
                with patch("comicfix.precheck.DELIVERY_SECONDS", 3):
                    call("next", scan_id=scan, limit=1)
                wait(lambda: panel.current["review_stage"] == "sending")
                assert panel.table.set(str(panel.current["id"]), "status") == "传输中"
                rotate()
                # 客户端断开且没有新请求时，倒计时到期也应自动刷新并保留手动预览。
                wait(lambda: panel.current["review_stage"] == "waiting" and not panel.live_running)
                assert "剩余" not in panel.headline.get() and panel.preview_delta == 90
                assert panel.table.set(str(panel.current["id"]), "status") == "等 AI 复核"
                assert not hasattr(app, "transfer_button") and not hasattr(app, "transfer")
                assert_pending(3)
                status = call("status")
                assert (status["kept"], status["manual"], status["pending"]) == (1, 2, 1)
                assert all(page.read_bytes() == raw for page, raw in sources.items())
            finally:
                resume.set()
                app.close()
                wait(lambda: app.closed)
            assert not app.bridge.is_alive()

        # 所有未写回的页都应直接出现。中间插入一个证据冲突的样本，不能排到队首。
        long_state = base / "滚动测试"
        book = review / "长篇.cbz"
        pdf = review / "附件.PDF"
        pdf.write_bytes(b"%PDF-1.7")
        report = Report(pages=1120)
        with ZipFile(book, "w") as archive:
            for n in range(report.pages):
                name = f"图{n:04}.png"
                archive.writestr(name, originals[1 if n == 2 else 0])
                report.review[name] = dict(guess=0, score=.5)
        report.review["图0555.png"]["lettering"] = {"kind": "conflict"}
        with closing(Ledger(long_state / "records.sqlite3")) as db:
            db.finish(book, stamp(book), digest(book), "checked", report)
            db.remember([str(pdf), str(book)])
        app = open_test(long_state)
        panel = app.review
        reading, allow_read = Event(), Event()
        original_read = neighbors.read_neighbors
        def slow_read(path, name, *, details):
            reading.set()
            assert allow_read.wait(10)
            return original_read(path, name, details=details)

        try:
            wait(lambda: app.worker.is_alive() and not panel.busy and not panel.live_running
                 and panel.images and panel.total == 1120)
            assert app.run.targets == [str(book)] and "已载入上次未完成" in app.run.status.get()
            assert app.run.start_button.instate(["!disabled"]) and not app.run.busy
            assert panel.current["name"] == "图0000.png" and not panel.current["guess"]
            assert "待处理" in panel.headline.get() and compare().toggle_button.instate(["disabled"])
            assert_pending(1120)
            wait(lambda: not panel.inline.poll_id)
            # 一选中即自动读取邻页。试转、切换朝向和放大都复用已读图像。
            with patch("comicfix.neighbors.read_neighbors", wraps=neighbors.read_neighbors) as read:
                panel.inline.accept.invoke()
                wait(lambda: not panel.busy and panel.images and panel.total == 1119)
                assert panel.current["name"] == "图0001.png"
                assert_pending(1119)
                window = compare()
                rotate()
                wait(lambda: not window.poll_id and not window.redraw)
                check_dark_theme(app, window)
                read.assert_called_once_with(book, "图0001.png", details=True)
                assert [img.size for img in window.images] == [(14, 20), (20, 14), (15, 20)]
                assert window.images[1] is panel.images[1] and "右 90°" in window.labels[1]
                assert panel.preview_delta == 90 and len(window.photos) == 3
                assert [int(c.grid_info()["column"]) for c in window.canvases] == [2, 1, 0]
                original = book.read_bytes()
                window.join_buttons[0, False].invoke()
                assert window.spec["names"] == ["图0001.png", "图0000.png"]
                assert window.spec["angles"] == [90, 0] and not window.spec["vertical"]
                assert window.spread.size == (34, 20)
                assert window.confirm_button.instate(["disabled"])
                window.swap_button.invoke()
                assert window.spec["names"] == ["图0000.png", "图0001.png"]
                assert window.spec["angles"] == [0, 90]
                window.axis_buttons[True].invoke()
                assert window.spec["angles"] == [0, 90] and window.spec["vertical"]
                assert window.spread.size == (20, 34)
                window.back()
                window.order_buttons[False].invoke()
                assert [int(c.grid_info()["column"]) for c in window.canvases] == [0, 1, 2]
                for step in (90, 180, 270, 0, 90):
                    window.rotate_buttons[0].invoke()
                    assert window.angles == [step, 90, 0]
                    assert f"{step}°" in window.labels[0]
                for _ in range(3):
                    window.rotate_buttons[2].invoke()
                window.join_buttons[2, True].invoke()
                assert window.spec["names"] == ["图0001.png", "图0002.png"]
                assert window.spec["angles"] == [90, 270] and window.spread.size == (20, 29)
                window.axis_buttons[False].invoke()
                assert not window.spec["vertical"] and window.spread.size == (40, 15)
                window.back()
                assert window.angles == [90, 90, 270]
                assert book.read_bytes() == original and panel.total == 1119
                with patch.object(sys.modules[app_class.__module__], "Zoom") as zoom:
                    window.zoom(0)
                    zoom.assert_called_once_with(window.win, window.images[0], window.labels[0])
                window.toggle_button.invoke()
                assert not panel.preview_delta and window.images[1].size == (14, 20)
                assert window.angles == [90, 0, 270] and window.toggle_button.instate(["disabled"])
                window.order_buttons[True].invoke()
                read.assert_called_once_with(book, "图0001.png", details=True)
            with patch("comicfix.neighbors.read_neighbors", side_effect=ValueError("无法确定 EPUB 的相邻页")):
                panel.table.selection_set(panel.table.get_children()[1])
                wait(lambda: not panel.busy and panel.images and panel.current["name"] == "图0002.png")
                window = compare()
                wait(lambda: not window.poll_id and not window.redraw)
                assert "无法确定 EPUB 的相邻页" in window.messages[0] and len(window.photos) == 1
                assert window.accept.instate(["!disabled"]) and all(
                    button.instate(["disabled"]) for button in window.join_buttons.values())
            assert_pending(1119)
            # 上次任务恢复后全跳过，不发 committed，结束提示仍应显示最新总数。
            app.run.start_button.invoke()
            wait(lambda: not app.run.busy and "校正已完成" in app.run.status.get())
            assert "全库待处理 1119 页" in app.run.live.get()
            assert "本次修改 0 页" in app.run.status.get()
            with app.workspace.use() as db:
                assert not db.resume()
            assert_pending(1119)
            panel.mode.set("不操作")
            panel.reset_filter()
            wait(lambda: not panel.busy and panel.images and panel.total == 1)
            assert_pending(1119)
            # 历史仍用双栏和独立对照弹窗。弹窗里的试转不回写主栏。
            assert not panel.inbox and panel.split.winfo_manager() and not panel.inline.win.winfo_manager()
            panel.neighbor_button.invoke()
            popup = panel.neighbor_window
            popup.win.withdraw()
            wait(lambda: not popup.poll_id and not popup.redraw)
            popup.rotate_buttons[1].invoke()
            assert popup.angles[1] == 90 and not panel.preview_delta
            popup.join_buttons[2, False].invoke()
            popup.win.tk.call(popup.win.protocol("WM_DELETE_WINDOW"))
            assert popup.win.winfo_exists() and popup.panes.winfo_manager() and popup.angles[1] == 90
            popup.close()
            panel.neighbor_window = None
            panel.original.invoke()
            wait(lambda: not panel.busy and panel.total == 0)
            panel.open_edits()
            wait(lambda: not panel.busy and not panel.live_running and panel.images and panel.total == 1120)
            assert "全库待处理 1120 页" in app.run.status.get()
            assert_pending(1120)
            assert panel.current["name"] == "图0000.png"
            first_id = panel.current["id"]
            assert len(panel.table.get_children()) >= 336
            rotate(3)
            assert not panel.busy and panel.preview_delta == 270
            assert "试转" in panel.inline.labels[1] and "未提交" in panel.notice.get()
            assert panel.inline.accept.instate(["!disabled"])
            assert [im.size for im in panel.images] == [(14, 20), (20, 14)]
            window = compare()
            wait(lambda: not window.poll_id and not window.redraw)
            assert window.images[0] is None and "第一页" in window.messages[0]
            assert all(window.join_buttons[0, v].instate(["disabled"]) for v in (False, True))
            assert window.images[2] and window.pages.names == (None, "图0000.png", "图0001.png")
            panel.table.yview_moveto(1)
            panel.load_more()  # 隐藏测试窗口时 Tk 不一定调用 yscrollcommand。
            wait(lambda: not panel.live_running and len(panel.table.get_children()) == 1120)
            assert panel.current["id"] == first_id and panel.preview_delta == 270
            assert [row["name"] for row in panel.rows] == [f"图{n:04}.png" for n in range(1120)]
            assert all(panel.table.item(item, "values")[2] == "待处理" for item in panel.table.get_children())
            panel.table.selection_set(panel.table.get_children()[-1])
            wait(lambda: not panel.busy and panel.images and panel.current["name"] == "图1119.png")
            assert panel.preview_delta == 0 and panel.inline.accept.instate(["!disabled"])
            assert window.images[1].size == (14, 20)
            last_page = compare()
            wait(lambda: not last_page.poll_id and not last_page.redraw)
            assert last_page.images[2] is None and "最后一页" in last_page.messages[2]
            assert all(last_page.join_buttons[2, v].instate(["disabled"]) for v in (False, True))
            assert last_page.images[0] and last_page.pages.names == ("图1118.png", "图1119.png", None)
            panel.first.invoke()
            wait(lambda: not panel.busy and panel.images and panel.current["id"] == first_id)
            panel.search.set("图00")
            panel.load()
            wait(lambda: not panel.busy and panel.images and panel.total == 100)
            assert "待处理 1120" in panel.info.get() and "筛选后 100" in panel.info.get()
            assert_pending(1120)
            panel.open_edits()
            wait(lambda: not panel.busy and panel.images and panel.total == 1120)
            assert not panel.search.get()
            rotate(3)
            assert panel.preview_delta == 270 and panel.current["id"] == first_id
            assert panel.images[1].getpixel((0, 13)) == (1, 2, 3)
            with patch("comicfix.neighbors.read_neighbors", slow_read):
                panel.table.selection_set(panel.table.get_children()[1])
                wait(reading.is_set)
                window = compare()
                stale = window.future
                assert not stale.done() and not panel.busy
                rotate()
                assert panel.preview_delta == 90 and window.images[1].size == (20, 14)
                panel.table.selection_set(panel.table.get_children()[2])
                wait(lambda: not panel.busy and panel.images and panel.current["name"] == "图0002.png")
                assert window.images[1].size == (15, 20) and not window.pages and not window.angles[1]
                allow_read.set()
                wait(lambda: not window.poll_id and not window.redraw)
                assert window.pages.names == ("图0001.png", "图0002.png", "图0003.png")
                assert window.images[1].size == (15, 20) and stale.result().names[1] == "图0001.png"
                reading.clear()
                allow_read.clear()
                panel.first.invoke()
                wait(reading.is_set)
                assert not window.future.done() and not panel.busy
                app.close()
                assert not window.future and not window.poll_id
        finally:
            allow_read.set()
            app.close()
            wait(lambda: app.closed)
        with closing(Ledger(long_state / "records.sqlite3")) as db:
            assert jobs.status(db) == (0, 0, "")
            assert history.count(db, "inbox") == 1120 and not history.count(db, "kept")
            assert db.current(book, stamp(book))["sha256"] == digest(book)

        with patch.object(jobs.RepairWorker, "QUIET_SECONDS", 30):
            app = open_test()
            panel = app.review
            try:
                wait(lambda: app.worker.is_alive() and not panel.busy and panel.images)
                # 中图建议左转90度，切回原图再恢复建议，继续右转两次，最终相对原图右转90度。
                assert panel.current["guess"] == 270
                window = compare()
                window.toggle_button.invoke()
                assert not window.angles[1] and window.toggle_button["text"] == "建议朝向"
                assert window.images[1].tobytes() == panel.images[0].tobytes()
                window.toggle_button.invoke()
                assert window.angles[1] == 270 and window.toggle_button["text"] == "原图"
                rotate(2)
                assert not panel.busy and panel.preview_delta == 180 and panel.total == 1
                assert panel.images[1].getpixel((19, 0)) == (1, 2, 3)
                assert panel.images[0].getpixel((0, 0)) == (1, 2, 3)
                with app.workspace.use() as db:
                    assert jobs.status(db) == (0, 0, "") and history.count(db, "inbox") == 1
                window.accept.invoke()
                assert panel.busy
            finally:
                app.close()
                wait(lambda: app.closed)
        assert sample.read_bytes() == originals[0]
        with closing(Ledger(resume_state / "records.sqlite3")) as db:
            assert jobs.status(db) == (1, 0, "")
            assert history.count(db, "inbox") == 0
        with patch("comicfix.history.repair_batch", repair_batch):
            app = open_test()
            panel = app.review
            try:
                with patch("comicfix.history.repair_batch", side_effect=OSError("文件占用")):
                    wait(lambda: app.retry_button.instate(["!disabled"]) and "文件占用" in app.job_text.get())
                assert sample.read_bytes() == originals[0] and "失败 1 项" in app.job_text.get()
                app.retry_button.invoke()
                wait(lambda: not panel.busy and panel.total == 0 and "写回完成" in app.job_text.get())
                panel.mode.set("已接受")
                panel.load()
                wait(lambda: not panel.busy and panel.images and panel.total == 1)
                assert panel.current["total"] == 90
                with Image.open(sample) as saved:
                    assert saved.size == (20, 14) and saved.getpixel((19, 0)) == (1, 2, 3)
                assert panel.accept["text"] == "退回待处理"
                panel.fixes[1].invoke()
                assert panel.accept["text"] == "接受修改"
                assert panel.images[1].getpixel((13, 19)) == (1, 2, 3)
                panel.accept.invoke()
                wait(lambda: not panel.busy and panel.mode.get() == "待处理" and panel.total == 0
                     and "写回完成" in app.job_text.get())
                with Image.open(sample) as saved:
                    assert saved.size == (14, 20) and saved.getpixel((13, 19)) == (1, 2, 3)
            finally:
                app.close()
                wait(lambda: app.closed)
        with closing(Ledger(resume_state / "records.sqlite3")) as db:
            assert jobs.status(db) == (0, 0, "")
            assert history.count(db, "all") == history.count(db, "accepted") == 2
            assert history.count(db, "inbox") == 0
            assert not (resume_state / "原件备份").exists()
            assert all(not row["backup"] and not row["basis"] for row in history.records(db, "all"))

        detect.device = "窗口自测"
        app = app_class(root, state=state, home=base, library=base)
        app.detector_factory = lambda device: detect
        with patch("tkinter.filedialog.askopenfilenames", return_value=(str(pdf),)) as dialog:
            app.run.add_files()
            assert "*.pdf" not in str(dialog.call_args.kwargs["filetypes"]).lower()
        assert not app.run.targets and not app.run.listbox.size()
        assert app.run.start_button.instate(["disabled"]) and "已忽略 1 个 PDF" in app.run.status.get()
        app.run.add([folder])
        panel = app.review
        app.run.start_button.invoke()
        try:
            wait(lambda: blocked.is_set() and app.worker.is_alive() and app.run.changed == 1)
            # 第一本已写回，其余两页均未写回。打开列表前后总数一致。
            assert_pending(3)
            panel.open_edits()
            wait(lambda: not panel.busy and panel.images is not None and panel.total == 3)
            assert_pending(3)
            assert [row["path"] for row in panel.rows] == [str(questions[0]), str(questions[1]), str(paths[0])]
            assert panel.rows[2]["id"] > 0 and panel.rows[1]["id"] < panel.rows[0]["id"] < 0
            assert panel.current["path"] == str(questions[0])
            panel.table.selection_set(panel.table.get_children()[2])
            wait(lambda: not panel.busy and panel.images and panel.current["path"] == str(paths[0]))
            assert panel.mode.get() == "待处理"
            assert app.run.busy
            assert [im.size for im in panel.images] == [(10, 20), (20, 10)]
            # 第一册的手动写回和第二册的自动推理都处于阻塞状态，仍应能处理后续页面。
            window = compare()
            assert window.images[1] is panel.images[1] and window.angles[1] == 0
            assert "待处理 3" in panel.info.get()
            rotate()
            panel.refresh_live()
            wait(lambda: not panel.live_running and not panel.busy and panel.images and panel.total == 3)
            assert panel.preview_delta == 90
            assert_pending(3)
            panel.reset_filter()
            wait(lambda: not panel.busy and panel.images and panel.total == 3)
            assert not panel.preview_delta
            panel.table.selection_set(panel.table.get_children()[2])
            wait(lambda: not panel.busy and panel.images and panel.current["path"] == str(paths[0]))
            window.toggle_button.invoke()
            assert window.angles[1] == 270 and not panel.display_angle()
            window.accept.invoke()
            wait(lambda: writing.is_set() and not panel.busy and panel.images and panel.total == 2)
            assert "剩余 1 项" in app.job_text.get()
            assert_pending(2)
            # 最后一项处理完，从最早扫描的书开始，不从末尾倒着走。
            assert panel.current["path"] == str(questions[0])
            with Image.open(paths[0]) as saved, Image.open(BytesIO(raw)) as original:
                assert saved.size == (20, 10)
                assert saved.tobytes() == original.rotate(-90, expand=True).tobytes()
            assert panel.current["id"] < 0 and panel.current["guess"] == 270
            assert panel.captions[0].get() == "原图"
            assert "未写回" in panel.captions[1].get()
            assert [im.size for im in panel.images] == [(14, 20), (20, 14)]
            rotate()  # 建议左转，再向右转，等于保留原图。
            assert not panel.busy and panel.total == 2
            assert panel.images[0].tobytes() == panel.images[1].tobytes()
            assert window.accept.instate(["!disabled"])
            window.accept.invoke()
            wait(lambda: not panel.busy and panel.total == 1 and panel.images is not None)
            assert_pending(1)
            assert panel.current["guess"] == 0 and "待处理" in panel.headline.get()
            assert window.accept.instate(["!disabled"]) and window.toggle_button.instate(["disabled"])
            assert [im.size for im in panel.images] == [(15, 20), (15, 20)]
            rotate(3)
            assert window.accept.instate(["!disabled"]) and not panel.busy
            rotate()
            assert window.accept.instate(["!disabled"]) and panel.preview_delta == 0
            assert [p.read_bytes() for p in questions] == originals
            panel.mode.set("不操作")
            panel.load()
            wait(lambda: not panel.busy and panel.images is not None and panel.current["accepted_at"])
            assert panel.original["text"] == "退回待处理"
            panel.original.invoke()
            wait(lambda: not panel.busy and panel.total == 0)
            panel.open_edits()
            wait(lambda: not panel.busy and panel.images is not None and panel.total == 2)
            assert_pending(2)
            assert panel.current["path"] == str(questions[0])
            assert "建议" in window.labels[1]
            assert window.accept["text"] == "接受"
            window.accept.invoke()
            wait(lambda: not panel.busy and panel.images is not None and panel.total == 1)
            assert_pending(1)
            assert panel.current["path"] == str(questions[1])
            window.accept.invoke()
            wait(lambda: not panel.busy and panel.total == 0)
            assert_pending(0)
            assert "剩余 2 项" in app.job_text.get()
            assert [p.read_bytes() for p in questions] == originals
            allow_write.set()
            wait(lambda: not panel.busy and panel.total == 0 and "写回完成" in app.job_text.get())
            # 已转过的页面切回原图并接受，按现书反向旋转一次，自动确认，不再多出待处理。
            assert_pending(0)
            with Image.open(paths[0]) as saved, Image.open(BytesIO(raw)) as original:
                assert saved.size == original.size == (10, 20)
                assert saved.tobytes() == original.tobytes()
            assert not (state / "原件备份").exists()
            with Image.open(questions[0]) as saved:
                assert saved.size == (20, 14) and saved.getpixel((0, 13)) == (1, 2, 3)
            assert questions[1].read_bytes() == originals[1]
            panel.mode.set("已接受")
            panel.load()
            wait(lambda: not panel.busy and panel.images and panel.total == 2 and panel.current["accepted_at"])
            assert panel.original.master.master is panel.canvases[0].master
            assert all(b.master.master is panel.canvases[1].master for b in [*panel.fixes, panel.accept])
            assert "已写回" in panel.captions[1].get()
            assert all(row["id"] > 0 for row in panel.rows)
            for remaining in (1, 0):
                if panel.current["total"]:
                    assert panel.accept["text"] == "退回待处理"
                    panel.accept.invoke()
                else:
                    assert panel.current["path"] == str(paths[0]) and panel.current["angle"] == 270
                    assert panel.original["text"] == "退回待处理"
                    panel.original.invoke()
                wait(lambda: not panel.busy and panel.total == remaining and (not remaining or panel.images))
            panel.reset()
            wait(lambda: not panel.busy and panel.images and panel.total == 2)
            if not panel.current["total"]:
                panel.table.selection_set(panel.table.get_children()[1])
                wait(lambda: not panel.busy and panel.images and panel.current["total"])
            window.accept.invoke()
            wait(lambda: not panel.busy and panel.images and panel.total == 1)
            prior = panel.current["id"]
            rotate(2)
            assert panel.preview_delta == 180 and window.accept.instate(["!disabled"])
            release.set()
            wait(lambda: third.is_set() and panel.total == 2 and not panel.busy and not panel.live_running)
            assert panel.current["id"] == prior, "后台刷新不应换掉正在看的页"
            assert panel.preview_delta == 180, "后台刷新不应丢失未提交预览"
            rotate(2)
            assert app.run.busy
            assert panel.current["total"] == 0
            assert [im.size for im in panel.images] == [(10, 20), (10, 20)]
            assert window.accept.instate(["!disabled"])
            window.accept.invoke()
            wait(lambda: not panel.busy and panel.total == 1 and panel.images is not None)
            assert panel.current["path"] == str(paths[1])
            window.accept.invoke()
            wait(lambda: not panel.busy and panel.total == 0)
        finally:
            allow_write.set()
            release.set()
            app.close()
            deadline = time.monotonic() + 10
            while not app.closed and time.monotonic() < deadline:
                root.update()
                time.sleep(.02)
            assert app.closed
        with closing(Ledger(state / "records.sqlite3")) as db:
            assert jobs.status(db) == (0, 0, "")
            assert db.resume() == [str(folder)]
            assert len(db.partial(digest(paths[2]))) == 1
            assert history.count(db, "pending") == 0
            assert history.count(db, "accepted") == 3
            assert history.count(db, "review") == 0
            assert history.count(db, "kept") == 1
        from correct import main
        with patch("correct.Detector", side_effect=AssertionError("不应再次推理")):
            assert main(["apply", str(folder)], state=state, library=base, home=base,
                        output=lambda line: None) == 0
        with closing(Ledger(state / "records.sqlite3")) as db:
            assert not db.resume()
            assert history.count(db, "pending") == 1
            assert history.count(db, "accepted") == 3
            assert history.count(db, "kept") == 1
            assert not (state / "原件备份").exists()
            assert all(not row["backup"] and not row["basis"] for row in history.records(db, "all"))
