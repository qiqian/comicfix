"""双击 BAT 启动的本地窗口。工作线程和命令行共用同一入口和数据库。"""

import time
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from comicfix import theme
from comicfix.pages import SUPPORTED

class Window:
    def __init__(self, root, host, app):
        self.app = app
        self.started = 0
        self.phase = ""
        self.file = ""
        self.index = self.count = self.changed = 0
        self.live = tk.StringVar(value="就绪")
        self.review_summary = ""
        self.finished = False
        self.touched = False
        self.root = root
        self.messages = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.targets = []
        root.title("漫画朝向校正")
        root.minsize(720, 530)
        base = ttk.Frame(host, padding=18)
        base.pack(fill="both", expand=True)
        ttk.Label(base, text="漫画朝向校正", font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w")
        tip = "选择目录或文件。新书完整检查朝向和拼接，旧书自动补查遗漏的拼接，跳过已完成的书和 PDF。"
        ttk.Label(base, style="Subtle.TLabel", text=tip).pack(anchor="w", pady=(4, 12))
        tools = ttk.Frame(base)
        tools.pack(fill="x")
        self.controls = []
        for text, command in [("添加目录", self.add_folder), ("添加文件", self.add_files),
                              ("移除选中", self.remove), ("清空", self.clear)]:
            button = ttk.Button(tools, text=text, command=command)
            button.pack(side="left", padx=(0, 6))
            self.controls.append(button)
        ttk.Button(tools, text="打开记录目录", command=lambda: os.startfile(self.app.state)).pack(side="right")
        self.listbox = tk.Listbox(base, selectmode="extended", height=5, width=82,
                                  font=("Microsoft YaHei UI", 10), exportselection=False,
                                  activestyle="none", selectborderwidth=0, **theme.text_field())
        self.listbox.pack(fill="x", pady=(9, 6))
        tip = ("说「复核漫画」后，AI 会复核疑难页和本地旋转建议。旋转只预览，点中图下的「接受」才确认方向。"
               if app.workspace.precheck else "校验后替换原书，仅记录旋转角度。未确认的修改和方向存疑的页面都在「待处理」中。")
        ttk.Label(base, text=tip, style="Subtle.TLabel").pack(anchor="w")
        actions = ttk.Frame(base)
        actions.pack(fill="x", pady=10)
        self.start_button = ttk.Button(actions, text="开始校正", style="Primary.TButton", command=self.start)
        self.start_button.pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="查看待处理页面", command=lambda: app.review.open_edits()).pack(side="left")
        self.cancel = ttk.Button(actions, text="安全停止", command=self.request_stop)
        self.cancel.pack(side="right")
        self.status = tk.StringVar(value="等待选择目录或文件")
        ttk.Label(base, textvariable=self.status).pack(anchor="w")
        self.progress = ttk.Progressbar(base, mode="determinate", maximum=1)
        self.progress.pack(fill="x", pady=(5, 9))
        self.page_bar = ttk.Progressbar(base, mode="determinate", maximum=1, style="Page.Horizontal.TProgressbar")
        self.page_bar.pack(fill="x", pady=(0, 9))
        output = ttk.Frame(base)
        output.pack(fill="both", expand=True)
        self.log = tk.Text(output, height=8, width=82, wrap="word", state="disabled",
                           font=("Microsoft YaHei UI", 9), padx=9, pady=7, spacing3=2,
                           insertbackground=theme.TEXT, inactiveselectbackground=theme.SELECT,
                           **theme.text_field())
        scroll = ttk.Scrollbar(output, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        ttk.Label(base, style="Subtle.TLabel",
                  text=f"SQLite    {self.app.state / 'records.sqlite3'}").pack(anchor="w", pady=(8, 0))
        self.refresh()
        self.poll_id = root.after(100, self.poll)

    def refresh(self):
        blocked = self.busy or self.app.closing or self.app.stopping
        for button in self.controls:
            button.configure(state="disabled" if blocked else "normal")
        self.start_button.configure(state="normal" if self.targets and not blocked else "disabled")
        can_stop = (self.busy or self.app.queued_jobs) and not self.app.stopping and not self.app.closing
        self.cancel.configure(state="normal" if can_stop else "disabled")

    def add(self, paths):
        self.touched = True
        self.finished = False
        ignored = 0
        for path in paths:
            path = Path(path)
            if path.suffix.lower() == ".pdf" and not path.is_dir():
                ignored += 1
                continue
            value = str(path)
            if value not in self.targets:
                self.targets.append(value)
                self.listbox.insert("end", value)
                self.listbox.see("end")
        note = f"，已忽略 {ignored} 个 PDF" if ignored else ""
        self.status.set(f"已选择 {len(self.targets)} 个目标{note}")
        self.refresh()

    def add_folder(self):
        path = filedialog.askdirectory(parent=self.root, title="选择要递归处理的漫画目录",
                                       initialdir=str(self.app.library), mustexist=True)
        if path:
            self.add([path])

    def add_files(self):
        paths = filedialog.askopenfilenames(
            parent=self.root, title="选择漫画文件", initialdir=str(self.app.library),
            filetypes=[("漫画和图片", tuple("*" + ext for ext in sorted(SUPPORTED)))])
        if paths:
            self.add(paths)

    def remove(self):
        for index in reversed(self.listbox.curselection()):
            self.listbox.delete(index)
            self.targets.pop(index)
        self.add([])

    def clear(self):
        self.targets.clear()
        self.listbox.delete(0, "end")
        self.add([])

    def start(self):
        if self.busy or self.app.closing or self.app.stopping or not self.targets:
            return
        self.busy = True
        self.finished = False
        self.touched = True
        self.started = time.monotonic()
        self.stop.clear()
        self.refresh()
        self.file = ""
        self.index = self.count = self.changed = 0
        self.progress.configure(maximum=1, value=0)
        self.page_bar.configure(mode="indeterminate")
        self.page_bar.start(15)
        self.phase = "正在统计文件"
        self.status.set(self.phase)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        threading.Thread(target=self.worker, args=(["apply", *self.targets],), daemon=False).start()

    def worker(self, args):
        code = 1
        app = self.app
        put = self.messages.put
        try:
            # 更新轮次会访问 SQLite，和扫描一起在工作线程进行。
            with app.workspace.use():
                app.workspace.begin_scan()
                try:
                    from correct import main
                    from comicfix.inference import BackgroundModel
                    with BackgroundModel() as model:
                        code = main(args, library=app.library, state=app.state, home=app.home,
                                    workspace=app.workspace, stop=self.stop, progress=put, output=put,
                                    detector_factory=app.detector_factory or model.load)
                finally:
                    app.workspace.end_scan()
        except ModuleNotFoundError as exc:
            put(f"缺少运行依赖 {exc.name}，请在程序目录执行 py -3.13 setup_local.py")
        except (Exception, SystemExit) as exc:
            put(f"任务中止，{exc}")
        self.messages.put({"kind": "end", "code": code})

    def update_counts(self, pending, waiting):
        # 完成后包括全跳过的扫描也会异步查库。明确区分本次修改与整个书库的待办。
        self.review_summary = f"  ·  全库待处理 {pending} 页  ·  其中等 AI 复核 {waiting} 页"
        if self.finished:
            self.status.set(self.phase + self.review_summary)
            self.live.set(self.status.get())

    def event(self, e):
        kind = e["kind"]
        if kind == "committed":
            self.changed += e["changed"]
            self.app.committed(e["pending"])
            return
        if kind == "end":
            self.busy = False
            # 跳过、复用和中断恢复不一定发出 committed，结束后统一从库中同步。
            self.app.job_changed.set()
            self.refresh()
            self.page_bar.stop()
            self.page_bar.configure(mode="determinate", maximum=1, value=0)
            if self.app.stopping:
                self.phase = "正在完成已确认的写回…"
                self.app.scan_error = bool(e["code"])
            else:
                result = "有错误，请查看明细" if e["code"] else ("已停止，可继续" if self.stop.is_set() else "已完成")
                self.phase = f"校正{result}  ·  本次修改 {self.changed} 页"
            self.finished = True
            self.status.set(self.phase + self.review_summary)
            self.live.set(self.status.get())
            if not e["code"] and not self.stop.is_set():
                self.progress.configure(maximum=1, value=1)
            return
        if self.stop.is_set():
            return
        if kind == "file":
            self.index, self.count = e["index"], e["count"]
            self.file = Path(e["path"]).name
            self.progress.configure(maximum=self.count, value=self.index-1)
            self.phase = "正在核对进度"
        elif kind == "scan":
            self.phase = f"已找到 {e['found']} 个文件  ·  {Path(e['folder']).name}"
        elif kind == "stage":
            self.phase = e["text"]
            self.page_bar.stop()
            self.page_bar.configure(mode="indeterminate")
            self.page_bar.start(20)
        elif kind in ("copy", "page"):
            done, total = e["done"], e["total"]
            if str(self.page_bar["mode"]) != "determinate":
                self.page_bar.stop()
                self.page_bar.configure(mode="determinate")
            self.page_bar.configure(maximum=max(1, total), value=done)
            if kind == "copy":
                self.phase = f"正在读取  {done / 1048576:.1f} / {total / 1048576:.1f} MB"
            else:
                label = "复用上次判断" if e.get("cached") else "核验朝向"
                self.phase = f"{label}  {done} / {total or '?'} 页"
                if total:
                    self.progress.configure(value=self.index - 1 + 0.9 * done/total)

    def poll(self):
        lines = []
        for _ in range(200):
            try:
                item = self.messages.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, dict):
                self.event(item)
            else:
                # 命令行仅报告扫描阶段。窗口还需等待用户已确认的写回。
                lines.append("扫描进度已保存。" if self.app.stopping and item.startswith("已安全停止") else item)
        if lines:
            self.log.configure(state="normal")
            tail = self.log.yview()[1] > .995
            self.log.insert("end", "\n".join(lines) + "\n")
            if int(self.log.index("end-1c").split(".")[0]) > 2000:
                self.log.delete("1.0", "501.0")
            if tail:
                self.log.see("end")
            self.log.configure(state="disabled")
        if self.busy:
            elapsed = int(time.monotonic()-self.started)
            prefix = f"文件 {self.index}/{self.count}  ·  " if self.count else ""
            stage = self.phase if not self.stop.is_set() else "正在保存进度，写回中的书将先完成"
            self.status.set(f"{prefix}{stage}  ·  {self.file}")
            self.live.set(f"{elapsed//60:02d}:{elapsed%60:02d}  ·  {prefix}{stage}  ·  已修改 {self.changed} 页  ·  {self.file}")
        self.poll_id = self.root.after(80, self.poll)

    def request_stop(self):
        if self.app.stopping:
            return
        if self.busy:
            self.stop.set()
        if not self.app.closing:
            self.app.begin_stop()
        self.refresh()
