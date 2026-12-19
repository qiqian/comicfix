"""窗口配色。只设置控件，漫画预览和原图都保持原色。"""
import ctypes
import sys
import tkinter as tk
from tkinter import ttk


BASE = "#151a22"
WELL = "#0f141b"
CANVAS = "#090c11"
PANEL = "#202935"
CONTROL = "#293442"
HOVER = "#354557"
BORDER = "#424f61"
TEXT = "#eef3f9"
SECONDARY = "#bdcadb"
MUTED = "#94a5b9"
ACCENT = "#66dfc4"
ON_ACCENT = "#072521"
TINT = "#194740"
SELECT = "#225678"
AMBER = "#ffcf83"
NOTICE = "#4d3713"
DONE = "#23695c"
ERROR = "#ff9998"


def window(win):
    win.configure(background=BASE)
    if sys.platform != "win32":
        return

    def titlebar():
        try:
            # 获取 Tk 顶层框架的 HWND。系统不支持窗口级暗色标题栏时沿用系统外观。
            handle = ctypes.c_void_p(int(win.wm_frame(), 0))
            if not handle.value:
                return
            enabled = ctypes.c_int(1)
            set_attr = ctypes.windll.dwmapi.DwmSetWindowAttribute
            for attr in (20, 19):
                if set_attr(handle, attr, ctypes.byref(enabled), ctypes.sizeof(enabled)) == 0:
                    break
        except (AttributeError, OSError, ValueError, tk.TclError):
            pass

    win.after_idle(titlebar)


def text_field():
    return dict(bg=WELL, fg=TEXT, selectbackground=SELECT, selectforeground=TEXT,
                relief="flat", borderwidth=0, highlightthickness=1,
                highlightbackground=BORDER, highlightcolor=ACCENT)


def apply(root, scale):
    window(root)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=("Microsoft YaHei UI", 10), background=BASE, foreground=TEXT,
                    lightcolor=BASE, darkcolor=BASE, bordercolor=BORDER, troughcolor=WELL,
                    fieldbackground=WELL, selectbackground=SELECT, selectforeground=TEXT,
                    insertcolor=TEXT, focuscolor=ACCENT, arrowcolor=SECONDARY)
    style.map(".", background=[("disabled", BASE), ("active", PANEL)],
              foreground=[("disabled", MUTED)])
    style.configure("Subtle.TLabel", foreground=SECONDARY)
    style.configure("TButton", padding=(8, 6), relief="flat", background=CONTROL,
                    bordercolor=BORDER, lightcolor=CONTROL, darkcolor=CONTROL)
    for name, normal, hover, pressed, edge, label in (
            ("TButton", CONTROL, HOVER, WELL, BORDER, TEXT),
            ("Primary.TButton", ACCENT, "#92f2dc", "#40bda4", ACCENT, ON_ACCENT)):
        states = [("disabled", PANEL), ("pressed", pressed), ("active", hover), ("!disabled", normal)]
        style.configure(name, foreground=label, background=normal, bordercolor=edge,
                        focuscolor=label if name.startswith("Primary") else ACCENT)
        style.map(name, background=states, lightcolor=states, darkcolor=states,
                  bordercolor=[("disabled", CONTROL), ("focus", ACCENT), ("active", ACCENT),
                               ("!disabled", edge)],
                  foreground=[("disabled", MUTED), ("!disabled", label)])

    style.configure("TNotebook", background=WELL, borderwidth=0, tabmargins=(0, 0, 0, 0))
    style.configure("TNotebook.Tab", padding=(16, 9), background=WELL, foreground=SECONDARY)
    tabs = [("selected", TINT), ("active", CONTROL), ("!selected", WELL)]
    style.map("TNotebook.Tab", background=tabs, lightcolor=tabs, darkcolor=tabs,
              bordercolor=[("selected", TINT), ("!selected", WELL)],
              foreground=[("selected", ACCENT), ("active", TEXT), ("!selected", SECONDARY)])

    style.configure("Treeview", rowheight=round(29*scale), background=WELL, fieldbackground=WELL,
                    bordercolor=BORDER, darkcolor=WELL, lightcolor=WELL)
    style.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", TEXT)])
    style.configure("Treeview.Heading", padding=6, relief="flat", background=PANEL,
                    bordercolor=BASE, lightcolor=PANEL, darkcolor=PANEL, foreground=SECONDARY)
    style.map("Treeview.Heading", background=[("active", CONTROL)], relief=[("pressed", "flat")])
    for name in ("TEntry", "TCombobox"):
        edge = [("focus", ACCENT), ("active", SECONDARY), ("!focus", BORDER)]
        style.configure(name, padding=5, fieldbackground=WELL, foreground=TEXT,
                        darkcolor=WELL, lightcolor=WELL, bordercolor=BORDER, background=CONTROL,
                        selectbackground=SELECT, selectforeground=TEXT, insertcolor=TEXT)
        style.map(name, fieldbackground=[("disabled", PANEL), ("readonly", WELL), ("!disabled", WELL)],
                  foreground=[("disabled", MUTED), ("!disabled", TEXT)], bordercolor=edge,
                  background=[("active", HOVER), ("!active", CONTROL)],
                  lightcolor=[("!disabled", WELL)], darkcolor=[("!disabled", WELL)],
                  arrowcolor=[("active", ACCENT), ("!active", TEXT)],
                  selectbackground=[("readonly", WELL), ("!readonly", SELECT)],
                  selectforeground=[("!disabled", TEXT)])
    # 下拉菜单是独立的 Tk Listbox，不继承 ttk 配色。
    for resource, color in (("background", WELL), ("foreground", TEXT),
                            ("selectBackground", SELECT), ("selectForeground", TEXT),
                            ("highlightBackground", BORDER), ("highlightColor", ACCENT)):
        root.option_add("*TCombobox*Listbox." + resource, color)

    style.configure("TScrollbar", background=BORDER, troughcolor=WELL, arrowcolor=SECONDARY,
                    bordercolor=WELL, lightcolor=BORDER, darkcolor=BORDER, gripcount=0)
    thumb = [("disabled", PANEL), ("pressed", MUTED), ("active", "#5c7088"), ("!active", BORDER)]
    style.map("TScrollbar", background=thumb, lightcolor=thumb, darkcolor=thumb,
              arrowcolor=[("disabled", MUTED), ("!disabled", TEXT)])
    style.configure("Sash", sashthickness=5, gripcount=0, background=BASE)
    for name, fill in (("Horizontal.TProgressbar", ACCENT), ("Page.Horizontal.TProgressbar", "#7cb7f4")):
        style.configure(name, thickness=8, borderwidth=0, troughcolor=CONTROL,
                        background=fill, bordercolor=CONTROL, lightcolor=fill, darkcolor=fill)
