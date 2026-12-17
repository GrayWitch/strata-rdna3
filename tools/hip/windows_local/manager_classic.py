"""Windows local manager. Only a selected directory key is sent to the engine."""

import ctypes
import http.client
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.request
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import BASE, ENV, MODELS, PY, ROOT, read_api_key
from manager_catalog import catalog
from manager_prefs import load_preferences, save_preferences
from manager_widgets import (
    BORDER,
    INK,
    MUTED,
    PALETTE,
    SIDE,
    TEAL,
    WHITE,
    Button,
    Segments,
    Tile,
    configure,
    elide,
    font,
    icon,
    panorama,
    px,
    rounded,
)

if os.name == "nt":
    ctypes.windll.user32.SetProcessDPIAware()
w = tk.Tk()
w.title("Strata · 本地推理")
configure(w)
status = tk.StringVar(value="未运行")
model = tk.StringVar()
effort = tk.StringVar(value="xhigh")
ctx = tk.StringVar(value="104K")
spec = tk.StringVar(value="4")
fast_iq3 = tk.BooleanVar(value=False)
proc = mode = None
import_complete = False
events = queue.Queue()
models = {}
rows = {}


def label(parent, value, size=14, bold=False, color=INK, face="Microsoft YaHei UI"):
    return tk.Label(
        parent, text=value, bg=parent["bg"], fg=color, font=font(size, bold, face), bd=0, padx=0, pady=0
    )


def rule(parent):
    return tk.Frame(parent, bg=BORDER, height=1, width=1)


def paint_status(c, width, height):
    state = status.get()
    color = {
        "未运行": "#89959d",
        "已停止": "#89959d",
        "已就绪": TEAL,
        "启动失败": "#bc4350",
        "导入失败": "#bc4350",
        "校准失败": "#bc4350",
    }.get(state, "#c18436")
    x = width - px(2) - font(14).measure(state)
    c.label(x, height / 2, state, font(14), MUTED if state in ("未运行", "已停止") else color)
    c.create_oval(x - px(17), height / 2 - px(4), x - px(9), height / 2 + px(4), fill=color, outline="")


def paint_model(c, width, height, entry):
    selected = model.get() == entry.key
    if selected:
        c.panel(width, height, WHITE, "#8bc9bc", 12)
    elif c.hover and c.enabled:
        c.panel(width, height, "#eaf0f1", None, 12)
    bg, fg = PALETTE[entry.theme]
    x = px(32)
    c.image(x, height / 2, rounded(px(39), px(39), px(11), bg, None))
    c.image(x, height / 2, icon(entry.theme, fg, px(24)))
    title_font = font(15, True, "Segoe UI")
    c.label(px(63), height / 2 - px(11), elide(entry.title, title_font, width - px(100)), title_font)
    small = font(12, False, "Segoe UI")
    c.label(
        px(63), height / 2 + px(11), elide(entry.detail or entry.key, small, width - px(80)), small, MUTED
    )
    if selected:
        c.image(width - px(21), height / 2, icon("check", TEAL, px(18)))


def paint_hero(c, width, height):
    entry = models.get(model.get())
    theme = entry.theme if entry else "jade"
    c.image(0, 0, panorama(width, height, theme), "nw")
    title = entry.family or entry.name if entry else "添加本地模型"
    caption = "  /  ".join(v for v in (entry.title, entry.detail) if v) if entry else "从 GGUF 文件导入"
    c.label(
        px(28),
        height * 0.23,
        elide(caption, font(14, True, "Segoe UI"), width * 0.52),
        font(14, True, "Segoe UI"),
        PALETTE[theme][1],
    )
    large = font(31, True, "Segoe UI")
    c.label(px(27), height * 0.45, elide(title, large, width * 0.59), large, "#162d31")


def select(key):
    old = rows.get(model.get())
    model.set(key)
    if old:
        old.redraw()
    if key in rows:
        rows[key].redraw()
    hero.redraw()


def scroll_to(row):
    y = row.winfo_y()
    top = viewport.canvasy(0)
    height = viewport.winfo_height()
    if y < top or y + row.winfo_height() > top + height:
        viewport.yview_moveto(max(0, y - (height - row.winfo_height()) // 2) / max(1, library.winfo_height()))


def fit_library(event=None):
    total = library.winfo_reqheight()
    viewport.configure(scrollregion=(0, 0, viewport.winfo_width(), total))
    if viewport.winfo_height() < 2:
        return
    if total > viewport.winfo_height():
        scroll.grid()
    else:
        scroll.grid_remove()


def wheel(event):
    if library.winfo_reqheight() > viewport.winfo_height():
        viewport.yview_scroll(-int(event.delta / 120) * 3, "units")


def refresh():
    for child in library.winfo_children():
        child.destroy()
    rows.clear()
    models.clear()
    for entry in catalog(MODELS):
        models[entry.key] = entry
        row = Tile(
            library,
            lambda c, x, y, e=entry: paint_model(c, x, y, e),
            lambda k=entry.key: select(k),
            height=68,
            bg=SIDE,
        )
        row.pack(fill="x", pady=px(3))
        row.bind("<MouseWheel>", wheel)
        row.bind("<FocusIn>", lambda e: scroll_to(e.widget), add="+")
        rows[entry.key] = row
    count.configure(text=str(len(rows)))
    if not models:
        label(library, "还没有模型", 14, color=MUTED).pack(pady=px(35))
    select(model.get() if model.get() in rows else next(iter(rows), ""))
    if model.get():
        w.after_idle(lambda: scroll_to(rows[model.get()]) if model.get() in rows else None)


def busy(active):
    for field in [*rows.values(), *contexts.items, settings, imp]:
        field.change(enabled=not active)
    go.change(
        enabled=not active, caption="启动服务" if models else "导入模型", symbol="play" if models else "add"
    )
    if active:
        caption = "加载模型中…" if mode == "serve" else "校准中…" if mode == "tune" else "导入模型中…"
        go.change(caption=caption, symbol="")
        can_stop = mode in ("serve", "tune") or (mode == "add-tune" and import_complete)
        secondary.change(enabled=can_stop, caption="停止", symbol="stop", variant="danger")
    else:
        secondary.change(enabled=False, caption="打开聊天", symbol="chat", variant="outline")


def show_settings():
    dialog = tk.Toplevel(w, bg=WHITE)
    dialog.title("高级设置")
    dialog.transient(w)
    dialog.resizable(False, False)
    content = tk.Frame(dialog, bg=WHITE, padx=px(26), pady=px(23))
    content.pack(fill="both")
    if model.get():
        label(content, "模型目录", 14, True).pack(anchor="w")
        key = tk.Entry(
            content,
            textvariable=model,
            state="readonly",
            relief="flat",
            readonlybackground=WHITE,
            fg=MUTED,
            font=font(13, False, "Segoe UI"),
        )
        key.pack(fill="x", pady=(px(4), px(15)))
    draft = tk.StringVar(value=spec.get())
    thinking = tk.StringVar(value=effort.get())
    fast = tk.BooleanVar(value=fast_iq3.get())
    for title, var, values in [
        ("MTP 草稿长度", draft, ["1", "2", "3", "4"]),
        ("思考强度", thinking, ["high", "xhigh"]),
    ]:
        label(content, title, 14, True).pack(anchor="w", pady=(0, px(10)))
        Segments(content, var, values).pack(fill="x", pady=(0, px(21)))
    tk.Checkbutton(
        content,
        text="快速读取长文（GSQ / Swift）",
        variable=fast,
        bg=WHITE,
        fg=INK,
        activebackground=WHITE,
        bd=0,
        highlightthickness=0,
    ).pack(anchor="w")
    label(content, "仅适用于部分 128K / 256K 配置，可能改变生成措辞。", 13, color=MUTED).pack(
        anchor="w", pady=(px(5), px(22))
    )

    label(
        content,
        f"按 {ctx.get()} 上下文测试三轮，使用 MTP 4 和 xhigh。",
        12,
        color=MUTED,
    ).pack(anchor="w", pady=(0, px(10)))

    def tune_current():
        if not model.get():
            messagebox.showinfo("无法校准", "请先选择当前模型。", parent=dialog)
            return
        if draft.get() != "4" or thinking.get() != "xhigh" or fast.get():
            messagebox.showwarning(
                "高级设置不符合",
                "本地校准要求 MTP 草稿长度为 4、思考强度为 xhigh，并关闭快速读取长文。\n"
                "请先手动调整高级设置；当前参数不会被更改。",
                parent=dialog,
            )
            return
        if not messagebox.askyesno(
            "确认本地校准",
            f"将使用当前上下文 {ctx.get()} 对当前模型进行三轮校准。\n过程耗时较长并会占用 GPU，确认后开始？",
            parent=dialog,
        ):
            return
        spec.set(draft.get())
        effort.set(thinking.get())
        fast_iq3.set(fast.get())
        dialog.destroy()
        launch("tune", model.get(), str(int(ctx.get()[:-1]) * 1024))

    Button(content, "校准当前模型", "settings", tune_current, variant="outline", width=370).pack(
        fill="x", pady=(0, px(17))
    )

    def accept():
        spec.set(draft.get())
        effort.set(thinking.get())
        fast_iq3.set(fast.get())
        dialog.destroy()

    Button(content, "应用设置", "check", accept, variant="primary", width=370).pack(fill="x")
    dialog.bind("<Escape>", lambda e: dialog.destroy())
    center(dialog)
    dialog.grab_set()


def center(dialog):
    dialog.update_idletasks()
    left = w.winfo_rootx() + (w.winfo_width() - dialog.winfo_reqwidth()) // 2
    top = w.winfo_rooty() + (w.winfo_height() - dialog.winfo_reqheight()) // 2
    dialog.geometry(f"+{max(0, left)}+{max(0, top)}")


def open_log():
    if not logs.winfo_viewable():
        center(logs)
    logs.deiconify()
    logs.lift()


def say(message):
    text.configure(state="normal")
    text.insert("end", message + "\n")
    if int(text.index("end-1c").split(".")[0]) > 1200:
        text.delete("1.0", "201.0")
    text.see("end")
    text.configure(state="disabled")


def copy():
    w.clipboard_clear()
    w.clipboard_append(BASE + "/v1")
    copy_button.change(caption="已复制", symbol="check")
    w.after(1700, lambda: copy_button.change(caption="复制地址", symbol="copy"))


def service_action():
    if proc:
        stop()


def start_action():
    if proc and mode == "serve" and status.get() == "已就绪":
        webbrowser.open(BASE + "/")
    elif not proc:
        start()


def build():
    global \
        viewport, \
        scroll, \
        library, \
        count, \
        hero, \
        contexts, \
        settings, \
        go, \
        imp, \
        secondary, \
        copy_button, \
        logs, \
        text
    top = tk.Frame(w, bg=WHITE, height=px(74))
    top.pack(fill="x")
    top.pack_propagate(False)
    brand = tk.Label(top, image=icon("brand", TEAL, px(35)), bg=WHITE, bd=0)
    brand.pack(side="left", padx=(px(25), px(10)))
    label(top, "Strata", 25, True, face="Segoe UI").pack(side="left")
    rule(top).pack(side="left", fill="y", padx=px(18), pady=px(26))
    label(top, "本地推理", 14, color=MUTED).pack(side="left")
    Button(top, "运行日志", "log", open_log, variant="quiet", width=110, height=36).pack(
        side="right", padx=(px(12), px(23))
    )
    rule(top).pack(side="right", fill="y", pady=px(26))
    indicator = Tile(top, paint_status, width=130, height=38)
    indicator.pack(side="right", padx=px(20))
    status.trace_add("write", lambda *args: indicator.redraw())
    rule(w).pack(fill="x")
    side = tk.Frame(w, bg=SIDE, width=px(274))
    side.pack(side="left", fill="y")
    side.pack_propagate(False)
    heading = tk.Frame(side, bg=SIDE)
    heading.pack(fill="x", padx=px(25), pady=(px(26), px(14)))
    label(heading, "模型库", 15, True).pack(side="left")
    count = label(heading, "0", 14, color=MUTED, face="Segoe UI")
    count.pack(side="left", padx=px(9))
    imp = Button(side, "导入 GGUF", "add", pick, bg=SIDE, height=44)
    imp.pack(side="bottom", fill="x", padx=px(21), pady=(px(12), px(25)))
    frame = tk.Frame(side, bg=SIDE)
    frame.pack(fill="both", expand=True, padx=px(15))
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    viewport = tk.Canvas(frame, bg=SIDE, highlightthickness=0, bd=0, width=1, yscrollincrement=px(16))
    viewport.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(frame, command=viewport.yview)
    scroll.grid(row=0, column=1, sticky="ns")
    scroll.grid_remove()
    viewport.configure(yscrollcommand=scroll.set)
    viewport.bind("<MouseWheel>", wheel)
    library = tk.Frame(viewport, bg=SIDE)
    window = viewport.create_window(0, 0, anchor="nw", window=library)

    def resize(event):
        viewport.itemconfigure(window, width=event.width)
        w.after_idle(fit_library)

    viewport.bind("<Configure>", resize)
    library.bind("<Configure>", lambda e: w.after_idle(fit_library))
    rule(w).pack(side="left", fill="y")
    main = tk.Frame(w, bg=WHITE)
    main.pack(fill="both", expand=True, padx=px(34), pady=(px(30), px(25)))
    hero = Tile(main, paint_hero, height=182, debounce=True)
    hero.pack(fill="both", expand=True)
    line = tk.Frame(main, bg=WHITE)
    line.pack(fill="x", pady=(px(23), px(10)))
    label(line, "上下文长度", 15, True).pack(side="left")
    settings = Button(line, "高级设置", "settings", show_settings, width=104, height=36, variant="quiet")
    settings.pack(side="right")
    contexts = Segments(main, ctx, ["32K", "64K", "96K", "104K", "128K", "256K"])
    contexts.pack(fill="x")
    action = tk.Frame(main, bg=WHITE)
    action.pack(fill="x", pady=(px(26), px(30)))
    secondary = Button(action, "打开聊天", "chat", service_action, width=160, height=51)
    secondary.pack(side="right", padx=(px(12), 0))
    go = Button(action, "启动服务", "play", start_action, variant="primary", height=51)
    go.pack(fill="x")
    rule(main).pack(fill="x")
    footer = tk.Frame(main, bg=WHITE)
    footer.pack(fill="x", pady=(px(19), 0))
    tk.Label(footer, image=icon("link", MUTED, px(19)), bg=WHITE, bd=0).pack(side="left")
    label(footer, "本地 API", 13, True).pack(side="left", padx=(px(10), px(15)))
    label(footer, BASE + "/v1", 14, color=MUTED, face="Consolas").pack(side="left")
    copy_button = Button(footer, "复制地址", "copy", copy, variant="quiet", width=104, height=36)
    copy_button.pack(side="right")
    logs = tk.Toplevel(w, bg=WHITE)
    logs.withdraw()
    logs.title("Strata · 运行日志")
    logs.protocol("WM_DELETE_WINDOW", logs.withdraw)
    logs.bind("<Escape>", lambda e: logs.withdraw())
    logs.minsize(px(480), px(300))
    Button(
        logs,
        "打开日志目录",
        "folder",
        lambda: os.startfile(ROOT / "logs"),
        width=146,
        height=34,
        variant="quiet",
    ).pack(anchor="e", padx=px(10), pady=px(7))
    text = tk.Text(
        logs,
        bg="#12282c",
        fg="#e4f3ef",
        font=font(13, False, "Consolas"),
        height=19,
        width=86,
        relief="flat",
        highlightthickness=0,
        padx=px(16),
        pady=px(12),
        wrap="word",
    )
    log_scroll = ttk.Scrollbar(logs, command=text.yview)
    log_scroll.pack(side="right", fill="y")
    text.configure(yscrollcommand=log_scroll.set)
    text.pack(fill="both", expand=True)
    say("暂无运行日志。启动服务或导入模型后，日志会显示在这里。")
    refresh()
    prefs = load_preferences(ROOT, list(rows))
    if prefs:
        ctx.set(prefs["ctx"])
        effort.set(prefs["effort"])
        spec.set(prefs["spec"])
        fast_iq3.set(prefs["fast_iq3"])
        select(prefs["model"])
    busy(False)


def pick():
    a = filedialog.askopenfilename(
        title="选择 Qwen4-35B-A3B 第一分片（00001）", filetypes=[("GGUF", "*.gguf")]
    )
    if not a:
        return
    b = filedialog.askopenfilename(
        title="选择配套的 ngram-Q8 或第二分片（00002）",
        initialdir=str(Path(a).parent),
        filetypes=[("GGUF", "*.gguf")],
    )
    if b:
        space = (Path(a).stat().st_size + Path(b).stat().st_size) / 2**30 + 4
        choice = messagebox.askyesnocancel(
            "导入模型",
            "将生成独立模型文件，保存在安装目录的 models 中。\n"
            f"原始文件不变。预计预留 {space:.1f} GiB。导入过程中请保持窗口开启。\n\n"
            f"导入成功后，是否使用当前上下文 {ctx.get()} 自动进行三轮本地校准？\n"
            "校准可能需要几十分钟并会占用 GPU。\n"
            "是：导入后校准　 否：仅导入　 取消：放弃",
            default=messagebox.NO,
        )
        if choice is not None:
            action = "add-tune" if choice else "add"
            args = (a, b, str(int(ctx.get()[:-1]) * 1024)) if choice else (a, b)
            launch(action, *args)


def start():
    if not model.get():
        return pick()
    launch("serve", model.get(), str(int(ctx.get()[:-1]) * 1024), spec.get(), effort.get())


def stop():
    can_stop = mode == "serve" or mode == "tune" or (mode == "add-tune" and import_complete)
    if proc and proc.poll() is None and can_stop:
        subprocess.run(
            [
                str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"),
                "/PID",
                str(proc.pid),
                "/T",
                "/F",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True,
            check=False,
        )
        status.set("已停止")
        secondary.change(enabled=False)


def launch(action, *args):
    global proc, mode, import_complete
    if proc:
        return
    child_env = dict(ENV)
    if action == "serve" and fast_iq3.get() and "STRATA_LOCAL_IQ3_PREFILL_4096" not in os.environ:
        child_env["STRATA_LOCAL_IQ3_PREFILL_4096"] = "1"
    try:
        with (ROOT / "logs" / f"{action}.log").open("wb") as out:
            proc = subprocess.Popen(
                [PY, "-X", "utf8", "-B", "-u", ROOT / "core.py", action, *args],
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                env=child_env,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
    except OSError as exc:
        messagebox.showerror("无法启动任务", str(exc))
        return
    mode = action
    import_complete = False
    status.set("正在加载" if action == "serve" else "校准中" if action == "tune" else "导入中")
    busy(True)
    text.configure(state="normal")
    text.delete("1.0", "end")
    say("请稍候…")
    if action in ("tune", "add-tune"):
        open_log()
    threading.Thread(target=watch, args=(proc, action), daemon=True).start()


def watch(p, action):
    ready = False
    loading = False
    imported = False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (ROOT / "logs" / f"{action}.log").open("rb") as stream:
        while True:
            rc = p.poll()
            for line in stream.readlines():
                message = line.decode("utf8", "replace").rstrip()
                # Wait for our own launcher to check the port before probing an existing server.
                loading = loading or message.startswith("正在加载 ")
                events.put(("line", message[-400:]))
                if action == "add-tune" and not imported and message.startswith("导入完成："):
                    imported = True
                    events.put(("imported", p))
            if rc is not None:
                events.put(("done", (rc, p, action)))
                return
            if action == "serve" and loading and not ready:
                try:
                    request = urllib.request.Request(
                        BASE + "/v1/status", headers={"Authorization": "Bearer " + read_api_key()}
                    )
                    with opener.open(request, timeout=1) as resp:
                        ready = json.load(resp).get("loaded")
                    if ready:
                        events.put(("ready", (p, action)))
                except (OSError, ValueError, http.client.HTTPException):
                    ready = False
            time.sleep(0.6)


def tick():
    global proc, import_complete
    while not events.empty():
        kind, value = events.get()
        if kind == "line":
            say(value)
        elif kind == "ready":
            p, action = value
            if proc is p and mode == action == "serve" and p.poll() is None:
                status.set("已就绪")
                go.change(caption="打开聊天", symbol="chat", enabled=True)
                save_preferences(
                    ROOT,
                    {
                        "model": model.get(),
                        "ctx": ctx.get(),
                        "spec": spec.get(),
                        "effort": effort.get(),
                        "fast_iq3": fast_iq3.get(),
                    },
                )
        elif kind == "imported":
            p = value
            if proc is p and mode == "add-tune":
                import_complete = True
                status.set("校准中")
                go.change(caption="校准中…")
                secondary.change(enabled=True, caption="停止", symbol="stop", variant="danger")
        else:
            rc, p, action = value
            if proc is p:
                proc = None
                refresh()
                busy(False)
                if status.get() != "已停止":
                    if action in ("add", "add-tune"):
                        if action == "add-tune":
                            final_status = (
                                ("校准失败" if import_complete else "导入失败") if rc else "校准完成"
                            )
                        else:
                            final_status = "导入失败" if rc else "已导入"
                    elif action == "tune":
                        final_status = "校准失败" if rc else "校准完成"
                    else:
                        final_status = "启动失败" if rc else "已停止"
                    status.set(final_status)
                    if rc:
                        open_log()
    w.after(350, tick)


def close():
    if proc and proc.poll() is None:
        if mode in ("add", "add-tune") and not import_complete:
            messagebox.showinfo("正在导入", "请等待导入完成再退出。")
            return
        prompt = "同时停止推理服务并退出？" if mode == "serve" else "同时停止当前校准任务并退出？"
        if not messagebox.askyesno("退出", prompt):
            return
        stop()
    w.destroy()


build()
w.protocol("WM_DELETE_WINDOW", close)
tick()
if "--check" in sys.argv:
    w.withdraw()
    w.after(400, w.destroy)
w.mainloop()
