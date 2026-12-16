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
from manager_prefs import load_preferences, save_preferences

w = tk.Tk()
w.title("Strata · 本地模型管理器")
w.geometry("760x600")
w.minsize(700, 550)
w.configure(bg="#f4f6fa")
style = ttk.Style()
style.theme_use("clam")
style.configure(".", font=("Microsoft YaHei UI", 10), background="#f4f6fa", foreground="#182840")
style.configure("TButton", padding=(12, 8))
style.configure("Go.TButton", foreground="white", background="#126854")
style.map("Go.TButton", background=[("active", "#18564b"), ("disabled", "#77988f")])
style.configure("TCombobox", padding=5)

f = ttk.Frame(w, padding=22)
f.pack(fill="both", expand=True)
f.columnconfigure(0, weight=1)
status = tk.StringVar(value="未运行")
model = tk.StringVar()
effort = tk.StringVar(value="xhigh")
ctx = tk.StringVar(value="104K")
spec = tk.StringVar(value="4")
fast_iq3 = tk.BooleanVar(value=False)
proc = None
mode = None
events = queue.Queue()

bar = ttk.Frame(f)
bar.grid(row=0, column=0, sticky="ew")
ttk.Label(bar, text="Strata", font=("Segoe UI", 20, "bold")).pack(side="left")
ttk.Label(bar, textvariable=status, foreground="#126854").pack(side="right")
ttk.Label(f, text="Qwen4-35B-A3B  ·  Windows x64  ·  AMD gfx1100", foreground="#536479").grid(
    row=1, column=0, sticky="w", pady=(2, 18)
)

ttk.Label(f, text="模型", font=("Microsoft YaHei UI", 10, "bold")).grid(row=2, column=0, sticky="w")
model_row = ttk.Frame(f)
model_row.grid(row=3, column=0, sticky="ew", pady=(5, 14))
model_row.columnconfigure(0, weight=1)
box = ttk.Combobox(model_row, textvariable=model, state="readonly")
box.grid(row=0, column=0, sticky="ew")


def refresh():
    vals = sorted(p.parent.name for p in MODELS.glob("*/model.json") if not p.parent.name.startswith("."))
    box["values"] = vals
    if model.get() not in vals:
        model.set("GSQ" if "GSQ" in vals else (vals[0] if vals else ""))
    if not vals:
        status.set("请先导入 GGUF")


refresh()

ttk.Label(f, text="上下文", font=("Microsoft YaHei UI", 10, "bold")).grid(row=4, column=0, sticky="w")
ctx_row = ttk.Frame(f)
ctx_row.grid(row=5, column=0, sticky="ew", pady=(5, 14))
ctx_controls = []
for value in ["32K", "64K", "96K", "104K", "128K", "256K"]:
    control = ttk.Radiobutton(ctx_row, text=value, value=value, variable=ctx)
    control.pack(side="left", padx=(0, 12))
    ctx_controls.append(control)

advanced_open = tk.BooleanVar(value=False)
advanced = ttk.Frame(f)
adv_toggle = ttk.Checkbutton(
    f,
    text="高级设置",
    variable=advanced_open,
    command=lambda: advanced.grid() if advanced_open.get() else advanced.grid_remove(),
)
adv_toggle.grid(row=6, column=0, sticky="w")
advanced.grid(row=7, column=0, sticky="ew", pady=(6, 12))
advanced.columnconfigure(0, weight=1)
adv_fields = ttk.Frame(advanced)
adv_fields.grid(row=0, column=0, sticky="w")
ttk.Label(adv_fields, text="MTP").pack(side="left")
spec_box = ttk.Combobox(adv_fields, textvariable=spec, values=["1", "2", "3", "4"], state="readonly", width=5)
spec_box.pack(side="left", padx=(7, 18))
ttk.Label(adv_fields, text="思考强度").pack(side="left")
effort_box = ttk.Combobox(
    adv_fields, textvariable=effort, values=["high", "xhigh"], state="readonly", width=7
)
effort_box.pack(side="left", padx=(7, 0))
fast_check = ttk.Checkbutton(advanced, text="快速读取长文（GSQ / Swift）", variable=fast_iq3)
fast_check.grid(row=1, column=0, sticky="w", pady=(9, 0))
ttk.Label(
    advanced, text="仅适用于符合条件的 GSQ / Swift 配置；可能改变生成措辞。", foreground="#536479"
).grid(row=2, column=0, sticky="w", padx=(22, 0))
advanced.grid_remove()

buttons = ttk.Frame(f)
buttons.grid(row=8, column=0, sticky="ew", pady=(4, 10))
fields = [box, spec_box, effort_box, fast_check, *ctx_controls]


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
    if b and messagebox.askokcancel(
        "导入模型",
        "将生成独立模型文件，保存在安装目录的 models 中。\n原始文件不变。预计预留 %.1f GiB。\n导入过程中请保持窗口开启。"
        % ((Path(a).stat().st_size + Path(b).stat().st_size) / 2**30 + 4),
    ):
        launch("add", a, b)


imp = ttk.Button(model_row, text="导入 GGUF", command=pick)
imp.grid(row=0, column=1, padx=(10, 0))


def start():
    if not model.get():
        return pick()
    launch("serve", model.get(), str(int(ctx.get()[:-1]) * 1024), spec.get(), effort.get())


def stop():
    if proc and proc.poll() is None and mode == "serve":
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


def copy():
    w.clipboard_clear()
    w.clipboard_append(BASE + "/v1")


go = ttk.Button(buttons, text="启动服务", style="Go.TButton", command=start)
go.pack(side="left")
halt = ttk.Button(buttons, text="停止", command=stop, state="disabled")
halt.pack(side="left", padx=8)
ttk.Button(buttons, text="打开聊天", command=lambda: webbrowser.open(BASE + "/")).pack(side="right", padx=6)
ttk.Button(buttons, text="打开日志", command=lambda: os.startfile(ROOT / "logs")).pack(side="right")
ttk.Button(buttons, text="复制 API 地址", command=copy).pack(side="right", padx=8)
ttk.Label(f, text=BASE + "/v1  ·  仅本机访问，密钥见 api_key.txt").grid(
    row=9, column=0, sticky="w", pady=(0, 8)
)
text = tk.Text(
    f,
    height=7,
    bg="#132438",
    fg="#e2eef9",
    borderwidth=0,
    padx=10,
    pady=9,
    font=("Microsoft YaHei UI", 9),
    wrap="word",
)
text.grid(row=10, column=0, sticky="nsew")
f.rowconfigure(10, weight=1)


def say(message):
    text.insert("end", message + "\n")
    text.see("end")


say(
    "选择模型和上下文后，点击“启动服务”。\n服务就绪后会记住本次选择。显存不足时请降低上下文。\n启动后等待显示“已就绪”，再打开聊天或连接客户端。"
)


def apply_preferences():
    prefs = load_preferences(ROOT, list(box["values"]))
    if prefs:
        model.set(prefs["model"])
        ctx.set(prefs["ctx"])
        spec.set(prefs["spec"])
        effort.set(prefs["effort"])
        fast_iq3.set(prefs["fast_iq3"])


apply_preferences()


def launch(action, *args):
    global proc, mode
    if proc:
        return
    child_env = dict(ENV)
    if action == "serve" and fast_iq3.get() and "STRATA_LOCAL_IQ3_PREFILL_4096" not in os.environ:
        child_env["STRATA_LOCAL_IQ3_PREFILL_4096"] = "1"
    with (ROOT / "logs" / f"{action}.log").open("wb") as out:
        proc = subprocess.Popen(
            [PY, "-X", "utf8", "-B", "-u", ROOT / "core.py", action, *args],
            stdout=out,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=child_env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    mode = action
    status.set("正在加载" if action == "serve" else "导入中")
    go["state"] = imp["state"] = "disabled"
    halt["state"] = "normal" if action == "serve" else "disabled"
    for field in fields:
        field["state"] = "disabled"
    text.delete("1.0", "end")
    say("请稍候…")
    threading.Thread(target=watch, args=(proc, action), daemon=True).start()


def watch(p, action):
    ready = False
    loading = False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (ROOT / "logs" / f"{action}.log").open("rb") as stream:
        while True:
            rc = p.poll()
            for line in stream.readlines():
                message = line.decode("utf8", "replace").rstrip()
                # Wait for our own launcher to check the port before probing an existing server.
                loading = loading or message.startswith("正在加载 ")
                events.put(("line", message[-400:]))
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
    global proc
    while not events.empty():
        kind, value = events.get()
        if kind == "line":
            say(value)
        elif kind == "ready":
            p, action = value
            if proc is p and mode == action == "serve" and p.poll() is None:
                status.set("已就绪")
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
        else:
            rc, p, action = value
            if proc is p:
                proc = None
                go["state"] = imp["state"] = "normal"
                halt["state"] = "disabled"
                for field in fields:
                    field["state"] = "readonly" if field in (box, spec_box, effort_box) else "normal"
                refresh()
                if status.get() != "已停止":
                    status.set("失败，请查看日志" if rc else ("已导入" if action == "add" else "已停止"))
    w.after(350, tick)


def close():
    if proc and proc.poll() is None:
        if mode == "add":
            messagebox.showinfo("正在导入", "请等待导入完成再退出。")
            return
        if not messagebox.askyesno("退出", "同时停止推理服务并退出？"):
            return
        stop()
    w.destroy()


w.protocol("WM_DELETE_WINDOW", close)
tick()
if "--check" in sys.argv:
    w.withdraw()
    w.after(400, w.destroy)
w.mainloop()
