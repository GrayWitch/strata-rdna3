"""Small, DPI-aware Tk controls. Pillow renders static surfaces and icons only."""

import tkinter as tk
import tkinter.font as tkfont
from functools import lru_cache

from manager_art import landscape
from PIL import Image, ImageDraw, ImageTk

WHITE = "#ffffff"
SIDE = "#f6f8f9"
INK = "#192a33"
MUTED = "#667781"
BORDER = "#dfe6e9"
TEAL = "#087b69"
SOFT = "#e6f5f0"
PALETTE = {
    "jade": ("#d5f1e8", "#087b69"),
    "indigo": ("#eae6ff", "#7453cb"),
    "blue": ("#dfecff", "#356fc1"),
    "amber": ("#fcecd3", "#bc7517"),
    "rose": ("#fbe4e8", "#bb506e"),
    "slate": ("#e5edf0", "#526677"),
}


def px(n):
    return round(n * _scale)


def configure(window):
    global _scale
    _scale = max(
        0.8,
        min(
            window.winfo_fpixels("1i") / 96,
            (window.winfo_screenheight() - 90) / 600,
            (window.winfo_screenwidth() - 40) / 910,
        ),
    )
    window.configure(bg=WHITE)
    window.geometry(f"{px(950)}x{px(626)}")
    window.minsize(px(884), px(572))
    window.iconphoto(True, icon("brand", TEAL, px(48)))
    window.option_add("*Font", font(14))


@lru_cache(None)
def font(size, bold=False, face="Microsoft YaHei UI"):
    return tkfont.Font(family=face, size=-px(size), weight="bold" if bold else "normal")


def elide(label, face, width):
    if face.measure(label) <= width:
        return label
    lo, hi = 0, len(label)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if face.measure(label[:mid] + "…") <= width:
            lo = mid
        else:
            hi = mid - 1
    return label[:lo] + "…"


@lru_cache(100)
def icon(name, color, size):
    im = Image.new("RGBA", (120, 120))
    d = ImageDraw.Draw(im)

    def coords(seq):
        return tuple(round(v * 5) for v in seq)

    def poly(*points, fill=color):
        d.polygon(coords(points), fill)

    def line(*points):
        d.line(coords(points), color, 9, joint="curve")

    def rect(x, y, x2, y2, r=2):
        d.rounded_rectangle(coords((x, y, x2, y2)), r * 5, outline=color, width=9)

    if name in ("brand", "jade", "slate"):
        for off, shade in ((8, "#0c6055"), (4, "#119983"), (0, "#27b89c")):
            poly(1, 7 + off, 12, 1 + off, 23, 7 + off, 12, 13 + off, fill=shade if name != "slate" else color)
    elif name == "indigo":
        poly(1, 11, 23, 2, 15, 22, 10, 15, 19, 6, 8, 13)
        poly(8, 15, 11, 17, 8, 21)
    elif name == "blue":
        poly(2, 6.5, 12, 1, 22, 6.5, 12, 12, fill="#6b9ce7")
        poly(2, 8, 11.3, 13, 11.3, 23, 2, 17.5)
        poly(12.7, 13, 22, 8, 22, 17.5, 12.7, 23, fill="#255697")
    elif name == "amber":
        for x in (2, 13):
            for y in (2, 13):
                d.rounded_rectangle(coords((x, y, x + 9, y + 9)), 12, color if x != y else "#df9c38")
    elif name == "rose":
        poly(10, 2, 13, 9, 20, 12, 13, 15, 10, 22, 7, 15, 0, 12, 7, 9)
        poly(19, 1, 20.5, 4.5, 24, 6, 20.5, 7.5, 19, 11, 17.5, 7.5, 14, 6, 17.5, 4.5)
    elif name == "play":
        poly(6, 3, 21, 12, 6, 21)
    elif name == "stop":
        d.rounded_rectangle(coords((5, 5, 19, 19)), 10, color)
    elif name == "check":
        line(4, 12, 10, 18, 21, 6)
    elif name == "log":
        rect(2, 3, 22, 21, 3)
        line(6, 8, 10, 12, 6, 16)
        line(12, 16, 18, 16)
    elif name == "add":
        line(12, 4, 12, 20)
        line(4, 12, 20, 12)
    elif name == "copy":
        rect(8, 8, 21, 21, 3)
        line(5, 16, 3, 16, 3, 4, 4, 3, 16, 3, 16, 5)
    elif name == "link":
        line(8, 6, 2, 12, 8, 18)
        line(16, 6, 22, 12, 16, 18)
        line(14, 3, 10, 21)
    elif name == "settings":
        for y, x in ((7, 8), (17, 16)):
            line(2, y, x - 3, y)
            line(x + 3, y, 22, y)
            d.ellipse(coords((x - 3, y - 3, x + 3, y + 3)), outline=color, width=9)
    elif name == "chat":
        line(7, 19, 3, 22, 3, 6, 5, 4, 19, 4, 21, 6, 21, 17, 19, 19, 7, 19)
        line(7, 10, 17, 10)
        line(7, 14, 14, 14)
    elif name == "folder":
        line(2, 19, 2, 5, 9, 5, 11, 8, 22, 8, 22, 20, 2, 20)
    return ImageTk.PhotoImage(im.resize((size, size), Image.Resampling.LANCZOS))


def mask(size, radius):
    w, h = size
    m = Image.new("L", (w * 3, h * 3))
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 3 - 1, h * 3 - 1), radius * 3, fill=255)
    return m.resize(size, Image.Resampling.LANCZOS)


@lru_cache(48)
def rounded(width, height, radius, color, edge):
    size = (width, height)
    im = Image.new("RGBA", size, edge or color)
    im.putalpha(mask(size, radius))
    if edge:
        b = max(px(1), 1)
        im.paste(
            color, (b, b, width - b, height - b), mask((width - 2 * b, height - 2 * b), max(0, radius - b))
        )
    return ImageTk.PhotoImage(im)


@lru_cache(3)
def panorama(width, height, theme):
    im = landscape(width * 2, height * 2, theme).resize((width, height), Image.Resampling.LANCZOS)
    im.putalpha(mask((width, height), px(18)))
    return ImageTk.PhotoImage(im)


class Tile(tk.Canvas):
    """Focusable control with a native text layer and keyboard activation."""

    def __init__(self, parent, draw, command=None, *, height=42, width=1, bg=WHITE, debounce=False):
        super().__init__(
            parent,
            height=px(height),
            width=px(width),
            bg=bg,
            bd=0,
            highlightthickness=0,
            takefocus=bool(command),
        )
        self.draw = draw
        self.command = command
        self.hover = self.focused = False
        self.enabled = True
        self.images = []
        self.pending = None
        self.bind("<Configure>", self.defer if debounce else self.redraw)
        if command:
            self.config(cursor="hand2")
            self.bind("<Enter>", lambda e: self.change(hover=True))
            self.bind("<Leave>", lambda e: self.change(hover=False))
            self.bind("<FocusIn>", lambda e: self.change(focused=True))
            self.bind("<FocusOut>", lambda e: self.change(focused=False))
            self.bind(
                "<ButtonRelease-1>",
                lambda e: (
                    self.invoke()
                    if 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height()
                    else None
                ),
            )
            for key in ("<space>", "<Return>"):
                self.bind(key, lambda e: self.invoke())

    def defer(self, event):
        if self.pending:
            self.after_cancel(self.pending)
        self.pending = self.after(70, self.redraw)

    def invoke(self):
        if self.enabled and self.command:
            self.command()

    def change(self, **values):
        self.__dict__.update(values)
        if "enabled" in values:
            self.config(cursor="hand2" if self.enabled else "", takefocus=self.enabled)
        self.redraw()

    def redraw(self, event=None):
        w, h = self.winfo_width(), self.winfo_height()
        if min(w, h) < 5:
            return
        self.delete("all")
        self.images.clear()
        self.draw(self, w, h)
        if self.focused and self.enabled:
            self.create_rectangle(2, 2, w - 3, h - 3, outline="#57b6a2", dash=(3, 3))

    def image(self, x, y, im, anchor="center"):
        self.images.append(im)
        self.create_image(round(x), round(y), image=im, anchor=anchor)

    def label(self, x, y, value, face, color=INK, anchor="w"):
        self.create_text(round(x), round(y), text=value, font=face, fill=color, anchor=anchor)

    def panel(self, w, h, shade, outline=None, r=11):
        self.image(0, 0, rounded(w, h, px(r), shade, outline), "nw")


class Button(Tile):
    def __init__(self, parent, caption, symbol, command, *, variant="outline", **kw):
        self.caption, self.symbol, self.variant = caption, symbol, variant
        super().__init__(parent, self.paint, command, **kw)

    def paint(self, c, w, h):
        hover = c.hover and c.enabled
        face = font(15, True) if c.variant == "primary" else font(14)
        fg = INK if c.enabled else "#97a3aa"
        if c.variant == "primary":
            fg = WHITE
            c.panel(w, h, ("#076956" if hover else TEAL) if c.enabled else "#90bcb3")
        elif c.variant == "danger":
            fg = "#ae4048"
            c.panel(w, h, "#ffeaea" if hover else "#fff5f5", "#f3cbce")
        elif c.variant == "quiet":
            if hover:
                c.panel(w, h, SIDE)
            if c.enabled:
                fg = TEAL if hover else MUTED
        else:
            c.panel(w, h, SOFT if hover else WHITE, "#92c9bd" if hover else BORDER)
        size = px(18)
        x = (w - face.measure(c.caption) - size - px(8)) / 2
        if c.symbol:
            c.image(x + size / 2, h / 2, icon(c.symbol, fg, size))
        c.label(x + size + px(8), h / 2, c.caption, face, fg)


class Segments(tk.Frame):
    def __init__(self, parent, variable, options):
        super().__init__(parent, bg=WHITE)
        self.variable = variable
        self.items = []
        for i, value in enumerate(options):
            self.columnconfigure(i, weight=1, uniform="segment")
            cell = Tile(
                self,
                lambda c, w, h, v=value: self.paint(c, w, h, v),
                lambda v=value: variable.set(v),
                height=43,
            )
            cell.grid(row=0, column=i, sticky="ew", padx=(0, px(6) if i < len(options) - 1 else 0))
            self.items.append(cell)
        variable.trace_add("write", self.sync)

    def sync(self, *args):
        for cell in self.items:
            cell.redraw()

    def paint(self, c, w, h, value):
        active = self.variable.get() == value
        bg, edge, fg = (
            (SOFT, "#58b39f", TEAL) if active else (SIDE if c.hover and c.enabled else WHITE, BORDER, MUTED)
        )
        c.panel(w, h, bg, edge, 9)
        c.label(w / 2, h / 2, value, font(15, active, "Segoe UI"), fg, "center")
