"""
The viewer's text overlay: one RGBA image, made again only when its text changes.
Text is drawn by Windows itself (GDI, Segoe UI, anti-aliased) into an off-screen
bitmap and used as coverage; panels and colour swatches are filled with numpy. This
keeps Pillow's FreeType library (about 1 MB) out of the packed program.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

TEXT = (232, 223, 200, 255)
DIM = (150, 144, 132, 255)
ACCENT = (93, 179, 240, 255)
WARN = (211, 139, 63, 255)
ERR = (220, 90, 70, 255)
OK = (106, 170, 100, 255)
PANEL = (12, 12, 18, 120)          # the three panels: see-through enough that the scene shows behind them

# each keyed panel's header row as last drawn, in framebuffer pixels: key -> (x0, y0, x1, y1); a click there folds it
HEADERS: dict = {}

if os.name == "nt":
    from ctypes import wintypes

    _gdi32 = ctypes.windll.gdi32
    _gdi32.CreateFontW.restype = wintypes.HFONT
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    _gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                        ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.GdiFlush.restype = wintypes.BOOL
    _gdi32.GdiFlush.argtypes = []
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
    _gdi32.GetTextExtentPoint32W.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int,
                                             ctypes.POINTER(wintypes.SIZE)]
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    _gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]

    ANTIALIASED_QUALITY = 4
    TRANSPARENT = 1


    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                    ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                    ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                    ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
                    ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


    class _Gdi:
        """One memory DC, its fonts and a 32-bit top-down bitmap the size of the window."""

        def __init__(self):
            self.dc = _gdi32.CreateCompatibleDC(None)
            _gdi32.SetBkMode(self.dc, TRANSPARENT)
            _gdi32.SetTextColor(self.dc, 0x00FFFFFF)
            self.fonts = {}
            self.current = None
            self.bmp = None
            self.size = (0, 0)
            self.pixels = None

        def font(self, size, bold):
            key = (size, bold)
            f = self.fonts.get(key)
            if f is None:
                f = _gdi32.CreateFontW(-size, 0, 0, 0, 700 if bold else 400, 0, 0, 0, 1, 0, 0,
                                       ANTIALIASED_QUALITY, 0, "Segoe UI")
                self.fonts[key] = f
            if self.current != key:
                _gdi32.SelectObject(self.dc, f)
                self.current = key

        def width(self, text, size, bold):
            if not text:
                return 0
            self.font(size, bold)
            sz = wintypes.SIZE()
            _gdi32.GetTextExtentPoint32W(self.dc, text, len(text), ctypes.byref(sz))
            return sz.cx

        def surface(self, w, h):
            if (w, h) != self.size:
                bi = _BITMAPINFOHEADER()
                bi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                bi.biWidth, bi.biHeight, bi.biPlanes, bi.biBitCount = w, -h, 1, 32
                bits = ctypes.c_void_p()
                bmp = _gdi32.CreateDIBSection(self.dc, ctypes.byref(bi), 0, ctypes.byref(bits), None, 0)
                if not bmp:
                    raise OSError("could not make the overlay bitmap")
                _gdi32.SelectObject(self.dc, bmp)
                if self.bmp:
                    _gdi32.DeleteObject(self.bmp)
                self.bmp = bmp
                self.size = (w, h)
                buf = (ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)
                self.pixels = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
            return self.pixels

        def text(self, x, y, text, size, bold):
            self.font(size, bold)
            _gdi32.TextOutW(self.dc, int(x), int(y), text, len(text))

        def flush(self):
            _gdi32.GdiFlush()


_GDI = None


def _gdi():
    global _GDI
    if _GDI is None:
        if os.name == "nt":
            _GDI = _Gdi()
        else:
            from .textft import Text
            _GDI = Text()
    return _GDI


GRAPH = "\x00graph"


class Panel:
    """Lines of (text, color, bold, swatch) laid out top-down."""

    def __init__(self, width, size=14, bg=PANEL, border=None, key=None):
        self.width = width
        self.size = size
        self.lines = []
        self.bg = bg                # the panel's fill
        self.border = border        # a 1-pixel frame (a menu), or None
        self.key = key              # a panel that folds: its first line is its header (HEADERS)

    def add(self, text, color=TEXT, bold=False, swatch=None, indent=0):
        self.lines.append((str(text), color, bold, swatch, indent))

    def gap(self):
        self.lines.append(("", TEXT, False, None, 0))

    def graph(self, curves, height=120):
        """A small line graph: curves = [(ys 0..1 along x, rgba)], drawn the panel's width."""
        self.lines.append((GRAPH, curves, height, None, 0))


def _wrap(g, text, size, bold, width):
    words = text.split(" ")
    out, cur = [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if g.width(t, size, bold) <= width or not cur:
            cur = t
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return out


def _rounded(out, x0, y0, x1, y1, rgba, r=6):
    h, w = out.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return
    out[y0:y1, x0:x1] = rgba
    for dy in range(min(r, y1 - y0)):            # cut the four corners round
        cut = r - int(round((r * r - (r - dy - 0.5) ** 2) ** 0.5))
        if cut <= 0:
            continue
        for yy in (y0 + dy, y1 - 1 - dy):
            out[yy, x0:x0 + cut] = 0
            out[yy, x1 - cut:x1] = 0


def _graph(out, x, y, w, h, curves):
    """Axes and curves into the overlay (row 0 at the top); ys are 0..1, clipped."""
    H, W = out.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H or w < 8 or h < 8:
        return
    out[y + h - 1, x:x + w] = (150, 152, 165, 255)
    out[y:y + h, x] = (150, 152, 165, 255)
    for k in (1, 2, 3):                                   # quarter lines
        yy = y + h - 1 - int(round((h - 1) * k / 4))
        out[yy, x + 1:x + w:4] = (90, 92, 104, 255)
    for ys, rgba in curves:
        ys = np.clip(np.asarray(ys, float), 0.0, 1.0)
        if len(ys) < 2:
            continue
        xs = np.linspace(x + 1, x + w - 1, len(ys))
        py = y + h - 1 - ys * (h - 2)
        for i in range(len(ys) - 1):                      # a 2-pixel line through every sample
            n = int(max(abs(xs[i + 1] - xs[i]), abs(py[i + 1] - py[i]), 1)) + 1
            lx = np.linspace(xs[i], xs[i + 1], n).round().astype(int)
            ly = np.linspace(py[i], py[i + 1], n).round().astype(int)
            for dy in (0, 1):
                yy = np.clip(ly + dy, y, y + h - 1)
                out[yy, np.clip(lx, x, x + w - 1)] = rgba


def render_onto(base, panels):
    """Draw panels over a finished overlay (a copy of it): the right-click menu over the cached HUD."""
    out = base.copy()
    h, w = out.shape[:2]
    _draw(out, _gdi(), w, h, panels)
    return out


def render(size, panels):
    """panels: list of (Panel, anchor 'tl'|'tr'|'bl'|'br'). -> RGBA uint8 array (h, w, 4),
    row 0 at the top (the overlay quad's texture coordinates put it there)."""
    w, h = max(size[0], 1), max(size[1], 1)
    g = _gdi()
    out = np.zeros((h, w, 4), np.uint8)
    HEADERS.clear()
    # a framed panel (a menu) is a layer above the rest: drawn whole after them, text included
    _draw(out, g, w, h, [p for p in panels if p[0].border is None])
    _draw(out, g, w, h, [p for p in panels if p[0].border is not None])
    return out


def _draw(out, g, w, h, panels):
    texts = {}                                    # color -> [(x, y, text, size, bold)]
    for panel, anchor in panels:
        if not panel.lines:
            continue
        lh = panel.size + 5
        rows = []
        head_rows = 0
        for n, (text, color, bold, swatch, indent) in enumerate(panel.lines):
            if text == GRAPH:
                rows.append((GRAPH, color, bold, None, 0))
                continue
            avail = panel.width - 20 - indent - (18 if swatch else 0)
            parts = _wrap(g, text, panel.size, bold, avail) if text else [""]
            for k, part in enumerate(parts):
                rows.append((part, color, bold, swatch if k == 0 else None, indent + (12 if k else 0)))
            if n == 0:
                head_rows = len(parts)
        ph = 12 + sum((r[2] + 6) if r[0] == GRAPH else lh for r in rows)
        pw = panel.width
        if isinstance(anchor, tuple):            # (x, y): a menu at the cursor, kept on screen
            x = int(min(max(anchor[0], 0), max(w - pw, 0)))
            y = int(min(max(anchor[1], 0), max(h - ph, 0)))
        else:
            x = 10 if anchor in ("tl", "bl") else w - pw - 10
            y = 10 if anchor in ("tl", "tr") else h - ph - 10
            y = max(y, 10)
        ph = min(ph, h - 20, getattr(panel, "max_h", None) or h)
        if panel.key is not None:
            HEADERS[panel.key] = (x, y, x + pw, min(y + 7 + head_rows * lh, y + ph))
        if panel.border is not None:
            _rounded(out, x - 1, y - 1, x + pw + 1, y + ph + 1, panel.border)
        _rounded(out, x, y, x + pw, y + ph, panel.bg)
        cy = y + 7
        box = (x, y, x + pw, y + ph)             # this panel: the only area its text pass touches
        for part, color, bold, swatch, indent in rows:
            if part == GRAPH:
                gh = bold
                if cy + gh > y + ph:
                    break
                _graph(out, x + 10, cy + 3, pw - 20, gh, color)
                cy += gh + 6
                continue
            if cy + lh > y + ph:
                break
            cx = x + 10 + indent
            if swatch is not None:
                sx, sy = cx, cy + 3
                if 0 <= sy and sy + 13 <= h and 0 <= sx and sx + 13 <= w:
                    out[sy:sy + 13, sx:sx + 13] = (0, 0, 0, 255)
                    out[sy + 1:sy + 12, sx + 1:sx + 12] = tuple(int(c) for c in swatch) + (255,)
                cx += 18
            if part:
                texts.setdefault((tuple(color), box), []).append((cx, cy, part, panel.size, bold, box))
            cy += lh
    if texts:
        px = g.surface(w, h)
        for (color, _panel), items in texts.items():
            # clear, draw and read back only the panels this colour has text in
            x0 = max(min(it[5][0] for it in items), 0)
            y0 = max(min(it[5][1] for it in items), 0)
            x1 = min(max(it[5][2] for it in items), w)
            y1 = min(max(it[5][3] for it in items), h)
            if x1 <= x0 or y1 <= y0:
                continue
            px[y0:y1, x0:x1] = 0
            for cx, cy, part, sz, bold, _box in items:
                g.text(cx, cy, part, sz, bold)
            g.flush()
            cov = px[y0:y1, x0:x1, 0]                # white text on black: one channel is the coverage
            ys, xs = np.nonzero(cov)
            if not len(ys):
                continue
            ys = ys + y0
            xs = xs + x0
            cov = None
            a = px[ys, xs, 0].astype(np.float32)[:, None] / 255.0
            dst = out[ys, xs].astype(np.float32)
            rgb = dst[:, :3] * (1.0 - a) + np.array(color[:3], np.float32) * a
            alpha = np.maximum(dst[:, 3:4], a * 255.0)
            out[ys, xs] = np.concatenate([rgb, alpha], axis=1).clip(0, 255).astype(np.uint8)
