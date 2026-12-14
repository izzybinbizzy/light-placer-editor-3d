"""
The overlay's text on Linux: Pillow's FreeType with the bundled DejaVu Sans, behind the
same calls as hud.py's GDI text (width, surface, text, flush), so hud.render is shared.
"""
from __future__ import annotations

import os
import sys

import numpy as np


def _font_dir() -> str:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return os.path.join(base, "fonts")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


class Text:
    """One 8-bit coverage image the size of the window; text is drawn white and read as coverage."""

    def __init__(self):
        from PIL import Image, ImageDraw, ImageFont
        self._image, self._draw_mod, self._font_mod = Image, ImageDraw, ImageFont
        d = _font_dir()
        self.files = {False: os.path.join(d, "DejaVuSans.ttf"), True: os.path.join(d, "DejaVuSans-Bold.ttf")}
        self.fonts = {}
        self.size = (0, 0)
        self.img = None
        self.draw = None
        self.arr = None                 # the image as an array, made once per text pass

    def _font(self, size, bold):
        key = (size, bold)
        f = self.fonts.get(key)
        if f is None:
            try:
                f = self._font_mod.truetype(self.files[bold], size)
            except OSError:
                f = self._font_mod.load_default(size)
            self.fonts[key] = f
        return f

    def width(self, text, size, bold):
        return int(round(self._font(size, bold).getlength(text))) if text else 0

    def surface(self, w, h):
        if (w, h) != self.size:
            self.img = self._image.new("L", (w, h), 0)
            self.draw = self._draw_mod.Draw(self.img)
            self.size = (w, h)
        return _Coverage(self)

    def text(self, x, y, text, size, bold):
        self.draw.text((int(x), int(y)), text, fill=255, font=self._font(size, bold))
        self.arr = None

    def flush(self):
        pass


class _Coverage:
    """Stands where hud.render keeps the GDI bitmap: `px[:] = 0` clears it, `px[:, :, :3]` reads the text."""

    def __init__(self, t: Text):
        self.t = t

    def __setitem__(self, key, value):
        ys, xs = (key + (slice(None),))[:2] if isinstance(key, tuple) else (slice(None), slice(None))
        w, h = self.t.size
        x0, x1 = xs.start or 0, w if xs.stop is None else xs.stop
        y0, y1 = ys.start or 0, h if ys.stop is None else ys.stop
        self.t.draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=0)
        self.t.arr = None

    def __getitem__(self, key):
        """px[rows, cols, channel(s)]: every channel of the grey coverage image is the same."""
        if self.t.arr is None:
            self.t.arr = np.asarray(self.t.img, dtype=np.uint8)
        cov = self.t.arr
        ys, xs, channels = key if isinstance(key, tuple) and len(key) == 3 else (*key, slice(None))
        base = cov[ys, xs]
        if isinstance(channels, (int, np.integer)):
            return base
        return np.repeat(base[..., None], 3, axis=-1)[..., channels]
