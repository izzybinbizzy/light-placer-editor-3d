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

    def flush(self):
        pass


class _Coverage:
    """Stands where hud.render keeps the GDI bitmap: `px[:] = 0` clears it, `px[:, :, :3]` reads the text."""

    def __init__(self, t: Text):
        self.t = t

    def __setitem__(self, key, value):
        self.t.draw.rectangle((0, 0, self.t.size[0], self.t.size[1]), fill=0)

    def __getitem__(self, key):
        cov = np.asarray(self.t.img, dtype=np.uint8)
        return np.repeat(cov[:, :, None], 3, axis=2)
