"""Japanese text with Pillow (TouchDesigner: Text TOPs with the font Meiryo).
Sizes are given as TouchDesigner's Font Size, which is in points: 1 pt = 4/3 px (measured on
2026-11-23: the problem line, default size 30, was as wide as Pillow's Meiryo at 40 px; the title,
38, is ~51 px per kanji on TouchDesigner's screen).
Every text is rendered once into a premultiplied RGBA patch and cached."""

PT = 4.0 / 3.0
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_FILES = [r'C:\Windows\Fonts\meiryo.ttc', r'C:\Windows\Fonts\YuGothM.ttc', r'C:\Windows\Fonts\msgothic.ttc',
              '/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
_fonts = {}
_cache = {}


def font(size):
    """Meiryo at TouchDesigner's Font Size `size` (points)."""
    size = int(round(size * PT))
    f = _fonts.get(size)
    if f is None:
        for p in FONT_FILES:
            if os.path.exists(p):
                f = ImageFont.truetype(p, size)
                break
        else:
            f = ImageFont.load_default()
        _fonts[size] = f
    return f


def width(text, size):
    return float(font(size).getlength(text))


def patch(text, size, rgb, box=None, line_gap=0):
    """Premultiplied RGBA float32 picture of the text (top-left aligned, lines spaced like the Text TOP).
    box: (w, h) to clip to, as the Text TOP's resolution did."""
    key = (text, size, tuple(round(c, 3) for c in rgb), box, line_gap)
    p = _cache.get(key)
    if p is not None:
        return p
    f = font(size)
    lines = text.split('\n') if text else ['']
    asc, desc = f.getmetrics()
    lh = min(asc + desc, int(round(1.4 * size * PT))) + line_gap     # Meiryo's own line height is ~1.5 em
    w = int(max([f.getlength(t) for t in lines] + [1])) + 4
    h = lh * len(lines)
    if box:
        w, h = min(w, box[0]), min(h, box[1])
    img = Image.new('L', (max(1, w), max(1, h)), 0)
    d = ImageDraw.Draw(img)
    for i, t in enumerate(lines):
        d.text((0, i * lh), t, font=f, fill=255)
    a = np.asarray(img, np.float32)                       # coverage 0..255
    out = np.zeros((a.shape[0], a.shape[1], 4), np.float32)
    for k in range(3):
        out[:, :, k] = a * (float(rgb[k]) / 255.0)        # premultiplied: colour (0..255) x coverage
    out[:, :, 3] = a
    if len(_cache) > 400:
        _cache.clear()
    _cache[key] = out
    return out
