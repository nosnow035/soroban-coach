"""Finger marks (珠算システムv3 DAT abacus_coach/finger_marks, unchanged but the settings and paths):
a small round badge with a hand at the tail of every arrow.
  orange ring, thumb up        親指     - 一珠を入れる
  blue ring, index finger down 人差し指 - 一珠を払う, 五珠を入れる
  blue / white ring, index up  人差し指 - 五珠を払う (white = 爪, with the nail / pad guide)
Finger Style: emoji (glyphs) | photo | draw (assets/finger_<style>_*.png)."""
import cv2
import numpy as np

from . import path

FILES = {'thumb': 'finger_thumb.png', 'index_down': 'finger_index_down.png', 'index_up': 'finger_index_up.png',
         'legend': 'finger_legend.png',
         'index_nail': 'finger_index_nail.png', 'legend_guide': 'finger_legend_guide.png',
         'sweep_pad': 'sweep_pad.png', 'sweep_nail': 'sweep_nail.png', 'sweep_order': 'sweep_order.png'}
KEY = {('earth', 'in'): 'thumb', ('earth', 'out'): 'index_down',
       ('heaven', 'in'): 'index_down', ('heaven', 'out'): 'index_up'}
PICTURED = ('thumb', 'index_down', 'index_up', 'index_nail', 'legend', 'legend_guide')
STYLES = ('emoji', 'photo', 'draw')
PHOTO_SCALE = 1.3


class Fingers:
    def __init__(self, cfg):
        self.c = cfg['coach']
        self._cache = {}

    def style(self):
        s = str(self.c.get('Fingerstyle', 'emoji'))
        return s if s in STYLES else 'emoji'

    def photos(self):
        return self.style() != 'emoji'

    def _read(self, fname):
        """The file as premultiplied RGBA float32 (read once), or None when it is missing."""
        key = ('file', fname)
        if key not in self._cache:
            img = None
            try:
                img = cv2.imdecode(np.fromfile(path('assets', fname), np.uint8), cv2.IMREAD_UNCHANGED)
            except Exception:
                img = None
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32)
                img[:, :, :3] *= img[:, :, 3:4] / 255.0
            else:
                img = None
            self._cache[key] = img
        return self._cache[key]

    def picture(self, name):
        s = self.style()
        img = self._read('finger_%s_%s.png' % (s, name)) if (s != 'emoji' and name in PICTURED) else None
        return img if img is not None else self._read(FILES[name])

    def _patch(self, name, size, flip):
        key = (name, int(size), bool(flip), self.style())
        if key not in self._cache:
            img = self.picture(name)
            p = None
            if img is not None:
                p = cv2.resize(img, (int(size), int(size)), interpolation=cv2.INTER_AREA)
                if flip:
                    p = p[::-1, ::-1]
                p = np.ascontiguousarray(p)
            self._cache[key] = p
        return self._cache[key]

    def paste(self, canvas, name, cx, cy, size, flip=False):
        """Alpha-over the mark, centred at (cx, cy), on a uint8 RGBA canvas (y down)."""
        size = int(round(size * PHOTO_SCALE)) if (name in PICTURED and self.photos()) else int(size)
        p = self._patch(name, size, flip)
        if p is None:
            return False
        h, w = canvas.shape[:2]
        x0, y0 = int(round(cx - size / 2.0)), int(round(cy - size / 2.0))
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
        if xb <= xa or yb <= ya:
            return False
        s = p[ya - y0:yb - y0, xa - x0:xb - x0]
        d = canvas[ya:yb, xa:xb].astype(np.float32)
        a = s[:, :, 3:4] / 255.0
        out = np.empty_like(d)
        out[:, :, :3] = s[:, :, :3] + d[:, :, :3] * (1.0 - a)
        out[:, :, 3] = np.maximum(d[:, :, 3], s[:, :, 3])
        canvas[ya:yb, xa:xb] = np.clip(out, 0, 255).astype(np.uint8)
        return True

    def mark(self, canvas, part, direction, cx, cy, size, flip=False, guide=False):
        name = KEY[(part, direction)]
        if guide and name == 'index_up' and self.picture('index_nail') is not None:
            name = 'index_nail'
        return self.paste(canvas, name, cx, cy, size, flip)
