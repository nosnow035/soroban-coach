"""The 1280 x 720 screen of the AR coach, laid out as in 珠算システムv3 (Over TOPs lay1 .. lay9):

  (20, 10)   the problem line (t_head), the digit being added red (Red Digit)
  (20, 72)   the drawn abacus 640 x 470 (Script TOP 'schema' + the labels of 'schema_text')
  (680, 72)  the camera 580 x 316, cropped to the abacus, with the AR layer (Script TOP 'ar')
  (680, 392) the finger legend (Script TOP 'fingers'), the colour legend below it (t_moves)
  (20, 554)  the step's title (t_title), then how (t_how) and a note (t_sub) when Simple Text is off
  all over: the 正解 stamp (Script TOP 'stamp')

The drawing code is the Script TOPs' code (schema_callbacks, ar_callbacks, fingers_callbacks,
sweep_callbacks, stamp_callbacks) with the operators replaced by the coach / detector objects.
Like TouchDesigner's Over TOP, every layer is composited as premultiplied RGBA."""
import time

import cv2
import numpy as np

from . import abacus_lib, slot_reader, text
from .coach import (CAM_PANEL, STAMP_PATH, clear_phase, done_columns, schema_geometry, step_groups)
from .coach_plan import bead_boxes, digits_of, move_slots

W, H = 1280, 720
BG = (0.055, 0.065, 0.085)
HEAD_RGB = (0.95, 0.96, 0.97)
RED_RGB = (1.0, 0.22, 0.22)
HEAD_PT = 30                     # the Text TOP t_head had the default Font Size
TITLE_RGB = (1.0, 0.86, 0.3)
SUB_RGB = (0.75, 0.78, 0.82)

# schema_callbacks
PANEL = (22, 26, 32, 255)
FRAME = (58, 44, 32, 255)
ROD = (196, 186, 166, 255)
BEAM = (226, 226, 220, 255)
BEAD = (150, 104, 62, 255)
BEAD_EDGE = (92, 62, 36, 255)
IN_COL = (61, 220, 132)
OUT_COL = (255, 79, 163)
STEP_COL = (255, 214, 64)
START_COL = (96, 176, 255)                               # 四則演算: where to start (blue)
START_RGB = (0.45, 0.74, 1.0)
DARK = (12, 14, 18)
EDGE = (12, 14, 18)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---- compositing ----------------------------------------------------------------------------------
def over(dst, src, x, y):
    """Premultiplied src (float32 RGBA, 0..255) over dst (float32 RGB or RGBA, 0..255) at (x, y)."""
    h, w = dst.shape[:2]
    sh, sw = src.shape[:2]
    xa, ya, xb, yb = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
    if xb <= xa or yb <= ya:
        return
    s = src[ya - y:yb - y, xa - x:xb - x]
    keep = 1.0 - s[:, :, 3:4] * (1.0 / 255.0)
    region = dst[ya:yb, xa:xb]
    k = 4 if dst.shape[2] == 4 else 3
    region[:, :, :k] *= keep                                  # in place: no full-size temporaries
    region[:, :, :k] += s[:, :, :k]


def put_text(dst, s, x, y, size, rgb, box=None, gap=0):
    if s:
        over(dst, text.patch(s, size, [c * 255.0 for c in rgb], box, gap), int(x), int(y))


# ---- the drawn abacus (schema_callbacks.onCook) ---------------------------------------------------
def _hex(xc, y0, y1, half_w):
    ym = (y0 + y1) / 2.0
    hh = (y1 - y0) / 2.0 * 0.92
    return np.array([[xc - half_w, ym], [xc - half_w * 0.35, ym - hh], [xc + half_w * 0.35, ym - hh],
                     [xc + half_w, ym], [xc + half_w * 0.35, ym + hh], [xc - half_w * 0.35, ym + hh]], np.int32)


def _bead(canvas, xc, y0, y1, half_w, fill, edge, thick=2):
    pts = _hex(xc, y0, y1, half_w)
    if fill is not None:
        cv2.fillPoly(canvas, [pts], fill, cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, edge, thick, cv2.LINE_AA)
    return pts


def _blend(canvas, pts, col, alpha):
    layer = canvas.copy()
    cv2.fillPoly(layer, [pts], (*col, 255), cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, canvas)


def _band(canvas, x0, y0, x1, y1, col, alpha):
    layer = canvas.copy()
    cv2.rectangle(layer, (int(x0), int(y0)), (int(x1), int(y1)), (*col, 255), -1)
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, canvas)


def _dashed(canvas, pts, col, thick=2, dash=7):
    for i in range(len(pts)):
        a, b = pts[i].astype(float), pts[(i + 1) % len(pts)].astype(float)
        seg = np.linalg.norm(b - a)
        k = max(1, int(seg // (2 * dash)))
        for j in range(k):
            p = a + (b - a) * (2 * j * dash / seg)
            q = a + (b - a) * min(1.0, (2 * j + 1) * dash / seg)
            cv2.line(canvas, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), col, thick, cv2.LINE_AA)


def _sbadge(canvas, x, y, txt, r, fill, ring, tcol):
    cv2.circle(canvas, (int(x), int(y)), r, fill, -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(x), int(y)), r, ring, 2, cv2.LINE_AA)
    scale = 0.42 + 0.018 * r
    (tw, th), _ = cv2.getTextSize(txt, FONT, scale, 2)
    cv2.putText(canvas, txt, (int(x - tw / 2), int(y + th / 2)), FONT, scale, tcol, 2, cv2.LINE_AA)


def _check(canvas, x, y, size, col, thick):
    pts = np.array([[x - size, y], [x - size * 0.3, y + size * 0.7], [x + size, y - size * 0.8]], np.int32)
    cv2.polylines(canvas, [pts], False, (*DARK, 255), thick + 4, cv2.LINE_AA)
    cv2.polylines(canvas, [pts], False, (*col, 255), thick, cv2.LINE_AA)


def _group_col(ms):
    ds = {m[2] for m in ms}
    return IN_COL if ds == {'in'} else OUT_COL if ds == {'out'} else STEP_COL


def _arrow(canvas, xs, slots, half_w, c, now, to, col, thick):
    yc_now = (slots[now[0]][0] + slots[now[-1]][1]) / 2
    yc_to = (slots[to[0]][0] + slots[to[-1]][1]) / 2
    sgn = 1 if yc_to > yc_now else -1
    span = max(abs(yc_to - yc_now), 30)
    ax = int(xs[c] + half_w + 4 + thick)
    a, b = (ax, int(yc_now - 0.4 * sgn * span)), (ax, int(yc_now + 0.9 * sgn * span))
    cv2.arrowedLine(canvas, a, b, (*DARK, 255), thick + 4, cv2.LINE_AA, tipLength=0.4)
    cv2.arrowedLine(canvas, a, b, (*col, 255), thick, cv2.LINE_AA, tipLength=0.4)
    return a


def draw_schema(co, F):
    n = co._n()
    g = schema_geometry(n)
    w, h = g['w'], g['h']
    canvas = np.zeros((h, w, 4), np.uint8)
    canvas[:] = PANEL
    S = co.S
    st = co.step()
    focus = co._focus()
    xs, pitch = g['xs'], g['pitch']
    top, b0, b1, bot = g['rows']
    hv = np.linspace(top, b0, 3)
    ea = np.linspace(b1, bot, 6)
    slots = [(hv[0], hv[1]), (hv[1], hv[2])] + [(ea[j], ea[j + 1]) for j in range(5)]
    half_w = min(pitch * 0.40, 46)
    F = F if co._fingermarks() else None
    fsize = int(max(18, min(28, pitch * 0.40)))
    marks = []

    live = bool(S['running'] and st and S['cur'] is not None and not S['done_at'])
    grp = step_groups(S, st, n) if live else []
    now_num = grp[0][0] if grp else None
    hl = grp[0][1][0][0] if (focus and grp) else (st.get('col') if (S['running'] and st and not S['done_at']) else None)
    if not co._stepbox():                                # v4: no yellow box around the column (config Stepbox)
        hl = None
    if hl is not None:
        x0, x1 = xs[hl] - pitch / 2 + 3, xs[hl] + pitch / 2 - 3
        _band(canvas, x0, g['lane_y'] - 20, x1, bot + 8, STEP_COL, 0.10)
        cv2.rectangle(canvas, (int(x0), int(g['lane_y'] - 20)), (int(x1), int(bot + 8)), (*STEP_COL, 255), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (g['left'] - 14, top - 14), (g['right'] + 14, bot + 14), FRAME, 10)
    sc = co.view.get('start_col') if (S['running'] and st and not S['done_at']) else None
    if sc is not None:                                   # 四則演算: where to start - a blue dashed box + its label
        o = 6 if sc == hl else 0                         # just outside the yellow box when they meet
        x0, x1 = xs[sc] - pitch / 2 + 3 - o, xs[sc] + pitch / 2 - 3 + o
        y0, y1 = g['lane_y'] - 20 - o, bot + 8 + o
        _dashed(canvas, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), (*START_COL, 255), 3, 9)
        cv2.rectangle(canvas, (int(xs[sc] - pitch / 2 + 5), int(g['label_y'] - 30)),
                      (int(xs[sc] + pitch / 2 - 5), int(g['label_y'] + 6)), (*START_COL, 255), -1, cv2.LINE_AA)
    for x in xs:
        cv2.line(canvas, (x, top), (x, bot), ROD, 3, cv2.LINE_AA)
    cv2.rectangle(canvas, (g['left'] - 10, b0), (g['right'] + 10, b1), BEAM, -1)
    for c in range(n):
        if (n - 1 - c) % 3 == 0:
            cv2.circle(canvas, (xs[c], (b0 + b1) // 2), 3, (40, 40, 40, 255), -1, cv2.LINE_AA)

    value = S['cur'] if (S['running'] and S['cur'] is not None) else 0
    cur_d = digits_of(value, n)
    moving = {}
    for num, ms in grp:
        for (c, part, d, cnt) in ms:
            now, to = move_slots(cur_d[c], part, d, cnt)
            for s in now:
                moving[(c, s)] = (num, d)
    for c in range(n):
        hslot, eslots = bead_boxes(cur_d[c], None)
        for s in [hslot] + eslots:
            y0, y1 = slots[s]
            if (c, s) in moving:
                num, d = moving[(c, s)]
                col = IN_COL if d == 'in' else OUT_COL
                if num == now_num or not focus:
                    _bead(canvas, xs[c], y0, y1, half_w, (*col, 255), (255, 255, 255, 255), 2)
                else:
                    dim = tuple(int(0.45 * a + 0.55 * b) for a, b in zip(col, BEAD_EDGE[:3]))
                    _bead(canvas, xs[c], y0, y1, half_w, BEAD, (*dim, 255), 2)
            else:
                _bead(canvas, xs[c], y0, y1, half_w, BEAD, BEAD_EDGE, 2)

    for num, ms in grp:
        if focus and num != now_num:
            continue
        for (c, part, d, cnt) in ms:
            col = IN_COL if d == 'in' else OUT_COL
            now, to = move_slots(cur_d[c], part, d, cnt)
            for s in to:
                if (c, s) in moving:
                    continue
                pts = _hex(xs[c], slots[s][0], slots[s][1], half_w)
                _blend(canvas, pts, col, 0.30)
                _dashed(canvas, pts, (*col, 255), 2)
            marks.append((part, d, _arrow(canvas, xs, slots, half_w, c, now, to, col, 7 if focus else 4)))
    if F is not None:
        for part, d, (mx, my) in marks:
            F.mark(canvas, part, d, mx, my, fsize, False, co._nailguide())

    if live and st['kind'] == 'clear':                   # ご破算: two whole-board actions
        phase = clear_phase(S['cur'], n)
        ax = int(g['left'] - 44)
        if phase == 'tilt':
            for c in range(n):
                k = cur_d[c] % 5
                for s in range(2, 2 + k):
                    y0, y1 = slots[s]
                    _bead(canvas, xs[c], y0, y1, half_w, (*OUT_COL, 255), (255, 255, 255, 255), 2)
            cv2.arrowedLine(canvas, (ax, int(top)), (ax, int(bot)), (*DARK, 255), 13, cv2.LINE_AA, tipLength=0.12)
            cv2.arrowedLine(canvas, (ax, int(top)), (ax, int(bot)), (*OUT_COL, 255), 8, cv2.LINE_AA, tipLength=0.12)
            _sbadge(canvas, ax, g['lane_y'], '1', 17, (*OUT_COL, 255), (255, 255, 255, 255), (*DARK, 255))
        elif phase == 'slide':
            ym = int((slots[1][0] + slots[1][1]) / 2)
            for c in range(n):
                if cur_d[c] >= 5:
                    y0, y1 = slots[1]
                    _bead(canvas, xs[c], y0, y1, half_w, (*OUT_COL, 255), (255, 255, 255, 255), 2)
            x0, x1 = int(g['left'] - 6), int(g['right'] + 6)
            cv2.arrowedLine(canvas, (x0, ym), (x1, ym), (*DARK, 255), 11, cv2.LINE_AA, tipLength=0.04)
            cv2.arrowedLine(canvas, (x0, ym), (x1, ym), (*OUT_COL, 255), 6, cv2.LINE_AA, tipLength=0.04)
            _sbadge(canvas, ax, ym, '2', 17, (*OUT_COL, 255), (255, 255, 255, 255), (*DARK, 255))
            if F is not None:
                F.paste(canvas, 'index_down', x0, ym, fsize)
            _check(canvas, ax, g['lane_y'] - 2, 9, IN_COL, 4)

    lane = {}
    for num, ms in grp:
        lane.setdefault(ms[0][0], []).append((num, ms))
    if co._numbers_on_beads():
        dx, dy = (15, 7) if F is not None else (-2, 2)
        for num, ms in grp:
            for (c, part, d, cnt) in ms:
                now, to = move_slots(cur_d[c], part, d, cnt)
                bx, by = xs[c] - half_w + dx, slots[now[0]][0] + dy
                if focus and num != now_num:
                    _sbadge(canvas, bx, by, str(num), 10, (52, 56, 64, 255), (120, 126, 136, 255), (200, 204, 210, 255))
                else:
                    _sbadge(canvas, bx, by, str(num), 13, (*DARK, 255), (255, 255, 255, 255), (255, 255, 255, 255))
    else:
        for c, items in lane.items():
            for j, (num, ms) in enumerate(items):
                x = xs[c] + (j - (len(items) - 1) / 2.0) * min(30, pitch * 0.42)
                if num == now_num:
                    _sbadge(canvas, x, g['lane_y'], str(num), 17, (*_group_col(ms), 255), (255, 255, 255, 255), (*DARK, 255))
                elif focus:
                    _sbadge(canvas, x, g['lane_y'], str(num), 11, (52, 56, 64, 255), (120, 126, 136, 255), (200, 204, 210, 255))
                else:
                    _sbadge(canvas, x, g['lane_y'], str(num), 13, (*DARK, 255), (255, 255, 255, 255), (255, 255, 255, 255))
    if live:
        for c in done_columns(S, st, n):
            if c not in lane:
                _check(canvas, xs[c], g['lane_y'] - 2, 9, IN_COL, 4)

    if S['running'] and st:                              # the board now and the goal under each column
        goal_d = digits_of(st['target'], n)
        for c in range(n):
            ok = S['cur'] is not None and cur_d[c] == goal_d[c]
            rows = ((cur_d[c] if S['cur'] is not None else None, (*IN_COL, 255) if ok else (235, 235, 235, 255), g['now_y']),
                    (goal_d[c], (*IN_COL, 255) if ok else (*STEP_COL, 255), g['goal_y']))
            for dval, colr, y in rows:
                if dval is None:
                    continue
                txt = str(dval)
                (tw, th), _ = cv2.getTextSize(txt, FONT, 0.9, 2)
                cv2.putText(canvas, txt, (xs[c] - tw // 2, y), FONT, 0.9, colr, 2, cv2.LINE_AA)
    if S['done_at']:
        cx, cy = (g['left'] + g['right']) // 2, (top + bot) // 2
        cv2.circle(canvas, (cx, cy), 70, (*DARK, 200), -1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array([[cx - 36, cy + 2], [cx - 8, cy + 30], [cx + 40, cy - 28]], np.int32)],
                      False, (*IN_COL, 255), 12, cv2.LINE_AA)
    return canvas


# ---- the AR layer on the camera picture (ar_callbacks.onCook) -------------------------------------
def _geom(det, rd, n):
    xs, pitch, rows = rd.get('xs'), rd.get('pitch'), rd.get('rows')
    if xs is None or pitch is None or rows is None or len(xs) != n:
        model_path, geom_path = det.model_paths()
        _, fixed = slot_reader.load(model_path, geom_path)
        lay = slot_reader.geometry_for(n, fixed, geom_path)
        xs, pitch, rows = lay['xs'], lay['pitch'], lay['rows']
    top, bt, bb, bot = [float(v) for v in rows]
    hv = np.linspace(top, bt, 3)
    ea = np.linspace(bb, bot, 6)
    slots = [(hv[0], hv[1]), (hv[1], hv[2])] + [(ea[j], ea[j + 1]) for j in range(5)]
    return [float(x) for x in xs], float(pitch), slots, (top, bot)


def _to_img(Hm, pts, n, w, h):
    b = np.asarray(pts, dtype=np.float64) / np.array([120.0 * n, 480.0])
    p = abacus_lib.transform(Hm, b) * np.array([w, h])
    return np.round(p).astype(np.int32)


def _abadge(canvas, xy, txt, flip, r, fill):
    x, y = int(xy[0]), int(xy[1])
    patch = np.zeros((2 * r + 4, 2 * r + 4, 4), np.uint8)
    cv2.circle(patch, (r + 2, r + 2), r, (*fill, 240), -1, cv2.LINE_AA)
    cv2.circle(patch, (r + 2, r + 2), r, (255, 255, 255, 255), 2, cv2.LINE_AA)
    scale = max(0.35, r / 24.0)
    (tw, th), _ = cv2.getTextSize(txt, FONT, scale, 2)
    tc = EDGE if fill != EDGE else (255, 255, 255)
    cv2.putText(patch, txt, (r + 2 - tw // 2, r + 2 + th // 2), FONT, scale, (*tc, 255), 2, cv2.LINE_AA)
    if flip:
        patch = patch[::-1, ::-1]
    h, w = canvas.shape[:2]
    y0, x0 = y - r - 2, x - r - 2
    if y0 < 0 or x0 < 0 or y0 + patch.shape[0] > h or x0 + patch.shape[1] > w:
        return
    region = canvas[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]]
    m = patch[:, :, 3:4] > 0
    region[:] = np.where(m, patch, region)


def draw_ar(co, F, w, h):
    canvas = np.zeros((h, w, 4), np.uint8)
    S = co.S
    st = co.step()
    det = co.det
    pose = det.pose
    Hm = pose.get('H_b2i')
    if not (S['running'] and st and Hm is not None and S['cur'] is not None and pose.get('quad') is not None):
        return canvas
    n = co._n()
    focus = co._focus()
    rd = pose.get('reading') or {}
    xs, pitch, slots, (top, bot) = _geom(det, rd, n)
    flip = bool(co.c['Learnerview'])
    cur_d = digits_of(S['cur'], n)
    grp = step_groups(S, st, n) if not S['done_at'] else []
    a, b = _to_img(Hm, [[xs[0] - 0.5 * pitch, (top + bot) / 2], [xs[0] + 0.5 * pitch, (top + bot) / 2]], n, w, h)
    pp = float(np.hypot(*(b - a)))
    crop = co.crop or (0.0, 1.0, 0.0, 1.0)
    shown = max(0.05, crop[1] - crop[0]) * w
    scale = CAM_PANEL[0] / shown
    thick = max(2, int(round(4.0 / scale)))
    r = max(7, int(round(min(16.0 / scale, 0.62 * pp))))
    F = F if co._fingermarks() else None
    fsize = max(12, int(round(24.0 / scale)))
    nums = co._numbers_on_camera()
    marks = []
    hl = grp[0][1][0][0] if (focus and grp) else st.get('col')
    if not co._stepbox():                                # v4: no yellow box on the camera either
        hl = None
    if hl is not None and not S['done_at']:
        box = [[xs[hl] - 0.5 * pitch, top], [xs[hl] + 0.5 * pitch, top], [xs[hl] + 0.5 * pitch, bot],
               [xs[hl] - 0.5 * pitch, bot]]
        cv2.polylines(canvas, [_to_img(Hm, box, n, w, h)], True, (*STEP_COL, 220), max(2, thick - 1), cv2.LINE_AA)
    sc = co.view.get('start_col')
    if sc is not None and not S['done_at']:              # 四則演算: where to start, on the real abacus too
        o = 0.10 * pitch if sc == hl else 0.0
        box = [[xs[sc] - 0.5 * pitch - o, top - o], [xs[sc] + 0.5 * pitch + o, top - o],
               [xs[sc] + 0.5 * pitch + o, bot + o], [xs[sc] - 0.5 * pitch - o, bot + o]]
        _dashed(canvas, _to_img(Hm, box, n, w, h), (*START_COL, 255), max(2, thick), max(6, int(round(9.0 / scale))))
    if st['kind'] == 'clear' and not S['done_at']:
        phase = clear_phase(S['cur'], n)
        left, right = xs[0] - 0.5 * pitch, xs[-1] + 0.5 * pitch
        if phase == 'tilt':
            for c in range(n):
                for s in range(2, 2 + cur_d[c] % 5):
                    y0, y1 = slots[s]
                    poly = _to_img(Hm, [[xs[c] - 0.43 * pitch, y0], [xs[c] + 0.43 * pitch, y0],
                                        [xs[c] + 0.43 * pitch, y1], [xs[c] - 0.43 * pitch, y1]], n, w, h)
                    cv2.fillPoly(canvas, [poly], (*OUT_COL, 120), cv2.LINE_AA)
                    cv2.polylines(canvas, [poly], True, (*OUT_COL, 255), thick, cv2.LINE_AA)
            p, q = _to_img(Hm, [[left - 0.45 * pitch, top], [left - 0.45 * pitch, bot]], n, w, h)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*EDGE, 230), thick + 5, cv2.LINE_AA, tipLength=0.15)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*OUT_COL, 255), thick + 2, cv2.LINE_AA, tipLength=0.15)
            if nums:
                _abadge(canvas, _to_img(Hm, [[left - 0.45 * pitch, top - 0.55 * pitch]], n, w, h)[0], '1', flip, r, OUT_COL)
        elif phase == 'slide':
            ym = (slots[1][0] + slots[1][1]) / 2
            for c in range(n):
                if cur_d[c] >= 5:
                    y0, y1 = slots[1]
                    poly = _to_img(Hm, [[xs[c] - 0.43 * pitch, y0], [xs[c] + 0.43 * pitch, y0],
                                        [xs[c] + 0.43 * pitch, y1], [xs[c] - 0.43 * pitch, y1]], n, w, h)
                    cv2.fillPoly(canvas, [poly], (*OUT_COL, 120), cv2.LINE_AA)
                    cv2.polylines(canvas, [poly], True, (*OUT_COL, 255), thick, cv2.LINE_AA)
            p, q = _to_img(Hm, [[left, ym], [right, ym]], n, w, h)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*EDGE, 230), thick + 5, cv2.LINE_AA, tipLength=0.06)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*OUT_COL, 255), thick + 2, cv2.LINE_AA, tipLength=0.06)
            if F is not None:
                F.paste(canvas, 'index_down', p[0], p[1], fsize, flip)
            if nums:
                _abadge(canvas, _to_img(Hm, [[left - (0.95 if F is not None else 0.45) * pitch, ym]], n, w, h)[0], '2',
                        flip, r, OUT_COL)
        grp = []
    draw = grp[:1] if focus else grp
    stacked = {}
    for num, ms in draw:
        for (c, part, d, cnt) in ms:
            col = IN_COL if d == 'in' else OUT_COL
            now, to = move_slots(cur_d[c], part, d, cnt)
            x0, x1 = xs[c] - 0.43 * pitch, xs[c] + 0.43 * pitch
            for s in now:
                y0, y1 = slots[s]
                pad = 0.06 * (y1 - y0)
                poly = _to_img(Hm, [[x0, y0 + pad], [x1, y0 + pad], [x1, y1 - pad], [x0, y1 - pad]], n, w, h)
                cv2.fillPoly(canvas, [poly], (*col, 120), cv2.LINE_AA)
                cv2.polylines(canvas, [poly], True, (*col, 255), thick, cv2.LINE_AA)
            yc_now = (slots[now[0]][0] + slots[now[-1]][1]) / 2
            yc_to = (slots[to[0]][0] + slots[to[-1]][1]) / 2
            span = max(abs(yc_to - yc_now), 0.9 * (slots[now[0]][1] - slots[now[0]][0]))
            sgn = 1 if yc_to > yc_now else -1
            xa = xs[c] + (0.62 * pitch if focus else 0.0)
            p, q = _to_img(Hm, [[xa, yc_now - 0.35 * sgn * span], [xa, yc_now + 0.85 * sgn * span]], n, w, h)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*EDGE, 230), thick + 4, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*col, 255), thick + 1, cv2.LINE_AA, tipLength=0.35)
            marks.append((part, d, p))
        if not nums:
            continue
        c0 = ms[0][0]
        ds = {m[2] for m in ms}
        fill = (IN_COL if ds == {'in'} else OUT_COL if ds == {'out'} else STEP_COL) if focus else EDGE
        k = stacked.get(c0, 0)
        stacked[c0] = k + 1
        corner = _to_img(Hm, [[xs[c0], top - (0.55 + 0.6 * k) * pitch]], n, w, h)[0]
        _abadge(canvas, corner, str(num), flip, r, fill)
    if F is not None:
        for part, d, p in marks:
            F.mark(canvas, part, d, p[0], p[1], fsize, flip, co._nailguide())
    if S['done_at']:
        quad = np.round(np.asarray(pose['quad']) * np.array([w, h])).astype(np.int32)
        cv2.polylines(canvas, [quad], True, (*IN_COL, 255), max(4, thick * 2), cv2.LINE_AA)
    return canvas


# ---- the camera panel (cam -> cam_ar -> cam_crop -> cam_flip -> cam_fit) ---------------------------
def camera_panel(frame, ar, co):
    """frame BGR uint8, ar RGBA uint8 (premultiplied as TouchDesigner treated it) -> float RGBA 580 x 316.
    TouchDesigner put the AR layer over the whole picture, then cropped and fitted; here the crop and the
    resize come first and the layers are put together at the panel's size (the same picture, ~10x faster)."""
    h, w = frame.shape[:2]
    x0, x1, y0, y1 = co.crop or (0.0, 1.0, 0.0, 1.0)
    xa, xb = int(round(x0 * w)), max(int(round(x0 * w)) + 2, int(round(x1 * w)))
    ya, yb = int(round(y0 * h)), max(int(round(y0 * h)) + 2, int(round(y1 * h)))
    fr, arc = frame[ya:yb, xa:xb], ar[ya:yb, xa:xb]
    if co.c['Learnerview']:
        fr, arc = fr[::-1, ::-1], arc[::-1, ::-1]
    pw, ph = CAM_PANEL
    s = min(pw / fr.shape[1], ph / fr.shape[0])                    # Fit TOP: best fit, centred
    nw, nh = max(1, int(round(fr.shape[1] * s))), max(1, int(round(fr.shape[0] * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    fr = cv2.resize(np.ascontiguousarray(fr), (nw, nh), interpolation=interp)
    arc = cv2.resize(np.ascontiguousarray(arc), (nw, nh), interpolation=interp).astype(np.float32)
    img = fr[:, :, ::-1].astype(np.float32)
    img *= 1.0 - arc[:, :, 3:4] * (1.0 / 255.0)
    img += arc[:, :, :3]
    return img, (pw - nw) // 2, (ph - nh) // 2                    # opaque RGB, and where it sits in the panel


# ---- the stamp (stamp_callbacks) and the nail / pad card (sweep_callbacks) ---------------------------
_stamp = {}


def _stamp_picture():
    if 'img' not in _stamp:
        img = None
        try:
            img = cv2.imdecode(np.fromfile(STAMP_PATH, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception:
            img = None
        if img is not None:
            if img.ndim == 2 or img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA if img.ndim == 2 else cv2.COLOR_BGR2BGRA)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32)
            img[:, :, :3] *= img[:, :, 3:4] / 255.0
        _stamp['img'] = img
    return _stamp['img']


def stamp_scale_at(t):
    if t < 0.14:
        u = t / 0.14
        return 2.0 - 1.08 * u * u
    if t < 0.30:
        u = (t - 0.14) / 0.16
        return 0.92 + 0.08 * np.sin(u * np.pi / 2)
    return 1.0


def draw_stamp(dst, co, size=420, center=(640, 345), dim=0.35):
    t0 = co.S.get('stamp_at') or 0.0
    img = _stamp_picture() if t0 else None
    if not (t0 and img is not None):
        return
    t = time.time() - t0
    fade = min(1.0, t / 0.12)
    dst *= 1.0 - dim * fade                                   # the screen behind it, darkened
    sz = max(8, int(size * stamp_scale_at(t)))
    pic = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
    M = cv2.getRotationMatrix2D((sz / 2.0, sz / 2.0), float(co.S.get('stamp_rot', -8.0)), 1.0)
    pic = cv2.warpAffine(pic, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)) * fade
    over(dst, pic, center[0] - sz // 2, center[1] - sz // 2)


def draw_sweep(dst, co, F, x, y, faint=0.28, gap=12):
    state = co.sweep_state(co.S, co.step(), co._n())
    if state is None:
        return
    pad, nail, both = state
    a, b = F.picture('sweep_pad'), F.picture('sweep_nail')
    if a is not None:
        over(dst, a * (1.0 if pad else faint), x, y)
    if b is not None:
        over(dst, b * (1.0 if nail else faint), x + ((a.shape[1] + gap) if a is not None else 296), y)
    if both:
        o = F.picture('sweep_order')
        if o is not None:
            over(dst, o, x, y + (a.shape[0] if a is not None else 150) + 10)


# ---- the whole screen ------------------------------------------------------------------------------
def render(frame, co, F, cam_error=''):
    """-> BGR uint8 1280 x 720."""
    S, v = co.S, co.view
    out = np.empty((H, W, 3), np.float32)
    out[:] = [c * 255.0 for c in BG]
    # lay1: the drawn abacus + its labels (opaque: copied, not blended)
    schema = draw_schema(co, F)
    sh, sw = schema.shape[:2]
    region = out[72:72 + sh, 20:20 + sw]
    region[:] = schema[:, :, :3]
    for x, y, s in v.get('labels', []):
        p = text.patch(s, 22, (255.0, 255.0, 255.0))
        over(region, p, int(x), int(y) - p.shape[0])
    # lay2: the camera with the AR layer
    if frame is not None:
        ar = draw_ar(co, F, frame.shape[1], frame.shape[0])
        img, ox, oy = camera_panel(frame, ar, co)
        out[72 + oy:72 + oy + img.shape[0], 680 + ox:680 + ox + img.shape[1]] = img
    else:
        put_text(out, cam_error or 'カメラを待っています…', 690, 200, 20, SUB_RGB, (560, 120))
    # lay3: the list / colour legend; lay4 + lay_h: the problem line with the red digit
    put_text(out, v.get('moves', ''), 680, v.get('moves_y', 398), 19, HEAD_RGB, (580, 186), 2)
    head, red = v.get('head', ''), v.get('head_red')
    parts = v.get('head_parts')
    if parts:                                            # 四則演算: any digits red (coach._head_parts)
        x1 = 20
        for s, is_red in parts:
            put_text(out, s, x1, 10, HEAD_PT, RED_RGB if is_red else HEAD_RGB, (1240, 56))
            x1 += text.width(s, HEAD_PT)
    elif red and head.startswith(red[0]):
        before, digit = red
        put_text(out, before, 20, 10, HEAD_PT, HEAD_RGB, (1240, 56))
        x1 = 20 + text.width(before, HEAD_PT)
        put_text(out, digit, x1, 10, HEAD_PT, RED_RGB, (1240, 56))
        put_text(out, head[len(before) + len(digit):], x1 + text.width(digit, HEAD_PT), 10, HEAD_PT, HEAD_RGB, (1240, 56))
    else:
        put_text(out, head, 20, 10, HEAD_PT, HEAD_RGB, (1240, 56))
    # lay5 - lay8: title, how, note, the big "do this now" line
    put_text(out, v.get('title', ''), 20, 554, 38, TITLE_RGB, (1240, 58))
    put_text(out, v.get('how', ''), 20, 614, 25, START_RGB if v.get('how_blue') else HEAD_RGB, (1240, 48))
    put_text(out, v.get('sub', ''), 20, 668, 21, SUB_RGB, (1240, 40))
    put_text(out, v.get('now', ''), 680, v.get('now_y', 398), 26, v.get('now_rgb', HEAD_RGB), (580, 110), 6)
    # lay_f: the finger legend under the camera
    if S['running'] and co._fingermarks():
        img = F.picture('legend_guide') if co._nailguide() else None
        if img is None:
            img = F.picture('legend')
        if img is not None:
            over(out, img[:38, :580], 680, 392)
    # lay_s: the nail / pad card (off in 珠算システムv3)
    draw_sweep(out, co, F, 680, 478)
    # lay9: the 正解 stamp
    draw_stamp(out, co)
    return cv2.cvtColor(cv2.convertScaleAbs(out), cv2.COLOR_RGB2BGR)     # saturate to 0..255, RGB -> BGR
