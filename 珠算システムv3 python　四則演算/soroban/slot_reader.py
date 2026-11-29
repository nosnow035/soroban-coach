"""
CNN board reader (the AbaCaaS approach; 珠算システムv3 DAT abacus_detect/slot_reader, unchanged but abspath) - replaces the rule-based value.

Each column is cut into 7 slots (2 heaven + 5 earth).  The slot CNN (models/slot_cnn.onnx,
trained with tools/train_slot_cnn.py) gives P(rod) for every slot, and the digit follows
from where the gap is: one gap per deck, the slot with the highest P(rod) wins.
Geometry: columns from bead_reader's comb fit (it still finds the bead columns in a dark
room), deck rows fixed (models/board_geometry.json; the markers keep them within a few px).
bead_reader's own value is kept as a cross-check: when the two disagree the confidence
is capped at DISAGREE_CONF, so the dataset tool and the HUD treat the value as uncertain
(conf_raw keeps the uncapped values; the practice mode with Decide = argmax ignores the cap).
Same maths as tools/slot_reader.py + tools/ds_crops.py (offline evaluation).

Any number of digits (2026-10-28): the markers may enclose 4, 7 or any n columns.
  geometry_for(n): models/board_geometry_<n>.json when it exists (made by calibrate(), for the
  markers as they are stuck now), else board_geometry.json when it is for n digits, else the
  4-digit layout scaled to n columns (same inset of the outer columns from the markers).
  calibrate(): with a board showing known digits (e.g. all 0), search the deck rows and the
  columns that make the CNN most sure of the known slots.
"""
import os
import json
import numpy as np
import cv2

H, W = 32, 64                 # network input
DISAGREE_CONF = 0.2
PLATEAU = 0.005               # calibration: scores this close to the best count as equally good
_cache = {}


def abspath(p):
    """File settings are relative to the folder of the Python version (TouchDesigner: the .toe folder)."""
    if not p:
        return ''
    from . import ROOT
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def load(model_path, geom_path):
    """The ONNX net and the fixed geometry, cached; reloaded when either file changes."""
    key = (model_path, geom_path)
    stamp = tuple(os.path.getmtime(p) for p in key)
    c = _cache.get('model')
    if c and c['key'] == key and c['stamp'] == stamp:
        return c['net'], c['geom']
    net = cv2.dnn.readNetFromONNX(np.fromfile(model_path, np.uint8))    # bytes: the path is not ASCII
    with open(geom_path, encoding='utf-8') as f:
        geom = json.load(f)
    _cache['model'] = {'key': key, 'stamp': stamp, 'net': net, 'geom': geom}
    return net, geom


def per_digit_path(geom_path, n):
    return os.path.join(os.path.dirname(geom_path), 'board_geometry_%d.json' % n)


def scaled_layout(fixed, n):
    """The fixed layout carried over to n columns: the outer columns keep the same inset from the
    board edges (in pitches), the pitch fills the rest (board = 120 px per digit)."""
    xs = [float(v) for v in fixed['xs']]
    m = len(xs)
    pitch = float(fixed['pitch'])
    w_fixed = 120.0 * m
    inset = ((xs[0]) + (w_fixed - xs[-1])) / 2.0 / pitch            # ~0.40 pitch for the 4-digit markers
    w = 120.0 * n
    p = w / (n - 1 + 2.0 * inset) if n > 1 else w * 0.8
    return {'xs': [w / 2.0 + (i - (n - 1) / 2.0) * p for i in range(n)], 'pitch': p,
            'rows': [float(v) for v in fixed['rows']], 'source': 'scaled from %d digits' % m}


def geometry_for(n, fixed, geom_path):
    """The layout used for n digits (see the module docstring)."""
    path = per_digit_path(geom_path, n)
    if os.path.exists(path):
        stamp = os.path.getmtime(path)
        c = _cache.get(('geom', n))
        if not (c and c['stamp'] == stamp and c['path'] == path):
            with open(path, encoding='utf-8') as f:
                c = {'stamp': stamp, 'path': path, 'geom': json.load(f)}
            _cache[('geom', n)] = c
        return c['geom']
    if len(fixed['xs']) == n:
        return fixed
    return scaled_layout(fixed, n)


def prep(img):
    """Same as train_slot_cnn.prep: resize, standardise the whole crop, CHW."""
    x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1.0)
    return x.transpose(2, 0, 1)


def columns(xs, pitch):
    w = int(round(pitch))
    return [(int(round(x - pitch / 2.0)), int(round(x - pitch / 2.0)) + w) for x in xs]


def cut(img, x0, x1, y0, y1):
    """img[y0:y1, x0:x1], zero-padded where the window leaves the image."""
    h, w = img.shape[:2]
    out = np.zeros((max(0, y1 - y0), max(0, x1 - x0), 3), img.dtype)
    sx0, sx1, sy0, sy1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def slot_rows(rows):
    """(y0, y1) of s0..s6: s0 s1 heaven deck top -> beam, s2..s6 earth deck beam -> bottom."""
    top, bt, bb, bot = [float(v) for v in rows]
    hv = np.linspace(top, bt, 3)
    ea = np.linspace(bb, bot, 6)
    return [(int(round(hv[j])), int(round(hv[j + 1]))) for j in range(2)] + \
           [(int(round(ea[j])), int(round(ea[j + 1]))) for j in range(5)]


def hybrid_geometry(rule, fixed, tol=0.15):
    """Columns from the rule-based comb fit when it agrees with the layout, else the layout's.
    A calibrated layout always keeps its own columns: the markers are stuck on the abacus frame, so
    the columns cannot move against them, and the comb fit can be off by a few px per column
    (on 7 columns its pitch came out 4% too wide, 17 px off at the ones column)."""
    if fixed.get('calibrated'):
        return {'xs': [float(v) for v in fixed['xs']], 'pitch': float(fixed['pitch']),
                'rows': [float(v) for v in fixed['rows']], 'columns_from': 'calibrated'}
    n = len(fixed['xs'])
    ok = (rule is not None and rule.get('xs') is not None and len(rule['xs']) == n
          and abs(rule['pitch'] - fixed['pitch']) <= tol * fixed['pitch'])
    return {'xs': [float(v) for v in rule['xs']] if ok else [float(v) for v in fixed['xs']],
            'pitch': float(rule['pitch']) if ok else float(fixed['pitch']),
            'rows': [float(v) for v in fixed['rows']], 'columns_from': 'rule' if ok else 'fixed'}


def rod_prob(net, board, geom):
    srows = slot_rows(geom['rows'])
    crops = [cut(board, x0, x1, y0, y1) for (x0, x1) in columns(geom['xs'], geom['pitch']) for (y0, y1) in srows]
    net.setInput(np.stack([prep(c) for c in crops]))
    z = net.forward()
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True))[:, 1].reshape(len(geom['xs']), 7)


def read(board, n, rule, model_path, geom_path):
    """board: rectified BGR (120*n x 480); rule: bead_reader.read() of the same board.
    -> the keys of bead_reader.read() plus reader, rule_value, agree, p_rod."""
    net, fixed = load(model_path, geom_path)
    geom = hybrid_geometry(rule, geometry_for(n, fixed, geom_path))
    p = rod_prob(net, board, geom)
    digits, conf = [], []
    for c in range(n):
        hv, ea = p[c, :2], p[c, 2:]
        digits.append(5 * (1 if int(np.argmax(hv)) == 0 else 0) + int(np.argmax(ea)))   # gap at the top = 5 down
        hs, es = np.sort(hv)[::-1], np.sort(ea)[::-1]
        conf.append(round(float(min(hs[0] - hs[1], es[0] - es[1])), 2))
    value = ''.join(str(d) for d in digits)
    rule_value = rule.get('value') if rule else None
    agree = rule_value == value
    conf_raw = list(conf)
    if not agree:
        conf = [min(c, DISAGREE_CONF) for c in conf]
    return {'digits': digits, 'value': value, 'conf': conf, 'xs': geom['xs'], 'pitch': geom['pitch'],
            'rows': tuple(geom['rows']), 'reader': 'cnn', 'rule_value': rule_value, 'agree': agree,
            'columns_from': geom['columns_from'], 'p_rod': p, 'conf_raw': conf_raw}


# ---- calibration: fit the layout to the markers as they are stuck now -------------------------
def slot_targets(digits):
    """1 where the slot shows the rod (the gap) for these digits, 0 where a bead is."""
    t = np.zeros((len(digits), 7))
    for c, d in enumerate(digits):
        t[c, 0 if d >= 5 else 1] = 1.0
        t[c, 2 + d % 5] = 1.0
    return t


def fit_score(net, board, geom, target):
    """Mean log-probability of the known slot states (higher = the layout sits on the beads)."""
    p = np.clip(rod_prob(net, board, geom), 1e-6, 1 - 1e-6)
    return float(np.mean(target * np.log(p) + (1 - target) * np.log(1 - p)))


def _rows_moved(rows, dy, s):
    top, bt, bb, bot = rows
    c = (bt + bb) / 2.0
    return [c + (v - c) * s + dy for v in (top, bt, bb, bot)]


def _cols_moved(xs, pitch, dx, s, width):
    mid = width / 2.0
    return [mid + (x - mid) * s + dx for x in xs], pitch * s


def calibrate(net, board, start, digits):
    """Search deck rows (shift, scale about the beam) and columns (shift, pitch) so the CNN is most
    sure of the known digits.  -> (geometry, score before, score after)."""
    n = len(digits)
    target = slot_targets(digits)
    width = board.shape[1]
    g = {'xs': [float(v) for v in start['xs']], 'pitch': float(start['pitch']), 'rows': [float(v) for v in start['rows']]}
    before = fit_score(net, board, g, target)
    best = before

    def search(dys, ss, make, centre):
        """Grid search.  For the rows the CNN is often equally sure over a range of positions, so take
        the middle of the near-best ones (centre=True); for the columns the first best is closer
        (the network was trained to ignore small sideways shifts, so that range is wide)."""
        nonlocal g, best
        tried = [(fit_score(net, board, make(d, s), target), d, s) for d in dys for s in ss]
        top = max(t[0] for t in tried)
        if centre:
            near = [(d, s) for sc, d, s in tried if sc >= top - PLATEAU]
            mid = make(float(np.mean([d for d, _ in near])), float(np.mean([s for _, s in near])))
            sc_mid = fit_score(net, board, mid, target)
            if sc_mid >= top - PLATEAU and sc_mid >= best - PLATEAU:
                best, g = max(best, sc_mid), mid
                return
        if top > best:
            sc, d, s = max(tried, key=lambda t: t[0])
            best, g = sc, make(d, s)

    def try_rows(dys, ss):
        base = list(g['rows'])
        search(dys, ss, lambda d, s: dict(g, rows=_rows_moved(base, d, s)), True)

    def try_cols(dxs, ss):
        bx, bp = list(g['xs']), g['pitch']

        def make(d, s):
            xs, p = _cols_moved(bx, bp, d, s, width)
            return dict(g, xs=xs, pitch=p)
        search(dxs, ss, make, False)

    try_rows(range(-24, 25, 4), (0.92, 0.96, 1.0, 1.04, 1.08))
    try_cols(range(-16, 17, 4), (0.94, 0.97, 1.0, 1.03, 1.06))
    try_rows(range(-4, 5, 2), (0.98, 1.0, 1.02))
    try_cols(range(-3, 4, 1), (0.99, 1.0, 1.01))
    out = {'xs': [round(v, 1) for v in g['xs']], 'pitch': round(g['pitch'], 2), 'rows': [round(v, 1) for v in g['rows']],
           'calibrated': True, 'digits_shown': ''.join(str(d) for d in digits), 'n': n,
           'score_before': round(before, 4), 'score_after': round(best, 4)}
    return out, before, best


def save_geometry(geom_path, geom):
    path = per_digit_path(geom_path, geom['n'])
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(geom, f, ensure_ascii=False, indent=1)
    return path
