"""
The coaching plan - the pure functions of the AR coach, copied unchanged from the TouchDesigner
version (珠算システムv3, /project1/abacus_coach DAT 'logic', the part above "TouchDesigner side").
How a problem is split into steps, which beads move, in which order, with which finger, and the
guard against false readings.  The parts that used TouchDesigner are in coach.py.
"""
import os
import csv
import json
import time
import random
import numpy as np

PLACES = ['一の位', '十の位', '百の位', '千の位', '万の位', '十万の位', '百万の位', '千万の位', '億の位', '十億の位']
PLACE1 = ['一', '十', '百', '千', '万', '十万', '百万', '千万', '億', '十億']
MARGIN_COLUMNS = 1.28           # ones-side ROI margin in columns: 0.32 for 4 digits (as set by hand), 0.18 for 7 (the paper)
FINGER = {('earth', 'in'): '親指', ('earth', 'out'): '人差し指', ('heaven', 'in'): '人差し指', ('heaven', 'out'): '人差し指'}
# which part of the finger and which way (soroban-no1.com 玉のおき方動かし方; higashitani88online.com 基礎計算:
# 一珠を足すときだけ親指, ほかは人差し指)
FINGER_HOW = {('earth', 'in'): '親指の腹で上げる', ('earth', 'out'): '人差し指の腹で下げる',
              ('heaven', 'in'): '人差し指の腹で下げる', ('heaven', 'out'): '人差し指の爪の方で上げる'}
CLEAR_HOW = '左手でそろばんを手前に傾けて珠を全部下ろし，平らに戻してから，人差し指を梁にそって左から右へすべらせて五珠を上げる'
DONE_S = 0.9                    # the ✓ stays this long before the next step
STEADY_CONF = 0.5               # readings at least this confident are used at once; others must repeat
STAMP_S = 2.2                   # the 正解 stamp stays this long before the next problem (2026-11-11)
# the guard against false detections (2026-11-17, par Guard)
GUARD_SETTLE = 0.25             # s without a hand / a hidden marker before a reading is a clean look
GUARD_CONF = 0.5                # under guard a coached column follows only readings at least this sure ...
GUARD_REPEAT = 2                # ... that say the same this many times in a row
GUARD_REPEAT_OTHER = 6          # clean look, unsure change in a column nobody works on: must stay this long (~1 s)
HAND_PAD = 0.35                 # a column is covered when the hand comes this near (in column widths)
HEADER = ['time', 'event', 'q', 'problem', 'step', 'kind', 'target', 'read', 'conf', 'step_s', 'note']


# ---- the plan: pure functions (tested outside TouchDesigner) -----------------------------------
def digits_of(value, n):
    return [int(c) for c in str(int(value)).zfill(n)[-n:]]


def beads(d):
    """(heaven bead down at the beam?, earth beads up at the beam)"""
    return d >= 5, d % 5


# ---- the guard against false detections: pure functions (tested outside TouchDesigner) ---------
def guard_risk(nmarkers, inside, aruco=True):
    """The question of the flowchart: is one AR marker hidden, or a hand inside the marker area?
    -> '' (no), 'hand' or 'marker'.  nmarkers: how many of the four markers are seen (None = unknown);
    inside: hand landmarks inside the detector's ROI."""
    if int(inside or 0) > 0:
        return 'hand'
    if aruco and nmarkers is not None and int(nmarkers) < 4:
        return 'marker'
    return ''


def coached_columns(S, st, n):
    """The columns this step works on (0 = leftmost): where the board at the start of the step, or the
    board as it is believed now, differs from the step's target - the columns that carry arrows.
    ご破算 works on all of them."""
    if st is None or st.get('kind') == 'clear':
        return set(range(n))
    t = digits_of(st['target'], n)
    start = S.get('from')
    if start is None and S.get('si', 0) > 0:
        start = S['steps'][S['si'] - 1]['target']
    cols = set()
    for v in (start, S.get('cur')):
        if v is not None:
            d = digits_of(v, n)
            cols |= {c for c in range(n) if d[c] != t[c]}
    return cols


def covered_columns(hands_px, xs, pitch, n, pad=HAND_PAD):
    """The columns a hand is over.  hands_px: per hand its landmarks in board pixels (120 px per column
    x 480, as the reader sees the board); xs, pitch: the column centres and their distance.
    The hand is the hull of its landmarks plus the forearm behind the wrist, which has no landmarks
    (MediaPipe: 0 = wrist, 5 / 9 / 17 = knuckles).  A column counts when that shape comes within pad
    column widths of it."""
    import cv2
    s = 0.25                                             # a quarter-size mask is plenty
    w, h = int(round(120 * n * s)), int(round(480 * s))
    mask = np.zeros((h, w), np.uint8)
    for pts in hands_px:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(p) < 3:
            continue
        shapes = [p]
        if len(p) >= 18:
            back = p[0] - p[9]                           # from the middle knuckle to the wrist: where the arm goes
            length = float(np.hypot(back[0], back[1]))
            if length > 1e-6:
                u = back / length
                side = np.array([-u[1], u[0]]) * 0.6 * float(np.hypot(*(p[5] - p[17])))
                far = p[0] + u * 3.0 * length
                shapes.append(np.array([p[0] - side, p[0] + side, far + side, far - side]))
        for q in shapes:
            q = np.clip(q * s, -8.0 * w, 8.0 * w)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(q).astype(np.int32)), 255)
    cols = set()
    for c in range(n):
        x0 = max(0, int(np.floor((xs[c] - (0.5 + pad) * pitch) * s)))
        x1 = min(w, int(np.ceil((xs[c] + (0.5 + pad) * pitch) * s)))
        if x1 > x0 and mask[:, x0:x1].any():
            cols.add(c)
    return cols


def guard_update(S, rd, st, n, risky, covered=()):
    """Take one reading under the guard.  S: the coach state (cur, cand, cand_n, pend, calm_since, from
    are read and written); rd: the reading (value, conf / conf_raw per column, time); st: the step;
    risky: the flowchart's question said yes for this reading; covered: columns under a hand.
    -> (whole, changed, held)
       whole   the reading was a clean look and is believed as a whole: judge it (flowchart: no)
       changed S['cur'] changed
       held    columns nobody works on that read differently and were kept as they were (flowchart: yes)"""
    value = str(rd['value'])
    if not value.isdigit():
        return False, False, []
    v = int(value)
    digs = digits_of(v, n)
    confs = [float(x) for x in (rd.get('conf_raw') or rd.get('conf') or [])]
    if len(confs) != n:
        confs = [min(confs) if confs else 0.0] * n
    S['cand_n'] = S.get('cand_n', 0) + 1 if S.get('cand') == v else 1
    S['cand'] = v
    cur_d = digits_of(S['cur'], n) if S.get('cur') is not None else None
    coached = coached_columns(S, st, n)
    calm = S.get('calm_since')
    clean = (not risky) and calm is not None and rd.get('time', 0.0) - calm >= GUARD_SETTLE
    if clean:
        sure = min(confs) >= STEADY_CONF
        need = 1 if sure else GUARD_REPEAT
        if (not sure and cur_d is not None
                and any(digs[c] != cur_d[c] and c not in coached and confs[c] < GUARD_CONF for c in range(n))):
            need = GUARD_REPEAT_OTHER                    # nobody works there and the reader is unsure: let it stay first
        if S['cand_n'] >= need:
            changed = S.get('cur') != v
            S['cur'], S['conf'] = v, float(min(confs))
            S['pend'] = {}
            if S.get('from') is None:
                S['from'] = v
            return True, changed, []
    if cur_d is None:
        return False, False, []                          # nothing to hold on to yet: wait for a clean look
    pend = S.setdefault('pend', {})
    new = list(cur_d)
    for c in range(n):
        if digs[c] == cur_d[c] or c not in coached or c in covered or confs[c] < GUARD_CONF:
            pend.pop(c, None)
            continue
        k = pend[c][1] + 1 if (c in pend and pend[c][0] == digs[c]) else 1
        pend[c] = (digs[c], k)
        if k >= GUARD_REPEAT:
            new[c] = digs[c]
            pend.pop(c)
    held = [c for c in range(n) if digs[c] != cur_d[c] and c not in coached]
    if new != cur_d:
        S['cur'] = int(''.join(str(d) for d in new))
        S['conf'] = float(min(confs[c] for c in coached)) if coached else float(min(confs))
        return False, True, held
    return False, False, held


def moves(cur, tgt, n):
    """Bead moves from board value cur to tgt: [(col, part, 'in'|'out', count)], col 0 = leftmost.
    'in' = toward the beam (入れる), 'out' = away from the beam (払う)."""
    out = []
    for c, (a, b) in enumerate(zip(digits_of(cur, n), digits_of(tgt, n))):
        (h0, k0), (h1, k1) = beads(a), beads(b)
        if h0 != h1:
            out.append((c, 'heaven', 'in' if h1 else 'out', 1))
        if k1 != k0:
            out.append((c, 'earth', 'in' if k1 > k0 else 'out', abs(k1 - k0)))
    return out


def order_moves(mv, step):
    """Number the moves the way they are taught: in a column 'in' before 'out' (五珠を入れて一珠を払う);
    adding: this column, then the carry to the left; subtracting: the borrow on the left first."""
    n_col = step.get('col')
    kind = step['kind']

    def key(m):
        c, part, d, _ = m
        # in a column: 'in' before 'out' (5を足して友達を引く / 友達を足して5を引く); when both go out
        # (6-9 を払う) the earth beads first, then the heaven bead (soroban-no1.com, higashitani88online.com)
        inner = (d != 'in', (part != 'heaven') if d == 'in' else (part == 'heaven'))
        if kind == 'add' and n_col is not None:
            return (0 if c == n_col else 1 + (n_col - c),) + inner
        if kind == 'sub' and n_col is not None:
            return (0 if c != n_col else 1, c) + inner
        return (c,) + inner
    return sorted(mv, key=key)


def pinched(a, b):
    """Two moves done at once: only 6-9 を置く, the heaven bead in with the index finger and the earth
    beads in with the thumb at the same time (soroban-no1.com: 人差し指で五珠を、親指の腹で一珠を、同時に).
    Everything else is taught one move after the other (2026-11-15; before, 一珠を入れて五珠を払う was
    also a pinch, which beginners could not do): 6-9 を払う = 一珠, then 五珠; 5の補数の引き算 =
    友達を足して, then 5を引く."""
    return a[0] == b[0] and a[1] != b[1] and a[2] == 'in' and b[2] == 'in'


def numbered(mv):
    """[(number, move)] for ordered moves; a pinched pair shares one number."""
    out, num, prev = [], 0, None
    for m in mv:
        if not (prev is not None and pinched(prev, m) and out[-1][0] == num and
                sum(1 for k, _ in out if k == num) == 1):
            num += 1
        out.append((num, m))
        prev = m
    return out


def groups(cur, tgt_step, n):
    """[(number, [moves])] from board value cur to the step's target, in the taught order;
    a pinched pair is one group."""
    out = []
    for num, m in numbered(order_moves(moves(cur, tgt_step['target'], n), tgt_step)):
        if out and out[-1][0] == num:
            out[-1][1].append(m)
        else:
            out.append((num, [m]))
    return out


def renumber(rem, ref):
    """Give the groups still to do (rem) the numbers they had at the start of the step (ref), so the
    numbers do not shift as moves are done.  A move that was not in the plan (a correction) gets
    a number after the last one."""
    keys = {}
    for num, ms in ref:
        for m in ms:
            keys[(m[0], m[1], m[2])] = num
    last = max(keys.values()) if keys else 0
    out = []
    for _, ms in rem:
        nums = [keys[(m[0], m[1], m[2])] for m in ms if (m[0], m[1], m[2]) in keys]
        if nums:
            num = min(nums)
        else:
            last += 1
            num = last
        out.append((num, ms))
    return out


def group_text(ms, n):
    """(place, what to do, finger) for one group of moves."""
    c = ms[0][0]
    if len(ms) == 2:                                   # the pinch: 6-9 を置く
        e = next(m for m in ms if m[1] == 'earth')
        return PLACES[n - 1 - c], '五珠と一珠%dつを入れる' % e[3], '人差し指と親指で同時につまむ'
    c, part, d, cnt = ms[0]
    if part == 'heaven':
        what = '五珠を入れる' if d == 'in' else '五珠を払う'
    else:
        what = '一珠を%dつ%s' % (cnt, '入れる' if d == 'in' else '払う')
    return PLACES[n - 1 - c], what, FINGER_HOW[(part, d)]


CIRCLED = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳'


def circled(k):
    return CIRCLED[k - 1] if 1 <= k <= len(CIRCLED) else '(%d)' % k


def _sub_small(x, z):
    """How to take z (1..9) off a column that shows x (x >= z)."""
    if z < 5:
        return '一珠を%dつ払う' % z if x % 5 >= z else '一珠を%dつ入れてから，五珠を払う（5の補数）' % (5 - z)
    return '五珠を払う' if z == 5 else '一珠を%dつ払ってから，五珠を払う' % (z - 5)


def _add_small(x, z):
    """How to put z (1..9) on a column that shows x (x + z <= 9)."""
    if z < 5:
        return '一珠を%dつ入れる' % z if x % 5 + z <= 4 else '五珠を入れて，一珠を%dつ払う（5の補数）' % (5 - z)
    return '五珠を入れる' if z == 5 else '五珠と一珠%dつを入れる' % (z - 5)


def technique(cur, y, place, op_, n):
    """(name, how) for adding / subtracting y at a place of the board value cur."""
    ds = digits_of(cur, n)
    col = n - 1 - place
    x = ds[col]
    left = ds[col - 1] if col > 0 else None
    if op_ == 'add':
        if x + y <= 9:
            if y < 5 and x % 5 + y > 4:
                return '5の補数（%dの補数は%d）' % (y, 5 - y), '五珠を入れて，一珠を%dつ払う' % (5 - y)
            return '直接', _add_small(x, y)
        z = 10 - y
        how = '%s（%dを払う）→ 左の位に1を入れる' % (_sub_small(x, z), z)
        if left == 9:
            how += '（左の位も9なので，さらに左へ繰り上がる）'
        elif left == 4:
            how += '（左の位は五珠を入れて一珠を4つ払う）'
        return '10の補数（%dの補数は%d）' % (y, z), how
    if x >= y:
        if y < 5 and x % 5 < y:
            return '5の補数（%dの補数は%d）' % (y, 5 - y), '一珠を%dつ入れてから，五珠を払う' % (5 - y)
        return '直接', _sub_small(x, y)
    z = 10 - y
    pre = '左の位から1を払う'
    if left == 0:
        pre += '（左の位も0なので，さらに左から借りる）'
    elif left == 5:
        pre += '（左の位は一珠を4つ入れて五珠を払う）'
    return '10の補数（%dの補数は%d）' % (y, z), '%s → この位に%dを入れる：%s' % (pre, z, _add_small(x, z))


def plan(p, n):
    """The steps of one problem p = {'a', 'b', 'op', 'ans'}."""
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW},
             {'kind': 'set', 'target': p['a'], 'title': '%d を置く' % p['a'], 'tech': '',
              'how': '上の位から順に置く'}]
    cur = p['a']
    bd = digits_of(p['b'], n)
    for col, y in enumerate(bd):
        if y == 0:
            continue
        place = n - 1 - col
        tgt = cur + y * 10 ** place if p['op'] == 'add' else cur - y * 10 ** place
        name, how = technique(cur, y, place, p['op'], n)
        steps.append({'kind': p['op'], 'col': col, 'place': place, 'digit': y, 'target': tgt,
                      'title': ('%sに %d を足す' if p['op'] == 'add' else '%sから %d を引く') % (PLACES[place], y),
                      'tech': name, 'how': how})
        cur = tgt
    return steps


def problems(count, seed, mode, digits=3):
    """count problems with operands of `digits` digits (3 = the 4-column version)."""
    rng = random.Random(seed)
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    out = []
    for _ in range(count):
        kind = mode if mode in ('add', 'sub') else rng.choice(['add', 'sub'])
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if kind == 'sub' and a < b:
            a, b = b, a
        out.append({'a': a, 'b': b, 'op': kind, 'ans': a + b if kind == 'add' else a - b})
    return out


def bead_boxes(d, n_col_rows):
    """Slot index ranges of the beads in a column showing d: heaven slot, earth slots (s2..s6)."""
    h, k = beads(d)
    heaven = 1 if h else 0
    earth = list(range(2, 2 + k)) + list(range(3 + k, 7))
    return heaven, earth


def move_slots(d0, part, direction, count):
    """(slots the moving beads are in now, slots they go to) for one move in a column showing d0."""
    h, k = beads(d0)
    if part == 'heaven':
        return ([1], [0]) if h else ([0], [1])
    if direction == 'in':                       # the beads just below the gap go up by one slot
        now = list(range(3 + k, 3 + k + count))
        return now, [s - 1 for s in now]
    now = list(range(2 + k - count, 2 + k))     # the beads just above the gap go down by one slot
    return now, [s + 1 for s in now]

