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
    if p['op'] == 'mul':
        return plan_mul_kata(p, n) if p.get('method') == 'kataotoshi' else plan_mul(p, n)
    if p['op'] == 'div':
        return plan_div(p, n)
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


def problems(count, seed, mode, digits=3, mul=(2, 1), div=(2, 1), remainder=False, mulmethod=None, mulorder=None):
    """count problems with operands of `digits` digits (3 = the 4-column version).
    mode add / sub / mix as before (the same problems for the same seed); mul, div and all (the four
    operations mixed) are the 四則演算 extension: mul = (かけられる数, かける数) digits, div = (わられる数,
    わる数) digits, remainder = わり算 may leave a remainder, mulmethod = how a かけ算 is done
    (MUL_METHOD = 両落とし; 'kataotoshi' = 片落とし)."""
    if mode in ('mul', 'div', 'all'):
        return _problems4(count, seed, mode, digits, mul, div, remainder, mulmethod or MUL_METHOD,
                          mulorder or MUL_ORDER)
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


# ---- 四則演算 (2026-11-24): かけ算とわり算 --------------------------------------------------------------
# かけ算 = 両落とし (the user, 2026-11-24: 「いったん現代のもので両落としのみの指導を」): nothing is put on
#   the board but the 九九 answers; every 九九 answer is 2 digits ('04' for 4), its ones digit in the
#   column of the place value of the two digits (20 x 80 -> 16 in the 千 and 百 columns).  The answer ends
#   in the last column.  Two orders are taught (both from the head digits):
#   B 'kakeru' (used, the user's choice 2026-11-24 「Bに変えてください」): for each digit of the かける数, the
#     かけられる数's digits one after the other - 27 x 82: 2x8, 7x8, 2x2, 7x2; each next 九九 one column
#     right, the next かける数 digit starts one column right of where the one before started.  As coeteco.jp
#     (36 x 24: 3x2, 6x2, 3x4, 6x4).
#   A 'kakerareru' (config Mulorder): for each digit of the かけられる数, the かける数's digits - 27 x 82: 2x8,
#     2x2, 7x8, 7x2.  As よみかきそろばんくらぶ (12 x 34: 1x3, 1x4, 2x3, 2x4), まなぶてらす (782 x 58: 7x5, 7x8,
#     8x5 ...; the first answer from the 5th column = 3 + 2 digits) and たかなし珠算教室 (245 x 789: 2x7,
#     2x8, 2x9, 4x7 ...).
# The 片落とし of 文部科学省「参考資料２ 珠算編」 (plan_mul_kata) is kept for config Mulmethod = kataotoshi.
# わり算 and the 片落とし: the order and the places are those of 文部科学省「参考資料２ 珠算編」(2024;
# かけ算 pp. 35-43, わり算 pp. 53-65):
#   片落とし put the かけられる数 on the board; from its ones digit to the left: remember the digit and 払う it,
#           then put each 九九 answer in.  The tens of the 九九 answer goes in the column just right of the
#           digit that was taken away; with a 2-digit かける数 the 2nd 九九 goes one column further right.
#           The answer's ones = the かけられる数's ones + (digits of the かける数 + 1) columns to the right.
#   わり算  put the わられる数 on the board; from the left: たてる (put) a digit of the answer, then take
#           たてた数 x わる数 (九九) away.  The digit goes 2 columns left of the head of what is left when it
#           can be divided (割れる: the head is at least the わる数's head) and just left of it otherwise.
#           The tens of the 九九 answer comes off the column just right of the digit put; with a 2-digit
#           わる数 the 2nd 九九 one column further right.  The answer's ones = the わられる数's ones -
#           (digits of the わる数 + 1) columns.
# Here a かけ算's answer ends in the last (rightmost) column and the わられる数 is put at the right end, so
# the board reads the answer (かけ算) or the quotient x 10^(digits of the わる数 + 1) + the remainder (わり算).
# Every step changes one column (and its carries), so the add / subtract machinery above (technique,
# moves, order_moves, the guard) works for them unchanged.
OP_SIGN = {'add': '+', 'sub': '−', 'mul': '×', 'div': '÷'}
OP_NAME = {'add': '足し算', 'sub': '引き算', 'mix': '足し算・引き算', 'mul': 'かけ算', 'div': 'わり算',
           'all': '四則まぜる'}
OPERATIONS = ['add', 'sub', 'mix', 'mul', 'div', 'all']          # the order of the key [o]
MUL_METHOD = 'ryoootoshi'                                          # 両落とし; 'kataotoshi' = 片落とし (MEXT)
MUL_METHOD_NAME = {'ryoootoshi': '両落とし', 'kataotoshi': '片落とし'}
MUL_ORDER = 'kakeru'                                               # 両落とし: B (see above); 'kakerareru' = A
MUL_ORDER_NAME = {'kakeru': 'かける数の数字ごと', 'kakerareru': 'かけられる数の数字ごと'}


def _rel(k, side):
    """'すぐ右', '2つ右', 'すぐ左', ..."""
    return ('すぐ' if k == 1 else '%dつ' % k) + side


def answer_ones(p, n):
    """The column of the answer's ones digit (0 = leftmost)."""
    if p['op'] == 'div':
        return n - 2 - len(str(p['b']))
    return n - 1


def answer_board(p, n):
    """What the board shows when the problem is done."""
    if p['op'] == 'div':
        q, r = divmod(int(p['a']), int(p['b']))
        return q * 10 ** (len(str(p['b'])) + 1) + r
    return int(p['ans'])


def answer_text(p):
    if p['op'] == 'div' and p.get('rem'):
        return '%d あまり %d' % (p['ans'], p['rem'])
    return '%d' % p['ans']


def plan_mul(p, n):
    """The steps of a かけ算 by 両落とし: only the 九九 answers go on the board (see the comment above)."""
    a, b = int(p['a']), int(p['b'])
    sa, sb = str(a), str(b)
    if len(sa) + len(sb) > n:
        raise ValueError('%d × %d does not fit on %d columns' % (a, b, n))
    cur = 0
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW}]
    by_kakeru = p.get('order', MUL_ORDER) != 'kakerareru'
    if by_kakeru:                                        # B: each かける数 digit times the かけられる数's digits
        pairs = [(i, j) for j in range(len(sb)) for i in range(len(sa))]
    else:                                                # A: each かけられる数 digit times the かける数's digits
        pairs = [(i, j) for i in range(len(sa)) for j in range(len(sb))]
    last, row_first = None, {}                           # the 九九 shown last, the first one of each row
    for i, j in pairs:
        d, m = int(sa[i]), int(sb[j])
        pa, pb = len(sa) - 1 - i, len(sb) - 1 - j       # their place values (0 = ones)
        # where this row's first 九九 starts (the left index finger): its tens column
        row, row_col = (j, n - 2 - (len(sa) - 1 + pb)) if by_kakeru else (i, n - 2 - (pa + len(sb) - 1))
        prod = d * m
        pw = pa + pb                                     # the place of the 九九 answer's ones digit
        if prod == 0:
            continue                                     # 0 x 8 = 00: nothing to put
        # where this 九九's answer starts (its tens, '0' included as in '04'), told from the 九九 before it:
        # the one before in the row, or for a row's first 九九 the first one of the row before - each is
        # one column further right when no 九九 was left out for a 0
        kuku_col = n - 2 - pw
        before = [r for r in row_first if r < row]      # rows of 0s (x 80: the x 0 row) are left out
        ref = (row_first[max(before)] if before else None) if row not in row_first else last
        kuku_ref = '%s の %d けた右' % (ref[0], kuku_col - ref[1]) if ref and kuku_col > ref[1] else None
        last = ('%d×%d' % (d, m), kuku_col)
        row_first.setdefault(row, last)
        for k, y in ((n - 2 - pw, prod // 10), (n - 1 - pw, prod % 10)):
            if y == 0:
                continue
            place = n - 1 - k
            tgt = cur + y * 10 ** place
            name, how = technique(cur, y, place, 'add', n)
            steps.append({'kind': 'add', 'op': 'mul', 'role': 'product', 'col': k, 'place': place, 'digit': y,
                          'target': tgt, 'ai': i, 'bi': j, 'row': row, 'row_col': row_col,
                          'kuku_col': kuku_col, 'kuku_ref': kuku_ref,
                          'title': '%d×%d＝%02d：%sに %d を足す' % (d, m, prod, PLACES[place], y),
                          'tech': name,
                          'how': '%d×%d＝%02d の%s %d を%sに足す：%s' % (
                              d, m, prod, '十の位の数' if place == pw + 1 else '一の位の数', y,
                              PLACES[place], how)})
            cur = tgt
    return steps


def plan_mul_kata(p, n):
    """The steps of a かけ算 by 片落とし (文部科学省「参考資料２ 珠算編」): the かけられる数 is on the board, the
    かける数 only on the screen.  Not used unless config Mulmethod = kataotoshi."""
    a, b = int(p['a']), int(p['b'])
    sa, sb = str(a), str(b)
    u = n - 2 - len(sb)                                  # the かけられる数's ones digit
    if u - (len(sa) - 1) < 0:
        raise ValueError('%d × %d does not fit on %d columns' % (a, b, n))
    shift = n - 1 - u
    cur = a * 10 ** shift
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW},
             {'kind': 'set', 'target': cur, 'title': 'かけられる数 %d を置く' % a, 'tech': '',
              'how': '上の位から順に置く。一の位は右はしから %d けた左（答えの一の位が右はしになる）' % shift}]
    for i in range(len(sa) - 1, -1, -1):                 # from the ones digit to the left
        d = int(sa[i])
        if d == 0:
            continue
        c = u - (len(sa) - 1 - i)
        place = n - 1 - c
        tgt = cur - d * 10 ** place
        name, how = technique(cur, d, place, 'sub', n)
        steps.append({'kind': 'sub', 'op': 'mul', 'role': 'remove', 'col': c, 'place': place, 'digit': d,
                      'target': tgt, 'ai': i, 'title': 'かけられる数の %d を覚えて払う' % d, 'tech': name,
                      'how': '%d を覚えてから払う：%s' % (d, how)})
        cur = tgt
        for j, mc in enumerate(sb):                      # the かける数 from its highest digit
            m = int(mc)
            prod = d * m
            for k, y in ((c + 1 + j, prod // 10), (c + 2 + j, prod % 10)):
                if y == 0:
                    continue
                place = n - 1 - k
                tgt = cur + y * 10 ** place
                name, how = technique(cur, y, place, 'add', n)
                steps.append({'kind': 'add', 'op': 'mul', 'role': 'product', 'col': k, 'place': place, 'digit': y,
                              'target': tgt, 'ai': i, 'bi': j,
                              'title': '%d×%d＝%d：%d の%sに %d を足す' % (d, m, prod, d, _rel(k - c, '右'), y),
                              'tech': name, 'how': '%d×%d＝%d の %d を足す：%s' % (d, m, prod, y, how)})
                cur = tgt
    return steps


def _estimate(w, b):
    """The digit of the answer as it is found: w (what is left, from its head) divided by b; with a
    2-digit b only the heads are compared (w's head, or its first 2 digits when the head is smaller than
    b's head, divided by b's head).  -> (what is divided, e.g. '7÷2', the digit it gives)"""
    sw, sb = str(w), str(b)
    if len(sb) == 1:
        return '%d÷%d' % (w, b), min(9, w // b)
    if len(sw) < len(sb):
        return '', 0
    look = int(sw[0]) if len(sw) == len(sb) else int(sw[:2])
    return '%d÷%d' % (look, int(sb[0])), min(9, look // int(sb[0]))


def quotient_digits(p):
    """The long division as taught, left to right: [(power, digit, w, look, estimate)]; w = what is left
    of the わられる数 above that power (the digit is w // b)."""
    a, b = int(p['a']), int(p['b'])
    qa = a // b
    out, rem = [], a
    for pw in range(len(str(qa)) - 1, -1, -1):
        q = (qa // 10 ** pw) % 10
        w = rem // 10 ** pw
        look, est = _estimate(w, b)
        out.append((pw, q, w, look, est))
        rem -= q * b * 10 ** pw
    return out


def needs_correction(p):
    """True when a digit found from the heads is too big (商の修正, わり算(2) of the textbook): this
    version does not coach that, so the problems avoid it."""
    return p['op'] == 'div' and any(est != q for _, q, _, _, est in quotient_digits(p))


def plan_div(p, n):
    """The steps of a わり算 (the わられる数 is on the board, the わる数 only on the screen)."""
    a, b = int(p['a']), int(p['b'])
    sb = str(b)
    qo = answer_ones(p, n)                               # the answer's ones digit
    qa = a // b
    if qo - (len(str(qa)) - 1) < 0 or len(str(a)) > n or a < b:
        raise ValueError('%d ÷ %d does not fit on %d columns' % (a, b, n))
    cur = a
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW},
             {'kind': 'set', 'target': cur, 'title': 'わられる数 %d を置く（一の位は右はし）' % a, 'tech': '',
              'how': '上の位から順に置く。一の位は右はし（答えの一の位は，そこから %d けた左）' % (len(sb) + 1)}]
    for pw, q, w, look, est in quotient_digits(p):
        if q == 0:
            continue
        cq = qo - pw                                     # where the digit goes
        head = n - 1 - pw - (len(str(w)) - 1)            # the head of what is left
        ref = str(w)[:1] if head - cq == 2 else str(w)[:2]
        where = '%s の%s' % (ref, _rel(head - cq, '左'))
        place = n - 1 - cq
        tgt = cur + q * 10 ** place
        name, how = technique(cur, q, place, 'add', n)
        if est == q:
            title = '%s %s %d をたてる（%s）' % (look, 'で' if len(sb) == 1 else 'とみて', q, where)
            why = '%s で %d。%sに %d をたてる' % (look, q, where, q)
        else:                                            # not in the problems made here (needs_correction)
            title = '%d をたてる（%s）' % (q, where)
            why = '%s とみると %d だが，ひけないので %d をたてる。%sに置く' % (look, est, q, where)
        steps.append({'kind': 'add', 'op': 'div', 'role': 'quotient', 'col': cq, 'place': place, 'digit': q,
                      'target': tgt, 'bi': 0, 'ones_col': qo, 'title': title, 'tech': name,
                      'how': '%s：%s' % (why, how)})
        cur = tgt
        for j, bc in enumerate(sb):                      # たてた数 x the わる数, from its highest digit
            m = int(bc)
            prod = q * m
            for k, y in ((cq + 1 + j, prod // 10), (cq + 2 + j, prod % 10)):
                if y == 0:
                    continue
                place = n - 1 - k
                tgt = cur - y * 10 ** place
                name, how = technique(cur, y, place, 'sub', n)
                steps.append({'kind': 'sub', 'op': 'div', 'role': 'subtract', 'col': k, 'place': place, 'digit': y,
                              'target': tgt, 'bi': j, 'ones_col': qo,
                              'title': '%d×%d＝%d：%d の%sから %d を引く' % (q, m, prod, q, _rel(k - cq, '右'), y),
                              'tech': name, 'how': '%d×%d＝%d の %d を引く：%s' % (q, m, prod, y, how)})
                cur = tgt
    return steps


def check_plan(p, n=None):
    """'' when the plan of p is sound - every step changes the board, the boards fit on the abacus, the
    last one is the answer - else what is wrong.  A board may come again later (2 x 3: taking the 2 away
    leaves 0, as after the ご破算; 102 ÷ 2: 1 is taken from a column and then put back there as the
    answer's digit); the coach does not count a step as done while the board is as the step began."""
    n = n or len(str(p['a'])) + len(str(p['b'])) + 3
    try:
        steps = plan(p, n)
    except ValueError as e:
        return str(e)
    ts = [s['target'] for s in steps]
    if any(t < 0 or t >= 10 ** n for t in ts):
        return 'a board off the abacus'
    if any(x == y for x, y in zip(ts, ts[1:])):
        return 'a step that changes nothing'
    if ts[-1] != answer_board(p, n):
        return 'ends at %d, not %d' % (ts[-1], answer_board(p, n))
    return ''


def _number(rng, d):
    """A random d-digit number; one digit = 2..9 (x 1 and ÷ 1 teach nothing)."""
    return rng.randint(2, 9) if d == 1 else rng.randint(10 ** (d - 1), 10 ** d - 1)


def _mul_problem(rng, da, db, method=None, order=None):
    p = None
    for _ in range(200):
        a, b = _number(rng, da), _number(rng, db)
        p = {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'method': method or MUL_METHOD, 'order': order or MUL_ORDER}
        if not check_plan(p):
            break
    return p


def _div_problem(rng, da, db, remainder):
    """da-digit ÷ db-digit; without remainder unless asked; never one that needs 商の修正."""
    first = None
    for _ in range(400):
        b = _number(rng, db)
        if remainder:
            lo = max(10 ** (da - 1), b)
            if lo > 10 ** da - 1:
                continue
            a = rng.randint(lo, 10 ** da - 1)
        else:
            qlo, qhi = max(1, -(-10 ** (da - 1) // b)), (10 ** da - 1) // b
            if qlo > qhi:
                continue
            a = b * rng.randint(qlo, qhi)
        q, r = divmod(a, b)
        p = {'a': a, 'b': b, 'op': 'div', 'ans': q, 'rem': r}
        first = first or p
        if not needs_correction(p) and not check_plan(p):
            return p
    return first


def _problems4(count, seed, mode, digits, mul, div, remainder, mulmethod=None, mulorder=None):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        kind = mode if mode in ('mul', 'div') else rng.choice(['add', 'sub', 'mul', 'div'])
        if kind in ('add', 'sub'):
            lo, hi = 10 ** (digits - 1), 10 ** digits - 1
            a, b = rng.randint(lo, hi), rng.randint(lo, hi)
            if kind == 'sub' and a < b:
                a, b = b, a
            out.append({'a': a, 'b': b, 'op': kind, 'ans': a + b if kind == 'add' else a - b})
        elif kind == 'mul':
            out.append(_mul_problem(rng, int(mul[0]), int(mul[1]), mulmethod, mulorder))
        else:
            out.append(_div_problem(rng, int(div[0]), int(div[1]), bool(remainder)))
    return out


# ---- 毎回ちがう問題 (2026-11-25) ------------------------------------------------------------------------
# The user: 「システムの問題をランダムにできないでしょうか？ … 一応整合性のある問題を作成はしてほしい」.
# config Randomproblems = true: each start draws a new seed (new_seed, from the OS's random source) and
# random_problems makes the set from it - a new set each time, which the seed in session.json makes again.
# Every problem of the set
#   - fits on the abacus and plays through to its answer (check_plan on the real number of columns);
#   - is not in the set twice (unless the sizes have too few problems, e.g. 1 桁 + 1 桁 99 times);
#   - 引き算: the answer is not 0; わり算: never one that needs 商の修正 (as before).
# The set as a whole: mix / all take the operations in turns (in a shuffled order), and of a few drawn
# problems the one whose techniques (直接 / 5の補数 / 10の補数) were seen least so far is taken, so a
# set is not all 直接.  The fixed sets (Randomproblems = false: problems() with the Seed) are unchanged.
TECH_KINDS = ('d', '5', '10')                    # 直接, 5の補数, 10の補数


def new_seed():
    """A new seed for random_problems: 1 .. 999999 (short enough to read off session.json)."""
    return random.SystemRandom().randrange(1, 1000000)


def tech_kinds(p, n):
    """The techniques of p's steps on n columns: 'd' 直接, '5' 5の補数, '10' 10の補数."""
    out = []
    for s in plan(p, n):
        t = s.get('tech') or ''
        if t:
            out.append('10' if t.startswith('10の補数') else '5' if t.startswith('5の補数') else 'd')
    return out


def _draw(rng, kind, digits, mul, div, remainder, mulmethod, mulorder):
    """One problem of kind, of the sizes asked."""
    if kind in ('add', 'sub'):
        lo, hi = 10 ** (digits - 1), 10 ** digits - 1
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if kind == 'sub' and a < b:
            a, b = b, a
        return {'a': a, 'b': b, 'op': kind, 'ans': a + b if kind == 'add' else a - b}
    if kind == 'mul':
        a, b = _number(rng, int(mul[0])), _number(rng, int(mul[1]))
        return {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'method': mulmethod or MUL_METHOD,
                'order': mulorder or MUL_ORDER}
    return _div_problem(rng, int(div[0]), int(div[1]), bool(remainder))


def sound_problem(p, n):
    """True when p can be coached on n columns: it fits and plays through to its answer, a 引き算 does
    not end at 0, a わり算 needs no 商の修正."""
    if not p or check_plan(p, n):
        return False
    if p['op'] == 'sub' and p['a'] == p['b']:
        return False
    return not needs_correction(p)


def random_problems(count, seed, mode, n, digits=3, mul=(2, 1), div=(2, 1), remainder=False, mulmethod=None,
                    mulorder=None, pick=6):
    """count problems for n columns from seed (the same seed gives the same set); see above."""
    rng = random.Random(seed)
    kinds = {'mix': ['add', 'sub'], 'all': ['add', 'sub', 'mul', 'div']}.get(mode, [mode])
    order = []
    while len(order) < count:
        block = list(kinds)
        rng.shuffle(block)
        order += block
    out, seen, used = [], set(), dict.fromkeys(TECH_KINDS, 0)
    for kind in order[:count]:
        cands, spare = [], None
        for _ in range(60 * pick):
            p = _draw(rng, kind, digits, mul, div, remainder, mulmethod, mulorder)
            if not sound_problem(p, n):
                continue
            spare = spare or p
            key = (p['op'], p['a'], p['b'])
            if key in seen or any(key == (c['op'], c['a'], c['b']) for c in cands):
                continue
            cands.append(p)
            if len(cands) >= pick:
                break
        if not cands:                            # every problem of these sizes is in the set already
            if spare is None:
                raise ValueError('no %s problem of these sizes can be coached on %d columns' % (kind, n))
            cands = [spare]
        kinds_of = [tech_kinds(c, n) for c in cands]
        best = max(range(len(cands)), key=lambda i: (sum(1.0 / (1 + used[k]) for k in set(kinds_of[i])),
                                                     rng.random()))
        p = cands[best]
        for k in kinds_of[best]:
            used[k] += 1
        seen.add((p['op'], p['a'], p['b']))
        out.append(p)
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

