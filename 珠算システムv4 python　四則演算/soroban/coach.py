"""The AR coaching session (珠算システムv3: /project1/abacus_coach, DAT 'logic', the part below
"TouchDesigner side").  Same behaviour; what TouchDesigner did with operators is done here with plain
Python: the texts of the screen go into self.view (render.py draws them), the camera crop into
self.crop, the state into self.S.

A problem (a + b or a - b) is split into the steps a soroban teacher would use:
  払う (ご破算) -> a を置く -> b を上の位から1桁ずつ足す / 引く
A step is done when a reading with the hands away equals its target; then the next one starts.
The last step done = the board shows the answer = the 正解 stamp, then the next problem.
Guard (the user's flowchart): while one AR marker is hidden or a hand is over the board, only the
columns being coached are read, the others keep their value, and nothing is judged.
Log: coach/<timestamp>/log.csv (the same columns as before), session.json, and events.csv (every row
of the detector's event log during the session - TouchDesigner kept only the last 300 in memory).
"""
import csv
import json
import os
import random
import time

import numpy as np

from . import path, slot_reader
from .coach_plan import (DONE_S, GUARD_SETTLE, HEADER, MARGIN_COLUMNS, MUL_METHOD, MUL_METHOD_NAME, MUL_ORDER,
                         MUL_ORDER_NAME, OP_NAME, OP_SIGN,
                         OPERATIONS, PLACE1, STAMP_S,
                         STEADY_CONF, answer_ones, answer_text, circled, covered_columns, digits_of, group_text, groups,
                         guard_risk, guard_update, new_seed, plan, problems, random_problems, renumber)

STAMP_PATH = path('assets', 'stamp_seikai.png')
VERSION_TEXT = 'AR 指導モード（珠算システム v4 Python版・四則演算）'

NOW_RGB = {'in': (0.24, 0.86, 0.52), 'out': (1.0, 0.31, 0.64), 'mix': (1.0, 0.84, 0.25),
           'ok': (0.24, 0.86, 0.52), 'info': (0.85, 0.87, 0.90)}
LEGEND = '緑＝入れる（真ん中の棒へ）　桃＝払う（真ん中の棒から）　同じ番号＝いっしょにつまむ'
SHORT_LEGEND = '緑：入れる　桃：払う　同じ番号：同時につまむ'
CLEAR_TEXT = {'tilt': '① そろばんを手前に傾けて，珠を全部下ろす', 'slide': '② 人差し指を梁にそって左から右へすべらせ，五珠を上げる'}
CAM_PANEL = (580, 316)           # the camera panel on the screen (Fit TOP cam_fit)


# ---- pure functions that were in the TouchDesigner part of logic (unchanged) ---------------------
def clear_phase(cur, n):
    """ご破算 (soroban-no1.com 計算の準備): 'tilt' while an earth bead is up (tilt the abacus so every bead
    falls down), then 'slide' while a heaven bead is down at the beam (the index finger slides along the
    beam from left to right and lifts them), None when the board shows 0."""
    if cur is None:
        return 'tilt'
    ds = digits_of(cur, n)
    if any(d % 5 for d in ds):
        return 'tilt'
    if any(d >= 5 for d in ds):
        return 'slide'
    return None


def step_groups(S, st, n):
    """The moves still to do in this step, numbered as at its start.  The ご破算 step has none: it is
    shown as two whole-board actions (clear_phase), not bead by bead."""
    if S['cur'] is None or st is None or st['kind'] == 'clear':
        return []
    rem = groups(S['cur'], st, n)
    start = S.get('from')
    if start is None and S['si'] > 0:
        start = S['steps'][S['si'] - 1]['target']           # where the step should have started
    if start is None:
        return rem
    ref = groups(start, st, n)
    planned = {(m[0], m[1], m[2]) for _, ms in ref for m in ms}
    kept = renumber(rem, ref)
    nums = [k for k, _ in kept]
    if any((m[0], m[1], m[2]) not in planned for _, ms in rem for m in ms) or \
            any(b <= a for a, b in zip(nums, nums[1:])):
        # the board went off the plan (e.g. cleared in the middle of a step): number afresh from the
        # highest place, as when setting a number (2026-11-11)
        return groups(S['cur'], {'kind': 'set', 'target': st['target']}, n)
    return kept


def done_columns(S, st, n):
    """Columns that had to change in this step and now show their goal digit."""
    if S['cur'] is None or S.get('from') is None or st is None or st['kind'] == 'clear':
        return []
    f, c, t = digits_of(S['from'], n), digits_of(S['cur'], n), digits_of(st['target'], n)
    return [i for i in range(n) if f[i] != t[i] and c[i] == t[i]]


def ptext(p):
    return '%d %s %d' % (p['a'], OP_SIGN.get(p['op'], '+'), p['b'])


def move_lines(grp, n):
    """The list of moves with the finger, one line per number (a pinch is one line)."""
    out = []
    for num, ms in grp:
        place, what, finger = group_text(ms, n)
        out.append('%s　%s　%s（%s）' % (circled(num), place, what, 'つまむ' if len(ms) == 2 else finger))
    return out


def schema_geometry(n, w=640, h=470):
    """Where the drawn abacus is in the schema canvas (pixels, y down): a row for the order numbers
    above it, the place names, and the rows いま / めざす below it."""
    left, right = 84, w - 40
    pitch = (right - left) / n
    xs = [left + pitch * (c + 0.5) for c in range(n)]
    return {'w': w, 'h': h, 'left': left, 'right': right, 'xs': [int(x) for x in xs], 'pitch': pitch,
            'rows': (64, 140, 156, 330), 'lane_y': 30, 'label_y': 372, 'now_y': 410, 'goal_y': 448}


def blank_state():
    return {'running': False, 'phase': 'idle', 'problems': [], 'q': 0, 'steps': [], 'si': 0, 't_step': 0.0,
            'cur': None, 'conf': None, 'rd_time': 0.0, 'done_at': 0.0, 'dir': '', 'corrections': 0,
            'last_wrong': None, 'results': []}


class Coach:
    def __init__(self, cfg, det):
        self.cfg = cfg
        self.c = cfg['coach']
        self.det = det
        self.S = blank_state()
        self.view = {}
        self.crop = None                 # (x0, x1, y0, y1) of the camera picture shown, normalised
        self.own_read = 0.0
        self.set_columns(quiet=True)
        self._show()

    # ---- switches (the pars of abacus_coach) -----------------------------------------------------
    def _focus(self):
        return bool(self.c['Focus'])

    def _simple(self):
        return bool(self.c['Simpletext'])

    def _numbers_on_beads(self):
        return bool(self.c['Numbersonbeads'])

    def _numbers_on_camera(self):
        return bool(self.c['Numbersoncamera'])

    def _nailguide(self):
        return bool(self.c['Nailguide'])

    def _guard(self):
        return bool(self.c['Guard'])

    def _guardlive(self):
        return bool(self.c['Guardlive'])

    def _fingermarks(self):
        return bool(self.c['Fingermarks'])

    def _stepbox(self):
        """The yellow box around the column being worked on, on the drawn abacus and on the camera (v4: off,
        config Stepbox)."""
        return bool(self.c.get('Stepbox', False))

    def _n(self):
        return self.det.digits

    def _operand_digits(self, n):
        d = int(self.c.get('Operanddigits', 0))
        return max(1, min(d if d > 0 else n - 1, n - 1)) if n > 1 else 1

    def _op(self):
        op = str(self.c.get('Operation', 'add'))
        return op if op in OPERATIONS else 'mix'

    def _mulmethod(self):
        """How a かけ算 is done: 両落とし (the only one offered now, 2026-11-24); config Mulmethod =
        kataotoshi gives back the 片落とし of 文部科学省「参考資料２ 珠算編」."""
        m = str(self.c.get('Mulmethod', MUL_METHOD))
        return m if m in MUL_METHOD_NAME else MUL_METHOD

    def _mulorder(self):
        """The order of the 九九 in a 両落とし: kakeru (B, used: 27 x 82 = 2x8, 7x8, 2x2, 7x2) or kakerareru
        (A: 2x8, 2x2, 7x8, 7x2), config Mulorder."""
        m = str(self.c.get('Mulorder', MUL_ORDER))
        return m if m in MUL_ORDER_NAME else MUL_ORDER

    def _mul_room(self, n):
        """How many digits both numbers of a かけ算 may have together: 両落とし puts only the answer
        (at most as many digits as both numbers) on the board, so Columns; 片落とし also needs the
        かけられる数 (かける数 + 1) columns left of the answer's ones, so Columns - 1."""
        return n if self._mulmethod() == 'ryoootoshi' else n - 1

    def _mul_digits(self, n):
        """(かけられる数, かける数) digits that fit on the board (see _mul_room)."""
        room = self._mul_room(n)
        db = max(1, min(int(self.c.get('Muldigits_b', 1)), max(1, room - 1)))
        da = max(1, min(int(self.c.get('Muldigits_a', 2)), max(1, room - db)))
        return da, db

    def _div_digits(self, n):
        """(わられる数, わる数) digits that fit: the わられる数 ends in the last column and the answer's head
        can be 2 columns left of its head, so the わられる数 has at most Columns - 2 digits."""
        da = max(1, min(int(self.c.get('Divdigits_a', 2)), max(1, n - 2)))
        db = max(1, min(int(self.c.get('Divdigits_b', 1)), da))
        return da, db

    def _remainder(self):
        return bool(self.c.get('Remainder', False))

    def _random(self):
        """True: a new set of problems at each start (config Randomproblems, key s); False: the set of the
        Seed, the same every time."""
        return bool(self.c.get('Randomproblems', False))

    def problem_kind_text(self):
        """The label in front of the problems on the start screen."""
        return '毎回ちがう' if self._random() else '毎回同じ'

    def problem_text(self, n=None):
        """What the problems will be, e.g. 'かけ算 2 桁 × 1 桁'."""
        n = n or self._n()
        op = self._op()
        od = self._operand_digits(n)
        if op in ('add', 'sub', 'mix'):
            return '%s %d 桁 %s %d 桁' % (OP_NAME[op], od, {'add': '+', 'sub': '−'}.get(op, '±'), od)
        (ma, mb), (da, db) = self._mul_digits(n), self._div_digits(n)
        rem = '（あまりあり）' if self._remainder() else ''
        if op == 'mul':
            return 'かけ算 %d 桁 × %d 桁（%s）' % (ma, mb, MUL_METHOD_NAME[self._mulmethod()])
        if op == 'div':
            return 'わり算 %d 桁 ÷ %d 桁%s' % (da, db, rem)
        return '四則まぜる（±%d 桁　×%d・%d 桁　÷%d・%d 桁%s）' % (od, ma, mb, da, db,
                                                            '・あまりあり' if self._remainder() else '')

    # ---- the board layout ---------------------------------------------------------------------------
    def _reader(self):
        model_path, geom_path = self.det.model_paths()
        return slot_reader, model_path, geom_path

    def calibration_info(self, n):
        """Text for the panel: whether the layout for n columns was calibrated, and when."""
        R, _, geom_path = self._reader()
        p = R.per_digit_path(geom_path, n)
        if not os.path.exists(p):
            return '未較正（%d 桁の標準の位置）' % n
        try:
            with open(p, encoding='utf-8') as f:
                g = json.load(f)
            return '較正済み %s' % g.get('made', time.strftime('%m/%d %H:%M', time.localtime(os.path.getmtime(p))))
        except Exception:
            return '較正済み'

    def set_columns(self, quiet=False):
        """The detector's digits = Columns; with Auto Margin, the ones-side ROI margin = 1.28 columns."""
        if self.S['running']:
            self._show(flash='指導の途中です。終わってから桁数を変えてください')
            return
        n = max(1, int(self.c['Columns']))
        self.det.digits = n
        if self.c['Automargin']:
            self.det.d['Marginright'] = round(MARGIN_COLUMNS / n, 3)
        if not quiet:
            self._show(flash='%d 桁にしました。盤面を 0 にして [c] を押してください' % n)

    def calibrate(self):
        """Fit the deck rows and columns to the markers as stuck now, from a board showing known digits."""
        if self.S['running']:
            self._show(flash='指導の途中です。終わってから較正してください')
            return
        D = self.det
        n = self._n()
        pattern = [0] * n if self.c['Calibpattern'] == 'zeros' else [0 if i % 2 == 0 else 9 for i in range(n)]
        res = D.read_board()
        if not res or res.get('board') is None or res.get('xs') is None:
            self._show(flash='盤面が見つかりません。マーカー4枚が写っているか確かめてください')
            return
        R, model_path, geom_path = self._reader()
        net, fixed = R.load(model_path, geom_path)
        layout = R.geometry_for(n, fixed, geom_path)
        start = {'xs': list(res['xs']) if len(res['xs']) == n else list(layout['xs']),
                 'pitch': float(res['pitch']) if len(res['xs']) == n else float(layout['pitch']),
                 'rows': list(res['rows']) if res.get('rows') else list(layout['rows'])}
        g, before, after = R.calibrate(net, res['board'], start, pattern)
        shown = ''.join(str(d) for d in pattern)
        if after < -0.05:
            self._show(flash='較正できませんでした（盤面を %s にしましたか？ マーカーの位置は？）' % shown)
            return
        g['made'] = time.strftime('%Y-%m-%d %H:%M')
        p = R.per_digit_path(geom_path, n)
        if os.path.exists(p):
            os.replace(p, p[:-5] + '.prev.json')            # keep the previous fit
        R.save_geometry(geom_path, g)
        check = D.read_board() or {}
        conf = min(check.get('conf_raw') or check.get('conf') or [0.0])
        self._show(flash='較正しました：読み取り %s（確信度 %.2f）' % (check.get('value') or '-', conf))

    # ---- the problems: how many digits, how many problems (keys 1-9, + / -; 2026-11-23) ---------------
    MAX_PROBLEMS = 99

    def set_operand_digits(self, d):
        """Keys 1..9 before the start: the first number of the problems gets d digits (足し算・引き算 and
        四則まぜる: both numbers, at most Columns - 1; かけ算: the かけられる数; わり算: the わられる数 - as
        many as fit, see _mul_digits / _div_digits).  Ignored during a session."""
        if self.S['running']:
            return
        n = self._n()
        op = self._op()
        if op == 'mul':
            key, top = 'Muldigits_a', max(1, self._mul_room(n) - self._mul_digits(n)[1])
        elif op == 'div':
            key, top = 'Divdigits_a', max(1, n - 2)
        else:
            key, top = 'Operanddigits', max(1, n - 1)
        k = max(1, min(int(d), top))
        self.c[key] = k
        saved = self._save_setting(key, k)
        if op == 'div' and int(self.c.get('Divdigits_b', 1)) > k:     # the わる数 is never longer
            self.c['Divdigits_b'] = k
            saved = self._save_setting('Divdigits_b', k) and saved
        self.S['phase'] = 'idle'
        note = '（最大 %d 桁）' % top if int(d) > top else ''
        self._show(flash='問題を %s にしました%s%s' % (self.problem_text(n), note, '' if saved else '（保存できませんでした）'))

    def change_second_digits(self, delta):
        """Keys [ / ] before the start: the かける数 (かけ算) or the わる数 (わり算) gets one digit fewer / more
        (1 .. 3, as far as it fits).  Ignored during a session and for 足し算・引き算."""
        if self.S['running']:
            return
        n = self._n()
        op = self._op()
        if op == 'mul':
            key, cur, top = 'Muldigits_b', self._mul_digits(n)[1], max(1, min(3, self._mul_room(n) - self._mul_digits(n)[0]))
        elif op == 'div':
            key, cur, top = 'Divdigits_b', self._div_digits(n)[1], max(1, min(3, self._div_digits(n)[0]))
        else:
            self._show(flash='かける数・わる数の桁数は，かけ算・わり算のときに [ ] で変えます（[o] で計算を変える）')
            return
        k = max(1, min(cur + int(delta), top))
        self.c[key] = k
        saved = self._save_setting(key, k)
        self.S['phase'] = 'idle'
        note = '（最大 %d 桁）' % top if cur + int(delta) > top else ''
        self._show(flash='問題を %s にしました%s%s' % (self.problem_text(n), note, '' if saved else '（保存できませんでした）'))

    def cycle_operation(self):
        """Key o before the start: 足し算 -> 引き算 -> 足し算・引き算 -> かけ算 -> わり算 -> 四則まぜる -> ..."""
        if self.S['running']:
            return
        op = OPERATIONS[(OPERATIONS.index(self._op()) + 1) % len(OPERATIONS)]
        self.c['Operation'] = op
        saved = self._save_setting('Operation', op)
        self.S['phase'] = 'idle'
        self._show(flash='問題を %s にしました%s' % (self.problem_text(), '' if saved else '（保存できませんでした）'))

    def change_problems(self, delta):
        """Keys + / - before the start: one problem more / fewer (1 .. MAX_PROBLEMS).  Ignored during a session."""
        if self.S['running']:
            return
        k = max(1, min(int(self.c['Problems']) + int(delta), self.MAX_PROBLEMS))
        self.c['Problems'] = k
        saved = self._save_setting('Problems', k)
        self.S['phase'] = 'idle'
        self._show(flash='問題数を %d 問にしました%s' % (k, '' if saved else '（保存できませんでした）'))

    def toggle_random(self):
        """Key s before the start: 毎回ちがう問題 <-> 毎回同じ問題 (the Seed's set).  Ignored during a session."""
        if self.S['running']:
            return
        on = not self._random()
        self.c['Randomproblems'] = on
        saved = self._save_setting('Randomproblems', on)
        self.S['phase'] = 'idle'
        what = '毎回ちがう問題' if on else '毎回同じ問題（Seed %d）' % int(self.c['Seed'])
        self._show(flash='%sにしました%s' % (what, '' if saved else '（保存できませんでした）'))

    def _save_setting(self, key, value):
        """Write one coach value into config.json, so that it is kept for the next start.  Only that value
        (a number, or a text such as "mul") is replaced; the rest of the file (comments, order) stays."""
        import re
        file = self.cfg.get('_file')
        if not file or not os.path.exists(file):
            return False
        try:
            with open(file, 'rb') as f:
                raw = f.read()
            bom = raw.startswith(b'\xef\xbb\xbf')
            text = raw.decode('utf-8-sig')
            if isinstance(value, bool):
                new, hits = re.subn(r'("%s"\s*:\s*)(true|false)' % key, lambda m: m.group(1) + json.dumps(value), text, count=1)
            elif isinstance(value, str):
                new, hits = re.subn(r'("%s"\s*:\s*)"[^"]*"' % key, lambda m: m.group(1) + json.dumps(value), text, count=1)
            else:
                new, hits = re.subn(r'("%s"\s*:\s*)-?\d+(\.\d+)?' % key, r'\g<1>%d' % value, text, count=1)
            if hits == 0:                               # an older config.json without the key: add it to "coach"
                data = json.loads(text)
                data.setdefault('coach', {})[key] = value
                new = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
            with open(file, 'wb') as f:
                f.write((b'\xef\xbb\xbf' if bom else b'') + new.encode('utf-8'))
            return True
        except Exception as e:
            print('[soroban] could not save %s to %s: %s' % (key, file, e))
            return False

    # ---- state --------------------------------------------------------------------------------------
    def running(self):
        return bool(self.S['running'])

    def step(self):
        S = self.S
        if not S['running'] or S['si'] >= len(S['steps']):
            return None
        return S['steps'][S['si']]

    def _problem(self):
        S = self.S
        return S['problems'][S['q']] if S['problems'] and S['q'] < len(S['problems']) else None

    def sweep_state(self, S, st, n):
        """(pad, nail, both) for the card of the nail / pad guide, or None when it is not shown.
        珠算システムv3 hid this card; here it is the switch Sweepcard (off)."""
        if not (self.c.get('Sweepcard', False) and self._nailguide() and self._simple() and S['running'] and st) \
                or S['cur'] is None or S['done_at']:
            return None
        grp = step_groups(S, st, n)
        shown = grp[:1] if self._focus() else grp
        pad = any(m[1] == 'earth' and m[2] == 'out' for _, ms in shown for m in ms)
        nail = any(m[1] == 'heaven' and m[2] == 'out' for _, ms in shown for m in ms)
        cols_e = {m[0] for _, ms in grp for m in ms if m[1] == 'earth' and m[2] == 'out'}
        cols_h = {m[0] for _, ms in grp for m in ms if m[1] == 'heaven' and m[2] == 'out'}
        both = bool(cols_e & cols_h)
        return (pad, nail, both) if (pad or nail or both) else None

    # ---- the guard ----------------------------------------------------------------------------------
    def _own_reading(self, pose):
        """The coach's own look at the board while a hand is over it (the detector reads only when no hand
        is there), as often as the detector would.  None between readings and when the board is not found."""
        if pose.get('H_b2i') is None or time.time() - self.own_read < float(self.det.d['Readevery_s']):
            return None
        self.own_read = time.time()
        try:
            rd = self.det.read_board()
        except Exception:
            return None
        if rd:
            rd.pop('board', None)
        return rd

    def _covered(self, pose, rd, n):
        """The columns under a hand right now (see covered_columns)."""
        from . import abacus_lib
        H, hands = pose.get('H_i2b'), pose.get('hands') or []
        if H is None or not hands:
            return set()
        xs, pitch = rd.get('xs'), rd.get('pitch')
        if xs is None or pitch is None or len(xs) != n:
            xs, pitch = [60.0 + 120.0 * c for c in range(n)], 120.0
        px = [abacus_lib.transform(H, pts) * np.array([120.0 * n, 480.0]) for pts in hands]
        return covered_columns(px, [float(x) for x in xs], float(pitch), n)

    def _guard_spell(self, S, why):
        """Since when the board has been free of hands and hidden markers (S['calm_since']), and one 'guard'
        row in the log per guarded spell.  Short gaps do not end a spell."""
        now = time.time()
        if why:
            if not S.get('g_on'):
                S.update(g_on=now, g_why=why, g_held=0, g_example=None)
            elif why not in S.get('g_why', ''):
                S['g_why'] += '+' + why
            S['calm_since'] = None
            return
        if S.get('calm_since') is None:
            S['calm_since'] = now
        if S.get('g_on') and now - S['calm_since'] >= GUARD_SETTLE:
            note = '%s %.1f s' % (S.get('g_why'), S['calm_since'] - S['g_on'])
            if S.get('g_held'):
                note += ', %d reading(s) kept out of the other columns (e.g. %s)' % (S['g_held'], S.get('g_example'))
            S['g_on'] = 0.0
            self._log('guard', note)

    # ---- the log ------------------------------------------------------------------------------------
    def _log(self, event, note=''):
        S = self.S
        p, st = self._problem(), self.step()
        row = [time.strftime('%H:%M:%S'), event, S['q'] + 1 if p else '', ptext(p) if p else '',
               S['si'] + 1 if st else '', st['kind'] if st else '', st['target'] if st else '',
               S['cur'] if S['cur'] is not None else '', '%.2f' % S['conf'] if S['conf'] is not None else '',
               '%.1f' % (time.time() - S['t_step']) if st else '', note]
        if S['dir']:
            p_ = os.path.join(S['dir'], 'log.csv')
            new = not os.path.exists(p_)
            with open(p_, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(HEADER)
                w.writerow(row)

    # ---- the session --------------------------------------------------------------------------------
    def start(self):
        S = self.S
        n = self._n()
        od = self._operand_digits(n)
        mul, div = self._mul_digits(n), self._div_digits(n)
        rnd = self._random()
        seed = new_seed() if rnd else int(self.c['Seed'])
        if rnd:                                      # 毎回ちがう問題 (2026-11-25): a new seed, checked problems
            probs = random_problems(int(self.c['Problems']), seed, self._op(), n, od, mul, div, self._remainder(),
                                    self._mulmethod(), self._mulorder())
        else:
            probs = problems(int(self.c['Problems']), seed, self._op(), od, mul, div, self._remainder(),
                             self._mulmethod(), self._mulorder())
        print('[soroban] problems: %s, seed %d: %s' % ('random' if rnd else 'fixed', seed,
                                                       ', '.join(ptext(p) for p in probs)))
        S.update(running=True, phase='step', q=0, si=0, t_step=time.time(), done_at=0.0, corrections=0, last_wrong=None,
                 stamp_at=0.0, results=[], seed=seed, random=rnd, problems=probs)
        S['from'] = S['cur']                         # the board at the start of the step (for the numbers and ✓)
        S.update(calm_since=None, g_on=0.0, g_held=0, pend={}, cand=None, cand_n=0)   # the guard starts afresh
        S['steps'] = plan(S['problems'][0], n)
        root = path(self.c['Outdir']) if self.c.get('Outdir') else path('coach')
        S['dir'] = os.path.join(root, time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(S['dir'], exist_ok=True)
        D = self.det
        D.event_file = os.path.join(S['dir'], 'events.csv')
        with open(os.path.join(S['dir'], 'session.json'), 'w', encoding='utf-8') as f:
            json.dump({'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'version': 'v4-python-4ops', 'problems': S['problems'],
                       'seed': seed, 'random_problems': rnd, 'operation': self._op(), 'digits': n,
                       'operand_digits': od, 'mul_digits': list(mul), 'mul_method': self._mulmethod(),
                       'mul_order': self._mulorder(),
                       'div_digits': list(div),
                       'remainder': self._remainder(), 'margin_right': float(D.d['Marginright']),
                       'complete_ms': float(D.d['Completems']),
                       'guard': self._guard(), 'guard_live': self._guard() and self._guardlive(),
                       'layout': self.calibration_info(n), 'settings': {'coach': self.c, 'detect': D.d},
                       'plans': [plan(p, n) for p in S['problems']]},
                      f, ensure_ascii=False, indent=1)
        D.log_event('coach', 'start ' + S['dir'])
        self._log('start', '%d problems' % len(S['problems']))
        self._log('step')
        self._show()

    def _next_step(self):
        S = self.S
        S['si'] += 1
        S.update(t_step=time.time(), done_at=0.0, corrections=0, last_wrong=None, stamp_at=0.0)
        S['from'] = S['cur']
        if S['si'] >= len(S['steps']):
            p = self._problem()
            S['results'].append({'q': S['q'] + 1, 'problem': ptext(p), 'answer': p['ans'], 'answer_text': answer_text(p)})
            S['q'] += 1
            if S['q'] >= len(S['problems']):
                S.update(running=False, phase='done', si=0, steps=[])
                self._log('done')
                self.det.log_event('coach', 'done')
                self.det.event_file = None
                self._show()
                return
            S['steps'] = plan(self._problem(), self._n())
            S['si'] = 0
        self._log('step')
        self._show()

    def skip(self):
        if self.S['running']:
            self._log('skip')
            self._next_step()

    def reset(self):
        """Stop the session (TouchDesigner: logic.reset).  On the end screen: back to the start screen (key r;
        the end screen says so since 2026-11-25)."""
        if self.S['running']:
            self._log('stopped', 'reset by the user')
            self.det.log_event('coach', 'stopped')
        self.det.event_file = None
        self.S = blank_state()
        self._show()

    def on_complete(self, info):
        """Hands left the board: the detector has just read it; tick() picks the reading up."""
        return

    def tick(self):
        """Every frame: follow the board, finish steps, keep the camera crop on the abacus."""
        S = self.S
        D = self.det
        pose = D.pose
        self._crop(pose)
        if not S['running']:
            return
        guard = self._guard()
        # the flowchart's question: is one AR marker hidden, or a hand inside the marker area?
        why = guard_risk(pose.get('nwanted', pose.get('nmarkers')), pose.get('inside', 0),
                         D.d['Boardmode'] == 'aruco') if guard else ''
        if guard:
            self._guard_spell(S, why)
        rd = pose.get('reading') or {}
        fresh = rd.get('value') and rd.get('time', 0) > S['rd_time']
        if not fresh and why == 'hand' and self._guardlive():
            rd = self._own_reading(pose) or {}           # the detector does not read under a hand: look ourselves
            fresh = bool(rd.get('value'))
        if fresh and guard:
            S['rd_time'] = rd['time']
            n = self._n()
            fresh, changed, held = guard_update(S, rd, self.step(), n, bool(why),
                                                self._covered(pose, rd, n) if why == 'hand' else ())
            if held and S.get('g_on'):                   # what the lock kept out, for the log
                S['g_held'] = S.get('g_held', 0) + 1
                S['g_example'] = rd['value']
            if changed and not fresh:
                self._show()                             # a coached column followed; nothing is judged
        elif fresh:
            S['rd_time'] = rd['time']
            v = int(rd['value'])
            raw = rd.get('conf_raw') or rd.get('conf') or [0.0]
            conf = float(min(raw))
            fresh = conf >= STEADY_CONF or S.get('cand') == v
            S['cand'] = v
            if fresh:
                S['cur'], S['conf'] = v, conf
                if S.get('from') is None:
                    S['from'] = v
        if fresh:
            st = self.step()
            if st and S['done_at'] == 0.0 and rd['time'] >= S['t_step']:
                # 四則演算 (2026-11-24): in a かけ算 / わり算 a board can come again later (2 x 3: after the
                # 2 is taken away the board is 0, as after the ご破算; 102 ÷ 2: 1 is taken from a column
                # and put back there as the answer's digit).  So a board as the step began is never a
                # step done, and of several steps with this board the nearest one is taken.  (Before,
                # the farthest one was taken - the same for 足し算 / 引き算, whose boards never repeat,
                # except a - b = 0, which jumped from the step 'a を置く' to the end.)
                start_val = S['steps'][S['si'] - 1]['target'] if S['si'] > 0 else None
                if st['kind'] == 'clear':
                    # ご破算 first (v4, 2026-11-25): the board left from the problem before can equal a later
                    # step's board - 5 + 1 = 6, then 6 + 8: 'a を置く' was taken as done at once; 7 + 5 = 12,
                    # then 8 + 4: the whole problem was taken as done (正解) without a bead moved.  So only a
                    # cleared board finishes the ご破算, and nothing is skipped past it.
                    ahead = [S['si']] if S['cur'] == st['target'] else []
                else:
                    ahead = [] if S['cur'] == start_val else \
                        [k for k in range(S['si'], len(S['steps'])) if S['steps'][k]['target'] == S['cur']]
                if ahead and int(pose.get('inside', 0)) == 0:
                    if ahead[0] > S['si']:                 # several steps done in one go
                        self._log('skip_ahead', 'to step %d' % (ahead[0] + 1))
                        S['si'] = ahead[0]
                    S['done_at'] = time.time()
                    self._log('done_step')
                    if S['si'] == len(S['steps']) - 1:       # the board shows the answer: 正解
                        S['stamp_at'] = S['done_at']
                        S['stamp_rot'] = random.uniform(-12.0, 4.0)
                        self._log('correct', 'answer %s' % answer_text(self._problem()))
                else:
                    # the board as the step began is no mistake - for the ご破算 that is the board left from
                    # before (it was logged as off_path at every new problem until 2026-11-25)
                    start_val = S['steps'][S['si'] - 1]['target'] if S['si'] > 0 else S.get('from')
                    if S['cur'] not in (st['target'], start_val) and S['cur'] != S['last_wrong']:
                        S['last_wrong'] = S['cur']
                        S['corrections'] += 1
                        self._log('off_path', 'board %s' % S['cur'])
            self._show()
        hold = STAMP_S if S.get('stamp_at') else DONE_S
        if S['done_at'] and time.time() - S['done_at'] >= hold and self.c['Autoadvance']:
            self._next_step()

    # ---- the camera crop (Crop TOP cam_crop) ----------------------------------------------------------
    def _crop(self, pose):
        """Keep the camera view cropped around the abacus (the reading area with some margin)."""
        quad = pose.get('quad')
        if quad is None:
            return
        q = np.asarray(quad, dtype=float)
        w = q[:, 0].max() - q[:, 0].min()
        hq = q[:, 1].max() - q[:, 1].min()
        if self._focus() or self._fingermarks():          # close up on the marked columns (2026-11-11)
            x0, x1 = q[:, 0].min() - 0.10 * w, q[:, 0].max() + 0.10 * w
            up = dn = 0.15
            if not self._focus() and self._numbers_on_camera():
                if self.c['Learnerview']:
                    dn = 0.36
                else:
                    up = 0.36
            y0, y1 = q[:, 1].min() - up * hq, q[:, 1].max() + dn * hq
        else:
            x0, x1 = q[:, 0].min() - 1.2 * w, q[:, 0].max() + 1.2 * w
            y0, y1 = q[:, 1].min() - 0.25 * w, q[:, 1].max() + 0.25 * w
        aspect = CAM_PANEL[0] / CAM_PANEL[1]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half_w = max(x1 - x0, (y1 - y0) * aspect * 9 / 16) / 2        # (in 16:9 picture units)
        half_h = half_w * 16 / 9 / aspect
        x0, x1 = max(0.0, cx - half_w), min(1.0, cx + half_w)
        y0, y1 = max(0.0, cy - half_h), min(1.0, cy + half_h)
        target = (x0, 1.0 - x1, 1.0 - y1, y0)                         # left, right, bottom, top (as the Crop TOP)
        prev = getattr(self, '_crop_s', None)
        if prev is not None and all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in prev):
            target = tuple(0.85 * a + 0.15 * b for a, b in zip(prev, target))   # steady, not jittery
        target = tuple(min(0.98, max(0.0, round(float(v), 4))) for v in target)
        if target[0] + target[1] > 0.97 or target[2] + target[3] > 0.97:
            return
        self._crop_s = target
        self.crop = (target[0], 1.0 - target[1], target[3], 1.0 - target[2])   # x0, x1, y0, y1 (y down)

    # ---- the texts on the screen (the Text TOPs) -------------------------------------------------------
    def _show(self, flash=None):
        """Text panels: the problem, the step, how to do it, and (Focus) the one move to do now."""
        S = self.S
        n = self._n()
        p, st = self._problem(), self.step()
        focus = self._focus()
        now_text, now_col = '', 'info'
        if S['phase'] == 'done':
            again = '（新しい問題）' if self._random() else ''
            head, title, how = 'おわり', 'おつかれさまでした', '%d 問できました。[g] でもう一度%s' % (
                len(S['results']), again)
            sub = '[r] で最初の画面へ'
        elif not S['running']:
            op = self._op()
            head, title = VERSION_TEXT, '[g] で始めます'
            how = '%s：%s を %d 問' % (self.problem_kind_text(), self.problem_text(n), int(self.c['Problems']))
            cal = '較正済み' if self.calibration_info(n).startswith('較正済み') else '未較正'
            if len(how) <= 28:
                how += '　　（%d 桁の算盤・%s）' % (n, cal)
            second = {'mul': '　かける数 [ ]', 'div': '　わる数 [ ]'}.get(op, '')
            sub = '変える：計算 [o]　桁数 [1]〜[9]%s　問題数 [+] [−]　ランダム [s]' % second
        else:
            head = '%s =　　問題 %d / %d　　ステップ %d / %d' % (ptext(p), S['q'] + 1, len(S['problems']), S['si'] + 1,
                                                           len(S['steps']))
            title = st['title'] + ('　✓' if S['done_at'] else '')
            how = ('【%s】' % st['tech'] if st['tech'] else '') + st['how']
            if focus:
                notes = []
                if S['cur'] is not None and S['conf'] is not None and S['conf'] < 0.25:
                    notes.append('読み取りが不安定です。手を離して少し待ってください')
                if S['corrections'] and not S['done_at'] and S['cur'] != st['target']:
                    notes.append('矢印のとおりに直せば大丈夫')
                sub = '※' + '　'.join(notes) if notes else LEGEND
            elif S['cur'] is None:
                sub = 'いまの盤面：まだ読めていません'
            else:
                sub = 'いまの盤面 %s　→　めざす盤面 %s' % (str(S['cur']).zfill(n), str(st['target']).zfill(n))
                if S['conf'] is not None and S['conf'] < 0.25:
                    sub += '　読み取りの自信 %.2f（低い）' % S['conf']
                if S['corrections'] and not S['done_at'] and S['cur'] != st['target']:
                    sub += '　矢印のとおりに直す'
        lines = [SHORT_LEGEND]
        if S['running'] and st and focus:
            grp = step_groups(S, st, n) if (S['cur'] is not None and not S['done_at']) else []
            lines = []
            if S['done_at'] and S.get('stamp_at'):
                now_text, now_col = '正解！　答え %s' % answer_text(p), 'ok'
                lines = ['つぎの問題へ進みます' if S['q'] + 1 < len(S['problems']) else 'これで全部の問題です']
            elif S['done_at']:
                now_text, now_col = 'できました ✓', 'ok'
            elif S['cur'] is None:
                now_text = '盤面を読んでいます…'
                lines = ['マーカー4枚が写るように置いてください']
            elif st['kind'] == 'clear' and clear_phase(S['cur'], n):
                now_text, now_col = CLEAR_TEXT[clear_phase(S['cur'], n)], 'out'
            elif not grp:
                now_text, now_col = 'できています\n手を離すと次へ進みます', 'ok'
            else:
                num, ms = grp[0]
                place, what, finger = group_text(ms, n)
                ds = {m[2] for m in ms}
                now_col = 'in' if ds == {'in'} else 'out' if ds == {'out'} else 'mix'
                now_text = '%s %s：%s' % (circled(num), place, what)
                if self.c['Showfingers']:
                    now_text += '\n　 %s' % finger
                if len(grp) > 1:
                    n2, ms2 = grp[1]
                    pl2, wh2, _ = group_text(ms2, n)
                    lines.append('つぎ　%s %s　%s' % (circled(n2), pl2, wh2))
                lines.append('このステップは，あと %d 手' % len(grp))
        elif S['running'] and st and st['kind'] == 'clear' and S['cur'] is not None and not S['done_at']:
            lines += [CLEAR_TEXT['tilt'], CLEAR_TEXT['slide']]
        elif S['running'] and st and S['cur'] is not None and not S['done_at']:
            mv = move_lines(step_groups(S, st, n), n) or ['いまの盤面は，このステップのめざす盤面です']
            lines += mv if len(mv) <= 4 else mv[:3] + ['…ほか %d 件（図と矢印を見てください）' % (len(mv) - 3)]
        elif not S['running']:
            lines = ['はじめに（桁数を変えたとき）',
                     '1　使う桁の両端の枠に，マーカーを4枚貼る',
                     '2　config.json の Columns を桁数にして再起動',
                     '3　盤面を %s にして，手を離して [c]' % ('0' * n if self.c['Calibpattern'] == 'zeros'
                                                    else ''.join('09'[i % 2] for i in range(n))),
                     '4　[g] で指導を始める']
        if S['running'] and self._simple():               # only the drawing tells what to do (2026-11-11)
            how, sub, now_text = '', '', ''
            lines = [SHORT_LEGEND]
        start_col, guide = self._start_guide(p, st)
        if guide:                                         # 四則演算: where to start, in blue, under the title
            if not self._simple():
                sub = how
            how = guide
        if flash and not S['running']:
            lines = lines[:4]
        drop = 40 if (S['running'] and self._fingermarks()) else 0    # room for the finger legend under the camera
        self.view = {
            'head': head, 'head_red': None, 'head_parts': self._head_parts(p, st, head),
            'title': flash or title, 'how': how, 'sub': sub, 'how_blue': bool(guide), 'start_col': start_col,
            'moves': '\n'.join(lines[:7]), 'moves_y': (510 if (S['running'] and focus and not self._simple()) else 398) + drop,
            'now': now_text, 'now_rgb': NOW_RGB[now_col], 'now_y': 398 + drop,
            'labels': self._labels(),
        }

    def _red_digit(self, p, st):
        """Red Digit (2026-11-23, switch Reddigit): the digit of the 2nd number that this step adds /
        subtracts, red in the problem line.  -> (text before it, the digit) or None.  TouchDesigner needed
        a second Text TOP for it; here the line is simply drawn in three pieces."""
        S = self.S
        if not (self.c.get('Reddigit') and S['running'] and S['phase'] != 'done' and p and st
                and st['kind'] in ('add', 'sub')):
            return None
        b = str(p['b'])
        i = len(b) - 1 - st['place']
        if not 0 <= i < len(b):
            return None
        before = '%d %s %s' % (p['a'], '+' if p['op'] == 'add' else '−', b[:i])   # as ptext writes it
        return before, b[i]

    def _start_guide(self, p, st):
        """Where a かけ算 / わり算 starts (2026-11-24, 「始まる桁の場所を少しわかりやすく」): (column, text) for the
        blue dashed box on the drawn abacus and the camera, and the blue line under the title; (None, '')
        for 足し算・引き算 and the ご破算 / first number.
          かけ算 (両落とし)  the column where this 九九's answer starts (its tens, '0' of '04' included):
                            (かけられる数の桁数 + かける数の桁数) columns from the right for the first one;
                            each next one is told from the 九九 before it in the row (1 column right), a
                            row's first one from the first one of the row before (1 column right)
          わり算            the answer's ones (わる数の桁数 + 2 columns from the right), where the left
                            index finger stays"""
        S = self.S
        if not (S['running'] and p and st and S['phase'] != 'done'):
            return None, ''
        n = self._n()
        if st.get('kuku_col') is not None:               # 両落とし: where this 九九's answer starts
            c = st['kuku_col']
            where = '右から %d けた目（%s）' % (n - c, PLACE1[n - 1 - c] + 'の位')
            if st.get('kuku_ref'):
                return c, '青い枠から入れる：%s＝ %s' % (where, st['kuku_ref'])
            return c, '青い枠から入れる：%s＝ %d 桁＋%d 桁' % (where, len(str(p['a'])), len(str(p['b'])))
        if st.get('ones_col') is not None:
            c = st['ones_col']
            return c, '青い枠が答えの一の位：右から %d けた目＝わる数 %d 桁＋2' % (n - c, len(str(p['b'])))
        return None, ''

    def _head_parts(self, p, st, head):
        """The problem line in pieces [(text, red?)] (switch Reddigit; 四則演算 2026-11-24).
          足し算・引き算  the digit of the 2nd number this step adds / subtracts (as _red_digit, v3)
          かけ算          払う: the digit of the かけられる数 taken away; 九九: that digit and the digit of
                          the かける数 it is multiplied by
          わり算          たてる: the head of the わる数 (what the answer's digit is found with);
                          引く: the digit of the わる数 that the たてた数 is multiplied by
        None: the line in one colour."""
        S = self.S
        if not (self.c.get('Reddigit') and S['running'] and S['phase'] != 'done' and p and st
                and st['kind'] in ('add', 'sub')):
            return None
        sa, sb = str(p['a']), str(p['b'])
        off_b = len(sa) + 3                                  # ptext: a, ' ', the sign, ' ', b
        red = set()
        role = st.get('role')
        if p['op'] in ('add', 'sub'):
            i = len(sb) - 1 - st['place']
            if not 0 <= i < len(sb):
                return None
            red.add(off_b + i)
        elif role == 'remove':
            red.add(st['ai'])
        elif role == 'product':
            red |= {st['ai'], off_b + st['bi']}
        elif role in ('quotient', 'subtract'):
            red.add(off_b + st.get('bi', 0))
        else:
            return None
        parts = []
        for k, ch in enumerate(head):
            r = k in red
            if parts and parts[-1][1] == r:
                parts[-1] = (parts[-1][0] + ch, r)
            else:
                parts.append((ch, r))
        return parts

    def _labels(self):
        """Japanese labels on the drawn abacus (place names, row names): (x, y of the text's bottom, text).
        The place names count from the answer's ones digit: the last column, except in a わり算, where
        the answer's ones is (digits of the わる数 + 1) columns left of it and the columns right of it
        (what is left of the わられる数, the remainder) have no name."""
        n = self._n()
        g = schema_geometry(n)
        p = self._problem() if self.S['running'] else None
        ones = answer_ones(p, n) if p else n - 1
        out = []
        for c in range(n):
            k = ones - c
            label = PLACE1[k] if 0 <= k < len(PLACE1) else ''
            out.append((g['xs'][c] - 11 * len(label), g['label_y'], label))
        if self.S['running']:
            out.append((6, g['now_y'], 'いま'))
            out.append((6, g['goal_y'], 'めざす'))
        return out
