"""Offline check of the Python version, without the camera or the abacus.

  uv run tools/test_offline.py [out_dir]

1. pipeline: a real 7-digit board photo (tools/samples, from the dataset of 2026-11-18) is put into a
   synthetic 1280x720 camera picture with ArUco markers 0-3 at its corners.  The detector must find the
   board, the CNN must read the number in the file name, and the completion state machine must fire
   when a fake hand leaves the ROI.
2. coaching: readings are fed to the coach for one whole problem (ご破算 -> a を置く -> b の各桁), with a
   wrong board on the way; every step must finish and the last one must give the 正解 stamp.
3. screens: PNGs of the screen at several moments, for looking at.
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from soroban import abacus_lib, coach as coach_mod, coach_plan, config  # noqa: E402
from soroban.coach import Coach                                         # noqa: E402
from soroban.detector import Detector                                   # noqa: E402
from soroban.fingers import Fingers                                     # noqa: E402
from soroban.render import render                                       # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'tools', 'test_out')
os.makedirs(OUT, exist_ok=True)
fails = []


def check(ok, what):
    print(('ok    ' if ok else 'FAIL  ') + what)
    if not ok:
        fails.append(what)


def frame_with_board(board, x0=220, y0=120, mk=70):
    """A camera picture: the board photo (board units = the quad) with the four markers in its corners."""
    h, w = board.shape[:2]
    img = np.full((720, 1280, 3), (70, 78, 86), np.uint8)
    img[y0:y0 + h, x0:x0 + w] = board
    d = abacus_lib.aruco_dict('DICT_4X4_50')
    spots = ((x0, y0), (x0 + w - mk, y0), (x0 + w - mk, y0 + h - mk), (x0, y0 + h - mk))
    for mid, (mx, my) in zip((0, 1, 2, 3), spots):
        m = cv2.aruco.generateImageMarker(d, mid, mk - 10)
        img[my:my + mk, mx:mx + mk] = 255
        img[my + 5:my + mk - 5, mx + 5:mx + mk - 5] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return img


def save(name, img):
    cv2.imencode('.png', img)[1].tofile(os.path.join(OUT, name))


cfg = config.load(os.path.join(HERE, 'config.json'))
cfg['coach']['Outdir'] = os.path.join(OUT, 'coach')     # the test's session logs stay out of coach/
cfg['coach']['Randomproblems'] = False                   # the Seed's set, whatever config.json says (part 5 tests random)
det = Detector(cfg)
co = Coach(cfg, det)
F = Fingers(cfg)

# ---- 1. pipeline -----------------------------------------------------------------------------------
samples = sorted(glob.glob(os.path.join(HERE, 'tools', 'samples', '*.png')))
check(len(samples) > 0, 'sample boards found')
for p in samples:
    want = os.path.splitext(os.path.basename(p))[0].split('_')[-1]
    board = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    frame = frame_with_board(board)
    det.reset()
    det.last_read = 0.0
    for _ in range(3):
        det.process(frame, [])
    rd = det.pose.get('reading') or {}
    check(det.pose.get('nwanted') == 4, '%s: 4 markers found (%s)' % (want, det.pose.get('nwanted')))
    check(rd.get('value') == want, '%s: CNN reads %s (conf %s, %s)' % (want, rd.get('value'), rd.get('conf_raw'),
                                                                      rd.get('columns_from')))
save('pipeline_detect.png', det.draw_overlay(frame))

# completion: a hand (21 landmarks) inside the ROI, then gone for longer than Completems
hand_in = np.tile([[0.45, 0.45]], (21, 1)) + np.random.RandomState(0).uniform(-0.03, 0.03, (21, 2))
det.reset()
user_ms = det.d['Completems']
det.d['Completems'] = 500.0                              # the timing below is for 500 ms, whatever config.json says
fired = []
det.on_complete = lambda info: fired.append(info)
det.process(frame, [])
det.process(frame, [hand_in])
check(det.state['state'] == 1, 'hand on the board -> OPERATING')
det.process(frame, [])
check(det.state['state'] == 2, 'hand gone -> CANDIDATE')
time.sleep(0.25)
det.process(frame, [])
check(not fired, 'no completion before %d ms' % det.d['Completems'])
time.sleep(0.30)
det.process(frame, [])
check(len(fired) == 1 and fired[0]['value'] == want, 'COMPLETE after %d ms, value %s' % (
    fired[0]['absence_ms'] if fired else -1, fired[0]['value'] if fired else None))
det.on_complete = None
det.d['Completems'] = user_ms

# ---- 2. coaching -----------------------------------------------------------------------------------
coach_mod.DONE_S, coach_mod.STAMP_S = 0.05, 30.0         # steps faster than on screen; the stamp stays until checked
n = det.digits


def feed(value, conf=0.95):
    """A reading as the detector makes it, then one tick of the coach (twice: the guard settles first)."""
    for _ in range(2):
        det.pose.update(reading={'value': str(value).zfill(n), 'conf': [conf] * n, 'conf_raw': [conf] * n,
                                 'time': time.time(), 'xs': None, 'pitch': None, 'rows': None},
                        inside=0, nwanted=4)
        co.tick()
        time.sleep(coach_plan.GUARD_SETTLE + 0.02)


co.c['Operation'] = 'add'                                 # this part is about 足し算, whatever config.json says
co.start()
p = co._problem()
steps = co.S['steps']
check(co.running() and len(steps) >= 3, 'coaching started: %s (%d steps)' % (coach_mod.ptext(p), len(steps)))
board = cv2.imdecode(np.fromfile(samples[0], np.uint8), cv2.IMREAD_COLOR)
frame = frame_with_board(board)
det.process(frame, [])
feed(1517427)                                              # an abacus left with some number: ご破算 first
save('coach_1_clear.png', render(frame, co, F))
feed(0)
co.tick()
time.sleep(0.1)
co.tick()
check(co.S['si'] == 1, 'ご破算 done -> step 2 (%s)' % co.step()['title'])
feed(p['a'])
time.sleep(0.1)
co.tick()
check(co.S['si'] == 2, 'a placed -> step 3 (%s)' % co.step()['title'])
save('coach_2_add.png', render(frame, co, F))


def yellow(img):
    """Pixels of the step box's yellow (STEP_COL), in the drawn abacus and the camera panel only."""
    hsv = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (22, 150, 200), (34, 255, 255)) > 0
    m[430:] = False                                        # the rows of digits and the texts below are left out
    return m


# v4 (2026-11-25): no yellow box around the column being worked on (config Stepbox)
co.c['Stepbox'] = False
img_off = render(frame, co, F)
co.c['Stepbox'] = True
img_on = render(frame, co, F)
co.c['Stepbox'] = cfg['coach'].get('Stepbox', False)
save('coach_2_add_stepbox_on.png', img_on)
diff = np.any(img_on != img_off, axis=2)
y_on, y_off = yellow(img_on), yellow(img_off)
check(diff.any() and y_on.sum() > 1000 and y_off.sum() == 0,     # the box's faint 10 % tint changes more pixels
      'Stepbox false: no yellow box (yellow pixels %d; with Stepbox true %d)' % (y_off.sum(), y_on.sum()))
wrong = co.step()['target'] + 10 ** (co.step()['place'])  # one too many in this column
feed(wrong)
check(co.S['corrections'] == 1, 'a wrong board is counted (off_path)')
save('coach_3_wrong.png', render(frame, co, F))
for k in range(co.S['si'], len(steps)):
    if k == len(steps) - 1:
        save('coach_4_last_step.png', render(frame, co, F))
    feed(steps[k]['target'])
    if k < len(steps) - 1:
        time.sleep(0.1)
        co.tick()
check(bool(co.S.get('stamp_at')), 'last step -> 正解 stamp')
time.sleep(0.4)
save('coach_5_stamp.png', render(frame, co, F))
coach_mod.STAMP_S = 0.0
co.tick()
check(co.S['q'] == 1, 'next problem: %s' % coach_mod.ptext(co._problem()))
log = os.path.join(co.S['dir'], 'log.csv')
rows = open(log, encoding='utf-8-sig').read().splitlines()
check(any(',correct,' in r for r in rows) and any(',off_path,' in r for r in rows), 'log.csv has correct and off_path rows')
check(os.path.exists(os.path.join(co.S['dir'], 'events.csv')), 'events.csv written')
co.reset()
save('coach_0_idle.png', render(frame, co, F))

# ---- 4. 四則演算: the keys, a かけ算 and a わり算 played through ------------------------------------------
import json  # noqa: E402
import shutil  # noqa: E402
cfg_file = os.path.join(OUT, 'config_4ops.json')       # the keys write into this copy, not into config.json
shutil.copy(os.path.join(HERE, 'config.json'), cfg_file)
cfg4 = config.load(cfg_file)
cfg4['coach']['Outdir'] = os.path.join(OUT, 'coach')
cfg4['coach']['Randomproblems'] = False
det4 = Detector(cfg4)
co4 = Coach(cfg4, det4)
n4 = det4.digits


def saved():
    with open(cfg_file, encoding='utf-8-sig') as f:
        return json.load(f)['coach']


while co4._op() != 'mul':
    co4.cycle_operation()
check(saved()['Operation'] == 'mul', 'key o: かけ算, saved as "mul"')
co4.change_second_digits(-3)
co4.set_operand_digits(9)
check(co4._mul_digits(n4) == (n4 - 1, 1) and saved()['Muldigits_a'] == n4 - 1,
      'keys [ and 9 in かけ算 (両落とし): %d 桁 × 1 桁 at most (%s)' % (n4 - 1, co4._mul_digits(n4)))
co4.set_operand_digits(2)
co4.change_second_digits(+1)
check(co4._mul_digits(n4) == (2, 2) and saved()['Muldigits_b'] == 2, 'keys 2 and ]: かけ算 2 桁 × 2 桁')
save('coach4_0_idle_mul.png', render(frame, co4, F))
co4.change_second_digits(-1)
co4.cycle_operation()
check(co4._op() == 'div' and saved()['Operation'] == 'div', 'key o again: わり算')
co4.set_operand_digits(3)
check(co4._div_digits(n4) == (3, 1), 'key 3 in わり算: 3 桁 ÷ 1 桁')
save('coach4_0_idle_div.png', render(frame, co4, F))
co4.cycle_operation()
save('coach4_0_idle_all.png', render(frame, co4, F))
co4.cycle_operation()
co4.cycle_operation()
check(co4._op() == 'sub', 'key o goes round: 四則まぜる -> 足し算 -> 引き算')
check(saved()['Operanddigits'] == cfg4['coach']['Operanddigits'], 'the 足し算 digits are kept')


def feed4(value, conf=0.95):
    for _ in range(2):
        det4.pose.update(reading={'value': str(value).zfill(n4), 'conf': [conf] * n4, 'conf_raw': [conf] * n4,
                                  'time': time.time(), 'xs': None, 'pitch': None, 'rows': None},
                         inside=0, nwanted=4)
        co4.tick()
        time.sleep(coach_plan.GUARD_SETTLE + 0.02)


def play_through(op, name, shot_role, fixed=None):
    """Start a session of op and play its first problem (or the problem `fixed`) through, as a learner who
    does each step; before each step the board as the step begins is shown again (it must not count as
    done)."""
    co4.c['Operation'] = op
    co4.start()
    if fixed:
        co4.S['problems'][0] = fixed
        co4.S['steps'] = coach_plan.plan(fixed, n4)
    p = co4._problem()
    steps = co4.S['steps']
    check(p['op'] == op and co4.running(), '%s: %s = %s (%d steps)' % (name, coach_mod.ptext(p),
                                                                     coach_plan.answer_text(p), len(steps)))
    det4.process(frame, [])
    shot = False
    for k in range(len(steps)):
        if k > 0:
            time.sleep(0.1)
            co4.tick()
        if co4.S['si'] != k:
            check(False, '%s: at step %d (%s), not %d' % (name, co4.S['si'] + 1, co4.step()['title'], k + 1))
            return
        if k > 0:
            feed4(steps[k - 1]['target'])              # the board as the step begins: not done yet
            if co4.S['done_at'] or co4.S['si'] != k:
                check(False, '%s: step %d taken as done before anything moved' % (name, k + 1))
                return
        if not shot and steps[k].get('role') == shot_role:
            save('coach4_%s_%s_step.png' % (op, len(str(p['b']))), render(frame, co4, F))
            parts = co4.view.get('head_parts') or []
            check(any(r for _, r in parts), '%s: step "%s", red in the problem line: %s' % (
                name, steps[k]['title'], [s for s, r in parts if r]))
            shot = True
        feed4(steps[k]['target'])
    check(bool(co4.S.get('stamp_at')), '%s: every step done in order -> 正解 stamp' % name)
    time.sleep(0.4)
    save('coach4_%s_%s_stamp.png' % (op, len(str(p['b']))), render(frame, co4, F))
    co4.reset()


coach_mod.STAMP_S = 30.0
co4.c.update(Muldigits_a=2, Muldigits_b=1, Divdigits_a=3, Divdigits_b=1, Seed=3)
play_through('mul', 'かけ算 2×1', 'product')
co4.c.update(Muldigits_a=2, Muldigits_b=2)
play_through('mul', 'かけ算 2×2', 'product')
play_through('div', 'わり算 3÷1', 'subtract')
co4.c.update(Divdigits_a=3, Divdigits_b=2)
play_through('div', 'わり算 3÷2', 'quotient')
co4.c.update(Muldigits_a=1, Muldigits_b=1)
play_through('mul', 'かけ算 1×1', 'product')
co4.c.update(Muldigits_a=4, Muldigits_b=3)
play_through('mul', 'かけ算 4×3 (両落とし, 7 columns)', 'product')
play_through('mul', 'かけ算 27×82 (the user\'s problem; B: 2×8, 7×8, 2×2, 7×2)', 'product',
             {'a': 27, 'b': 82, 'op': 'mul', 'ans': 2214, 'method': 'ryoootoshi', 'order': 'kakeru'})
play_through('div', 'わり算 102÷2 (a board comes again)', 'quotient', {'a': 102, 'b': 2, 'op': 'div', 'ans': 51, 'rem': 0})

# ---- 5. 毎回ちがう問題 (key s, config Randomproblems; 2026-11-25) ------------------------------------------
from soroban import text as text_mod  # noqa: E402
OPS_ALL = coach_plan.OPERATIONS
co4.c.update(Operation='all', Operanddigits=3, Muldigits_a=2, Muldigits_b=1, Divdigits_a=3, Divdigits_b=1, Problems=5)
co4.start()
fixed1 = list(co4.S['problems'])
co4.reset()
co4.start()
fixed2, flag = list(co4.S['problems']), co4.S.get('random')
co4.reset()
check(fixed1 == fixed2 and flag is False, '毎回同じ: two starts give the same set (Seed %d)' % co4.c['Seed'])
co4.toggle_random()
check(co4._random() and saved()['Randomproblems'] is True, 'key s: 毎回ちがう問題, saved as true')
check('毎回ちがう問題' in co4.view.get('title', '') or '毎回ちがう問題' in co4.view.get('how', ''),
      'key s: the screen says so (%s)' % co4.view.get('title'))
co4._show()
idle = co4.view
check(idle.get('how', '').startswith('毎回ちがう：') and '[s]' in idle.get('sub', ''),
      'idle screen: "%s" / "%s"' % (idle.get('how'), idle.get('sub')))
for op in OPS_ALL:
    for rnd, rem, probs in ((True, True, 99), (False, True, 99), (True, False, 5)):
        co4.c.update(Operation=op, Randomproblems=rnd, Remainder=rem, Problems=probs)
        co4._show()
        wh, ws = text_mod.width(co4.view.get('how', ''), 25), text_mod.width(co4.view.get('sub', ''), 21)
        if wh > 1240 or ws > 1240 or (rnd, rem, probs) == (True, True, 99):
            check(wh <= 1240 and ws <= 1240, 'idle lines fit (%s, %s, %d 問%s): %d / %d px of 1240  "%s"' % (
                op, co4.problem_kind_text(), probs, '、あまりあり' if rem else '', wh, ws, co4.view.get('how')))
co4.c.update(Operation='all', Randomproblems=True, Remainder=False, Problems=5)
save('coach5_idle_random.png', render(frame, co4, F))
sets = []
for _ in range(3):
    co4.start()
    S4 = co4.S
    with open(os.path.join(S4['dir'], 'session.json'), encoding='utf-8') as f:
        js = json.load(f)
    sets.append((S4['seed'], [(q['op'], q['a'], q['b']) for q in S4['problems']]))
    check(js['random_problems'] is True and js['seed'] == S4['seed'] and js['problems'] == S4['problems'],
          '毎回ちがう問題: seed %d in session.json, %s' % (S4['seed'], ', '.join(coach_mod.ptext(q) for q in S4['problems'])))
    check(all(coach_plan.sound_problem(q, n4) for q in S4['problems']) and
          sorted({q['op'] for q in S4['problems']}) == ['add', 'div', 'mul', 'sub'],
          '  every problem can be coached on %d columns; all four operations are in the set' % n4)
    again = coach_plan.random_problems(5, S4['seed'], 'all', n4, 3, (2, 1), (3, 1))
    check(again == S4['problems'], '  the seed makes the same set again')
    time.sleep(1.1)                                          # a new session folder (named by the second)
    co4.reset()
check(len({tuple(s) for _, s in sets}) == 3, 'three starts: three different sets')
play_through('add', '毎回ちがう問題: 足し算 3 桁 played through', 'add')
co4.toggle_random()
check(not co4._random() and saved()['Randomproblems'] is False, 'key s again: 毎回同じ, saved as false')

# ---- 6. the end screen: key r goes back to the start screen (2026-11-25; no automatic return) -----------


def finish_all():
    """Start a session and end it as if the last step of the last problem was just done."""
    co4.start()
    co4.S['q'], co4.S['si'] = len(co4.S['problems']) - 1, len(co4.S['steps']) - 1
    co4._next_step()


co4.c.update(Operation='add', Problems=2)
finish_all()
v = co4.view
check(co4.S['phase'] == 'done' and v.get('sub') == '[r] で最初の画面へ',
      'end screen: "%s" / "%s" / "%s"' % (v.get('title'), v.get('how'), v.get('sub')))
save('coach6_done.png', render(frame, co4, F))
time.sleep(0.2)
co4.tick()
check(co4.S['phase'] == 'done', 'the end screen stays until a key')
co4.reset()                                                # key r
check(co4.S['phase'] == 'idle' and co4.view.get('title') == '[g] で始めます',
      'key r on the end screen: back to the start screen ("%s" / "%s")' % (co4.view.get('title'), co4.view.get('how')))

# ---- 7. ご破算 first: the board left from the problem before finishes nothing (v4, 2026-11-25) -----------
# The user's runs: 5 + 1 = 6, then 6 + 8 took 'a を置く' as done at once (skip_ahead to step 2), and
# 7 + 5 = 12, then 8 + 4 was taken as 正解 without a bead moved.


def step_to(v):
    """The learner makes the board v; then the ✓ passes and the next step begins."""
    feed4(v)
    time.sleep(0.1)
    co4.tick()


co4.c.update(Operation='add', Problems=3, Randomproblems=False)
co4.start()
co4.S['problems'] = [{'a': 5, 'b': 1, 'op': 'add', 'ans': 6}, {'a': 6, 'b': 8, 'op': 'add', 'ans': 14},
                     {'a': 8, 'b': 6, 'op': 'add', 'ans': 14}]
co4.S['steps'] = coach_plan.plan(co4.S['problems'][0], n4)
det4.process(frame, [])
step_to(0)
step_to(5)
feed4(6)
check(bool(co4.S.get('stamp_at')), 'ご破算 first: 5 + 1 = 6 played through (正解)')
co4._next_step()                                           # the stamp is over: the next problem
check(co4.S['q'] == 1 and co4.step()['kind'] == 'clear', 'next problem 6 + 8 begins with ご破算')
corr = co4.S['corrections']
feed4(6)                                                   # the answer 6 is still on the board (= a of 6 + 8)
check(co4.S['si'] == 0 and not co4.S['done_at'],
      'board 6 left from before (= 6 + 8 の a): ご破算 not taken as done, nothing skipped (step %d)' % (co4.S['si'] + 1))
check(co4.S['corrections'] == corr, 'the board left from before is not counted as a mistake')
step_to(0)
check(co4.S['si'] == 1 and co4.step()['kind'] == 'set', 'board 0: ご破算 done -> "a を置く"')
step_to(6)
feed4(14)
check(bool(co4.S.get('stamp_at')), '6 + 8 = 14 played through (正解)')
co4._next_step()
feed4(14)                                                  # 14 is also the answer of 8 + 6
check(co4.S['q'] == 2 and co4.S['si'] == 0 and not co4.S['done_at'] and not co4.S.get('stamp_at'),
      'board 14 left from before (= the answer of 8 + 6): not taken as 正解')
step_to(0)
check(co4.S['si'] == 1, 'board 0: ご破算 done')
with open(os.path.join(co4.S['dir'], 'log.csv'), encoding='utf-8-sig') as f:
    rows = f.read()
check('skip_ahead' not in rows, 'no skip_ahead in the log')
co4.reset()
print('\nscreens in', OUT)
print('session log in', os.path.dirname(log))
print('ALL OK' if not fails else '%d FAILED' % len(fails))
sys.exit(1 if fails else 0)
