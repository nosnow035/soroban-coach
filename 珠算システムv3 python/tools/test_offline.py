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
print('\nscreens in', OUT)
print('session log in', os.path.dirname(log))
print('ALL OK' if not fails else '%d FAILED' % len(fails))
sys.exit(1 if fails else 0)
