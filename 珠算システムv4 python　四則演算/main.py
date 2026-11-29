"""珠算システムv4 (Python版・四則演算) - the AR abacus coach without TouchDesigner.

珠算システムv4 python　四則演算 (2026-11-25) = 珠算システムv3 python　四則演算 without the yellow box around the column
being worked on (config Stepbox = false).  Everything else is the same.

  run.bat                         start (settings: config.json).  run.bat passes options on:
  run.bat --snapshot 8            run 8 s without a window, save snapshot.png (and snapshot_detect.png)
  run.bat --start                 start the coaching at once
  run.bat --seconds 60            quit after 60 s
  run.bat --source clip.mp4       a video / image file instead of the camera
  run.bat --config other.json
(run.bat = uv run main.py with the Python environment in %LOCALAPPDATA%\\soroban_coach_v3\\venv, because
MediaPipe cannot load its models from a path with Japanese characters.)

Keys (in the window)
  g      start the coaching (5 problems)            m      skip this step
  r      stop the coaching; on the end screen: back to the start screen
  c      calibrate the layout (board at 0, hands away)
  d      show / hide the detector window (ROI, hand landmarks, HUD)
  t      Track mode: store the abacus as a template (only without markers)
  f      full screen on / off                       q, Esc quit
  o      (before the start) the operation: 足し算 -> 引き算 -> 足し算・引き算 -> かけ算 -> わり算 -> 四則まぜる
  1..9   (before the start) the problems' numbers get this many digits (足し算・引き算: both, at most
         Columns - 1; かけ算: the かけられる数; わり算: the わられる数)
  [ / ]  (before the start) the かける数 / わる数 one digit fewer / more (also , and .)
  + / -  (before the start) one problem more / fewer
  s      (before the start) 毎回ちがう問題 (a new set at each start) <-> 毎回同じ問題 (the Seed's set)
  These are written into config.json (Operation, Operanddigits, Muldigits_a/_b, Divdigits_a/_b, Problems,
  Randomproblems), so they stay for the next start.

珠算システムv3 python　四則演算 (2026-11-24): the 4-operation version.  かけ算 is taught by 両落とし (only the
九九 answers on the board, from the head digits), わり算 as in 文部科学省「参考資料２ 珠算編」 - see
soroban/coach_plan.py (plan_mul, plan_div) and README.md.
"""
import argparse
import os
import sys
import time

os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS', '0')   # Media Foundation opens the camera in ~1 s
import cv2
import numpy as np

from soroban import config as config_mod
from soroban import path
from soroban.camera import Camera
from soroban.coach import Coach
from soroban.detector import Detector
from soroban.fingers import Fingers
from soroban.render import render


def main():
    ap = argparse.ArgumentParser(description='珠算システムv4 (Python版・四則演算)')
    ap.add_argument('--config', default=None, help='settings file (default: config.json next to main.py)')
    ap.add_argument('--snapshot', type=float, default=0.0, help='run this many seconds without a window, save snapshot.png')
    ap.add_argument('--source', default=None, help='camera index or a video / image file (overrides config.json)')
    ap.add_argument('--start', action='store_true', help='start the coaching at once (as if g was pressed)')
    ap.add_argument('--seconds', type=float, default=0.0, help='with the window: quit after this many seconds')
    args = ap.parse_args()

    cfg = config_mod.load(args.config)
    if args.source is not None:
        cfg['camera']['Source'] = int(args.source) if args.source.isdigit() else args.source
    print('[soroban] settings:', cfg['_file'])
    cam = Camera(cfg)
    from soroban.hands import Hands                      # mediapipe loads slowly
    hands = Hands(cfg)
    det = Detector(cfg)
    co = Coach(cfg, det)
    det.on_complete = co.on_complete
    F = Fingers(cfg)
    if args.start:
        co.start()

    win = cfg['window']['Title']
    show = args.snapshot <= 0
    det_win = 'detector (ROI / hands / HUD)'
    det_on = False
    full = bool(cfg['window'].get('Fullscreen', False))
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        sc = float(cfg['window'].get('Scale', 1.0))
        cv2.resizeWindow(win, int(1280 * sc), int(720 * sc))
        if full:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    t_start = time.time()
    t_end = t_start + args.snapshot if args.snapshot > 0 else None
    last_no = -1
    fps_t, fps_n, fps = time.time(), 0, 0.0
    img = None
    frame = None
    last_render = 0.0
    try:
        while True:
            frame_new, no = cam.read()
            new = frame_new is not None and no != last_no
            if new:
                last_no = no
                frame = frame_new
                found = hands.find(frame)
                det.process(frame, found)
                fps_n += 1
                if time.time() - fps_t >= 1.0:
                    fps, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0
            if new or time.time() - last_render >= 0.1:       # draw with every camera frame (10 / s without one)
                co.tick()
                img = render(frame, co, F, cam.error)
                last_render = time.time()
                if show:
                    cv2.imshow(win, img)
                    if det_on and frame is not None:
                        dimg = det.draw_overlay(frame)
                        cv2.putText(dimg, '%.0f fps' % fps, (1180, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        cv2.imshow(det_win, dimg)
            if show:
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27) or (args.seconds > 0 and time.time() - t_start >= args.seconds):
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if k == ord('g'):
                    co.start()
                elif k == ord('m'):
                    co.skip()
                elif k == ord('r'):
                    co.reset()
                elif k == ord('c'):
                    co.calibrate()
                elif k == ord('t'):
                    det.calibrate_track()
                elif k == ord('d'):
                    det_on = not det_on
                    if det_on:
                        cv2.namedWindow(det_win, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(det_win, 960, 540)
                    else:
                        cv2.destroyWindow(det_win)
                elif k == ord('f'):
                    full = not full
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
                elif ord('1') <= k <= ord('9'):                  # before the start: digits of the problems
                    co.set_operand_digits(k - ord('0'))
                elif k in (ord('+'), ord(';'), ord('=')):        # + is Shift+; on a Japanese keyboard
                    co.change_problems(+1)
                elif k == ord('-'):
                    co.change_problems(-1)
                elif k == ord('s'):                              # before the start: 毎回ちがう問題 <-> 毎回同じ問題
                    co.toggle_random()
                elif k == ord('o'):                              # before the start: + − ± × ÷ 四則
                    co.cycle_operation()
                elif k in (ord('['), ord(',')):                  # before the start: かける数 / わる数 one digit fewer
                    co.change_second_digits(-1)
                elif k in (ord(']'), ord('.')):                  # ... one digit more
                    co.change_second_digits(+1)
            else:
                if time.time() >= t_end:
                    break
                time.sleep(0.005)
    finally:
        if t_end is not None and img is not None:
            out = path('snapshot.png')
            cv2.imencode('.png', img)[1].tofile(out)
            if frame is not None:
                cv2.imencode('.png', det.draw_overlay(frame))[1].tofile(path('snapshot_detect.png'))
            print('[soroban] saved %s  (%.0f fps, camera: %s, markers %s, board %s, reading %s)' % (
                out, fps, cam.error or 'ok', det.pose.get('nwanted'), 'found' if det.pose.get('H_b2i') is not None else 'LOST',
                (det.pose.get('reading') or {}).get('value')))
        if co.running():
            co.reset()
        cam.close()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
