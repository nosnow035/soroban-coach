"""Operation-completion detection (Yoshimura & Matsuda, IPSJ 2026, Sec.4) and the board reading.
Ported from 珠算システムv3's abacus_detect: board_detect (DAT board_detect_callbacks), hand_state
(hand_state_callbacks), abacus_lib.read_board / calibrate / log_event and the overlay.

  board  : the four AR markers -> board quad -> homography -> ROI (with 0.18W on the ones side)
  hands  : landmarks inside the ROI -> state machine (Fig.3)
             hand in ROI                         -> OPERATING
             hand gone                           -> CANDIDATE (timer starts)
             hand back while CANDIDATE           -> OPERATING (timer discarded)
             CANDIDATE held for Completems       -> COMPLETE, read the board, back to IDLE
  reading: the board rectified to 120 px per digit x 480, read by the slot CNN (bead_reader as the
           cross-check), at every completion and every Readevery_s while no hand is over the board.
"""
import csv
import os
import time

import cv2
import numpy as np

from . import abacus_lib as L
from . import bead_reader, slot_reader

IDLE, OPERATING, CANDIDATE = 0, 1, 2
STATE_NAMES = {IDLE: 'idle', OPERATING: 'operating', CANDIDATE: 'candidate'}
CALIBRATE_WAIT_S = 30.0
EVENT_ROWS = 300                 # the TouchDesigner event_log kept 300 rows; here every row also goes to events.csv


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.d = cfg['detect']
        self.digits = max(1, int(cfg['coach']['Columns']))
        self.pose = {}
        self.state = self._blank()
        self.ref = None                          # Track mode: the stored template
        self.calib_wait = None
        self.events = []                         # [time, event, detail, ms, frame]
        self.event_file = None                   # coach.py points this at the session folder
        self.frame_no = 0
        self.on_complete = None                  # callback(info)
        self.reader_error = None
        self.last_read = 0.0
        self.gray = None
        self.frame = None

    # ---- settings -------------------------------------------------------------------------------
    def par(self, name):
        return self.d[name]

    def ids(self):
        try:
            v = [int(x) for x in str(self.d['Markerids']).replace(' ', '').split(',') if x != '']
        except ValueError:
            v = []
        return (v + [0, 1, 2, 3])[:4]

    def model_paths(self):
        return slot_reader.abspath(self.d['Cnnmodel']), slot_reader.abspath(self.d['Readergeometry'])

    @staticmethod
    def _blank():
        now = time.monotonic()
        return {'state': IDLE, 'last_seen': now, 'prev_now': now, 'count': 0, 'complete': 0.0,
                'last_complete_ms': 0.0}

    def reset(self):
        self.state = self._blank()
        self.pose = {}

    # ---- the event log (TouchDesigner: event_log DAT) --------------------------------------------
    def log_event(self, event, detail='', ms=''):
        stamp = time.strftime('%H:%M:%S') + '.%03d' % int((time.time() % 1.0) * 1000)
        row = [stamp, event, detail, ms, self.frame_no]
        self.events.append(row)
        del self.events[:-EVENT_ROWS]
        if self.event_file:
            new = not os.path.exists(self.event_file)
            try:
                with open(self.event_file, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(['time', 'event', 'detail', 'ms', 'frame'])
                    w.writerow(row)
            except OSError:
                pass

    # ---- one frame --------------------------------------------------------------------------------
    def process(self, frame, hands):
        """frame: BGR uint8 (1280x720), hands: list of (21,2) landmarks.  Updates self.pose / self.state."""
        self.frame_no += 1
        self.frame = frame
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.pose['hands'] = hands
        if not self.d['Active']:
            return
        self._board()
        self._hand_state(hands)
        if self.calib_wait is not None:                    # a Calibrate (Track mode) waiting for hands to leave
            if time.time() > self.calib_wait:
                self.calib_wait = None
                self.log_event('calibrate', 'gave up (hands never left)')
            else:
                self.try_calibrate()

    def _board(self):
        """board_detect_callbacks.onCook"""
        pose = self.pose
        now = time.monotonic()
        mode = self.d['Boardmode']
        raw = None
        attempted = False
        nmarkers = int(pose.get('nmarkers', 0))
        pose['status'] = ''
        if mode == 'manual':
            attempted = True
            raw = L.manual_quad(self.d['Manualposx'], self.d['Manualposy'], self.d['Manualsizew'],
                                self.d['Manualsizeh'], self.d['Manualrot'])
            nmarkers = 0
        elif mode == 'track':
            nmarkers = 0
            ref = self.ref
            if ref is None:
                pose['status'] = 'not calibrated - press t'
                pose['quad'] = None
            elif (self.gray.shape[1], self.gray.shape[0]) != tuple(ref['size']):
                pose['status'] = 'detection size changed - press t'
                pose['quad'] = None
            else:
                h, w = self.gray.shape[:2]
                ok, cc, M, qpx = L.track_step(self.gray, ref, L.make_hand_mask(h, w, pose.get('hands', [])),
                                              float(self.d['Trackmincc']), float(self.d['Trackjump']))
                pose['track_cc'] = cc
                if cc >= 0.0:
                    attempted = True
                    if ok:
                        ref['M'] = M
                        raw = qpx / np.array([w, h])
                        if pose.get('track_rejected'):
                            self.log_event('track', 'recovered')
                        pose['track_rejected'] = False
                    elif not pose.get('track_rejected'):
                        pose['track_rejected'] = True
                        self.log_event('track', 'REJECTED cc=%.2f' % cc)
        else:                                              # aruco, on the full-size picture (Arucores = full)
            attempted = True
            found = L.detect_markers(self.gray, self.d['Markerdict'])
            nmarkers = len(found)
            pose['nwanted'] = sum(1 for i in self.ids() if i in found)     # the coach's guard asks this
            h, w = self.gray.shape[:2]
            raw = L.board_quad(found, self.ids(), h, w)

        if raw is not None:
            pose['raw'] = raw
            quad = L.apply_board_adjust(raw, self.d['Boardoffsetx'], self.d['Boardoffsety'],
                                        self.d['Boardscalex'], self.d['Boardscaley'])
            if quad is not None:
                pose['quad'] = quad
                pose['seen_at'] = now
        pose['nmarkers'] = nmarkers
        quad = pose.get('quad')
        valid = quad is not None and now - pose.get('seen_at', -1e9) <= float(self.d['Hold_s'])
        pose['valid'] = valid
        rect = L.roi_rect_board(self.d['Marginleft'], self.d['Marginright'], self.d['Margintop'], self.d['Marginbottom'])
        pose['rect'] = rect
        if valid:
            H = L.homography_board_to_image(quad)
            pose['H_b2i'] = H
            pose['H_i2b'] = L.invert(H)
            pose['roi'] = L.roi_quad(H, rect) if H is not None else None
        else:
            pose['H_b2i'] = pose['H_i2b'] = pose['roi'] = None

        # periodic reading for the display / the coach, only while no hand is over the board
        if (valid and pose.get('H_b2i') is not None and self.d['Readvalue']
                and time.time() - self.last_read >= float(self.d['Readevery_s'])
                and int(pose.get('inside', 0)) == 0):
            self.last_read = time.time()
            try:
                res = self.read_board()
            except Exception as e:
                res = None
                print('[abacus] read_board failed: %s' % e)
            if res is not None:
                res.pop('board', None)
                pose['reading'] = res

    def _hand_state(self, hands):
        """hand_state_callbacks.onCook"""
        pose, S = self.pose, self.state
        now = time.monotonic()
        dt = now - S['prev_now']
        if dt < 0.0 or dt > 2.0:                           # a long pause: start over, keep the count
            count = S['count']
            S = self.state = self._blank()
            S['count'] = count
            dt = 0.0
        S['prev_now'] = now
        S['complete'] = 0.0
        H_i2b = pose.get('H_i2b')
        rect = pose.get('rect', (0.0, 0.0, 1.0, 1.0))
        board_ok = H_i2b is not None
        inside = 0
        for pts in hands:
            n, _ = L.points_in_roi(H_i2b, pts, rect)
            inside += n
        pose['inside'] = inside
        present = board_ok and inside >= int(self.d['Minpoints'])
        S['present'] = present
        prev_state = S['state']
        if not board_ok:
            S['last_seen'] += dt                           # no ROI, no judgement: freeze the timer
        elif present:
            if S['state'] == CANDIDATE:
                S['dropout_ms'] = (now - S['last_seen']) * 1000.0
            S['state'] = OPERATING
            S['last_seen'] = now
        elif S['state'] == OPERATING:
            S['state'] = CANDIDATE
        elif S['state'] == CANDIDATE:
            elapsed_ms = (now - S['last_seen']) * 1000.0
            if elapsed_ms >= float(self.d['Completems']):
                S['state'] = IDLE
                S['count'] += 1
                S['complete'] = 1.0
                S['complete_at'] = time.time()
                S['last_complete_ms'] = elapsed_ms
                reading = None
                if self.d['Readvalue']:
                    try:
                        reading = self.read_board()
                    except Exception as e:
                        print('[abacus] read_board failed: %s' % e)
                if reading is not None:
                    reading.pop('board', None)
                    pose['reading'] = reading
                value = reading['value'] if reading else None
                self.log_event('COMPLETE', '#%d %s' % (S['count'], value or ''), '%.0f' % elapsed_ms)
                if self.on_complete:
                    self.on_complete({'count': S['count'], 'absence_ms': elapsed_ms, 'frame': self.frame_no,
                                      'value': value, 'digits': reading['digits'] if reading else None,
                                      'value_conf': min(reading['conf']) if reading and reading.get('conf') else None})
        if board_ok != S.get('board_ok'):
            if S.get('board_ok') is not None:
                self.log_event('board', 'found' if board_ok else 'LOST')
            S['board_ok'] = board_ok
        if S['state'] != prev_state:
            back = (prev_state == CANDIDATE and S['state'] == OPERATING)
            self.log_event('state', '%s -> %s' % (STATE_NAMES[prev_state], STATE_NAMES[S['state']]),
                           '%.0f' % S.get('dropout_ms', 0.0) if back else '')
        S['absence_ms'] = 0.0 if S['state'] == OPERATING else (now - S['last_seen']) * 1000.0

    # ---- reading the board (abacus_lib.read_board) ------------------------------------------------
    def read_board(self):
        """The bead values: board rectified to 120 px per digit x 480 from the current colour frame, read
        by the CNN (rule-based value as the cross-check, and as the fallback).  -> dict or None."""
        H = self.pose.get('H_b2i')
        if H is None or self.frame is None:
            return None
        h, w = self.frame.shape[:2]
        n = self.digits
        ow, oh = 120 * n, 480
        B = np.array([[1.0 / ow, 0.0, 0.0], [0.0, 1.0 / oh, 0.0], [0.0, 0.0, 1.0]])   # out px -> board units
        M = np.diag([w, h, 1.0]) @ H @ B                                             # out px -> image px
        board = cv2.warpPerspective(self.frame, M, (ow, oh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        res = bead_reader.read(board, n)
        res['reader'] = 'rule'
        if self.d['Reader'] == 'cnn':
            try:
                res = slot_reader.read(board, n, res, *self.model_paths())
                self.reader_error = None
            except Exception as e:
                res['reader'] = 'rule (CNN failed)'
                msg = str(e)[:160]
                if self.reader_error != msg:
                    self.reader_error = msg
                    self.log_event('reader', 'CNN failed, rule-based value used: ' + msg)
        res['time'] = time.time()
        res['board'] = board
        return res

    # ---- Track mode: store the template (abacus_lib.calibrate, par_reset.try_calibrate) -------------
    def calibrate_track(self):
        if not self.try_calibrate():
            self.calib_wait = time.time() + CALIBRATE_WAIT_S
            self.log_event('calibrate', 'waiting for hands to leave')

    def try_calibrate(self):
        """True when finished (done or given up), False to keep waiting for the hands to leave."""
        pose = self.pose
        raw = pose.get('raw')
        if raw is None or not pose.get('valid'):
            self.calib_wait = None
            self.log_event('calibrate', 'needs a valid board first (Manual rect over the abacus, or markers)')
            return True
        gray = self.gray
        ref = L.make_reference(gray, raw)
        ox, oy = ref['org']
        th, tw = ref['tmpl'].shape[:2]
        h, w = gray.shape[:2]
        for pts in pose.get('hands', []):
            p = np.asarray(pts) * np.array([w, h])
            if np.any((p[:, 0] >= ox) & (p[:, 0] <= ox + tw) & (p[:, 1] >= oy) & (p[:, 1] <= oy + th)):
                return False
        self.ref = ref
        self.calib_wait = None
        self.d['Boardmode'] = 'track'
        self.log_event('calibrate', 'done: template %dx%d px at (%d,%d)' % (tw, th, ox, oy))
        return True

    # ---- the overlay of abacus_detect (Fig.4): for the detector window ------------------------------
    def draw_overlay(self, img):
        """The red ROI, the orange reading area, the landmarks and the HUD over a copy of the frame (BGR)."""
        out = img.copy()
        if not self.d['Showoverlay']:
            return out
        h, w = out.shape[:2]
        pose, S = self.pose, self.state

        def px(pts):
            return np.round(np.asarray(pts, dtype=np.float64) * np.array([w, h])).astype(np.int32)
        roi, quad = pose.get('roi'), pose.get('quad')
        board_ok = pose.get('H_i2b') is not None
        if roi is not None:
            cv2.polylines(out, [px(roi)], True, (64, 64, 255), 3, cv2.LINE_AA)
        if quad is not None and board_ok:
            cv2.polylines(out, [px(quad)], True, (40, 162, 255), 3, cv2.LINE_AA)
            if self.d['Showdigits'] and pose.get('H_b2i') is not None:
                n = self.digits
                for i in range(1, n):
                    p = px(L.transform(pose['H_b2i'], [[i / n, 0.0], [i / n, 1.0]]))
                    cv2.line(out, tuple(p[0]), tuple(p[1]), (40, 162, 255), 1, cv2.LINE_AA)
        if self.d['Showlandmarks']:
            H_i2b, rect = pose.get('H_i2b'), pose.get('rect', (0.0, 0.0, 1.0, 1.0))
            for pts in pose.get('hands', []):
                p = px(pts)
                for a, b in L.HAND_CONNECTIONS:
                    cv2.line(out, tuple(p[a]), tuple(p[b]), (255, 200, 120), 2, cv2.LINE_AA)
                if H_i2b is not None:
                    bp = L.transform(H_i2b, pts)
                    u0, v0, u1, v1 = rect
                    hit = (bp[:, 0] >= u0) & (bp[:, 0] <= u1) & (bp[:, 1] >= v0) & (bp[:, 1] <= v1)
                else:
                    hit = np.zeros(len(p), dtype=bool)
                for i, xy in enumerate(p):
                    cv2.circle(out, tuple(xy), 5 if hit[i] else 4, (150, 255, 86) if hit[i] else (236, 236, 236), -1,
                               cv2.LINE_AA)
        if S.get('complete_at') and time.time() - S['complete_at'] < 0.15:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (180, 255, 90), 10)
        if self.d['Showhud']:
            self._hud(out)
        return out

    def _hud(self, out):
        S, pose = self.state, self.pose
        state = S['state']
        label = {0: 'IDLE', 1: 'OPERATING', 2: 'LEAVING?'}.get(state, '?')
        col = {0: (195, 180, 170), 1: (150, 255, 86), 2: (80, 206, 255)}.get(state, (244, 240, 238))
        fg = (244, 240, 238)
        bw, bh = 410, 154
        panel = out[12:12 + bh, 12:12 + bw]
        cv2.addWeighted(panel, 0.33, np.full_like(panel, (18, 12, 8)), 0.67, 0, panel)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(panel, label, (14, 36), font, 0.85, col, 2, cv2.LINE_AA)
        cv2.putText(panel, 'completed: %d' % S['count'], (218, 36), font, 0.6, fg, 1, cv2.LINE_AA)
        mode = self.d['Boardmode']
        src = 'manual rect' if mode == 'manual' else (pose.get('status') or 'tracking  cc %.2f' % pose.get('track_cc', 0.0)) \
            if mode == 'track' else 'markers: %d' % pose.get('nmarkers', 0)
        ok = pose.get('H_i2b') is not None
        cv2.putText(panel, ('board OK  (%s)' if ok else 'board LOST  (%s)') % src, (14, 62), font, 0.5,
                    fg if ok else (110, 110, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, 'landmarks in ROI: %d' % pose.get('inside', 0), (14, 84), font, 0.5, fg, 1, cv2.LINE_AA)
        rd = pose.get('reading')
        if rd and rd.get('value'):
            age = time.time() - rd.get('time', time.time())
            tag = {'cnn': 'CNN', 'rule': 'rule'}.get(rd.get('reader', 'rule'), 'rule!')
            if rd.get('agree', True):
                txt, c = 'board value: %s  %s conf %.2f (%.0fs)' % (rd['value'], tag, min(rd['conf']), age), (120, 214, 255)
            else:
                txt, c = 'board value: %s  CNN (rule %s) %.2f' % (rd['value'], rd.get('rule_value') or '-',
                                                                  min(rd['conf'])), (90, 140, 255)
            cv2.putText(panel, txt, (14, 106), font, 0.5, c, 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, 'board value: -', (14, 106), font, 0.5, fg, 1, cv2.LINE_AA)
        thr = max(1e-6, float(self.d['Completems']))
        absence = S.get('absence_ms', 0.0)
        x0, y0, x1, y1 = 14, 118, bw - 14, 134
        cv2.rectangle(panel, (x0, y0), (x1, y1), (70, 70, 70), -1)
        frac = 0.0 if state != CANDIDATE else max(0.0, min(1.0, absence / thr))
        if frac > 0:
            cv2.rectangle(panel, (x0, y0), (x0 + int((x1 - x0) * frac), y1), (80, 206, 255), -1)
        cv2.putText(panel, '%4.0f / %.0f ms' % (absence if state == CANDIDATE else 0.0, thr), (x0, bh - 6), font, 0.45,
                    fg, 1, cv2.LINE_AA)
