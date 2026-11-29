"""Hand landmarks with MediaPipe Hands (TouchDesigner: the MediaPipe plugin, its hand_results DAT).
-> one (21, 2) array per hand, normalised image coordinates, origin top-left, y down - the same as
abacus_lib.parse_hands gave in TouchDesigner after Flip Horizontally (the camera's own orientation)."""
import numpy as np


class Hands:
    def __init__(self, cfg):
        import os
        import mediapipe as mp                   # imported here: it is slow to load and prints a lot
        where = os.path.dirname(mp.__file__)
        if not where.isascii():
            raise SystemExit('MediaPipe is installed under a path with non-ASCII characters:\n  %s\n'
                             'It cannot load its hand model from there.  Start with run.bat (it puts the Python '
                             'environment in %%LOCALAPPDATA%%\\soroban_coach_v3\\venv).' % where)
        h = cfg['hands']
        self._mp = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=int(h['Maxhands']),
            model_complexity=int(h['Modelcomplexity']),
            min_detection_confidence=float(h['Detectconf']),
            min_tracking_confidence=float(h['Trackconf']))

    def find(self, bgr):
        rgb = bgr[:, :, ::-1]
        rgb = np.ascontiguousarray(rgb)
        rgb.flags.writeable = False
        res = self._mp.process(rgb)
        out = []
        for lm in res.multi_hand_landmarks or []:
            out.append(np.array([[p.x, p.y] for p in lm.landmark], dtype=np.float64))
        return out

    def close(self):
        self._mp.close()
