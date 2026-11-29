"""The webcam (TouchDesigner: MediaPipe's own browser opened it; Video Source = MediaPipe Video).
Frames are read on a thread, so the main loop always gets the newest frame without waiting.
Source can also be a video file (played in a loop) or a still image, for tests without the abacus."""
import os
import threading
import time

import cv2
import numpy as np

BACKENDS = {'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF, 'any': cv2.CAP_ANY}
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


class Camera:
    def __init__(self, cfg):
        c = cfg['camera']
        self.cfg = c
        self.size = (int(c['Width']), int(c['Height']))
        self.mirror = bool(c.get('Mirror', False))
        self.frame, self.stamp, self.count = None, 0.0, 0
        self.error = ''
        self._lock = threading.Lock()
        self._stop = False
        self._still = None
        self.cap = None
        src = c['Source']
        if isinstance(src, str) and not src.isdigit():
            from . import path
            p = path(src)
            if p.lower().endswith(IMAGE_EXT):
                img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    self.error = 'image not found: %s' % p
                else:
                    self._still = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
            else:
                self.cap = cv2.VideoCapture(p)
                self.loop = True
        else:
            backend = str(c.get('Backend', 'msmf')).lower()
            self.cap = cv2.VideoCapture(int(src), BACKENDS.get(backend, cv2.CAP_ANY))
            self.loop = False
            if backend == 'dshow':                          # asked for, but the C922 stayed YUY2 (10 fps at 720p)
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            self.cap.set(cv2.CAP_PROP_FPS, float(c.get('Fps', 30)))
        if self.cap is not None and not self.cap.isOpened():
            self.error = ('camera %s could not be opened (another app - TouchDesigner, MediaPipe, a browser, '
                          'Discord, VRChat - may be using it)' % src)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        period = 1.0 / max(1.0, float(self.cfg.get('Fps', 30)))
        while not self._stop:
            if self._still is not None:
                self._put(self._still.copy())
                time.sleep(period)
                continue
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.2)
                continue
            ok, img = self.cap.read()
            if not ok or img is None:
                if self.loop:                               # a video file: start again
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.error = 'no frame from the camera'
                time.sleep(0.05)
                continue
            if self.loop:
                time.sleep(period)                          # a file plays at its frame rate, not as fast as it decodes
            if (img.shape[1], img.shape[0]) != self.size:
                img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
            if self.mirror:
                img = cv2.flip(img, 1)
            self.error = ''
            self._put(img)

    def _put(self, img):
        with self._lock:
            self.frame, self.stamp = img, time.time()
            self.count += 1

    def read(self):
        """(newest frame BGR uint8 1280x720 or None, its number)."""
        with self._lock:
            return self.frame, self.count

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
