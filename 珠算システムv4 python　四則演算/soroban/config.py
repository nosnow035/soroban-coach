"""Settings.  config.json holds the parameters of the TouchDesigner components (abacus_detect,
abacus_coach, MediaPipe) with the values 珠算システムv3 used.  Missing keys take these defaults, so an
old or short config.json still works.

Frame counts of TouchDesigner (it ran at 60 frames per second) became seconds here, because this
loop runs at the camera's rate:
  Detect Every N Frames 2      -> every frame
  Hold Pose On Loss 30 (x2)    -> Hold_s 1.0
  Read Every N Frames 10       -> Readevery_s 1/6
"""
import copy
import json
import os

from . import path

DEFAULTS = {
    'camera': {
        'Source': 0,                 # camera index, or a video / image file for tests
        'Width': 1280, 'Height': 720, 'Fps': 30,
        'Backend': 'msmf',           # msmf | dshow | any (Windows).  C922 at 1280x720: msmf 30 fps, dshow only 10 (YUY2)
        'Mirror': False,             # the TouchDesigner version flipped MediaPipe's mirrored video back (Flip Horizontally on)
    },
    'hands': {                       # MediaPipe Hands (the TouchDesigner plugin: Max Number of Hands 2, confidences 0.2)
        'Maxhands': 2, 'Modelcomplexity': 1,
        'Detectconf': 0.2, 'Trackconf': 0.2,
    },
    'detect': {                      # abacus_detect
        'Boardmode': 'aruco',        # aruco | manual | track
        'Markerdict': 'DICT_4X4_50',
        'Markerids': '0,1,2,3',      # TL, TR, BR, BL as the learner sees them
        'Hold_s': 1.0,               # keep the last pose this long when the markers are lost
        'Marginleft': 0.0, 'Margintop': 0.0, 'Marginbottom': 0.0,
        'Marginright': 0.183,        # set from Columns when the coach's Automargin is on
        'Boardoffsetx': 0.0, 'Boardoffsety': 0.0, 'Boardscalex': 1.0, 'Boardscaley': 1.0,
        'Manualposx': 0.4935, 'Manualposy': 0.2731, 'Manualsizew': 0.963, 'Manualsizeh': 0.326, 'Manualrot': 0.0,
        'Trackmincc': 0.55, 'Trackjump': 8.0,
        'Completems': 500.0,         # absence threshold (the paper: 300 ms)
        'Minpoints': 1,              # landmarks in the ROI that count as a hand on the board
        'Active': True,
        'Readvalue': True,
        'Readevery_s': 1.0 / 6.0,
        'Reader': 'cnn',             # cnn | rule
        'Cnnmodel': 'models/slot_cnn.onnx',
        'Readergeometry': 'models/board_geometry.json',
        'Showoverlay': True, 'Showlandmarks': True, 'Showhud': True, 'Showdigits': False,
    },
    'coach': {                       # abacus_coach, with the values of 珠算システムv3
        'Columns': 7, 'Automargin': True, 'Calibpattern': 'zeros',
        'Problems': 5, 'Seed': 1, 'Operation': 'add', 'Operanddigits': 0,
        'Randomproblems': False,     # true: a new set of problems at each start (key s); false: the Seed's set
        # 四則演算: Operation add / sub / mix / mul / div / all; the digits of a かけ算 (かけられる数,
        # かける数) and a わり算 (わられる数, わる数); Remainder: a わり算 may leave a remainder
        'Muldigits_a': 2, 'Muldigits_b': 1, 'Divdigits_a': 2, 'Divdigits_b': 1, 'Remainder': False,
        'Mulmethod': 'ryoootoshi',   # かけ算: 両落とし (kataotoshi = 片落とし, 文部科学省「参考資料２ 珠算編」)
        'Mulorder': 'kakeru',        # 両落とし: かける数の数字ごと (27x82: 2x8, 7x8, 2x2, 7x2); kakerareru: 2x8, 2x2, 7x8, 7x2
        'Learnerview': False, 'Focus': False, 'Simpletext': True,
        'Fingermarks': True, 'Fingerstyle': 'draw', 'Numbersonbeads': True, 'Numbersoncamera': False,
        'Nailguide': True,
        'Sweepcard': False,          # 珠算システムv3: the card 腹で手前に引く / 爪で向こうへ押す is not shown
        'Stepbox': False,            # 珠算システムv4: no yellow box around the column being worked on
        'Reddigit': True,            # 珠算システムv3: the digit being added / subtracted is red
        'Showfingers': True, 'Guard': True, 'Guardlive': True, 'Autoadvance': True,        'Outdir': '',                # '' = coach/ next to main.py
    },
    'window': {
        'Title': 'Abacus AR coach v4 (Python, 4 operations)',
        'Scale': 1.0,                # window size = 1280 x 720 times this
        'Fullscreen': False,
    },
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif not str(k).startswith('_'):
            out[k] = v
    return out


def load(file=None):
    """The settings: DEFAULTS overlaid with config.json (keys starting with '_' are comments)."""
    file = file or path('config.json')
    data = {}
    if os.path.exists(file):
        with open(file, encoding='utf-8-sig') as f:
            data = json.load(f)
    cfg = _merge(DEFAULTS, data)
    cfg['_file'] = file
    return cfg


def save_defaults(file):
    with open(file, 'w', encoding='utf-8') as f:
        json.dump(DEFAULTS, f, ensure_ascii=False, indent=2)
