"""
Abacus value reader (rule-based stand-in for the AbaCaaS CNN).

Input : the board rectified to board units u, v in [0, 1] (learner's view: heaven deck on top).

Measured on the real board: beads and rods are yellow-ish (Lab b* +11..+18), the frame,
beam and background are blue-ish (b* -6..-13).  Rods are bright and pale, beads dark and
saturated (V - S: rod ~ +120, bead ~ -25).  So:
  1. columns : comb fit on the yellow mask (beads are wide and centred on their rod)
  2. beam/rims: along every rod the non-yellow runs - the median over the columns
  3. gaps    : along each rod, "rod visible" = bright & pale, threshold found per image (Otsu)
  4. digit   : heaven deck - gap at the top means the bead is down (5);
               earth deck - the gap sits after k beads counted from the beam (k = 0..4)
"""
import warnings
import numpy as np
import cv2

GAP_RATIO = 0.75          # gap height / bead height, measured ~0.7-0.8 on this abacus


def features(bgr):
    blur = cv2.GaussianBlur(bgr, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(np.float32)
    yellow = lab[:, :, 2] - 128.0                       # b*
    rodness = hsv[:, :, 2] - hsv[:, :, 1]               # V - S
    # the rod is cream (yellowish).  Dark neutral (frame, beam) is "no rod"; bright neutral
    # (marker white, paper) is "can't see" - a marker overlapping a deck must not pass for a bead.
    bright = hsv[:, :, 2] > 140.0
    rodness = np.where(yellow > 5.0, rodness, np.where(bright, np.nan, float(np.nanmin(rodness))))
    return yellow, rodness


def find_columns(yellow, n):
    """Comb fit: n equally spaced columns that cover the most yellow (bead + rod) pixels."""
    H, W = yellow.shape
    prof = (yellow > 4.0).mean(axis=0)
    prof = np.convolve(prof, np.ones(7) / 7.0, mode='same')
    best = (-1.0, None)
    k = np.arange(n)
    for pitch in np.linspace(0.75 * W / n, 1.15 * W / n, 41):
        span = (n - 1) * pitch
        x0 = np.arange(0.0, W - span, 1.0)
        if len(x0) == 0:
            continue
        idx = np.round(x0[:, None] + pitch * k).astype(int)    # every start position at once (was a loop, ~38 ms)
        off = idx[:, -1] >= W
        m = int(np.argmax(off)) if off.any() else len(x0)       # combs running off the board are not tried
        if m == 0:
            continue
        scores = prof[idx[:m]].sum(axis=1)
        i = int(np.argmax(scores))                               # first maximum, as the strict '>' kept before
        if scores[i] > best[0]:
            best = (scores[i], x0[i] + pitch * k)
    xs = best[1]
    return xs, (xs[1] - xs[0]) if n > 1 else W / 2.0


def column_profiles(img, xs, half):
    """Median along a narrow strip centred on each rod -> (ncols, H)."""
    W = img.shape[1]
    out = []
    for x in xs:
        a, b = int(max(0, round(x - half))), int(min(W, round(x + half) + 1))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)       # rows fully hidden by a marker
            out.append(np.nanmedian(img[:, a:b], axis=1))
    return np.array(out)


def runs(mask):
    """[(start, end_exclusive)] of True runs."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def find_structure(yel_cols):
    """Beam = the non-yellow run nearest the expected beam height; rims = first/last yellow rows."""
    H = yel_cols.shape[1]
    med = np.median(yel_cols, axis=0)
    frame = med < 3.0
    frame = np.convolve(frame.astype(float), np.ones(3) / 3.0, mode='same') > 0.5
    mid = [r for r in runs(frame) if r[1] > 0.20 * H and r[0] < 0.70 * H]
    if not mid:
        return None
    beam = min(mid, key=lambda r: abs((r[0] + r[1]) / 2.0 - 0.42 * H))
    yellow_rows = np.where(~frame)[0]
    above = yellow_rows[yellow_rows < beam[0]]
    below = yellow_rows[yellow_rows >= beam[1]]
    if len(above) == 0 or len(below) == 0:
        return None
    # the decks are the yellow stretches touching the beam
    top = beam[0]
    while top > 0 and not frame[top - 1]:
        top -= 1
    bot = beam[1]
    while bot < H and not frame[bot]:
        bot += 1
    return top, beam[0], beam[1], bot


def otsu(values):
    v = np.asarray(values, dtype=np.float32)
    v8 = np.clip((v - v.min()) / max(1e-6, v.max() - v.min()) * 255.0, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return v.min() + t / 255.0 * (v.max() - v.min())


def gap_centre(r, gap_frac):
    """Centre (0..1) of the window of height gap_frac*len with the most rod, and its contrast."""
    n = len(r)
    w = max(3, int(round(gap_frac * n)))
    if n <= w:
        return 0.5, 0.0
    c = np.convolve(r, np.ones(w), mode='valid') / w
    i = int(np.argmax(c))
    outside = (r.sum() - r[i:i + w].sum()) / max(1, n - w)
    return (i + w / 2.0) / n, float(c[i] - outside)


def deck_templates(n, beads):
    """Boolean gap masks (length n) for every bead position in a deck with `beads` beads + one gap.
    Index k = number of beads pushed against the beam; the beam side is index 0 of the array."""
    r = GAP_RATIO
    b = n / (beads + r)
    g = r * b
    out = []
    for k in range(beads + 1):
        m = np.zeros(n, dtype=bool)
        a, e = int(round(k * b)), int(round(k * b + g))
        m[max(0, a):min(n, max(e, a + 1))] = True
        out.append(m)
    return out


def match(profile, templates):
    """Template matching (the AbaCaaS 'dictionary' step): contrast of rod inside vs outside the gap."""
    p = profile.astype(np.float32)
    ok = ~np.isnan(p)
    if ok.sum() < 3:
        return 0, 0.0
    lo, hi = np.percentile(p[ok], 5), np.percentile(p[ok], 95)
    p = (p - lo) / max(1e-6, float(hi - lo))
    scores = []
    for m in templates:
        a, b = m & ok, (~m) & ok
        scores.append(float(p[a].mean() - p[b].mean()) if a.any() and b.any() else -1.0)
    order = np.argsort(scores)[::-1]
    return int(order[0]), float(scores[order[0]] - scores[order[1]])


def read(bgr, ncols):
    yellow, rodness = features(bgr)
    xs, pitch = find_columns(yellow, ncols)
    yel_cols = column_profiles(yellow, xs, max(2.0, 0.15 * pitch))
    rod_cols = column_profiles(rodness, xs, max(1.0, 0.06 * pitch))
    st = find_structure(yel_cols)
    if st is None:
        return {'digits': None, 'value': None, 'conf': [0.0] * ncols, 'xs': xs, 'pitch': pitch, 'rows': None}
    top, bt, bb, bot = st
    # heaven deck runs top -> beam, so flip it to have the beam at index 0 like the earth deck
    heaven_t = deck_templates(bt - top, 1)
    earth_t = deck_templates(bot - bb, 4)
    digits, conf = [], []
    for c in range(ncols):
        k5, m5 = match(rod_cols[c, top:bt][::-1], heaven_t)   # k5 = 1: bead against the beam
        k1, m1 = match(rod_cols[c, bb:bot], earth_t)          # k1 = earth beads against the beam
        digits.append(5 * k5 + k1)
        conf.append(round(min(m5, m1), 2))
    return {'digits': digits, 'value': ''.join(str(d) for d in digits), 'conf': conf,
            'xs': xs, 'pitch': pitch, 'rows': (top, bt, bb, bot)}


def draw(bgr, res):
    out = bgr.copy()
    H, W = out.shape[:2]
    if res['rows']:
        top, bt, bb, bot = res['rows']
        for y, col in ((top, (255, 0, 0)), (bt, (0, 0, 255)), (bb, (0, 0, 255)), (bot, (255, 0, 0))):
            cv2.line(out, (0, int(y)), (W - 1, int(y)), col, 1)
    for i, x in enumerate(res['xs']):
        cv2.line(out, (int(x), 0), (int(x), H - 1), (0, 200, 0), 1)
        if res['digits']:
            cv2.putText(out, str(res['digits'][i]), (int(x) - 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out
