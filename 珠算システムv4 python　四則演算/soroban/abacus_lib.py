"""
abacus_lib  -  AbaCaaS-mini / operation-completion detection helpers.

Coordinate conventions used everywhere in this component:

  image space : normalised 0..1, origin TOP-LEFT, y pointing DOWN
                (same as MediaPipe landmarks and OpenCV)
  board space : normalised 0..1 over the value-reading area (orange frame
                in Fig.4 of the paper), origin TOP-LEFT of that area.

Copied from 珠算システムv3 (DAT abacus_detect/abacus_lib).  Left out: the helpers that talked to
TouchDesigner (TOP -> gray, the MediaPipe JSON parser, calibrate / log_event / read_board, which
are in detector.py now).
"""

import numpy as np
import cv2

_DICTS = {}


def aruco_dict(name):
    """cv2 aruco dictionary by its DICT_* name, cached."""
    d = _DICTS.get(name)
    if d is None:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
        _DICTS[name] = d
    return d


def _detector(name):
    key = '__det__' + name
    d = _DICTS.get(key)
    if d is None:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        d = cv2.aruco.ArucoDetector(aruco_dict(name), params)
        _DICTS[key] = d
    return d


def detect_markers(gray, dict_name):
    """-> {id: 4x2 corner array in pixels}, clockwise from the marker's top-left."""
    if gray is None:
        return {}
    corners, ids, _ = _detector(dict_name).detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


def board_quad(found, want_ids, h, w, min_area=0.004):
    """
    Board quad (TL, TR, BR, BL as the learner sees it) in normalised image coords,
    from the configured markers.

    Each marker contributes its corner farthest from the board centre, so a marker
    stuck on at the wrong angle still yields the right outer corner.  With one of
    the four hidden (a finger on the rim, or too blurred to read) the missing corner
    is completed as a parallelogram from the other three.  Fewer than three -> None,
    and the caller keeps the previous pose.

    A cluttered real scene throws up the odd stray "marker"; accepting one as a
    board made a phantom ROI.  To be believed a quad must carry the right IDs,
    be convex, and be board-sized.
    """
    if len(want_ids) != 4:
        return None
    seen = [k for k in range(4) if want_ids[k] in found]
    if len(seen) < 3:
        return None
    missing = [k for k in range(4) if k not in seen]
    centres = {k: found[want_ids[k]].mean(axis=0) for k in seen}
    for m in missing:
        centres[m] = centres[(m - 1) % 4] + centres[(m + 1) % 4] - centres[(m + 2) % 4]
    mid = np.mean([centres[k] for k in range(4)], axis=0)
    outer = {}
    for k in seen:
        cs = found[want_ids[k]]
        outer[k] = cs[int(np.argmax(np.linalg.norm(cs - mid, axis=1)))]
    for m in missing:
        outer[m] = outer[(m - 1) % 4] + outer[(m + 1) % 4] - outer[(m + 2) % 4]
    quad = np.array([outer[k] for k in range(4)], dtype=np.float64) * np.array([1.0 / w, 1.0 / h])
    q32 = quad.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(q32) or cv2.contourArea(q32) < min_area:
        return None
    return quad


def order_quad(pts):
    """Order 4 points as TL, TR, BR, BL (y down)."""
    pts = np.asarray(pts, dtype=np.float64)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float64)


def manual_quad(cx, cy, w, h, rot_deg):
    """A rotated rectangle in normalised image coords -> TL, TR, BR, BL."""
    hw, hh = w * 0.5, h * 0.5
    base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
    t = np.radians(rot_deg)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=np.float64)
    return base.dot(r.T) + np.array([cx, cy], dtype=np.float64)


def apply_board_adjust(quad, offx, offy, sclx, scly):
    """Shift/scale the quad inside its own plane, in board units."""
    if quad is None:
        return None
    H = homography_board_to_image(quad)
    if H is None:
        return None
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    corners = (corners - 0.5) * np.array([sclx, scly]) + 0.5 + np.array([offx, offy])
    return transform(H, corners)


def homography_board_to_image(quad):
    """3x3 mapping board unit square -> normalised image coords."""
    if quad is None:
        return None
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    try:
        return cv2.getPerspectiveTransform(src, quad.astype(np.float32)).astype(np.float64)
    except cv2.error:
        return None


def invert(H):
    if H is None:
        return None
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None


def transform(H, pts):
    """Apply a homography to an (N,2) array."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))])
    out = hom.dot(H.T)
    wv = out[:, 2:3]
    wv[np.abs(wv) < 1e-12] = 1e-12
    return out[:, :2] / wv


def roi_rect_board(ml, mr, mt, mb):
    """
    The completion-detection ROI in board units (Sec.4.1).

    The board is the value-reading area; the paper adds 0.18W of slack on the
    right so that fingers working the ones digit stay inside.
    """
    return (-ml, -mt, 1.0 + mr, 1.0 + mb)      # u0, v0, u1, v1


def roi_quad(H_b2i, rect):
    u0, v0, u1, v1 = rect
    corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)
    return transform(H_b2i, corners)


def points_in_roi(H_i2b, pts, rect):
    """Count landmarks whose board-space position falls inside the ROI."""
    if H_i2b is None or len(pts) == 0:
        return 0, np.zeros((0, 2))
    b = transform(H_i2b, pts)
    u0, v0, u1, v1 = rect
    m = (b[:, 0] >= u0) & (b[:, 0] <= u1) & (b[:, 1] >= v0) & (b[:, 1] <= v1)
    return int(m.sum()), b


def digit_rois(rect, digits):
    """Per-digit sub-ROIs in board units (Sec.5.2, Fig.8a). Reading area only."""
    out = []
    for i in range(max(1, digits)):
        out.append((i / digits, 0.0, (i + 1) / digits, 1.0))
    return out


# MediaPipe hand topology, used for the skeleton overlay in Fig.4 / Fig.5.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

LANDMARK_NAMES = (
    'wrist',
    'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
    'index_mcp', 'index_pip', 'index_dip', 'index_tip',
    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
    'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip',
)

def make_test_frame(w, h, dict_name='DICT_4X4_50', ids=(0, 1, 2, 3), marker_px=90):
    """
    A synthetic AbaCaaS-mini frame: a board plate with four AR markers at its
    corners.  Used by the Test Image source so the pipeline can be verified
    without the physical abacus.
    """
    img = np.full((h, w, 3), 38, dtype=np.uint8)
    bx0, by0 = int(w * 0.18), int(h * 0.30)
    bx1, by1 = int(w * 0.78), int(h * 0.72)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (46, 74, 112), -1)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (26, 42, 66), 4)

    # the reckoning bar and seven columns of beads, purely cosmetic
    bar = int(by0 + (by1 - by0) * 0.30)
    cv2.line(img, (bx0, bar), (bx1, bar), (26, 42, 66), 6)
    for i in range(7):
        cx = int(bx0 + (bx1 - bx0) * (i + 0.5) / 7.0)
        cv2.line(img, (cx, by0), (cx, by1), (30, 50, 78), 2)
        cv2.circle(img, (cx, bar - 26), 13, (24, 150, 226), -1)
        for k in range(4):
            cv2.circle(img, (cx, bar + 34 + k * 30), 13, (24, 150, 226), -1)

    d = aruco_dict(dict_name)
    spots = ((bx0, by0), (bx1 - marker_px, by0),
             (bx1 - marker_px, by1 - marker_px), (bx0, by1 - marker_px))
    for mid, (mx, my) in zip(ids, spots):
        m = cv2.aruco.generateImageMarker(d, int(mid), marker_px)
        img[my:my + marker_px, mx:mx + marker_px] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

    return img


# ---------------------------------------------------------------------------
# Marker-free board tracking (Track mode).
#
# The abacus itself stands in for the AR markers: Calibrate stores the
# image patch under the ROI; every detection cycle then aligns that patch to the
# new frame with ECC (cv2.findTransformECC) and carries the ROI corners along.
#
#  * affine model, not homography - the homography wandered by 10-40 px in tests
#  * hands are masked out, otherwise a hand over the board drags the alignment
#  * beads repeat every column, so a large jump can lock onto the NEXT column with
#    a high correlation.  The correlation alone cannot catch that, hence the
#    per-update jump limit: a bump bigger than that is "lost", not "followed".
# ---------------------------------------------------------------------------

def _to3(m):
    return np.vstack([m, [0.0, 0.0, 1.0]]).astype(np.float64)


def warp_points(M, pts):
    """Apply a 3x3 (affine or projective) matrix to (N,2) points."""
    return transform(M, pts)


def make_reference(gray, quad_norm, pad=0.15):
    """Template patch around the ROI quad, plus the quad itself in pixels."""
    h, w = gray.shape[:2]
    q = np.asarray(quad_norm, dtype=np.float64) * np.array([w, h])
    x0, y0 = q.min(axis=0)
    x1, y1 = q.max(axis=0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    ix0, iy0 = int(max(0, np.floor(x0 - px))), int(max(0, np.floor(y0 - py)))
    ix1, iy1 = int(min(w, np.ceil(x1 + px))), int(min(h, np.ceil(y1 + py)))
    return {'tmpl': np.ascontiguousarray(gray[iy0:iy1, ix0:ix1]), 'org': (ix0, iy0),
            'quad': q, 'M': np.eye(3), 'size': (w, h)}


def make_hand_mask(h, w, hands, grow=15):
    """uint8 mask, 255 = usable pixel, 0 = (grown) hand hull.  None when no hands."""
    if not hands:
        return None
    m = np.full((h, w), 255, np.uint8)
    for pts in hands:
        px = np.round(np.asarray(pts, dtype=np.float64) * np.array([w, h])).astype(np.int32)
        cv2.fillConvexPoly(m, cv2.convexHull(px), 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    return cv2.erode(m, k)


def track_step(gray, ref, hand_mask=None, min_cc=0.55, max_jump=8.0):
    """
    Align the stored patch to `gray`.  -> (ok, cc, M, quad_px)
    M maps calibration-frame pixels to this frame.  ok is False (and M is the old
    one) if the fit is poor, hidden by hands, or moved more than max_jump px.
    """
    h, w = gray.shape[:2]
    if (w, h) != tuple(ref['size']):
        return False, -1.0, ref['M'], None
    ox, oy = ref['org']
    tmpl = ref['tmpl']
    if hand_mask is not None:
        hidden = float((hand_mask[oy:oy + tmpl.shape[0], ox:ox + tmpl.shape[1]] == 0).mean())
        if hidden > 0.5:
            return False, -1.0, ref['M'], None            # too little of the board is visible to judge
    T = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]])
    init = (ref['M'] @ T)[:2].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    try:
        cc, wm = cv2.findTransformECC(tmpl.astype(np.float32), gray.astype(np.float32), init,
                                      cv2.MOTION_AFFINE, crit, hand_mask, 5)
    except cv2.error:
        return False, -1.0, ref['M'], None
    M = _to3(wm) @ np.linalg.inv(T)
    quad = warp_points(M, ref['quad'])
    jump = float(np.abs(quad - warp_points(ref['M'], ref['quad'])).max())
    s = np.linalg.svd(M[:2, :2], compute_uv=False)
    sane = s[1] > 0.6 and s[0] < 1.6 and s[0] / s[1] < 1.5
    return bool(cc >= min_cc and jump <= max_jump and sane), float(cc), M, quad
