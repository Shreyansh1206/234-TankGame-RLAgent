"""Tank detection on emulator frames (no camera-cutout bar) at any resolution scale.

Same algorithm as vision.detect_tanks, with every pixel constant scaled. Returns poses in the
phone / simulator coordinate system (1600x720 space, x includes the 72 px bar offset).
"""
from __future__ import annotations

import cv2
import numpy as np

from vision import COLORS, color_mask

OFF = 72.0
_MASKS: dict = {}


def emu_mask(h: int, w: int, s: float) -> np.ndarray:
    m = np.full((h, w), 255, np.uint8)
    for cx, cy in [(0, 0), (w, 0), (0, h), (w, h)]:
        cv2.circle(m, (int(cx), int(cy)), int(250 * s), 0, -1)
    for cx, cy in [(190, 100), (1480, 100), (190, 620), (1480, 620)]:
        cv2.circle(m, (int((cx - OFF) * s), int(cy * s)), int(80 * s), 0, -1)
    return m


def detect_tanks_emu(img: np.ndarray) -> dict:
    """img: emulator frame (H x W), W corresponds to 1528 game px. Returns {color: (x, y, heading, area)}."""
    hgt, wid = img.shape[:2]
    s = wid / 1528.0
    key = (hgt, wid)
    if key not in _MASKS:
        _MASKS[key] = emu_mask(hgt, wid, s)
    valid = _MASKS[key]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 100) & (hsv[..., 1] < 170)).astype(np.uint8)
    R = int(round(40 * s))
    out = {}
    for color in COLORS:
        m = color_mask(hsv, color) & valid
        if s >= 0.75:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            if area < 150 * s * s:
                continue
            cx, cy = cen[k]
            x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0))
            ndark = int(dark[y0:int(cy + R), x0:int(cx + R)].sum())
            if ndark < 120 * s * s:
                continue
            if best is None or area > best[0]:
                best = (area, k)
        if best is None:
            continue
        area, k = best
        x0, y0, bw, bh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
        ys, xs = np.nonzero(lab[y0:y0 + bh, x0:x0 + bw] == k)
        pts = np.stack([xs + x0, ys + y0], 1).astype(np.float64)
        c = pts.mean(0)
        evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
        u = evecs[:, 1]
        bx0, by0 = int(max(c[0] - R, 0)), int(max(c[1] - R, 0))
        dy, dx = np.nonzero(dark[by0:int(c[1] + R), bx0:int(c[0] + R)])
        tread = np.stack([dx + bx0, dy + by0], 1).astype(np.float64)
        tread = tread[np.linalg.norm(tread - c, axis=1) < 34 * s]
        body = tread.mean(0) if len(tread) > 50 * s * s else c
        proj = (pts - body) @ u
        if proj.max() < -proj.min():
            u = -u
        heading = float(np.degrees(np.arctan2(u[1], u[0])))
        out[color] = (float(body[0] / s + OFF), float(body[1] / s), heading, int(area))
    return out


# ---------------------------------------------------------------------------- other game state
def _s(img):
    return img.shape[1] / 1528.0


def to_emu(x, y, s):
    return (x - OFF) * s, y * s


def detect_shells_emu(img: np.ndarray, tanks: dict, hsv: np.ndarray | None = None) -> list:
    """[(x, y)] of shells in phone coords: small tank-coloured blobs away from tank bodies."""
    s = _s(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    valid = _MASKS.get(img.shape[:2]) if img.shape[:2] in _MASKS else emu_mask(*img.shape[:2], s)
    out = []
    for color in COLORS:
        m = color_mask(hsv, color) & valid
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if not (35 * s * s <= area <= 260 * s * s) or max(w, h) > 26 * s:
                continue
            x, y = cen[k][0] / s + OFF, cen[k][1] / s
            if any(np.hypot(x - tx, y - ty) < 34 for (tx, ty, *_) in tanks.values()):
                continue
            out.append((float(x), float(y)))
    return out


def detect_walls_emu(img: np.ndarray) -> float | None:
    """Left wall kill-line x (phone coords) if the spiked walls are visible, else None."""
    s = _s(img)
    xs_all = []
    for yy in (200, 250, 450, 500):
        row = img[int(yy * s)].astype(int)
        g = (np.abs(row - 122) < 8).all(1)
        xs = np.where(g[: int(img.shape[1] / 2)])[0]
        if len(xs) >= int(20 * s):
            xs_all.append(xs.max() / s + OFF)
    if len(xs_all) < 2:
        return None
    return float(np.median(xs_all)) + 10.0   # core inner edge + spike base


def bushes_alive_emu(img: np.ndarray, centres: list, radius: float, hsv: np.ndarray | None = None) -> list:
    s = _s(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    out = []
    r = max(2, int(radius * 0.6 * s))
    for (x, y) in centres:
        ex, ey = to_emu(x, y, s)
        x0, x1, y0, y1 = int(ex - r), int(ex + r), int(ey - r), int(ey + r)
        win = (H[y0:y1, x0:x1] >= 64) & (H[y0:y1, x0:x1] <= 90) & (S[y0:y1, x0:x1] >= 120) & (V[y0:y1, x0:x1] >= 100)
        out.append(bool(win.size and win.mean() > 0.2))
    return out


def overheated_emu(img: np.ndarray, tanks: dict, hsv: np.ndarray | None = None) -> dict:
    """Steam puff (white blob) on top of an overheated tank."""
    s = _s(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    out = {}
    for c, (x, y, *_) in tanks.items():
        ex, ey = to_emu(x, y, s)
        win = hsv[max(0, int(ey - 40 * s)):int(ey + 25 * s), max(0, int(ex - 30 * s)):int(ex + 30 * s)]
        out[c] = int(((win[..., 1] < 25) & (win[..., 2] > 235)).sum()) > 60 * s * s
    return out


def round_over_emu(img: np.ndarray) -> bool:
    """Round-over screen: the cyan replay button around phone (980, 360)."""
    s = _s(img)
    x0, y0 = to_emu(920, 300, s)
    x1, y1 = to_emu(1040, 420, s)
    hsv = cv2.cvtColor(img[int(y0):int(y1), int(x0):int(x1)], cv2.COLOR_BGR2HSV)
    cyan = (hsv[..., 0] >= 85) & (hsv[..., 0] <= 100) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)
    return bool(cyan.mean() > 0.3)
