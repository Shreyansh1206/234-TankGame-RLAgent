"""Frame -> game state extraction for the Tanks minigame (1600x720 video space).

Heading convention: degrees, atan2(dy, dx) in screen coords (y down), so
0 = facing right, 90 = facing down, positive change = clockwise on screen.
"""
from __future__ import annotations

import cv2
import numpy as np

COLORS = ("red", "green", "blue", "yellow")
# HSV ranges (OpenCV H in 0..180)
HUE = {"red": [(0, 9), (172, 180)], "green": [(40, 63)], "blue": [(100, 122)], "yellow": [(19, 32)]}
SAT_MIN, VAL_MIN = 140, 120

PLAY_X0 = 72  # left black bar (camera cutout) ends here


def corner_mask(h: int, w: int, r_corner: int = 250) -> np.ndarray:
    """255 where game content is, 0 over the four corner buttons and the left bar."""
    m = np.full((h, w), 255, np.uint8)
    m[:, :PLAY_X0] = 0
    for cx, cy in [(PLAY_X0, 0), (w, 0), (PLAY_X0, h), (w, h)]:
        cv2.circle(m, (cx, cy), r_corner, 0, -1)
    for cx, cy in [(190, 100), (1480, 100), (190, 620), (1480, 620)]:
        cv2.circle(m, (cx, cy), 80, 0, -1)
    return m


_MASK_CACHE: dict = {}


def color_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in HUE[color]:
        m |= (h >= lo) & (h <= hi)
    m &= (s >= SAT_MIN) & (v >= VAL_MIN)
    return m.astype(np.uint8) * 255


def detect_tanks(img: np.ndarray, use_corner_mask: bool = True, mask: np.ndarray | None = None) -> dict:
    """Return {color: (x, y, heading_deg, area)} for every tank found.

    `mask` (uint8 255=valid) overrides the default 4-button corner mask.
    """
    hgt, wid = img.shape[:2]
    key = (hgt, wid)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = corner_mask(hgt, wid)
    valid = mask if mask is not None else _MASK_CACHE[key]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 100) & (hsv[..., 1] < 170)).astype(np.uint8)
    out = {}
    for color in COLORS:
        m = color_mask(hsv, color)
        if use_corner_mask:
            m &= valid
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        best = None
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            if area < 150:
                continue
            cx, cy = cen[k]
            x0, y0 = int(max(cx - 40, 0)), int(max(cy - 40, 0))
            win_dark = dark[y0:int(cy + 40), x0:int(cx + 40)]
            ndark = int(win_dark.sum())
            if ndark < 120:  # tanks have dark treads next to the coloured stripe
                continue
            if best is None or area > best[0]:
                best = (area, k, ndark)
        if best is None:
            continue
        area, k, _ = best
        ys, xs = np.nonzero(lab == k)
        pts = np.stack([xs, ys], 1).astype(np.float64)
        c = pts.mean(0)
        cov = np.cov((pts - c).T)
        evals, evecs = np.linalg.eigh(cov)
        u = evecs[:, 1]  # long axis of the coloured stripe = heading axis
        # body centre from tread pixels near the stripe
        x0, y0 = int(max(c[0] - 40, 0)), int(max(c[1] - 40, 0))
        dy, dx = np.nonzero(dark[y0:int(c[1] + 40), x0:int(c[0] + 40)])
        tread = np.stack([dx + x0, dy + y0], 1).astype(np.float64)
        # keep tread pixels within ~32px of the stripe centre
        tread = tread[np.linalg.norm(tread - c, axis=1) < 34]
        body = tread.mean(0) if len(tread) > 50 else c
        proj = (pts - body) @ u
        if proj.max() < -proj.min():  # barrel sticks out on the front side
            u = -u
        heading = float(np.degrees(np.arctan2(u[1], u[0])))
        out[color] = (float(body[0]), float(body[1]), heading, int(area))
    return out


def unwrap_deg(a: np.ndarray) -> np.ndarray:
    return np.degrees(np.unwrap(np.radians(a)))


def detect_bullets(img: np.ndarray, tanks: dict | None = None, mask: np.ndarray | None = None) -> list:
    """Return [(color, x, y, area)] for shells (small tank-coloured blobs away from tank bodies)."""
    hgt, wid = img.shape[:2]
    key = (hgt, wid)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = corner_mask(hgt, wid)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    valid = mask if mask is not None else _MASK_CACHE[key]
    tanks = tanks if tanks is not None else detect_tanks(img, mask=valid)
    out = []
    for color in COLORS:
        m = color_mask(hsv, color) & valid
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if not (35 <= area <= 260) or max(w, h) > 26:
                continue
            x, y = cen[k]
            if any(np.hypot(x - tx, y - ty) < 34 for (tx, ty, *_) in tanks.values()):
                continue
            out.append((color, float(x), float(y), int(area)))
    return out
