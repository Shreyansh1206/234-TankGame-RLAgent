"""Frame-to-frame tank rotation by shape registration (robust to muzzle smoke / steam, unlike per-frame heading).

For each tank we take a small mask of tank-coloured + dark (tread/barrel) pixels around its detected position,
centre it on its own centroid, and find the rotation angle that best aligns the previous frame's mask with the
current one. Output: signed degrees per interval, positive = clockwise on screen (same convention as heading).
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vision import color_mask  # noqa: E402

OFF = 72.0
ANGLES = np.arange(-24.0, 24.1, 1.5)


def tank_mask(img, hsv, color, x, y, s):
    """Float mask (2R x 2R) of the tank around phone-coord (x,y), centred on its own centroid; None if unusable."""
    R = max(8, int(round(30 * s)))
    ex, ey = (x - OFF) * s, y * s
    x0, y0 = int(round(ex)) - R, int(round(ey)) - R
    h, w = img.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + 2 * R > w or y0 + 2 * R > h:
        return None
    hs = hsv[y0:y0 + 2 * R, x0:x0 + 2 * R]
    col = color_mask(hs, color) > 0
    dark = (hs[..., 2] < 100) & (hs[..., 1] < 170)
    m = (col | dark).astype(np.float32)
    yy, xx = np.mgrid[0:2 * R, 0:2 * R]
    m[(yy - R) ** 2 + (xx - R) ** 2 > (R * 0.95) ** 2] = 0
    ys, xs = np.nonzero(m)
    if len(xs) < 25 * s * s:
        return None
    cx, cy = xs.mean(), ys.mean()
    M = np.float32([[1, 0, R - cx], [0, 1, R - cy]])
    return cv2.warpAffine(m, M, (2 * R, 2 * R), flags=cv2.INTER_LINEAR)


def rotation(prev, cur):
    """Best clockwise rotation (deg) taking prev's mask to cur's, and the match score."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return None, 0.0
    R = prev.shape[0] // 2
    nc = np.sqrt((cur * cur).sum()) + 1e-6
    best = (-1.0, 0.0)
    scores = []
    for a in ANGLES:
        Mr = cv2.getRotationMatrix2D((R, R), a, 1.0)          # +a = counter-clockwise on screen
        pr = cv2.warpAffine(prev, Mr, (2 * R, 2 * R), flags=cv2.INTER_LINEAR)
        sc = float((pr * cur).sum() / ((np.sqrt((pr * pr).sum()) + 1e-6) * nc))
        scores.append(sc)
        if sc > best[0]:
            best = (sc, a)
    i = int(np.argmax(scores))
    a = best[1]
    if 0 < i < len(scores) - 1:                              # parabolic refinement
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-9:
            a += 0.5 * (y0 - y2) / den * (ANGLES[1] - ANGLES[0])
    return -float(a), best[0]                                 # clockwise-positive
