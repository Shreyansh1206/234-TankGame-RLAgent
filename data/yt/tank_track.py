"""Tank / shell detection for arbitrary game videos (4-player FFA: one tank per colour).

Differences from phone/emu_vision.detect_tanks_emu: the scale comes from the video's game height (s = H / 720 game px),
static coloured HUD (buttons, ammo bars) is masked out using the temporal median of the segment, and positions are
returned in game px (units where the arena is 720 px high), relative to the cropped game area.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "phone"))
from vision import COLORS, color_mask  # noqa: E402


def static_masks(frames):
    """Per colour: uint8 mask (255 = allowed) excluding colour blobs that persist in the temporal median (HUD)."""
    med = np.median(np.stack(frames), 0).astype(np.uint8)
    hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
    out = {}
    for c in COLORS:
        m = color_mask(hsv, c)
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        out[c] = np.where(m > 0, 0, 255).astype(np.uint8)
    return out


def detect(img, s, static=None, prev=None):
    """-> tanks {colour: (gx, gy, heading_deg, area)}, shells [(colour, gx, gy)] in game px of the cropped image."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 100) & (hsv[..., 1] < 170)).astype(np.uint8)
    R = int(round(40 * s))
    tanks, shells = {}, []
    for color in COLORS:
        m = color_mask(hsv, color)
        if static is not None:
            m = cv2.bitwise_and(m, static[color])
        if s >= 0.6:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        cands = []
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if 35 * s * s <= area <= 260 * s * s and max(w, h) <= 26 * s:
                shells.append((color, float(cen[k][0] / s), float(cen[k][1] / s)))        # candidate shell (filtered vs tanks below)
            if area < 150 * s * s or area > 2200 * s * s:
                continue
            cx, cy = cen[k]
            x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0))
            if int(dark[y0:int(cy + R), x0:int(cx + R)].sum()) < 120 * s * s:
                continue
            cands.append((area, k))
        if not cands:
            continue
        best = None
        pv = prev.get(color) if prev else None
        if pv is not None and pv[2] < 10:           # follow the track: nearest candidate within a speed gate (tank top speed ~5 game px/frame)
            gate = 22.0 + 6.0 * pv[2]
            near = [(np.hypot(cen[k][0] / s - pv[0], cen[k][1] / s - pv[1]), area, k) for area, k in cands]
            near = [t for t in near if t[0] <= gate]
            if near:
                near.sort(); best = (near[0][1], near[0][2])
        else:                                        # lost for a while (or no history): take the largest candidate
            best = max(cands)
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
        tanks[color] = (float(body[0] / s), float(body[1] / s), float(np.degrees(np.arctan2(u[1], u[0]))), int(area))
    # a shell candidate must not sit on a tank body
    shells = [(c, x, y) for (c, x, y) in shells if all(np.hypot(x - t[0], y - t[1]) > 34 for t in tanks.values())]
    return tanks, shells
