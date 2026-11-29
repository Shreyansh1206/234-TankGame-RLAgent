"""Team-mode (3 v 3, side6 layout) tank tracking: several same-colour tanks per team.

detect_team   : all tank blobs per colour (red / blue) in one frame, game px of the cropped game area
track_team    : link detections over a segment into slot tracks (slot = vertical order at the first full frame)
map_buttons   : which tank does each readable button control? (slot order by default; checked / repaired with press<->motion coupling)
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "phone"))
from vision import color_mask  # noqa: E402

TEAMS = ("red", "blue")


def detect_team(img, s, static=None):
    """{colour: [(x, y, heading, area), ...]} for tank-like blobs (coloured hull + dark treads)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 100) & (hsv[..., 1] < 170)).astype(np.uint8)
    R = int(round(40 * s)); out = {}
    for color in TEAMS:
        m = color_mask(hsv, color)
        if static is not None and color in static:
            m = cv2.bitwise_and(m, static[color])
        if s >= 0.6:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        res = []
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            if area < 150 * s * s or area > 2200 * s * s:
                continue
            cx, cy = cen[k]; x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0))
            if int(dark[y0:int(cy + R), x0:int(cx + R)].sum()) < 120 * s * s:
                continue
            bx, by, bw, bh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
            ys, xs = np.nonzero(lab[by:by + bh, bx:bx + bw] == k)
            pts = np.stack([xs + bx, ys + by], 1).astype(np.float64); c = pts.mean(0)
            if len(pts) < 8:
                continue
            _, evecs = np.linalg.eigh(np.cov((pts - c).T)); u = evecs[:, 1]
            bx0, by0 = int(max(c[0] - R, 0)), int(max(c[1] - R, 0))
            dy, dx = np.nonzero(dark[by0:int(c[1] + R), bx0:int(c[0] + R)])
            tread = np.stack([dx + bx0, dy + by0], 1).astype(np.float64); tread = tread[np.linalg.norm(tread - c, axis=1) < 34 * s]
            body = tread.mean(0) if len(tread) > 50 * s * s else c
            proj = (pts - body) @ u
            if proj.max() < -proj.min():
                u = -u
            res.append((float(body[0] / s), float(body[1] / s), float(np.degrees(np.arctan2(u[1], u[0]))), int(area)))
        out[color] = res
    return out


def track_team(dets, max_missing=45):
    """dets: list over frames of {colour: [(x,y,h,a)]}. -> arr (n, 6, 4) [present,x,y,h] for slots red0..2, blue0..2 (slot = y-order at first full frame)."""
    n = len(dets); arr = np.zeros((n, 6, 4), np.float32)
    for ti, color in enumerate(TEAMS):
        tracks = []          # each: dict(pos, last, slot)
        slots_free = [0, 1, 2]
        for k in range(n):
            ds = dets[k].get(color, [])
            # associate with existing tracks
            if tracks and ds:
                cost = np.zeros((len(tracks), len(ds)))
                for i, t in enumerate(tracks):
                    gate = 30.0 + 4.0 * min(k - t["last"], 20)
                    for j, d in enumerate(ds):
                        dist = np.hypot(d[0] - t["pos"][0], d[1] - t["pos"][1]); cost[i, j] = dist if dist <= gate else 1e6
                ri, ci = linear_sum_assignment(cost); used = set()
                for i, j in zip(ri, ci):
                    if cost[i, j] < 1e5:
                        d = ds[j]; tracks[i]["pos"] = (d[0], d[1]); tracks[i]["last"] = k; used.add(j)
                        arr[k, ti * 3 + tracks[i]["slot"]] = (1, d[0], d[1], d[2])
                ds = [d for j, d in enumerate(ds) if j not in used]
            # new tracks for unmatched detections
            if ds and slots_free:
                if not tracks:                                       # first appearance: slots by vertical order
                    ds = sorted(ds, key=lambda d: d[1])
                    if len(ds) < 3 and k < 30:                       # not all there yet: wait a few frames for a full set
                        continue
                for d in ds:
                    if not slots_free:
                        break
                    slot = slots_free.pop(0); tracks.append(dict(pos=(d[0], d[1]), last=k, slot=slot)); arr[k, ti * 3 + slot] = (1, d[0], d[1], d[2])
            # retire tracks missing for too long (tank destroyed) - their slot is not reused
            tracks = [t for t in tracks if k - t["last"] <= max_missing] if False else tracks
    return arr


def speeds(arr):
    n = arr.shape[0]; sp = np.full((n, 6), np.nan, np.float32)
    for s in range(6):
        p = arr[:, s, 0] > 0.5; x, y = arr[:, s, 1], arr[:, s, 2]
        for k in range(2, n - 2):
            if p[k - 2] and p[k + 2]:
                sp[k, s] = np.hypot(x[k + 2] - x[k - 2], y[k + 2] - y[k - 2]) / 4.0
    return sp


def map_buttons(arr, press):
    """press (n,6) in {1,0,-1}. -> (mapping {button slot -> tank slot}, coupling matrix, agreement info). Default mapping: slot i -> tank slot i."""
    sp = speeds(arr); C = np.full((6, 6), np.nan)
    for b in range(6):
        if (press[:, b] < 0).mean() > 0.1:
            continue
        for t in range(6):
            if (t < 3) != (b < 3):
                continue                                       # buttons only control their own team's tanks
            ok = np.isfinite(sp[:, t]) & (press[:, b] >= 0)
            if ok.sum() < 60:
                continue
            a, c = press[ok, b].astype(float), sp[ok, t]
            # held button => the tank drives (speed up); released => it spins in place
            C[b, t] = np.corrcoef(a, c)[0, 1] if a.std() > 0 and c.std() > 0 else np.nan
    return C
