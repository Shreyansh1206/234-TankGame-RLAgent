"""Precise tank pose tracking by matching rotated sprite templates.

1. Coarse pose from vision.detect_tanks (colour blob + PCA).
2. Canonical template per colour: crop the tank, find the exact heading by
   mirror symmetry (the sprite is symmetric about its heading axis), and
   store the crop rotated to heading 0.
3. Per frame: search angles around the coarse heading (and its 180-degree flip)
   plus translation via matchTemplate; parabolic sub-degree refinement.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vision import COLORS, detect_tanks  # noqa: E402

R = 34          # template half-size (px, 1600x720 space)
SEARCH = 14     # translation search radius
TPL_DIR = os.path.join(os.path.dirname(__file__), "templates")


def rot(img, angle_deg, center=None):
    """Rotate image so that something at heading `angle_deg` ends up at heading 0."""
    h, w = img.shape[:2]
    center = center or (w / 2 - 0.5, h / 2 - 0.5)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)  # +angle = counter-clockwise on screen
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def circle_mask(r):
    m = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    cv2.circle(m, (r, r), r - 1, 255, -1)
    return m


def build_template(img, x, y, heading):
    """Return (template at heading 0, refined heading) using mirror symmetry."""
    big = R + 12
    crop = img[int(round(y)) - big:int(round(y)) + big + 1, int(round(x)) - big:int(round(x)) + big + 1].astype(np.float32)
    best = None
    for a in np.arange(heading - 15, heading + 15.01, 0.25):
        r = rot(crop, a)  # now heading 0 -> axis horizontal
        # recentre vertically: symmetric about the horizontal axis through centre
        c = r[12:-12, 12:-12]
        err = np.mean((c - c[::-1]) ** 2)
        if best is None or err < best[0]:
            best = (err, a, c)
    _, a, c = best
    # the crop centre might not be exactly the tank centre along the axis: fine for matching
    return c.astype(np.uint8), float(a)


def make_templates(img, out_dir=TPL_DIR):
    os.makedirs(out_dir, exist_ok=True)
    det = detect_tanks(img)
    meta = {}
    for color, (x, y, h, _) in det.items():
        tpl, a = build_template(img, x, y, h)
        cv2.imwrite(f"{out_dir}/{color}.png", tpl)
        meta[color] = {"heading": a}
    json.dump(meta, open(f"{out_dir}/meta.json", "w"))
    return meta


class TankTracker:
    def __init__(self, tpl_dir=TPL_DIR):
        self.tpl = {}
        for c in COLORS:
            p = f"{tpl_dir}/{c}.png"
            if os.path.exists(p):
                self.tpl[c] = cv2.imread(p)
        self.mask = cv2.merge([circle_mask(R)] * 3)

    def _match(self, img, color, x, y, angles):
        tpl0 = self.tpl[color]
        x0, y0 = int(round(x)) - R - SEARCH, int(round(y)) - R - SEARCH
        win = img[max(y0, 0):y0 + 2 * (R + SEARCH) + 1, max(x0, 0):x0 + 2 * (R + SEARCH) + 1]
        if win.shape[0] < 2 * R + 1 or win.shape[1] < 2 * R + 1 or y0 < 0 or x0 < 0:
            return None
        scores = []
        for a in angles:
            t = rot(tpl0, -a)  # template rotated to heading a
            res = cv2.matchTemplate(win, t, cv2.TM_SQDIFF, mask=self.mask)
            _, _, mn, _ = cv2.minMaxLoc(res)
            scores.append((res[mn[1], mn[0]], a, mn, res))
        return scores, x0, y0

    def pose(self, img, color, coarse):
        """coarse = (x, y, heading). Returns (x, y, heading, score) or None."""
        if color not in self.tpl:
            return None
        x, y, h = coarse[:3]
        cands = []
        for base in (h, h + 180):
            m = self._match(img, color, x, y, np.arange(base - 12, base + 12.01, 2.0))
            if m:
                cands.append(m)
        if not cands:
            return None
        allscores = [s for c in cands for s in c[0]]
        best = min(allscores, key=lambda s: s[0])
        # fine search +-2 deg in 0.5 steps
        m = self._match(img, color, x, y, np.arange(best[1] - 2, best[1] + 2.01, 0.5))
        scores, x0, y0 = m
        i = int(np.argmin([s[0] for s in scores]))
        sc, a, mn, res = scores[i]
        if 0 < i < len(scores) - 1:  # parabolic refinement of angle
            l, c, r = scores[i - 1][0], sc, scores[i + 1][0]
            den = l - 2 * c + r
            if den > 0:
                a += 0.5 * 0.5 * (l - r) / den
        # sub-pixel translation
        px, py = mn
        dx = dy = 0.0
        if 0 < px < res.shape[1] - 1:
            l, c, r = res[py, px - 1], res[py, px], res[py, px + 1]
            den = l - 2 * c + r
            dx = 0.5 * (l - r) / den if den > 0 else 0.0
        if 0 < py < res.shape[0] - 1:
            l, c, r = res[py - 1, px], res[py, px], res[py + 1, px]
            den = l - 2 * c + r
            dy = 0.5 * (l - r) / den if den > 0 else 0.0
        cx = x0 + px + dx + R
        cy = y0 + py + dy + R
        a = (a + 180) % 360 - 180
        return float(cx), float(cy), float(a), float(sc / self.mask[..., 0].astype(bool).sum())

    def track_frame(self, img, prev=None):
        """Returns {color: (x, y, heading, score)} for tanks found this frame."""
        det = detect_tanks(img)
        out = {}
        for c, v in det.items():
            p = self.pose(img, c, v)
            if p:
                out[c] = p
        return out


def track_dir(d, tracker=None):
    tracker = tracker or TankTracker()
    lg = json.load(open(f"{d}/log.json"))
    t = np.array(lg.get("pts", lg["frames"]))
    res = {c: np.full((len(t), 4), np.nan) for c in COLORS}
    for i in range(len(t)):
        for c, v in tracker.track_frame(cv2.imread(f"{d}/f{i:04d}.jpg")).items():
            res[c][i] = v
    return t, res, lg


if __name__ == "__main__":
    if sys.argv[1] == "make":
        print(make_templates(cv2.imread(sys.argv[2])))
