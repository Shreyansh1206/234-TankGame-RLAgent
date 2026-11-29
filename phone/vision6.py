"""Real-game vision for the 6P sand map (map-frame images, see ace_live.Layout): everything the trained agent observes beyond
the tank poses (team_track.detect_team).

  Extras.update(img, t, tanks) -> dict(crates=[(x,y)], shells=[(x,y,vx,vy,team)], shield={slot: bool})
  pen bookkeeping (lock / kills) lives in PenTracker, fed with the slot-tracked tank positions.
Colour thresholds measured on phone + emulator frames (captures/rules6/p*, e*).
"""
import math
import cv2
import numpy as np

from sim.game6 import ARENA, WALLS, PENS

_mask = np.zeros((720, 1600), bool); _x0, _y0, _x1, _y1 = map(int, ARENA); _mask[_y0:_y1, _x0:_x1] = True
for _w in WALLS: _mask[_w[1]:_w[3], _w[0]:_w[2]] = False
_mask_h = cv2.resize(_mask.astype(np.uint8), (800, 360), interpolation=cv2.INTER_NEAREST) > 0     # half resolution (all live vision runs at 800x360)


def _blobs(m, amin, amax, wmax):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return [(float(c[0]), float(c[1]), int(s[4])) for c, s in zip(cen[1:], st[1:]) if amin <= s[4] <= amax and s[2] <= wmax and s[3] <= wmax]


def detect_crates(hsv, half=False):
    """Dark-brown diamonds (~50 px). Bricks are lighter (V~187, S~136) and excluded by the S/V window."""
    f = 2 if half else 1
    m = (hsv[..., 0] >= 8) & (hsv[..., 0] <= 20) & (hsv[..., 1] >= 150) & (hsv[..., 2] >= 80) & (hsv[..., 2] <= 175) & (_mask_h if half else _mask)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5 // f + 1, 5 // f + 1), np.uint8)) > 0
    return [(x * f, y * f) for x, y, a in _blobs(m, 600 // (f * f), 3200 // (f * f), 70 // f)]


def detect_shells(hsv, half=False):
    """Small saturated blobs: blue missiles (~130 px), red missiles, red balls during unlimited ammo (~210 px). -> [(x, y, team)]"""
    out = []; f = 2 if half else 1; mk = _mask_h if half else _mask
    blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 115) & (hsv[..., 1] > 100) & (hsv[..., 2] > 150) & mk
    red = ((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 100) & (hsv[..., 2] > 150) & mk
    for team, m in ((1, blue), (0, red)):
        out += [(x * f, y * f, team) for x, y, a in _blobs(m, 75 // (f * f), 320 // (f * f), 26 // f + 1)]
    return out


def shield_frac(hsv, x, y, half=False):
    f = 2 if half else 1; x, y, R = x / f, y / f, 45 / f
    x0, y0 = int(max(0, x - R)), int(max(0, y - R)); r = hsv[y0:int(y + R), x0:int(x + R)]
    if r.size == 0: return 0.0
    return float(((r[..., 0] > 85) & (r[..., 0] < 100) & (r[..., 1] > 120) & (r[..., 2] > 150)).mean())


class Extras:
    def __init__(self):
        self.prev_shells = []                                # [(x, y, team, t)]
        self.n = 0; self.crates = []; self.shield = {}

    def update(self, img, t, tanks, hsv_half=None):
        """tanks: {slot_index: (x, y)} for tanks currently seen (map frame). Shells overlapping a tank body are ignored.
        Runs on the half-resolution HSV image (pass it in to share the conversion); crates every 15th call, shields every 3rd."""
        if hsv_half is None: hsv_half = cv2.cvtColor(cv2.resize(img, (800, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        hsv = hsv_half; self.n += 1
        if self.n % 15 == 1: self.crates = detect_crates(hsv, half=True)
        crates = self.crates
        raw = [s for s in detect_shells(hsv, half=True) if all((s[0] - x) ** 2 + (s[1] - y) ** 2 > 30 ** 2 for x, y in tanks.values())]
        shells = []
        for x, y, team in raw:                               # velocity from the nearest same-team shell of the last frame
            best = None
            for px, py, pt, ptime in self.prev_shells:
                if pt != team: continue
                dt = max(t - ptime, 1e-3); d = math.hypot(x - px, y - py)
                if d < 900 * dt and (best is None or d < best[0]): best = (d, (x - px) / dt, (y - py) / dt)
            if best and best[0] > 1.0:
                sp = math.hypot(best[1], best[2]); vx, vy = (best[1] / sp * 630, best[2] / sp * 630) if sp > 1 else (0.0, 0.0)
            else:
                vx = vy = 0.0
            shells.append((x, y, vx, vy, team))
        self.prev_shells = [(x, y, team, t) for x, y, team in raw]
        if self.n % 3 == 1: self.shield = {i: shield_frac(hsv, x, y, half=True) > 0.03 for i, (x, y) in tanks.items()}
        shield = self.shield
        return dict(crates=crates, shells=[s for s in shells if s[2] or s[3]], shield=shield)


def in_pen(team, x, y, margin=6):
    for pen in PENS[team]:
        if pen[0] - margin <= x <= pen[2] + margin and pen[1] - margin <= y <= pen[3] + margin: return pen
    return None


class PenTracker:
    """A death teleports the tank from the field into its team's pen; driving into a (fence-less) pen is gradual.
    So a kill = the tank appears inside its pen after a jump of > JUMP px between consecutive observations.
    The revived tank stays locked for LOCK seconds from that moment."""
    LOCK = 4.0
    JUMP = 80.0

    def __init__(self):
        self.state = {}                                      # slot -> dict(in_pen, since, x, y)
        self.score = [0, 0]

    def update(self, slot, team, x, y, t):
        st = self.state.setdefault(slot, dict(in_pen=False, since=-99.0, x=x, y=y))
        pen = in_pen(team, x, y); jump = math.hypot(x - st["x"], y - st["y"]); st["x"], st["y"] = x, y
        if pen and not st["in_pen"]:
            st["in_pen"] = True
            if jump > self.JUMP: st["since"] = t; self.score[1 - team] += 1      # teleported in = killed
        elif not pen and st["in_pen"]:
            st["in_pen"] = False
        return max(0.0, self.LOCK - (t - st["since"])) if st["in_pen"] else 0.0


# ---- score digits (bottom HUD row, map frame): red box x 555-690, blue box x 985-1120, y 615-705 ----
SCORE_BOX = {0: (555, 615, 690, 705), 1: (985, 615, 1120, 705)}
_DIGITS = None


def _digit_glyph(img, team):
    x0, y0, x1, y1 = SCORE_BOX[team]; hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]; col = ((h > 95) & (h < 115)) if team == 1 else ((h < 8) | (h > 168))
    m = (col & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 40: return None
    g = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    return cv2.resize(g, (12, 18), interpolation=cv2.INTER_AREA), (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)


def read_score(img):
    """img: BGR map frame (1600x720). -> (red, blue) digits, None where unreadable. Templates: phone/digits6.npz."""
    global _DIGITS
    if _DIGITS is None:
        import os; d = np.load(os.path.join(os.path.dirname(__file__), "digits6.npz")); _DIGITS = (d["glyphs"], d["labels"], d["aspect"])
    G, L, A = _DIGITS; out = []
    for team in (0, 1):
        r = _digit_glyph(img, team)
        if r is None: out.append(None); continue
        g, asp = r; d = ((G - g) ** 2).sum((1, 2)) + 20 * (A - asp) ** 2
        out.append(int(L[d.argmin()]))
    return tuple(out)


# ---- blue ammo bars (map frame): 5 slots per panel at x 1355-1382, slot centres y = base + 28 k, panels top/mid/bottom ----
AMMO_BASE = (22, 302, 582)


def read_blue_ammo(img):
    """-> [n0, n1, n2] lit ammo slots for blue tanks 0..2 (top..bottom panel = BTN order)."""
    out = []
    for base in AMMO_BASE:
        r = cv2.cvtColor(img[base - 5:base + 28 * 4 + 5, 1355:1382], cv2.COLOR_BGR2HSV)
        lit = (r[..., 2] > 200) & (r[..., 1] < 200)
        out.append(int(sum(lit[28 * k:28 * k + 10].mean() > 0.3 for k in range(5))))
    return out


def read_red_ammo(img):
    """-> [n0, n1, n2] lit ammo slots of the red panels (top..bottom = RED_BTN order); icons at x 290-318, pinkish-white."""
    out = []
    for base in AMMO_BASE:
        r = cv2.cvtColor(img[base - 5:base + 28 * 4 + 5, 290:318], cv2.COLOR_BGR2HSV)
        lit = (r[..., 2] > 200) & (r[..., 1] < 150)
        out.append(int(sum(lit[28 * k:28 * k + 10].mean() > 0.3 for k in range(5))))
    return out
