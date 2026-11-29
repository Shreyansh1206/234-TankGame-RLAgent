"""Vision helpers specific to the 1-player Tanks arena (level 5 map)."""
import cv2, numpy as np
# ammo HUD: slot centres (x, [y...]) for each colour, 1600x720 space
_SLOT_DY = [33, 61, 88, 116, 144]
HUD = {"yellow": (129, 150), "red": (129, 390), "blue": (1541, 150), "green": (1541, 390)}

def ammo(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = {}
    for c, (x, y0) in HUD.items():
        vals = [float(hsv[y0 + dy - 6:y0 + dy + 6, x - 12:x + 12, 2].mean()) for dy in _SLOT_DY]
        out[c] = (sum(v > 140 for v in vals), vals)
    return out

def barriers(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yel = (hsv[..., 0] >= 18) & (hsv[..., 0] <= 32) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)
    blk = hsv[..., 2] < 70
    m = ((yel | blk) * 255).astype(np.uint8); m[:, :170] = 0; m[:, 1500:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    return [(float(cen[k][0]), float(cen[k][1]), int(st[k, 2]), int(st[k, 3]))
            for k in range(1, n) if st[k, 4] > 3500 and max(st[k, 2], st[k, 3]) > 110]

PLAY_X0 = 72
_STATIC = None

def static_mask(h=720, w=1600):
    """255 = playfield; excludes black bar, ammo panels, red button corner."""
    global _STATIC
    if _STATIC is None:
        m = np.full((h, w), 255, np.uint8)
        m[:, :PLAY_X0] = 0
        m[145:565, PLAY_X0:172] = 0          # left HUD panels (yellow, red)
        m[145:565, 1500:] = 0                 # right HUD panels (blue, green)
        cv2.circle(m, (PLAY_X0, h), 205, 0, -1)  # red button fan
        cv2.circle(m, (190, 620), 82, 0, -1)
        _STATIC = m
    return _STATIC

def frame_mask(img, bars=None):
    m = static_mask().copy()
    for (x, y, w, h) in (bars if bars is not None else barriers(img)):
        cv2.rectangle(m, (int(x - w / 2 - 8), int(y - h / 2 - 8)), (int(x + w / 2 + 8), int(y + h / 2 + 8)), 0, -1)
    return m
