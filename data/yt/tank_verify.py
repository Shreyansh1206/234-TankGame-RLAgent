"""Is this frame from the Tanks minigame? Verify by the tank sprite: coloured hull + dark treads, compared (rotation-normalised)
with a canonical template built from emulator frames. Frame score = number of colours with a matching blob."""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "phone"))
from vision import COLORS, color_mask
R = 28                      # template radius (game px)
TS = 2 * R
TPL = "data/yt/tank_templates.npy"

def shape_mask(hsv, color):
    col = color_mask(hsv, color) > 0
    dark = (hsv[..., 2] < 100) & (hsv[..., 1] < 170)
    return (col | dark).astype(np.float32), col.astype(np.float32)

def crop_game(img, s, cx_g, cy_g):
    """crop radius R game px around (cx_g, cy_g) [game px], resized to TS x TS (game-px scale)."""
    r = R * s; x0, y0 = cx_g * s - r, cy_g * s - r
    M = np.float32([[1 / s, 0, -x0 / s], [0, 1 / s, -y0 / s]])
    return cv2.warpAffine(img, M, (TS, TS), flags=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def rot(a, ang):
    M = cv2.getRotationMatrix2D((TS / 2, TS / 2), ang, 1.0)
    return cv2.warpAffine(a, M, (TS, TS), flags=cv2.INTER_LINEAR)

def circ_mask():
    yy, xx = np.mgrid[0:TS, 0:TS]; return (((yy - TS / 2) ** 2 + (xx - TS / 2) ** 2) <= (R * 0.92) ** 2).astype(np.float32)

def dice(a, b):
    return float(2 * (a * b).sum() / (a.sum() + b.sum() + 1e-6))

def build_templates(emu_dir="captures/emu_r3"):
    """canonical (heading 0) soft templates of (colour|dark) shape per colour from emulator frames with steady headings."""
    from emu_vision import detect_tanks_emu
    log = json.load(open(f"{emu_dir}/log.json")); n = len(log["frames"]); acc = {c: [] for c in COLORS}
    prev = None
    for i in range(0, n, 3):
        im = cv2.imread(f"{emu_dir}/f{i:04d}.jpg"); d = detect_tanks_emu(im); s = im.shape[1] / 1528.0
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        for c, (x, y, h, a) in d.items():
            if len(acc[c]) >= 60: continue
            gx, gy = (x - 72), y                                         # game px in emulator frame coords
            crop = crop_game(hsv, s, gx, gy); sm, _ = shape_mask(crop, c)
            if sm.sum() < 300: continue
            acc[c].append((rot(sm, h), h))
    T = {}
    for c in COLORS:
        if len(acc[c]) < 10: continue
        # headings from PCA may be flipped/noisy: align each sample to the first by best rotation in 90 deg steps, then average
        ref = acc[c][0][0]; al = []
        for sm, h in acc[c]:
            best = max(((dice(np.rot90(sm, k), ref), k) for k in range(4)), key=lambda t: t[0]); al.append(np.rot90(sm, best[1]))
        T[c] = np.mean(al, 0)
    np.save(TPL, T, allow_pickle=True); return T

_T = {}
def templates():
    if not _T:
        _T.update(np.load(TPL, allow_pickle=True).item())
    return _T

def blob_score(img_hsv, s, color, cx_g, cy_g):
    """best rotation-normalised Dice between the blob's (colour|dark) shape and the canonical template."""
    crop = crop_game(img_hsv, s, cx_g, cy_g); sm, col = shape_mask(crop, color) ; sm = sm * circ_mask()
    T = templates()[color] * circ_mask()
    best = 0.0
    Tb = (T > 0.5).astype(np.float32)
    for ang in range(0, 360, 12):
        best = max(best, dice((rot(sm, ang) > 0.5).astype(np.float32), Tb))
    return best

def frame_score(img, s, thr=0.0):
    """-> {colour: best blob Dice} over coloured blobs of plausible tank size."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); out = {}
    for c in COLORS:
        m = color_mask(hsv, c)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        best = 0.0
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if not (120 * s * s <= a <= 2200 * s * s): continue
            best = max(best, blob_score(hsv, s, c, cen[k][0] / s, cen[k][1] / s))
        out[c] = best
    return out

if __name__ == "__main__":
    T = build_templates(); print({c: T[c].shape for c in T}); 
    cv2.imwrite("/tmp/claude-1000/tank_tpl.png", np.hstack([cv2.resize((T[c] * 255).astype(np.uint8), (168, 168)) for c in T]))
