"""Find the on-screen button discs of a video (static UI) and classify each button per frame as pressed / released / occluded.
Layouts: 'corner4' (4 buttons in the screen corners: TL yellow, TR blue, BL red, BR green) and 'side6' (3 red left, 3 blue right).
"""
import cv2, numpy as np

HUE = {"yellow": (15, 40), "blue": (95, 125), "red": (-12, 10), "green": (45, 85)}   # OpenCV hue ranges

def read_frames(path, times, size=None):
    c = cv2.VideoCapture(path); out = []
    for t in times:
        c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = c.read()
        if ok: out.append(im)
    c.release(); return out

def hue_ok(h, color):
    lo, hi = HUE[color]; h = h.astype(np.int32)
    return ((h >= lo) & (h <= hi)) | ((h - 180 >= lo) & (h - 180 <= hi)) if lo < 0 else (h >= lo) & (h <= hi)

def windows(layout, W, H):
    if layout == "corner4":
        w, h = int(0.30 * H) , int(0.36 * H)
        return {"yellow": (0, 0, w, h), "blue": (W - w, 0, W, h), "red": (0, H - h, w, H), "green": (W - w, H - h, W, H)}
    w = int(0.17 * W); b = H // 3
    d = {}
    for i in range(3):
        d[f"red{i}"] = (0, i * b, w, (i + 1) * b); d[f"blue{i}"] = (W - w, i * b, W, (i + 1) * b)
    return d

def corner_arena(img):
    """True if the four screen corners show the yellow/blue/red/green fans (a 4-corner arena frame)."""
    H, W = img.shape[:2]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pts = {"yellow": (int(0.012 * W), int(0.02 * H)), "blue": (W - int(0.012 * W) - 1, int(0.02 * H)), "red": (int(0.012 * W), H - int(0.02 * H) - 1), "green": (W - int(0.012 * W) - 1, H - int(0.02 * H) - 1)}
    return all(hue_ok(np.array([hsv[y, x, 0]]), c)[0] and hsv[y, x, 1] > 150 for c, (x, y) in pts.items())


_TM = {}
def templates():
    if not _TM:
        for c in ("yellow", "blue", "red", "green"):
            _TM[c] = cv2.imread(f"data/yt/tmpl_{c}.png")
    return _TM


def _match(med, win_rect, T, ks):
    x0, y0, x1, y1 = win_rect; win = med[y0:y1, x0:x1]; best = None
    for k in ks:
        t = cv2.resize(T, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if t.shape[0] >= win.shape[0] or t.shape[1] >= win.shape[1]: continue
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED))
        if best is None or mx > best[0]: best = (mx, loc[0] + t.shape[1] / 2 + x0, loc[1] + t.shape[0] / 2 + y0, k)
    return best


def find_buttons(frames, layout, min_score=0.3):
    """Median arena image -> two-pass multi-scale template match. Pass 1 finds each team's best scale; the consensus scale of
    the most confident matches is then imposed on all buttons (they are the same size). {name: (x, y, r)}; r = disc radius px."""
    H, W = frames[0].shape[:2]
    med = np.median(np.stack(frames[:80]), 0).astype(np.uint8)
    wins = windows(layout, W, H)
    p1 = {n: _match(med, r, templates()[n.rstrip("012")], np.geomspace(0.6 * H / 360.0, 2.2 * H / 360.0, 26)) for n, r in wins.items()}
    good = sorted([v for v in p1.values() if v and v[0] >= 0.38], key=lambda v: -v[0])[:3]
    if not good: return {}
    k0 = float(np.median([g[3] for g in good]))
    found = {}
    for n, r in wins.items():
        m = _match(med, r, templates()[n.rstrip("012")], np.geomspace(0.88 * k0, 1.12 * k0, 9))
        if m and m[0] >= min_score and _in_place(n, layout, m[1], m[2], 15.0 * m[3], W, H): found[n] = (m[1], m[2], 15.0 * m[3])
    return _consistent(found, layout, W, H)


def _in_place(name, layout, x, y, r, W, H):
    """The button must sit where that layout puts it (screen corners / side strips)."""
    if layout == "corner4":
        left = name in ("yellow", "red"); top = name in ("yellow", "blue")
        ok_x = x < 0.14 * W if left else x > 0.86 * W
        ok_y = y < 0.30 * H if top else y > 0.70 * H
        return ok_x and ok_y and r < 0.09 * H
    left = name.startswith("red")
    return (x < 0.12 * W if left else x > 0.88 * W) and r < 0.09 * H


def _consistent(found, layout, W, H):
    """Same-size buttons, mirrored left/right (and top/bottom for the 4-corner layout); drop outliers."""
    if len(found) < 2: return found
    rs = [v[2] for v in found.values()]; r0 = float(np.median(rs))
    found = {k: v for k, v in found.items() if abs(v[2] - r0) < 0.25 * r0}
    if layout == "corner4":
        for a, b in (("yellow", "blue"), ("red", "green")):
            if a in found and b in found and (abs(found[a][1] - found[b][1]) > 0.04 * H or abs((found[a][0] + found[b][0]) - W) > 0.05 * W):
                found.pop(a); found.pop(b)
    return found


def classify(img, buttons):
    """-> {name: 'pressed' | 'released' | 'occluded'}. A disc cut off by the frame edge counts if >= 60% of it is inside."""
    Hh, Ww = img.shape[:2]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); out = {}
    for name, (x, y, r) in buttons.items():
        color = name.rstrip("012"); r_i = max(2, int(r)); px, py = int(round(x)), int(round(y))
        yy, xx = np.mgrid[-r_i:r_i + 1, -r_i:r_i + 1]; m = (xx ** 2 + yy ** 2) <= (0.7 * r_i) ** 2
        ys, xs = py + yy[m], px + xx[m]
        inside = (ys >= 0) & (ys < Hh) & (xs >= 0) & (xs < Ww)
        if inside.mean() < 0.6: out[name] = "occluded"; continue
        p = hsv[ys[inside], xs[inside]]
        white = float(np.mean((p[:, 1] < 70) & (p[:, 2] > 200)))
        team = float(np.mean(hue_ok(p[:, 0], color) & (p[:, 1] > 90)))
        out[name] = "pressed" if white > 0.30 else ("released" if team > 0.35 else "occluded")
    return out


if __name__ == "__main__":
    import sys, glob
    vid, layout = sys.argv[1], sys.argv[2]
    d = np.load(f"data/yt/thumbs/{vid}.npz"); ts = d["t"]
    fr = read_frames(f"data/yt/raw/{vid}.mp4", ts)
    if layout == 'corner4': fr = [f for f in fr if corner_arena(f)]
    print(len(fr), 'arena frames'); fr = fr[::max(1, len(fr) // 80)]
    b = find_buttons(fr, layout); print(vid, layout, "found", len(b), {k: tuple(round(v) for v in x) for k, x in b.items()})
    vis = fr[len(fr) // 2].copy()
    for n, (x, y, r) in b.items(): cv2.circle(vis, (int(x), int(y)), int(r), (0, 255, 255), 2)
    cv2.imwrite(f"/tmp/claude-1000/calib_{vid}.jpg", vis)
