"""Model-free aiming statistics of human players from the extracted states (4-colour FFA segments).
At each press-down: barrel heading (median of frames +1..+3, when the press has stopped the rotation) vs bearing to each enemy.
Reports the distribution of the smallest angular error and compares with the same statistic at random frames (what chance would give)."""
import glob, json, math, sys, numpy as np
sys.path.insert(0, "data/yt")
import build_dataset as bd

def wrap(a): return (a + 180.0) % 360.0 - 180.0
errs_p, errs_r, dists = [], [], []
rng = np.random.default_rng(0)
for f in sorted(glob.glob("data/yt/states/*.npz")):
    d = np.load(f); tank = d["tank"]; press = d["press"]; n = len(tank); present = tank[:, :, 0] > 0.5
    if (present.mean(0) > 0.3).sum() < 3: continue
    X = np.zeros((n, 4, 2)); H = np.zeros((n, 4)); P = np.zeros((n, 4), bool)
    for c in range(4):
        x, pr = bd.fill_gaps(tank[:, c, 1], present[:, c].copy()); y, _ = bd.fill_gaps(tank[:, c, 2], present[:, c].copy()); h, _ = bd.fill_gaps(tank[:, c, 3], present[:, c].copy())
        pk = press[:, c] if (press[:, c] >= 0).mean() > 0.9 else None
        X[:, c, 0], X[:, c, 1] = x, y; H[:, c], _ = bd.clean_heading(h, pr, pk); P[:, c] = pr
    def best_err(k, c):
        if k + 3 >= n or not P[k:k + 4, c].all(): return None
        hd = np.degrees(np.angle(np.exp(1j * np.radians(H[k + 1:k + 4, c])).mean()))
        es = [(abs(wrap(hd - math.degrees(math.atan2(X[k, e, 1] - X[k, c, 1], X[k, e, 0] - X[k, c, 0])))), math.hypot(*(X[k, e] - X[k, c]))) for e in range(4) if e != c and P[k, e]]
        return min(es) if es else None
    for c in range(4):
        if (press[:, c] >= 0).mean() < 0.9: continue
        downs = [k for k in range(2, n - 4) if press[k, c] == 1 and press[k - 1, c] != 1]
        for k in downs:
            r = best_err(k, c)
            if r: errs_p.append(r[0]); dists.append(r[1])
        for k in rng.integers(5, n - 5, size=max(1, len(downs))):
            r = best_err(int(k), c)
            if r: errs_r.append(r[0])
ep, er = np.array(errs_p), np.array(errs_r)
print(f"press-downs analysed: {len(ep)}; random frames: {len(er)}")
for thr in (5, 10, 20, 45):
    print(f"  barrel within {thr:2d} deg of an enemy: at presses {np.mean(ep < thr):.3f}   at random frames {np.mean(er < thr):.3f}   (ratio {np.mean(ep < thr) / max(1e-6, np.mean(er < thr)):.2f}x)")
print(f"  median |aim error| at presses {np.median(ep):.1f} deg (random {np.median(er):.1f}); median distance to that enemy {np.median(dists):.0f} game px")
close = ep[np.array(dists) < 450]; print(f"  presses with an enemy within 450 px: n={len(close)}, within 10 deg: {np.mean(close < 10):.3f}")
