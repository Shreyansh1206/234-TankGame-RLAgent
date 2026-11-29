"""Per-player aiming skill: fraction of presses with the barrel within 10 deg of an enemy (vs the same player's random frames)."""
import glob, json, math, sys, collections, numpy as np
sys.path.insert(0, "data/yt")
import build_dataset as bd
def wrap(a): return (a + 180.0) % 360.0 - 180.0
rng = np.random.default_rng(0); by = collections.defaultdict(lambda: ([], []))
for f in sorted(glob.glob("data/yt/states/*.npz")):
    d = np.load(f); meta = json.loads(str(d["meta"])); tank = d["tank"]; press = d["press"]; n = len(tank); present = tank[:, :, 0] > 0.5
    if (present.mean(0) > 0.3).sum() < 3: continue
    X = np.zeros((n, 4, 2)); H = np.zeros((n, 4)); P = np.zeros((n, 4), bool)
    for c in range(4):
        x, pr = bd.fill_gaps(tank[:, c, 1], present[:, c].copy()); y, _ = bd.fill_gaps(tank[:, c, 2], present[:, c].copy()); h, _ = bd.fill_gaps(tank[:, c, 3], present[:, c].copy())
        pk = press[:, c] if (press[:, c] >= 0).mean() > 0.9 else None
        X[:, c, 0], X[:, c, 1] = x, y; H[:, c], _ = bd.clean_heading(h, pr, pk); P[:, c] = pr
    def err(k, c):
        if k + 3 >= n or not P[k:k + 4, c].all(): return None
        hd = np.degrees(np.angle(np.exp(1j * np.radians(H[k + 1:k + 4, c])).mean()))
        es = [abs(wrap(hd - math.degrees(math.atan2(X[k, e, 1] - X[k, c, 1], X[k, e, 0] - X[k, c, 0])))) for e in range(4) if e != c and P[k, e]]
        return min(es) if es else None
    for c in range(4):
        if (press[:, c] >= 0).mean() < 0.9: continue
        key = (meta["video"], c); downs = [k for k in range(2, n - 4) if press[k, c] == 1 and press[k - 1, c] != 1]
        for k in downs:
            r = err(k, c)
            if r is not None: by[key][0].append(r)
        for k in rng.integers(5, n - 5, size=max(1, len(downs))):
            r = err(int(k), c)
            if r is not None: by[key][1].append(r)
rows = [(np.mean(np.array(p) < 10), np.mean(np.array(r) < 10), len(p)) for (p, r) in by.values() if len(p) >= 15 and len(r) >= 15]
rows.sort(reverse=True); fr = np.array([a for a, b, n in rows]); ch = np.array([b for a, b, n in rows])
print(f"{len(rows)} player-tracks with >=15 analysable presses (chance level ~{ch.mean():.2f})")
print("fraction of presses aimed within 10 deg: quantiles 10/25/50/75/90/max =", np.round(np.percentile(fr, [10, 25, 50, 75, 90, 100]), 2))
print("top 5 tracks:", [(round(a, 2), round(b, 2), n) for a, b, n in rows[:5]])
print(f"tracks clearly above chance (>= 2x): {np.mean(fr >= 2 * ch):.2f}; >= 3x: {np.mean(fr >= 3 * ch):.2f}")
