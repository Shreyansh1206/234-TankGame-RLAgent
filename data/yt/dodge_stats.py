"""Do humans react to incoming shells?  Press-onset rate in [0.1, 0.5] s after a shell starts to threaten the player's tank
(tca 0.15-0.7 s, closest approach < 35 game px, shell fired by someone else) vs the same window after random frames."""
import glob, json, math, sys, numpy as np
sys.path.insert(0, "data/yt")
import build_dataset as bd
rng = np.random.default_rng(0); thr_hits = []; base_hits = []; react = []
for f in sorted(glob.glob("data/yt/states/*.npz")):
    d = np.load(f); tank = d["tank"]; press = d["press"]; n = len(tank); fps = json.loads(str(d["meta"]))["fps"]; present = tank[:, :, 0] > 0.5
    if (present.mean(0) > 0.3).sum() < 3: continue
    X = np.zeros((n, 4, 2)); P = np.zeros((n, 4), bool)
    for c in range(4):
        x, pr = bd.fill_gaps(tank[:, c, 1], present[:, c].copy()); y, _ = bd.fill_gaps(tank[:, c, 2], present[:, c].copy()); X[:, c, 0], X[:, c, 1] = x, y; P[:, c] = pr
    sh = bd.link_shells(d["shell_idx"], d["shells"], fps)
    w0, w1 = int(0.1 * fps), int(0.5 * fps)
    for c in range(4):
        if (press[:, c] >= 0).mean() < 0.9: continue
        threat = np.zeros(n, bool)
        for k in range(n):
            if not P[k, c]: continue
            me = X[k, c]
            for (x, y, vx, vy, col) in sh[k]:
                if col == c: continue
                rx, ry = me[0] - x, me[1] - y; v2 = vx * vx + vy * vy + 1e-6; tca = (rx * vx + ry * vy) / v2; dca = abs(rx * vy - ry * vx) / math.sqrt(v2)
                if 0.15 < tca < 0.7 and dca < 35: threat[k] = True; break
        onset = lambda k: (k + w1 < n) and press[k - 1, c] == 0 and any(press[k + j, c] == 1 and press[k + j - 1, c] != 1 for j in range(w0, w1))
        for k in range(10, n - w1 - 1):
            if not P[k, c] or press[k, c] < 0 or press[k - 1, c] != 0: continue
            if threat[k] and not threat[k - 10:k].any():
                thr_hits.append(onset(k))
            elif not threat[max(0, k - 20):k + w1].any() and rng.random() < 0.02:
                base_hits.append(onset(k))
th, bs = np.array(thr_hits), np.array(base_hits)
print(f"threat onsets: {len(th)}  press-onset within 0.1-0.5 s: {th.mean():.3f}   |   baseline frames: {len(bs)}  {bs.mean():.3f}   ratio {th.mean() / bs.mean():.2f}x")
