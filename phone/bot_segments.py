import sys, numpy as np
from scipy.ndimage import median_filter
d = sys.argv[1]; F = np.load(f"{d}/fine.npz"); t = F["t"]
res = {}
for c in sys.argv[2:] if len(sys.argv) > 2 else ["yellow", "blue", "green"]:
    a = F[c]; ok = ~np.isnan(a[:, 0]) & (a[:, 3] < np.nanpercentile(a[:, 3], 95))
    idx = np.nonzero(ok)[0]
    # only use runs of consecutive frames
    x, y, h, tt = a[idx, 0], a[idx, 1], a[idx, 2], t[idx]
    dt = np.diff(tt); good = (np.diff(idx) == 1) & (dt > 0.02) & (dt < 0.05)
    dh = (np.diff(h) + 180) % 360 - 180
    w = np.where(good, dh / dt, np.nan); v = np.where(good, np.hypot(np.diff(x), np.diff(y)) / dt, np.nan)
    st = np.full(len(w), 0)  # 0 unknown, 1 cw, -1 ccw, 2 drive
    st[(w > 110)] = 1; st[(w < -110)] = -1; st[(v > 60) & (np.abs(w) < 40)] = 2
    st = median_filter(st, 3)
    # run-length encode
    runs = []; cur = st[0]; n = 1
    for s in st[1:]:
        if s == cur: n += 1
        else: runs.append((cur, n)); cur, n = s, 1
    runs.append((cur, n))
    holds, rels, taps = [], [], 0
    for k in range(1, len(runs) - 1):
        s, n = runs[k]
        if s == 2 and runs[k-1][0] in (1, -1) and runs[k+1][0] in (1, -1): holds.append(n / 30)
        if s in (1, -1) and runs[k-1][0] in (1, -1, 2) and runs[k+1][0] in (1, -1, 2) and runs[k-1][0] != 0 and runs[k+1][0] != 0:
            rels.append(n / 30)
        if s in (1, -1) and runs[k+1][0] == -s: taps += 1
    holds, rels = np.array(holds), np.array(rels)
    rot_w = w[np.isin(st, [1, -1])]; drv_v = v[st == 2]
    print(f"--- {c}: |w| median {np.nanmedian(np.abs(rot_w)):.0f}  drive v median {np.nanmedian(drv_v):.0f} p90 {np.nanpercentile(drv_v,90):.0f}")
    print(f"   holds n={len(holds)} pct10/25/50/75/90 = {np.percentile(holds,[10,25,50,75,90]).round(2)}")
    print(f"   release(rotate) n={len(rels)} pct10/25/50/75/90 = {np.percentile(rels,[10,25,50,75,90]).round(2)}")
    print(f"   direct reversals (tap without visible drive): {taps}")
    res[c] = (holds, rels)
np.save(f"{d}/segments.npy", np.array([np.concatenate([r[0] for r in res.values()]), np.concatenate([r[1] for r in res.values()])], dtype=object), allow_pickle=True)
