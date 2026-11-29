"""Does game state help where it should? Compare the full model with the history-only model on rare-but-meaningful subsets of the test videos."""
import sys, numpy as np
sys.path.insert(0, "data/yt")
import bc_curve as B
d = np.load("data/yt/dataset/ffa.npz"); X, y, prev, vid = d["X"], d["y"].astype(np.float32), d["prev"].astype(np.int8), d["vid"]
ok = prev >= 0; X, y, prev, vid = X[ok], y[ok], prev[ok], vid[ok]
HC = [3, 4, 5, 6, 7, 8, 9]
threat = (X[:, 38] == 1) & (2 * X[:, 43] > 0.15) & (2 * X[:, 43] < 0.7) & (200 * X[:, 44] < 35)
aligned = (X[:, 11] == 1) & (X[:, 15] > 0.985) & (X[:, 14] < 0.28)               # nearest enemy in front of the barrel and within ~450 px
enemy_near = (X[:, 11] == 1) & (X[:, 14] < 0.28)
subs = {"all": np.ones(len(y), bool), "incoming shell (threat)": threat, "enemy lined up in front": aligned, "enemy within 450 px": enemy_near, "no enemy within 450 px": ~enemy_near}
res = {k: [] for k in subs}
nv = len(np.unique(vid))
for seed in range(4):
    rng = np.random.default_rng(seed); vids = rng.permutation(np.unique(vid)); n_te = int(0.25 * nv); te = np.isin(vid, vids[:n_te]); pool = vids[n_te:]
    va = np.isin(vid, pool[:len(pool) // 6]); tr = np.isin(vid, pool[len(pool) // 6:])
    full = B.train(X[tr], y[tr], X[va], y[va], 25, seed)(X[te]); hist = B.train(X[tr][:, HC], y[tr], X[va][:, HC], y[va], 25, seed)(X[te][:, HC])
    b = {s: float(y[tr & (prev == s)].mean()) for s in (0, 1)}; base = np.where(prev[te] == 1, b[1], b[0])
    for k, m in subs.items():
        mt = m[te]
        if mt.sum() < 50: continue
        res[k].append((int(mt.sum()), B.bce(base[mt], y[te][mt]) - B.bce(full[mt], y[te][mt]), B.bce(base[mt], y[te][mt]) - B.bce(hist[mt], y[te][mt]),
                       B.auc(full[mt & (prev[te] == 0)], y[te][mt & (prev[te] == 0)]), B.auc(hist[mt & (prev[te] == 0)], y[te][mt & (prev[te] == 0)])))
print(f"{len(y)} examples, {nv} videos; gain over the prev-state baseline (nats/example), mean over 4 splits")
print(f"{'subset':<28}{'n test':>8}{'full':>10}{'history':>10}{'full-hist':>11}   onset AUC full / history")
for k, v in res.items():
    if not v: continue
    a = np.array(v); print(f"{k:<28}{a[:, 0].mean():8.0f}{a[:, 1].mean():+10.4f}{a[:, 2].mean():+10.4f}{(a[:, 1] - a[:, 2]).mean():+11.4f}   {np.nanmean(a[:, 3]):.3f} / {np.nanmean(a[:, 4]):.3f}")
