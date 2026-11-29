import sys, numpy as np
sys.path.insert(0, "phone")
from bot_stats_lib import clean_heading
COL = ["yellow", "blue", "green", "red"]
allm, allr = [], []
for d in sys.argv[1:]:
    S = np.load(f"{d}/state.npz"); t = S["t"]
    H = {c: clean_heading(S[c][:, 2]) for c in COL}
    for c in ["yellow", "blue", "green"]:
        am = S[c][:, 3]
        for i in np.nonzero(np.diff(am) < 0)[0] + 1:
            if am[i] == 0 and am[i - 1] > 1:  # death, not a shot
                continue
            j = max(i - 3, 0)  # pose ~0.1 s before HUD update
            if np.isnan(S[c][j, 0]) or np.isnan(H[c][j]): continue
            x, y, h = S[c][j, 0], S[c][j, 1], H[c][j]
            diffs = []
            for e in COL:
                if e == c or np.isnan(S[e][j, 0]) or S[e][j, 3] == 0 and e != "red": continue
                b = np.degrees(np.arctan2(S[e][j, 1] - y, S[e][j, 0] - x))
                diffs.append((abs((h - b + 180) % 360 - 180), np.hypot(S[e][j, 0] - x, S[e][j, 1] - y)))
            if diffs:
                m = min(diffs); allm.append(m[0]); allr.append(m[1])
allm = np.array(allm)
print(f"shots analysed: {len(allm)}")
print("min |heading - bearing to nearest-in-angle enemy| percentiles 10/25/50/75/90:", np.percentile(allm, [10, 25, 50, 75, 90]).round(1))
print("fraction within 10 deg:", np.mean(allm < 10).round(2), " within 20:", np.mean(allm < 20).round(2))
# random baseline: uniform heading vs 2-3 enemies -> expected min diff
rng = np.random.default_rng(0); base = np.min(np.abs(rng.uniform(-180, 180, (100000, 3))), 1)
print("random baseline (3 enemies) within 10:", np.mean(base < 10).round(2), " within 20:", np.mean(base < 20).round(2), "median", np.median(base).round(1))
