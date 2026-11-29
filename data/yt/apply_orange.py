"""Drop snake-game keyframes (orange-border signature) from the arena labels. Run after extend2.py + orange_scan.py."""
import json, numpy as np
sn = json.load(open("data/yt/sample_names.json")); fr = np.load("data/yt/orange_full.npy"); n0 = sum(x is not None for x in sn)
for k in range(len(sn)):
    if sn[k] and k < len(fr) and not np.isnan(fr[k]) and 0.012 <= fr[k] < 0.0295: sn[k] = None
json.dump(sn, open("data/yt/sample_names.json", "w")); print("orange filter: arena samples", n0, "->", sum(x is not None for x in sn))
