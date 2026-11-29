"""Label thumbnails of newly downloaded videos by k-NN against the already-labelled samples (keeps old ordering/labels intact)."""
import glob, json, os, sys, collections, numpy as np
from sklearn.neighbors import NearestNeighbors
ids = json.load(open("data/yt/cluster_ids.json")); names = json.load(open("data/yt/sample_names.json"))
old_vids = sorted({v for v, _ in ids}); assert len(ids) == len(names)
def feats(vid): d = np.load(f"data/yt/thumbs/{vid}.npz"); return d["th"].reshape(len(d["th"]), -1).astype(np.float32) / 255.0, [float(t) for t in d["t"]]
X = np.concatenate([feats(v)[0] for v in old_vids]); assert len(X) == len(ids)
key = lambda n: None if n is None else (n["arena"], n["layout"], n["players"])
K = 5
def vote(nbr_idx, dist):
    out = []
    for ii, dd in zip(nbr_idx, dist):
        c = collections.Counter(key(names[j]) for j in ii); k, n = c.most_common(1)[0]
        out.append((k, n, float(dd.mean())))
    return out
# hold-out check: 10% of old samples vs the rest
rng = np.random.default_rng(0); ho = rng.random(len(X)) < 0.1; nn = NearestNeighbors(n_neighbors=K).fit(X[~ho]); d, i = nn.kneighbors(X[ho]); tr = np.nonzero(~ho)[0]
res = vote(tr[i], d); truth = [key(names[j]) for j in np.nonzero(ho)[0]]
acc = np.mean([r[0] == t for r, t in zip(res, truth)]); art = [t is not None for t in truth]
print(f"hold-out accuracy {acc:.3f}; on arena samples {np.mean([r[0]==t for r,t,a in zip(res,truth,art) if a]):.3f}; arena recall {np.mean([r[0] is not None for r,a in zip(res,art) if a]):.3f}; false-arena rate {np.mean([r[0] is not None for r,a in zip(res,art) if not a]):.3f}")
thr = float(np.percentile([r[2] for r in res], 97) * 1.2)
new = sorted(f[len("data/yt/thumbs/"):-4] for f in glob.glob("data/yt/thumbs/*.npz") if f[len("data/yt/thumbs/"):-4] not in set(old_vids))
nn = NearestNeighbors(n_neighbors=K).fit(X); cnt = collections.Counter()
for v in new:
    F, ts = feats(v); d, i = nn.kneighbors(F); res = vote(i, d)
    for (k, n, md), t in zip(res, ts):
        nm = None
        if k is not None and md <= thr and n >= 3: nm = dict(kind="arena", game="tanks", layout=k[1], players=k[2], mode="unknown", arena=k[0]); cnt[k[0]] += 1
        ids.append((v, t)); names.append(nm)
json.dump(ids, open("data/yt/cluster_ids.json", "w")); json.dump(names, open("data/yt/sample_names.json", "w"))
print(len(new), "new videos;", sum(cnt.values()), "arena samples labelled:", dict(cnt.most_common(8)))
