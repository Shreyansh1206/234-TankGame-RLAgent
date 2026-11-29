"""Label new videos by k-NN on CENTRE-crop features against all labelled samples (None = not a tank arena). Appends to cluster_ids.json / sample_names.json."""
import json, os, collections, numpy as np, cv2
from sklearn.neighbors import NearestNeighbors
ids = json.load(open("data/yt/cluster_ids.json")); names = json.load(open("data/yt/sample_names.json"))
old = list(dict.fromkeys(v for v, _ in ids)); oldset = set(old)
def feats(v):
    d = np.load(f"data/yt/thumbs2/{v}.npz"); return np.stack([cv2.resize(x, (24, 17), interpolation=cv2.INTER_AREA) for x in d["ct"]]).reshape(len(d["ct"]), -1).astype(np.float32) / 255.0, [float(t) for t in d["t"]]
X = np.concatenate([feats(v)[0] for v in old]); assert len(X) == len(ids)
key = lambda n: None if n is None else (n["arena"], n["layout"], n["players"])
K = 7
def vote(nbr, dist):
    out = []
    for ii, dd in zip(nbr, dist):
        c = collections.Counter(key(names[j]) for j in ii); k, n = c.most_common(1)[0]; out.append((k, n, float(dd.mean())))
    return out
rng = np.random.default_rng(0); ho = rng.random(len(X)) < 0.1
nn = NearestNeighbors(n_neighbors=K).fit(X[~ho]); d, i = nn.kneighbors(X[ho]); tr = np.nonzero(~ho)[0]; res = vote(tr[i], d)
truth = [key(names[j]) for j in np.nonzero(ho)[0]]; art = np.array([t is not None for t in truth])
pred_arena = np.array([(r[0] is not None and r[1] >= 5) for r in res])
print(f"hold-out: arena precision {np.mean(art[pred_arena]):.3f}  arena recall {np.mean(pred_arena[art]):.3f}  (n arena {art.sum()}, n pred {pred_arena.sum()})")
thr = float(np.percentile([r[2] for r in res], 97) * 1.2)
new = sorted(f[len("data/yt/thumbs2/"):-4] for f in __import__("glob").glob("data/yt/thumbs2/*.npz") if f[len("data/yt/thumbs2/"):-4] not in oldset and os.path.exists(f"data/yt/thumbs/{f[len('data/yt/thumbs2/'):-4]}.npz"))
nn = NearestNeighbors(n_neighbors=K).fit(X); cnt = collections.Counter()
for v in new:
    F, ts = feats(v); assert np.allclose(ts, np.load(f"data/yt/thumbs/{v}.npz")["t"], atol=1e-3)
    d, i = nn.kneighbors(F); res = vote(i, d)
    for (k, n, md), t in zip(res, ts):
        nm = None
        if k is not None and md <= thr and n >= 5: nm = dict(kind="arena", game="tanks", layout=k[1], players=k[2], mode="unknown", arena=k[0]); cnt[k[0]] += 1
        ids.append((v, t)); names.append(nm)
json.dump(ids, open("data/yt/cluster_ids.json", "w")); json.dump(names, open("data/yt/sample_names.json", "w"))
print(len(new), "new videos;", sum(cnt.values()), "tank-arena samples:", dict(cnt.most_common(10)))
