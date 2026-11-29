"""Cluster keyframe thumbnails of all sampled videos; write montage sheets of cluster representatives for naming.
usage: python data/yt/cluster.py K"""
import glob, os, sys, numpy as np, cv2
from sklearn.cluster import KMeans
K = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ids, rows = [], []
for f in sorted(glob.glob("data/yt/thumbs/*.npz")):
    d = np.load(f); vid = os.path.basename(f)[:-4]
    th = d["th"]
    small = np.stack([cv2.resize(t, (16, 9), interpolation=cv2.INTER_AREA) for t in th]).reshape(len(th), -1).astype(np.float32) / 255.0
    ids += [(vid, float(t)) for t in d["t"]]; rows.append(small)
X = np.concatenate(rows); print(X.shape)
if os.path.exists("data/yt/centers.npy") and "--refit" not in sys.argv:      # assign new samples to the existing (named) clusters
    C = np.load("data/yt/centers.npy"); K = len(C)
    d2 = ((X[:, None, :] - C[None]) ** 2).sum(2) if len(X) < 20000 else None
    if d2 is None:
        lab = np.concatenate([((X[i:i + 4000, None, :] - C[None]) ** 2).sum(2).argmin(1) for i in range(0, len(X), 4000)])
    else: lab = d2.argmin(1)
    dmin = np.concatenate([((X[i:i + 4000, None, :] - C[None]) ** 2).sum(2).min(1) for i in range(0, len(X), 4000)])
    thr = float(np.load("data/yt/thr.npy")[0]); lab = np.where(dmin > thr, -1, lab); np.save("data/yt/cluster_dist.npy", dmin)
    print("assigned", int((lab >= 0).sum()), "samples; outliers (need review):", int((lab < 0).sum()))
    class _KM: cluster_centers_ = C
    km = _KM()
else:
    km = KMeans(K, n_init=3, random_state=0).fit(X); lab = km.labels_; np.save("data/yt/centers.npy", km.cluster_centers_)
np.save("data/yt/cluster_labels.npy", lab)
import json; json.dump(ids, open("data/yt/cluster_ids.json", "w"))
def frame(vid, t):
    c = cv2.VideoCapture(f"data/yt/raw/{vid}.mp4"); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = c.read(); c.release()
    return cv2.resize(im, (256, 144)) if ok else np.zeros((144, 256, 3), np.uint8)
order = np.argsort(-np.bincount(lab[lab >= 0], minlength=K)); tiles = []
for k in order:
    m = np.nonzero(lab == k)[0]; d = ((X[m] - km.cluster_centers_[k]) ** 2).sum(1); j = m[np.argmin(d)]
    im = frame(*ids[j]); txt = f"c{k} n={len(m)}"
    cv2.putText(im, txt, (4, 18), 0, 0.6, (0, 0, 0), 4); cv2.putText(im, txt, (4, 18), 0, 0.6, (255, 255, 255), 1); tiles.append(im)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
rowsim = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
import glob as _g
for f in _g.glob("data/yt/clusters_*.jpg"): os.remove(f)
for s in range(0, len(rowsim), 5): cv2.imwrite(f"data/yt/clusters_{s // 5}.jpg", np.vstack(rowsim[s:s + 5]))
print("order:", [int(k) for k in order]); print("sheets:", (len(rowsim) + 4) // 5)
