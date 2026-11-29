"""Fine clustering (K~120) of all arena-labelled samples for tank / not-tank review. Writes sheets data/yt/fine_N.jpg (16 clusters each, 3 frames per cluster)."""
import glob, json, os, sys, numpy as np, cv2
from sklearn.cluster import KMeans
K = int(sys.argv[1]); ids = json.load(open("data/yt/cluster_ids.json")); sn = json.load(open("data/yt/sample_names.json"))
F = []
for v in sorted({v for v, _ in ids}):
    d = np.load(f"data/yt/thumbs/{v}.npz"); F.append(d["th"].reshape(len(d["th"]), -1).astype(np.float32) / 255.0)
F = np.concatenate(F); assert len(F) == len(ids)
idx = np.array([i for i, n in enumerate(sn) if n]); print(len(idx), "arena-labelled samples")
km = KMeans(K, n_init=2, random_state=0).fit(F[idx]); lab = km.labels_
np.save("data/yt/fine_idx.npy", idx); np.save("data/yt/fine_lab.npy", lab); np.save("data/yt/fine_centers.npy", km.cluster_centers_)
def frame(vid, t):
    c = cv2.VideoCapture(f"data/yt/raw/{vid}.mp4"); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = c.read(); c.release()
    return cv2.resize(im, (170, 96)) if ok else np.zeros((96, 170, 3), np.uint8)
rng = np.random.default_rng(0); cells = []
for k in np.argsort(-np.bincount(lab, minlength=K)):
    m = idx[lab == k]; d = ((F[m] - km.cluster_centers_[k]) ** 2).sum(1); tiles = []
    for j in (m[np.argmin(d)], rng.choice(m), rng.choice(m)):
        tiles.append(frame(*ids[j]))
    cell = np.hstack(tiles); txt = f"f{k} n={len(m)}"
    cv2.putText(cell, txt, (3, 14), 0, 0.5, (0, 0, 0), 4); cv2.putText(cell, txt, (3, 14), 0, 0.5, (255, 255, 255), 1); cells.append(cell)
while len(cells) % 16: cells.append(np.zeros_like(cells[0]))
for s in range(0, len(cells), 16):
    cv2.imwrite(f"data/yt/fine_{s // 16}.jpg", np.vstack([np.hstack(cells[i:i + 2]) for i in range(s, s + 16, 2)]))
print("sheets", len(cells) // 16)
