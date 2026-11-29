"""Second-level clustering of samples whose first-level cluster was an arena: richer features, more clusters, 2 tiles each for purity review."""
import glob, json, os, sys, numpy as np, cv2
from sklearn.cluster import KMeans
K = int(sys.argv[1]); lab = np.load("data/yt/cluster_labels.npy"); ids = json.load(open("data/yt/cluster_ids.json")); names = json.load(open("data/yt/cluster_names.json"))
arena_c = {int(k) for k, v in names.items() if v["kind"] == "arena"}
F, order = [], []
for f in sorted(glob.glob("data/yt/thumbs/*.npz")):
    d = np.load(f); vid = os.path.basename(f)[:-4]
    F.append(d["th"].reshape(len(d["th"]), -1).astype(np.float32) / 255.0); order += [(vid, float(t)) for t in d["t"]]
F = np.concatenate(F); assert len(F) == len(ids)
idx = np.array([i for i in range(len(F)) if int(lab[i]) in arena_c]); print(len(idx), "arena samples")
km = KMeans(K, n_init=3, random_state=0).fit(F[idx]); np.save("data/yt/refine_idx.npy", idx); np.save("data/yt/refine_lab.npy", km.labels_)
def frame(vid, t):
    c = cv2.VideoCapture(f"data/yt/raw/{vid}.mp4"); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = c.read(); c.release()
    return cv2.resize(im, (256, 144)) if ok else np.zeros((144, 256, 3), np.uint8)
rng = np.random.default_rng(0); tiles = []
for k in np.argsort(-np.bincount(km.labels_, minlength=K)):
    m = idx[km.labels_ == k]; d = ((F[m] - km.cluster_centers_[k]) ** 2).sum(1)
    pair = []
    for j, tag in ((m[np.argmin(d)], "ctr"), (rng.choice(m), "rnd")):
        im = frame(*order[j]); txt = f"r{k} n={len(m)} {tag}"
        cv2.putText(im, txt, (4, 18), 0, 0.55, (0, 0, 0), 4); cv2.putText(im, txt, (4, 18), 0, 0.55, (255, 255, 255), 1); pair.append(im)
    tiles.append(np.hstack(pair))
while len(tiles) % 12: tiles.append(np.zeros_like(tiles[0]))
for s in range(0, len(tiles), 12):
    cv2.imwrite(f"data/yt/refine_{s // 12}.jpg", np.vstack([np.hstack(tiles[i:i + 2]) for i in range(s, s + 12, 2)]))
print("sheets", len(tiles) // 12)
