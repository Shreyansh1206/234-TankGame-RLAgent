"""Cluster the outlier samples (label -1) into K new clusters, append them to centers.npy (ids continue), render a montage to name them."""
import glob, json, os, sys, numpy as np, cv2
from sklearn.cluster import KMeans
K = int(sys.argv[1]); lab = np.load("data/yt/cluster_labels.npy"); ids = json.load(open("data/yt/cluster_ids.json"))
C = np.load("data/yt/centers.npy"); X = []
for f in sorted(glob.glob("data/yt/thumbs/*.npz")):
    th = np.load(f)["th"]; X.append(np.stack([cv2.resize(t, (16, 9), interpolation=cv2.INTER_AREA) for t in th]).reshape(len(th), -1).astype(np.float32) / 255.0)
X = np.concatenate(X); idx = np.nonzero(lab < 0)[0]; km = KMeans(K, n_init=3, random_state=0).fit(X[idx])
base = len(C); np.save("data/yt/centers.npy", np.concatenate([C, km.cluster_centers_])); np.save("data/yt/thr_keep.npy", np.load("data/yt/thr.npy"))
def frame(vid, t):
    c = cv2.VideoCapture(f"data/yt/raw/{vid}.mp4"); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = c.read(); c.release()
    return cv2.resize(im, (256, 144)) if ok else np.zeros((144, 256, 3), np.uint8)
tiles = []
for k in range(K):
    m = idx[km.labels_ == k]; j = m[np.argmin(((X[m] - km.cluster_centers_[k]) ** 2).sum(1))]; im = frame(*ids[j]); txt = f"c{base + k} n={len(m)}"
    cv2.putText(im, txt, (4, 18), 0, 0.6, (0, 0, 0), 4); cv2.putText(im, txt, (4, 18), 0, 0.6, (255, 255, 255), 1); tiles.append(im)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("data/yt/clusters_new.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])); print("new ids", base, "to", base + K - 1)
