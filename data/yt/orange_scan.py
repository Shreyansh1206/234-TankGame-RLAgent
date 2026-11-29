import json, numpy as np, cv2, multiprocessing as mp
ids = json.load(open("data/yt/cluster_ids.json")); sn = json.load(open("data/yt/sample_names.json"))
by = {}
for k, ((v, t), n) in enumerate(zip(ids, sn)):
    if n: by.setdefault(v, []).append((k, t))
def work(item):
    cv2.setNumThreads(1); v, lst = item; th = np.load(f"data/yt/thumbs/{v}.npz"); x0, y0, x1, y1 = th["rect"]
    cap = cv2.VideoCapture(f"data/yt/raw/{v}.mp4"); W, H = cap.get(3), cap.get(4); out = []
    for k, t in lst:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = cap.read()
        if not ok: out.append((k, np.nan)); continue
        im = im[int(y0 / 90 * H):int(np.ceil(y1 / 90 * H)), int(x0 / 160 * W):int(np.ceil(x1 / 160 * W))]; hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        out.append((k, float(((hsv[..., 0] >= 8) & (hsv[..., 0] <= 22) & (hsv[..., 1] >= 170) & (hsv[..., 2] >= 170)).mean())))
    cap.release(); return out
if __name__ == "__main__":
    fr = np.full(len(ids), np.nan, np.float32)
    with mp.Pool(12) as p:
        for out in p.imap_unordered(work, list(by.items())):
            for k, f in out: fr[k] = f
    np.save("data/yt/orange_full.npy", fr); a = fr[~np.isnan(fr)]
    h, e = np.histogram(a, bins=[0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.06, 0.2, 1]); print(len(a), list(zip(np.round(e[:-1], 3), h)))
