"""Remove non-tank look-alike frames from the arena labels using negative seeds (audit-identified snake-game / racing segments).
usage: python data/yt/snake_filter.py seeds.json THRESH   (seeds.json = list of {video,start,end}); THRESH = max feature distance to a seed"""
import json, sys, numpy as np, cv2
seeds = json.load(open(sys.argv[1])); thr = float(sys.argv[2]) if len(sys.argv) > 2 else None
ids = json.load(open("data/yt/cluster_ids.json")); sn = json.load(open("data/yt/sample_names.json")); vids = list(dict.fromkeys(v for v, _ in ids)); F = []
for v in vids:
    d = np.load(f"data/yt/thumbs2/{v}.npz")["ct"]; F.append(np.stack([cv2.resize(x, (24, 17), interpolation=cv2.INTER_AREA) for x in d]).reshape(len(d), -1).astype(np.float32) / 255.0)
F = np.concatenate(F); assert len(F) == len(ids)
seed_idx = []
for r in seeds: seed_idx += [k for k, (v, t) in enumerate(ids) if v == r["video"] and r["start"] - 1 <= t <= r["end"] + 1]
arena_idx = np.array([k for k, n in enumerate(sn) if n]); A = F[arena_idx]; Sd = F[seed_idx]
d = np.concatenate([np.sqrt(((A[i:i + 2000, None, :] - Sd[None]) ** 2).sum(2)).min(1) for i in range(0, len(A), 2000)])
print(len(seed_idx), "seed samples; distance percentiles 1/3/5/8/10/15/25/50:", np.round(np.percentile(d, [1, 3, 5, 8, 10, 15, 25, 50]), 2))
if thr is None:
    rng = np.random.default_rng(0); tiles = []
    for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8)):
        m = np.nonzero((d >= lo) & (d < hi))[0]; print(lo, hi, len(m))
        for j in (rng.choice(m, min(4, len(m)), replace=False) if len(m) else []):
            v, t = ids[arena_idx[j]]; c = cv2.VideoCapture(f"data/yt/raw/{v}.mp4"); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = c.read(); c.release()
            im = cv2.resize(im, (200, 125)); cv2.putText(im, f"d{lo}-{hi}", (3, 13), 0, 0.45, (0, 0, 255), 2); tiles.append(im)
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite("/tmp/claude-1000/snake_bands.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
else:
    drop = arena_idx[d < thr]; sn2 = list(sn)
    for k in drop: sn2[int(k)] = None
    json.dump(sn2, open("data/yt/sample_names.pre_snake.json", "w")) if False else None
    json.dump(sn, open("data/yt/sample_names.pre_snake.json", "w")); json.dump(sn2, open("data/yt/sample_names.json", "w")); print("dropped", len(drop), "of", len(arena_idx), "arena samples")
