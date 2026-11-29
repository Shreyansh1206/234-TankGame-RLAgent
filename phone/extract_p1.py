"""Extract per-frame state from a 1P recording: tanks (coarse pose), ammo, barriers -> npz."""
import sys, json, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from vision import detect_tanks, COLORS
from p1_vision import ammo, barriers, frame_mask
from concurrent.futures import ProcessPoolExecutor

def one(path):
    img = cv2.imread(path)
    bars = barriers(img)
    det = detect_tanks(img, mask=frame_mask(img, bars))
    am = ammo(img)
    row = []
    for c in COLORS:
        v = det.get(c)
        row += list(v[:3]) if v else [np.nan] * 3
        row.append(am[c][0])
    return row

if __name__ == "__main__":
    d = sys.argv[1]
    L = json.load(open(f"{d}/log.json")); t = np.array(L["pts"])
    paths = [f"{d}/f{i:04d}.jpg" for i in range(len(t))]
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(one, paths, chunksize=32))
    a = np.array(rows, float)
    out = {"t": t}
    for k, c in enumerate(COLORS):
        out[c] = a[:, k * 4:k * 4 + 4]   # x, y, heading, ammo
    np.savez(f"{d}/state.npz", **out)
    print("saved", a.shape)
