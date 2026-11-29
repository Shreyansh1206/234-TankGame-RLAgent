"""Template-refined poses for all tanks in a 1P recording -> fine.npz"""
import sys, json, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from vision import detect_tanks, COLORS
from p1_vision import barriers, frame_mask
from tank_tracker import TankTracker
from concurrent.futures import ProcessPoolExecutor
TR = None
def one(path):
    global TR
    TR = TR or TankTracker()
    img = cv2.imread(path); det = detect_tanks(img, mask=frame_mask(img))
    row = []
    for c in COLORS:
        p = TR.pose(img, c, det[c]) if c in det else None
        row += list(p) if p else [np.nan] * 4
    return row
if __name__ == "__main__":
    d = sys.argv[1]; L = json.load(open(f"{d}/log.json")); t = np.array(L["pts"])
    with ProcessPoolExecutor(14) as ex:
        rows = list(ex.map(one, [f"{d}/f{i:04d}.jpg" for i in range(len(t))], chunksize=32))
    a = np.array(rows, float)
    np.savez(f"{d}/fine.npz", t=t, **{c: a[:, k*4:k*4+4] for k, c in enumerate(COLORS)})
    print("saved", a.shape)
