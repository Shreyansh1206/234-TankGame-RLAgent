"""Track all tanks through a recorded experiment; returns arrays per color."""
import json, sys, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from vision import detect_tanks, COLORS, unwrap_deg
def track(d):
    lg = json.load(open(f"{d}/log.json")); ft = np.array(lg["frames"])
    res = {c: np.full((len(ft), 4), np.nan) for c in COLORS}
    for i in range(len(ft)):
        det = detect_tanks(cv2.imread(f"{d}/f{i:04d}.jpg"))
        for c, v in det.items(): res[c][i] = v
    return ft, res, lg["events"]
if __name__ == "__main__":
    ft, res, ev = track(sys.argv[1])
    for c in COLORS:
        a = res[c]; ok = ~np.isnan(a[:,0])
        print(f"{c:7s} detected {ok.mean()*100:5.1f}%  pos0=({a[ok][0,0]:.0f},{a[ok][0,1]:.0f})" if ok.any() else f"{c} none")
        if ok.sum() > 5:
            h = unwrap_deg(a[ok,2]); t = ft[ok]
            p = np.polyfit(t, h, 1); resid = h - np.polyval(p, t)
            print(f"        rate {p[0]:7.1f} deg/s  resid std {resid.std():.2f} deg  pos drift {np.ptp(a[ok,0]):.1f},{np.ptp(a[ok,1]):.1f}px")
