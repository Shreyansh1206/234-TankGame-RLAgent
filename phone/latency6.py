"""Measure the real decision->effect delay of the live loop on the phone.
Presses the BLUE middle button N times through scrcpy; for every frame logs (pts, host time, button brightness).
Delay = pts(first frame where the button lights up) - pts(latest frame at the moment the press was sent).
usage: PHONE_SERIAL=... python phone/latency6.py [--start-tile] [--n 30]"""
import json, sys, os, time, threading
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import record
from ace_live import layout_offset

n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 30
with record.client() as c:
    c.wait_frame(timeout=5); img, _, _ = c.latest(); off = layout_offset(img); bx, by = 1480 + off, 360
    if "--start-tile" in sys.argv:
        c.down(260 + off, 120, 9); time.sleep(0.15); c.up(260 + off, 120, 9); time.sleep(3.0)
    rows, stop = [], threading.Event()

    def rec():
        last = None
        while not stop.is_set():
            if c.wait_frame(after=last, timeout=0.5):
                im, last, t = c.latest(); pts = c.latest_pts()
                rows.append((pts, t, float(im[by - 30:by + 30, bx - 30:bx + 30].mean())))
    th = threading.Thread(target=rec); th.start(); time.sleep(1.0)
    rng = np.random.default_rng(0); ev = []
    for i in range(n):
        pts0 = c.latest_pts(); t0 = time.time(); c.down(bx, by, 22); ev.append((t0, pts0))
        time.sleep(0.15); c.up(bx, by, 22); time.sleep(rng.uniform(0.6, 1.2))
    time.sleep(0.5); stop.set(); th.join()
json.dump(dict(rows=rows, events=ev), open("captures/rules6/latency6.json", "w"))
R = np.array(rows); P, B = R[:, 0], R[:, 2]
base = np.median(B); dl = []
for t0, pts0 in ev:
    idx = np.where((P > pts0) & (B > base + 0.5 * (B.max() - base)))[0]
    if len(idx): dl.append(P[idx[0]] - pts0)
dl = np.array(dl)
print(f"frames {len(rows)}, fps {len(rows) / (R[-1, 1] - R[0, 1]):.1f}, presses detected {len(dl)}/{n}")
print(f"decision->button-lit delay: median {np.median(dl) * 1000:.0f} ms ({np.median(dl) * 30:.1f} ticks), p10 {np.percentile(dl, 10) * 1000:.0f} ms, p90 {np.percentile(dl, 90) * 1000:.0f} ms")
