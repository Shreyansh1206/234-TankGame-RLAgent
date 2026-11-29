"""Closed-loop: rotate red until it faces a target point, then hold for a while. Repeats for each target.

usage: python phone/exp_drive_to.py OUT 'x1,y1,hold1;x2,y2,hold2;...' [--replay]
"""
import sys
import time

sys.path.insert(0, "phone")
import numpy as np  # noqa: E402

from live import Controller, Recorder, angdiff, client  # noqa: E402
from p1_vision import frame_mask  # noqa: E402
from tank_tracker import TankTracker  # noqa: E402
from vision import detect_tanks  # noqa: E402

out = sys.argv[1]
targets = [tuple(float(v) for v in s.split(",")) for s in sys.argv[2].split(";")]
LEAD = 0.04
tr = TankTracker()
with client() as c:
    if "--replay" in sys.argv:
        c.tap(980, 360, hold=0.12)
        time.sleep(1.0)
    rec = Recorder(c, out)
    ctl = Controller(c, rec)
    last, hist = None, []
    for tx, ty, hold in targets:
        t_aim = time.time()
        while time.time() - t_aim < 6:
            if not c.wait_frame(after=last, timeout=0.5):
                continue
            img, last, host_t = c.latest()
            det = detect_tanks(img, mask=frame_mask(img))
            if "red" not in det:
                continue
            p = tr.pose(img, "red", det["red"])
            if not p:
                continue
            x, y, h, _ = p
            hist = (hist + [(host_t, h)])[-4:]
            if len(hist) < 3:
                continue
            ts = np.array([q[0] for q in hist]); hs = np.degrees(np.unwrap(np.radians([q[1] for q in hist])))
            w = np.polyfit(ts - ts[0], hs, 1)[0]
            if abs(w) < 100:
                continue
            pred = h + w * (LEAD + time.time() - host_t)
            bearing = np.degrees(np.arctan2(ty - y, tx - x))
            if abs(angdiff(bearing, pred)) < 6:
                ctl.down("red", target=(tx, ty), bearing=float(bearing), from_xy=(float(x), float(y)))
                time.sleep(hold)
                ctl.up("red")
                hist = []
                print(f"drove toward ({tx},{ty}) from ({x:.0f},{y:.0f}) bearing {bearing:.0f}")
                time.sleep(0.6)
                break
    time.sleep(1.0)
    rec.close()
