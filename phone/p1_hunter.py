"""Scripted baseline for 1P mode: rotate; tap when the barrel lines up with the nearest enemy.

usage: python phone/p1_hunter.py [max_s] [out_dir] [--replay]
"""
import sys
import time

sys.path.insert(0, "phone")
import numpy as np  # noqa: E402

from live import Controller, Recorder, angdiff, client  # noqa: E402
from p1_vision import ammo, frame_mask  # noqa: E402
from tank_tracker import TankTracker  # noqa: E402
from vision import detect_tanks  # noqa: E402

LEAD = 0.04
max_s = float(sys.argv[1]) if len(sys.argv) > 1 else 60
out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
replay = "--replay" in sys.argv

tr = TankTracker()
with client() as c:
    if replay:
        c.tap(980, 360, hold=0.12)
    rec = Recorder(c, out) if out else None
    ctl = Controller(c, rec)
    t0 = time.time()
    last, hist, last_shot, shots = None, [], 0.0, 0
    while time.time() - t0 < max_s:
        if not c.wait_frame(after=last, timeout=0.5):
            continue
        img, last, host_t = c.latest()
        det = detect_tanks(img, mask=frame_mask(img))
        am = ammo(img)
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
        enemies = {k: v for k, v in det.items() if k != "red" and am[k][0] > 0}
        alive = [k for k in ("yellow", "blue", "green") if am[k][0] > 0]
        if not alive and time.time() - t0 > 4:
            print("all enemies dead")
            break
        if not enemies or am["red"][0] == 0 or abs(w) < 100 or time.time() - last_shot < 0.3:
            continue
        pred = h + w * (LEAD + time.time() - host_t)
        best = None
        for k, (ex, ey, *_r) in enemies.items():
            d = np.hypot(ex - x, ey - y)
            tol = max(4.0, np.degrees(np.arctan2(22, d)))
            err = abs(angdiff(np.degrees(np.arctan2(ey - y, ex - x)), pred))
            if err < tol and (best is None or d < best[0]):
                best = (d, k)
        if best:
            ctl.tap("red", hold=0.05, target=best[1])
            shots += 1
            last_shot = time.time()
    if rec:
        rec.close()
print("shots", shots, "elapsed", round(time.time() - t0, 1))
