"""Closed-loop aiming experiment: shooter fires at target several times.

usage: python phone/exp_aim.py OUT SHOOTER_SPAWN TARGET_SPAWN [shots] [lead_s] [duration]
spawn ids: TL TR BL BR
"""
import sys
import time

sys.path.insert(0, "phone")
import numpy as np  # noqa: E402

from live import Controller, PoseStream, Recorder, angdiff, client  # noqa: E402

SPAWNS = {"TL": (340, 158), "TR": (1255, 96), "BL": (413, 608), "BR": (1292, 639)}

out, s_id, t_id = sys.argv[1], sys.argv[2], sys.argv[3]
shots = int(sys.argv[4]) if len(sys.argv) > 4 else 6
LEAD = float(sys.argv[5]) if len(sys.argv) > 5 else 0.13
DURATION = float(sys.argv[6]) if len(sys.argv) > 6 else 25

with client() as c:
    c.tap(980, 360, hold=0.12)  # replay
    rec = Recorder(c, out)
    ctl = Controller(c, rec)
    t_start = time.time()
    time.sleep(3.0)
    ps = PoseStream(c)
    # identify colours by spawn position
    who = {}
    while len(who) < 4 and time.time() - t_start < 8:
        r = ps.next()
        if not r:
            continue
        for col, (x, y, h) in r[2].items():
            sid = min(SPAWNS, key=lambda k: np.hypot(SPAWNS[k][0] - x, SPAWNS[k][1] - y))
            who[sid] = col
    print("spawn colours:", who)
    shooter, target = who[s_id], who[t_id]
    ps.refine = {shooter}
    while time.time() - t_start < 4.2:  # firing lock during intro
        ps.next()
    fired, last_shot = 0, 0.0
    log = []
    while time.time() - t_start < DURATION and fired < shots:
        r = ps.next()
        if not r:
            continue
        pts, host_t, poses, _ = r
        if shooter not in poses or target not in poses:
            continue
        sx, sy, h = poses[shooter]
        tx, ty, _ = poses[target]
        w = ps.omega(shooter)
        if abs(w) < 100 or time.time() - last_shot < 0.45:
            continue
        bearing = np.degrees(np.arctan2(ty - sy, tx - sx))
        age = time.time() - host_t  # frame already this old when we act
        pred = h + w * (LEAD + age)
        if abs(angdiff(bearing, pred)) < 7:
            ctl.tap(shooter, hold=0.05, heading=h, omega=w, bearing=bearing, pred=pred,
                    shooter_xy=(sx, sy), target_xy=(tx, ty))
            log.append((round(h, 1), round(w), round(bearing, 1)))
            fired += 1
            last_shot = time.time()
    time.sleep(2.0)
    rec.close({"who": who, "shooter": shooter, "target": target, "lead": LEAD})
print("shots:", log)
