"""Link per-frame shell detections into tracks and summarise them."""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from vision import detect_bullets, detect_tanks  # noqa: E402

MAX_SPEED = 1100  # px/s gating


def detect_dir(d):
    L = json.load(open(f"{d}/log.json"))
    t = np.array(L.get("pts", L["frames"]))
    dets, tanks = [], []
    for i in range(len(t)):
        img = cv2.imread(f"{d}/f{i:04d}.jpg")
        tk = detect_tanks(img)
        tanks.append(tk)
        dets.append(detect_bullets(img, tk))
    return t, dets, tanks, L


def link(t, dets):
    """Greedy constant-velocity tracker. Returns list of tracks: dict(color, pts=[(t,x,y)])."""
    active, done = [], []
    for i, frame in enumerate(dets):
        used = set()
        for tr in active:
            tt, x, y = tr["pts"][-1]
            dt = t[i] - tt
            if len(tr["pts"]) >= 2:
                t0, x0, y0 = tr["pts"][-2]
                vx, vy = (x - x0) / (tt - t0), (y - y0) / (tt - t0)
                px, py, gate = x + vx * dt, y + vy * dt, 25
            else:
                px, py, gate = x, y, MAX_SPEED * dt
            best = None
            for j, (c, bx, by, _) in enumerate(frame):
                if j in used or c != tr["color"]:
                    continue
                dist = np.hypot(bx - px, by - py)
                if dist < gate and (best is None or dist < best[0]):
                    best = (dist, j)
            if best:
                used.add(best[1])
                c, bx, by, _ = frame[best[1]]
                tr["pts"].append((t[i], bx, by))
                tr["miss"] = 0
            else:
                tr["miss"] = tr.get("miss", 0) + 1
        for tr in [a for a in active if a["miss"] > 2]:
            active.remove(tr)
            done.append(tr)
        for j, (c, bx, by, _) in enumerate(frame):
            if j not in used:
                active.append({"color": c, "pts": [(t[i], bx, by)], "miss": 0})
    done += active
    out = []
    for tr in done:
        p = np.array(tr["pts"])
        if len(p) < 3:
            continue
        v = np.polyfit(p[:, 0], p[:, 1:], 1)[0]
        speed = float(np.hypot(*v))
        if speed < 200:  # not a shell (static particle / false positive)
            continue
        tr["v"], tr["speed"], tr["p"] = v, speed, p
        out.append(tr)
    return sorted(out, key=lambda tr: tr["p"][0, 0])


if __name__ == "__main__":
    d = sys.argv[1]
    t, dets, tanks, L = detect_dir(d)
    tracks = link(t, dets)
    for tr in tracks:
        p = tr["p"]
        ang = np.degrees(np.arctan2(tr["v"][1], tr["v"][0]))
        print(f"{tr['color']:7s} t {p[0,0]:6.2f}->{p[-1,0]:6.2f} ({len(p):2d} pts) "
              f"from ({p[0,1]:6.0f},{p[0,2]:4.0f}) to ({p[-1,1]:6.0f},{p[-1,2]:4.0f}) "
              f"speed {tr['speed']:6.0f} dir {ang:7.1f}")
