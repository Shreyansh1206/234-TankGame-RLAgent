"""Multiplayer-arena experiments with closed-loop control of any tank, while recording.

usage: python phone/exp_mp.py OUT CMD [CMD ...]
  tap:X,Y                 tap a screen point (e.g. tap:980,360 replay / tap:320,320 arena 1)
  wait:S                  sleep S seconds
  probe:COLOR:PERIOD:DUR  tap COLOR's button every PERIOD s for DUR s (fire-lock probe)
  drive:COLOR:X:Y:HOLD    rotate COLOR until it faces (X,Y), then hold the button HOLD s
  fire:COLOR:X:Y          rotate COLOR until it faces (X,Y), then tap once
  burst:COLOR:PERIOD:N     aim COLOR along its longest clear line (no rocks/bushes/sprouts), then tap N times
  sched:COLOR=SEG,SEG;COLOR=...   parallel tap schedules; SEG = PERIODxDUR (tap every PERIOD s for DUR s)
                          or iDUR (idle). e.g. sched:red=0.1x3,i2,0.1x3;blue=0.3x12
  pos                     print current tank poses
"""
import threading
import json
import sys
import time

sys.path.insert(0, "phone")
import numpy as np  # noqa: E402

from live import Controller, Recorder, angdiff, client  # noqa: E402
from vision import detect_tanks  # noqa: E402

LEAD = 0.04
out, cmds = sys.argv[1], sys.argv[2:]


def clear_dir(x, y):
    """Bearing (deg) of the longest line from (x,y) free of rocks, bushes and sprouts (sim map)."""
    sys.path.insert(0, ".")
    from sim.game import SHELL_QUERY, TanksGame
    from sim.params import mp_params
    g = TanksGame(mp_params(mp_bush_blocks_shells=True, players=("red",)), seed=0)
    g.space.remove(g.tanks["red"].shape)
    best, bl = 0.0, -1
    for a in range(0, 360, 3):
        d = (np.cos(np.radians(a)), np.sin(np.radians(a)))
        hit = g.space.segment_query_first((x + d[0] * 30, y + d[1] * 30), (x + d[0] * 1500, y + d[1] * 1500), 22, SHELL_QUERY)
        L = 1500 if hit is None else hit.alpha * 1470
        if L > bl:
            best, bl = a, L
    return float(best), float(bl)


def poses(c, last):
    if not c.wait_frame(after=last, timeout=0.5):
        return None, last, None
    img, last, host_t = c.latest()
    return detect_tanks(img), last, host_t


def face(c, ctl, col, tx, ty, timeout=8.0, tol=5.0):
    """Wait until COLOR's predicted heading points at (tx,ty). Returns pose at that moment or None."""
    last, hist, t0 = None, [], time.time()
    while time.time() - t0 < timeout:
        det, last, host_t = poses(c, last)
        if not det or col not in det:
            continue
        x, y, h, _ = det[col]
        hist = (hist + [(host_t, h)])[-4:]
        if len(hist) < 3:
            continue
        ts = np.array([q[0] for q in hist])
        hs = np.degrees(np.unwrap(np.radians([q[1] for q in hist])))
        w = np.polyfit(ts - ts[0], hs, 1)[0]
        if abs(w) < 100:          # not rotating (yet)
            continue
        pred = h + w * (LEAD + time.time() - host_t)
        bearing = np.degrees(np.arctan2(ty - y, tx - x))
        if abs(angdiff(bearing, pred)) < tol:
            return (float(x), float(y), float(h), float(bearing))
    return None


with client() as c:
    rec = Recorder(c, out)
    ctl = Controller(c, rec)
    log = []
    for cmd in cmds:
        p = cmd.split(":")
        k = p[0]
        if k == "tap":
            x, y = map(float, p[1].split(","))
            c.tap(x, y, hold=0.12)
            rec.event("screen_tap", "none", x=x, y=y)
        elif k == "wait":
            time.sleep(float(p[1]))
        elif k == "probe":
            col, per, dur = p[1], float(p[2]), float(p[3])
            t0 = time.time()
            while time.time() - t0 < dur:
                ctl.tap(col, hold=0.06)
                time.sleep(max(0.0, per - 0.06))
        elif k in ("drive", "fire"):
            col, tx, ty = p[1], float(p[2]), float(p[3])
            r = face(c, ctl, col, tx, ty)
            if r is None:
                print(f"{cmd}: could not aim")
                log.append((cmd, None))
                continue
            if k == "drive":
                hold = float(p[4])
                ctl.down(col, target=(tx, ty), from_pose=r)
                time.sleep(hold)
                ctl.up(col)
            else:
                ctl.tap(col, hold=0.06, target=(tx, ty), from_pose=r)
            print(f"{cmd}: from ({r[0]:.0f},{r[1]:.0f}) heading {r[2]:.0f} bearing {r[3]:.0f}")
            log.append((cmd, r))
            time.sleep(0.3)
        elif k == "burst":
            col, per, n = p[1], float(p[2]), int(p[3])
            hold = float(p[4]) if len(p) > 4 else 0.06
            det, _, _ = poses(c, None)
            if not det or col not in det:
                print(f"{cmd}: {col} not visible")
                continue
            x, y = det[col][:2]
            a, L = clear_dir(x, y)
            tx, ty = x + np.cos(np.radians(a)) * 300, y + np.sin(np.radians(a)) * 300
            r = face(c, ctl, col, tx, ty, tol=4)
            if r is None:
                print(f"{cmd}: could not aim")
                continue
            t0 = time.time()
            for i in range(n):
                ctl.tap(col, hold=hold, burst=cmd)
                time.sleep(max(0.0, per - hold))
            print(f"{cmd}: {col} at ({x:.0f},{y:.0f}) clear bearing {a:.0f} ({L:.0f}px), {n} taps in {time.time()-t0:.2f}s")
            log.append((cmd, (x, y, a, L)))
            time.sleep(1.5)
        elif k == "sched":
            def run_sched(col, segs):
                for seg in segs:
                    if seg.startswith("i"):
                        time.sleep(float(seg[1:]))
                        continue
                    per, dur = map(float, seg.split("x"))
                    t0 = time.time()
                    while time.time() - t0 < dur:
                        ctl.tap(col, hold=0.06, sched=seg)
                        time.sleep(max(0.0, per - 0.06))
            ths = []
            for part in cmd[len("sched:"):].split(";"):
                col, segs = part.split("=")
                ths.append(threading.Thread(target=run_sched, args=(col, segs.split(","))))
            for th in ths:
                th.start()
            for th in ths:
                th.join()
        elif k == "pos":
            det, _, _ = poses(c, None)
            print({k2: tuple(round(v, 1) for v in val[:3]) for k2, val in (det or {}).items()})
    time.sleep(0.5)
    rec.close(meta={"cmds": cmds, "log": log})
