"""Replay a real recording's red button presses in the simulator and compare trajectories.

usage: python -m sim.validate captures/d1_drive [latency_s] [--video]
"""
from __future__ import annotations

import json
import math
import sys

import cv2
import numpy as np

sys.path.insert(0, "phone")
from p1_vision import barriers  # noqa: E402

from .game import TanksGame  # noqa: E402
from .params import TICK, Params  # noqa: E402
from .render import render  # noqa: E402


def round_start_from_barriers(d, t, p: Params, n=60):
    """Fit the time offset of the vertical-barrier triangle wave to the recording."""
    from .game import _tri
    obs = []
    for i in range(0, min(len(t), n * 3), 3):
        bars = barriers(cv2.imread(f"{d}/f{i:04d}.jpg"))
        vs = [b for b in bars if b[3] > b[2]]
        if len(vs) == 2:
            obs.append((t[i], min(v[1] for v in vs)))
    obs = np.array(obs)
    best = None
    for off in np.arange(-3, 3, 0.005):
        pred = np.array([_tri(tt - off, *p.vbar_range, p.vbar_speed, p.vbar_range[1], -1)[0] for tt in obs[:, 0]])
        err = np.mean((pred - obs[:, 1]) ** 2)
        if best is None or err < best[0]:
            best = (err, off)
    return best[1], math.sqrt(best[0])


def main():
    d = sys.argv[1]
    latency = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0.07
    video = "--video" in sys.argv
    L = json.load(open(f"{d}/log.json"))
    t = np.array(L["pts"])
    off = np.median(np.array(L["frames"]) - t)
    F = np.load(f"{d}/fine.npz")
    p = Params()
    t0, rms = round_start_from_barriers(d, t, p)
    print(f"round start at pts {t0:.3f} (barrier fit rms {rms:.1f}px)")
    presses = []
    state = False
    for e in L["events"]:
        if e[2] != "red":
            continue
        presses.append((e[0] - off - t0 + latency, e[1] == "down"))
    g = TanksGame(p, seed=0, bots=False)
    real = F["red"]
    rows, k = [], 0
    vw = None
    if video:
        vw = cv2.VideoWriter(f"{d}/sim_vs_real.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (800, 720))
    while g.t < (t[-1] - t0):
        while k < len(presses) and presses[k][0] <= g.t + 1e-9:
            state = presses[k][1]
            k += 1
        g.step(red_press=state)
        # real sample nearest to this sim time
        i = int(np.abs((t - t0) - g.t).argmin())
        tk = g.tanks["red"]
        rows.append((g.t, tk.body.position.x, tk.body.position.y, tk.heading, *real[i, :3]))
        if vw is not None:
            simg = render(g, 0.5)
            rimg = cv2.resize(cv2.imread(f"{d}/f{i:04d}.jpg"), (800, 360))
            cv2.putText(rimg, "REAL", (90, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(simg, "SIM", (90, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            vw.write(np.vstack([rimg, simg]))
    if vw is not None:
        vw.release()
    a = np.array(rows)
    ok = ~np.isnan(a[:, 4])
    pe = np.hypot(a[ok, 1] - a[ok, 4], a[ok, 2] - a[ok, 5])
    he = np.abs((a[ok, 3] - a[ok, 6] + 180) % 360 - 180)
    print(f"compared {ok.sum()} ticks: position err median {np.median(pe):.1f}px p90 {np.percentile(pe, 90):.1f}px max {pe.max():.1f}px;"
          f" heading err median {np.median(he):.1f}° p90 {np.percentile(he, 90):.1f}°")
    for row in a[ok][::15]:
        print(f"t={row[0]:5.2f}  sim=({row[1]:6.1f},{row[2]:6.1f},{row[3]:6.1f})  real=({row[4]:6.1f},{row[5]:6.1f},{row[6]:6.1f})")
    np.save(f"{d}/sim_vs_real.npy", a)


if __name__ == "__main__":
    main()
