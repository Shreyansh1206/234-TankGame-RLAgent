"""Press detection straight from the on-screen buttons (they light up while pressed).

A released button shows a dark/coloured disc with a muted hand icon; a pressed button shows a bright white disc.
Works on any resolution: positions are given in the 1600x720 phone/sim coordinate system and scaled.
Frames where the arena is not visible (menus, result screens: purple at the button spots) are reported as absent.

usage (accuracy test on an emulator recording, optionally degraded like YouTube footage):
  python phone/button_press.py --dir captures/emu_r3 [--scale 0.7] [--crf 30] [--drop 0.05]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from press_recovery import COLORS, load_frames, match, truth_downs  # noqa: E402

# disc centres in phone coords (x includes the 72 px camera bar offset used by emulator frames)
BUTTONS = {"yellow": (190, 100), "blue": (1480, 100), "red": (190, 620), "green": (1480, 620)}
OFF = 72.0


def button_features(img, centres=BUTTONS, off=OFF):
    """Median (H, S, V) of the button disc for every colour."""
    s = img.shape[1] / (1528.0 if off else 1600.0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    r = max(2, int(round(18 * s)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (xx ** 2 + yy ** 2) <= r * r
    out = {}
    for c, (x, y) in centres.items():
        cx, cy = int(round((x - off) * s)), int(round(y * s))
        patch = hsv[cy - r:cy + r + 1, cx - r:cx + r + 1]
        if patch.shape[:2] != disc.shape:
            out[c] = None
            continue
        p = patch[disc]
        white = float(np.mean((p[:, 1] < 70) & (p[:, 2] > 200)))      # share of white pixels (pressed = white disc)
        out[c] = (float(np.median(p[:, 0])), float(np.median(p[:, 1])), white)
    return out


def states(frames, **kw):
    """-> {colour: array of 1 (pressed) / 0 (released) / -1 (buttons not visible)}"""
    n = len(frames)
    st = {c: np.full(n, -1, np.int8) for c in COLORS}
    for i, f in enumerate(frames):
        ft = button_features(f, **kw)
        if any(v is None for v in ft.values()):
            continue
        if any(120 <= h <= 150 and s_ > 120 for h, s_, v in ft.values()):   # purple menu background under a button
            continue
        for c, (h, s_, white) in ft.items():
            st[c][i] = 1 if white > 0.30 else 0
    return st


def rising_edges(on, times, min_len=1):
    ed = []
    for i in range(1, len(on)):
        if on[i] == 1 and on[i - 1] == 0:
            j = i
            while j < len(on) and on[j] == 1:
                j += 1
            if j - i >= min_len:
                ed.append(times[i])
    return ed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="captures/emu_r3")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--crf", type=int, default=0)
    ap.add_argument("--drop", type=float, default=0.0)
    a = ap.parse_args()
    log = json.load(open(f"{a.dir}/log.json"))
    n = len(log["frames"])
    with tempfile.TemporaryDirectory() as tmp:
        frames = load_frames(a.dir, n, a.scale, a.crf, tmp)
    host = np.array(log["frames"][: len(frames)])
    pts = np.array(log["pts"][: len(frames)]); pts = pts - pts[0]
    base = np.percentile(host - pts, 5)
    tru = truth_downs(log)
    tru = {c: [t - base for t in v] for c, v in tru.items()}
    keep = np.ones(len(frames), bool)
    if a.drop > 0:
        keep = np.random.default_rng(0).random(len(frames)) > a.drop
    idx = np.nonzero(keep)[0]
    st = states([frames[i] for i in idx])
    t_k = pts[idx]
    vis = np.mean([(st[c] >= 0).mean() for c in COLORS])
    print(f"scale {a.scale} crf {a.crf} drop {a.drop}: frame width {frames[0].shape[1]}, buttons visible in {vis:.2f} of frames")
    down = {c: rising_edges(st[c], t_k) for c in COLORS}
    # score only presses while the arena (buttons) was visible
    for lag in (0.04, 0.06, 0.08, 0.10):
        row = []
        for tick in (1, 2):
            tp = fp = fn = 0
            errs = []
            for c in COLORS:
                tc = [t for t in tru[c] if st[c][min(len(t_k) - 1, int(np.searchsorted(t_k, t + lag)))] >= 0]
                pairs, f_p, f_n = match([r - lag for r in down[c]], tc, tick / 30.0 + 0.004)
                tp += len(pairs); fp += f_p; fn += f_n
                errs += [(r - lag - t) * 1000 for r, t in pairs]
            row.append(f"+-{tick} tick P {tp / max(1, tp + fp):.3f} R {tp / max(1, tp + fn):.3f}")
        print(f"  lag {lag * 1000:.0f} ms: " + " | ".join(row) + (f" | median err {np.median(errs):+.0f} ms" if errs else ""))
