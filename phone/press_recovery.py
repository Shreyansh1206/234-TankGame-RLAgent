"""Stage 0c: how well can button presses be recovered from video alone?

Ground truth: captures/emu_r1 (emulator round, random taps, exact press log in log.json).
Method (per tank, from tracked heading/position only):
  released -> rotates ~210 deg/s;   held -> heading constant (drives forward);
  every press reverses the rotation direction.
  => press-down = (rotating -> not rotating) transition, or a reversal of the rotation sign.
Optionally degrades the frames first (downscale + H.264 at a given CRF) to mimic YouTube footage.

usage: python phone/press_recovery.py [--scale 1.0] [--crf 0] [--dir captures/emu_r1] [--drop 0.0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from emu_vision import detect_tanks_emu  # noqa: E402

cv2.setNumThreads(1)
COLORS = ("red", "green", "blue", "yellow")


def load_frames(d, n, scale, crf, tmp):
    """Return list of BGR frames, optionally degraded through an H.264 round trip."""
    paths = [f"{d}/f{i:04d}.jpg" for i in range(n)]
    if scale == 1.0 and crf == 0:
        return [cv2.imread(p) for p in paths]
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    im0 = cv2.imread(paths[0])
    w = int(round(im0.shape[1] * scale / 2) * 2)
    h = int(round(im0.shape[0] * scale / 2) * 2)
    for i, p in enumerate(paths):
        cv2.imwrite(f"{tmp}/{i:05d}.png", cv2.resize(cv2.imread(p), (w, h), interpolation=cv2.INTER_AREA))
    out = f"{tmp}/v.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "30", "-i", f"{tmp}/%05d.png", "-c:v", "libx264",
                    "-crf", str(crf or 23), "-preset", "medium", "-pix_fmt", "yuv420p", out], check=True)
    cap, frames = cv2.VideoCapture(out), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    return frames


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def rotations(frames, idx, dets):
    """Per colour: list aligned with idx of the frame-to-frame rotation (deg, clockwise+) or None."""
    from rot_track import rotation, tank_mask
    out = {c: [None] * len(idx) for c in COLORS}
    prev = {c: None for c in COLORS}
    for n, i in enumerate(idx):
        im = frames[i]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        sc = im.shape[1] / 1528.0
        for c in COLORS:
            if c not in dets[n]:
                prev[c] = None
                continue
            m = tank_mask(im, hsv, c, dets[n][c][0], dets[n][c][1], sc)
            if m is not None and prev[c] is not None and idx[n] - prev[c][0] == 1:
                a, q = rotation(prev[c][1], m)
                if a is not None and q > 0.8:
                    out[c][n] = a
            prev[c] = (idx[n], m) if m is not None else None
    return out


def recover(times, rots, hold_w=110.0, min_hold=3):
    """Per colour: recovered press-down times from frame-to-frame rotation.
    Released tanks rotate ~210 deg/s; a held button stops the rotation and every press reverses its direction.
      * a pause (rotation ~0) of >= `min_hold` consecutive intervals = one press, timed at the pause start;
      * a 1-interval pause or a direct sign flip between rotating intervals = a short tap."""
    res = {}
    for c in COLORS:
        st = []          # per interval k (between frame k-1 and k): ('R', sign) | ('H',) | ('X',)
        for k in range(len(times)):
            dh = rots[c][k] if k else None
            dt = times[k] - times[k - 1] if k else 0.0
            if dh is None or not (0.012 < dt < 0.12):
                st.append(("X",)); continue
            w = abs(dh) / dt
            if 150.0 < w < 300.0:
                st.append(("R", 1 if dh > 0 else -1))
            elif w < hold_w and w < 150.0:
                st.append(("H",))
            else:
                st.append(("X",))
        for k in range(1, len(st) - 1):          # bridge isolated outliers inside a pause
            if st[k][0] != "H" and st[k - 1][0] == "H" and st[k + 1][0] == "H":
                st[k] = ("H",)
        for k in range(1, len(st) - 2):          # ... and two-interval glitches
            if st[k][0] != "H" and st[k + 1][0] != "H" and st[k - 1][0] == "H" and st[k + 2][0] == "H":
                st[k] = st[k + 1] = ("H",)
        downs = []
        k = 0
        last_sign = 0
        while k < len(st):
            if st[k][0] == "R":
                if last_sign and st[k][1] != last_sign:
                    downs.append(times[k])                      # direct flip: short tap
                last_sign = st[k][1]
                k += 1
            elif st[k][0] == "H":
                j = k
                while j < len(st) and st[j][0] == "H":
                    j += 1
                n = j - k
                nxt = st[j][1] if j < len(st) and st[j][0] == "R" else 0
                if n >= min_hold or (n == 1 and last_sign and nxt and nxt != last_sign):
                    downs.append(0.5 * (times[k - 1] + times[k]) if k else times[k])
                if nxt:
                    last_sign = nxt
                k = j
            else:
                last_sign = 0
                k += 1
        res[c] = (downs, {})
    return res


def truth_downs(log, with_hold=False):
    """Press-down times per colour (host clock) and, optionally, how long each press was held (s)."""
    out = {c: [] for c in COLORS}
    hold = {c: [] for c in COLORS}
    for t, ev in zip(log["frames"], log["events"]):
        for c, want in ev.items():
            if want:
                out[c].append(t); hold[c].append(None)
            elif hold[c] and hold[c][-1] is None:
                hold[c][-1] = t - out[c][-1]
    return (out, hold) if with_hold else out


def match(rec, tru, tol):
    """Greedy one-to-one match of recovered->true downs within tol seconds. Returns (pairs, fp, fn)."""
    rec, tru = sorted(rec), sorted(tru)
    used, pairs = set(), []
    for r in rec:
        best, bd = None, tol
        for j, t in enumerate(tru):
            if j in used:
                continue
            if abs(r - t) <= bd:
                best, bd = j, abs(r - t)
        if best is not None:
            used.add(best)
            pairs.append((r, tru[best]))
    return pairs, len(rec) - len(pairs), len(tru) - len(pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="captures/emu_r1")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--crf", type=int, default=0)
    ap.add_argument("--drop", type=float, default=0.0, help="fraction of frames randomly dropped (screen-recorder stutter)")
    a = ap.parse_args()
    log = json.load(open(f"{a.dir}/log.json"))
    n = len(log["frames"])
    with tempfile.TemporaryDirectory() as tmp:
        frames = load_frames(a.dir, n, a.scale, a.crf, tmp)
    times = np.array(log["frames"][: len(frames)])
    tru = truth_downs(log)
    if "pts" in log:      # use the video's own (uniform) clock; put the injected presses on it
        pts = np.array(log["pts"][: len(frames)]); pts = pts - pts[0]
        base = np.percentile(times - pts, 5)        # minimum transport delay host-arrival vs device-capture
        tru = {c: [t - base for t in v] for c, v in tru.items()}
        times = pts
    keep = np.ones(len(frames), bool)
    if a.drop > 0:
        keep = np.random.default_rng(0).random(len(frames)) > a.drop
    idx = np.nonzero(keep)[0]
    dets = [detect_tanks_emu(frames[i]) for i in idx]
    t_k = times[idx]
    seen = np.mean([len(d) for d in dets])
    rec = recover(t_k, rotations(frames, idx, dets))
    # the game reacts ~60-80 ms after the injected touch: search the lag that best aligns recovered with true presses
    best = None
    for lag in np.arange(0.0, 0.20, 0.0167):
        tot = sum(len(match([r - lag for r in rec[c][0]], tru[c], 0.05)[0]) for c in COLORS)
        if best is None or tot > best[0]:
            best = (tot, lag)
    lag = best[1]
    print(f"scale {a.scale} crf {a.crf} drop {a.drop}: frames {len(idx)}, tanks seen/frame {seen:.2f}, best lag {lag*1000:.0f} ms")
    # only score presses made while that tank was visibly alive around the press (dead/hidden tanks cannot be observed)
    all_true = sum(len(v) for v in tru.values())
    _, hold_all = truth_downs(log, with_hold=True)
    hold = {}
    for c in COLORS:
        keep_t, keep_h = [], []
        for t, hd in zip(tru[c], hold_all[c]):
            k = int(np.searchsorted(t_k, t + lag))
            if k >= 3 and k + 6 < len(dets) and all(c in dets[j] for j in range(k - 3, k + 6)):
                keep_t.append(t); keep_h.append(hd)
        tru[c], hold[c] = keep_t, keep_h
    print(f"scoring {sum(len(v) for v in tru.values())} of {all_true} presses (tank visible around the press)")
    n_true = sum(len(v) for v in tru.values())
    n_rec = sum(len(rec[c][0]) for c in COLORS)
    print(f"true press-downs {n_true}, recovered {n_rec}")
    bins = [("<2 frames (<67 ms)", 0, 0.067), ("2-4 frames", 0.067, 0.134), (">=4 frames (>=134 ms)", 0.134, 9)]
    for tol_ticks in (1, 2, 3):
        tol = tol_ticks / 30.0 + 0.004
        tp = fp = fn = 0
        errs = []
        hit = {b[0]: [0, 0] for b in bins}
        for c in COLORS:
            tc = tru[c]
            pairs, f_p, f_n = match([r - lag for r in rec[c][0]], tc, tol)
            tp += len(pairs); fp += f_p; fn += f_n
            errs += [(r - t) * 1000 for r, t in pairs]
            matched = {t for _, t in pairs}
            for t, hd in zip(tc, hold[c]):
                for nm, lo, hi in bins:
                    if hd is not None and lo <= hd < hi:
                        hit[nm][1] += 1; hit[nm][0] += t in matched
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        bt = "  ".join(f"{nm}: {h}/{n}={h / max(1, n):.2f}" for nm, (h, n) in hit.items())
        print(f"  +-{tol_ticks} tick: precision {pr:.3f} recall {rc:.3f} (median err {np.median(errs):+.0f} ms) | recall by hold: {bt}")
