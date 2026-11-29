"""Benchmark N emulators running the real game in parallel.

For each emulator: restart the game, open multiplayer arena 1 (4 players), then for DUR seconds stream
frames, run tank detection on every frame, and (optionally) drive all 4 tanks with a random policy.
Reports per emulator: stream fps, vision ms/frame, idle-tank rotation speed (deg/s, real game = ~210
when the game runs in real time), plus host CPU utilisation.

usage: python phone/emu_bench.py DUR SERIAL [SERIAL ...] [--act]
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time

sys.path.insert(0, "phone")
import numpy as np  # noqa: E402
import cv2  # noqa: E402
cv2.setNumThreads(1)

from record import BUTTONS, PID  # noqa: E402
from scrcpy_client import ADB, ScrcpyClient  # noqa: E402
from emu_vision import detect_tanks_emu  # noqa: E402
import multiprocessing as mp  # noqa: E402

OFF = 72  # emulator x = phone x - 72 (no camera-cutout bar)
SIZE = 764  # stream width (half resolution)


def cpu_times():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]


def run(serial, port, dur, act, out):
    sh = lambda *a: subprocess.run([ADB, "-s", serial, "shell", *a], capture_output=True)
    sh("settings", "put", "system", "accelerometer_rotation", "0")
    sh("settings", "put", "system", "user_rotation", "1")       # landscape (AVD is natively portrait)
    sh("am", "force-stop", "com.ction.playergames")
    sh("monkey", "-p", "com.ction.playergames", "-c", "android.intent.category.LAUNCHER", "1")
    time.sleep(20)
    c = ScrcpyClient(max_size=SIZE, max_fps=60, bit_rate=4_000_000, port=port, serial=serial).start()
    k = c.width / 1528.0   # touch coords are in streamed-frame pixels
    try:
        for x, y in ((1075, 442), (260, 320), (1296, 390), (320, 320)):
            c.tap((x - OFF) * k, y * k, hold=0.12)
            time.sleep(2.5)
        time.sleep(3.0)  # drop-in intro
        rng = np.random.default_rng(port)
        pressed = {k: False for k in BUTTONS}
        last, rows, vis = None, [], []
        t0 = time.time()
        while time.time() - t0 < dur:
            if not c.wait_frame(after=last, timeout=1.0):
                continue
            img, last, host_t = c.latest()
            pts = c.latest_pts()
            t1 = time.perf_counter()
            det = detect_tanks_emu(img)
            vis.append(time.perf_counter() - t1)
            rows.append((host_t, pts, {k: v[2] for k, v in det.items()}))
            if act:  # random one-button play for every tank (presses ~10% of frames, short holds)
                for col in BUTTONS:
                    want = rng.random() < (0.5 if pressed[col] else 0.08)
                    if want != pressed[col]:
                        x, y = BUTTONS[col]
                        (c.down if want else c.up)((x - OFF) * k, y * k, PID[col])
                        pressed[col] = want
        # rotation speed of tanks while not pressed: robust slope of unwrapped heading vs device time
        speeds = []
        for col in BUTTONS:
            seq = [(r[1], r[2][col]) for r in rows if col in r[2]]
            if len(seq) < 20:
                continue
            t = np.array([s[0] for s in seq]); h = np.degrees(np.unwrap(np.radians([s[1] for s in seq])))
            d = np.abs(np.diff(h) / np.maximum(np.diff(t), 1e-3))
            d = d[(d > 60) & (d < 400)]  # spinning segments only
            if len(d):
                speeds.append(float(np.median(d)))
        hts = np.array([r[0] for r in rows])
        out[serial] = dict(width=c.width, frames=len(rows), fps=len(rows) / (hts[-1] - hts[0]),
                           vis_ms=1000 * float(np.median(vis)), rot=float(np.median(speeds)) if speeds else None,
                           tanks_seen=float(np.mean([len(r[2]) for r in rows])))
    finally:
        c.stop()


if __name__ == "__main__":
    dur = float(sys.argv[1])
    serials = [s for s in sys.argv[2:] if not s.startswith("--")]
    act = "--act" in sys.argv
    out = mp.Manager().dict()
    ths = [mp.Process(target=run, args=(s, 27300 + i, dur, act, out)) for i, s in enumerate(serials)]
    for th in ths:
        th.start()
    time.sleep(20 + 4 * 2.5 + 3 + 2)
    a0, i0 = cpu_times()
    for th in ths:
        th.join()
    a1, i1 = cpu_times()
    print(f"N={len(serials)} act={act} host CPU busy {100 * (1 - (i1 - i0) / (a1 - a0)):.0f}%")
    for s in serials:
        r = out.get(s)
        if r:
            print(f"  {s}: {r['fps']:.1f} fps, vision {r['vis_ms']:.1f} ms/frame, idle rotation "
                  f"{r['rot'] if r['rot'] is None else round(r['rot'])} deg/s, tanks seen {r['tanks_seen']:.2f}")
        else:
            print(f"  {s}: FAILED")
