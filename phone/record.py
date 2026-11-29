"""Run a timed touch script on the phone while recording every frame.

Usage (as module):
    from record import run_script
    run_script(client, [(0.5, "down", "red"), (1.0, "up", "red")], duration=3, out="captures/exp1")

Frames are saved as JPEG (q=95) with a log.json holding frame timestamps and the
actual send-times of each touch event (all relative to recording start).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.dirname(__file__))
from scrcpy_client import ScrcpyClient  # noqa: E402

# Button centres in 1600x720 video space; pointer ids keep fingers independent
BUTTONS = {"yellow": (190, 100), "blue": (1480, 100), "red": (190, 620), "green": (1480, 620)}
PID = {"yellow": 1, "blue": 2, "red": 3, "green": 4}


def press(c: ScrcpyClient, action: str, player: str):
    x, y = BUTTONS[player]
    (c.down if action == "down" else c.up)(x, y, PID[player])


def run_script(c: ScrcpyClient, script, duration: float, out: str, pre_tap=None, pre_wait=0.0,
               keep_every: int = 1, quality: int = 95):
    if pre_tap:
        c.tap(*pre_tap, hold=0.12)
    time.sleep(pre_wait)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    frames, events, stop = [], [], threading.Event()

    def rec():
        last = None
        while not stop.is_set():
            if c.wait_frame(after=last, timeout=0.5):
                img, last, t = c.latest()
                if last % keep_every == 0:
                    frames.append((t, img, c.latest_pts()))

    th = threading.Thread(target=rec)
    th.start()
    t0 = time.time()
    for t, action, player in sorted(script, key=lambda e: e[0]):
        dt = t0 + t - time.time()
        if dt > 0:
            time.sleep(dt)
        press(c, action, player)
        events.append((time.time() - t0, action, player))
    time.sleep(max(0.0, t0 + duration - time.time()))
    stop.set()
    th.join()
    for i, (_, img, _) in enumerate(frames):
        cv2.imwrite(f"{out}/f{i:04d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    # 'frames': host receive time; 'pts': device capture time (both relative, seconds)
    json.dump({"frames": [t - t0 for t, _, _ in frames], "pts": [p - frames[0][2] for _, _, p in frames],
               "events": events}, open(f"{out}/log.json", "w"))
    return len(frames)


def client():
    # PHONE_SERIAL selects the device when the emulator is attached too
    return ScrcpyClient(max_size=1600, max_fps=60, bit_rate=12_000_000, serial=os.environ.get("PHONE_SERIAL"))


if __name__ == "__main__":
    # python phone/record.py OUT DURATION 'json-script'
    out, dur, script = sys.argv[1], float(sys.argv[2]), json.loads(sys.argv[3])
    with client() as c:
        n = run_script(c, script, dur, out)
    print(f"{n} frames -> {out}")
