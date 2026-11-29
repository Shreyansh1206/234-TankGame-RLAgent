"""Record a multiplayer round on an emulator with random tapping on all tanks (test data for vision).

usage: python phone/emu_record.py SERIAL OUT DUR [--fresh]
  --fresh: restart the game and navigate to arena 1 (otherwise taps replay on the round-over screen)
"""
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, "phone")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from record import BUTTONS, PID  # noqa: E402
from scrcpy_client import ADB, ScrcpyClient  # noqa: E402

cv2.setNumThreads(1)
OFF = 72


def launch(serial):
    sh = lambda *a: subprocess.run([ADB, "-s", serial, "shell", *a], capture_output=True)
    sh("settings", "put", "system", "accelerometer_rotation", "0")
    sh("settings", "put", "system", "user_rotation", "1")
    sh("am", "force-stop", "com.ction.playergames")
    sh("monkey", "-p", "com.ction.playergames", "-c", "android.intent.category.LAUNCHER", "1")
    time.sleep(20)


def to_emu(c, x, y):
    k = c.width / 1528.0
    return (x - OFF) * k, y * k


if __name__ == "__main__":
    serial, out, dur = sys.argv[1], sys.argv[2], float(sys.argv[3])
    if "--fresh" in sys.argv:
        launch(serial)
    c = ScrcpyClient(max_size=764, max_fps=60, bit_rate=4_000_000, port=27400, serial=serial).start()
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    try:
        taps = [(1075, 442), (260, 320), (1296, 390), (320, 320)] if "--fresh" in sys.argv else [(980, 360)]
        for x, y in taps:
            c.tap(*to_emu(c, x, y), hold=0.12)
            time.sleep(2.5)
        rng = np.random.default_rng(0)
        pressed = {k: False for k in BUTTONS}
        nxt = {k: time.time() + rng.uniform(0.3, 1.5) for k in BUTTONS}
        last, log, t0 = None, [], time.time()
        while time.time() - t0 < dur:
            if not c.wait_frame(after=last, timeout=0.5):
                from emu_vision import round_over_emu
                im2 = c.latest()[0]
                if im2 is not None and round_over_emu(im2):      # round over: release buttons, hit replay
                    for col in BUTTONS:
                        c.up(*to_emu(c, *BUTTONS[col]), PID[col]); pressed[col] = False
                    c.tap(*to_emu(c, 980, 360), hold=0.12)
                    time.sleep(2.5)
                continue
            img, last, ht = c.latest()
            pts = c.latest_pts()
            i = len(log)
            cv2.imwrite(f"{out}/f{i:04d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ev = {}
            now = time.time()
            for col in BUTTONS:
                if "--human" in sys.argv:   # human-like taps: held 80-250 ms, gaps ~0.4-2 s
                    want = (now < nxt[col]) if pressed[col] else (now >= nxt[col])
                    if want != pressed[col]:
                        nxt[col] = now + (rng.uniform(0.08, 0.25) if want else 0.4 + rng.exponential(0.7))
                else:
                    want = rng.random() < (0.4 if pressed[col] else 0.06)
                if want != pressed[col]:
                    x, y = to_emu(c, *BUTTONS[col])
                    (c.down if want else c.up)(x, y, PID[col])
                    pressed[col] = want
                    ev[col] = want
            log.append((ht - t0, ev, pts))
        json.dump({"frames": [r[0] for r in log], "events": [r[1] for r in log], "pts": [r[2] for r in log]}, open(f"{out}/log.json", "w"))
    finally:
        for col in BUTTONS:
            c.up(*to_emu(c, *BUTTONS[col]), PID[col])
        c.stop()
    print(len(log), "frames")
