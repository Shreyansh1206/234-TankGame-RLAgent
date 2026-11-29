"""Tap replay, record until the round-over screen appears (or max duration).
usage: python phone/exp_long.py OUT [max_s] [script-json]"""
import sys, time, json
sys.path.insert(0, "phone")
import cv2, numpy as np
from live import Recorder, Controller, client

def round_over(img):
    hsv = cv2.cvtColor(img[290:430, 900:1060], cv2.COLOR_BGR2HSV)
    cyan = (hsv[..., 0] > 85) & (hsv[..., 0] < 100) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)
    return cyan.mean() > 0.4

out = sys.argv[1]; max_s = float(sys.argv[2]) if len(sys.argv) > 2 else 120
script = json.loads(sys.argv[3]) if len(sys.argv) > 3 else []
with client() as c:
    c.tap(980, 360, hold=0.12)
    rec = Recorder(c, out); ctl = Controller(c, rec)
    t0 = time.time(); script = sorted(script); k = 0; ended = None
    while time.time() - t0 < max_s:
        el = time.time() - t0
        while k < len(script) and script[k][0] <= el:
            getattr(ctl, script[k][1])("red"); k += 1
        time.sleep(0.02)
        img, _, _ = c.latest()
        if el > 5 and round_over(img):
            ended = el; break
    time.sleep(1.0)
    rec.close({"ended": ended})
print("round over at", ended, "frames", len(rec.frames))
