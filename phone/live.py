"""Live closed-loop control on the phone + simultaneous frame recording.

The recorder writes every frame (JPEG) and a log with device PTS, host times,
and every touch event, so live runs can be analysed offline like experiments.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from record import BUTTONS, PID, client  # noqa: E402,F401
from tank_tracker import TankTracker  # noqa: E402
from vision import detect_tanks  # noqa: E402


class Recorder:
    def __init__(self, c, out):
        self.c, self.out = c, out
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        self.frames, self.events = [], []
        self.q: queue.Queue = queue.Queue(maxsize=600)
        self.stop_ev = threading.Event()
        self.t0 = time.time()
        self.pts0 = None
        threading.Thread(target=self._grab, daemon=True).start()
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def _grab(self):
        last = None
        while not self.stop_ev.is_set():
            if self.c.wait_frame(after=last, timeout=0.5):
                img, last, t = self.c.latest()
                pts = self.c.latest_pts()
                if self.pts0 is None:
                    self.pts0 = pts
                i = len(self.frames)
                self.frames.append((t - self.t0, pts - self.pts0))
                self.q.put((i, img))
        self.q.put(None)

    def _write(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            i, img = item
            cv2.imwrite(f"{self.out}/f{i:04d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def event(self, action, player, **extra):
        self.events.append((time.time() - self.t0, action, player, extra))

    def close(self, meta=None):
        self.stop_ev.set()
        self.writer.join()
        json.dump({"frames": [f[0] for f in self.frames], "pts": [f[1] for f in self.frames],
                   "events": self.events, "meta": meta or {}}, open(f"{self.out}/log.json", "w"))


class Controller:
    """Press/release buttons with logging."""

    def __init__(self, c, rec: Recorder | None):
        self.c, self.rec = c, rec
        self.down_since: dict = {}

    def down(self, player, **extra):
        x, y = BUTTONS[player]
        self.c.down(x, y, PID[player])
        self.down_since[player] = time.time()
        if self.rec:
            self.rec.event("down", player, **extra)

    def up(self, player, **extra):
        x, y = BUTTONS[player]
        self.c.up(x, y, PID[player])
        self.down_since.pop(player, None)
        if self.rec:
            self.rec.event("up", player, **extra)

    def tap(self, player, hold=0.06, **extra):
        self.down(player, **extra)
        time.sleep(hold)
        self.up(player)


def angdiff(a, b):
    """a - b wrapped to (-180, 180]."""
    return (a - b + 180) % 360 - 180


class PoseStream:
    """Per-frame tank poses (coarse for all, template-refined for a chosen subset)."""

    def __init__(self, c, refine=()):
        self.c = c
        self.tracker = TankTracker()
        self.refine = set(refine)
        self.last = None
        self.hist: dict = {}

    def next(self, timeout=0.5):
        if not self.c.wait_frame(after=self.last, timeout=timeout):
            return None
        img, self.last, host_t = self.c.latest()
        pts = self.c.latest_pts()
        det = detect_tanks(img)
        poses = {}
        for col, v in det.items():
            if col in self.refine:
                p = self.tracker.pose(img, col, v)
                poses[col] = p[:3] if p else v[:3]
            else:
                poses[col] = v[:3]
            self.hist.setdefault(col, []).append((pts, *poses[col]))
            self.hist[col] = self.hist[col][-8:]
        return pts, host_t, poses, img

    def omega(self, col):
        """Angular velocity estimate (deg/s) from recent history."""
        h = self.hist.get(col, [])
        if len(h) < 3:
            return 0.0
        t = np.array([x[0] for x in h[-4:]])
        a = np.degrees(np.unwrap(np.radians([x[3] for x in h[-4:]])))
        return float(np.polyfit(t - t[0], a, 1)[0])
