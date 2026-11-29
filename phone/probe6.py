"""Scripted rule probes on the real phone (6P sand map): steer one tank with vision feedback, record every frame.

Tasks (in order): shoot crate, drive into crate, kill red tanks repeatedly (revive timing / position), all with BLUE tanks.
Frames + per-frame detections go to captures/rules6/<out>/ (f%05d.jpg every 2nd frame, log.jsonl).
usage: PHONE_SERIAL=... python phone/probe6.py OUT [--tasks shoot_crate,drive_crate,kill]
"""
import json, math, os, sys, threading, time
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data/yt"))
import record                                 # noqa
import team_track as tt                       # noqa
from ace_live import Layout, layout_offset, to_map, BTN, PID, RED_BTN, RED_PID   # noqa
from sim.game6 import ARENA, WALLS, CRATES, SPAWN      # noqa

OUT = sys.argv[1]; os.makedirs(f"captures/rules6/{OUT}", exist_ok=True)
TASKS = (sys.argv[sys.argv.index("--tasks") + 1] if "--tasks" in sys.argv else "shoot_crate,drive_crate,kill").split(",")
LAT = float(os.environ.get("LAT_TICKS", "3")) / 30.0
mask = np.zeros((720, 1600), np.uint8); x0, y0, x1, y1 = map(int, ARENA); mask[y0:y1, x0:x1] = 255
for w in WALLS: mask[w[1]:w[3], w[0]:w[2]] = 0
MASK = {"red": mask, "blue": mask}
ad = lambda a, b: (a - b + 180) % 360 - 180


class Probe:
    def __init__(self, c):
        self.c, self.off, self.fi, self.n = c, Layout(), -1, 0
        self.log = open(f"captures/rules6/{OUT}/log.jsonl", "w"); self.t0 = time.time()
        self.slots = {}; self.hist = {}               # slot "B1" -> (x,y,h) history
        self.held = {}

    def frame(self):
        while True:
            img, fi, _ = self.c.latest()
            if img is not None and fi != self.fi: break
            time.sleep(0.003)
        self.fi = fi; self.n += 1
        if img.shape[:2] != (720, 1600): img = cv2.resize(img, (1600, 720))
        if self.n % 30 == 1: self.off = layout_offset(img)
        m = to_map(img, self.off); d = tt.detect_team(m, 1.0, MASK)
        if self.n % 2 == 0: cv2.imwrite(f"captures/rules6/{OUT}/f{self.n:05d}.jpg", m, [cv2.IMWRITE_JPEG_QUALITY, 85])
        # slot tracking: nearest to previous (start: spawn order)
        for col, pre in (("red", "R"), ("blue", "B")):
            for j in range(3):
                s = f"{pre}{j}"; prev = self.slots.get(s, SPAWN[j + (3 if pre == "B" else 0)][:2] + (0,))
                best = min(d.get(col, []), key=lambda e: math.hypot(e[0] - prev[0], e[1] - prev[1]), default=None)
                if best and math.hypot(best[0] - prev[0], best[1] - prev[1]) < 80:
                    self.slots[s] = (best[0], best[1], best[2]); self.hist.setdefault(s, []).append((time.time(), best[2]))
        self.log.write(json.dumps(dict(n=self.n, t=round(time.time() - self.t0, 3), pts=self.c.latest_pts(), d={k: [[round(v, 1) for v in e[:3]] for e in vs] for k, vs in d.items()},
                                       held=self.held)) + "\n")
        return d

    def press(self, slot, down):
        j = int(slot[1]); (x, y), pid = (BTN[j], PID[j]) if slot[0] == "B" else (RED_BTN[j], RED_PID[j])
        (self.c.down if down else self.c.up)(x + self.off, y, pid); self.held[slot] = down

    def spin(self, slot):
        h = self.hist.get(slot, [])[-6:]
        if len(h) < 3: return 0, None
        ds = [ad(b[1], a[1]) for a, b in zip(h, h[1:]) if abs(ad(b[1], a[1])) < 20]
        if not ds: return 0, h[-1][1]
        return (1 if np.median(ds) > 0 else -1), h[-1][1]

    def aim(self, slot, tx, ty, timeout=6.0, tol=4.0):
        """Wait (released) until the predicted barrel heading crosses the bearing to (tx,ty); returns True when aligned."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            self.frame(); s = self.slots.get(slot)
            if not s: continue
            rd, h = self.spin(slot)
            if h is None or rd == 0: continue
            hp = h + rd * 210 * LAT                                        # where the barrel will be when a press lands
            b = math.degrees(math.atan2(ty - s[1], tx - s[0]))
            if abs(ad(b, hp)) < tol: return True
        return False

    def tap(self, slot, hold=0.1):
        self.press(slot, True); t = time.time() + hold
        while time.time() < t: self.frame()
        self.press(slot, False)

    def mark(self, name):
        self.log.write(json.dumps(dict(mark=name, n=self.n, t=round(time.time() - self.t0, 3))) + "\n"); print("  mark", name, "frame", self.n, flush=True)

    def watch(self, secs):
        t = time.time() + secs
        while time.time() < t: self.frame()


def main():
    with record.client() as c:
        c.wait_frame(timeout=5); P = Probe(c); P.watch(1.0)
        print("slots", {k: tuple(round(v) for v in s) for k, s in P.slots.items()}, flush=True)
        cx, cy, _ = CRATES[1]                                                 # right crate (blue side)
        if "shoot_crate" in TASKS:
            ok = P.aim("B1", cx, cy); P.tap("B1"); print("shoot crate: aligned", ok, "at frame", P.n, flush=True); P.watch(3.0)
        if "drive_crate" in TASKS:
            ok = P.aim("B1", cx, cy); P.press("B1", True); print("drive to crate: aligned", ok, "frame", P.n, flush=True)
            t = time.time() + 4.0
            while time.time() < t:
                P.frame(); s = P.slots.get("B1")
                if s and math.hypot(s[0] - cx, s[1] - cy) < 35: break
            P.press("B1", False); print("  reached", P.slots.get("B1"), "frame", P.n, flush=True); P.watch(5.0)
        if "drive_crate2" in TASKS:                                           # closed-loop drive of B2 into the right crate
            t_end = time.time() + 14.0; reached = False
            while time.time() < t_end and not reached:
                if not P.aim("B2", cx, cy, timeout=4, tol=6): continue
                P.press("B2", True); t_h = time.time() + 1.5
                while time.time() < t_h:
                    P.frame(); s_ = P.slots.get("B2")
                    if not s_: continue
                    if math.hypot(s_[0] - cx, s_[1] - cy) < 45: reached = True; break
                    if abs(ad(math.degrees(math.atan2(cy - s_[1], cx - s_[0])), s_[2])) > 25: break
                P.press("B2", False)
            print("drive_crate2 reached", reached, "B2", P.slots.get("B2"), "frame", P.n, flush=True)
            P.watch(6.0)
        if "drive_crate3" in TASKS:                                           # aim once, then hold for dist / speed (open loop)
            for rep in range(3):
                s_ = P.slots.get("B2")
                if not s_: P.watch(0.5); continue
                dist = math.hypot(s_[0] - cx, s_[1] - cy)
                if dist < 40: break
                ok = P.aim("B2", cx, cy, timeout=5, tol=4); P.press("B2", True); t_h = time.time() + dist / 145.0 + 0.4
                while time.time() < t_h: P.frame()
                P.press("B2", False); print(f"drive_crate3 rep {rep}: aligned {ok}, B2 now", tuple(round(v) for v in P.slots.get("B2", (0, 0, 0))), "frame", P.n, flush=True)
                P.watch(1.0)
            P.watch(8.0)
        if "power" in TASKS:
            def drive_to(slot, x, y, reps=3):
                for rep in range(reps):
                    s_ = P.slots.get(slot)
                    if not s_: P.watch(0.5); continue
                    dist = math.hypot(s_[0] - x, s_[1] - y)
                    if dist < 30: return True
                    P.aim(slot, x, y, timeout=5, tol=4); P.press(slot, True); t_h = time.time() + dist / 145.0 + 0.35
                    while time.time() < t_h: P.frame()
                    P.press(slot, False); P.watch(0.4)
                return False
            lx, ly, _ = CRATES[0]
            got = drive_to("R0", lx, ly); print("R0 reached left crate:", got, P.slots.get("R0"), "frame", P.n, flush=True)
            P.mark("pickup")
            # ammo test: 8 rapid taps
            for i in range(8): P.tap("R0", 0.06); P.watch(0.09)
            P.mark("ammo_test_done"); P.watch(0.8)
            # speed test: hold 1.0 s
            p0 = P.slots.get("R0"); P.press("R0", True); P.watch(1.0); P.press("R0", False); p1 = P.slots.get("R0")
            if p0 and p1: print("speed test: moved %.0f px in 1.0 s" % math.hypot(p1[0] - p0[0], p1[1] - p0[1]), flush=True)
            P.mark("speed_test_done")
            # shield test: B0 shoots at R0 5 times
            for i in range(5):
                tgt = P.slots.get("R0")
                if not tgt: P.watch(0.5); continue
                ok = P.aim("B0", tgt[0], tgt[1], timeout=6); P.tap("B0"); P.mark(f"B0_shot{i}"); P.watch(0.9)
            P.watch(12.0)
        if "power2" in TASKS:
            def ammo_count(im, j):
                c = 0
                for kk in range(5):
                    y = [0, 280, 560][j] - 5 + 27 + kk * 28; p_ = im[y - 5:y + 5, 287:317].reshape(-1, 3).astype(int); c += ((p_[:, 2] > 190) & (p_[:, 1] > 90)).mean() > 0.25
                return int(c)
            def drive_to(slot, x, y, reps=4):
                for rep in range(reps):
                    s_ = P.slots.get(slot)
                    if not s_: P.watch(0.4); continue
                    dist = math.hypot(s_[0] - x, s_[1] - y)
                    if dist < 28: return True
                    P.aim(slot, x, y, timeout=5, tol=4); P.press(slot, True); t_h = time.time() + dist / 145.0 + 0.3
                    while time.time() < t_h:
                        P.frame(); s_ = P.slots.get(slot)
                        if s_ and math.hypot(s_[0] - x, s_[1] - y) < 20: break
                    P.press(slot, False); P.watch(0.3)
                return False
            # 1) baseline speed with R2 (no power): hold 0.8 s
            P.watch(0.5); p0 = P.slots.get("R2"); P.press("R2", True); P.watch(0.8); P.press("R2", False); P.watch(0.2); p1 = P.slots.get("R2")
            if p0 and p1: print("BASELINE speed R2: %.0f px/s" % (math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.8), flush=True)
            for slot, (cx_, cy_c, _) in (("R0", CRATES[0]), ("R1", CRATES[1])):
                j = int(slot[1]); got = drive_to(slot, cx_, cy_c, reps=5); P.mark(f"pickup_{slot}"); print(f"{slot} pickup reached:", got, flush=True)
                t_p = time.time()
                for k in range(9):
                    s0 = P.slots.get(slot); P.press(slot, True); P.watch(0.5); P.press(slot, False); P.watch(0.15); s1 = P.slots.get(slot)
                    sp = math.hypot(s1[0] - s0[0], s1[1] - s0[1]) / 0.5 if (s0 and s1) else -1
                    im = cv2.imread(f"captures/rules6/{OUT}/f{P.n - P.n % 2:05d}.jpg"); a0 = ammo_count(im, j) if im is not None else -1
                    P.tap(slot, 0.06); P.watch(0.12); P.tap(slot, 0.06); P.watch(0.35)
                    im = cv2.imread(f"captures/rules6/{OUT}/f{P.n - P.n % 2:05d}.jpg"); a1 = ammo_count(im, j) if im is not None else -1
                    cyv = -1; s1 = P.slots.get(slot)
                    if im is not None and s1:
                        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); x0_, y0_ = int(s1[0]), int(s1[1]); r_ = hsv[max(0, y0_ - 45):y0_ + 45, max(0, x0_ - 45):x0_ + 45]
                        cyv = float(((r_[..., 0] > 85) & (r_[..., 0] < 100) & (r_[..., 1] > 120) & (r_[..., 2] > 150)).mean())
                    print(f"  {slot} t+{time.time() - t_p:4.1f}s  speed {sp:5.0f}  ammo {a0}->{a1}  cyan {cyv:.3f}  pos {tuple(round(v) for v in s1[:2]) if s1 else None}", flush=True)
                    if cyv > 0.02:                                            # shield seen: blue shoots at it (does it block?)
                        tgt = P.slots.get(slot); bs = "B0" if (tgt and tgt[1] < 360) else "B2"
                        if tgt: P.aim(bs, tgt[0], tgt[1], timeout=3); P.tap(bs); P.mark(f"{bs}_shot_at_shield_{slot}_k{k}")
            P.watch(3.0)
        if "shieldtest" in TASKS:
            def drive_to2(slot, x, y, reps=5):
                for rep in range(reps):
                    s_ = P.slots.get(slot)
                    if not s_: P.watch(0.4); continue
                    dist = math.hypot(s_[0] - x, s_[1] - y)
                    if dist < 28: return True
                    P.aim(slot, x, y, timeout=5, tol=4); P.press(slot, True); t_h = time.time() + dist / 110.0 + 0.2
                    while time.time() < t_h:
                        P.frame(); s_ = P.slots.get(slot)
                        if s_ and math.hypot(s_[0] - x, s_[1] - y) < 20: break
                    P.press(slot, False); P.watch(0.3)
                return False
            def cyan_at(slot):
                s1 = P.slots.get(slot); im = cv2.imread(f"captures/rules6/{OUT}/f{P.n - P.n % 2:05d}.jpg")
                if im is None or not s1: return 0.0
                hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); x0_, y0_ = int(s1[0]), int(s1[1]); r_ = hsv[max(0, y0_ - 45):y0_ + 45, max(0, x0_ - 45):x0_ + 45]
                return float(((r_[..., 0] > 85) & (r_[..., 0] < 100) & (r_[..., 1] > 120) & (r_[..., 2] > 150)).mean())
            for slot, crate in (("R0", CRATES[0]), ("R1", CRATES[1])):
                drive_to2(slot, crate[0], crate[1]); P.watch(0.5); c = cyan_at(slot); print(f"{slot} after pickup cyan {c:.3f}", flush=True)
                if c < 0.02: continue
                drive_to2(slot, 720, 250, reps=2); P.mark(f"{slot}_in_open"); print("  in open at", P.slots.get(slot), "cyan %.3f" % cyan_at(slot), flush=True)
                for i in range(3):
                    tgt = P.slots.get(slot)
                    if not tgt: break
                    P.aim("B0", tgt[0], tgt[1], timeout=4); P.tap("B0"); P.mark(f"shot{i}"); P.watch(0.9)
                    print(f"  shot {i}: {slot} at", tuple(round(v) for v in P.slots.get(slot, (0, 0, 0))[:2]), "cyan %.3f" % cyan_at(slot), flush=True)
                break
            P.watch(3.0)
        if "kill" in TASKS:
            for rep in range(3):
                tgt = P.slots.get("R0") or SPAWN[0]
                ok = P.aim("B0", tgt[0], tgt[1], timeout=8); P.tap("B0"); print(f"kill attempt {rep}: aligned {ok} at frame {P.n} target {tuple(round(v) for v in tgt[:2])}", flush=True)
                P.watch(6.0)
        P.watch(2.0)
    print("done, frames", P.n)


if __name__ == "__main__":
    main()
