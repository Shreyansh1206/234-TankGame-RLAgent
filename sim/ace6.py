"""Ace: a strong scripted controller for all 3 tanks of one side in the 6P sim (no attention limit, near-perfect aim).
Per tank, every tick:
  1. dodge   - an enemy shell will pass within reach soon -> drive out of its path if the heading allows (hold), else keep spinning
  2. shoot   - among enemies with a clear line of fire, pick the one the barrel will reach soonest (in its spin direction);
               fire (2-tick tap) when the barrel crosses the LEAD bearing (target velocity * shell flight time); small aim noise
  3. move    - nobody in line of fire: pick a free heading toward the nearest enemy / a flanking point and drive (hold) when the
               barrel crosses it (every press fires, so it only repositions with >= 2 shells)
Knob: level in [0,1] (1 = full Ace: 0.1 s reaction, 1.5 deg aim noise); lower levels react slower, aim worse, lead less, dodge less, hesitate.
"""
import math
import numpy as np

from sim.game6 import TICK, WALLS, CRATES, STATIC_SOLID, ARENA, Game6
from sim.opp6 import Hist6, _seg_hits_rect


def angdiff(a, b): return (a - b + 180.0) % 360.0 - 180.0


class AceTeam6:
    def __init__(self, g: Game6, side: int, rng: np.random.Generator, level=1.0, dodge=True):
        # level 1.0 = full Ace; lower = slower reaction, noisier aim, less lead, fewer dodges, hesitation (missed firing windows)
        self.g, self.side, self.rng = g, side, rng; self.ids = [3 * side + i for i in range(3)]
        L = float(np.clip(level, 0.0, 1.0)); self.level = L
        self.reaction = int(round(3 + (1 - L) * 9))          # ticks: 0.10 s (L=1) .. 0.40 s (L=0)
        self.aim_sigma = 1.5 + (1 - L) * 7.0                 # deg
        self.lead = 0.4 + 0.6 * L                            # fraction of target motion led
        self.dodge_p = 0.25 + 0.75 * L if dodge else 0.0     # chance to react to a given threatening shell
        self.miss_p = (1 - L) * 0.5                          # chance to let a firing window pass (hesitation)
        self.dodge = dodge
        self.start_delay = [int(rng.integers(0, 10 + int((1 - L) * 15))) for _ in range(3)]   # per-tank 0-0.3 s before the first action (breaks mirror determinism)
        self.level = 1.0 if level is None else level
        self.hist = Hist6(maxlen=30); self.hold = [0] * 3; self.nav = [None] * 3; self.nav_t = [0] * 3; self.cool = [0] * 3
        self.aim_off = [0.0] * 3

    def _blockers(self):
        m = 4.0; g = self.g
        rs = [(r_[0] - m, r_[1] - m, r_[2] + m, r_[3] + m) for r_ in STATIC_SOLID]
        return rs + [(b[0] - b[2] / 2 - m, b[1] - b[3] / 2 - m, b[0] + b[2] / 2 + m, b[1] + b[3] / 2 + m) for b in g.bricks]

    def _clear(self, x0, y0, x1, y1, rs):
        return not any(_seg_hits_rect(x0, y0, x1, y1, r) for r in rs)

    def _free_dist(self, x, y, h, rs, maxd=220.0):
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h)); ax0, ay0, ax1, ay1 = ARENA
        for d in np.arange(20.0, maxd, 15.0):
            px, py = x + c * d, y + s * d
            if not (ax0 + 24 < px < ax1 - 24 and ay0 + 24 < py < ay1 - 24) or any(r[0] - 22 < px < r[2] + 22 and r[1] - 22 < py < r[3] + 22 for r in rs):
                return d
        return maxd

    def act(self):
        g = self.g; self.hist.push(g); snap = self.hist.get(self.reaction); _, tanks, shells = snap
        rs = self._blockers(); out = [False] * 3
        for i, idx in enumerate(self.ids):
            k = g.tanks[idx]
            if not k.alive: continue
            if self.cool[i] > 0: self.cool[i] -= 1
            if g.t < self.start_delay[i] * TICK: continue
            if self.hold[i] > 0:                     # finishing a tap / drive
                self.hold[i] -= 1
                # stop driving early if about to hit something
                if self.hold[i] > 0 and self._free_dist(k.x, k.y, k.a, rs, 60.0) < 45: self.hold[i] = 0
                out[i] = self.hold[i] > 0; continue
            # 1) dodge
            if self.dodge:
                threat = None
                for (owner, x, y, vx, vy) in shells:
                    if g.tanks[owner].team == self.side: continue
                    rx, ry = k.x - x, k.y - y; v = math.hypot(vx, vy); tca = (rx * vx + ry * vy) / (v * v)
                    if 0 < tca < 0.7:
                        off = (rx * vy - ry * vx) / v          # signed perpendicular offset from the shell line
                        if abs(off) < 40: threat = (vx / v, vy / v, off); break
                if threat is not None and self.rng.random() < self.dodge_p:
                    ux, uy, off = threat; nx, ny = uy, -ux       # unit normal (offset measured along it)
                    hx, hy = math.cos(math.radians(k.a)), math.sin(math.radians(k.a)); along = hx * nx + hy * ny
                    if abs(along) > 0.55 and (along > 0) == (off >= 0) and self._free_dist(k.x, k.y, k.a, rs, 80) > 60:
                        self.hold[i] = 12; out[i] = True; continue      # drive out sideways (fires a shell too)
            # 2) shoot
            best = None
            if k.ammo > 0 and self.cool[i] == 0:
                for j, (tx, ty, th, tvx, tvy) in tanks.items():
                    o = g.tanks[j]
                    if o.team == self.side or not o.alive: continue
                    dist = math.hypot(tx - k.x, ty - k.y); ft = self.lead * (dist / g.p.shell_speed + self.reaction * TICK)
                    px, py = tx + tvx * ft, ty + tvy * ft
                    if not self._clear(k.x, k.y, px, py, rs): continue
                    want = math.degrees(math.atan2(py - k.y, px - k.x)) + self.aim_off[i]
                    d = angdiff(want, k.a) * k.rot_dir           # degrees still to rotate in the current spin direction
                    if d < -3.5: d += 360.0
                    if best is None or d < best[0]: best = (d, j)
                if best is not None and best[0] < 3.5 and self.rng.random() < self.miss_p:
                    self.cool[i] = 2; best = None                    # hesitated: window missed
                elif best is not None and best[0] < 3.5:
                    self.hold[i] = 1; out[i] = True; self.cool[i] = 3 + int(self.rng.integers(0, 3)); self.aim_off[i] = float(self.rng.normal(0, self.aim_sigma)); continue
            if best is not None and best[0] < 200: continue      # a shot is coming up while spinning: wait for it
            # 3) move toward the nearest enemy along a free heading
            if k.ammo >= 2 or best is None:
                en = [(math.hypot(o.x - k.x, o.y - k.y), o) for o in g.tanks if o.alive and o.team != self.side]
                if not en: continue
                _, o = min(en, key=lambda e: e[0])
                if self.nav_t[i] <= 0 or self.nav[i] is None:
                    want = math.degrees(math.atan2(o.y - k.y, o.x - k.x)); cand = []
                    for off in (0, 25, -25, 50, -50, 75, -75, 100, -100):
                        cand.append((self._free_dist(k.x, k.y, want + off, rs) - abs(off) * 0.9, want + off))
                    self.nav[i] = max(cand)[1]; self.nav_t[i] = int(1.0 / TICK)
                self.nav_t[i] -= 1
                d = angdiff(self.nav[i], k.a) * k.rot_dir
                if -3.5 <= d < 3.5 and self.cool[i] == 0:
                    self.hold[i] = int(min(0.8, self._free_dist(k.x, k.y, k.a, rs) / 145.0) / TICK); out[i] = self.hold[i] > 0
                    self.nav[i] = None; self.cool[i] = 4
        return out


if __name__ == "__main__":
    import time
    from sim.opp6 import HumanTeam6
    rng = np.random.default_rng(0); t0 = time.time()
    for name, mk in [("human L.3", lambda g: HumanTeam6(g, 1, rng, 0.3)), ("human L.8", lambda g: HumanTeam6(g, 1, rng, 0.8)), ("ace", lambda g: AceTeam6(g, 1, rng))]:
        w = d = 0; kl = 0; N = 40; shots = 0
        for ep in range(N):
            g = Game6(seed=ep); A = AceTeam6(g, 0, rng); B = mk(g)
            while not g.over:
                a = A.act(); g.step(a + B.act())
            w += g.winner == 0; d += g.winner is None; kl += g.score[0]
        print(f"Ace vs {name}: win {w / N:.2f} draw {d / N:.2f} ace kills/round {kl / N:.2f}", flush=True)
    print("secs", round(time.time() - t0))
