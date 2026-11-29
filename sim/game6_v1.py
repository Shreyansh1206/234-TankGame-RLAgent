"""6-player team tanks (3 v 3, killing variant), sand map with house icon. Lightweight numpy-free pure-python sim.
Coordinates: 1600x720 video px (y down, +angle clockwise, degrees). Rules measured on the phone: docs/RULES_6P.md.
Physics constants copied from sim/params.py (same tank/shell as the other modes).
Uncertain (flagged): brick destruction (1 hit), palms destroyed by 1 shell and non-blocking, crates block tanks+shells (indestructible), shell wall behaviour (vanish).
step(actions) with actions = 6 bools [R0,R1,R2,B0,B1,B2] (True = button held). Button i controls tank i. One tick = 1/30 s.
"""
import math, random
from dataclasses import dataclass

TICK = 1 / 30
ARENA = (339.0, 32.0, 1332.0, 671.0)        # sand area measured on captures/rules6/map_start.png (point-symmetric walls)
# static solid rects (x0,y0,x1,y1): top/bottom wall blocks (grey)
WALLS = [(415, 32, 1143, 128), (1217, 32, 1256, 128), (529, 575, 1256, 671), (415, 575, 455, 671)]
BRICKS0 = [(472 + dx, y, 27, 32) for dx in (0, 726) for y in (264, 296, 328, 392, 424, 456)]   # (cx,cy,w,h)
CRATES = [(721, 352, 44), (950, 352, 44)]       # (cx,cy,half-diagonal-ish size) treated as squares
# start spin per tank (+1 = clockwise on screen), measured on idle tanks in phone rounds e2+e3 (red all CW; blue top/bottom CCW, middle CW)
START_SPIN = [1, 1, 1, -1, 1, -1]
PALMS = [(847, 190), (655, 264), (1018, 263), (645, 424), (1028, 432), (836, 493)]
STATIC_SOLID = [tuple(w) for w in WALLS] + [(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2) for cx, cy, s in CRATES]
SPAWN = [(377, 191, 0.0), (377, 359, 0.0), (377, 527, 0.0), (1294, 191, 180.0), (1294, 359, 180.0), (1294, 527, 180.0)]   # measured hull centroids


@dataclass
class P:
    rot_speed: float = 210.0
    v_max: float = 145.0
    accel: float = 300.0
    tank_r: float = 24.0
    shell_speed: float = 630.0
    shell_spawn: float = 28.0
    shell_r: float = 5.0
    ammo_max: int = 5
    reload_s: float = 1.5
    round_s: float = 90.0
    start_spin: tuple = None       # None = measured START_SPIN
    palm_mode: str = "destroy"     # "destroy": a shell stops at a palm and removes it (assumed) | "pass": shells fly through palms (unmeasured)


class Tank:
    __slots__ = "x y a speed rot_dir pressed alive ammo reload_t team".split()


class Game6:
    def __init__(self, params=None, seed=None):
        self.p = params or P(); self.rng = random.Random(seed); self.reset()

    def reset(self, seed=None):
        if seed is not None: self.rng = random.Random(seed)
        self.t = 0.0; self.tanks = []
        for i, (x, y, a) in enumerate(SPAWN):
            k = Tank(); k.x, k.y, k.a = x, y, a; k.speed = 0.0; k.rot_dir = (self.p.start_spin or START_SPIN)[i]
            k.pressed = False; k.alive = True
            k.ammo = self.p.ammo_max; k.reload_t = 0.0; k.team = 0 if i < 3 else 1; self.tanks.append(k)
        self.bricks = [list(b) for b in BRICKS0]; self.palms = list(PALMS); self.shells = []   # [x,y,vx,vy,owner]
        self.score = [0, 0]; self.over = False; self.winner = None; self.events = []
        return self

    # --- geometry helpers ---
    def _rects(self):
        r = [tuple(w) for w in WALLS]
        r += [(b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2) for b in self.bricks]
        r += [(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2) for cx, cy, s in CRATES]
        return r

    @staticmethod
    def _push(x, y, r, rect):
        x0, y0, x1, y1 = rect; nx, ny = min(max(x, x0), x1), min(max(y, y0), y1); dx, dy = x - nx, y - ny; d2 = dx * dx + dy * dy
        if d2 >= r * r: return x, y, False
        if d2 > 1e-9:
            d = math.sqrt(d2); return nx + dx / d * r, ny + dy / d * r, True
        # centre inside: push out along the shortest axis
        c = [(x - x0, (-1, 0, x0 - r)), (x1 - x, (1, 0, x1 + r)), (y - y0, (0, -1, y0 - r)), (y1 - y, (0, 1, y1 + r))]
        m = min(c, key=lambda e: e[0])[1]
        return (m[2], y, True) if m[0] else (x, m[2], True)

    def step(self, actions):
        p = self.p
        self.events = []                     # ("shot", i) / ("kill", killer, victim) produced by this step
        if self.over: return
        self.t += TICK
        for i, k in enumerate(self.tanks):
            if not k.alive: continue
            want = bool(actions[i])
            if want and not k.pressed:
                k.rot_dir = -k.rot_dir; k.speed = 0.0
                if k.ammo > 0:
                    k.ammo -= 1; ar = math.radians(k.a); self.events.append(("shot", i))
                    self.shells.append([k.x + math.cos(ar) * p.shell_spawn, k.y + math.sin(ar) * p.shell_spawn,
                                        math.cos(ar) * p.shell_speed, math.sin(ar) * p.shell_speed, i])
            k.pressed = want
            if k.ammo < p.ammo_max:
                k.reload_t += TICK
                if k.reload_t >= p.reload_s: k.reload_t -= p.reload_s; k.ammo += 1
            else: k.reload_t = 0.0
            if want:
                k.speed = min(p.v_max, k.speed + p.accel * TICK); ar = math.radians(k.a)
                k.x += math.cos(ar) * k.speed * TICK; k.y += math.sin(ar) * k.speed * TICK
            else:
                k.speed = 0.0; k.a = (k.a + k.rot_dir * p.rot_speed * TICK + 180) % 360 - 180
        # collisions of tanks with arena, statics, other tanks
        rects = self._rects(); ax0, ay0, ax1, ay1 = ARENA
        for i, k in enumerate(self.tanks):
            if not k.alive: continue
            k.x = min(max(k.x, ax0 + p.tank_r), ax1 - p.tank_r); k.y = min(max(k.y, ay0 + p.tank_r), ay1 - p.tank_r)
            for r in rects: k.x, k.y, _ = self._push(k.x, k.y, p.tank_r, r)
            for j in range(i):
                o = self.tanks[j]
                if not o.alive: continue
                dx, dy = k.x - o.x, k.y - o.y; d = math.hypot(dx, dy); m = 2 * p.tank_r
                if 1e-6 < d < m:
                    s = (m - d) / 2 / d; k.x += dx * s; k.y += dy * s; o.x -= dx * s; o.y -= dy * s
        # shells
        keep = []
        for s in self.shells:
            s[0] += s[2] * TICK; s[1] += s[3] * TICK; dead = False
            if not (ax0 <= s[0] <= ax1 and ay0 <= s[1] <= ay1): continue
            # tanks (no friendly fire; own team shells pass through own team)
            for j, k in enumerate(self.tanks):
                if k.alive and k.team != self.tanks[s[4]].team and (k.x - s[0]) ** 2 + (k.y - s[1]) ** 2 < (p.tank_r + p.shell_r) ** 2:
                    k.alive = False; self.score[self.tanks[s[4]].team] += 1; dead = True; self.events.append(("kill", s[4], j)); break
            if dead: continue
            for b in self.bricks:
                if abs(s[0] - b[0]) < b[2] / 2 + p.shell_r and abs(s[1] - b[1]) < b[3] / 2 + p.shell_r:
                    self.bricks.remove(b); dead = True; break
            if dead: continue
            if any(r[0] - p.shell_r < s[0] < r[2] + p.shell_r and r[1] - p.shell_r < s[1] < r[3] + p.shell_r for r in STATIC_SOLID): continue
            for q in (self.palms if p.palm_mode == "destroy" else ()):
                if (q[0] - s[0]) ** 2 + (q[1] - s[1]) ** 2 < 28 ** 2: self.palms.remove(q); dead = True; break
            if not dead: keep.append(s)
        self.shells = keep
        alive = [sum(k.alive for k in self.tanks[:3]), sum(k.alive for k in self.tanks[3:])]
        if alive[0] == 0 or alive[1] == 0 or self.t >= p.round_s:
            self.over = True
            self.winner = 0 if self.score[0] > self.score[1] else 1 if self.score[1] > self.score[0] else None   # None = draw

    def snapshot(self):
        return dict(t=self.t, score=list(self.score), tanks=[(k.x, k.y, k.a, k.alive, k.ammo) for k in self.tanks], shells=[s[:2] for s in self.shells])


if __name__ == "__main__":
    import time
    g = Game6(seed=0); rng = random.Random(1); t0 = time.time(); steps = 0; res = []
    for ep in range(100):
        g.reset(); hold = [0] * 6
        while not g.over:
            act = []
            for i in range(6):
                if i >= 3: act.append(False); continue
                if rng.random() < 0.06: hold[i] = 1 - hold[i]
                act.append(bool(hold[i]))
            g.step(act); steps += 1
        res.append((g.winner, g.score[0], round(g.t, 1)))
    dt = time.time() - t0; print(f"{steps / dt:.0f} ticks/s single core ({steps} ticks)")
    print("red wins", sum(r[0] == 0 for r in res), "draws", sum(r[0] is None for r in res), "mean kills", sum(r[1] for r in res) / 100, "mean length", sum(r[2] for r in res) / 100)
