"""6-player team tanks (3 v 3, killing variant), sand map with house icon. Pure-python sim.
Coordinates: 1600x720 map frame (y down, +angle clockwise, degrees). Rules measured on phone + emulator: docs/RULES_6P.md.

v2 rules (measured 2026-11-20):
  * win: first team to 3 kills; at 1:30 the higher score wins, equal = draw
  * revive: a destroyed tank reappears instantly in its team's pen nearest to where it died, locked behind a fence for
    ~4 s (can spin, cannot leave / fire / be hit), then the fence opens. A crate may appear at the pen mouth afterwards.
  * crates: 2 at the start (centre); driving into one gives a random power: shield (~5-6.5 s), unlimited ammo (~9-11 s),
    speed (~4-6 s, x1.3-1.9). Collected crates do not respawn in place.
  * house tile (centre) is solid for tanks and shells
  * palms: only the trunk (r~14) blocks tanks and shells; a shell hitting the trunk destroys the palm
  * bricks: never destroyed; stop shells; pushed by tanks
Uncertain (randomised per episode in TeamEnv): shield blocks all hits vs one hit, shield slow-down, power durations/strength,
crate spawn at pen mouth, palms (destroyed vs shells pass the leaves).
step(actions) with actions = 6 bools [R0,R1,R2,B0,B1,B2] (True = button held). One tick = 1/30 s.
"""
import math, random
from dataclasses import dataclass

TICK = 1 / 30
ARENA = (339.0, 32.0, 1332.0, 671.0)
WALLS = [(415, 32, 1143, 128), (1217, 32, 1256, 128), (529, 575, 1256, 671), (415, 575, 455, 671)]
HOUSE = (797, 320, 873, 384)
BRICKS0 = [(472 + dx, y, 27, 32) for dx in (0, 726) for y in (264, 296, 328, 392, 424, 456)]   # (cx,cy,w,h)
CRATES = [(721, 352, 44), (950, 352, 44)]          # initial power-up crates (cx, cy, size)
START_SPIN = [1, 1, 1, -1, 1, -1]
PALMS = [(847, 190), (655, 264), (1018, 263), (645, 424), (1028, 432), (836, 493)]
PALM_TRUNK = 14.0
STATIC_SOLID = [tuple(w) for w in WALLS] + [HOUSE]
SPAWN = [(377, 191, 0.0), (377, 359, 0.0), (377, 527, 0.0), (1294, 191, 180.0), (1294, 359, 180.0), (1294, 527, 180.0)]
# pens: (x0, y0, x1, y1, mouth_y, open_dir) - the sand notches; red = left pair, blue = point-mirrored right pair
PENS = {0: [(339, 32, 415, 128, 128, 1), (455, 575, 529, 671, 575, -1)],
        1: [(1256, 575, 1332, 671, 575, -1), (1143, 32, 1217, 128, 128, 1)]}
POWERS = ("shield", "ammo", "speed")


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
    win_kills: int = 3
    lock_s: float = 4.0              # pen lock after a revive
    pen_crate_p: float = 0.7         # chance a crate appears at the pen mouth when the fence opens
    shield_s: float = 5.8
    shield_hits: int = 99            # 99 = blocks everything while active; 1 = pops on the first hit
    shield_slow: float = 1.0         # speed multiplier while shielded (measured ~0.5?, uncertain)
    ammo_s: float = 10.0
    speed_s: float = 5.0
    speed_mul: float = 1.6
    start_spin: tuple = None
    palm_mode: str = "destroy"       # "destroy": trunk hit destroys palm + stops shell | "pass": shells pass palms
    fire_jitter: float = 0.0         # deg: the barrel keeps turning for U(0,1) of a tick before a press registers (real input timing)


class Tank:
    __slots__ = "x y a speed rot_dir pressed alive ammo reload_t team lock_t pen shield_t shield_hits unl_t speed_t".split()


def _rect_of_brick(b): return (b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2)


class Game6:
    def __init__(self, params=None, seed=None):
        self.p = params or P(); self.rng = random.Random(seed); self.reset()

    def reset(self, seed=None):
        if seed is not None: self.rng = random.Random(seed)
        self.t = 0.0; self.tanks = []
        for i, (x, y, a) in enumerate(SPAWN):
            k = Tank(); k.x, k.y, k.a = x, y, a; k.speed = 0.0; k.rot_dir = (self.p.start_spin or START_SPIN)[i]
            k.pressed = False; k.alive = True; k.ammo = self.p.ammo_max; k.reload_t = 0.0; k.team = 0 if i < 3 else 1
            k.lock_t = 0.0; k.pen = None; k.shield_t = 0.0; k.shield_hits = 0; k.unl_t = 0.0; k.speed_t = 0.0
            self.tanks.append(k)
        self.bricks = [list(b) for b in BRICKS0]; self.palms = list(PALMS); self.shells = []   # [x,y,vx,vy,owner]
        self.crates = [(cx, cy) for cx, cy, _ in CRATES]
        self.score = [0, 0]; self.over = False; self.winner = None; self.events = []
        return self

    @staticmethod
    def _push(x, y, r, rect):
        x0, y0, x1, y1 = rect; nx, ny = min(max(x, x0), x1), min(max(y, y0), y1); dx, dy = x - nx, y - ny; d2 = dx * dx + dy * dy
        if d2 >= r * r: return x, y, False
        if d2 > 1e-9:
            d = math.sqrt(d2); return nx + dx / d * r, ny + dy / d * r, True
        c = [(x - x0, (-1, 0, x0 - r)), (x1 - x, (1, 0, x1 + r)), (y - y0, (0, -1, y0 - r)), (y1 - y, (0, 1, y1 + r))]
        m = min(c, key=lambda e: e[0])[1]
        return (m[2], y, True) if m[0] else (x, m[2], True)

    def _kill(self, victim_i, killer_i):
        p, k = self.p, self.tanks[victim_i]
        self.score[self.tanks[killer_i].team] += 1; self.events.append(("kill", killer_i, victim_i))
        pens = PENS[k.team]; pen = min(pens, key=lambda q: ((q[0] + q[2]) / 2 - k.x) ** 2 + ((q[1] + q[3]) / 2 - k.y) ** 2)
        k.x, k.y = (pen[0] + pen[2]) / 2, (pen[1] + pen[3]) / 2; k.pen = pen; k.lock_t = p.lock_s; k.alive = False
        k.speed = 0.0; k.ammo = p.ammo_max; k.reload_t = 0.0; k.shield_t = 0.0; k.unl_t = 0.0; k.speed_t = 0.0
        if self.score[self.tanks[killer_i].team] >= p.win_kills: self.over = True; self.winner = self.tanks[killer_i].team

    def step(self, actions):
        p = self.p; self.events = []
        if self.over: return
        self.t += TICK
        for i, k in enumerate(self.tanks):
            if k.shield_t > 0: k.shield_t = max(0.0, k.shield_t - TICK)
            if k.unl_t > 0: k.unl_t = max(0.0, k.unl_t - TICK)
            if k.speed_t > 0: k.speed_t = max(0.0, k.speed_t - TICK)
            if k.lock_t > 0:                                   # in the pen: spins, cannot fire or leave
                k.lock_t -= TICK
                if k.lock_t <= 0:
                    k.lock_t = 0.0; k.alive = True
                    if self.rng.random() < p.pen_crate_p:
                        x0, y0, x1, y1, my, d = k.pen; self.crates.append(((x0 + x1) / 2, my + d * 30))
            want = bool(actions[i])
            if want and not k.pressed:
                fa = k.a + k.rot_dir * self.rng.random() * p.fire_jitter       # heading when the press really lands
                k.rot_dir = -k.rot_dir; k.speed = 0.0
                if k.alive and (k.ammo > 0 or k.unl_t > 0):
                    if k.unl_t <= 0: k.ammo -= 1
                    ar = math.radians(fa); self.events.append(("shot", i))
                    self.shells.append([k.x + math.cos(ar) * p.shell_spawn, k.y + math.sin(ar) * p.shell_spawn,
                                        math.cos(ar) * p.shell_speed, math.sin(ar) * p.shell_speed, i])
            k.pressed = want
            if k.ammo < p.ammo_max:
                k.reload_t += TICK
                if k.reload_t >= p.reload_s: k.reload_t -= p.reload_s; k.ammo += 1
            else: k.reload_t = 0.0
            if want:
                vmax = p.v_max * (p.speed_mul if k.speed_t > 0 else 1.0) * (p.shield_slow if k.shield_t > 0 else 1.0)
                k.speed = min(vmax, k.speed + p.accel * TICK); ar = math.radians(k.a)
                k.x += math.cos(ar) * k.speed * TICK; k.y += math.sin(ar) * k.speed * TICK
            else:
                k.speed = 0.0; k.a = (k.a + k.rot_dir * p.rot_speed * TICK + 180) % 360 - 180
        # collisions: arena, statics, palm trunks, pens (locked tanks stay inside), bricks pushed, tank-tank, crate pickup
        ax0, ay0, ax1, ay1 = ARENA; r = p.tank_r
        for i, k in enumerate(self.tanks):
            if k.lock_t > 0:
                x0, y0, x1, y1 = k.pen[:4]; k.x = min(max(k.x, x0 + r * 0.6), x1 - r * 0.6); k.y = min(max(k.y, y0 + r * 0.6), y1 - r * 0.6); continue
            k.x = min(max(k.x, ax0 + r), ax1 - r); k.y = min(max(k.y, ay0 + r), ay1 - r)
            for rc in STATIC_SOLID: k.x, k.y, _ = self._push(k.x, k.y, r, rc)
            for q in self.palms:
                dx, dy = k.x - q[0], k.y - q[1]; d = math.hypot(dx, dy); m = r + PALM_TRUNK
                if 1e-6 < d < m: k.x, k.y = q[0] + dx / d * m, q[1] + dy / d * m
            for b in self.bricks:                              # the tank pushes the brick out of its way
                rc = _rect_of_brick(b); nx, ny = min(max(k.x, rc[0]), rc[2]), min(max(k.y, rc[1]), rc[3]); dx, dy = nx - k.x, ny - k.y; d = math.hypot(dx, dy)
                if d < r:
                    if d < 1e-6: dx, dy, d = 1.0, 0.0, 1.0
                    push = r - d; b[0] += dx / d * push; b[1] += dy / d * push
                    b[0] = min(max(b[0], ax0 + b[2] / 2), ax1 - b[2] / 2); b[1] = min(max(b[1], ay0 + b[3] / 2), ay1 - b[3] / 2)
                    for rc2 in STATIC_SOLID:
                        bx, by, hit = self._push(b[0], b[1], max(b[2], b[3]) / 2, rc2)
                        if hit: b[0], b[1] = bx, by; k.x, k.y, _ = self._push(k.x, k.y, r, _rect_of_brick(b))
            for j in range(i):
                o = self.tanks[j]
                if o.lock_t > 0: continue
                dx, dy = k.x - o.x, k.y - o.y; d = math.hypot(dx, dy); m = 2 * r
                if 1e-6 < d < m:
                    s = (m - d) / 2 / d; k.x += dx * s; k.y += dy * s; o.x -= dx * s; o.y -= dy * s
            for c in list(self.crates):
                if (k.x - c[0]) ** 2 + (k.y - c[1]) ** 2 < (r + 18) ** 2:
                    self.crates.remove(c); pw = self.rng.choice(POWERS); self.events.append(("power", i, pw))
                    if pw == "shield": k.shield_t = p.shield_s; k.shield_hits = p.shield_hits
                    elif pw == "ammo": k.unl_t = p.ammo_s
                    else: k.speed_t = p.speed_s
        # shells
        keep = []
        for s in self.shells:
            s[0] += s[2] * TICK; s[1] += s[3] * TICK; dead = False
            if not (ax0 <= s[0] <= ax1 and ay0 <= s[1] <= ay1): continue
            if any(rc[0] - p.shell_r < s[0] < rc[2] + p.shell_r and rc[1] - p.shell_r < s[1] < rc[3] + p.shell_r for rc in STATIC_SOLID): continue
            owner_team = self.tanks[s[4]].team
            for j, k in enumerate(self.tanks):
                if k.alive and k.team != owner_team and (k.x - s[0]) ** 2 + (k.y - s[1]) ** 2 < (r + p.shell_r) ** 2:
                    dead = True
                    if k.shield_t > 0 and k.shield_hits > 0:
                        k.shield_hits -= 1
                        if k.shield_hits <= 0: k.shield_t = 0.0
                        self.events.append(("blocked", s[4], j))
                    else:
                        self._kill(j, s[4])
                    break
            if dead: continue
            for b in self.bricks:
                if abs(s[0] - b[0]) < b[2] / 2 + p.shell_r and abs(s[1] - b[1]) < b[3] / 2 + p.shell_r: dead = True; break
            if dead: continue
            if p.palm_mode == "destroy":
                for q in self.palms:
                    if (q[0] - s[0]) ** 2 + (q[1] - s[1]) ** 2 < (PALM_TRUNK + p.shell_r) ** 2: self.palms.remove(q); dead = True; break
            if not dead: keep.append(s)
        self.shells = keep
        if not self.over and self.t >= p.round_s:
            self.over = True
            self.winner = 0 if self.score[0] > self.score[1] else 1 if self.score[1] > self.score[0] else None

    def snapshot(self):
        return dict(t=self.t, score=list(self.score), tanks=[(k.x, k.y, k.a, k.alive, k.ammo) for k in self.tanks], shells=[s[:2] for s in self.shells])


if __name__ == "__main__":
    import time
    g = Game6(seed=0); rng = random.Random(1); t0 = time.time(); steps = 0; res = []; ev = {"power": 0, "blocked": 0, "kill": 0}
    for ep in range(100):
        g.reset(); hold = [0] * 6
        while not g.over:
            act = []
            for i in range(6):
                if rng.random() < 0.06: hold[i] = 1 - hold[i]
                act.append(bool(hold[i]))
            g.step(act); steps += 1
            for e in g.events:
                if e[0] in ev: ev[e[0]] += 1
        res.append((g.winner, tuple(g.score), round(g.t, 1)))
    dt = time.time() - t0; print(f"{steps / dt:.0f} ticks/s single core ({steps} ticks)", ev)
    print("red wins", sum(r[0] == 0 for r in res), "blue", sum(r[0] == 1 for r in res), "draws", sum(r[0] is None for r in res), "mean length", sum(r[2] for r in res) / 100)
