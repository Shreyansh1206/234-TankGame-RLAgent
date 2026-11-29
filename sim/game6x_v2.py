"""EXACT 6P killing-map engine, rebuilt from the decompiled game (docs/gamecode, room rmTank6P, objTank2vs2*, objControl2vs2DM).

Internals run in GameMaker ROOM coordinates (1280x720 px, 0.1 m/px, 30 steps/s, Box2D-like integration); the public
fields (tanks x/y/a, shells, crates, bricks, palms) are in the 1600x720 MAP frame used by the observation code / policy:
    map_x = SX * room_x + OX, map_y = room_y          (SX = 917/768)
so Game6X is a drop-in replacement for sim.game6.Game6.

Rules (from the GML):
  * button up: spin 7 deg/step (room frame), speed zeroed.  held: no spin, local force 1300 (2700 with speed power).
    press: if unlimited power -> rapid bullet, no ammo; elif ammo>0 -> shell, ammo-1, recoil force -6000 (same step).
    spin direction flips on RELEASE.  reload: one shell per 45 steps while ammo < 5.
  * tank: circle r 22, mass 17.15 (fit to measured top speed 5.05 px/step), linear damping 5.
  * shell (PowerBullet): spawned at the tank centre, ~19.9 px/step, damping 0.1; rapid: 30.7 px/step, spawned 38 px ahead.
    Shells pass team mates, die on walls / bricks / crates / palms (palm destroyed) / shield; hit an enemy -> kill.
  * kill (unless shielded): other team +1 (max 3), victim teleported to ITS OWN pen, gate closed 120 steps; when the gate
    opens a crate spawns at the pen mouth.  Locked tanks can spin and fire (shells hit the gate).
  * crates: type uniform {shield, speed, unlimited}; picked up only with no active power. shield 240 steps (invulnerable,
    blocks shells), speed / unlimited 300 steps.
  * end: a team reaches 3, or the 1:30 timer (higher score wins, tie = draw).
"""
import math, os, random

from sim.game6 import P, TICK          # P kept for API compatibility (fire_jitter, round_s, win_kills used)

SX = 917.0 / 768.0; OX = 377.0 - 256.0 * SX
M_PER_PX = 0.1; DT = TICK
TANK_R = 22.0; TANK_M = 15.03; TANK_DAMP = 5.58; F_DRIVE = 1300.0; F_SPEED = 2700.0; F_RECOIL = -6000.0      # (GML value) fit check: first recoil step 3.77 px measured
ROT_STEP = 7.0; RELOAD = 45; AMMO_MAX = 5
SHELL_V = 19.95; RAPID_V = 30.7; SHELL_DAMP = 0.1; SHELL_R = 6.0; RAPID_R = 8.0
SHIELD_STEPS = 240; POWER_STEPS = 300; GATE_STEPS = 120; WIN = 3; ROUND_STEPS = 90 * 30
CRATE_H = 18.0; PALM_R = 18.0
BRICK_W, BRICK_H = 22.0, 32.0          # sandbag sprite 32x22 rotated 90 deg -> 22 wide, 32 tall (room px)


def _rect(x, y, sx, sy): return (x, y, x + 32 * sx, y + 32 * sy)


# room geometry (objWall instances of rmTank6P: x, y, scale_x, scale_y; 32 px tiles) + the centre block
WALLS_R = [_rect(*w) for w in [(384, 576, 18, 1), (320, 96, 18, 1), (1056, 128, 1, 14), (192, 128, 1, 14), (1056, 0, 1, 4),
                                (960, 32, 1, 3), (896, 0, 5, 1), (224, 672, 6, 1), (192, 576, 1, 4), (288, 576, 1, 3),
                                (960, 576, 1, 4), (992, 672, 2, 1), (1056, 576, 1, 4), (288, 0, 1, 4), (192, 0, 1, 4),
                                (224, 0, 2, 1), (864, 32, 1, 2), (384, 608, 1, 2), (608, 320, 2, 2)]]
ROOM_BOUNDS = (224.0, 32.0, 1056.0, 672.0)
MAP = os.environ.get("MAP6", "1")                      # "1" = rmTank6P (house map), "2" = rmTank6P2 (15 palms, metal crates)
BRICKS_R = [(336.0, y) for y in (264, 296, 328, 392, 424, 456)] + [(944.0, y) for y in (264, 296, 328, 392, 424, 456)]
PALMS_R = [(480, 424), (648, 192), (800, 432), (792, 264), (488, 264), (640, 496)]
CRATES_R = [(544.0, 352.0), (736.0, 352.0)]
if MAP == "2":                                         # rmTank6P2 instance list (same outer walls + pens; no centre block)
    WALLS_R = [w for w in WALLS_R if w != _rect(608, 320, 2, 2)] + [_rect(608, 544, 2, 1)]
    PALMS_R = [(480, 344), (816, 200), (912, 408), (888, 288), (448, 192), (552, 472), (352, 272), (376, 400), (384, 528),
               (576, 160), (696, 256), (704, 520), (632, 376), (920, 512), (776, 352)]
    BRICKS_R = [(784.0, 272.0), (496.0, 272.0), (448.0, 448.0), (832.0, 448.0), (640.0, 448.0), (640.0, 272.0)]   # objCrateMetal
    BRICK_W, BRICK_H = 42.0, 42.0                       # metal crates: 42x42 box, pushable (density 1.8), stop shells
    CRATES_R = []                                       # no starting power crates (pen crates still appear in DM)
# slot order = sim.game6 order: red top/mid/bottom, blue top/mid/bottom
SPAWN_R = [(256, 192), (256, 360), (256, 528), (1024, 192), (1024, 360), (1024, 528)]
START_ROT = [1, 1, 1, -1, 1, -1]
# own pen per tank: respawn point, gate rect (solid while locked), crate spawn when the gate opens.
# measured / from Create events (phone + DM branch); mid tanks' pens are the narrow top/bottom notches.
PEN_R = [dict(pos=(256, 64), gate=(224, 96, 288, 128), crate=(256, 112)),     # red top    (objTankYellow2vs2)   } exact phone+DM values
         dict(pos=(352, 640), gate=(320, 576, 384, 608), crate=(352, 592)),   # red mid    (objTank2vs2red)      } from the Create events:
         dict(pos=(256, 640), gate=(224, 576, 288, 608), crate=(256, 592)),   # red bottom (objTankRed2vs2)      } pos_x/pos_y, Jpos (JailGate2
         dict(pos=(1024, 64), gate=(992, 96, 1056, 128), crate=(1024, 112)),  # blue top   (objTankBlue2vs2)     } 64x32), crate at Jpos+(32,16)
         dict(pos=(928, 64), gate=(896, 96, 960, 128), crate=(928, 112)),     # blue mid   (objTank2vs2blue)
         dict(pos=(1024, 640), gate=(992, 576, 1056, 608), crate=(1024, 592))]  # blue bottom (objTankGreen2vs2)


def to_map_x(x): return SX * x + OX
def to_room_x(x): return (x - OX) / SX
def map_heading(rho):
    r = math.radians(rho); return math.degrees(math.atan2(math.cos(r), -SX * math.sin(r)))     # barrel (room) = (-sin r, cos r)


# map-frame constants for the observation code (drop-in for sim.game6 constants when SIM6=x)
ARENA_MAP = (to_map_x(ROOM_BOUNDS[0]), ROOM_BOUNDS[1], to_map_x(ROOM_BOUNDS[2]), ROOM_BOUNDS[3])
STATIC_SOLID_MAP = [(to_map_x(r[0]), r[1], to_map_x(r[2]), r[3]) for r in WALLS_R]
PALMS_MAP =[(to_map_x(x), float(y)) for x, y in PALMS_R]
BRICKS0_MAP = [(to_map_x(x), y, BRICK_W * SX, BRICK_H) for x, y in BRICKS_R]
CRATES_MAP = [(to_map_x(x), y, 36) for x, y in CRATES_R]


class Tank:
    __slots__ = ("x y a speed rot_dir pressed alive ammo reload_t team lock_t pen shield_t shield_hits unl_t speed_t "
                 "rx ry rho vx vy reload_n state power_n shield_n slot").split()


def _push_circle_rect(x, y, r, rc):
    x0, y0, x1, y1 = rc; nx, ny = min(max(x, x0), x1), min(max(y, y0), y1); dx, dy = x - nx, y - ny; d2 = dx * dx + dy * dy
    if d2 >= r * r: return x, y, False
    if d2 > 1e-9:
        d = math.sqrt(d2); return nx + dx / d * r, ny + dy / d * r, True
    c = [(x - x0, (-1, x0 - r)), (x1 - x, (1, x1 + r)), (y - y0, (-2, y0 - r)), (y1 - y, (2, y1 + r))]
    m = min(c, key=lambda e: e[0])[1]
    return (m[1], y, True) if abs(m[0]) == 1 else (x, m[1], True)


class Game6X:
    def __init__(self, params=None, seed=None):
        self.p = params or P(); self.rng = random.Random(seed); self.reset()

    # ------------------------------------------------------------------ public map-frame views
    def _sync(self):
        for k in self.tanks:
            k.x, k.y, k.a = to_map_x(k.rx), k.ry, map_heading(k.rho)
            k.speed = math.hypot(k.vx * SX, k.vy)
            k.shield_t = k.shield_n * DT if k.state == 1 else 0.0
            k.unl_t = k.power_n * DT if k.state == 3 else 0.0
            k.speed_t = k.power_n * DT if k.state == 2 else 0.0
            k.reload_t = (RELOAD - k.reload_n) * DT if k.ammo < AMMO_MAX else 0.0
        self.shells = [[to_map_x(s[0]), s[1], s[2] * SX / DT, s[3] / DT, s[4]] for s in self._shells]
        self.crates = [(to_map_x(c[0]), c[1]) for c in self._crates]
        self.bricks = [[to_map_x(b[0]), b[1], BRICK_W * SX, BRICK_H] for b in self._bricks]
        self.palms = [PALMS_MAP[PALMS_R.index(q)] for q in self._palms]
        self.t = self.n * DT

    def reset(self, seed=None):
        if seed is not None: self.rng = random.Random(seed)
        self.n = 0; self.tanks = []
        for i, (x, y) in enumerate(SPAWN_R):
            k = Tank(); k.slot = i; k.team = 0 if i < 3 else 1
            k.rx, k.ry = float(x), float(y); k.rho = -90.0 if k.team == 0 else 90.0       # barrel (-sin r, cos r): red faces +x
            k.vx = k.vy = 0.0; k.rot_dir = (self.p.start_spin or START_ROT)[i]; k.pressed = False; k.alive = True
            k.ammo = AMMO_MAX; k.reload_n = 0; k.state = 0; k.power_n = 0; k.shield_n = 0; k.lock_t = 0.0; k.pen = None; k.shield_hits = 0
            self.tanks.append(k)
        self.gates = {}                              # slot -> steps left
        self._bricks = [list(b) for b in BRICKS_R]; self._palms = list(PALMS_R); self._shells = []   # [x,y,vx,vy,owner,rapid]
        self._crates = list(CRATES_R)
        self.score = [0, 0]; self.over = False; self.winner = None; self.events = []
        self._sync(); return self

    # ------------------------------------------------------------------ helpers
    def _solids(self):
        return WALLS_R + [PEN_R[s]["gate"] for s in self.gates]

    def _kill(self, vi, ki):
        k = self.tanks[vi]; team = self.tanks[ki].team
        if self.score[team] < WIN: self.score[team] += 1
        self.events.append(("kill", ki, vi))
        pen = PEN_R[vi]; k.rx, k.ry = map(float, pen["pos"]); k.vx = k.vy = 0.0
        self.gates[vi] = GATE_STEPS; k.alive = False; k.lock_t = GATE_STEPS * DT
        k.pen = (to_map_x(pen["gate"][0]), pen["gate"][1], to_map_x(pen["gate"][2]), pen["gate"][3], pen["gate"][1], 1)
        if self.score[team] >= WIN: self.over = True; self.winner = team

    # ------------------------------------------------------------------ step
    def step(self, actions):
        self.events = []
        if self.over: return
        self.n += 1
        for slot in list(self.gates):                 # jail gates
            self.gates[slot] -= 1; k = self.tanks[slot]; k.lock_t = self.gates[slot] * DT
            if self.gates[slot] <= 0:
                del self.gates[slot]; k.alive = True; k.lock_t = 0.0; k.pen = None; self._crates.append(PEN_R[slot]["crate"])
        for i, k in enumerate(self.tanks):
            want = bool(actions[i])
            # power timers (alarm[3] / shield object)
            if k.state == 1:
                k.shield_n -= 1
                if k.shield_n <= 0: k.state = 0
            elif k.state in (2, 3):
                k.power_n -= 1
                if k.power_n <= 0: k.state = 0
            # reload alarm[2]
            if k.ammo < AMMO_MAX:
                k.reload_n -= 1
                if k.reload_n <= 0:
                    k.ammo += 1; k.reload_n = RELOAD if k.ammo < AMMO_MAX else 0
            force = 0.0
            if not want:
                rd = k.rot_dir
                if k.pressed: k.rot_dir = -k.rot_dir; rd = k.rot_dir      # release flips the spin (same step)
                k.rho += rd * ROT_STEP; k.vx = k.vy = 0.0
            else:
                if not k.pressed:                                          # press
                    jit = self.rng.random() * self.p.fire_jitter * (1 if k.rot_dir > 0 else -1)
                    rho = math.radians(k.rho - jit * 0.0 + jit)
                    bx, by = -math.sin(rho), math.cos(rho)
                    if k.state == 3:
                        self._shells.append([k.rx + bx * 38, k.ry + by * 38, bx * RAPID_V, by * RAPID_V, i, True]); self.events.append(("shot", i))
                    else:
                        if k.ammo == AMMO_MAX or k.reload_n <= 0: k.reload_n = RELOAD
                        if k.ammo > 0:
                            k.ammo -= 1; force += F_RECOIL
                            self._shells.append([k.rx, k.ry, bx * SHELL_V, by * SHELL_V, i, False]); self.events.append(("shot", i))
                if force == 0.0: force += F_SPEED if k.state == 2 else F_DRIVE   # the firing step moves by recoil only (fit)
            k.pressed = want
            if force:                                                      # Box2D: v += dt F/m ; v *= 1/(1+dt c)
                r = math.radians(k.rho); bx, by = -math.sin(r), math.cos(r)
                acc = force / TANK_M / M_PER_PX * DT * DT                  # px/step added per step
                k.vx += bx * acc; k.vy += by * acc
            if want or force:
                f = 1.0 / (1.0 + DT * TANK_DAMP); k.vx *= f; k.vy *= f
                k.rx += k.vx; k.ry += k.vy
        self._collide()
        self._move_shells()
        if not self.over and self.n >= ROUND_STEPS:
            self.over = True; self.winner = 0 if self.score[0] > self.score[1] else 1 if self.score[1] > self.score[0] else None
        self._sync()

    def _collide(self):
        solids = self._solids(); r = TANK_R
        for i, k in enumerate(self.tanks):
            for _ in range(2):
                for rc in solids: k.rx, k.ry, _h = _push_circle_rect(k.rx, k.ry, r, rc)
            for q in self._palms:
                dx, dy = k.rx - q[0], k.ry - q[1]; d = math.hypot(dx, dy); m = r + PALM_R
                if 1e-6 < d < m: k.rx, k.ry = q[0] + dx / d * m, q[1] + dy / d * m
            for b in self._bricks:                                         # tanks push sandbags
                rc = (b[0] - BRICK_W / 2, b[1] - BRICK_H / 2, b[0] + BRICK_W / 2, b[1] + BRICK_H / 2)
                nx, ny = min(max(k.rx, rc[0]), rc[2]), min(max(k.ry, rc[1]), rc[3]); dx, dy = nx - k.rx, ny - k.ry; d = math.hypot(dx, dy)
                if d < r:
                    if d < 1e-6: dx, dy, d = 1.0, 0.0, 1.0
                    push = r - d; b[0] += dx / d * push * 0.7; b[1] += dy / d * push * 0.7
                    k.rx -= dx / d * push * 0.3; k.ry -= dy / d * push * 0.3
                    for rc2 in solids:
                        bx, by, hit = _push_circle_rect(b[0], b[1], BRICK_H / 2, rc2)
                        if hit: b[0], b[1] = bx, by
            for j in range(i):
                o = self.tanks[j]; dx, dy = k.rx - o.rx, k.ry - o.ry; d = math.hypot(dx, dy); m = 2 * r
                if 1e-6 < d < m:
                    s = (m - d) / 2 / d; k.rx += dx * s; k.ry += dy * s; o.rx -= dx * s; o.ry -= dy * s
            x0, y0, x1, y1 = ROOM_BOUNDS
            k.rx = min(max(k.rx, x0 - 40), x1 + 40); k.ry = min(max(k.ry, y0 - 40), y1 + 40)
            if k.state == 0 and k.alive:                                   # crate pickup (only without an active power)
                for c in list(self._crates):
                    if abs(k.rx - c[0]) < r + CRATE_H and abs(k.ry - c[1]) < r + CRATE_H:
                        self._crates.remove(c); typ = self.rng.choice((1, 2, 3)); k.state = typ
                        if typ == 1: k.shield_n = SHIELD_STEPS
                        else: k.power_n = POWER_STEPS
                        self.events.append(("power", i, ("shield", "speed", "ammo")[typ - 1])); break

    def _move_shells(self):
        keep = []; solids = self._solids()
        for s in self._shells:
            f = 1.0 / (1.0 + DT * SHELL_DAMP); s[2] *= f; s[3] *= f
            dead = False; sr = RAPID_R if s[5] else SHELL_R
            for sub in range(2):                                           # 2 sub-steps: shells move ~20 px/step
                s[0] += s[2] / 2; s[1] += s[3] / 2
                if any(rc[0] - sr < s[0] < rc[2] + sr and rc[1] - sr < s[1] < rc[3] + sr for rc in solids): dead = True; break
                owner = self.tanks[s[4]]
                for j, k in enumerate(self.tanks):
                    if k.team != owner.team and (k.rx - s[0]) ** 2 + (k.ry - s[1]) ** 2 < (TANK_R + sr) ** 2:
                        dead = True
                        if k.state == 1: self.events.append(("blocked", s[4], j))
                        elif not self.over: self._kill(j, s[4])
                        break
                if dead: break
                if any(abs(s[0] - b[0]) < BRICK_W / 2 + sr and abs(s[1] - b[1]) < BRICK_H / 2 + sr for b in self._bricks): dead = True; break
                if any(abs(s[0] - c[0]) < CRATE_H + sr and abs(s[1] - c[1]) < CRATE_H + sr for c in self._crates): dead = True; break
                for q in self._palms:
                    if (q[0] - s[0]) ** 2 + (q[1] - s[1]) ** 2 < (PALM_R + sr) ** 2: self._palms.remove(q); dead = True; break
                if dead: break
            if not dead and -50 < s[0] < 1330 and -50 < s[1] < 770: keep.append(s)
        self._shells = keep

    # ------------------------------------------------------------------ start-state variety (mid-game / endgame training)
    _TF = ("rx", "ry", "rho", "vx", "vy", "rot_dir", "pressed", "alive", "ammo", "reload_n", "state", "power_n", "shield_n", "lock_t")

    def save_state(self):
        """Compact copy of everything that evolves (for restarting later episodes from real mid-game moments)."""
        return dict(n=self.n, score=list(self.score), gates=dict(self.gates), tanks=[tuple(getattr(k, f) for f in self._TF) for k in self.tanks],
                    bricks=[list(b) for b in self._bricks], palms=list(self._palms), shells=[list(x) for x in self._shells], crates=list(self._crates))

    def load_state(self, st):
        self.n = st["n"]; self.score = list(st["score"]); self.gates = dict(st["gates"]); self.over = False; self.winner = None; self.events = []
        for k, vals in zip(self.tanks, st["tanks"]):
            for f, v in zip(self._TF, vals): setattr(k, f, v)
            k.pen = None
        for slot in self.gates:
            g = PEN_R[slot]["gate"]; self.tanks[slot].pen = (to_map_x(g[0]), g[1], to_map_x(g[2]), g[3], g[1], 1)
        self._bricks = [list(b) for b in st["bricks"]]; self._palms = list(st["palms"]); self._shells = [list(x) for x in st["shells"]]
        self._crates = list(st["crates"]); self._sync()

    def _free_spot(self, rng, taken):
        x0, y0, x1, y1 = ROOM_BOUNDS
        for _ in range(200):
            x, y = rng.uniform(x0 + TANK_R, x1 - TANK_R), rng.uniform(y0 + TANK_R, y1 - TANK_R)
            if any(_push_circle_rect(x, y, TANK_R + 2, rc)[2] for rc in WALLS_R): continue
            if any((x - q[0]) ** 2 + (y - q[1]) ** 2 < (TANK_R + PALM_R + 4) ** 2 for q in self._palms): continue
            if any(abs(x - b[0]) < BRICK_W / 2 + TANK_R + 2 and abs(y - b[1]) < BRICK_H / 2 + TANK_R + 2 for b in self._bricks): continue
            if any((x - a) ** 2 + (y - b) ** 2 < (2 * TANK_R + 6) ** 2 for a, b in taken): continue
            return x, y
        return None

    def randomize_state(self, rng):
        """Synthetic mid-/end-game: 5-60 s left, scores 0-2 each, scattered tanks (some locked in pens, some powered up),
        partial ammo, destroyed palms, crates lying around. rng: random.Random-like."""
        self.n = ROUND_STEPS - int(rng.uniform(5, 60) * 30); self.score = [rng.randint(0, 2), rng.randint(0, 2)]
        self._palms = [q for q in PALMS_R if rng.random() > 0.3]; self._bricks = [list(b) for b in BRICKS_R]
        for b in self._bricks: b[0] += rng.uniform(-12, 12); b[1] += rng.uniform(-8, 8)
        self.gates = {}; self._shells = []; taken = []
        for i, k in enumerate(self.tanks):
            k.vx = k.vy = 0.0; k.pressed = False; k.rot_dir = rng.choice((-1, 1)); k.rho = rng.uniform(-180, 180)
            k.ammo = rng.randint(0, AMMO_MAX); k.reload_n = RELOAD if k.ammo < AMMO_MAX else 0
            k.state = 0; k.power_n = k.shield_n = 0; k.alive = True; k.lock_t = 0.0; k.pen = None
            if rng.random() < 0.15:                                       # just killed: locked in its pen
                k.rx, k.ry = map(float, PEN_R[i]["pos"]); n_ = rng.randint(10, GATE_STEPS); self.gates[i] = n_
                k.alive = False; k.lock_t = n_ * DT; g = PEN_R[i]["gate"]; k.pen = (to_map_x(g[0]), g[1], to_map_x(g[2]), g[3], g[1], 1)
                continue
            spot = self._free_spot(rng, taken) or SPAWN_R[i]
            k.rx, k.ry = float(spot[0]), float(spot[1]); taken.append(spot)
            if rng.random() < 0.15:
                k.state = rng.choice((1, 2, 3))
                if k.state == 1: k.shield_n = rng.randint(20, SHIELD_STEPS)
                else: k.power_n = rng.randint(20, POWER_STEPS)
        self._crates = []
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            spot = self._free_spot(rng, taken)
            if spot: self._crates.append(spot); taken.append(spot)
        self.over = False; self.winner = None; self.events = []; self._sync()

    def snapshot(self):
        return dict(t=self.t, score=list(self.score), tanks=[(k.x, k.y, k.a, k.alive, k.ammo) for k in self.tanks], shells=[s[:2] for s in self.shells])


if __name__ == "__main__":
    import time
    g = Game6X(seed=0); rng = random.Random(1); t0 = time.time(); steps = 0; res = []; ev = {"power": 0, "blocked": 0, "kill": 0, "shot": 0}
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
