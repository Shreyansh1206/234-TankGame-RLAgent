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
SHELL_V = 19.95; RAPID_V = 12.84; SHELL_DAMP = 0.1; SHELL_R = 6.0; RAPID_R = 8.0   # RAPID_V: rapid (turret / unlimited) shells measured 12.8 px/step at spawn on the real game (was 30.7 = a normal-shell launch transient)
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

# ---------------------------------------------------------------- FLAG maps (rmTank6P3 / 6P4 / 6P5), objTank2vs2Control
FLAG = MAP in ("3", "4", "5")
OVALS_R = []; OVAL_R = 35.0; TURRETS_R = []; TURRET_R = 23.0; FLAG_R = {}; HOME_HALF = 23.0; FLAG_PICK_R = 14.0
TURRET_FIRST, TURRET_PERIOD = 90, 60
if FLAG:
    ROOM_BOUNDS = (224.0, 32.0, 1056.0, 704.0)
    _common = [(1056, 34, 1, 21), (960, 96, 3, 2), (224, 704, 26, 1), (224, 576, 3, 2), (960, 576, 3, 2), (1056, 640, 1, 2),
               (224, 0, 26, 1), (192, 32, 1, 21), (224, 96, 3, 2), (384, 576, 3, 2), (480, 576, 1, 4), (800, 96, 3, 2), (768, 32, 1, 4)]
    _extra = {"3": [(512, 192, 2, 2), (576, 320, 4, 3), (704, 480, 2, 2), (672, 416, 2, 2), (544, 256, 2, 2)],
              "4": [(320, 480, 2, 1), (896, 224, 2, 1), (544, 160, 2, 2), (608, 320, 2, 3), (672, 512, 2, 2)],
              "5": [(320, 480, 2, 1), (896, 224, 2, 1)]}[MAP]
    WALLS_R = [_rect(*w) for w in _common + _extra]
    PALMS_R = [] if MAP != "5" else [(576, 288), (672, 400), (640, 368), (608, 320), (728, 600), (728, 664), (544, 128), (544, 64),
                                     (688, 304), (560, 384), (720, 432), (528, 256), (744, 480), (560, 232)]
    BRICKS_R = [] if MAP != "3" else [(512.0, 64.0), (512.0, 128.0), (768.0, 608.0), (768.0, 672.0), (704.0, 640.0), (576.0, 96.0),
                                      (576.0, 160.0), (704.0, 576.0)]
    BRICK_W, BRICK_H = 42.0, 42.0                       # objCrateMetal (pushable, stops shells)
    CRATES_R = [] if MAP != "5" else [(864.0, 448.0), (864.0, 384.0), (864.0, 320.0), (416.0, 352.0), (416.0, 416.0), (416.0, 288.0)]
    OVALS_R = [] if MAP != "5" else [(688, 488), (770, 542), (684, 534), (710, 514), (580, 198), (546, 188), (506, 190)]
    TURRETS_R = [] if MAP != "4" else [(416.0, 352.0, 0), (864.0, 384.0, 1)]   # (x, y, team whose shells it fires)
    FLAG_R = {0: (256.0, 360.0), 1: (1024.0, 360.0)} if MAP != "5" else {0: (256.0, 352.0), 1: (1024.0, 384.0)}   # = homes
    SPAWN_R = ([(256, 192), (256, 416), (256, 544), (1024, 192), (1024, 320), (1024, 544)] if MAP != "5" else
               [(320, 288), (320, 352), (320, 416), (960, 320), (960, 384), (960, 448)])
    # non-DM (flag) respawns, phone branch; jail = objJailGate (32x64) at Jpos (+16 in y below the middle), 270 steps, no crate
    PEN_R = [dict(pos=(256, 64), gate=(288, 32, 320, 96), crate=None), dict(pos=(448, 672), gate=(384, 640, 416, 704), crate=None),
             dict(pos=(256, 656), gate=(288, 640, 320, 704), crate=None), dict(pos=(1024, 64), gate=(960, 32, 992, 96), crate=None),
             dict(pos=(832, 64), gate=(864, 32, 896, 96), crate=None), dict(pos=(1024, 656), gate=(960, 640, 992, 704), crate=None)]
    GATE_STEPS = 270
    ROUND_STEPS = 180 * 30                              # the game has no timer; training episodes are capped (draw)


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


class _FixedRng:
    """rng stub so _free_spot can validate one given point."""
    def __init__(self, x, y): self.v = [x, y]; self.i = 0
    def uniform(self, a, b):
        v = self.v[self.i % 2]; self.i += 1; return v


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
        if FLAG:
            fl = {}
            for t_ in (0, 1):
                o = self.flag_owner.get(t_)
                x_, y_ = (self.tanks[o].rx, self.tanks[o].ry) if o is not None else FLAG_R[t_]
                fl[t_] = (to_map_x(x_), y_)
            self.flags = fl; self.homes = {t_: (to_map_x(FLAG_R[t_][0]), FLAG_R[t_][1]) for t_ in (0, 1)}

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
        self.flag_owner = {0: None, 1: None}           # flag of team t -> slot of the enemy tank carrying it (FLAG maps)
        self._sync(); return self

    # ------------------------------------------------------------------ helpers
    def _solids(self):
        return WALLS_R + [PEN_R[s]["gate"] for s in self.gates]

    def _kill(self, vi, ki):
        k = self.tanks[vi]; team = self.tanks[ki].team
        if not FLAG and self.score[team] < WIN: self.score[team] += 1
        self.events.append(("kill", ki, vi))
        if FLAG:
            for t_ in (0, 1):
                if self.flag_owner.get(t_) == vi: self.flag_owner[t_] = None; self.events.append(("flag_return", t_))
        pen = PEN_R[vi]; k.rx, k.ry = map(float, pen["pos"]); k.vx = k.vy = 0.0
        self.gates[vi] = GATE_STEPS; k.alive = False; k.lock_t = GATE_STEPS * DT
        k.pen = (to_map_x(pen["gate"][0]), pen["gate"][1], to_map_x(pen["gate"][2]), pen["gate"][3], pen["gate"][1], 1)
        if not FLAG and self.score[team] >= WIN: self.over = True; self.winner = team

    # ------------------------------------------------------------------ step
    def step(self, actions):
        self.events = []
        if self.over: return
        self.n += 1
        for slot in list(self.gates):                 # jail gates
            self.gates[slot] -= 1; k = self.tanks[slot]; k.lock_t = self.gates[slot] * DT
            if self.gates[slot] <= 0:
                del self.gates[slot]; k.alive = True; k.lock_t = 0.0; k.pen = None
                if PEN_R[slot]["crate"] is not None: self._crates.append(PEN_R[slot]["crate"])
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
            self.over = True
            self.winner = None if FLAG else (0 if self.score[0] > self.score[1] else 1 if self.score[1] > self.score[0] else None)
        self._sync()

    def _collide(self):
        solids = self._solids(); r = TANK_R
        for i, k in enumerate(self.tanks):
            for _ in range(2):
                for rc in solids: k.rx, k.ry, _h = _push_circle_rect(k.rx, k.ry, r, rc)
            for q in self._palms:
                dx, dy = k.rx - q[0], k.ry - q[1]; d = math.hypot(dx, dy); m = r + PALM_R
                if 1e-6 < d < m: k.rx, k.ry = q[0] + dx / d * m, q[1] + dy / d * m
            for qx, qy, qr in [(o[0], o[1], OVAL_R) for o in OVALS_R] + [(t[0], t[1], TURRET_R) for t in TURRETS_R]:
                dx, dy = k.rx - qx, k.ry - qy; d = math.hypot(dx, dy); m = r + qr
                if 1e-6 < d < m: k.rx, k.ry = qx + dx / d * m, qy + dy / d * m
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
            elif k.alive and self._crates:                                 # powered tank: crates are pushable physics bodies
                self._push_crates(k, r)
        if FLAG and not self.over: self._flags()

    def _push_crates(self, k, r):
        """Tank (circle r) vs crate (box 2*CRATE_H): split the overlap (crate ~40% of the tank mass -> it moves 70%);
        a crate that would enter a wall / brick / other crate stays and the tank takes the whole push (pinned crate)."""
        solids = self._solids(); h = CRATE_H
        for ci, c in enumerate(self._crates):
            dx, dy = k.rx - c[0], k.ry - c[1]
            px, py = max(-h, min(h, dx)), max(-h, min(h, dy))            # closest box point to the tank centre
            ex, ey = dx - px, dy - py; d = math.hypot(ex, ey)
            if d >= r: continue
            if d < 1e-6:                                                # centre inside the box: push out along the larger axis
                if abs(dx) > abs(dy): ex, ey, d = (1.0 if dx >= 0 else -1.0), 0.0, 1.0; pen = r + h - abs(dx)
                else: ex, ey, d = 0.0, (1.0 if dy >= 0 else -1.0), 1.0; pen = r + h - abs(dy)
            else: pen = r - d
            nx, ny = ex / d, ey / d
            cx, cy = c[0] - nx * pen * 0.7, c[1] - ny * pen * 0.7
            blocked = (any(rc[0] - h < cx < rc[2] + h and rc[1] - h < cy < rc[3] + h for rc in solids)
                       or any(abs(cx - b[0]) < h + BRICK_W / 2 and abs(cy - b[1]) < h + BRICK_H / 2 for b in self._bricks)
                       or any(j != ci and abs(cx - o[0]) < 2 * h and abs(cy - o[1]) < 2 * h for j, o in enumerate(self._crates)))
            if blocked: k.rx += nx * pen; k.ry += ny * pen
            else: self._crates[ci] = (cx, cy); k.rx += nx * pen * 0.3; k.ry += ny * pen * 0.3

    def _flags(self):
        """objFlag* / objTank*Home: pick up a free enemy flag at its base; carrying it into your own home captures (+2, game over)."""
        for t in (0, 1):                                                   # flag of team t, taken by team 1-t
            if self.flag_owner[t] is None:
                fx, fy = FLAG_R[t]
                for k in self.tanks:
                    if k.team != t and k.alive and (k.rx - fx) ** 2 + (k.ry - fy) ** 2 < (TANK_R + FLAG_PICK_R) ** 2:
                        self.flag_owner[t] = k.slot; self.events.append(("pickup", k.slot, t)); break
        for t in (0, 1):
            o = self.flag_owner[t]
            if o is None: continue
            k = self.tanks[o]; hx, hy = FLAG_R[k.team]
            if abs(k.rx - hx) < HOME_HALF + TANK_R and abs(k.ry - hy) < HOME_HALF + TANK_R:
                self.score[k.team] += 2; self.over = True; self.winner = k.team; self.events.append(("capture", o, t)); return

    def _move_shells(self):
        keep = []; solids = self._solids()
        if TURRETS_R and self.n >= TURRET_FIRST and (self.n - TURRET_FIRST) % TURRET_PERIOD == 0:
            for tx, ty, team in TURRETS_R:                                 # two rapid shells, up and down; they hurt the other team only
                own = 0 if team == 0 else 3
                for d in (1.0, -1.0): self._shells.append([tx, ty + 38 * d, 0.0, RAPID_V * d, own, True])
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
                if any((s[0] - q[0]) ** 2 + (s[1] - q[1]) ** 2 < (OVAL_R + sr) ** 2 for q in OVALS_R): dead = True; break
                if any((s[0] - q[0]) ** 2 + (s[1] - q[1]) ** 2 < (TURRET_R + sr) ** 2 for q in TURRETS_R): dead = True; break
                for q in self._palms:
                    if (q[0] - s[0]) ** 2 + (q[1] - s[1]) ** 2 < (PALM_R + sr) ** 2: self._palms.remove(q); dead = True; break
                if dead: break
            if not dead and -50 < s[0] < 1330 and -50 < s[1] < 770: keep.append(s)
        self._shells = keep

    # ------------------------------------------------------------------ start-state variety (mid-game / endgame training)
    _TF = ("rx", "ry", "rho", "vx", "vy", "rot_dir", "pressed", "alive", "ammo", "reload_n", "state", "power_n", "shield_n", "lock_t")

    def save_state(self):
        """Compact copy of everything that evolves (for restarting later episodes from real mid-game moments)."""
        return dict(n=self.n, score=list(self.score), gates=dict(self.gates), flag_owner=dict(getattr(self, "flag_owner", {0: None, 1: None})), tanks=[tuple(getattr(k, f) for f in self._TF) for k in self.tanks],
                    bricks=[list(b) for b in self._bricks], palms=list(self._palms), shells=[list(x) for x in self._shells], crates=list(self._crates))

    def load_state(self, st):
        self.n = st["n"]; self.score = list(st["score"]); self.gates = dict(st["gates"]); self.over = False; self.winner = None; self.events = []
        self.flag_owner = dict(st.get("flag_owner", {0: None, 1: None}))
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
            if any((x - q[0]) ** 2 + (y - q[1]) ** 2 < (TANK_R + OVAL_R + 4) ** 2 for q in OVALS_R): continue
            if any((x - q[0]) ** 2 + (y - q[1]) ** 2 < (TANK_R + TURRET_R + 4) ** 2 for q in TURRETS_R): continue
            if any(abs(x - b[0]) < BRICK_W / 2 + TANK_R + 2 and abs(y - b[1]) < BRICK_H / 2 + TANK_R + 2 for b in self._bricks): continue
            if any((x - a) ** 2 + (y - b) ** 2 < (2 * TANK_R + 6) ** 2 for a, b in taken): continue
            return x, y
        return None

    def randomize_state(self, rng):
        """Synthetic mid-/end-game: 5-60 s left, scores 0-2 each, scattered tanks (some locked in pens, some powered up),
        partial ammo, destroyed palms, crates lying around. rng: random.Random-like."""
        self.n = ROUND_STEPS - int(rng.uniform(5, 60) * 30); self.score = [rng.randint(0, 2), rng.randint(0, 2)]
        if FLAG: self.n = rng.randint(0, ROUND_STEPS // 2); self.score = [0, 0]; self.flag_owner = {0: None, 1: None}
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
        if FLAG:                                                            # reverse curriculum: carriers at various distances from home
            for t in (0, 1):                                               # t = team that may be carrying the enemy flag
                if rng.random() < 0.35:
                    cands = [k for k in self.tanks if k.team == t and k.alive]
                    if cands:
                        k = rng.choice(cands); hx, hy = FLAG_R[t]; dist = rng.uniform(60, 760)
                        for _ in range(30):                                # put the carrier ~dist from its home on a free spot
                            ang = rng.uniform(0, 2 * math.pi); x, y = hx + math.cos(ang) * dist, hy + math.sin(ang) * dist * 0.6
                            if ROOM_BOUNDS[0] + 30 < x < ROOM_BOUNDS[2] - 30 and ROOM_BOUNDS[1] + 30 < y < ROOM_BOUNDS[3] - 30 and \
                                    self._free_spot(_FixedRng(x, y), [(o.rx, o.ry) for o in self.tanks if o is not k]):
                                k.rx, k.ry = x, y; break
                        self.flag_owner[1 - t] = k.slot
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
