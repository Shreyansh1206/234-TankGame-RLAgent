"""Physics simulation of the Tanks minigame ("be the last tank standing").

Modes (see params.py): "p1" = 1-player mission vs 3 bots; "mp" = multiplayer arena 1
(rocks & bushes, unlimited ammo, intro firing lock, closing spiked walls, ~80 s rounds).

One `step()` = one game tick (1/30 s). Each tank is controlled by a single
button: `press` (True = finger down). Rules (measured on the real game):
  * released  -> rotate in place at rot_speed; direction flips on every press
  * held      -> no rotation, drive forward (ramp to v_max), stop instantly on release
  * each press fires one shell if ammo > 0; ammo max 5, +1 every reload_s while not full
  * one shell hit kills a tank; shells explode on anything solid
Physics (bricks pushed around, sliding on walls, barriers shoving tanks) via pymunk.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pymunk
import pymunk.autogeometry

from .params import DEFAULT_BUSHES, TICK, Params, default_bricks

COLORS = ("red", "yellow", "blue", "green")
SUBSTEPS = 4
CAT_SHELL = 0b10          # collision category: shapes that stop shells
SHELL_QUERY = pymunk.ShapeFilter(mask=CAT_SHELL)
MAPS_DIR = os.path.join(os.path.dirname(__file__), "maps")
_MAP_CACHE: dict = {}


def load_map(name: str) -> dict:
    if name not in _MAP_CACHE:
        m = json.load(open(os.path.join(MAPS_DIR, name)))
        # rocks -> convex pieces for pymunk
        m["rock_pieces"] = []
        for poly in m["rocks"]:
            pts = [tuple(p) for p in poly] + [tuple(poly[0])]
            try:
                pieces = pymunk.autogeometry.convex_decomposition(pts, 1.0)
            except Exception:  # wrong winding
                pieces = pymunk.autogeometry.convex_decomposition(pts[::-1], 1.0)
            m["rock_pieces"].append(pieces)
        _MAP_CACHE[name] = m
    return _MAP_CACHE[name]


def _tri(t: float, lo: float, hi: float, speed: float, start: float, direction: int) -> tuple[float, float]:
    """Triangle wave between lo and hi; returns (position, velocity)."""
    span = hi - lo
    period = 2 * span / speed
    # phase distance travelled along the unfolded path from `lo` going up
    s0 = (start - lo) if direction > 0 else (2 * span - (start - lo))
    s = (s0 + speed * t) % (2 * span)
    if s <= span:
        return lo + s, speed
    return lo + 2 * span - s, -speed


@dataclass
class Tank:
    color: str
    body: pymunk.Body
    shape: pymunk.Shape
    alive: bool = True
    pressed: bool = False
    rot_dir: int = 1
    speed: float = 0.0
    ammo: int | None = 5
    reload_timer: float = 0.0     # time accumulated toward next reload
    kills: int = 0
    shots: int = 0
    heat: float = 0.0
    overheat_t: float = 0.0       # >0 while the gun is locked
    control: pymunk.Body | None = None

    @property
    def heading(self) -> float:  # degrees, (-180, 180]
        return (math.degrees(self.body.angle) + 180.0) % 360.0 - 180.0


@dataclass
class Shell:
    owner: str
    pos: np.ndarray
    vel: np.ndarray
    alive: bool = True


@dataclass
class Event:
    t: float
    kind: str          # 'shot', 'kill', 'brick_hit', 'bush_destroyed', 'shell_wall', ...
    data: dict = field(default_factory=dict)


class BotPolicy:
    """Stochastic one-button bot: press, hold H, release, rotate R, repeat.

    H and R are sampled from durations measured on the real game's bots
    (between consecutive shots: hold estimated from distance travelled)."""

    _samples = None

    def __init__(self, rng: np.random.Generator):
        if BotPolicy._samples is None:
            p = os.path.join(os.path.dirname(__file__), "bot_samples.json")
            BotPolicy._samples = json.load(open(p))
        self.rng = rng
        self.hold = np.array(BotPolicy._samples["hold_s"])
        self.rot = np.array(BotPolicy._samples["rotate_s"])
        self.pressed = False
        self.timer = float(self.rng.choice(self.rot)) * self.rng.uniform(0.2, 1.0)

    def act(self, dt: float) -> bool:
        self.timer -= dt
        if self.timer <= 0:
            self.pressed = not self.pressed
            pool = self.hold if self.pressed else self.rot
            # small jitter so we don't replay the exact empirical values
            self.timer = max(dt, float(self.rng.choice(pool)) * self.rng.uniform(0.85, 1.15))
        return self.pressed


class TanksGame:
    def __init__(self, params: Params | None = None, seed: int | None = None, bots: bool = True):
        self.p = params or Params()
        self.rng = np.random.default_rng(seed)
        self.use_bots = bots
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        p = self.p
        self.t = 0.0
        self.events: list[Event] = []
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.shape_info: dict = {}

        # arena walls
        sb = self.space.static_body
        r = 5.0
        corners = [(p.x_min - r, p.y_min - r), (p.x_max + r, p.y_min - r), (p.x_max + r, p.y_max + r), (p.x_min - r, p.y_max + r)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            s = pymunk.Segment(sb, a, b, r)
            s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
            s.friction = 0.6
            self.space.add(s)
            self.shape_info[s] = ("wall", None)

        self.bricks, self.barriers, self.bushes = [], [], []
        self.rocks, self.big_bushes = [], []
        if p.mode == "mp":
            self._build_mp_map()
        else:
            self._build_p1_map()

        # tanks
        self.tanks: dict[str, Tank] = {}
        if p.mode == "mp":
            players = [c for c in COLORS if c in p.players]
            pts = [tuple(xy) for xy in self.map["spawns"]]
            order = self.rng.permutation(len(pts)) if p.shuffle_spawns else np.arange(len(pts))
            # ~ heading at round start: tanks spin during the drop-in intro -> uniform random
            spawn_of = {c: (*pts[order[k]], float(self.rng.uniform(-180, 180))) for k, c in enumerate(players)}
        else:
            players = list(COLORS)
            spawn_of = {c: p.spawns[c] for c in players}
        for c in players:
            x, y, h = spawn_of[c]
            if h is None:
                h = float(self.rng.uniform(-180, 180))
            m = p.tank_mass
            b = pymunk.Body(m, pymunk.moment_for_box(m, (p.tank_len, p.tank_wid)))
            b.position = (x, y)
            b.angle = math.radians(h)
            s = pymunk.Poly.create_box(b, (p.tank_len, p.tank_wid), radius=0.5)
            s.friction = p.tank_friction
            s.elasticity = 0.0
            s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
            # force-limited drive: a kinematic control body pulls the tank via joints,
            # so contacts (walls, barriers, other tanks) can resist it
            ctrl = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            ctrl.position = b.position
            pj = pymunk.PivotJoint(ctrl, b, (0, 0), (0, 0))
            pj.max_bias = 0
            pj.max_force = p.drive_force
            gj = pymunk.GearJoint(ctrl, b, 0.0, 1.0)
            gj.max_bias = 0
            gj.max_force = p.turn_torque
            self.space.add(b, s, ctrl, pj, gj)
            self.tanks[c] = Tank(c, b, s, rot_dir=p.initial_rot_dir, ammo=p.ammo_max, control=ctrl)
            tk = self.tanks[c]
            tk.joints = (pj, gj)
            self.shape_info[s] = ("tank", c)
        self.wrecks = []
        self.shells: list[Shell] = []
        self.bots = ({c: BotPolicy(self.rng) for c in COLORS if c != "red"}
                     if (self.use_bots and p.mode == "p1") else {})
        self.wall_x = None   # left wall kill-line x while walls are active
        # hit box for the spiked walls: body + barrel (local coords, x = forward)
        hl, hw = p.tank_len / 2, p.tank_wid / 2
        self._kill_box = [(-hl, -hw), (hl + p.barrel, -hw), (hl + p.barrel, hw), (-hl, hw)]
        return self

    def _build_p1_map(self):
        p, sb = self.p, self.space.static_body
        # bricks
        damp = p.brick_damping

        def brick_vel(body, gravity, damping, dt):
            pymunk.Body.update_velocity(body, gravity, math.exp(-damp * dt), dt)

        for i, (x, y, w, h) in enumerate(default_bricks()):
            b = pymunk.Body(p.brick_mass, pymunk.moment_for_box(p.brick_mass, (w, h)))
            b.position = (x, y)
            b.velocity_func = brick_vel
            s = pymunk.Poly.create_box(b, (w, h), radius=0.5)
            s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
            s.friction = 0.5
            s.elasticity = 0.1
            self.space.add(b, s)
            self.bricks.append((b, s, (w, h)))
            self.shape_info[s] = ("brick", i)

        # barriers (kinematic)
        for name, size in (("vtop", p.vbar_size), ("vbot", p.vbar_size), ("hleft", p.hbar_size), ("hright", p.hbar_size)):
            b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            s = pymunk.Poly.create_box(b, size)
            s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
            s.friction = 0.5
            self.space.add(b, s)
            self.barriers.append((name, b, s, size))
            self.shape_info[s] = ("barrier", name)
        self._update_barriers(0.0, set_pos=True)

        # bushes
        for i, (x, y) in enumerate(DEFAULT_BUSHES):
            s = pymunk.Circle(sb, p.bush_radius, (x, y))
            s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
            s.friction = 0.5
            if not p.bushes_block_tanks:
                s.sensor = True
            self.space.add(s)
            self.shape_info[s] = ("bush", len(self.bushes))
            self.bushes.append([x, y, s, True, p.bush_radius])

    def _build_mp_map(self):
        p, sb = self.p, self.space.static_body
        m = load_map(p.map_file)
        self.map = m
        for i, pieces in enumerate(m["rock_pieces"]):
            for poly in pieces:
                s = pymunk.Poly(sb, poly)
                s.friction = 0.5
                s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
                self.space.add(s)
                self.shape_info[s] = ("rock", i)
            self.rocks.append(m["rocks"][i])
        # big bushes: destroyed by one shell (measured) -> same bookkeeping as sprouts
        if p.mp_bushes_destructible:
            for (x, y) in m["bushes"]:
                s = pymunk.Circle(sb, m["bush_radius"], (x, y))
                s.sensor = not p.mp_bush_blocks_tanks
                s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
                self.space.add(s)
                self.shape_info[s] = ("bush", len(self.bushes))
                self.bushes.append([x, y, s, True, m["bush_radius"]])
        for i, (x, y) in enumerate([] if p.mp_bushes_destructible else m["bushes"]):
            s = pymunk.Circle(sb, m["bush_radius"], (x, y))
            s.sensor = not p.mp_bush_blocks_tanks
            cat = (CAT_SHELL if p.mp_bush_blocks_shells else 0) | 1
            s.filter = pymunk.ShapeFilter(categories=cat)
            self.space.add(s)
            self.shape_info[s] = ("bigbush", i)
            self.big_bushes.append((x, y))
        # sprouts: destroyed by one shell (same bookkeeping as p1 bushes)
        for i, (x, y) in enumerate(m["sprouts"]):
            s = pymunk.Circle(sb, m["sprout_radius"], (x, y))
            s.sensor = not p.sprout_blocks_tanks
            s.filter = pymunk.ShapeFilter(categories=CAT_SHELL | 1)
            self.space.add(s)
            self.shape_info[s] = ("bush", len(self.bushes))
            self.bushes.append([x, y, s, True, m["sprout_radius"]])

    def _update_barriers(self, t: float, set_pos=False):
        p = self.p
        ty, vy = _tri(t, *p.vbar_range, p.vbar_speed, start=p.vbar_range[1], direction=-1)
        lx, vx = _tri(t, *p.hbar_range, p.hbar_speed, start=p.hbar_range[0], direction=+1)
        targets = {
            "vtop": ((p.vbar_x, ty), (0, vy)),
            "vbot": ((p.vbar_x, p.vbar_mirror - ty), (0, -vy)),
            "hleft": ((lx, p.hbar_y), (vx, 0)),
            "hright": ((p.hbar_mirror - lx, p.hbar_y), (-vx, 0)),
        }
        for name, b, s, size in self.barriers:
            pos, vel = targets[name]
            b.velocity = vel
            if set_pos:
                b.position = pos
        return targets

    # ------------------------------------------------------------------ step
    def step(self, red_press: bool | None = None, presses: dict | None = None):
        """Advance one tick. `red_press` controls red; `presses` can override any colour."""
        p, dt = self.p, TICK
        actions = {}
        for c, bot in self.bots.items():
            actions[c] = bot.act(dt)
        if red_press is not None:
            actions["red"] = bool(red_press)
        if presses:
            actions.update(presses)

        # --- button logic (edge-triggered) ---
        for c, tk in self.tanks.items():
            if not tk.alive:
                continue
            want = bool(actions.get(c, False))
            if want and not tk.pressed:          # press: flip rotation, fire
                tk.rot_dir = -tk.rot_dir
                tk.speed = 0.0
                if self.t < p.fire_lock_s or tk.overheat_t > 0:
                    pass                          # intro / overheated: turning works, firing does not
                elif tk.ammo is None:             # unlimited ammo (multiplayer), limited by heat
                    tk.shots += 1
                    self._fire(tk)
                    if p.overheat:
                        tk.heat += 1.0
                        if tk.heat >= p.heat_max - 1e-6:
                            tk.overheat_t = p.overheat_s
                elif tk.ammo > 0:
                    if tk.ammo == p.ammo_max:
                        tk.reload_timer = 0.0
                    tk.ammo -= 1
                    tk.shots += 1
                    self._fire(tk)
            if not want and tk.pressed:          # release: stop instantly
                tk.speed = 0.0
            tk.pressed = want
            if p.overheat:
                tk.heat = max(0.0, tk.heat - p.heat_decay * dt)
                if tk.overheat_t > 0:
                    tk.overheat_t = max(0.0, tk.overheat_t - dt)
            # reload: periodic while below max, timer not reset by shots
            if tk.ammo is not None and tk.ammo < p.ammo_max:
                tk.reload_timer += dt
                if tk.reload_timer >= p.reload_s - 1e-6:
                    tk.reload_timer -= p.reload_s
                    tk.ammo += 1
                    if tk.ammo == p.ammo_max:
                        tk.reload_timer = 0.0

        # --- physics substeps ---
        h = dt / SUBSTEPS
        for k in range(SUBSTEPS):
            ts = self.t + (k + 1) * h
            if self.barriers:
                self._update_barriers(ts - h)
            for c, tk in self.tanks.items():
                if not tk.alive:
                    continue
                b, ctrl = tk.body, tk.control
                if tk.pressed:
                    tk.speed = min(p.v_max, tk.speed + p.accel * h)
                    ctrl.velocity = (tk.speed * math.cos(b.angle), tk.speed * math.sin(b.angle))
                    ctrl.angular_velocity = 0.0
                else:
                    ctrl.velocity = (0.0, 0.0)
                    ctrl.angular_velocity = math.radians(p.rot_speed) * tk.rot_dir
            self.space.step(h)
            # keep kinematic barriers exactly on their analytic track
            if self.barriers:
                targets = self._update_barriers(ts)
                for name, b, s, size in self.barriers:
                    b.position = targets[name][0]
            if p.walls:
                self._update_walls(ts)
            self._move_shells(h)
        self.t += dt
        return self

    def _update_walls(self, t: float):
        p = self.p
        if t < p.wall_t0:
            self.wall_x = None
            return
        self.wall_x = min(p.wall_stop, p.x_min + p.wall_speed * (t - p.wall_t0))
        left, right = self.wall_x, p.wall_mirror - self.wall_x
        for tk in list(self.tanks.values()):
            if not tk.alive:
                continue
            xs = [tk.body.local_to_world(v).x for v in self._kill_box]
            if min(xs) < left or max(xs) > right:
                self._kill(tk, "wall")
        for sh in self.shells:
            if sh.alive and (sh.pos[0] < left or sh.pos[0] > right):
                sh.alive = False
                self.events.append(Event(self.t, "shell_spikewall", {"owner": sh.owner}))

    @property
    def walls_done_t(self) -> float:
        p = self.p
        return p.wall_t0 + (p.wall_stop - p.x_min) / p.wall_speed + p.end_after_walls

    def _fire(self, tk: Tank):
        a = tk.body.angle
        d = np.array([math.cos(a), math.sin(a)])
        pos = np.array(tk.body.position) + d * self.p.shell_spawn
        self.shells.append(Shell(tk.color, pos, d * self.p.shell_speed))
        self.events.append(Event(self.t, "shot", {"owner": tk.color, "pos": pos.tolist(), "heading": tk.heading}))

    def _move_shells(self, h: float):
        p = self.p
        for sh in self.shells:
            if not sh.alive:
                continue
            start = sh.pos
            end = sh.pos + sh.vel * h
            hit = self.space.segment_query_first(tuple(start), tuple(end), p.shell_radius, SHELL_QUERY)
            if hit is None:
                sh.pos = end
                continue
            sh.alive = False
            kind, ref = self.shape_info.get(hit.shape, ("unknown", None))
            if kind == "tank":
                tk = self.tanks[ref]
                if tk.alive:
                    self._kill(tk, sh.owner)
            elif kind == "brick":
                b = self.bricks[ref][0]
                d = sh.vel / np.linalg.norm(sh.vel)
                b.apply_impulse_at_world_point(tuple(d * p.brick_impulse), tuple(hit.point))
                self.events.append(Event(self.t, "brick_hit", {"brick": ref}))
            elif kind == "bush":
                bush = self.bushes[ref]
                if bush[3]:
                    bush[3] = False
                    self.space.remove(bush[2])
                    self.events.append(Event(self.t, "bush_destroyed", {"bush": ref}))
            else:
                self.events.append(Event(self.t, f"shell_{kind}", {"owner": sh.owner}))
        self.shells = [s for s in self.shells if s.alive]

    def _kill(self, tk: Tank, killer: str):
        tk.alive = False
        tk.pressed = False
        if killer in self.tanks and killer != tk.color:
            self.tanks[killer].kills += 1
        pos, ang = tk.body.position, tk.body.angle
        self.space.remove(tk.body, tk.shape, tk.control, *tk.joints)
        del self.shape_info[tk.shape]
        if self.p.wrecks_block:
            wb = pymunk.Body(body_type=pymunk.Body.STATIC)
            wb.position, wb.angle = pos, ang
            ws = pymunk.Poly.create_box(wb, (self.p.tank_len, self.p.tank_wid))
            self.space.add(wb, ws)
            self.shape_info[ws] = ("wreck", tk.color)
            self.wrecks.append((tk.color, wb, ws))
        else:
            self.wrecks.append((tk.color, None, None))
        tk.wreck_pose = (pos.x, pos.y, math.degrees(ang))
        self.events.append(Event(self.t, "kill", {"victim": tk.color, "killer": killer}))

    # ------------------------------------------------------------------ queries
    @property
    def red_alive(self) -> bool:
        return self.tanks["red"].alive

    @property
    def bots_alive(self) -> list[str]:
        return [c for c in COLORS if c != "red" and self.tanks[c].alive]

    @property
    def alive(self) -> list[str]:
        return [c for c, tk in self.tanks.items() if tk.alive]

    def done(self) -> bool:
        if self.p.mode == "mp":
            return (len(self.alive) <= 1 or self.t >= self.p.max_time
                    or (self.p.walls and self.t >= self.walls_done_t))
        return (not self.red_alive) or (not self.bots_alive) or self.t >= self.p.max_time

    def winners(self) -> list[str]:
        """Tanks credited with the win once done(): last standing, or every survivor at the end."""
        return self.alive

    def snapshot(self) -> dict:
        """Plain-data state (for logging / observation building)."""
        return {
            "t": self.t,
            "tanks": {c: {"x": tk.body.position.x if tk.alive else tk.wreck_pose[0],
                          "y": tk.body.position.y if tk.alive else tk.wreck_pose[1],
                          "heading": tk.heading if tk.alive else tk.wreck_pose[2],
                          "alive": tk.alive, "pressed": tk.pressed, "rot_dir": tk.rot_dir,
                          "speed": tk.speed, "ammo": tk.ammo, "reload": tk.reload_timer,
                          "heat": tk.heat, "overheat": tk.overheat_t}
                      for c, tk in self.tanks.items()},
            "shells": [(s.owner, float(s.pos[0]), float(s.pos[1]), float(s.vel[0]), float(s.vel[1])) for s in self.shells],
            "bricks": [(b.position.x, b.position.y, math.degrees(b.angle)) for b, _, _ in self.bricks],
            "bushes": [(b[0], b[1], b[3], b[4]) for b in self.bushes],
            "barriers": {name: (b.position.x, b.position.y) for name, b, _, _ in self.barriers},
            "wall_x": self.wall_x,
        }
