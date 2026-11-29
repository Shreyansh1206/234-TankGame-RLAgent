"""Training environment: ONE agent controls all 3 tanks of one side in the 6P game (sim/game6.py).

obs (dict of float32 arrays), all in the agent's own-team frame (side 1 is point-reflected onto side 0's layout):
  self  (3, D_SELF)        per own tank: state, latency-predicted heading, pending presses, game context, map bits
  ene   (3, 3, D_ENE)      per own tank x enemy: aim/threat features (lead bearing, ticks to align, line of fire, would-hit)
  mate  (3, 2, D_MATE)     per own tank x teammate
  shell (3, K_SHELL, D_SH) per own tank x nearest enemy shells (threat: time / distance of closest approach)
  alive (3,)               own tanks alive (dead tanks' actions are ignored / masked in the loss)
  priv  (D_PRIV,)          privileged true state for the centralised critic (training only)
action: 3 bits (button held per own tank), applied after a per-episode delay of 3-6 ticks (real phone latency).
reward (team): win +1 / loss -1 / draw DRAW_R, enemy killed +KILL_R, own tank lost -KILL_R, own shot -shot_cost.
"""
from __future__ import annotations

import math, os
from collections import deque

import numpy as np

from sim.game6 import ARENA, CRATES, PALMS, PALM_TRUNK, BRICKS0, START_SPIN, STATIC_SOLID, TICK, WALLS, Game6, P
SIM_X = os.environ.get("SIM6") == "x"
# start-state mix (normal, snapshot, synthetic): START_MIX="0.4,0.3,0.3" -> episodes also start from mid-game / endgame states
START_MIX = tuple(float(v) for v in os.environ.get("START_MIX", "1,0,0").split(","))
AIM_ASSIST = os.environ.get("AIM_ASSIST") == "1" and SIM_X
_SX = 917.0 / 768.0


def rot_map(a, d_room):
    """Rotate a map-frame heading by d_room degrees measured in the game's (unstretched) room frame."""
    r = math.radians(a); th = math.atan2(math.sin(r), math.cos(r) / _SX) + math.radians(d_room)
    return math.degrees(math.atan2(math.sin(th), _SX * math.cos(th)))


if SIM_X:                                               # exact engine rebuilt from the game code (sim/game6x.py)
    from sim.game6x import Game6X as Game6, ARENA_MAP as ARENA, STATIC_SOLID_MAP as STATIC_SOLID, PALMS_MAP as PALMS, \
        BRICKS0_MAP as BRICKS0, CRATES_MAP as CRATES, PALM_R as _PR
    PALM_TRUNK = _PR

K_SHELL = 6
K_CR = 4
D_SELF, D_ENE, D_MATE, D_SH, D_CR = 51, 22, 8, 8, 4
FLAG_MODE = os.environ.get("SIM6") == "x" and os.environ.get("MAP6", "1") in ("3", "4", "5")
POINTS_REWARD = os.environ.get("REWARD") == "points"     # killing maps: reward = tournament points (kills), no win bonus
POINTS_KILL_R = 0.5
FLAG_KILL_R, FLAG_DRAW_R, FLAG_GAMMA = 0.05, -0.3, 0.997
BUMP_PEN = float(os.environ.get("BUMP_PEN", "0"))          # per tank-step spent driving into an obstacle (held >12 steps, < 0.8 px/step)
EMPTY_PEN = float(os.environ.get("EMPTY_PEN", "0"))        # per tank-step at zero ammo (state 3 = unlimited ammo power excluded)
FLAG_NAV = os.environ.get("FLAG_NAV", "1") == "1"         # navigation inputs (off for checkpoints trained before them)
D_FLAG = 17 + (14 if FLAG_NAV else 0)                    # flag-map features (+ navigation: 2 geodesic targets x 3, 8 wall rays)
if FLAG_MODE: D_SELF += D_FLAG
D_PRIV = 6 * 12 + 13 + (1 if FLAG_MODE else 0)        # + flagbot in the opponent-kind one-hot
MAX_DELAY = 6
MIN_DELAY = 3            # decision->effect delay as seen by the live bridge: emulator median 5 ticks (p10 3, p90 7)
DELAY_HI = MAX_DELAY
if os.environ.get("SIM6") == "x":                       # exact-state bridge (modded game): press -> effect 1-3 steps
    MIN_DELAY, DELAY_HI = 1, 4
KILL_R, DRAW_R = 0.3, -0.2
CX, CY = 1671.0, 703.0          # point-reflection centre x 2 (x' = CX - x, y' = CY - y): maps side 1's layout onto side 0's
HIT_R = 24.0 + 5.0


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def seg_clear(x0, y0, x1, y1, R):
    """True if the segment (x0,y0)-(x1,y1) misses every rect in R (n,4) array [x0,y0,x1,y1]."""
    if len(R) == 0: return True
    dx, dy = x1 - x0, y1 - y0
    with np.errstate(divide="ignore", invalid="ignore"):
        if abs(dx) < 1e-9:
            tx0 = np.where((x0 >= R[:, 0]) & (x0 <= R[:, 2]), -np.inf, np.inf); tx1 = np.where((x0 >= R[:, 0]) & (x0 <= R[:, 2]), np.inf, -np.inf)
        else:
            a, b = (R[:, 0] - x0) / dx, (R[:, 2] - x0) / dx; tx0, tx1 = np.minimum(a, b), np.maximum(a, b)
        if abs(dy) < 1e-9:
            ty0 = np.where((y0 >= R[:, 1]) & (y0 <= R[:, 3]), -np.inf, np.inf); ty1 = np.where((y0 >= R[:, 1]) & (y0 <= R[:, 3]), np.inf, -np.inf)
        else:
            a, b = (R[:, 1] - y0) / dy, (R[:, 3] - y0) / dy; ty0, ty1 = np.minimum(a, b), np.maximum(a, b)
    t0 = np.maximum(np.maximum(tx0, ty0), 0.0); t1 = np.minimum(np.minimum(tx1, ty1), 1.0)
    return not bool(np.any(t0 <= t1))


# ----------------------------------------------------------------------------------------------- opponents
class IdleOpp:
    """Never presses: the tanks just spin at spawn (P0 targets)."""
    def __init__(self, g, side, rng, level=0.0): pass
    def act(self): return [False, False, False]


class RandomOpp:
    """Random human-ish presses (no aim): taps and short drives."""
    def __init__(self, g, side, rng, level=0.0):
        self.rng, self.hold = rng, [0, 0, 0]; self.rate = 0.4 + 1.2 * level
    def act(self):
        out = []
        for j in range(3):
            if self.hold[j] > 0: self.hold[j] -= 1
            elif self.rng.random() < self.rate * TICK: self.hold[j] = int(self.rng.integers(2, 25))
            out.append(self.hold[j] > 0)
        return out


def make_opponent(kind, g, side, rng, level=0.0, policy=None):
    if kind == "idle": return IdleOpp(g, side, rng)
    if kind == "random": return RandomOpp(g, side, rng, level)
    if kind == "human":
        from sim.opp6 import HumanTeam6
        return HumanTeam6(g, side, rng, level)
    if kind == "ace":
        from sim.ace6 import AceTeam6
        return AceTeam6(g, side, rng, level=level)
    if kind == "policy":
        return policy(g, side)            # callable building a frozen-policy opponent (see train/ppo_team.py)
    if kind == "sniper":                  # human-style stationary sharpshooter team (sim/sniper.py), exact engine only
        from sim.sniper import Sniper
        return Sniper(g, side, rng, level=level)
    if kind == "flagbot":                 # scripted flag-map planner team (sim/flagbot.py), exact engine only
        from sim.flagbot import FlagBot
        return FlagBot(g, side, rng, level=level, lat=0)
    raise ValueError(kind)


OPP_KINDS = ("idle", "random", "human", "ace", "policy") + (("flagbot",) if FLAG_MODE else ())


# ----------------------------------------------------------------------------------------------- observation builder

FLAG_APPROACH = float(os.environ.get("FLAG_APPROACH", "0.15"))   # potential for the team's closest tank nearing the enemy flag


def _flag_phi(g, s):
    """Potential (Ng et al. 1999), geodesic (sim/nav.py): carrier progress home (0.2 + up to 0.5) and, while the enemy
    flag is still at home, up to FLAG_APPROACH for the team's closest alive tank's path distance to it."""
    from sim.flagbot import get_nav
    import sim.game6x as gx
    nav = get_nav(None)
    def prog(team):
        o = g.flag_owner[1 - team]
        if o is None:
            if not FLAG_APPROACH: return 0.0
            f = nav.field(*gx.FLAG_R[1 - team])
            ds = [nav.dist(f, k.rx, k.ry) for k in g.tanks[3 * team:3 * team + 3] if k.alive]
            return FLAG_APPROACH * max(0.0, 1.0 - min(ds) / 1100.0) if ds else 0.0
        k = g.tanks[o]; f = nav.field(*gx.FLAG_R[team])
        return 0.2 + 0.5 * max(0.0, 1.0 - nav.dist(f, k.rx, k.ry) / 1100.0)
    return prog(s) - prog(1 - s)


class ObsBuilder:
    """Builds the observation of `side` from a Game6 state. Holds per-episode noise / last-seen memory."""

    def __init__(self, side, rng, noise=True, drop_p=0.05):
        self.side, self.rng, self.noise, self.drop_p = side, rng, noise, drop_p
        self.last_seen = {}                 # enemy idx -> (x, y, a, vx, vy)
        self.prev_pos = {}
        self.held_ticks = [0, 0, 0]; self.since_press = [99, 99, 99]

    def _flag_feats(self, g, i, x, y):
        """Flag-map features for own tank i at (predicted) map position x, y; canonical (own side = red side)."""
        import sim.game6x as gx
        side = self.side; own_flag, en_flag = g.flags[side], g.flags[1 - side]; home, en_home = g.homes[side], g.homes[1 - side]
        def rel(p):
            cx, cy, _ = self.canon(p[0], p[1], 0.0); mx, my, _ = self.canon(x, y, 0.0); return [(cx - mx) / 500.0, (cy - my) / 400.0]
        carrier_en = g.flag_owner[1 - side]; carrier_own = g.flag_owner[side]
        ph = ((g.n - gx.TURRET_FIRST) % gx.TURRET_PERIOD) / gx.TURRET_PERIOD if gx.TURRETS_R else 0.0
        mp = [float(gx.MAP == m) for m in ("3", "4", "5")]
        if not FLAG_NAV:
            return ([float(carrier_en == i)] + rel(en_flag) + [float(carrier_en is not None)] + rel(own_flag) + [float(carrier_own is not None)]
                    + rel(home) + [math.hypot(home[0] - x, home[1] - y) / 800.0] + rel(en_home)
                    + [math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)] + mp)
        # navigation (sim/nav.py, static map): shortest-path direction + distance to the objective and to our home, wall rays
        from sim.flagbot import get_nav
        nav = get_nav(None); rx = gx.to_room_x(x); ry = y; a_map = g.tanks[i].a
        goal = gx.FLAG_R[side] if carrier_en == i else (gx.FLAG_R[1 - side] if g.flag_owner[1 - side] is None else gx.FLAG_R[side])
        navf = []
        bucket = nav.turret_bucket(g.n) if gx.TURRETS_R else None     # map 4: danger-aware paths (volley timing)
        for tx, ty in (goal, gx.FLAG_R[side]):
            f = nav.field_turret(tx, ty, side, bucket) if bucket is not None else nav.field(tx, ty)
            ux, uy = nav.direction(f, rx, ry); mx, my = ux * gx.SX, uy; n_ = math.hypot(mx, my) or 1.0
            mx, my = mx / n_, my / n_
            if side == 1: mx, my = -mx, -my                          # canonical frame (point mirror)
            navf += [mx, my, min(nav.dist(f, rx, ry), 1500.0) / 1000.0]
        rays = []
        hr = math.radians(a_map)
        for kk in range(8):                                           # rays relative to the barrel (rotation invariant)
            ang = hr + kk * math.pi / 4; ux, uy = math.cos(ang) / gx.SX, math.sin(ang); n_ = math.hypot(ux, uy)
            rays.append(nav.ray(rx, ry, ux / n_, uy / n_, maxd=240.0) / 240.0)
        return ([float(carrier_en == i)] + rel(en_flag) + [float(carrier_en is not None)] + rel(own_flag) + [float(carrier_own is not None)]
                + rel(home) + [math.hypot(home[0] - x, home[1] - y) / 800.0] + rel(en_home)
                + [math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)] + mp + navf + rays)

    def canon(self, x, y, a):
        if self.side == 0: return x, y, a
        return CX - x, CY - y, (a + 360.0) % 360.0 - 180.0

    def _rects(self, g):
        R = list(STATIC_SOLID) + [(b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2) for b in g.bricks]
        if g.p.palm_mode == "destroy": R += [(q[0] - PALM_TRUNK, q[1] - PALM_TRUNK, q[0] + PALM_TRUNK, q[1] + PALM_TRUNK) for q in g.palms]
        return np.array(R, np.float64)

    def _free_ahead(self, x, y, h, R):
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h)); ax0, ay0, ax1, ay1 = ARENA
        d = np.arange(20.0, 301.0, 20.0); px, py = x + c * d, y + s * d
        bad = (px < ax0 + 24) | (px > ax1 - 24) | (py < ay0 + 24) | (py > ay1 - 24)
        if len(R):
            inside = (px[:, None] > R[None, :, 0] - 22) & (px[:, None] < R[None, :, 2] + 22) & (py[:, None] > R[None, :, 1] - 22) & (py[:, None] < R[None, :, 3] + 22)
            bad |= inside.any(1)
        i = np.argmax(bad) if bad.any() else len(d)
        return (d[i - 1] if i > 0 else 0.0) / 300.0

    def build(self, g: Game6, pending, delay, held_now):
        """pending: list (len = delay) of past 3-bit actions not yet applied (oldest first); held_now: what the game currently applies."""
        p, side, rng = g.p, self.side, self.rng
        own = [3 * side + j for j in range(3)]; enem = [3 * (1 - side) + j for j in range(3)]
        R = self._rects(g)
        nz = (lambda s: rng.normal(0, s)) if self.noise else (lambda s: 0.0)
        step_deg = p.rot_speed * TICK
        # --- observed enemy states (noise, palm occlusion, random drop, last-seen memory)
        ene_obs = {}
        for e in enem:
            k = g.tanks[e]
            if not k.alive: ene_obs[e] = None; self.last_seen.pop(e, None); continue
            hidden = any((k.x - q[0]) ** 2 + (k.y - q[1]) ** 2 < 26 ** 2 for q in g.palms) or (self.noise and rng.random() < self.drop_p)
            px, py = self.prev_pos.get(e, (k.x, k.y)); vx, vy = (k.x - px) / TICK + nz(30.0), (k.y - py) / TICK + nz(30.0); self.prev_pos[e] = (k.x, k.y)   # real velocities are filtered vision estimates
            if hidden:
                ls = self.last_seen.get(e); ene_obs[e] = (ls, False) if ls else None
            else:
                st = (k.x + nz(2.0), k.y + nz(2.0), k.a + nz(2.0), vx, vy, (-k.rot_dir if (SIM_X and k.pressed) else k.rot_dir), k.ammo, k.pressed, (k.shield_t > 0, k.unl_t > 0, k.speed_t > 0))
                self.last_seen[e] = st; ene_obs[e] = (st, True)
        # enemy shells (true positions + small noise)
        shells = [(s[0] + nz(1.5), s[1] + nz(1.5), s[2], s[3]) for s in g.shells if g.tanks[s[4]].team != side]
        n_own = sum(g.tanks[i].alive for i in own); n_en = sum(g.tanks[i].alive for i in enem)
        t_left = max(0.0, p.round_s - g.t) / 90.0; sdiff = (g.score[side] - g.score[1 - side]) / 3.0
        brick_bits = [1.0 if any(abs(b[0] - b0[0]) < 1 and abs(b[1] - b0[1]) < 1 for b in g.bricks) else 0.0 for b0 in BRICKS0]
        palm_bits = [1.0 if q in g.palms else 0.0 for q in PALMS]
        brick_bits = (brick_bits + [0.0] * 12)[:12]; palm_bits = (palm_bits + [0.0] * 6)[:6]   # fixed slots (map 2: 6 crates, first 6 palms)
        if side == 1: brick_bits = brick_bits[::-1]; palm_bits = palm_bits[::-1]
        SELF = np.zeros((3, D_SELF), np.float32); ENE = np.zeros((3, 3, D_ENE), np.float32)
        MATE = np.zeros((3, 2, D_MATE), np.float32); SH = np.zeros((3, K_SHELL, D_SH), np.float32); ALIVE = np.zeros(3, np.float32)
        # latency prediction: own pose after the pending presses are applied
        pred = []
        for j, i in enumerate(own):
            k = g.tanks[i]
            x, y, a, rd = k.x + nz(2.0), k.y + nz(2.0), k.a + nz(2.0), k.rot_dir
            if SIM_X and k.pressed: rd = -rd                   # exact game flips on release: show "direction after release"
            prev = held_now[j]
            for act in pending:
                w = bool(act[j])
                if w and not prev: rd = -rd
                if w: x += math.cos(math.radians(a)) * p.v_max * TICK * 0.7; y += math.sin(math.radians(a)) * p.v_max * TICK * 0.7
                elif SIM_X: a = rot_map(a, rd * 7.0)              # 7 deg per step in ROOM space (non-uniform in the map frame)
                else: a = (a + rd * step_deg + 180) % 360 - 180
                prev = w
            pred.append((x, y, a, rd, prev))
        for j, i in enumerate(own):
            k = g.tanks[i]
            if k.alive:
                self.held_ticks[j] = self.held_ticks[j] + 1 if held_now[j] else 0
                self.since_press[j] = 0 if (held_now[j] and self.held_ticks[j] == 1) else self.since_press[j] + 1
            if not k.alive: continue
            ALIVE[j] = 1.0
            x, y, a, rd, held_pred = pred[j]
            cx, cy, ca = self.canon(x, y, a)
            sf = [1.0, j == 0, j == 1, j == 2, (cx - 835.5) / 500.0, (cy - 351.5) / 320.0, math.sin(math.radians(ca)), math.cos(math.radians(ca)),
                  float(rd), float(held_now[j]), min(self.held_ticks[j] / 30.0, 2.0), min(self.since_press[j] / 30.0, 3.0), k.ammo / 5.0,
                  k.reload_t / p.reload_s, self._free_ahead(x, y, a, R), float(side), t_left, sdiff, n_own / 3.0, n_en / 3.0, delay / MAX_DELAY]
            q = [float(act[j]) for act in pending] + [0.0] * (MAX_DELAY - len(pending))
            SELF[j] = sf + q + brick_bits + palm_bits + [min(k.shield_t / 6.0, 1.0), min(k.unl_t / 10.0, 1.0), min(k.speed_t / 5.0, 1.0), 0.0,
                                                         g.score[side] / 3.0, g.score[1 - side] / 3.0] + (self._flag_feats(g, i, x, y) if FLAG_MODE else [])
            tip_x, tip_y = x + math.cos(math.radians(a)) * p.shell_spawn, y + math.sin(math.radians(a)) * p.shell_spawn
            ux, uy = math.cos(math.radians(a)), math.sin(math.radians(a))
            # enemies
            for m, e in enumerate(enem):
                ob = ene_obs[e]
                if ob is None: continue
                (ex, ey, ea, evx, evy, erd, eammo, eheld, epw), vis = ob
                dx, dy = ex - x, ey - y; dist = math.hypot(dx, dy) + 1e-6
                b = math.degrees(math.atan2(dy, dx)); rb = math.radians(angdiff(b, a))
                tf = dist / p.shell_speed
                for _ in range(2):
                    lx, ly = ex + evx * tf, ey + evy * tf; tf = math.hypot(lx - tip_x, ly - tip_y) / p.shell_speed
                lb = math.degrees(math.atan2(ly - y, lx - x)); rl = math.radians(angdiff(lb, a))
                d = angdiff(lb, a) * rd
                if d < -step_deg / 2: d += 360.0
                t_cur = max(d, 0.0) / step_deg; t_flip = ((360.0 - max(d, 0.0)) % 360.0) / step_deg + 1.0
                los = seg_clear(x, y, ex, ey, R)
                # would a shell fired now (from the predicted pose) hit, assuming constant enemy velocity
                wx, wy = evx - ux * p.shell_speed, evy - uy * p.shell_speed; r0x, r0y = ex - tip_x, ey - tip_y
                ww = wx * wx + wy * wy; ts = max(0.0, -(r0x * wx + r0y * wy) / ww) if ww > 1e-9 else 0.0
                miss = math.hypot(r0x + wx * ts, r0y + wy * ts)
                hit = 1.0 if (miss < HIT_R and ts < 1.6 and seg_clear(tip_x, tip_y, tip_x + ux * p.shell_speed * ts, tip_y + uy * p.shell_speed * ts, R)) else 0.0
                vf = (evx * ux + evy * uy) / 150.0; vs = (-evx * uy + evy * ux) / 150.0
                tb = math.degrees(math.atan2(-dy, -dx)); thr = math.radians(angdiff(tb, ea))
                de = angdiff(tb, ea) * erd
                if de < 0: de += 360.0
                ENE[j, m] = [1.0 if vis else 0.5, dist / 1000.0, math.sin(rb), math.cos(rb), vf, vs, math.sin(rl), math.cos(rl),
                             min(t_cur / 60.0, 1.0), min(t_flip / 60.0, 1.0), float(los), hit, eammo / 5.0, math.sin(thr), math.cos(thr),
                             min(de / step_deg / 60.0, 1.0), float(eheld), float(vis), float(epw[0]), float(epw[1]), float(epw[2]), 0.0]
            # teammates
            mi = 0
            for jj, i2 in enumerate(own):
                if jj == j: continue
                o = g.tanks[i2]
                if o.alive:
                    dx, dy = o.x - x, o.y - y; dist = math.hypot(dx, dy) + 1e-6; rb = math.radians(angdiff(math.degrees(math.atan2(dy, dx)), a))
                    rh = math.radians(angdiff(o.a, a))
                    MATE[j, mi] = [1.0, dist / 1000.0, math.sin(rb), math.cos(rb), math.sin(rh), math.cos(rh), o.ammo / 5.0, float(held_now[jj])]
                mi += 1
            # enemy shells: nearest K
            if shells:
                rows = []
                for sx, sy, svx, svy in shells:
                    rx, ry = x - sx, y - sy; v2 = svx * svx + svy * svy; tca = (rx * svx + ry * svy) / v2
                    missd = abs(rx * svy - ry * svx) / math.sqrt(v2); dist = math.hypot(rx, ry)
                    rb = math.radians(angdiff(math.degrees(math.atan2(-ry, -rx)), a)); rv = math.radians(angdiff(math.degrees(math.atan2(svy, svx)), a))
                    rows.append((dist, [1.0, dist / 1000.0, math.sin(rb), math.cos(rb), max(min(tca, 2.0), -1.0), min(missd / 100.0, 3.0), math.sin(rv), math.cos(rv)]))
                rows.sort(key=lambda r: r[0])
                for n, (_, row) in enumerate(rows[:K_SHELL]): SH[j, n] = row
        CR = np.zeros((3, K_CR, D_CR), np.float32)
        for j, i in enumerate(own):
            if not ALIVE[j]: continue
            x, y, a = pred[j][0], pred[j][1], pred[j][2]
            cs = sorted(g.crates, key=lambda c: (c[0] - x) ** 2 + (c[1] - y) ** 2)[:K_CR]
            for n, (cx_, cy_) in enumerate(cs):
                dx, dy = cx_ - x, cy_ - y; rb = math.radians(angdiff(math.degrees(math.atan2(dy, dx)), a))
                CR[j, n] = [1.0, math.hypot(dx, dy) / 1000.0, math.sin(rb), math.cos(rb)]
        return dict(self=SELF, ene=ENE, mate=MATE, shell=SH, crate=CR, alive=ALIVE)


# ----------------------------------------------------------------------------------------------- environment
class TeamEnv:
    def __init__(self, seed=0, randomize=True, shot_cost=0.01, jitter=None):
        self.rng = np.random.default_rng(seed); self.randomize = randomize; self.shot_cost = shot_cost
        self.jitter = randomize if jitter is None else jitter     # real input-timing jitter (sub-tick phase + 0/1 extra tick)
        self.g = Game6(); self.opp_spec = ("idle", 0.0); self.snaps = deque(maxlen=400); self.start_kind = 0

    def _sample_params(self):
        p = P()
        if self.jitter: p.fire_jitter = float(self.rng.uniform(5.0, 8.0))
        if self.randomize:
            r = self.rng
            p.rot_speed *= r.uniform(0.97, 1.03); p.v_max *= r.uniform(0.95, 1.05); p.shell_speed *= r.uniform(0.95, 1.05)
            p.reload_s *= r.uniform(0.97, 1.03)
            if r.random() < 0.1: p.start_spin = tuple(int(x) for x in r.choice([-1, 1], 6))
            p.palm_mode = "destroy" if r.random() < 0.8 else "pass"
            p.shield_s = r.uniform(5.0, 6.5); p.shield_hits = 99 if r.random() < 0.7 else 1; p.shield_slow = r.uniform(0.5, 1.0)
            p.ammo_s = r.uniform(9.0, 11.0); p.speed_s = r.uniform(4.0, 6.0); p.speed_mul = r.uniform(1.3, 1.9)
            p.lock_s = r.uniform(3.5, 4.5); p.pen_crate_p = r.uniform(0.3, 1.0)
        if os.environ.get("SIM6") == "x":                  # exact engine: tell the obs features the real shell kinematics
            p.shell_spawn = 0.0; p.shell_speed = 655.0 * (float(self.rng.uniform(0.97, 1.03)) if self.randomize else 1.0)
            p.palm_mode = "destroy"; p.lock_s = 4.0; p.tank_r = 24.0
        return p

    def reset(self, opp_kind="idle", opp_level=0.0, side=None, policy=None, delay=None):
        self.side = int(self.rng.integers(0, 2)) if side is None else side
        self.g = Game6(self._sample_params(), seed=int(self.rng.integers(1 << 30)))
        self.opp_kind, self.opp_level = opp_kind, opp_level
        self.opp = make_opponent(opp_kind, self.g, 1 - self.side, self.rng, opp_level, policy)
        self.delay = int(self.rng.integers(MIN_DELAY, DELAY_HI + 1)) if delay is None else delay
        self.queue = deque([(False, False, False)] * self.delay); self.applied = (False, False, False)
        self.start_kind = 0                                  # 0 normal, 1 snapshot of a real mid-game moment, 2 synthetic mid/endgame
        if SIM_X and self.randomize and START_MIX[0] < 1.0:
            u = float(self.rng.random())
            if u < START_MIX[1] and len(self.snaps) >= 20:
                self.g.load_state(self.snaps[int(self.rng.integers(len(self.snaps)))]); self.start_kind = 1
            elif u < START_MIX[1] + START_MIX[2]:
                self.g.randomize_state(self.g.rng); self.start_kind = 2
        self.ob = ObsBuilder(self.side, self.rng, noise=self.randomize)
        self.ep_ret = 0.0; self.ep_shots = 0; self.ep_kills = 0; self.ep_deaths = 0; self.ep_aim = 0; self.ep_caps = 0; self.ep_bump = 0; self._bump = {}
        self.phi_prev = _flag_phi(self.g, self.side) if FLAG_MODE else 0.0
        return self._obs()

    def _obs(self):
        o = self.ob.build(self.g, list(self.queue), self.delay, self.applied)
        o["priv"] = self._priv(); return o

    def _priv(self):
        g, s = self.g, self.side; v = []
        order = [3 * s + j for j in range(3)] + [3 * (1 - s) + j for j in range(3)]
        for i in order:
            k = g.tanks[i]; cx, cy, ca = self.ob.canon(k.x, k.y, k.a)
            v += [float(k.alive), (cx - 835.5) / 500.0, (cy - 351.5) / 320.0, math.sin(math.radians(ca)), math.cos(math.radians(ca)), float(k.rot_dir), k.ammo / 5.0, float(k.pressed),
                  min(k.shield_t / 6.0, 1.0), min(k.unl_t / 10.0, 1.0), min(k.speed_t / 5.0, 1.0), k.lock_t / 4.5]
        kind = [float(self.opp_kind == kk) for kk in OPP_KINDS]
        v += kind + [self.opp_level, float(g.p.palm_mode == "destroy"), self.delay / MAX_DELAY, max(0.0, g.p.round_s - g.t) / 90.0,
                     (g.score[s] - g.score[1 - s]) / 3.0, len(g.shells) / 10.0, float(s), len(g.crates) / 4.0]
        return np.array(v, np.float32)

    def step(self, action):
        g, s = self.g, self.side
        if AIM_ASSIST:                                       # inescapable-shot assist (sim/aimassist.py): force a press on certain hits
            from sim.aimassist import certain_hits
            sure = certain_hits(g, s, lat=self.delay)
            if any(sure): action = [bool(a) or b for a, b in zip(action, sure)]; self.ep_aim += sum(sure)
        self.queue.append(tuple(bool(a) for a in action)); applied = self.queue.popleft()
        if self.jitter:                                     # a changed button state lands 1 tick late with prob 0.5
            applied = tuple(prev if (cur != prev and self.rng.random() < 0.5) else cur for cur, prev in zip(applied, self.applied))
            if applied != self.queue[0] if self.queue else False: pass
        self.applied = applied
        opp = self.opp.act()
        acts = [False] * 6
        for j in range(3): acts[3 * s + j] = applied[j]; acts[3 * (1 - s) + j] = bool(opp[j])
        g.step(acts)
        r = 0.0; kr = FLAG_KILL_R if FLAG_MODE else (POINTS_KILL_R if POINTS_REWARD else KILL_R)
        for ev in g.events:
            if ev[0] == "shot" and g.tanks[ev[1]].team == s: r -= self.shot_cost; self.ep_shots += 1
            elif ev[0] == "kill":
                if g.tanks[ev[1]].team == s: r += kr; self.ep_kills += 1
                else: r -= kr; self.ep_deaths += 1
            elif ev[0] == "capture": self.ep_caps = getattr(self, "ep_caps", 0) + (1 if g.tanks[ev[1]].team == s else 0)
        if EMPTY_PEN:                                          # ammo discipline: a live tank with no shell left is defenceless
            for j in range(3):
                k = g.tanks[3 * s + j]
                if k.alive and k.ammo <= 0 and k.state != 3: r -= EMPTY_PEN
        if BUMP_PEN and SIM_X:                                 # wall pushing: driving but not moving
            if not hasattr(self, "_bump"): self._bump = {}
            for j in range(3):
                k = g.tanks[3 * s + j]; st_ = self._bump.get(j, (0, k.rx, k.ry))
                if k.alive and k.pressed:
                    hc = st_[0] + 1
                    if hc > 12 and math.hypot(k.rx - st_[1], k.ry - st_[2]) < 0.8: r -= BUMP_PEN; self.ep_bump = getattr(self, "ep_bump", 0) + 1
                    self._bump[j] = (hc, k.rx, k.ry)
                else: self._bump[j] = (0, k.rx, k.ry)
        if FLAG_MODE:                                          # potential-based shaping (Ng et al. 1999): carriers' progress home
            phi = 0.0 if g.over else _flag_phi(g, s)
            r += FLAG_GAMMA * phi - self.phi_prev; self.phi_prev = phi
        if SIM_X and self.randomize and not g.over and g.n > 150 and self.rng.random() < 1 / 45:
            self.snaps.append(g.save_state())                  # real mid-game moments to restart later episodes from
        done = g.over; info = {}
        if done:
            if FLAG_MODE: r += 1.0 if g.winner == s else (-1.0 if g.winner is not None else FLAG_DRAW_R)
            elif POINTS_REWARD: pass                           # points = kills: no win bonus (tournament scoring)
            else: r += 1.0 if g.winner == s else (-1.0 if g.winner is not None else DRAW_R)
            info = dict(result=1 if g.winner == s else (-1 if g.winner is not None else 0), kills=self.ep_kills, deaths=self.ep_deaths,
                        shots=self.ep_shots, length=g.t, opp=self.opp_kind, level=self.opp_level, side=s, start=self.start_kind, aim=getattr(self, 'ep_aim', 0), caps=getattr(self, 'ep_caps', 0), map=os.environ.get('MAP6', '1'), bump=getattr(self, 'ep_bump', 0))
        self.ep_ret += r
        return self._obs(), r, done, info


if __name__ == "__main__":
    import time
    env = TeamEnv(seed=0); rng = np.random.default_rng(1)
    for kind, lv in (("idle", 0), ("human", 0.5), ("ace", 0.5)):
        o = env.reset(kind, lv); n = 0; t0 = time.time(); res = []
        while time.time() - t0 < 5:
            o, r, d, info = env.step(rng.random(3) < 0.1); n += 1
            if d: res.append(info["result"]); o = env.reset(kind, lv)
        print(f"{kind:6s}: {n / (time.time() - t0):6.0f} env steps/s, episodes {len(res)}, random-agent results {np.mean(res) if res else 'n/a'}")
    print({k: v.shape for k, v in o.items()})
