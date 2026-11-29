"""Inescapable-shot aim assist on the exact engine (sim/game6x.py, ROOM coordinates).

certain_hits(g, side, lat) -> [bool]*3: for each of our tanks, pressing NOW (landing `lat` steps later) fires a shell that
hits an enemy whatever that enemy does from now on. Enemy strategies enumerated exactly from the game rules:
  released tank: spins 7 deg/step in place; it may press at any step s -> then drives along its heading AT s with the
                 measured recoil/acceleration profile (press step = recoil only);
  held tank:     keeps driving (accelerating) or releases at any step s (speed zeroed instantly, then it may press again
                 later - covered by the 'press at s2' family from the stopped position, approximated by stopping for good).
A shot is certain iff for EVERY strategy some step n has |shell(n) - enemy(lat+n)| < TANK_R + SHELL_R - margin, before
the shell hits a wall / brick / crate / palm. Shielded enemies are ignored.
"""
import math

from sim import game6x as gx

R_HIT = gx.TANK_R + gx.SHELL_R
SHELL_F = 1.0 / (1.0 + gx.DT * gx.SHELL_DAMP)
TANK_F = 1.0 / (1.0 + gx.DT * gx.TANK_DAMP)
A_DRIVE = gx.F_DRIVE / gx.TANK_M / gx.M_PER_PX * gx.DT * gx.DT
A_RECOIL = gx.F_RECOIL / gx.TANK_M / gx.M_PER_PX * gx.DT * gx.DT
MAX_FLIGHT = 45


def _profile(n, start_v=0.0, recoil=True, speed=False):
    """Signed displacement along the heading after k steps of holding (k = 0..n), from speed start_v (px/step)."""
    a = A_DRIVE * (gx.F_SPEED / gx.F_DRIVE if speed else 1.0); v = start_v; d = 0.0; out = [0.0]
    for k in range(n):
        v = (v + (A_RECOIL if (recoil and k == 0) else a)) * TANK_F; d += v; out.append(d)
    return out


_PROF_REST = _profile(MAX_FLIGHT + 8)


def _blocked(x, y, g):
    if any(rc[0] - gx.SHELL_R < x < rc[2] + gx.SHELL_R and rc[1] - gx.SHELL_R < y < rc[3] + gx.SHELL_R for rc in g._solids()): return True
    if any(abs(x - b[0]) < gx.BRICK_W / 2 + gx.SHELL_R and abs(y - b[1]) < gx.BRICK_H / 2 + gx.SHELL_R for b in g._bricks): return True
    if any(abs(x - c[0]) < gx.CRATE_H + gx.SHELL_R and abs(y - c[1]) < gx.CRATE_H + gx.SHELL_R for c in g._crates): return True
    if any((q[0] - x) ** 2 + (q[1] - y) ** 2 < (gx.OVAL_R + gx.SHELL_R) ** 2 for q in gx.OVALS_R): return True
    if any((q[0] - x) ** 2 + (q[1] - y) ** 2 < (gx.TURRET_R + gx.SHELL_R) ** 2 for q in gx.TURRETS_R): return True
    return any((q[0] - x) ** 2 + (q[1] - y) ** 2 < (gx.PALM_R + gx.SHELL_R) ** 2 for q in g._palms)


def _shell_path(x, y, rho, g):
    r = math.radians(rho); vx, vy = -math.sin(r) * gx.SHELL_V, math.cos(r) * gx.SHELL_V; pts = []
    for n in range(1, MAX_FLIGHT + 1):
        vx *= SHELL_F; vy *= SHELL_F
        for h in (0.5, 1.0):                                       # same 2 sub-steps as the engine
            px, py = x + vx * h, y + vy * h
            if _blocked(px, py, g): return pts
        x, y = x + vx, y + vy; pts.append((x, y))
    return pts


def _enemy_strategies(e, horizon):
    """Yield position functions t -> (x, y) for t = 0..horizon (t = steps from now)."""
    x0, y0, rho0, rd = e.rx, e.ry, e.rho, e.rot_dir
    held = e.pressed; v0 = math.hypot(e.vx, e.vy)
    if held:
        r = math.radians(rho0); bx, by = -math.sin(r), math.cos(r)
        prof = _profile(horizon + 1, start_v=v0, recoil=False, speed=e.state == 2)
        yield [(x0 + bx * prof[t], y0 + by * prof[t]) for t in range(horizon + 1)]       # keep driving
        for s in range(0, horizon + 1, 2):                                               # stop at s (then spins in place)
            yield [(x0 + bx * prof[min(t, s)], y0 + by * prof[min(t, s)]) for t in range(horizon + 1)]
    else:
        rd_after = -rd if held else rd
        yield [(x0, y0)] * (horizon + 1)                                                 # keep spinning in place
        for s in range(0, horizon + 1, 2):                                               # press at s along the heading then
            r = math.radians(rho0 + rd_after * gx.ROT_STEP * s); bx, by = -math.sin(r), math.cos(r)
            prof = _PROF_REST if e.state != 2 else _profile(horizon + 1, speed=True)
            yield [(x0, y0) if t <= s else (x0 + bx * prof[t - s], y0 + by * prof[t - s]) for t in range(horizon + 1)]


def certain_hits(g, side, lat=1, margin=2.0):
    """g: Game6X. side: 0 red / 1 blue. lat: steps until a press made now lands. -> [bool] x3 for our tanks (slot order)."""
    out = []
    enemies = [k for k in g.tanks if k.team != side and k.alive and k.state != 1]
    for j in range(3):
        k = g.tanks[3 * side + j]
        if not k.alive or k.pressed or (k.ammo <= 0 and k.state != 3) or not enemies: out.append(False); continue
        rho_f = k.rho + k.rot_dir * gx.ROT_STEP * lat                                    # keeps spinning until the press lands
        path = _shell_path(k.rx, k.ry, rho_f, g)
        if not path: out.append(False); continue
        hit_any = False
        for e in enemies:
            # quick reject: closest approach of the path to the enemy's current position must be within reach
            if min((px - e.rx) ** 2 + (py - e.ry) ** 2 for px, py in path) > (R_HIT + 6 * len(path)) ** 2: continue
            ok = True
            for traj in _enemy_strategies(e, lat + len(path)):
                if not any((px - traj[lat + n][0]) ** 2 + (py - traj[lat + n][1]) ** 2 < (R_HIT - margin) ** 2
                           for n, (px, py) in enumerate(path, start=1)):
                    ok = False; break
            if ok: hit_any = True; break
        out.append(hit_any)
    return out
