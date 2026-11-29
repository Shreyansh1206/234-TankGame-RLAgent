"""Scripted flag-map team (exact engine, ROOM coordinates) - planner + roles + certain-shot firing.

Uses exact state (sim/game6x internals or the live-state adapter) and the map (sim/nav.py):
  roles   carrier -> own home | hunters (<=2) -> enemy carrier | attacker -> enemy flag | defender -> near own flag | escort
  steer   released tank spins 7 deg/step: press (drive) when the barrel points along the shortest path; release when off
          by > 35 deg or stuck; tap to flip the spin when the target lies > 220 deg away the current way round
  fire    sim/aimassist.certain_hits (inescapable shots); shoot palms that block the path (they are destroyable)
level in [0, 1]: lower = slower reactions / sloppier steering (training diversity).
"""
import math

from sim import game6x as gx
from sim.nav import Nav

_NAV = {}


def get_nav(palms_key=None):
    key = (gx.MAP, palms_key)
    if key not in _NAV:
        if len(_NAV) > 8: _NAV.clear()
        _NAV[key] = Nav(palms=list(palms_key) if palms_key is not None else None)
    return _NAV[key]


def prewarm():
    """Pin all fields the bot and the observation can ask for on the current map (before forking workers)."""
    f0, f1 = gx.FLAG_R[0], gx.FLAG_R[1]
    dfd = [(a[0] + (b[0] - a[0]) * 0.12, a[1] + (b[1] - a[1]) * 0.12) for a, b in ((f0, f1), (f1, f0))]
    nav = get_nav(None); return nav.prewarm(extra=[f0, f1] + dfd)


def _shell_hits(g, side, traj, H=24):
    """Does any enemy shell (exact damping, walls stop it) hit a tank following traj[t] (t = 0..H)?"""
    from sim.aimassist import SHELL_F, _blocked
    for sh in g._shells:
        if g.tanks[sh[4]].team == side: continue
        x, y, vx, vy = sh[0], sh[1], sh[2], sh[3]; sr = gx.RAPID_R if sh[5] else gx.SHELL_R
        if (x - traj[0][0]) ** 2 + (y - traj[0][1]) ** 2 > 420 ** 2: continue
        for t in range(1, H + 1):
            vx *= SHELL_F; vy *= SHELL_F; x += vx; y += vy
            if _blocked(x, y, g): break
            tx, ty = traj[min(t, len(traj) - 1)]
            if (tx - x) ** 2 + (ty - y) ** 2 < (gx.TANK_R + sr + 3) ** 2: return True
    return False


def dodge(g, k, want, lat, H=24):
    """Return the press decision that avoids incoming shells: keep `want` unless it gets hit and the other doesn't."""
    if not g._shells or k.state == 1: return want
    from sim.aimassist import _enemy_strategies
    strat = list(_enemy_strategies(k, H + lat))
    cont = strat[0]                                                  # continue the current state (drive on / spin in place)
    if k.pressed: other = strat[1]                                   # release now (stop)
    else:
        step = max(0, min(lat, H)); other = next((s_ for i, s_ in enumerate(strat[1:]) if i * 2 >= step), strat[0])  # press now
    plan = cont if (want == k.pressed) else other; alt = other if plan is cont else cont
    if _shell_hits(g, k.team, plan, H) and not _shell_hits(g, k.team, alt, H): return not want
    return want


def _ang(dx, dy): return math.degrees(math.atan2(dy, dx))


class FlagBot:
    def __init__(self, g, side, rng, level=1.0, lat=1):
        self.g, self.side, self.rng, self.level, self.lat = g, side, rng, float(level), lat
        self.hist = {}; self.cool = {}; self.tap = {}; self.is_policy = False; self.dodge = False          # dodge(): tested, bot deaths 96 -> 93 only

    def _barrel(self, k):
        return k.rho + 90.0                                             # barrel direction angle (deg) in room space (y down)

    def _goal(self, k, roles, enemy_carrier):
        g = self.g; s = self.side; o = 1 - s
        if roles.get(k.slot) == "carrier": return gx.FLAG_R[s]
        if roles.get(k.slot) == "hunter" and enemy_carrier is not None:
            return (round(enemy_carrier.rx / 48) * 48, round(enemy_carrier.ry / 48) * 48)   # coarse -> cached fields
        if roles.get(k.slot) == "defender":
            hx, hy = gx.FLAG_R[s]; ex, ey = gx.FLAG_R[o]
            return (hx + (ex - hx) * 0.12, hy + (ey - hy) * 0.12)       # a little in front of our flag
        if roles.get(k.slot) == "escort":
            c = g.flag_owner.get(o)
            if c is not None: return (round(g.tanks[c].rx / 48) * 48, round(g.tanks[c].ry / 48) * 48)
        return gx.FLAG_R[o]                                             # attacker (default): the enemy flag

    def _roles(self, mine, nav):
        g = self.g; s = self.side; o = 1 - s; roles = {}
        alive = [k for k in mine if k.alive]
        carrier = g.flag_owner.get(o)                                   # our tank carrying THEIR flag
        if carrier is not None and g.tanks[carrier].team == s: roles[carrier] = "carrier"
        ec = g.flag_owner.get(s); enemy_carrier = g.tanks[ec] if ec is not None else None
        free = [k for k in alive if k.slot not in roles]
        if enemy_carrier is not None:                                   # chase the enemy carrier (up to 2 hunters)
            f = nav.field(round(enemy_carrier.rx / 48) * 48, round(enemy_carrier.ry / 48) * 48)
            for k in sorted(free, key=lambda k: nav.dist(f, k.rx, k.ry))[:2]: roles[k.slot] = "hunter"
            free = [k for k in free if k.slot not in roles]
        if free and carrier is None:
            fe = nav.field(*gx.FLAG_R[o]); att = min(free, key=lambda k: nav.dist(fe, k.rx, k.ry)); roles[att.slot] = "attacker"
            free = [k for k in free if k.slot != att.slot]
        if free:
            fo = nav.field(*gx.FLAG_R[s]); dfd = min(free, key=lambda k: nav.dist(fo, k.rx, k.ry)); roles[dfd.slot] = "defender"
            free = [k for k in free if k.slot != dfd.slot]
        for k in free: roles[k.slot] = "escort" if carrier is not None else "attacker"
        return roles, enemy_carrier

    def _turret_danger(self, k, ux):
        """Wait only if a turret shell will cross the tank's row while it steps into the column (exact volley timing)."""
        n = self.g.n
        for tx, ty, team in gx.TURRETS_R:
            if team == self.side: continue                               # our turret's shells don't hurt us
            dx = tx - k.rx
            if abs(dx) < 22 or abs(dx) > 75 or dx * ux <= 0: continue    # not approaching this column
            dyv = max(0.0, abs(k.ry - ty) - 38.0) / gx.RAPID_V          # steps for a shell to reach our row
            since = (n - gx.TURRET_FIRST) % gx.TURRET_PERIOD if n >= gx.TURRET_FIRST else None
            nxt = gx.TURRET_PERIOD - since if since is not None else gx.TURRET_FIRST - n
            hits = [nxt + dyv] + ([dyv - since] if since is not None else [])
            if any(0.0 <= h <= 14.0 for h in hits): return True
        return False

    def act(self):
        from sim.aimassist import certain_hits
        g = self.g; s = self.side
        nav = get_nav(None)                                             # static map (palms = costly cells; destroyed ones keep their cost)
        mine = [g.tanks[3 * s + j] for j in range(3)]
        roles, enemy_carrier = self._roles(mine, nav)
        sure = certain_hits(g, s, lat=self.lat)
        out = []
        for j, k in enumerate(mine):
            a = False
            if not k.alive: out.append(False); continue
            if sure[j] and not k.pressed:                               # inescapable shot
                out.append(True); self.tap[k.slot] = 1; continue
            if self.tap.get(k.slot, 0) > 0:                             # finishing a tap: release next step
                self.tap[k.slot] -= 1; out.append(False); continue
            gx_, gy_ = self._goal(k, roles, enemy_carrier)
            f = nav.field(gx_, gy_); dist = nav.dist(f, k.rx, k.ry)
            if dist < 18 and roles.get(k.slot) == "defender":
                out.append(False); continue                             # hold position, spin (aim assist fires)
            ux, uy = nav.direction(f, k.rx, k.ry) if dist > 6 else ((gx_ - k.rx), (gy_ - k.ry))
            want = _ang(ux, uy); have = self._barrel(k)
            err = (want - have + 180.0) % 360.0 - 180.0
            # stuck detection while driving
            h = self.hist.setdefault(k.slot, [])                         # positions while driving (reset on release)
            if k.pressed: h.append((k.rx, k.ry)); del h[:-12]
            else: h.clear()
            stuck = k.pressed and len(h) == 12 and math.hypot(h[-1][0] - h[-6][0], h[-1][1] - h[-6][1]) < 3.0
            if self.cool.get(k.slot, 0) > 0: self.cool[k.slot] -= 1; out.append(False); continue
            if gx.TURRETS_R and self._turret_danger(k, ux): out.append(False); continue      # wait for the volley to pass
            tol_hold = 35.0 + 20.0 * (1.0 - self.level); tol_go = 9.0 + 12.0 * (1.0 - self.level)
            if k.pressed:
                if stuck: self.cool[k.slot] = 6; a = False
                else: a = abs(err) < tol_hold
            else:
                rem = (err if k.rot_dir > 0 else -err) % 360.0          # rotation still needed the current way round
                if rem < tol_go or rem > 360.0 - tol_go: a = True
                elif 220.0 < rem < 360.0 - tol_go and self.rng.random() < 0.5 + 0.5 * self.level:
                    a = True; self.tap[k.slot] = 1                      # flip the spin direction (tap)
                # a palm right ahead on the path: shoot it
                if not a and gx.PALMS_R and abs(err) < 15 and k.ammo > 0:
                    ahead = nav.ray(k.rx, k.ry, math.cos(math.radians(have)), math.sin(math.radians(have)), maxd=110)
                    if ahead < 110 and any((k.rx + math.cos(math.radians(have)) * ahead - p[0]) ** 2 +
                                           (k.ry + math.sin(math.radians(have)) * ahead - p[1]) ** 2 < 45 ** 2 for p in g._palms):
                        a = True; self.tap[k.slot] = 1
            if self.level < 1.0 and self.rng.random() < 0.02 * (1.0 - self.level): a = not a
            if self.dodge and self.rng.random() < 0.5 + 0.5 * self.level: a = dodge(g, k, bool(a), self.lat)
            out.append(bool(a))
        return out
