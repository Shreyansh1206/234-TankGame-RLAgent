"""Human-like opponent for the 6P game: ONE human driving 3 tanks (limited attention), built on the calibrated HumanBot layers
(timing, idle lapses, spam bursts, purposeful<->mashing, aim noise/lead/reaction/dodge) from sim/bots.py.
Attention model: the human focuses on one tank at a time (dwell U(0.6,2.5) s, shorter for higher skill, jumps to the tank under threat
or with a shot lined up); non-focused tanks get no purposeful input (they just keep spinning) except stray taps.
usage: team = HumanTeam6(side=1, rng, level=0.5); actions = team.act(game)  # -> 3 bools for that side's tanks
"""
import math
import numpy as np
from collections import deque

from sim.bots import HumanBot, angdiff
from sim.game6 import TICK, WALLS, CRATES, STATIC_SOLID, Game6


class _Pos:
    def __init__(self, x, y): self.x, self.y = x, y


class _V:      # view of a Game6 tank with the attributes HumanBot expects
    def __init__(self, k): self.k = k
    alive = property(lambda s: s.k.alive)
    heading = property(lambda s: s.k.a)
    rot_dir = property(lambda s: s.k.rot_dir)
    body = property(lambda s: type("B", (), {"position": _Pos(s.k.x, s.k.y)})())


class _Game:   # adapter: HumanBot reads game.tanks[c], game.t, game.p.*
    def __init__(self, g): self.g = g
    t = property(lambda s: s.g.t)
    p = property(lambda s: type("P", (), {"fire_lock_s": 0.0, "shell_speed": s.g.p.shell_speed, "v_max": s.g.p.v_max, "walls": False})())
    tanks = property(lambda s: {i: _V(k) for i, k in enumerate(s.g.tanks)})


class Hist6:
    def __init__(self, maxlen=20): self.q = deque(maxlen=maxlen); self.last = {}

    def push(self, g: Game6):
        tanks = {}
        for i, k in enumerate(g.tanks):
            ox, oy = self.last.get(i, (k.x, k.y)); tanks[i] = (k.x, k.y, k.a, (k.x - ox) / TICK, (k.y - oy) / TICK); self.last[i] = (k.x, k.y)
        self.q.append((g.t, tanks, [(s[4], s[0], s[1], s[2], s[3]) for s in g.shells]))

    def get(self, delay):
        return self.q[max(0, len(self.q) - 1 - delay)] if self.q else None


def _seg_hits_rect(x0, y0, x1, y1, r):
    # slab test of the segment against rect r=(rx0,ry0,rx1,ry1)
    t0, t1 = 0.0, 1.0; dx, dy = x1 - x0, y1 - y0
    for p, q, lo, hi in ((x0, dx, r[0], r[2]), (y0, dy, r[1], r[3])):
        if abs(q) < 1e-9:
            if p < lo or p > hi: return False
        else:
            a, b = (lo - p) / q, (hi - p) / q
            if a > b: a, b = b, a
            t0, t1 = max(t0, a), min(t1, b)
            if t0 > t1: return False
    return True


class Bot6(HumanBot):
    def __init__(self, idx, rng, skill, game):
        super().__init__(idx, rng, skill); self.G = game; self.team = 0 if idx < 3 else 1

    def _blockers(self):
        g = self.G.g; m = 5.0
        rs = [(r_[0] - m, r_[1] - m, r_[2] + m, r_[3] + m) for r_ in STATIC_SOLID]
        rs += [(b[0] - b[2] / 2 - m, b[1] - b[3] / 2 - m, b[0] + b[2] / 2 + m, b[1] + b[3] / 2 + m) for b in g.bricks]
        return rs

    def _line_of_fire(self, game, tk, target):
        a, b = self.G.g.tanks[self.c], self.G.g.tanks[target]
        return not any(_seg_hits_rect(a.x, a.y, b.x, b.y, r) for r in self._blockers())

    def _decide(self, game, hist, tk):
        # same logic as HumanBot._decide minus spiked walls; enemies = other team
        s = self.s; me = tk.body.position; g = self.G.g
        snap = hist.get(int(round(s["reaction"] / TICK)))
        if snap is None: return False
        _, tanks, shells = snap
        enemies = {c: v for c, v in tanks.items() if g.tanks[c].team != self.team and g.tanks[c].alive}
        if self.rng.random() < s["dodge"] * 0.25:
            for (owner, x, y, vx, vy) in shells:
                if g.tanks[owner].team == self.team: continue
                rx, ry = me.x - x, me.y - y; v2 = vx * vx + vy * vy; tca = (rx * vx + ry * vy) / v2
                if 0 < tca < 0.9 and abs(rx * vy - ry * vx) / math.sqrt(v2) < 38:
                    sdir = math.degrees(math.atan2(vy, vx))
                    if abs(math.cos(math.radians(angdiff(tk.heading, sdir)))) < 0.6 and self.cool == 0:
                        self._tap(hold_s=0.45); return True
        if not enemies: return False
        self.retarget -= 1
        if self.target not in enemies or self.retarget <= 0:
            self.target = min(enemies, key=lambda c: (enemies[c][0] - me.x) ** 2 + (enemies[c][1] - me.y) ** 2); self.retarget = int(s["sticky"] / TICK)
        tx, ty, th, tvx, tvy = enemies[self.target]; dist = math.hypot(tx - me.x, ty - me.y)
        lt = s["lead"] * (dist / game.p.shell_speed + s["reaction"]); bearing = math.degrees(math.atan2(ty + tvy * lt - me.y, tx + tvx * lt - me.x))
        if self._line_of_fire(game, tk, self.target) and dist < s["max_range"]:
            if self.cool == 0 and self.G.g.tanks[self.c].ammo > 0 and self._crossing(tk, bearing + self.aim_off):
                hold = s["charge_s"] if (dist > s["pref_range"] and self.rng.random() < s["charge_prob"]) else 0.0
                self._tap(hold_s=hold); return True
            return False
        return self._navigate(game, tk, (tx, ty))

    def _navigate(self, game, tk, goal, urgent=False):
        me = tk.body.position; rs = self._blockers()
        if self.nav_timer <= 0 or self.nav_heading is None:
            want = math.degrees(math.atan2(goal[1] - me.y, goal[0] - me.x)); best, bs = want, -1e9
            for off in (0, 20, -20, 40, -40, 60, -60, 90, -90):
                h = math.radians(want + off); ex, ey = me.x + math.cos(h) * 170, me.y + math.sin(h) * 170
                free = 140.0
                for f in np.linspace(0.0, 1.0, 8)[1:]:
                    px, py = me.x + (ex - me.x) * f, me.y + (ey - me.y) * f
                    if any(r[0] - 18 < px < r[2] + 18 and r[1] - 18 < py < r[3] + 18 for r in rs) or not (360 < px < 1311 and 20 < py < 700):
                        free = f * 140.0; break
                sc = free - abs(off) * 0.8
                if sc > bs: best, bs = want + off, sc
            self.nav_heading = best; self.nav_timer = int(1.0 / TICK)
        self.nav_timer -= 1
        if self.cool == 0 and self._crossing(tk, self.nav_heading):
            dist = math.hypot(goal[0] - me.x, goal[1] - me.y); self._tap(hold_s=min(1.2, max(0.3, dist / 145.0 * 0.5)) if not urgent else 1.2); self.nav_timer = 0; return True
        return False


class HumanTeam6:
    def __init__(self, g: Game6, side: int, rng: np.random.Generator, level=None):
        self.g, self.side, self.rng = g, side, rng
        skill = HumanBot.sample_skill(rng, level); self.level = skill["level"]
        self.G = _Game(g); self.hist = Hist6()
        self.ids = [3 * side + i for i in range(3)]
        self.bots = [Bot6(i, rng, dict(skill), self.G) for i in self.ids]
        self.focus = 0; self.dwell = 0
        self.mean_dwell = 2.4 - 1.6 * self.level
        self.stray = 0.05 + 0.1 * (1 - self.level)       # stray taps/s on unattended tanks

    def _threat(self, i):
        k = self.g.tanks[self.ids[i]]
        if not k.alive: return -1.0
        sc = 0.0
        for s in self.g.shells:
            if self.g.tanks[s[4]].team != self.side:
                rx, ry = k.x - s[0], k.y - s[1]; v2 = s[2] ** 2 + s[3] ** 2; tca = (rx * s[2] + ry * s[3]) / v2
                if 0 < tca < 0.9 and abs(rx * s[3] - ry * s[2]) / math.sqrt(v2) < 60: sc += 2.0
        return sc + 0.5 * k.ammo / 5

    def act(self):
        self.hist.push(self.g); alive = [i for i in range(3) if self.g.tanks[self.ids[i]].alive]
        out = [False] * 3
        if not alive: return out
        self.dwell -= 1
        if self.dwell <= 0 or self.focus not in alive:
            w = np.array([max(self._threat(i), 0.0) + 0.3 + self.rng.random() for i in alive])
            self.focus = alive[int(np.argmax(w))]; self.dwell = int(self.rng.exponential(self.mean_dwell) / TICK) + 6
        for i in range(3):
            b = self.bots[i]; k = self.g.tanks[self.ids[i]]
            if not k.alive: continue
            if i == self.focus: out[i] = bool(b.act(self.G, self.hist))
            else:
                # released tanks keep rotating; a held button is finished (hold_left counts down inside act only while focused) -> release
                b.pressed = False; b.hold_left = 0
                if b.cool > 0: b.cool -= 1
                if self.rng.random() < self.stray * TICK: out[i] = True
        return out


if __name__ == "__main__":
    import sys, time
    rng = np.random.default_rng(0); res = []
    levels = [float(x) for x in sys.argv[1:]] or [0.2, 0.5, 0.8]
    t0 = time.time()
    for L in levels:
        for ref in (None,):
            w = d = 0; kills = 0; presses = 0; pt = 0; N = 40
            for ep in range(N):
                g = Game6(seed=ep); A = HumanTeam6(g, 0, rng, L); B = HumanTeam6(g, 1, rng, 0.3)   # opponent: median footage human
                prev = [False] * 6
                while not g.over:
                    a = A.act() + B.act(); presses += sum(1 for i in range(3) if a[i] and not prev[i]); prev = a; g.step(a)
                w += g.winner == 0; d += g.winner is None; kills += g.score[0]; pt += g.t
            print(f"level {L}: vs level .3  win {w / N:.2f} draw {d / N:.2f}  kills/round {kills / N:.2f}  team presses/min {presses / pt * 60:.0f} (per tank {presses / pt * 20:.0f})", flush=True)
    print("secs", round(time.time() - t0))
