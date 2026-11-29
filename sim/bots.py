"""Scripted opponents for the multiplayer mode, built to imitate human players.

No human recordings exist yet, so instead of copying people we model their limits:
  * perception delay: they see enemies/shells `reaction` seconds late (0.15-0.35 s)
  * timing noise: a tap lands N(0, aim_sigma_t) seconds off -> angular aim error (rotation is 210 deg/s)
  * finite tap rate and tap length (a human tap holds the button 2-4 ticks, so the tank lurches a bit)
  * imperfect lead on moving targets, limited range they bother shooting at
  * they dodge only sometimes, move to find a line of fire, and flee the closing spiked walls

Every bot samples its own skill vector per round (see `HumanBot.sample_skill`), so training sees a
population that ranges from sloppy beginners to sharp, aggressive players. `RandomBot` (the 1P
mission bot behaviour) and `SpamBot` (spins and taps constantly) add more variety.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .game import COLORS, SHELL_QUERY, BotPolicy, TanksGame
from .params import TICK


def angdiff(a: float, b: float) -> float:
    """a - b wrapped to (-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


class History:
    """Light per-tick record of tank poses and shells so bots can act on delayed information."""

    def __init__(self, maxlen: int = 20):
        self.buf: deque = deque(maxlen=maxlen)

    def push(self, game: TanksGame):
        tanks = {}
        for c, tk in game.tanks.items():
            if tk.alive:
                p, v = tk.body.position, tk.body.velocity
                tanks[c] = (p.x, p.y, tk.heading, v.x, v.y)
        shells = [(s.owner, s.pos[0], s.pos[1], s.vel[0], s.vel[1]) for s in game.shells]
        self.buf.append((game.t, tanks, shells))

    def get(self, delay_ticks: int):
        if not self.buf:
            return None
        k = min(delay_ticks, len(self.buf) - 1)
        return self.buf[-1 - k]


class HumanBot:
    """Human-like controller for one tank."""

    def __init__(self, color: str, rng: np.random.Generator, skill: dict | None = None):
        self.c = color
        self.rng = rng
        self.s = skill or self.sample_skill(rng)
        self.pressed = False
        self.hold_left = 0          # ticks the button stays down
        self.cool = 0               # ticks until the next tap is allowed
        self.aim_off = 0.0
        self.target = None
        self.retarget = 0
        self.nav_heading = None
        self.nav_timer = 0
        self.idle_left = 0
        self.burst_left = 0
        self.spam = False
        self.mode_left = 0
        self._new_aim_offset()

    @staticmethod
    def sample_skill(rng: np.random.Generator, level: float | None = None) -> dict:
        """level in [0,1] (1 = strong). None -> uniform random."""
        L = rng.uniform(0, 1) if level is None else level
        j = lambda lo, hi: lo + (hi - lo) * float(np.clip(L + rng.normal(0, 0.15), 0, 1))
        return dict(
            level=L,
            reaction=j(0.35, 0.15),          # s, perception delay
            aim_sigma_t=j(0.08, 0.015),      # s, tap timing noise
            lead=j(0.0, 0.9),                # fraction of target motion they lead
            max_range=j(450, 1300),          # px, won't bother shooting farther
            tap_ticks=int(rng.integers(2, 5)),
            min_interval=j(0.30, 0.12),      # s between taps
            charge_prob=float(rng.uniform(0, 0.6)),
            charge_s=float(rng.uniform(0.2, 0.8)),
            pref_range=float(rng.uniform(150, 450)),
            dodge=j(0.0, 0.9),               # probability of reacting to a threatening shell
            random_tap_rate=float(rng.uniform(0.08, 0.3)),  # stray taps per second
            sticky=float(rng.uniform(1.0, 4.0)),          # s before reconsidering target
            # --- human timing layer (calibrated to YouTube footage: see data/yt/presses.jsonl) ---
            tap_med=float(rng.uniform(0.09, 0.22)),       # s, median length of a plain tap (lognormal)
            tap_sig=float(rng.uniform(0.4, 0.8)),
            hold_scale=float(rng.uniform(0.5, 1.2)),    # deliberate holds (driving / dodging) are shorter than the scripted ones
            idle_rate=float(rng.uniform(0.3, 0.9)),      # attention lapses per second (no presses at all)
            idle_mean=float(rng.uniform(1.5, 3.5)),       # s, mean lapse length
            burst_p=float(rng.uniform(0.3, 0.95)),        # chance a shot turns into a spam burst
            burst_n=int(rng.integers(2, 7)),
            burst_gap=float(rng.uniform(0.07, 0.20)),     # s between burst taps
            # --- purposefulness: share of time the player plays with intent (aim/navigate) vs mashes the button ---
            purpose=float(np.clip(L * 0.8 + rng.normal(0, 0.1), 0.02, 0.95)),
            spam_rate=float(rng.uniform(0.5, 1.5)),       # taps per second while mashing
        )

    def _new_aim_offset(self):
        self.aim_off = float(self.rng.normal(0, self.s["aim_sigma_t"])) * 210.0

    # ------------------------------------------------------------------
    def act(self, game: TanksGame, hist: History) -> bool:
        tk = game.tanks[self.c]
        if not tk.alive:
            return False
        if self.cool > 0:
            self.cool -= 1
        if self.hold_left > 0:
            self.hold_left -= 1
            if self.hold_left == 0:
                self.pressed = False
            return self.pressed
        if game.t < game.p.fire_lock_s:    # intro: people wait for the countdown
            return False
        if "idle_rate" in self.s:
            if self.idle_left > 0:                       # attention lapse: only rotating, no presses
                self.idle_left -= 1
                return False
            if self.burst_left > 0 and self.cool == 0:   # spam burst: tap again without re-aiming
                self.burst_left -= 1
                self._tap(burst=True)
                return self.pressed
            if self.rng.random() < self.s["idle_rate"] * TICK:
                self.idle_left = int(self.rng.exponential(self.s["idle_mean"]) / TICK) + 1
                self.burst_left = 0
                return False
        if "purpose" in self.s:
            self.mode_left -= 1
            if self.mode_left <= 0:                      # two-state chain: purposeful <-> mashing, stationary share = purpose
                pu = self.s["purpose"]
                self.spam = bool(self.rng.random() > pu) if self.mode_left == 0 and False else (not self.spam if self.mode_left < 0 else bool(self.rng.random() > pu))
                mean = 4.0 if not self.spam else float(np.clip(4.0 * (1 - pu) / max(pu, 0.02), 0.5, 40.0))
                self.mode_left = int(self.rng.exponential(mean) / TICK) + 1
            if self.spam:
                if self.cool == 0 and self.rng.random() < self.s["spam_rate"] * TICK:
                    self._tap(hold_s=float(np.exp(self.rng.normal(np.log(0.7), 0.5))) if self.rng.random() < 0.35 else 0.0)
                return self.pressed
        # button is up: decide whether to press this tick
        if self._decide(game, hist, tk):
            return self.pressed
        if self.rng.random() < self.s["random_tap_rate"] * TICK and self.cool == 0:
            self._tap()
        return self.pressed

    def _tap(self, hold_s: float = 0.0, burst: bool = False):
        self.pressed = True
        if "tap_med" in self.s:
            if hold_s > 0:                               # deliberate hold (drive / dodge): humans vary a lot
                h = hold_s * self.s.get("hold_scale", 1.0) * float(np.exp(self.rng.normal(0, 0.5)))
            else:                                        # plain tap
                h = float(np.exp(np.log(self.s["tap_med"]) + self.s["tap_sig"] * self.rng.normal()))
            h = float(np.clip(h, 0.05, 1.6))
            self.hold_left = max(2, int(round(h / TICK)))
            gap = self.s["burst_gap"] if burst else self.s["min_interval"]
            self.cool = max(self.hold_left + 1, int(round(gap / TICK)))
            if not burst and hold_s == 0 and self.rng.random() < self.s["burst_p"]:
                self.burst_left = int(self.s["burst_n"]) - 1
        else:
            self.hold_left = max(self.s["tap_ticks"], int(round(hold_s / TICK)))
            self.cool = max(self.hold_left + 1, int(round(self.s["min_interval"] / TICK)))
        self._new_aim_offset()

    def _crossing(self, tk, want: float, tol: float = 0.0) -> bool:
        """True if the barrel will sweep over `want` during this tick."""
        half = 210.0 * TICK / 2      # a press fires at the current heading; best tick = nearest one
        d = angdiff(want, tk.heading) * tk.rot_dir
        return -half - tol <= d < half + tol

    def _decide(self, game: TanksGame, hist: History, tk) -> bool:
        s, p = self.s, game.p
        me = tk.body.position
        snap = hist.get(int(round(s["reaction"] / TICK)))
        if snap is None:
            return False
        _, tanks, shells = snap
        enemies = {c: v for c, v in tanks.items() if c != self.c and game.tanks[c].alive}

        # 1) flee the spiked walls
        if game.p.walls and game.t > p.wall_t0 - 4.0:
            wl = game.wall_x if game.wall_x is not None else p.x_min
            wr = p.wall_mirror - wl
            if me.x - wl < 110 or wr - me.x < 110:
                return self._navigate(game, tk, (836.0, me.y if 120 < me.y < 600 else 360.0), urgent=True)

        # 2) dodge a shell that will pass close by
        if self.rng.random() < s["dodge"] * 0.25:   # re-evaluated each tick -> reacts within a few ticks
            for (owner, x, y, vx, vy) in shells:
                if owner == self.c:
                    continue
                rx, ry = me.x - x, me.y - y
                v2 = vx * vx + vy * vy
                tca = (rx * vx + ry * vy) / v2
                if 0 < tca < 0.9:
                    dca = abs(rx * vy - ry * vx) / math.sqrt(v2)
                    if dca < 38:
                        sdir = math.degrees(math.atan2(vy, vx))
                        if abs(math.cos(math.radians(angdiff(tk.heading, sdir)))) < 0.6 and self.cool == 0:
                            self._tap(hold_s=0.45)
                            return True

        if not enemies:
            return False

        # 3) choose a target: nearest enemy, sticky for a while
        self.retarget -= 1
        if self.target not in enemies or self.retarget <= 0:
            self.target = min(enemies, key=lambda c: (enemies[c][0] - me.x) ** 2 + (enemies[c][1] - me.y) ** 2)
            self.retarget = int(s["sticky"] / TICK)
        tx, ty, th, tvx, tvy = enemies[self.target]
        dist = math.hypot(tx - me.x, ty - me.y)
        # lead: where the target will be when the shell arrives (+ the reaction gap they partly guess)
        lt = s["lead"] * (dist / p.shell_speed + s["reaction"])
        px, py = tx + tvx * lt, ty + tvy * lt
        bearing = math.degrees(math.atan2(py - me.y, px - me.x))

        los = self._line_of_fire(game, tk, self.target)
        if los and dist < s["max_range"]:
            if self.cool == 0 and self._crossing(tk, bearing + self.aim_off):
                hold = s["charge_s"] if (dist > s["pref_range"] and self.rng.random() < s["charge_prob"]) else 0.0
                self._tap(hold_s=hold)
                return True
            return False
        # 4) no line of fire: move toward the target
        return self._navigate(game, tk, (tx, ty))

    def _line_of_fire(self, game: TanksGame, tk, target: str) -> bool:
        me = tk.body.position
        tg = game.tanks[target].body.position
        hit = game.space.segment_query_first(tuple(me), tuple(tg), game.p.shell_radius, SHELL_QUERY)
        if hit is None:
            return True
        info = game.shape_info.get(hit.shape)
        if info == ("tank", self.c):   # started inside our own body; check from the barrel side
            d = (tg - me).normalized()
            hit = game.space.segment_query_first(tuple(me + d * 32), tuple(tg), game.p.shell_radius, SHELL_QUERY)
            info = game.shape_info.get(hit.shape) if hit else ("tank", target)
        return info == ("tank", target)

    def _navigate(self, game: TanksGame, tk, goal, urgent: bool = False) -> bool:
        """Pick a free heading roughly toward `goal`; tap-and-hold when the barrel crosses it."""
        me = tk.body.position
        if self.nav_timer <= 0 or self.nav_heading is None:
            want = math.degrees(math.atan2(goal[1] - me.y, goal[0] - me.x))
            best, best_score = want, -1e9
            for off in (0, 20, -20, 40, -40, 60, -60, 90, -90):
                h = want + off
                d = (math.cos(math.radians(h)), math.sin(math.radians(h)))
                free = 140.0
                hit = game.space.segment_query_first((me.x + d[0] * 30, me.y + d[1] * 30),
                                                     (me.x + d[0] * 170, me.y + d[1] * 170), 18, SHELL_QUERY)
                if hit is not None:
                    free = hit.alpha * 140.0
                score = free - abs(off) * 0.8
                if score > best_score:
                    best, best_score = h, score
            self.nav_heading = best
            self.nav_timer = int(1.0 / TICK)
        self.nav_timer -= 1
        if self.cool == 0 and self._crossing(tk, self.nav_heading, tol=0.0):
            dist = math.hypot(goal[0] - me.x, goal[1] - me.y)
            hold = min(1.2, max(0.3, dist / game.p.v_max * 0.5)) if not urgent else 1.2
            self._tap(hold_s=hold)
            self.nav_timer = 0
            return True
        return False


class RandomBot:
    """The 1P mission bot: press/hold, release/rotate with measured durations (does not aim)."""

    def __init__(self, color: str, rng: np.random.Generator):
        self.c, self.pol = color, BotPolicy(rng)

    def act(self, game, hist) -> bool:
        return self.pol.act(TICK)


class SpamBot:
    """Never aims: taps at a steady fast rate (with unlimited ammo this sprays shells in a fan)."""

    def __init__(self, color: str, rng: np.random.Generator):
        self.c = color
        self.period = int(rng.integers(3, 12))
        self.k = int(rng.integers(0, self.period))

    def act(self, game, hist) -> bool:
        self.k += 1
        return (self.k % self.period) < 2


def make_bot(kind: str, color: str, rng: np.random.Generator, level: float | None = None):
    if kind == "human":
        return HumanBot(color, rng, HumanBot.sample_skill(rng, level))
    if kind == "random":
        return RandomBot(color, rng)
    if kind == "spam":
        return SpamBot(color, rng)
    raise ValueError(kind)


def sample_bot_kind(rng: np.random.Generator) -> str:
    return str(rng.choice(["human", "random", "spam"], p=[0.8, 0.1, 0.1]))
