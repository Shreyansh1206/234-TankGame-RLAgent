"""Gymnasium env for the multiplayer arena: the agent controls one tank against 1-3 opponents.

Opponents come from a pluggable sampler (scripted human-like bots, random/spam bots, or frozen
copies of the policy for self-play). Observations are egocentric and use only things the phone's
vision can also measure (tank poses/motion, shells, the spiked walls, static map via rays).

Action: Discrete(2) - 0 = button up, 1 = button down. A press reaches the game `delay` ticks later
(phone latency); the agent sees its pending actions in the observation.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Callable

import gymnasium as gym
import numpy as np

from .bots import History, make_bot, sample_bot_kind
from .game import COLORS, SHELL_QUERY, TanksGame
from .params import TICK, Params, mp_params

N_ENEMY, N_SHELL, N_RAY, N_HIST = 3, 8, 16, 4
F_SELF, F_ENEMY, F_SHELL = 16, 15, 9
OBS_DIM = F_SELF + N_HIST + N_ENEMY * F_ENEMY + N_SHELL * F_SHELL + N_RAY
RAY_LEN = 400.0
RAY_DIRS = np.linspace(0, 2 * np.pi, N_RAY, endpoint=False)


def build_obs(g: TanksGame, color: str, act_hist, est: dict) -> np.ndarray:
    """Egocentric observation for tank `color`. `est` holds per-tank previous headings (rot-dir estimate)."""
    p = g.p
    tk = g.tanks[color]
    me = tk.body.position
    h = tk.body.angle
    ch, sh = math.cos(h), math.sin(h)

    def ego(dx, dy):  # world vector -> (forward, right) in my frame
        return dx * ch + dy * sh, -dx * sh + dy * ch

    o = np.zeros(OBS_DIM, np.float32)
    wl = g.wall_x
    o[:F_SELF] = (
        ch, sh, (me.x - 836) / 764, (me.y - 360) / 360, tk.rot_dir, float(tk.pressed),
        tk.speed / p.v_max, g.t / 80.0, float(g.t < p.fire_lock_s),
        float(wl is not None),
        ((me.x - wl) / 400 if wl is not None else (me.x - p.x_min) / 400),
        (((p.wall_mirror - wl) - me.x) / 400 if wl is not None else (p.x_max - me.x) / 400),
        max(0.0, p.wall_t0 - g.t) / 60.0,
        (len(g.alive) - 1) / 3.0,
        tk.heat / max(p.heat_max, 1e-6), tk.overheat_t / max(p.overheat_s, 1e-6),
    )
    k = F_SELF
    o[k:k + N_HIST] = act_hist
    k += N_HIST

    # enemies, nearest first
    others = []
    for c, ot in g.tanks.items():
        if c == color or not ot.alive:
            continue
        op = ot.body.position
        others.append(((op.x - me.x) ** 2 + (op.y - me.y) ** 2, c, ot))
    others.sort(key=lambda x: x[0])
    for i, (d2, c, ot) in enumerate(others[:N_ENEMY]):
        op, ov = ot.body.position, ot.body.velocity
        dx, dy = op.x - me.x, op.y - me.y
        dist = math.sqrt(d2) + 1e-6
        f, r = ego(dx, dy)
        # how well is that tank pointing at me
        their = ot.body.angle
        back = math.atan2(-dy, -dx)
        aim = their - back
        prev = est.get(c, ot.heading)
        dh = (ot.heading - prev + 180) % 360 - 180
        est[c] = ot.heading
        rot_est = float(np.sign(dh)) if abs(dh) > 1.0 else 0.0
        vf, vr = ego(ov.x, ov.y)
        hit = g.space.segment_query_first(tuple(me), tuple(op), p.shell_radius, SHELL_QUERY)
        los = 1.0 if (hit is None or g.shape_info.get(hit.shape) in (("tank", c), ("tank", color))) else 0.0
        o[k:k + F_ENEMY] = (1.0, f / 800, r / 800, dist / 1600, f / dist, r / dist,
                            math.cos(aim), math.sin(aim), rot_est, float(abs(dh) <= 1.0 and math.hypot(ov.x, ov.y) > 5),
                            vf / p.v_max, vr / p.v_max, los, 1.0 / (1.0 + dist / 100),
                            float(ot.overheat_t > 0))   # visible: steam puff + red flashing
        k += F_ENEMY
    k = F_SELF + N_HIST + N_ENEMY * F_ENEMY

    # shells, most threatening first (time to closest approach, then distance)
    sh_list = []
    for s in g.shells:
        rx, ry = me.x - s.pos[0], me.y - s.pos[1]
        vx, vy = s.vel
        v2 = vx * vx + vy * vy
        tca = (rx * vx + ry * vy) / v2
        dca = abs(rx * vy - ry * vx) / math.sqrt(v2)
        incoming = tca > 0
        sh_list.append(((0 if incoming and dca < 60 else 1), rx * rx + ry * ry, s, tca, dca))
    sh_list.sort(key=lambda x: (x[0], x[1]))
    for i, (_, d2, s, tca, dca) in enumerate(sh_list[:N_SHELL]):
        f, r = ego(s.pos[0] - me.x, s.pos[1] - me.y)
        vf, vr = ego(s.vel[0], s.vel[1])
        o[k:k + F_SHELL] = (1.0, f / 800, r / 800, vf / p.shell_speed, vr / p.shell_speed,
                            float(s.owner == color), np.clip(tca, -1, 2) / 2, min(dca, 200) / 200,
                            float(tca > 0 and dca < 35))
        k += F_SHELL
    k = F_SELF + N_HIST + N_ENEMY * F_ENEMY + N_SHELL * F_SHELL

    # rays (relative to my heading) to rocks / arena edges / spiked walls
    for i, a in enumerate(RAY_DIRS):
        ang = h + a
        dx, dy = math.cos(ang), math.sin(ang)
        x0, y0 = me.x + dx * 24, me.y + dy * 24
        hit = g.space.segment_query_first((x0, y0), (x0 + dx * RAY_LEN, y0 + dy * RAY_LEN), 1.0, SHELL_QUERY)
        d = RAY_LEN if hit is None else hit.alpha * RAY_LEN
        if wl is not None and abs(dx) > 1e-6:
            for xw in (wl, p.wall_mirror - wl):
                t = (xw - x0) / dx
                if 0 <= t < d:
                    d = t
        o[k + i] = d / RAY_LEN
    return o


# ---------------------------------------------------------------------------- opponents
def scripted_opponents(rng: np.random.Generator, colors: list[str]) -> dict:
    return {c: make_bot(sample_bot_kind(rng), c, rng) for c in colors}


class PolicyBot:
    """Frozen copy of the agent's policy (numpy MLP) playing another tank, with the same delay."""

    def __init__(self, color: str, weights: dict, rng: np.random.Generator, delay: int = 2, greedy: bool = False):
        self.c, self.w, self.rng, self.greedy = color, weights, rng, greedy
        self.queue = deque([0] * delay)
        self.hist = deque([0.0] * N_HIST, maxlen=N_HIST)
        self.est = {}

    def act(self, g: TanksGame, hist) -> bool:
        if not g.tanks[self.c].alive:
            return False
        o = build_obs(g, self.c, np.array(self.hist, np.float32), self.est)
        logit = mlp_logit(self.w, o)
        a = int(logit > 0) if self.greedy else int(self.rng.random() < 1 / (1 + math.exp(-logit)))
        self.queue.append(a)
        self.hist.append(float(a))
        return bool(self.queue.popleft())


def mlp_logit(w: dict, x: np.ndarray) -> float:
    """Forward pass of the actor exported by the trainer: obs-norm -> tanh MLP -> logit(press) - logit(release)."""
    x = np.clip((x - w["obs_mean"]) / np.sqrt(w["obs_var"] + 1e-8), -10, 10)
    i = 0
    while f"W{i}" in w:
        x = x @ w[f"W{i}"].T + w[f"b{i}"]
        if f"W{i + 1}" in w:
            x = np.tanh(x)
        i += 1
    return float(x[1] - x[0])


# ---------------------------------------------------------------------------- env
class MPTanksEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, params: Params | None = None, delay: tuple = (2, 2), n_players_p=(0.25, 0.25, 0.5),
                 opponent_fn: Callable | None = None, reward_win=1.0, reward_death=-1.0, reward_kill=0.2,
                 seed: int | None = None):
        super().__init__()
        self.base_p = params or mp_params()
        self.delay_rng = delay
        self.n_players_p = n_players_p
        self.opponent_fn = opponent_fn or scripted_opponents
        self.rw, self.rd, self.rk = reward_win, reward_death, reward_kill
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.g = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = int(self.rng.choice([2, 3, 4], p=self.n_players_p))
        cols = list(self.rng.choice(COLORS, size=n, replace=False))
        self.me = str(cols[0])
        p = self.base_p
        p = Params(**{**p.__dict__, "players": tuple(cols)})
        self.g = TanksGame(p, seed=int(self.rng.integers(1 << 31)))
        self.opps = self.opponent_fn(self.rng, [str(c) for c in cols[1:]])
        self.hist = History()
        d = int(self.rng.integers(self.delay_rng[0], self.delay_rng[1] + 1))
        self.queue = deque([0] * d)
        self.act_hist = deque([0.0] * N_HIST, maxlen=N_HIST)
        self.est = {}
        self.kills = 0
        return self._obs(), {}

    def _obs(self):
        return build_obs(self.g, self.me, np.array(self.act_hist, np.float32), self.est)

    def step(self, action):
        g = self.g
        self.queue.append(int(action))
        self.act_hist.append(float(action))
        self.hist.push(g)
        presses = {c: b.act(g, self.hist) for c, b in self.opps.items()}
        presses[self.me] = bool(self.queue.popleft())
        k0 = g.tanks[self.me].kills
        g.step(presses=presses)
        me = g.tanks[self.me]
        r = self.rk * (me.kills - k0)
        self.kills += me.kills - k0
        term = False
        info = {}
        if not me.alive:
            r += self.rd
            term = True
            info["outcome"] = 0.0
        elif g.done():
            w = g.winners()
            share = 1.0 / len(w) if self.me in w else 0.0
            r += self.rw * share if share > 0 else self.rd
            term = True
            info["outcome"] = share
        if term:
            info.update(kills=self.kills, length=g.t, n_players=len(g.tanks))
        return self._obs(), float(r), term, False, info
