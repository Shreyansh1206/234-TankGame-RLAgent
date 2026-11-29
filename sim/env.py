"""Gymnasium environment wrapping the Tanks simulator (agent = red, 3 stochastic bots).

Action: Discrete(2) — 0 = release, 1 = press/hold (exactly the single phone button).
Observation: flat float32 vector (see `OBS_LAYOUT`), all features roughly in [-1, 1].
"""
from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np

from .game import TanksGame
from .params import TICK, Params

ARENA_CX, ARENA_CY = 836.0, 360.0
SCALE = 800.0  # position normalisation
N_SHELLS = 8
N_BRICKS = 8
BOTS = ("yellow", "blue", "green")

OBS_LAYOUT = {
    "self": 10,                 # x, y, cos h, sin h, rot_dir, pressed, speed, ammo, reload, time
    "bots": 3 * 10,             # alive, dx, dy, dist, cos rel-bearing, sin rel-bearing, cos h, sin h, pressed, ammo
    "shells": N_SHELLS * 6,     # present, dx, dy, vx, vy, own
    "barriers": 4 * 2,          # dx, dy
    "bricks": N_BRICKS * 3,     # dx, dy, dist
    "bushes": 8,                # alive flags
}
OBS_DIM = sum(OBS_LAYOUT.values())


class TanksEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, params: Params | None = None, action_delay: int = 2, frame_skip: int = 1,
                 reward_kill: float = 1.0, reward_death: float = -1.0, reward_win: float = 0.5,
                 time_penalty: float = 0.0, render_mode: str | None = None):
        self.p = params or Params()
        self.action_delay = action_delay
        self.frame_skip = frame_skip
        self.rk, self.rd, self.rw, self.tp = reward_kill, reward_death, reward_win, time_penalty
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.game: TanksGame | None = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = int(self.np_random.integers(0, 2**31 - 1))
        self.game = TanksGame(self.p, seed=s)
        self.queue = deque([0] * self.action_delay)
        self.prev_kills = 0
        return self._obs(), {}

    def step(self, action):
        g = self.game
        reward = 0.0
        for _ in range(self.frame_skip):
            self.queue.append(int(action))
            a = self.queue.popleft()
            g.step(red_press=bool(a))
            reward -= self.tp
            if g.done():
                break
        red = g.tanks["red"]
        new_kills = red.kills - self.prev_kills
        self.prev_kills = red.kills
        reward += self.rk * new_kills
        terminated = False
        if not g.red_alive:
            reward += self.rd
            terminated = True
        elif not g.bots_alive:
            reward += self.rw
            terminated = True
        truncated = (not terminated) and g.t >= self.p.max_time
        info = {"t": g.t, "kills": red.kills, "win": g.red_alive and not g.bots_alive}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        from .render import render
        return render(self.game, 0.5)

    # ------------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        g, p = self.game, self.p
        red = g.tanks["red"]
        rx, ry = red.body.position.x, red.body.position.y
        rh = red.body.angle
        ch, sh = math.cos(rh), math.sin(rh)
        o = [
            (rx - ARENA_CX) / SCALE, (ry - ARENA_CY) / SCALE, ch, sh, float(red.rot_dir), float(red.pressed),
            red.speed / p.v_max, red.ammo / p.ammo_max, red.reload_timer / p.reload_s, g.t / p.max_time,
        ]
        for c in BOTS:
            tk = g.tanks[c]
            if tk.alive:
                x, y, a = tk.body.position.x, tk.body.position.y, tk.body.angle
            else:
                x, y, a = tk.wreck_pose[0], tk.wreck_pose[1], math.radians(tk.wreck_pose[2])
            dx, dy = x - rx, y - ry
            bearing = math.atan2(dy, dx) - rh
            o += [float(tk.alive), dx / SCALE, dy / SCALE, math.hypot(dx, dy) / SCALE,
                  math.cos(bearing), math.sin(bearing), math.cos(a), math.sin(a),
                  float(tk.pressed and tk.alive), tk.ammo / p.ammo_max if tk.alive else 0.0]
        shells = sorted(g.shells, key=lambda s: (s.pos[0] - rx) ** 2 + (s.pos[1] - ry) ** 2)[:N_SHELLS]
        for k in range(N_SHELLS):
            if k < len(shells):
                s = shells[k]
                o += [1.0, (s.pos[0] - rx) / SCALE, (s.pos[1] - ry) / SCALE,
                      s.vel[0] / p.shell_speed, s.vel[1] / p.shell_speed, float(s.owner == "red")]
            else:
                o += [0.0] * 6
        for name, b, _, _ in g.barriers:
            o += [(b.position.x - rx) / SCALE, (b.position.y - ry) / SCALE]
        bricks = sorted(((b.position.x - rx, b.position.y - ry) for b, _, _ in g.bricks), key=lambda d: d[0] ** 2 + d[1] ** 2)[:N_BRICKS]
        for dx, dy in bricks:
            o += [dx / SCALE, dy / SCALE, math.hypot(dx, dy) / SCALE]
        o += [float(alive) for (_, _, _, alive) in g.bushes]
        return np.asarray(o, np.float32)
