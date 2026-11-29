"""Play the REAL game (emulator or phone) with the trained policy controlling one tank.

Every frame: vision -> "shadow" simulator state (TanksGame instance whose bodies/shells/walls/bushes
are overwritten from what is seen) -> the policy's observation via the same build_obs() used in
training. The other tanks are driven by the scripted human-like bots, also reading the shadow state.
All presses are injected as touches. Rounds repeat via the replay button; results go to a JSON log.

usage: python phone/real_play.py SERIAL --rounds 10 [--policy runs/mp_b1/latest.npz] [--agent bot]
                                        [--level 0.5] [--out captures/real_eval] [--port 27500]
  --agent bot : seat a human-like bot instead of the policy (baseline for the same seat)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from emu_vision import (bushes_alive_emu, detect_shells_emu, detect_tanks_emu, detect_walls_emu,  # noqa: E402
                        overheated_emu, round_over_emu)
from record import BUTTONS, PID  # noqa: E402
from scrcpy_client import ADB, ScrcpyClient  # noqa: E402
from sim.bots import History, HumanBot  # noqa: E402
from sim.game import COLORS, Shell, TanksGame  # noqa: E402
from sim.mp_env import N_HIST, build_obs, mlp_logit  # noqa: E402
from sim.params import mp_params  # noqa: E402

cv2.setNumThreads(1)
OFF = 72
CORNERS = [(72, 0), (1600, 0), (72, 720), (1600, 720)]


class Shadow:
    """Simulator instance kept in sync with the real game through vision."""

    def __init__(self):
        self.g = TanksGame(mp_params(players=COLORS), seed=0)
        self.g.shells = []
        self.last = {}            # colour -> (t, x, y, h)
        self.vel = {c: (0.0, 0.0) for c in COLORS}
        self.missing = {c: 0.0 for c in COLORS}
        self.prev_shells = []     # [(x, y, vx, vy, owner)]

    def sync(self, t, det, shells, wall_x, bushes, steam, controlled: dict, dt: float):
        g, p = self.g, self.g.p
        g.t = t
        for c, tk in g.tanks.items():
            if not tk.alive:
                continue
            if c in det:
                x, y, h = det[c][:3]
                self.missing[c] = 0.0
                if c in self.last:
                    t0, x0, y0, h0 = self.last[c]
                    ddt = max(t - t0, 1e-3)
                    vx, vy = (x - x0) / ddt, (y - y0) / ddt
                    ovx, ovy = self.vel[c]
                    self.vel[c] = (0.5 * ovx + 0.5 * vx, 0.5 * ovy + 0.5 * vy)
                    dh = (h - h0 + 180) % 360 - 180
                    if abs(dh) / ddt > 90:            # spinning -> rotation direction
                        tk.rot_dir = 1 if dh > 0 else -1
                self.last[c] = (t, x, y, h)
                tk.body.position = (x, y)
                tk.body.angle = math.radians(h)
                tk.body.velocity = self.vel[c]
                g.space.reindex_shapes_for_body(tk.body)
                spd = math.hypot(*self.vel[c])
                tk.pressed = controlled[c] if c in controlled else (spd > 40)
                tk.speed = min(p.v_max, spd) if tk.pressed else 0.0
            else:
                self.missing[c] += dt
                if c in self.last:
                    _, x, y, _ = self.last[c]
                    near_hud = any(math.hypot(x - cx, y - cy) < 290 for cx, cy in CORNERS)
                    if self.missing[c] > (3.0 if near_hud else 0.8):
                        g._kill(tk, "unknown")
            # heat: own tanks tracked from our presses (see on_press); others from the steam puff
            if c not in controlled:
                tk.overheat_t = 1.0 if steam.get(c) else 0.0
            else:
                tk.heat = max(0.0, tk.heat - p.heat_decay * dt)
                tk.overheat_t = max(0.0, tk.overheat_t - dt)
                if steam.get(c):
                    tk.overheat_t = max(tk.overheat_t, 0.3)
        # walls
        g.wall_x = wall_x if wall_x is not None else (
            min(p.wall_stop, p.x_min + p.wall_speed * (t - p.wall_t0)) if t > p.wall_t0 + 1.5 else None)
        # bushes (index-aligned with map["bushes"], then sprouts)
        for i, alive in enumerate(bushes):
            b = g.bushes[i]
            if b[3] and not alive:
                b[3] = False
                g.space.remove(b[2])
        # shells: match to previous frame for velocity; new ones fly away from the nearest tank
        alive_tanks = {c: tk.body.position for c, tk in g.tanks.items() if tk.alive}
        new = []
        for (x, y) in shells:
            best, bd = None, 45.0
            for (px, py, vx, vy, ow) in self.prev_shells:
                d = math.hypot(px + vx * dt - x, py + vy * dt - y)
                if d < bd:
                    best, bd = (px, py, vx, vy, ow), d
            if best is not None:
                px, py, _, _, ow = best
                pvx, pvy = best[2], best[3]
                vx, vy = (x - px) / max(dt, 1e-3), (y - py) / max(dt, 1e-3)
                n = math.hypot(vx, vy)
                if n < 100:                       # no reliable motion: keep the previous velocity
                    vx, vy = pvx, pvy
                else:
                    vx, vy = vx / n * p.shell_speed, vy / n * p.shell_speed
            else:
                if not alive_tanks:
                    continue
                ow = min(alive_tanks, key=lambda c: (alive_tanks[c].x - x) ** 2 + (alive_tanks[c].y - y) ** 2)
                o = alive_tanks[ow]
                n = math.hypot(x - o.x, y - o.y) or 1.0
                vx, vy = (x - o.x) / n * p.shell_speed, (y - o.y) / n * p.shell_speed
            new.append((x, y, vx, vy, ow))
        self.prev_shells = new
        g.shells = [Shell(ow, np.array([x, y]), np.array([vx, vy])) for (x, y, vx, vy, ow) in new]

    def on_press(self, c):
        tk, p = self.g.tanks[c], self.g.p
        tk.rot_dir = -tk.rot_dir
        if self.g.t >= p.fire_lock_s and tk.overheat_t <= 0:
            tk.heat += 1.0
            if tk.heat >= p.heat_max:
                tk.overheat_t = p.overheat_s


class PolicySeat:
    def __init__(self, w, greedy=False, rng=None):
        self.w, self.greedy, self.rng = w, greedy, rng or np.random.default_rng()
        self.hist = deque([0.0] * N_HIST, maxlen=N_HIST)
        self.est = {}

    def act(self, g, color) -> bool:
        o = build_obs(g, color, np.array(self.hist, np.float32), self.est)
        lg = mlp_logit(self.w, o)
        a = int(lg > 0) if self.greedy else int(self.rng.random() < 1 / (1 + math.exp(-lg)))
        self.hist.append(float(a))
        return bool(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serial")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--policy", default="runs/mp_b1/latest.npz")
    ap.add_argument("--agent", default="policy", choices=["policy", "bot"])
    ap.add_argument("--level", type=float, default=None, help="opponent bot skill (default random per round)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--out", default="captures/real_eval")
    ap.add_argument("--port", type=int, default=27500)
    ap.add_argument("--fresh", action="store_true", help="restart the game and navigate to arena 1 first")
    ap.add_argument("--video", action="store_true", help="save a small annotated video per round")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng()
    w = dict(np.load(a.policy)) if a.agent == "policy" else None
    mp_map = json.load(open("sim/maps/mp_rocks.json"))

    if a.fresh:
        sh = lambda *x: subprocess.run([ADB, "-s", a.serial, "shell", *x], capture_output=True)
        sh("settings", "put", "system", "accelerometer_rotation", "0")
        sh("settings", "put", "system", "user_rotation", "1")
        sh("am", "force-stop", "com.ction.playergames")
        sh("monkey", "-p", "com.ction.playergames", "-c", "android.intent.category.LAUNCHER", "1")
        time.sleep(20)
    c = ScrcpyClient(max_size=764, max_fps=60, bit_rate=4_000_000, port=a.port, serial=a.serial).start()
    k = c.width / 1528.0
    emu = lambda x, y: ((x - OFF) * k, y * k)
    results = []
    try:
        if a.fresh:
            for x, y in ((1075, 442), (260, 320), (1296, 390), (320, 320)):
                c.tap(*emu(x, y), hold=0.12)
                time.sleep(2.5)
        for rnd in range(a.rounds):
            # ---- wait for a round start (4 tanks visible); press replay if on the round-over screen
            t_wait, last = time.time(), None
            while True:
                if not c.wait_frame(after=last, timeout=1.0):
                    continue
                img, last, _ = c.latest()
                if round_over_emu(img):
                    c.tap(*emu(980, 360), hold=0.12)
                    time.sleep(1.0)
                    continue
                if len(detect_tanks_emu(img)) == 4:
                    break
                if time.time() - t_wait > 30:
                    raise RuntimeError("no round start")
            t0 = time.time()
            me = str(rng.choice(COLORS)) if a.agent == "policy" else "none"
            shadow = Shadow()
            hist = History()
            bots = {col: HumanBot(col, rng, HumanBot.sample_skill(rng, a.level)) for col in COLORS if col != me}
            seat = PolicySeat(w, a.greedy, rng) if me != "none" else None
            pressed = {col: False for col in COLORS}
            vw = None
            if a.video:
                vw = cv2.VideoWriter(f"{a.out}/round{len(os.listdir(a.out)):03d}.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                     30, (c.width, c.height))
            frame_i, t_prev, lat = 0, 0.0, []
            last_seen = {}
            while True:
                if not c.wait_frame(after=last, timeout=1.0):
                    continue
                img, last, host_t = c.latest()
                t = host_t - t0
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                if round_over_emu(img):
                    break
                t1 = time.perf_counter()
                det = detect_tanks_emu(img)
                shells = detect_shells_emu(img, det, hsv)
                wall = detect_walls_emu(img) if t > 55 else None
                if frame_i % 5 == 0:
                    bush_alive = bushes_alive_emu(img, mp_map["bushes"], mp_map["bush_radius"], hsv)
                steam = overheated_emu(img, det, hsv)
                shadow.sync(t, det, shells, wall, bush_alive, steam, pressed, max(t - t_prev, 1e-3))
                g = shadow.g
                hist.push(g)
                want = {}
                for col, b in bots.items():
                    want[col] = b.act(g, hist) if g.tanks[col].alive else False
                if seat is not None:
                    want[me] = seat.act(g, me) if g.tanks[me].alive else False
                for col in COLORS:
                    if want.get(col, False) != pressed[col]:
                        x, y = emu(*BUTTONS[col])
                        if want[col]:
                            c.down(x, y, PID[col])
                            shadow.on_press(col)
                        else:
                            c.up(x, y, PID[col])
                        pressed[col] = want[col]
                lat.append(time.perf_counter() - t1)
                for col in det:
                    last_seen[col] = t
                if vw is not None:
                    vis = img.copy()
                    for col, (x, y, *_r) in det.items():
                        cv2.circle(vis, (int((x - OFF) * k), int(y * k)), int(22 * k * 2), (255, 255, 255) if col == me else (60, 60, 60), 1)
                    cv2.putText(vis, f"t={t:4.1f} agent={me}", (40, 20), 0, 0.5, (0, 0, 0), 1)
                    vw.write(vis)
                t_prev, frame_i = t, frame_i + 1
            for col in COLORS:
                if pressed[col]:
                    c.up(*emu(*BUTTONS[col]), PID[col])
            if vw is not None:
                vw.release()
            # survivors = tanks visible during the final second (the WINNER phase: dead tanks are dark
            # wrecks and are not detected); fall back to the most recently seen tank
            winners = [col for col, ts in last_seen.items() if t - ts < 1.0]
            if not winners and last_seen:
                winners = [max(last_seen, key=last_seen.get)]
            res = dict(round=rnd, agent=me, agent_kind=a.agent, winners=winners, length=round(t, 1),
                       agent_won=(me in winners), share=(1 / len(winners) if me in winners else 0.0),
                       bot_levels={col: round(b.s["level"], 2) for col, b in bots.items()},
                       ms_per_frame=round(1000 * float(np.median(lat)), 1), frames=frame_i)
            results.append(res)
            print(json.dumps(res), flush=True)
            with open(f"{a.out}/results.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            time.sleep(2.5)
    finally:
        for col in COLORS:
            c.up(*emu(*BUTTONS[col]), PID[col])
        c.stop()
    if results and a.agent == "policy":
        print(f"agent win rate {np.mean([r['agent_won'] for r in results]):.2f} "
              f"(share {np.mean([r['share'] for r in results]):.2f}) over {len(results)} rounds")


if __name__ == "__main__":
    main()
