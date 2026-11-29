"""Live viewer for a training run: plays the run's latest policy in the simulator, in real time,
next to the training metrics. The policy file (runs/<name>/latest.npz) is re-loaded at the start of
every round, so you watch the agent improve as training goes.

  python -m train.watch --name mp_a1                # agent = red-outlined tank vs scripted bots
  python -m train.watch --name mp_a1 --selfplay     # opponents = copies of the policy
  python -m train.watch --name mp_a1 --speed 2      # 2x speed
Keys: ESC quit, SPACE pause, N next round, G toggle greedy/stochastic, +/- speed.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import deque

import cv2
import numpy as np
import pygame

from sim.bots import HumanBot
from sim.mp_env import MPTanksEnv, PolicyBot, mlp_logit, scripted_opponents
from sim.params import TICK
from sim.render import render

PANEL_W = 470
SCALE = 0.72
BG, FG, DIM, ACC = (32, 30, 28), (235, 235, 235), (150, 150, 150), (80, 200, 255)


def load_log(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for r in rows:
        for k, v in r.items():
            try:
                cols.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                pass
    return {k: np.array(v) for k, v in cols.items()}


def chart(img, x0, y0, w, h, xs, series, title, ylim=None):
    """series: list of (values, colour, label)."""
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (60, 58, 55), 1)
    cv2.putText(img, title, (x0 + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, FG, 1, cv2.LINE_AA)
    if xs is None or len(xs) < 2:
        return
    vals = np.concatenate([s[0] for s in series])
    lo, hi = ylim if ylim else (float(vals.min()), float(vals.max()) + 1e-6)
    for i, fr in enumerate((0.25, 0.5, 0.75)):
        yy = int(y0 + h - fr * h)
        cv2.line(img, (x0, yy), (x0 + w, yy), (50, 48, 46), 1)
    cv2.putText(img, f"{hi:.2f}", (x0 + w + 3, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, DIM, 1)
    cv2.putText(img, f"{lo:.2f}", (x0 + w + 3, y0 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.33, DIM, 1)
    xmin, xmax = xs.min(), xs.max() + 1e-9
    for k, (v, col, lab) in enumerate(series):
        pts = np.stack([x0 + (xs - xmin) / (xmax - xmin) * w,
                        y0 + h - (np.clip(v, lo, hi) - lo) / (hi - lo) * h], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{lab} {v[-1]:.2f}", (x0 + 4 + 110 * k, y0 + h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.putText(img, f"{xs[-1] / 1e6:.1f}M steps", (x0 + w - 70, y0 + h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, DIM, 1)


def smooth(v, k=10):
    if len(v) < k:
        return v
    c = np.cumsum(np.insert(v, 0, 0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([v[:k - 1], out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mp_a1")
    ap.add_argument("--selfplay", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--snap", default=None, help="save one frame to this path after ~4 s and exit")
    a = ap.parse_args()
    run = os.path.join("runs", a.name)
    rng = np.random.default_rng(a.seed)

    pygame.init()
    GW, GH = int(1600 * SCALE), int(720 * SCALE)
    W, H = GW + PANEL_W, max(GH, 640)
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"Tanks training - {a.name}")
    clock = pygame.time.Clock()

    state = dict(w=None, mtime=0.0, greedy=a.greedy, speed=a.speed, paused=False)
    tally = deque(maxlen=50)

    def opp_fn(r, colors):
        if a.selfplay and state["w"] is not None:
            return {c: PolicyBot(c, state["w"], r) for c in colors}
        return scripted_opponents(r, colors)

    env = MPTanksEnv(opponent_fn=opp_fn, seed=int(rng.integers(1 << 30)))

    def new_round():
        f = os.path.join(run, "latest.npz")
        if os.path.exists(f) and os.path.getmtime(f) != state["mtime"]:
            state["mtime"] = os.path.getmtime(f)
            state["w"] = dict(np.load(f))
        obs, _ = env.reset()
        return obs, load_log(os.path.join(run, "log.csv"))

    obs, logd = new_round()
    ep_ret, p_press, last_info = 0.0, 0.5, None
    press_trace = deque(maxlen=150)
    running, acc_t = True, 0.0
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    state["paused"] = not state["paused"]
                elif ev.key == pygame.K_n:
                    obs, logd = new_round()
                    ep_ret = 0.0
                elif ev.key == pygame.K_g:
                    state["greedy"] = not state["greedy"]
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    state["speed"] = min(8.0, state["speed"] * 2)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    state["speed"] = max(0.25, state["speed"] / 2)

        if not state["paused"]:
            acc_t += state["speed"]
            while acc_t >= 1.0:
                acc_t -= 1.0
                if state["w"] is None:
                    act = 0
                else:
                    lg = mlp_logit(state["w"], obs)
                    p_press = 1 / (1 + math.exp(-lg))
                    act = int(lg > 0) if state["greedy"] else int(rng.random() < p_press)
                press_trace.append(act)
                obs, r, term, trunc, info = env.step(act)
                ep_ret += r
                if term or trunc:
                    last_info = info
                    tally.append(info["outcome"])
                    obs, logd = new_round()
                    ep_ret = 0.0

        # ---------------- draw game
        g = env.g
        img = render(g, SCALE, hud=False)
        me = g.tanks[env.me]
        if me.alive:
            x, y = me.body.position
            cv2.circle(img, (int(x * SCALE), int(y * SCALE)), int(34 * SCALE), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, "AGENT", (int(x * SCALE) - 22, int(y * SCALE) - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"t={g.t:5.1f}s", (int(80 * SCALE), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # ---------------- draw panel
        pan = np.full((H, PANEL_W, 3), BG, np.uint8)
        y = 24
        def line(txt, col=FG, sz=0.5, dy=21):
            nonlocal y
            cv2.putText(pan, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, sz, col, 1, cv2.LINE_AA)
            y += dy
        line(f"run: {a.name}   policy file: {'loaded' if state['w'] else 'waiting...'}", ACC, 0.5)
        steps = logd.get("steps")
        if steps is not None and len(steps):
            sp = "ON" if logd["selfplay"][-1] > 0 else "off (until win >= 0.55)"
            line(f"trained: {steps[-1] / 1e6:.2f}M steps  ({logd['sps'][-1]:.0f} steps/s)  self-play {sp}", FG, 0.42)
        line(f"this round: agent={env.me}  players={len(g.tanks)}  "
             f"{'greedy' if state['greedy'] else 'stochastic'}  x{state['speed']:g}", FG, 0.42)
        opp = []
        for c, b in env.opps.items():
            if isinstance(b, HumanBot):
                opp.append(f"{c}: human-like L{b.s['level']:.1f} ({b.s['reaction'] * 1000:.0f}ms)")
            else:
                opp.append(f"{c}: {type(b).__name__.replace('Bot', '').lower()}")
        for o in opp:
            line("  " + o, DIM, 0.4, 17)
        line(f"P(press) now: {p_press:.2f}   return so far: {ep_ret:+.2f}", FG, 0.42)
        # press trace
        for i, v in enumerate(press_trace):
            cv2.line(pan, (12 + i * 3, y), (12 + i * 3, y - (14 if v else 2)), ACC if v else DIM, 2)
        y += 12
        if tally:
            line(f"watched rounds: {len(tally)}  win rate {np.mean([t > 0 for t in tally]):.2f}"
                 + (f"   last: {'WIN' if last_info['outcome'] > 0 else 'loss'}" if last_info else ""), FG, 0.45)
        y += 18
        if steps is not None and len(steps) > 1:
            ch_w, ch_h = PANEL_W - 70, 95
            chart(pan, 12, y, ch_w, ch_h, steps,
                  [(smooth(logd["win_scripted"]), (90, 220, 90), "win vs bots"),
                   (smooth(logd["win_mixed"]), (80, 160, 255), "win vs self")], "win rate", (0, 1))
            y += ch_h + 48
            chart(pan, 12, y, ch_w, ch_h, steps,
                  [(smooth(logd["kills_scripted"]), (60, 200, 255), "kills/round"),
                   (smooth(logd["len_scripted"]) / 80, (200, 160, 255), "len/80s")], "kills & round length")
            y += ch_h + 48
            chart(pan, 12, y, ch_w, ch_h, steps,
                  [(smooth(logd["entropy"]), (200, 200, 90), "entropy"),
                   (smooth(logd["press_rate"]), (120, 120, 255), "press rate")], "policy", (0, 0.7))
        frame = np.zeros((H, W, 3), np.uint8)
        frame[:GH, :GW] = img
        frame[:, GW:] = pan
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).swapaxes(0, 1)))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        if a.snap and pygame.time.get_ticks() > 4000:
            cv2.imwrite(a.snap, frame)
            break
        clock.tick(round(1 / TICK))
    pygame.quit()


if __name__ == "__main__":
    main()
