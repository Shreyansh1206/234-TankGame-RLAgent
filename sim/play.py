"""Play the simulator yourself: hold SPACE (or the left mouse button) = hold the red button.

usage:
  python -m sim.play                       # 1-player mission vs the 3 random bots
  python -m sim.play --mp                  # multiplayer arena vs 3 human-like bots
  python -m sim.play --mp --level 0.9      # ... with strong bots (0 = sloppy, 1 = sharp)
  python -m sim.play --mp --bots human,spam      # 3 players: red + these two
  python -m sim.play --watch               # red idles (p1) / red is a bot too (mp): just watch
Keys: SPACE/mouse = press, R = restart, ESC = quit.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pygame

from .bots import History, make_bot
from .game import COLORS, TanksGame
from .params import TICK, mp_params
from .render import render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--mp", action="store_true", help="multiplayer arena 1 vs scripted human-like bots")
    ap.add_argument("--bots", default="human,human,human", help="mp opponents: human|random|spam, comma list")
    ap.add_argument("--level", type=float, default=None, help="human-bot skill 0..1 (default random per round)")
    a = ap.parse_args()
    pygame.init()
    W, H = int(1600 * a.scale), int(720 * a.scale)
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Tanks sim - hold SPACE")
    clock = pygame.time.Clock()
    rng = np.random.default_rng(a.seed)

    def new_game():
        if not a.mp:
            return TanksGame(seed=None if a.seed is None else int(rng.integers(1 << 30))), {}, None
        kinds = a.bots.split(",")
        cols = list(COLORS[: 1 + len(kinds)])
        g = TanksGame(mp_params(players=tuple(cols)), seed=int(rng.integers(1 << 30)))
        bots = {c: make_bot(k, c, rng, a.level) for c, k in zip(cols[1:], kinds)}
        if a.watch:
            bots["red"] = make_bot("human", "red", rng, a.level)
        for c, b in bots.items():
            if hasattr(b, "s"):
                print(f"{c}: level {b.s['level']:.2f}, reaction {b.s['reaction']*1000:.0f} ms, "
                      f"timing noise {b.s['aim_sigma_t']*1000:.0f} ms")
        return g, bots, History()

    game, bots, hist = new_game()
    running, over = True, False
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                (game, bots, hist), over = new_game(), False
        keys = pygame.key.get_pressed()
        press = bool(keys[pygame.K_SPACE] or pygame.mouse.get_pressed()[0])
        if not game.done():
            if a.mp:
                hist.push(game)
                presses = {c: b.act(game, hist) for c, b in bots.items()}
                if not a.watch:
                    presses["red"] = press
                game.step(presses=presses)
            else:
                game.step(red_press=press and not a.watch)
        elif not over:
            over = True
            if a.mp:
                print(f"round over t={game.t:.1f}s winners: {game.winners()}")
            else:
                print("round over:", "WIN" if game.red_alive else "LOSS", f"t={game.t:.1f}s")
        img = render(game, a.scale)
        if game.done():
            won = ("red" in game.winners()) if a.mp else (game.red_alive and not game.bots_alive)
            msg = ("YOU WIN" if won else "GAME OVER") + " - R to restart"
            cv2.putText(img, msg, (W // 2 - 160, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).swapaxes(0, 1)))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(round(1 / TICK))
    pygame.quit()


if __name__ == "__main__":
    main()
