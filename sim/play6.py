"""Play the 6P (3 v 3) sim yourself against the heuristic one-human-three-tanks opponent (sim/opp6.py).

usage:  .venv/bin/python -m sim.play6 [--opp human|ace|policy] [--level 0.5] [--ckpt runs/.../ckpt_latest.pt] [--scale 0.8] [--debug]
Keys (hold = drive forward, release = spin; each NEW press fires 1 shell and reverses the spin, like the real buttons):
   Q / A / Z  -> red tank top / middle / bottom      (also  I / K / M  for the right hand)
   R = restart   ESC = quit   D = toggle debug (shows which blue tank the bot is attending to)
"""
import argparse, math
import numpy as np
import pygame

from sim.game6 import Game6, WALLS, CRATES, ARENA, TICK, HOUSE, PENS, PALM_TRUNK
from sim.opp6 import HumanTeam6
from sim.ace6 import AceTeam6

SAND, GREY, BRICK, CRATE, PALM = (235, 215, 175), (165, 185, 190), (170, 120, 70), (150, 95, 45), (40, 170, 70)
RED, BLUE = (220, 50, 40), (50, 110, 230)


def draw(scr, g, s, team, debug, font, keys_down):
    scr.fill(GREY)
    x0, y0, x1, y1 = ARENA; pygame.draw.rect(scr, SAND, (x0 * s, y0 * s, (x1 - x0) * s, (y1 - y0) * s))
    for r in WALLS: pygame.draw.rect(scr, GREY, (r[0] * s, r[1] * s, (r[2] - r[0]) * s, (r[3] - r[1]) * s))
    for b in g.bricks: pygame.draw.rect(scr, BRICK, ((b[0] - b[2] / 2) * s, (b[1] - b[3] / 2) * s, b[2] * s, b[3] * s), border_radius=3)
    for cx, cy in g.crates: pygame.draw.rect(scr, CRATE, ((cx - 18) * s, (cy - 18) * s, 36 * s, 36 * s)); pygame.draw.line(scr, (90, 50, 20), ((cx - 18) * s, (cy - 18) * s), ((cx + 18) * s, (cy + 18) * s), 2)
    pygame.draw.rect(scr, (160, 195, 205), (HOUSE[0] * s, HOUSE[1] * s, (HOUSE[2] - HOUSE[0]) * s, (HOUSE[3] - HOUSE[1]) * s))
    for tm_, pens in PENS.items():
        for pen in pens:
            locked = [k for k in g.tanks if k.lock_t > 0 and k.pen == pen]
            col = (150, 150, 150) if locked else (215, 200, 160)
            pygame.draw.line(scr, col, (pen[0] * s, pen[4] * s), (pen[2] * s, pen[4] * s), max(2, int(6 * s)))
            if locked: scr.blit(font.render(str(int(locked[0].lock_t) + 1), True, (0, 0, 0)), ((pen[0] + 25) * s, (pen[1] + 30) * s))
    for i, k in enumerate(g.tanks):
        col = RED if k.team == 0 else BLUE
        if k.lock_t > 0: col = tuple(v // 2 + 60 for v in col)
        if k.speed_t > 0: pygame.draw.circle(scr, (255, 255, 255), ((k.x - 10 * math.cos(math.radians(k.a))) * s, (k.y - 10 * math.sin(math.radians(k.a))) * s), 26 * s, 2)
        a = math.radians(k.a); c, si = math.cos(a), math.sin(a)
        pts = [(k.x + c * dx - si * dy, k.y + si * dx + c * dy) for dx, dy in ((-20, -23), (20, -23), (20, 23), (-20, 23))]
        pygame.draw.polygon(scr, col, [(px * s, py * s) for px, py in pts]); pygame.draw.polygon(scr, (30, 30, 30), [(px * s, py * s) for px, py in pts], 2)
        pygame.draw.line(scr, (30, 30, 30), (k.x * s, k.y * s), ((k.x + c * 30) * s, (k.y + si * 30) * s), max(2, int(7 * s)))
        if k.shield_t > 0: pygame.draw.circle(scr, (40, 200, 230), (k.x * s, k.y * s), 34 * s, max(2, int(4 * s)))
        if k.unl_t > 0: scr.blit(font.render("inf", True, (120, 0, 120)), ((k.x - 14) * s, (k.y - 50) * s))
        if debug and team is not None and k.team == 1 and i - 3 == getattr(team, 'focus', -1): pygame.draw.circle(scr, (255, 255, 0), (k.x * s, k.y * s), 34 * s, 2)
        # ammo pips next to the tank's button side
        bx = 300 if k.team == 0 else 1345; by = 120 + (i % 3) * 240
        for j in range(5): pygame.draw.rect(scr, (255, 170, 170) if (k.team == 0 and (j < k.ammo or k.unl_t > 0)) else (170, 200, 255) if (j < k.ammo or k.unl_t > 0) else (70, 30, 30), (bx * s, (by + j * 24) * s, 26 * s, 18 * s))
        if k.team == 0:
            pygame.draw.circle(scr, (255, 255, 255) if keys_down[i] else (120, 20, 20), (180 * s, (by + 60) * s), 55 * s)
            scr.blit(font.render("QAZ"[i], True, (0, 0, 0)), (170 * s, (by + 45) * s))
    for sh in g.shells: pygame.draw.circle(scr, (40, 40, 40), (sh[0] * s, sh[1] * s), 5 * s)
    for q in g.palms: pygame.draw.circle(scr, PALM, (q[0] * s, q[1] * s), 26 * s); pygame.draw.circle(scr, (20, 110, 40), (q[0] * s, q[1] * s), PALM_TRUNK * s)
    t = max(0.0, g.p.round_s - g.t)
    scr.blit(font.render(f"first to 3 kills   RED {g.score[0]}    {int(t) // 60}:{int(t) % 60:02d}    {g.score[1]} BLUE   (bot: {('AGENT %.0fM steps' % team.level) if getattr(team, 'is_policy', False) else ('ACE level %.2f' % team.level if hasattr(team, 'aim_sigma') else 'human-like level %.2f' % team.level)})", True, (0, 0, 0)), (560 * s, 40 * s))
    if g.over:
        msg = "DRAW" if g.winner is None else ("YOU WIN" if g.winner == 0 else "BOT WINS")
        scr.blit(font.render(msg + "  -  R to play again, ESC to quit", True, (0, 0, 0)), (560 * s, 340 * s))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--level", type=float, default=0.5); ap.add_argument("--opp", default="human", choices=["human", "ace", "policy"]); ap.add_argument("--ckpt", default="runs/aws_t1/ckpt_latest.pt"); ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--debug", action="store_true"); ap.add_argument("--seed", type=int, default=None); a = ap.parse_args()
    pygame.init(); s = a.scale; scr = pygame.display.set_mode((int(1600 * s), int(720 * s))); pygame.display.set_caption("Tanks 6P - you are RED (Q/A/Z)")
    font = pygame.font.SysFont(None, int(40 * s)); clock = pygame.time.Clock(); rng = np.random.default_rng(a.seed)
    KEYS = [(pygame.K_q, pygame.K_i), (pygame.K_a, pygame.K_k), (pygame.K_z, pygame.K_m)]

    def new():
        g = Game6()
        if a.opp == "policy":
            import torch
            from train.ppo_team import Net, PolicyOpp
            ck = torch.load(a.ckpt, map_location="cpu"); net = Net(); net.load_state_dict(ck["net"]); net.eval()
            t = PolicyOpp(net, g, 1, rng); t.level = ck.get("steps", 0) / 1e6; t.is_policy = True; return g, t
        return g, (AceTeam6(g, 1, rng, level=a.level) if a.opp == "ace" else HumanTeam6(g, 1, rng, a.level))
    g, team = new(); debug = a.debug; results = []
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                print("results (you):", results); pygame.quit(); return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r: g, team = new()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_d: debug = not debug
        kp = pygame.key.get_pressed(); mine = [bool(kp[k1] or kp[k2]) for k1, k2 in KEYS]
        if not g.over:
            g.step(mine + team.act())
            if g.over: results.append(("draw" if g.winner is None else "win" if g.winner == 0 else "loss", tuple(g.score)))
        draw(scr, g, s, team, debug, font, mine); pygame.display.flip(); clock.tick(30)


if __name__ == "__main__":
    main()
