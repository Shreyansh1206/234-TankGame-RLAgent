"""Endgame benchmark on the exact engine (SIM6=x): fixed scenarios (score, time left) from synthetic mid-game states,
both sides, vs the Ace. Reports win/draw/loss and how much the agent CAMPS (share of alive-tank time within 140 map-px of
its own spawn column, the user's complaint: "hides in the spawn corners in the endgame").

usage: SIM6=x python -m train.eval_endgame CKPT [--n 60] [--level 1.0]
"""
import argparse, os, random
os.environ.setdefault("SIM6", "x")
import numpy as np
import torch

from sim.team_env import TeamEnv
from train.ppo_team import Net, KEYS

SCENARIOS = [("tied 2-2, 15 s", (2, 2), 15), ("behind 1-2, 20 s", (1, 2), 20), ("ahead 2-1, 30 s", (2, 1), 30),
             ("tied 0-0, 30 s", (0, 0), 30), ("behind 0-2, 45 s", (0, 2), 45)]


def run(ck, n, level, seed=0):
    net = Net(); net.load_state_dict(torch.load(ck, map_location="cpu")["net"]); net.eval(); torch.set_num_threads(4)
    env = TeamEnv(seed=seed, randomize=True); rr = random.Random(seed); out = []
    for name, (mine, theirs), secs in SCENARIOS:
        res = []; camp = []
        for ep in range(n):
            o = env.reset("ace", level, side=ep % 2)
            g = env.g; g.randomize_state(rr); s = env.side
            g.score = [0, 0]; g.score[s], g.score[1 - s] = mine, theirs; g.n = 2700 - secs * 30; g._sync()
            env.ob = type(env.ob)(env.side, env.rng, noise=True); o = env._obs(); d = False; c_in = c_all = 0
            while not d:
                with torch.no_grad():
                    p = torch.sigmoid(net.logits({k: torch.as_tensor(o[k]).unsqueeze(0) for k in KEYS}))[0]
                o, r, d, info = env.step((torch.rand(3) < p).numpy())
                for j in range(3):
                    k = g.tanks[3 * s + j]
                    if k.alive:
                        c_all += 1; spawn_x = 377 if s == 0 else 1294; c_in += abs(k.x - spawn_x) < 140
            res.append(info["result"]); camp.append(c_in / max(c_all, 1))
        res = np.array(res)
        out.append((name, (res == 1).mean(), (res == 0).mean(), (res == -1).mean(), float(np.mean(camp))))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--n", type=int, default=60); ap.add_argument("--level", type=float, default=1.0)
    a = ap.parse_args()
    print(f"{'scenario':20s} {'win':>5s} {'draw':>5s} {'loss':>5s} {'camp':>6s}   ({a.ckpt}, Ace {a.level})")
    for name, w, dr, l, c in run(a.ckpt, a.n, a.level):
        print(f"{name:20s} {w:5.2f} {dr:5.2f} {l:5.2f} {c:6.2f}")


if __name__ == "__main__":
    main()
