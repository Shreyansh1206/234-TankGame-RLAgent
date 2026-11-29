"""Evaluate a policy in the simulator vs scripted human-like bots (same matchup as phone/real_play.py).
usage: python -m train.eval_sim POLICY.npz [--episodes 300] [--players 4] [--agent bot]"""
import argparse, math, numpy as np
from sim.bots import HumanBot
from sim.mp_env import MPTanksEnv, mlp_logit

ap = argparse.ArgumentParser(); ap.add_argument("policy"); ap.add_argument("--episodes", type=int, default=300)
ap.add_argument("--players", type=int, default=4); ap.add_argument("--agent", default="policy"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
w = dict(np.load(a.policy)); rng = np.random.default_rng(a.seed)
p = [0.0, 0.0, 0.0]; p[a.players - 2] = 1.0
env = MPTanksEnv(n_players_p=tuple(p), opponent_fn=lambda r, cols: {c: HumanBot(c, r) for c in cols}, seed=a.seed)
outs, kills = [], []
for ep in range(a.episodes):
    o, _ = env.reset(); seat = HumanBot(env.me, rng) if a.agent == "bot" else None
    from sim.bots import History; h = History()
    while True:
        if seat is None:
            act = int(rng.random() < 1 / (1 + math.exp(-mlp_logit(w, o))))
        else:
            h.push(env.g); act = int(seat.act(env.g, h))
        o, r, term, trunc, info = env.step(act)
        if term or trunc: outs.append(info["outcome"]); kills.append(info["kills"]); break
outs = np.array(outs)
print(f"{a.agent} in sim, {a.players}p vs human-like bots: win {np.mean(outs > 0):.3f} (sole {np.mean(outs == 1):.3f}), "
      f"share {outs.mean():.3f}, kills {np.mean(kills):.2f}, n={len(outs)}")
