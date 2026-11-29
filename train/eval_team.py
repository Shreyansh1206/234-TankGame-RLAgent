"""Benchmark a team-policy checkpoint against fixed opponents (both sides, no randomisation of opponents' levels).

usage: python -m train.eval_team runs/aws_t1/ckpt_latest.pt [--episodes 60] [--procs 12]
"""
import argparse, multiprocessing as mp, time
import numpy as np
import torch

from sim.team_env import TeamEnv
from train.ppo_team import Net, KEYS

BENCH = [("idle", 0.0), ("human", 0.3), ("human", 0.6), ("human", 0.9), ("ace", 0.2), ("ace", 0.6), ("ace", 1.0)]


def run(args):
    path, kind, level, n, seed, greedy = args
    torch.set_num_threads(1); ck = torch.load(path, map_location="cpu"); net = Net(); net.load_state_dict(ck["net"] if "net" in ck else ck); net.eval()
    env = TeamEnv(seed=seed); res = []
    for ep in range(n):
        o = env.reset(kind, level, side=ep % 2); d = False
        while not d:
            with torch.no_grad():
                p = torch.sigmoid(net.logits({k: torch.as_tensor(o[k]).unsqueeze(0) for k in KEYS}))[0]
            a = (p > 0.5).numpy() if greedy else (torch.rand(3) < p).numpy()
            o, r, d, info = env.step(a)
        res.append(info)
    return kind, level, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--episodes", type=int, default=60); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--greedy", action="store_true"); a = ap.parse_args()
    per = max(1, a.episodes // 4); jobs = [(a.ckpt, k, l, per, 1000 * i + j, a.greedy) for i, (k, l) in enumerate(BENCH) for j in range(4)]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.procs) as pool: out = pool.map(run, jobs)
    agg = {}
    for k, l, res in out: agg.setdefault((k, l), []).extend(res)
    ck = torch.load(a.ckpt, map_location="cpu")
    print(f"checkpoint {a.ckpt}: {ck.get('steps', 0) / 1e6:.1f}M steps, phase {ck.get('phase')}   ({time.time() - t0:.0f}s)")
    print(f"{'opponent':12s} {'win':>5s} {'draw':>5s} {'loss':>5s} {'k/shot':>7s} {'kills':>6s} {'deaths':>6s} {'len s':>6s}")
    for (k, l), res in agg.items():
        r = np.array([i["result"] for i in res]); sh = sum(i["shots"] for i in res); kl = sum(i["kills"] for i in res)
        print(f"{k + ' ' + str(l):12s} {np.mean(r == 1):5.2f} {np.mean(r == 0):5.2f} {np.mean(r == -1):5.2f} {kl / max(sh, 1):7.3f} "
              f"{np.mean([i['kills'] for i in res]):6.2f} {np.mean([i['deaths'] for i in res]):6.2f} {np.mean([i['length'] for i in res]):6.1f}")


if __name__ == "__main__":
    main()
