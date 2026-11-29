"""Head-to-head: checkpoint A (agent, with latency queue) vs checkpoint B (frozen opponent). usage: python -m train.h2h A.pt B.pt [--episodes 200]"""
import argparse, multiprocessing as mp
import numpy as np, torch
from sim.team_env import TeamEnv
from train.ppo_team import Net, PolicyOpp, KEYS


def load(p):
    n = Net(); ck = torch.load(p, map_location="cpu"); n.load_state_dict(ck["net"]); n.eval(); return n


def run(args):
    a, b, n, seed = args; torch.set_num_threads(1); A, B = load(a), load(b); rng = np.random.default_rng(seed); env = TeamEnv(seed=seed); out = []
    for ep in range(n):
        o = env.reset("policy", 0.0, side=ep % 2, policy=lambda g, side: PolicyOpp(B, g, side, rng)); d = False
        while not d:
            with torch.no_grad(): p = torch.sigmoid(A.logits({k: torch.as_tensor(o[k]).unsqueeze(0) for k in KEYS}))[0]
            o, r, d, info = env.step((torch.rand(3) < p).numpy())
        out.append(info)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--procs", type=int, default=12); x = ap.parse_args()
    per = x.episodes // x.procs
    with mp.get_context("fork").Pool(x.procs) as pool: res = [i for r in pool.map(run, [(x.a, x.b, per, s) for s in range(x.procs)]) for i in r]
    r = np.array([i["result"] for i in res])
    print(f"{x.a} vs {x.b}: win {np.mean(r == 1):.2f} draw {np.mean(r == 0):.2f} loss {np.mean(r == -1):.2f}  (n={len(r)}, kills {np.mean([i['kills'] for i in res]):.2f}, deaths {np.mean([i['deaths'] for i in res]):.2f}, len {np.mean([i['length'] for i in res]):.1f}s)")
