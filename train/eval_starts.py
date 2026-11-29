"""Robustness to start states: a checkpoint vs a fixed opponent from NORMAL starts vs SYNTHETIC random mid/end-game starts
(game6x.randomize_state: random positions/headings/ammo/powers/pens, killing-map clocks + scores, flag carriers).

usage: MAP6=2 SIM6=x python -m train.eval_starts CKPT --opp ace:1.0 [--episodes 40] [--procs 10]
prints: per start type W/D/L, points per game (ours / theirs) using tournament scoring (kills; flag capture = 2)
"""
import argparse, multiprocessing as mp, os


def worker(args):
    ck, opp, lvl, mode, n, seed = args
    os.environ["START_MIX"] = "1,0,0" if mode == "normal" else "0,0,1"
    import torch
    from sim.team_env import TeamEnv
    import sim.game6x as gx
    from train.ppo_team import Net, KEYS, load_actor
    torch.set_num_threads(1)
    net = Net(); load_actor(net, torch.load(ck, map_location="cpu")["net"]); net.eval()
    env = TeamEnv(seed=seed, randomize=(mode != "normal")); out = []
    for ep in range(n):
        o = env.reset(opp, lvl, side=ep % 2); s = env.side; g = env.g; sc0 = list(g.score); d = False
        while not d:
            with torch.no_grad(): p = torch.sigmoid(net.logits({k: torch.as_tensor(o[k]).unsqueeze(0) for k in KEYS}))[0]
            o, r, d, info = env.step((torch.rand(3) < p).numpy())
        if gx.FLAG: us, them = (2 if g.winner == s else 0), (2 if g.winner == 1 - s else 0)
        else: us, them = g.score[s] - sc0[s], g.score[1 - s] - sc0[1 - s]     # points scored in this (remaining) game
        out.append((info["result"], us, them))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ck"); ap.add_argument("--opp", default="ace:1.0")
    ap.add_argument("--episodes", type=int, default=40); ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args(); opp, lvl = a.opp.split(":"); lvl = float(lvl); per = max(1, a.episodes // a.procs)
    with mp.get_context("fork").Pool(a.procs) as p:
        for mode in ("normal", "random"):
            r = sum(p.map(worker, [(a.ck, opp, lvl, mode, per, 700 + i) for i in range(a.procs)]), [])
            W = sum(x[0] == 1 for x in r); L = sum(x[0] == -1 for x in r); n = len(r)
            print(f"MAP {os.environ.get('MAP6')} {os.path.basename(a.ck)} vs {a.opp} {mode:6s} starts: W/D/L {W}/{n - W - L}/{L}  "
                  f"points/game {sum(x[1] for x in r) / n:.2f} vs {sum(x[2] for x in r) / n:.2f}  (n={n})", flush=True)


if __name__ == "__main__":
    main()
