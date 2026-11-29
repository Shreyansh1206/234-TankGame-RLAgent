"""Flag-map evaluation of one checkpoint vs fixed opponents (scripted FlagBot, Ace) on maps 3/4/5, exact engine,
no random start states. The observation layout (FLAG_NAV) is chosen from the checkpoint width, so every checkpoint
is measured against the same opponents (cross-layout head-to-head is not possible in one process).

usage: python -m train.eval_flag CKPT [--maps 3,4,5] [--episodes 32] [--procs 12] [--opps flagbot:1.0,ace:1.0]
prints per map/opponent: W/D/L, captures-for points (+2 per win), mean game length, bump share
"""
import argparse, json, multiprocessing as mp, os, subprocess, sys


def worker(args):
    ck, m, opp, lvl, n, seed = args
    import torch, numpy as np
    from sim.team_env import TeamEnv
    from train.ppo_team import Net, KEYS, load_actor
    torch.set_num_threads(1)
    net = Net(); load_actor(net, torch.load(ck, map_location="cpu")["net"]); net.eval()
    env = TeamEnv(seed=seed, randomize=False); out = []
    for ep in range(n):
        o = env.reset(opp, lvl, side=ep % 2); d = False
        while not d:
            with torch.no_grad(): p = torch.sigmoid(net.logits({k: torch.as_tensor(o[k]).unsqueeze(0) for k in KEYS}))[0]
            o, r, d, info = env.step((torch.rand(3) < p).numpy())
        out.append((info["result"], env.g.t, info.get("bump", 0)))
    return out


def run_map(ck, m, opps, episodes, procs):
    import torch
    w = torch.load(ck, map_location="cpu")["net"]["f_self.0.weight"].shape[1]
    env = dict(os.environ, MAP6=m, SIM6="x", FLAG_NAV="0" if w == 68 else "1", BUMP_PEN="0.001")
    code = (f"import json,sys; sys.path.insert(0,'.'); from train.eval_flag import worker; import multiprocessing as mp\n"
            f"opps={opps!r}; per=max(1,{episodes}//{procs}); res={{}}\n"
            f"with mp.get_context('fork').Pool({procs}) as p:\n"
            f"  for o,l in opps:\n"
            f"    r=sum(p.map(worker,[({ck!r},{m!r},o,l,per,500+i) for i in range({procs})]),[]); res[f'{{o}}:{{l}}']=r\n"
            f"print('JSON'+json.dumps(res))")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("JSON")]
    if not line: raise RuntimeError(out.stderr[-2000:])
    return json.loads(line[0][4:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ck"); ap.add_argument("--maps", default="3,4,5")
    ap.add_argument("--episodes", type=int, default=32); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--opps", default="flagbot:1.0,ace:1.0")
    a = ap.parse_args(); opps = [(x.split(":")[0], float(x.split(":")[1])) for x in a.opps.split(",")]
    tot = 0.0
    for m in a.maps.split(","):
        res = run_map(a.ck, m, opps, a.episodes, a.procs)
        for k, r in res.items():
            W = sum(1 for x in r if x[0] == 1); D = sum(1 for x in r if x[0] == 0); L = len(r) - W - D
            tl = sum(x[1] for x in r) / len(r); pts = 2 * (W - L) / len(r); tot += pts
            print(f"{os.path.basename(a.ck)} map{m} vs {k:12s} W/D/L {W:3d}/{D:3d}/{L:3d}  net pts/game {pts:+.2f}  len {tl:5.1f}s  bump {sum(x[2] for x in r)/len(r):.0f}", flush=True)
    print(f"TOTAL net points/game (sum over maps x opps): {tot:+.2f}")


if __name__ == "__main__":
    main()
