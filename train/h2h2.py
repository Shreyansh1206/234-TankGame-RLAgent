"""Fair head-to-head between two checkpoints of ANY kind (feed-forward or recurrent NetR), each optionally with the
inescapable-shot aim assist, on the exact engine. Both sides use the same delay queue + jitter (PolicyOpp machinery).

usage: SIM6=x python -m train.h2h2 A.pt B.pt [--aim-a] [--aim-b] [--episodes 200] [--procs 12] [--start-mix 1,0,0]
"""
import argparse, multiprocessing as mp, os
os.environ.setdefault("SIM6", "x")
import numpy as np
import torch

import train.ppo_team as pt
from sim.team_env import TeamEnv


def load(path):
    sd = torch.load(path, map_location="cpu"); sd = sd.get("net", sd)
    net = pt.NetR() if any(k.startswith("gru.") for k in sd) else pt.NetFF()
    pt.load_actor(net, sd); net.eval(); return net


class AimOpp(pt.PolicyOpp):
    """PolicyOpp (delay queue + jitter, recurrent-aware) with an optional aim assist OR-ed into its presses."""
    def __init__(self, net, g, side, rng, aim, veto=False):
        super().__init__(net, g, side, rng); self.aim = aim; self.veto = veto

    def act(self):
        o = self.ob.build(self.g, list(self.q), self.delay, self.applied)
        with torch.no_grad():
            ot = {k: torch.as_tensor(o[k]).unsqueeze(0) for k in pt.AKEYS}
            if hasattr(self.net, "logits_r"):
                if getattr(self, "h", None) is None: self.h = torch.zeros(1, 3, self.net.hid)
                lg, self.h = self.net.logits_r(ot, self.h); lg = lg[0]
            else: lg = self.net.logits(ot)[0]
        a = [bool(x) for x in (torch.rand(3) < torch.sigmoid(lg))]
        if self.aim:
            from sim.aimassist import certain_hits
            a = [x or y for x, y in zip(a, certain_hits(self.g, self.side, lat=self.delay))]
        if self.veto:
            from sim.safety import veto
            a, _ = veto(self.g, self.side, a, lat=self.delay)
        self.q.append(tuple(a)); nxt = self.q.popleft()
        if self.jitter:
            nxt = tuple(prev if (cur != prev and self.rng.random() < 0.5) else cur for cur, prev in zip(nxt, self.applied))
        self.applied = nxt; return list(self.applied)


def run(args):
    pa, pb, aim_a, aim_b, n, seed, veto_a = args
    torch.set_num_threads(1); A, B = load(pa), load(pb); rng = np.random.default_rng(seed)
    env = TeamEnv(seed=seed); res = []
    for ep in range(n):
        side_a = ep % 2
        # side A is ALSO driven as an opponent object so both sides get identical treatment; the env's own player is idle
        env.reset("idle", 0.0, side=1 - side_a)
        g = env.g; oa = AimOpp(A, g, side_a, rng, aim_a, veto_a); ob = AimOpp(B, g, 1 - side_a, rng, aim_b)
        st = [0, 0, 0, 0]                                    # side A: alive tank-steps, held, empty, shots
        while not g.over:
            acts = [False] * 6; ra, rb = oa.act(), ob.act()
            for j in range(3): acts[3 * side_a + j] = ra[j]; acts[3 * (1 - side_a) + j] = rb[j]
            am = [k.ammo for k in g.tanks]
            g.step(acts)
            for j in range(3):
                k = g.tanks[3 * side_a + j]
                if k.alive: st[0] += 1; st[1] += k.pressed; st[2] += (k.ammo <= 0 and k.state != 3)
                if k.ammo < am[3 * side_a + j]: st[3] += 1
        res.append((1 if g.winner == side_a else (-1 if g.winner is not None else 0), g.score[side_a], g.score[1 - side_a], *st))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--aim-a", action="store_true")
    ap.add_argument("--aim-b", action="store_true"); ap.add_argument("--veto-a", action="store_true"); ap.add_argument("--seed", type=int, default=100); ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--procs", type=int, default=12)
    x = ap.parse_args(); per = max(1, x.episodes // x.procs)
    with mp.get_context("fork").Pool(x.procs) as p:
        rows = sum(p.map(run, [(x.a, x.b, x.aim_a, x.aim_b, per, x.seed + i, x.veto_a) for i in range(x.procs)]), [])
    r = np.array([t[0] for t in rows]); ka = np.mean([t[1] for t in rows]); kb = np.mean([t[2] for t in rows])
    tot = np.sum([t[3:] for t in rows], axis=0); drive = tot[1] / max(tot[0], 1); empty = tot[2] / max(tot[0], 1); shots = tot[3] / len(rows)
    print(f"{os.path.basename(x.a)}{'+aim' if x.aim_a else ''}{'+veto' if x.veto_a else ''} vs {os.path.basename(x.b)}{'+aim' if x.aim_b else ''}: "
          f"win {np.mean(r == 1):.2f} draw {np.mean(r == 0):.2f} loss {np.mean(r == -1):.2f}  kills/game {ka:.2f} vs {kb:.2f}  A: drive {drive:.2f} empty {empty:.2f} shots/game {shots:.1f}  (n={len(r)})")


if __name__ == "__main__":
    main()
