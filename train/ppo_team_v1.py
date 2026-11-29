"""PPO for the 6P team game: one policy drives all 3 own tanks (sim/team_env.py). See docs/TRAINING_PLAN.md.

Network: per-tank actor with shared weights (entity encoders + masked mean/max pooling + team context) -> 1 Bernoulli logit
per own tank; centralised critic on privileged state. Joint log-prob = sum over alive own tanks.
Curriculum (automatic gates): P0 targets -> P1 easy -> P2 medium + self-play pool -> P3 hard + league.

  python -m train.ppo_team --name t1 --workers 14 --envs-per-worker 8            # local
  python -m train.ppo_team --name t1 --workers 180 --envs-per-worker 8 --device cpu   # AWS
Outputs runs/<name>/: log.csv, ckpt_latest.pt, ckpt_<n>.pt, pool/*.pt, episodes.jsonl (sampled)
"""
from __future__ import annotations

import argparse, csv, json, math, multiprocessing as mp, os, time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn

from sim.team_env import D_ENE, D_MATE, D_PRIV, D_SELF, D_SH, K_SHELL, ObsBuilder, TeamEnv

KEYS = ("self", "ene", "mate", "shell", "alive", "priv")


# ============================================================================ network
def pool(x, m):
    """x (N, E, H), m (N, E) -> (N, 2H) masked mean + max."""
    mm = m.unsqueeze(-1); cnt = mm.sum(1).clamp(min=1.0)
    mean = (x * mm).sum(1) / cnt
    mx = torch.where(mm > 0, x, torch.full_like(x, -1e4)).max(1).values
    mx = torch.where(cnt > 0.5, mx, torch.zeros_like(mx))      # no entity -> zeros
    mx = torch.where(m.sum(1, keepdim=True) > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], -1)


class Net(nn.Module):
    def __init__(self, hid=256):
        super().__init__()
        act = nn.ReLU
        self.f_self = nn.Sequential(nn.Linear(D_SELF, 128), act())
        self.f_ene = nn.Sequential(nn.Linear(D_ENE + D_SELF, 128), act(), nn.Linear(128, 96), act())   # enemy features see own state too
        self.f_mate = nn.Sequential(nn.Linear(D_MATE, 48), act())
        self.f_sh = nn.Sequential(nn.Linear(D_SH, 48), act())
        self.trunk = nn.Sequential(nn.Linear(128 + 192 + 96 + 96, hid), act(), nn.Linear(hid, hid), act())
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), act(), nn.Linear(hid, 1))
        self.critic = nn.Sequential(nn.Linear(D_PRIV + 3 * D_SELF + 9 * D_ENE, 512), act(), nn.Linear(512, 256), act(), nn.Linear(256, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.orthogonal_(m.weight, math.sqrt(2)); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head[-1].weight, 0.01); nn.init.constant_(self.head[-1].bias, -2.0)   # start: mostly released (spin)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def logits(self, o):
        S, E, M, H, A = o["self"], o["ene"], o["mate"], o["shell"], o["alive"]
        B = S.shape[0]; s = S.reshape(B * 3, D_SELF)
        e_in = torch.cat([E.reshape(B * 3, 3, D_ENE), s.unsqueeze(1).expand(-1, 3, -1)], -1)
        pe = pool(self.f_ene(e_in), (E.reshape(B * 3, 3, D_ENE)[..., 0] > 0).float())
        pm = pool(self.f_mate(M.reshape(B * 3, 2, D_MATE)), M.reshape(B * 3, 2, D_MATE)[..., 0])
        ps = pool(self.f_sh(H.reshape(B * 3, K_SHELL, D_SH)), H.reshape(B * 3, K_SHELL, D_SH)[..., 0])
        h = self.trunk(torch.cat([self.f_self(s), pe, pm, ps], -1)).reshape(B, 3, -1)
        am = A.unsqueeze(-1); team = (h * am).sum(1, keepdim=True) / am.sum(1, keepdim=True).clamp(min=1.0)
        return self.head(torch.cat([h, team.expand(-1, 3, -1)], -1)).squeeze(-1)         # (B, 3)

    def value(self, o):
        B = o["priv"].shape[0]
        return self.critic(torch.cat([o["priv"], o["self"].reshape(B, -1), o["ene"].reshape(B, -1)], -1)).squeeze(-1)


def to_t(o, dev):
    return {k: torch.as_tensor(o[k], device=dev) for k in KEYS}


# ============================================================================ frozen-policy opponent (self-play)
class PolicyOpp:
    """A frozen copy of the policy driving the other side (no latency queue; observation noise on)."""
    def __init__(self, net, g, side, rng):
        self.net, self.g, self.side = net, g, side; self.ob = ObsBuilder(side, rng, noise=True); self.held = (False, False, False)

    def act(self):
        o = self.ob.build(self.g, [], 3, self.held)
        with torch.no_grad():
            lg = self.net.logits({k: torch.as_tensor(o[k]).unsqueeze(0) for k in ("self", "ene", "mate", "shell", "alive")})[0]
        a = (torch.rand(3) < torch.sigmoid(lg)).tolist(); self.held = tuple(a); return a


# ============================================================================ curriculum
PHASES = {
    # kind, level range, weight
    0: [("idle", (0.0, 0.0), 0.6), ("random", (0.0, 0.3), 0.4)],
    1: [("human", (0.0, 0.4), 0.7), ("ace", (0.0, 0.2), 0.2), ("random", (0.0, 1.0), 0.1)],
    2: [("human", (0.3, 0.8), 0.4), ("ace", "adaptive", 0.3), ("policy", None, 0.3)],
    3: [("ace", "adaptive", 0.3), ("policy", None, 0.5), ("human", (0.2, 0.9), 0.2)],
}
ACE_RANGE = {2: (0.2, 0.6), 3: (0.5, 1.0)}


def sample_opp(rng, spec):
    phase, ace_level, n_pool = spec["phase"], spec["ace_level"], spec["n_pool"]
    items = [it for it in PHASES[phase] if not (it[0] == "policy" and n_pool == 0)]
    w = np.array([it[2] for it in items]); kind, lv, _ = items[rng.choice(len(items), p=w / w.sum())]
    if lv == "adaptive": level = float(np.clip(ace_level + rng.normal(0, 0.05), 0, 1))
    elif lv is None: level = 0.0
    else: level = float(rng.uniform(*lv))
    return kind, level


# ============================================================================ workers
def worker(remote, n_envs, seed):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed); envs = [TeamEnv(seed=seed * 1000 + i) for i in range(n_envs)]
    spec = dict(phase=0, ace_level=0.0, n_pool=0, shot_cost=0.01, pool_p=None); pool_nets = []

    def reset(env):
        env.shot_cost = spec["shot_cost"]
        kind, level = sample_opp(rng, spec)
        if kind == "policy":
            p = spec["pool_p"]; idx = int(rng.choice(len(pool_nets), p=p)) if p is not None else int(rng.integers(len(pool_nets)))
            net = pool_nets[idx]; o = env.reset("policy", float(idx), policy=lambda g, side: PolicyOpp(net, g, side, rng))
        else:
            o = env.reset(kind, level)
        return o

    obs = [reset(e) for e in envs]
    stack = lambda os_: {k: np.stack([o[k] for o in os_]) for k in KEYS}
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            rews = np.zeros(n_envs, np.float32); dones = np.zeros(n_envs, np.float32); infos = []
            for i, e in enumerate(envs):
                o, r, d, info = e.step(data[i]); rews[i] = r; dones[i] = d
                if d: infos.append(info); o = reset(e)
                obs[i] = o
            remote.send((stack(obs), rews, dones, infos))
        elif cmd == "obs": remote.send(stack(obs))
        elif cmd == "spec": spec.update(data)
        elif cmd == "pool":
            pool_nets = []
            for sd in data:
                n = Net(); n.load_state_dict(sd); n.eval(); pool_nets.append(n)
        elif cmd == "close": remote.close(); return


class VecEnv:
    def __init__(self, n_workers, n_envs, seed):
        ctx = mp.get_context("fork"); self.remotes, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe(); p = ctx.Process(target=worker, args=(b, n_envs, seed * 10000 + w), daemon=True); p.start()
            self.remotes.append(a); self.procs.append(p)
        self.n = n_workers * n_envs; self.k = n_envs

    def obs(self):
        for r in self.remotes: r.send(("obs", None))
        return cat([r.recv() for r in self.remotes])

    def step(self, actions):
        for i, r in enumerate(self.remotes): r.send(("step", actions[i * self.k:(i + 1) * self.k]))
        res = [r.recv() for r in self.remotes]
        return cat([x[0] for x in res]), np.concatenate([x[1] for x in res]), np.concatenate([x[2] for x in res]), [i for x in res for i in x[3]]

    def broadcast(self, cmd, data):
        for r in self.remotes: r.send((cmd, data))

    def close(self):
        self.broadcast("close", None)


def cat(dicts):
    return {k: np.concatenate([d[k] for d in dicts]) for k in KEYS}


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="t1"); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--steps", type=int, default=128); ap.add_argument("--total", type=float, default=2e9)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--gamma", type=float, default=0.997); ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--minibatch", type=int, default=8192); ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01); ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase", type=int, default=0, help="start phase"); ap.add_argument("--resume", default=None)
    ap.add_argument("--pool-every", type=float, default=2e6, help="env steps between self-play snapshots")
    ap.add_argument("--max-hours", type=float, default=1e9)
    a = ap.parse_args()
    out = f"runs/{a.name}"; os.makedirs(f"{out}/pool", exist_ok=True)
    torch.manual_seed(a.seed); dev = torch.device(a.device)
    if a.device == "cpu": torch.set_num_threads(max(1, min(32, os.cpu_count() - a.workers)))
    net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    steps_done, phase, ace_level, pool_sds, upd = 0, a.phase, ACE_RANGE.get(a.phase, (0, 0))[0], [], 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev); net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
        steps_done, phase, ace_level, upd = ck["steps"], ck["phase"], ck["ace_level"], ck["upd"]
        pool_sds = [torch.load(f"{out}/pool/{f}", map_location="cpu") for f in sorted(os.listdir(f"{out}/pool"))]
    venv = VecEnv(a.workers, a.envs_per_worker, a.seed); N, T = venv.n, a.steps
    hist = defaultdict(lambda: deque(maxlen=600))            # recent episode infos per opponent bucket
    last_pool = steps_done; phase_start = time.time(); t_start = time.time()

    def shot_cost():
        return 0.01 if phase <= 1 else (0.005 if phase == 2 else 0.0)

    def push_spec():
        n_pool = len(pool_sds); pp = None
        if n_pool and phase >= 3:                                   # prioritised: opponents we beat least are sampled more
            wr = np.array([np.mean([i["result"] == 1 for i in hist[f"policy{j}"]]) if hist[f"policy{j}"] else 0.5 for j in range(n_pool)])
            w = (1 - wr) ** 2 + 0.05; w[-1] += w.sum() * 0.25; pp = (w / w.sum()).tolist()     # latest gets ~20%
        venv.broadcast("spec", dict(phase=phase, ace_level=ace_level, n_pool=n_pool, shot_cost=shot_cost(), pool_p=pp))

    if pool_sds: venv.broadcast("pool", pool_sds[-12:]); pool_sds = pool_sds[-12:]
    push_spec()
    logf = open(f"{out}/log.csv", "a", newline=""); log = csv.writer(logf)
    if os.path.getsize(f"{out}/log.csv") == 0:
        log.writerow(["upd", "steps", "hours", "sps", "phase", "ace_level", "pool", "eps", "win", "draw", "loss", "kills_per_shot", "kills", "deaths",
                      "len", "win_idle", "win_random", "win_human", "win_ace", "win_policy", "ent", "pg", "vf", "kl", "clipfrac"])
    epf = open(f"{out}/episodes.jsonl", "a")
    obs = venv.obs()
    buf = {k: np.zeros((T, N) + obs[k].shape[1:], np.float32) for k in KEYS}
    A_ = np.zeros((T, N, 3), np.float32); LP = np.zeros((T, N), np.float32); V = np.zeros((T + 1, N), np.float32)
    R_ = np.zeros((T, N), np.float32); D_ = np.zeros((T, N), np.float32)
    while steps_done < a.total and (time.time() - t_start) / 3600 < a.max_hours:
        t0 = time.time(); infos = []
        net.eval()
        for t in range(T):
            for k in KEYS: buf[k][t] = obs[k]
            with torch.no_grad():
                o = to_t(obs, dev); lg = net.logits(o); v = net.value(o); p = torch.sigmoid(lg)
                act = (torch.rand_like(p) < p).float(); al = o["alive"]
                lp = ((act * torch.log(p + 1e-8) + (1 - act) * torch.log(1 - p + 1e-8)) * al).sum(-1)
            A_[t] = act.cpu().numpy(); LP[t] = lp.cpu().numpy(); V[t] = v.cpu().numpy()
            obs, r, d, inf = venv.step(A_[t] > 0.5); R_[t] = r; D_[t] = d; infos += inf
        with torch.no_grad(): V[T] = net.value(to_t(obs, dev)).cpu().numpy()
        # GAE
        adv = np.zeros((T, N), np.float32); last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nd = 1.0 - D_[t]; delta = R_[t] + a.gamma * V[t + 1] * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last
        ret = adv + V[:T]
        steps_done += T * N; roll_s = time.time() - t0
        # PPO update
        net.train(); flat = {k: torch.as_tensor(buf[k].reshape((T * N,) + buf[k].shape[2:]), device=dev) for k in KEYS}
        fa = torch.as_tensor(A_.reshape(-1, 3), device=dev); flp = torch.as_tensor(LP.reshape(-1), device=dev)
        fadv = torch.as_tensor(adv.reshape(-1), device=dev); fret = torch.as_tensor(ret.reshape(-1), device=dev)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8); M = T * N; stats = defaultdict(list)
        for ep in range(a.epochs):
            perm = torch.randperm(M, device=dev)
            for i in range(0, M, a.minibatch):
                idx = perm[i:i + a.minibatch]; o = {k: flat[k][idx] for k in KEYS}
                lg = net.logits(o); p = torch.sigmoid(lg); al = o["alive"]; act = fa[idx]
                lp = ((act * torch.log(p + 1e-8) + (1 - act) * torch.log(1 - p + 1e-8)) * al).sum(-1)
                ratio = torch.exp(lp - flp[idx]); ad = fadv[idx]
                pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                ent = ((-(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8))) * al).sum(-1).mean()
                vl = ((net.value(o) - fret[idx]) ** 2).mean()
                loss = pg + a.vf * vl - a.ent * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                with torch.no_grad():
                    stats["pg"].append(pg.item()); stats["vf"].append(vl.item()); stats["ent"].append(ent.item())
                    stats["kl"].append((flp[idx] - lp).mean().item()); stats["cf"].append(((ratio - 1).abs() > a.clip).float().mean().item())
        upd += 1
        # episode bookkeeping + curriculum
        for inf in infos:
            key = inf["opp"] if inf["opp"] != "policy" else f"policy{int(inf['level'])}"
            hist[inf["opp"]].append(inf); hist[key].append(inf); hist["all"].append(inf)
            if np.random.random() < 0.05: epf.write(json.dumps({**inf, "upd": upd, "phase": phase}) + "\n")
        allr = list(hist["all"]); wr = lambda k: (np.mean([i["result"] == 1 for i in hist[k]]) if len(hist[k]) >= 20 else float("nan"))
        shots = sum(i["shots"] for i in allr); kps = sum(i["kills"] for i in allr) / max(shots, 1)
        changed = False
        if phase == 0 and len(hist["idle"]) >= 300 and wr("idle") >= 0.9 and kps >= 0.25: phase, changed = 1, True
        elif phase == 1 and len(allr) >= 500 and wr("all") >= 0.8: phase, changed = 2, True
        elif phase == 2:
            hum8 = [i for i in hist["human"] if i["level"] >= 0.7]; ac = [i for i in hist["ace"] if i["level"] >= 0.55]
            if len(hum8) >= 100 and len(ac) >= 100 and np.mean([i["result"] == 1 for i in hum8]) >= 0.7 and np.mean([i["result"] == 1 for i in ac]) >= 0.5:
                phase, changed = 3, True
        if changed:
            ace_level = ACE_RANGE.get(phase, (0, 0))[0]; hist.clear(); print(f"=== PHASE {phase} at {steps_done / 1e6:.1f}M steps", flush=True)
        if phase >= 2 and len(hist["ace"]) >= 60:                    # adaptive Ace level
            w_ace = np.mean([i["result"] == 1 for i in list(hist["ace"])[-60:]]); lo, hi = ACE_RANGE[phase]
            if w_ace > 0.65: ace_level = min(hi, ace_level + 0.05)
            elif w_ace < 0.40: ace_level = max(lo, ace_level - 0.05)
        if phase >= 2 and steps_done - last_pool >= a.pool_every:
            sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}; pool_sds.append(sd); pool_sds = pool_sds[-12:]
            torch.save(sd, f"{out}/pool/p{steps_done // 1_000_000:06d}.pt"); venv.broadcast("pool", pool_sds); last_pool = steps_done
        push_spec()
        # log
        hours = (time.time() - t_start) / 3600; sps = T * N / (time.time() - t0)
        res = [i["result"] for i in allr]
        row = [upd, steps_done, round(hours, 3), round(sps), phase, round(ace_level, 2), len(pool_sds), len(infos),
               round(np.mean([r == 1 for r in res]), 3) if res else "", round(np.mean([r == 0 for r in res]), 3) if res else "",
               round(np.mean([r == -1 for r in res]), 3) if res else "", round(kps, 4),
               round(np.mean([i["kills"] for i in allr]), 2) if allr else "", round(np.mean([i["deaths"] for i in allr]), 2) if allr else "",
               round(np.mean([i["length"] for i in allr]), 1) if allr else ""] + \
              [round(wr(k), 3) for k in ("idle", "random", "human", "ace", "policy")] + \
              [round(np.mean(stats[k]), 4) for k in ("ent", "pg", "vf", "kl", "cf")]
        log.writerow(row); logf.flush()
        if upd % 5 == 1:
            print(f"upd {upd} {steps_done / 1e6:.1f}M sps {sps:.0f} (roll {roll_s:.1f}s) phase {phase} ace {ace_level:.2f} win {row[8]} draw {row[9]} "
                  f"k/shot {kps:.3f} kills {row[12]} deaths {row[13]} ent {row[20]} kl {row[23]}", flush=True)
        if upd % 20 == 0 or changed:
            ck = dict(net=net.state_dict(), opt=opt.state_dict(), steps=steps_done, phase=phase, ace_level=ace_level, upd=upd, args=vars(a))
            torch.save(ck, f"{out}/ckpt_latest.pt")
            if upd % 200 == 0 or changed: torch.save(ck, f"{out}/ckpt_{upd:05d}_p{phase}.pt")
    venv.close()


if __name__ == "__main__":
    main()
