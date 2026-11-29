"""PPO with self-play for the multiplayer Tanks arena.

Workers (processes) each run several MPTanksEnv copies. Opponents in every round are sampled per
tank from: scripted human-like / random / spam bots, the latest policy, or older policy snapshots
(the "pool"). Frozen policies run inside the workers as numpy MLPs.

  python -m train.ppo_mp --name run1                  # stage A: scripted opponents only
  python -m train.ppo_mp --name run1 --selfplay-at 0.55   # switch on self-play once win-rate vs scripted >= 0.55

Outputs in runs/<name>/: log.csv, ckpt_*.pt, pool/*.npz (numpy actors), latest.npz.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from sim.mp_env import OBS_DIM, MPTanksEnv, PolicyBot, scripted_opponents


# ---------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hid=256):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        def mlp(out):
            return nn.Sequential(nn.Linear(obs_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, out))
        self.actor, self.critic = mlp(2), mlp(1)
        for m in list(self.actor) + list(self.critic):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def norm(self, x):
        return torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10, 10)

    def forward(self, x):
        x = self.norm(x)
        return self.actor(x), self.critic(x).squeeze(-1)

    @torch.no_grad()
    def update_norm(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.obs_mean
        tot = self.obs_count + bc
        self.obs_mean += d * bc / tot
        self.obs_var.copy_((self.obs_var * self.obs_count + bv * bc + d ** 2 * self.obs_count * bc / tot) / tot)
        self.obs_count.copy_(tot)

    def export(self) -> dict:
        w = {"obs_mean": self.obs_mean.cpu().numpy(), "obs_var": self.obs_var.cpu().numpy()}
        lins = [m for m in self.actor if isinstance(m, nn.Linear)]
        for i, m in enumerate(lins):
            w[f"W{i}"] = m.weight.detach().cpu().numpy().astype(np.float64)
            w[f"b{i}"] = m.bias.detach().cpu().numpy().astype(np.float64)
        return w


# ---------------------------------------------------------------------------- workers
class OpponentMixer:
    """Per-tank opponent sampling; weights are pushed from the learner."""

    def __init__(self):
        self.latest = None
        self.pool: list[dict] = []
        self.p = dict(scripted=1.0, latest=0.0, pool=0.0)

    def __call__(self, rng, colors):
        bots = scripted_opponents(rng, colors)
        kinds = list(self.p)
        probs = np.array([self.p[k] for k in kinds], float)
        if self.latest is None:
            return bots
        for c in colors:
            k = rng.choice(kinds, p=probs / probs.sum())
            if k == "latest":
                bots[c] = PolicyBot(c, self.latest, rng)
            elif k == "pool" and self.pool:
                bots[c] = PolicyBot(c, self.pool[int(rng.integers(len(self.pool)))], rng)
        return bots

    def tag(self, bots) -> str:
        return "scripted" if all(not isinstance(b, PolicyBot) for b in bots.values()) else "mixed"


def worker(remote, n_envs, seed, env_kw):
    torch.set_num_threads(1)
    mixer = OpponentMixer()
    envs = [MPTanksEnv(opponent_fn=mixer, seed=seed * 1000 + i, **env_kw) for i in range(n_envs)]
    obs = np.stack([e.reset()[0] for e in envs])
    tags = [mixer.tag(e.opps) for e in envs]
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            rews = np.zeros(n_envs, np.float32)
            dones = np.zeros(n_envs, np.float32)
            infos = []
            for i, (e, a) in enumerate(zip(envs, data)):
                o, r, term, trunc, info = e.step(int(a))
                rews[i], dones[i] = r, float(term or trunc)
                if term or trunc:
                    info["opp"] = tags[i]
                    infos.append(info)
                    o, _ = e.reset()
                    tags[i] = mixer.tag(e.opps)
                obs[i] = o
            remote.send((obs.copy(), rews, dones, infos))
        elif cmd == "weights":
            latest, pool_add, probs = data
            mixer.latest = latest
            if pool_add is not None:
                mixer.pool.append(pool_add)
                mixer.pool = mixer.pool[-30:]
            if probs is not None:
                mixer.p = probs
            remote.send(True)
        elif cmd == "obs":
            remote.send(obs.copy())
        elif cmd == "close":
            remote.close()
            return


class VecEnv:
    def __init__(self, n_workers, envs_per_worker, seed, env_kw):
        ctx = mp.get_context("fork")
        self.remotes, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=worker, args=(b, envs_per_worker, seed + w, env_kw), daemon=True)
            pr.start()
            self.remotes.append(a)
            self.procs.append(pr)
        self.k = envs_per_worker
        self.n = n_workers * envs_per_worker

    def obs(self):
        for r in self.remotes:
            r.send(("obs", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step(self, actions):
        for i, r in enumerate(self.remotes):
            r.send(("step", actions[i * self.k:(i + 1) * self.k]))
        res = [r.recv() for r in self.remotes]
        obs = np.concatenate([x[0] for x in res])
        rew = np.concatenate([x[1] for x in res])
        done = np.concatenate([x[2] for x in res])
        infos = [i for x in res for i in x[3]]
        return obs, rew, done, infos

    def push_weights(self, latest, pool_add=None, probs=None):
        for r in self.remotes:
            r.send(("weights", (latest, pool_add, probs)))
        for r in self.remotes:
            r.recv()

    def close(self):
        for r in self.remotes:
            r.send(("close", None))


# ---------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run1")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--steps", type=int, default=128, help="rollout length per env")
    ap.add_argument("--total", type=float, default=200e6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--delay", type=int, nargs=2, default=[2, 2], help="min/max action delay (ticks)")
    ap.add_argument("--kill-reward", type=float, default=0.2)
    ap.add_argument("--selfplay-at", type=float, default=0.55, help="win-rate vs scripted that enables self-play")
    ap.add_argument("--pool-every", type=int, default=20, help="updates between pool snapshots")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = os.path.join("runs", a.name)
    os.makedirs(os.path.join(out, "pool"), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    start_update, selfplay = 0, False
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start_update, selfplay = ck["update"], ck.get("selfplay", False)

    env_kw = dict(delay=tuple(a.delay), reward_kill=a.kill_reward)
    venv = VecEnv(a.workers, a.envs_per_worker, a.seed * 100, env_kw)
    N, T = venv.n, a.steps
    sp_probs = dict(scripted=0.4, latest=0.35, pool=0.25)
    venv.push_weights(net.export(), probs=sp_probs if selfplay else None)

    obs_b = torch.zeros(T, N, OBS_DIM, device=dev)
    act_b = torch.zeros(T, N, device=dev)
    logp_b = torch.zeros(T, N, device=dev)
    rew_b = torch.zeros(T, N, device=dev)
    done_b = torch.zeros(T, N, device=dev)
    val_b = torch.zeros(T, N, device=dev)

    obs = torch.tensor(venv.obs(), device=dev)
    done = torch.zeros(N, device=dev)
    ep_hist = {"scripted": deque(maxlen=400), "mixed": deque(maxlen=400)}
    n_updates = int(a.total // (N * T))
    logf = open(os.path.join(out, "log.csv"), "a", newline="")
    log = csv.writer(logf)
    if start_update == 0:
        log.writerow(["update", "steps", "sps", "selfplay", "win_scripted", "outcome_scripted", "kills_scripted",
                      "len_scripted", "win_mixed", "n_eps", "pg_loss", "v_loss", "entropy", "approx_kl", "press_rate"])
    t0, steps0 = time.time(), start_update * N * T

    for update in range(start_update, n_updates):
        frac = 1.0 - update / n_updates
        for g in opt.param_groups:
            g["lr"] = a.lr * max(frac, 0.05)
        # ---------------- rollout
        for t in range(T):
            obs_b[t], done_b[t] = obs, done
            with torch.no_grad():
                logits, v = net(obs)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
            act_b[t], logp_b[t], val_b[t] = act, dist.log_prob(act), v
            o, r, d, infos = venv.step(act.cpu().numpy())
            rew_b[t] = torch.tensor(r, device=dev)
            obs, done = torch.tensor(o, device=dev), torch.tensor(d, device=dev)
            for inf in infos:
                ep_hist[inf["opp"]].append((inf["outcome"], inf["kills"], inf["length"]))
        # ---------------- GAE
        with torch.no_grad():
            _, next_v = net(obs)
            adv = torch.zeros_like(rew_b)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else val_b[t + 1]
                nd = done if t == T - 1 else done_b[t + 1]
                delta = rew_b[t] + a.gamma * nv * (1 - nd) - val_b[t]
                last = delta + a.gamma * a.lam * (1 - nd) * last
                adv[t] = last
            ret = adv + val_b
        # ---------------- PPO update
        b_obs, b_act, b_logp = obs_b.reshape(-1, OBS_DIM), act_b.reshape(-1), logp_b.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_b.reshape(-1)
        B = b_obs.shape[0]
        stats = []
        for ep in range(a.epochs):
            perm = torch.randperm(B, device=dev)
            for s in range(0, B, a.minibatch):
                idx = perm[s:s + a.minibatch]
                logits, v = net(b_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(b_act[idx])
                ratio = torch.exp(lp - b_logp[idx])
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - a.clip, 1 + a.clip)).mean()
                v_clip = b_val[idx] + torch.clamp(v - b_val[idx], -a.clip, a.clip)
                vl = 0.5 * torch.max((v - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + a.vf * vl - a.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - torch.log(ratio)).mean()
                stats.append((pg.item(), vl.item(), ent.item(), kl.item()))
        net.update_norm(b_obs)   # after the update, so rollout and update used the same normalisation
        # ---------------- self-play schedule, weights to workers
        hs = ep_hist["scripted"]
        win_s = float(np.mean([x[0] > 0 for x in hs])) if hs else 0.0
        if not selfplay and len(hs) >= 200 and win_s >= a.selfplay_at:
            selfplay = True
            print(f"*** self-play enabled at update {update} (win vs scripted {win_s:.2f})")
        pool_add = None
        if update % a.pool_every == 0:
            pool_add = net.export()
            np.savez(os.path.join(out, "pool", f"u{update:05d}.npz"), **pool_add)
        venv.push_weights(net.export(), pool_add, sp_probs if selfplay else dict(scripted=1.0, latest=0.0, pool=0.0))
        # ---------------- logging
        steps = (update + 1) * N * T
        sps = (steps - steps0) / (time.time() - t0)
        hm = ep_hist["mixed"]
        st = np.mean(stats, 0)
        row = [update, steps, int(sps), int(selfplay), round(win_s, 3),
               round(float(np.mean([x[0] for x in hs])), 3) if hs else 0,
               round(float(np.mean([x[1] for x in hs])), 3) if hs else 0,
               round(float(np.mean([x[2] for x in hs])), 1) if hs else 0,
               round(float(np.mean([x[0] > 0 for x in hm])), 3) if hm else 0,
               len(hs) + len(hm), *[round(float(x), 4) for x in st], round(float(act_b.mean()), 3)]
        log.writerow(row)
        logf.flush()
        if update % 5 == 0:
            print(f"u{update} {steps/1e6:.1f}M sps {sps:.0f} sp={int(selfplay)} win_scr {win_s:.2f} "
                  f"kills {row[6]} len {row[7]} win_mix {row[8]} ent {st[2]:.3f} kl {st[3]:.4f} press {row[-1]}", flush=True)
        if update % 50 == 0 or update == n_updates - 1:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "update": update + 1, "selfplay": selfplay},
                       os.path.join(out, "ckpt.pt"))
            np.savez(os.path.join(out, "latest.npz"), **net.export())
    venv.close()


if __name__ == "__main__":
    main()
