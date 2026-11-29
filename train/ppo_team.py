"""PPO for the 6P team game: one policy drives all 3 own tanks (sim/team_env.py). See docs/TRAINING_PLAN.md.

Network: per-tank actor with shared weights (entity encoders + masked mean/max pooling + team context) -> 1 Bernoulli logit
per own tank; centralised critic on privileged state. Joint log-prob = sum over alive own tanks.
Curriculum (automatic gates): P0 targets -> P1 easy -> P2 medium + self-play pool -> P3 hard + league.

  python -m train.ppo_team --name t1 --workers 14 --envs-per-worker 8            # local
  python -m train.ppo_team --name t1 --workers 180 --envs-per-worker 8 --device cpu   # AWS
Outputs runs/<name>/: log.csv, ckpt_latest.pt, ckpt_<n>.pt, pool/*.pt, episodes.jsonl (sampled)
"""
from __future__ import annotations

import argparse, sys, csv, json, math, multiprocessing as mp, os, time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn

from sim.team_env import D_CR, D_ENE, D_MATE, D_PRIV, D_SELF, D_SH, K_CR, K_SHELL, ObsBuilder, TeamEnv

KEYS = ("self", "ene", "mate", "shell", "crate", "alive", "priv")
AKEYS = ("self", "ene", "mate", "shell", "crate", "alive")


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
        self.f_cr = nn.Sequential(nn.Linear(D_CR, 32), act())
        self.trunk = nn.Sequential(nn.Linear(128 + 192 + 96 + 96 + 64, hid), act(), nn.Linear(hid, hid), act())
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), act(), nn.Linear(hid, 1))
        self.critic = nn.Sequential(nn.Linear(D_PRIV + 3 * D_SELF + 9 * D_ENE, 512), act(), nn.Linear(512, 256), act(), nn.Linear(256, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.orthogonal_(m.weight, math.sqrt(2)); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head[-1].weight, 0.01); nn.init.constant_(self.head[-1].bias, -2.0)   # start: mostly released (spin)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def logits(self, o):
        S, E, M, H, C, A = o["self"], o["ene"], o["mate"], o["shell"], o["crate"], o["alive"]
        B = S.shape[0]; s = S.reshape(B * 3, D_SELF)
        e_in = torch.cat([E.reshape(B * 3, 3, D_ENE), s.unsqueeze(1).expand(-1, 3, -1)], -1)
        pe = pool(self.f_ene(e_in), (E.reshape(B * 3, 3, D_ENE)[..., 0] > 0).float())
        pm = pool(self.f_mate(M.reshape(B * 3, 2, D_MATE)), M.reshape(B * 3, 2, D_MATE)[..., 0])
        ps = pool(self.f_sh(H.reshape(B * 3, K_SHELL, D_SH)), H.reshape(B * 3, K_SHELL, D_SH)[..., 0])
        pc = pool(self.f_cr(C.reshape(B * 3, K_CR, D_CR)), C.reshape(B * 3, K_CR, D_CR)[..., 0])
        h = self.trunk(torch.cat([self.f_self(s), pe, pm, ps, pc], -1)).reshape(B, 3, -1)
        am = A.unsqueeze(-1); team = (h * am).sum(1, keepdim=True) / am.sum(1, keepdim=True).clamp(min=1.0)
        return self.head(torch.cat([h, team.expand(-1, 3, -1)], -1)).squeeze(-1)         # (B, 3)

    def value(self, o):
        B = o["priv"].shape[0]
        return self.critic(torch.cat([o["priv"], o["self"].reshape(B, -1), o["ene"].reshape(B, -1)], -1)).squeeze(-1)



class NetR(Net):
    """Recurrent variant (MEMORY=1): a GRU per own tank on top of the trunk; its output enters the head through a learnable
    gate initialised at 0, so a warm start from a feed-forward checkpoint reproduces it exactly and learns to use memory."""
    MEM_L = 16                                          # truncated-BPTT chunk length (steps)

    def __init__(self, hid=256):
        super().__init__(hid); self.hid = hid
        self.gru = nn.GRUCell(hid, hid); self.mem_gate = nn.Parameter(torch.zeros(1))

    def _trunk(self, o):
        S, E, M, H, C = o["self"], o["ene"], o["mate"], o["shell"], o["crate"]
        B = S.shape[0]; s = S.reshape(B * 3, D_SELF)
        e_in = torch.cat([E.reshape(B * 3, 3, D_ENE), s.unsqueeze(1).expand(-1, 3, -1)], -1)
        pe = pool(self.f_ene(e_in), (E.reshape(B * 3, 3, D_ENE)[..., 0] > 0).float())
        pm = pool(self.f_mate(M.reshape(B * 3, 2, D_MATE)), M.reshape(B * 3, 2, D_MATE)[..., 0])
        ps = pool(self.f_sh(H.reshape(B * 3, K_SHELL, D_SH)), H.reshape(B * 3, K_SHELL, D_SH)[..., 0])
        pc = pool(self.f_cr(C.reshape(B * 3, K_CR, D_CR)), C.reshape(B * 3, K_CR, D_CR)[..., 0])
        return self.trunk(torch.cat([self.f_self(s), pe, pm, ps, pc], -1))          # (B*3, hid)

    def logits_r(self, o, h):
        """h: (B, 3, hid) -> (logits (B, 3), h_new (B, 3, hid))."""
        B = o["self"].shape[0]; x = self._trunk(o)
        hn = self.gru(x, h.reshape(B * 3, self.hid)); z = (x + self.mem_gate * hn).reshape(B, 3, -1)
        am = o["alive"].unsqueeze(-1); team = (z * am).sum(1, keepdim=True) / am.sum(1, keepdim=True).clamp(min=1.0)
        return self.head(torch.cat([z, team.expand(-1, 3, -1)], -1)).squeeze(-1), hn.reshape(B, 3, self.hid)

    def logits(self, o, h=None):                        # stateless call (zero memory) for code paths without a hidden state
        if h is None: h = torch.zeros(o["self"].shape[0], 3, self.hid, device=o["self"].device)
        return self.logits_r(o, h)[0]


MEMORY = os.environ.get("MEMORY") == "1"
NetFF = Net
if MEMORY: Net = NetR

V1_DIMS = dict(D_SELF=45, D_ENE=18)


def load_partial(net, old_sd):
    """Copy an older checkpoint (45-dim self / 18-dim enemy obs, no crate branch) into the current Net. New input columns are
    zero (the old behaviour is reproduced exactly at start); the critic is re-initialised when its input size changed."""
    new = net.state_dict(); copied = []
    for k, v in old_sd.items():
        if k not in new: continue
        t = new[k]
        if t.shape == v.shape: new[k] = v.clone(); copied.append(k); continue
        if k == "f_self.0.weight": t.zero_(); t[:, :v.shape[1]] = v; new[k] = t; copied.append(k)
        elif k == "f_ene.0.weight":                                 # cat(E, S): copy old enemy + old self columns into place
            if v.shape[1] == V1_DIMS["D_ENE"] + V1_DIMS["D_SELF"]: e0, s0 = V1_DIMS["D_ENE"], V1_DIMS["D_SELF"]     # v1 -> v2 layout
            else: e0, s0 = D_ENE, v.shape[1] - D_ENE                                                         # wider self (flag maps)
            t.zero_(); t[:, :e0] = v[:, :e0]; t[:, D_ENE:D_ENE + s0] = v[:, e0:e0 + s0]; new[k] = t; copied.append(k)
        elif k == "trunk.0.weight": t.zero_(); t[:, :v.shape[1]] = v; new[k] = t; copied.append(k)
    net.load_state_dict(new); return copied



def load_actor(net, sd):
    """Load a checkpoint for PLAYING: every tensor whose shape matches; a mismatched critic (training-only) is skipped."""
    own = net.state_dict(); ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in ok and not k.startswith("critic")]
    if missing: raise RuntimeError(f"actor tensors missing/mismatched: {missing[:5]}")
    net.load_state_dict(ok, strict=False); return net

def to_t(o, dev):
    return {k: torch.as_tensor(o[k], device=dev) for k in KEYS}


# ============================================================================ frozen-policy opponent (self-play)
class PolicyOpp:
    """A frozen copy of the policy driving the other side, under the SAME conditions as the learner: its presses go through a
    3-6 tick delay queue and its observation shows the pending presses (otherwise it compensates for latency that is not there)."""
    def __init__(self, net, g, side, rng, delay=None, jitter=True):
        from collections import deque
        self.net, self.g, self.side = net, g, side; self.ob = ObsBuilder(side, rng, noise=True)
        from sim.team_env import MIN_DELAY, DELAY_HI
        self.delay = int(rng.integers(MIN_DELAY, DELAY_HI + 1)) if delay is None else delay
        self.q = deque([(False, False, False)] * self.delay); self.applied = (False, False, False); self.rng = rng
        self.jitter = jitter

    def act(self):
        o = self.ob.build(self.g, list(self.q), self.delay, self.applied)
        with torch.no_grad():
            ot = {k: torch.as_tensor(o[k]).unsqueeze(0) for k in AKEYS}
            if hasattr(self.net, "logits_r"):
                if getattr(self, "h", None) is None: self.h = torch.zeros(1, 3, self.net.hid)
                lg, self.h = self.net.logits_r(ot, self.h); lg = lg[0]
            else: lg = self.net.logits(ot)[0]
        a = tuple(bool(x) for x in (torch.rand(3) < torch.sigmoid(lg)))
        self.q.append(a); nxt = self.q.popleft()
        if self.jitter:                                     # same input-timing jitter as the learner (TeamEnv.step)
            nxt = tuple(prev if (cur != prev and self.rng.random() < 0.5) else cur for cur, prev in zip(nxt, self.applied))
        self.applied = nxt; return list(self.applied)


# ============================================================================ curriculum
PHASES = {
    # kind, level range, weight
    0: [("idle", (0.0, 0.0), 0.6), ("random", (0.0, 0.3), 0.4)],
    1: [("human", (0.0, 0.4), 0.7), ("ace", (0.0, 0.2), 0.2), ("random", (0.0, 1.0), 0.1)],
    2: [("human", (0.3, 0.8), 0.4), ("ace", "adaptive", 0.3), ("policy", None, 0.3)],
    3: [("ace", "adaptive", 0.3), ("policy", None, 0.5), ("human", (0.2, 0.9), 0.2)],
}
ACE_RANGE = {2: (0.2, 0.6), 3: (0.5, 1.0)}


FLAG_PHASE3 = [("flagbot", (0.6, 1.0), 0.35), ("ace", "adaptive", 0.15), ("policy", None, 0.4), ("human", (0.2, 0.9), 0.1)]


def sample_opp(rng, spec):
    phase, ace_level, n_pool = spec["phase"], spec["ace_level"], spec["n_pool"]
    from sim.team_env import FLAG_MODE
    table = FLAG_PHASE3 if (FLAG_MODE and phase >= 3 and os.environ.get("FLAGBOT_OPP", "1") == "1") else PHASES[phase]
    if os.environ.get("OPP_POLICY_ONLY") == "1" and n_pool > 0: table = [("policy", None, 1.0)]    # exploiter: frozen pool only
    items = [it for it in table if not (it[0] == "policy" and n_pool == 0)]
    w = np.array([it[2] for it in items]); kind, lv, _ = items[rng.choice(len(items), p=w / w.sum())]
    if lv == "adaptive": level = float(np.clip(ace_level + rng.normal(0, 0.05), 0, 1))
    elif lv is None: level = 0.0
    else: level = float(rng.uniform(*lv))
    return kind, level


# ============================================================================ workers (decentralised inference, shared-memory rollouts)
def worker(remote, n_envs, seed, w, buf, shnet, T):
    try: _worker(remote, n_envs, seed, w, buf, shnet, T)
    except Exception:
        import traceback; traceback.print_exc(); sys.stderr.flush(); raise


def _worker(remote, n_envs, seed, w, buf, shnet, T):
    torch.set_num_threads(1); torch.manual_seed(seed)
    rng = np.random.default_rng(seed); envs = [TeamEnv(seed=seed * 1000 + i) for i in range(n_envs)]
    spec = dict(phase=0, ace_level=0.0, n_pool=0, shot_cost=0.01, pool_p=None); pool_nets = []
    sl = slice(w * n_envs, (w + 1) * n_envs)

    def reset(env):
        env.shot_cost = spec["shot_cost"]
        kind, level = sample_opp(rng, spec)
        if kind == "policy":
            p = spec["pool_p"]; idx = int(rng.choice(len(pool_nets), p=p)) if p is not None else int(rng.integers(len(pool_nets)))
            net = pool_nets[idx]; return env.reset("policy", float(idx), policy=lambda g, side: PolicyOpp(net, g, side, rng))
        return env.reset(kind, level)

    obs = [reset(e) for e in envs]
    hst = torch.zeros(n_envs, 3, shnet.hid) if MEMORY else None
    while True:
        cmd, data = remote.recv()
        if cmd == "rollout":
            infos = []
            for t in range(T):
                st = {k: torch.as_tensor(np.stack([o[k] for o in obs])) for k in KEYS}
                for k in KEYS: buf[k][t, sl] = st[k]
                if MEMORY and t % NetR.MEM_L == 0: buf["h0"][t // NetR.MEM_L, sl] = hst
                with torch.no_grad():
                    if MEMORY: lg, hst = shnet.logits_r(st, hst); p = torch.sigmoid(lg)
                    else: p = torch.sigmoid(shnet.logits(st))
                    act = (torch.rand_like(p) < p).float()
                    lp = ((act * torch.log(p + 1e-8) + (1 - act) * torch.log(1 - p + 1e-8)) * st["alive"]).sum(-1)
                buf["act"][t, sl] = act; buf["logp"][t, sl] = lp
                an = act.numpy() > 0.5
                for i, e in enumerate(envs):
                    o, r, d, info = e.step(an[i]); buf["rew"][t, sl.start + i] = r; buf["done"][t, sl.start + i] = float(d)
                    if d:
                        infos.append(info); o = reset(e)
                        if MEMORY: hst[i] = 0.0
                    obs[i] = o
            st = {k: torch.as_tensor(np.stack([o[k] for o in obs])) for k in KEYS}
            for k in KEYS: buf["last_" + k][sl] = st[k]
            remote.send(infos)
        elif cmd == "spec": spec.update(data)
        elif cmd == "pool":
            pool_nets = []
            for sd in data:
                n = Net(); n.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()}); n.eval(); pool_nets.append(n)
        elif cmd == "close": remote.close(); return


class VecEnv:
    def __init__(self, n_workers, n_envs, seed, T, shnet):
        self.n = n_workers * n_envs; self.k = n_envs; self.T = T
        shapes = {"self": (3, D_SELF), "ene": (3, 3, D_ENE), "mate": (3, 2, D_MATE), "shell": (3, K_SHELL, D_SH), "crate": (3, K_CR, D_CR), "alive": (3,), "priv": (D_PRIV,)}
        self.buf = {k: torch.zeros((T, self.n) + shp).share_memory_() for k, shp in shapes.items()}
        self.buf.update({"last_" + k: torch.zeros((self.n,) + shp).share_memory_() for k, shp in shapes.items()})
        self.buf.update(act=torch.zeros(T, self.n, 3).share_memory_(), logp=torch.zeros(T, self.n).share_memory_(),
                        rew=torch.zeros(T, self.n).share_memory_(), done=torch.zeros(T, self.n).share_memory_())
        if MEMORY: self.buf["h0"] = torch.zeros(T // NetR.MEM_L, self.n, 3, shnet.hid).share_memory_()
        ctx = mp.get_context("fork"); self.remotes, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe(); p = ctx.Process(target=worker, args=(b, n_envs, seed * 10000 + w, w, self.buf, shnet, T), daemon=True); p.start()
            self.remotes.append(a); self.procs.append(p)

    def rollout(self):
        for r in self.remotes: r.send(("rollout", None))
        return [i for r in self.remotes for i in r.recv()]

    def broadcast(self, cmd, data):
        if cmd == "pool":            # plain numpy: torch tensors through pipes use one shared-memory fd each -> fd exhaustion
            data = [{k: v.detach().cpu().numpy() for k, v in sd.items()} for sd in data]
        for r in self.remotes: r.send((cmd, data))

    def close(self):
        self.broadcast("close", None)


# ============================================================================ remote actors (simulation box) <-> learner (GPU box)
import pickle, socket, struct, threading, queue

OBS_FP16 = ("self", "ene", "mate", "shell", "crate", "priv", "h0")


def _send(sock, obj):
    b = pickle.dumps(obj, protocol=5); sock.sendall(struct.pack("!Q", len(b))); sock.sendall(b)


def _recv(sock):
    hdr = b""
    while len(hdr) < 8:
        c = sock.recv(8 - len(hdr))
        if not c: raise ConnectionError("closed")
        hdr += c
    n = struct.unpack("!Q", hdr)[0]; buf = bytearray(n); mv = memoryview(buf); got = 0
    while got < n:
        k = sock.recv_into(mv[got:], min(n - got, 1 << 24))
        if not k: raise ConnectionError("closed")
        got += k
    return pickle.loads(buf)


class RemoteActors:
    """Learner side: n actor processes connect (e.g. one per map), each streams rollout batches; their batches are
    concatenated along the env axis into one update; weights / spec / pool go back to all of them."""
    def __init__(self, port, n_conn=1):
        srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("0.0.0.0", port)); srv.listen(n_conn)
        print(f"learner waiting for {n_conn} actor connection(s) on port {port} ...", flush=True)
        self.socks = []; self.n = 0; self.T = None
        for _ in range(n_conn):
            sk, addr = srv.accept(); sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            hello = _recv(sk); self.n += hello["N"]; self.T = hello["T"]; self.socks.append(sk); print("actor connected:", addr, hello, flush=True)
        self.buf = None

    def rollout(self):
        msgs = [_recv(sk) for sk in self.socks]; infos = []
        if len(msgs) == 1: self.buf = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in msgs[0]["buf"].items()}
        else:
            self.buf = {}
            for k in msgs[0]["buf"]:
                ax = 0 if k.startswith("last_") else 1
                self.buf[k] = torch.from_numpy(np.concatenate([np.asarray(m["buf"][k], np.float32) for m in msgs], axis=ax))
        for m in msgs: infos += m["infos"]
        return infos

    def broadcast(self, cmd, data):
        for sk in self.socks: _send(sk, (cmd, data))

    def sync(self, net):
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        for sk in self.socks: _send(sk, ("weights", sd))

    def close(self):
        for sk in self.socks:
            try: _send(sk, ("close", None))
            except Exception: pass


def run_actor(a):
    """Actor box: workers + shared-memory rollouts; ships each batch to the learner and keeps simulating with the latest weights."""
    from sim.team_env import FLAG_MODE
    if FLAG_MODE:                                                     # pin nav fields before forking (shared copy-on-write)
        from sim.flagbot import prewarm
        t0 = time.time(); n = prewarm(); print(f"nav prewarm: {n} fields in {time.time() - t0:.1f}s", flush=True)
    host, port = a.addr.split(":"); sock = None
    for _ in range(600):
        try:
            sock = socket.create_connection((host, int(port)), timeout=10); break
        except OSError: time.sleep(2)
    sock.settimeout(None); sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    shnet = Net(); shnet.eval()
    for prm in shnet.parameters(): prm.requires_grad_(False); prm.share_memory_()
    venv = VecEnv(a.workers, a.envs_per_worker, a.seed, a.steps, shnet)
    _send(sock, dict(N=venv.n, T=a.steps)); inbox = queue.Queue()

    def reader():
        while True:
            try: inbox.put(_recv(sock))
            except Exception: inbox.put(("close", None)); return
    threading.Thread(target=reader, daemon=True).start()
    got_weights = False
    while True:
        while True:                                            # apply everything the learner sent (latest weights win)
            try: cmd, data = inbox.get(block=not got_weights, timeout=None if not got_weights else 0)
            except queue.Empty: break
            if cmd == "close": venv.close(); return
            if cmd == "weights":
                with torch.no_grad():
                    for k, v in data.items(): shnet.state_dict()[k].copy_(v)
                got_weights = True
            else: venv.broadcast(cmd, data)
        t0 = time.time(); infos = venv.rollout(); t1 = time.time()
        out = {k: (v.numpy().astype(np.float16) if k.replace("last_", "") in OBS_FP16 else v.numpy().copy()) for k, v in venv.buf.items()}
        try: _send(sock, dict(buf=out, infos=infos, roll_s=t1 - t0))
        except OSError: venv.close(); return                  # learner finished / gone


def ppo_update_recurrent(net, opt, B, adv, ret, a, dev, T, N):
    """PPO over (chunk, env) sequences of NetR.MEM_L steps: re-run the GRU from the stored chunk-start hidden state,
    resetting it after episode ends inside the chunk."""
    L = NetR.MEM_L; C = T // L; stats = defaultdict(list); net.train()
    obs = {k: B[k].to(dev) for k in KEYS}; act = B["act"].to(dev); olp = B["logp"].to(dev); done = B["done"].to(dev)
    h0 = B["h0"].to(dev).float()
    fadv = (adv - adv.mean()) / (adv.std() + 1e-8)
    seqs = C * N; mb = max(1, a.minibatch // L)
    for ep in range(a.epochs):
        perm = torch.randperm(seqs, device=dev)
        for i in range(0, seqs, mb):
            sel = perm[i:i + mb]; ci, ni = sel // N, sel % N
            h = h0[ci, ni]; lps, ents, vls, olps, ads, ratios = [], [], [], [], [], []
            for l in range(L):
                t = ci * L + l
                o = {k: obs[k][t, ni] for k in KEYS}
                lg, h = net.logits_r(o, h); p = torch.sigmoid(lg); al = o["alive"]; ac = act[t, ni]
                lp = ((ac * torch.log(p + 1e-8) + (1 - ac) * torch.log(1 - p + 1e-8)) * al).sum(-1)
                ent = ((-(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8))) * al).sum(-1)
                vls.append((net.value(o) - ret[t, ni]) ** 2); lps.append(lp); ents.append(ent)
                olps.append(olp[t, ni]); ads.append(fadv[t, ni])
                h = h * (1.0 - done[t, ni]).view(-1, 1, 1)             # episode ended after this step -> fresh memory
            lp = torch.stack(lps); olp_ = torch.stack(olps); ad = torch.stack(ads)
            ratio = torch.exp(lp - olp_)
            pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
            ent = torch.stack(ents).mean(); vl = torch.stack(vls).mean()
            loss = pg + a.vf * vl - a.ent * ent
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            with torch.no_grad():
                stats["pg"].append(pg.item()); stats["vf"].append(vl.item()); stats["ent"].append(ent.item())
                stats["kl"].append((olp_ - lp).mean().item()); stats["cf"].append(((ratio - 1).abs() > a.clip).float().mean().item())
    return stats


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
    ap.add_argument("--role", default="local", choices=["local", "learner", "actor"]); ap.add_argument("--addr", default="127.0.0.1:5555")
    ap.add_argument("--n-actors", type=int, default=1, help="learner: number of actor connections to merge (e.g. one per map)")
    a = ap.parse_args()
    if a.role == "actor": return run_actor(a)
    out = f"runs/{a.name}"; os.makedirs(f"{out}/pool", exist_ok=True)
    torch.manual_seed(a.seed); dev = torch.device(a.device)
    if a.device == "cpu": torch.set_num_threads(max(1, min(32, os.cpu_count() - a.workers)))
    net = Net().to(dev)
    if MEMORY:                                         # memory params (GRU + gate) learn 10x faster, else the 0-init gate barely moves
        mem = [p_ for n_, p_ in net.named_parameters() if n_.startswith("gru.") or n_ == "mem_gate"]
        rest = [p_ for n_, p_ in net.named_parameters() if not (n_.startswith("gru.") or n_ == "mem_gate")]
        opt = torch.optim.Adam([dict(params=rest, lr=a.lr), dict(params=mem, lr=a.lr * 10)], eps=1e-5)
    else: opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    steps_done, phase, ace_level, pool_sds, upd = 0, a.phase, ACE_RANGE.get(a.phase, (0, 0))[0], [], 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        try:
            net.load_state_dict(ck["net"])
            try: opt.load_state_dict(ck["opt"])
            except (ValueError, KeyError): print("optimizer state not loaded (param groups changed)", flush=True)
            for gi, g_ in enumerate(opt.param_groups): g_["lr"] = a.lr * (10 if (MEMORY and gi == 1) else 1)   # --lr wins
            steps_done, phase, ace_level, upd = ck["steps"], ck["phase"], ck["ace_level"], ck["upd"]
            pool_sds = [torch.load(f"{out}/pool/{f}", map_location="cpu") for f in sorted(os.listdir(f"{out}/pool"))]
        except (RuntimeError, KeyError):                            # older observation layout -> warm start (new rules = new run)
            copied = load_partial(net, {k: v.to(dev) for k, v in ck["net"].items()}); print("warm start from", a.resume, "copied", len(copied), "tensors", flush=True)
            steps_done, phase, ace_level, upd, pool_sds = 0, a.phase, ACE_RANGE.get(a.phase, (0, 0))[0], 0, []
    if a.role == "learner":
        venv = RemoteActors(int(a.addr.split(":")[1]), a.n_actors); N, T = venv.n, venv.T; venv.sync(net)
        sync = lambda: venv.sync(net)
    else:
        shnet = Net(); shnet.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()}); shnet.eval()
        for prm in shnet.parameters(): prm.requires_grad_(False); prm.share_memory_()
        venv = VecEnv(a.workers, a.envs_per_worker, a.seed, a.steps, shnet); N, T = venv.n, a.steps

        def sync():
            with torch.no_grad():
                for (k, v) in net.state_dict().items(): shnet.state_dict()[k].copy_(v.cpu())
    hist = defaultdict(lambda: deque(maxlen=600))            # recent episode infos per opponent bucket
    last_pool = steps_done; phase_start = time.time(); t_start = time.time()

    def shot_cost():
        if os.environ.get("SHOT_COST"): return float(os.environ["SHOT_COST"])   # e.g. aim-assist run: discourage spraying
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
    learn_threads = max(1, (os.cpu_count() or 2) - 1)
    while steps_done < a.total and (time.time() - t_start) / 3600 < a.max_hours:
        t0 = time.time()
        infos = venv.rollout()
        B = venv.buf
        if a.device == "cpu" and a.role == "local": torch.set_num_threads(learn_threads)
        with torch.no_grad():                                   # values for all T steps + bootstrap (critic on the learner)
            net.eval(); V = torch.zeros(T + 1, N, device=dev)
            for t in range(T): V[t] = net.value({k: B[k][t].to(dev) for k in KEYS})
            V[T] = net.value({k: B["last_" + k].to(dev) for k in KEYS})
        R_, D_ = B["rew"].to(dev), B["done"].to(dev)
        adv = torch.zeros(T, N, device=dev); last = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nd = 1.0 - D_[t]; delta = R_[t] + a.gamma * V[t + 1] * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last
        ret = adv + V[:T]
        steps_done += T * N; roll_s = time.time() - t0
        # PPO update
        if MEMORY:
            stats = ppo_update_recurrent(net, opt, B, adv, ret, a, dev, T, N)
        else:
          net.train(); flat = {k: B[k].reshape((T * N,) + B[k].shape[2:]).to(dev) for k in KEYS}
          fa = B["act"].reshape(-1, 3).to(dev); flp = B["logp"].reshape(-1).to(dev)
          fadv = adv.reshape(-1); fret = ret.reshape(-1)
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
        sync()
        # episode bookkeeping + curriculum
        for inf in infos:
            key = inf["opp"] if inf["opp"] != "policy" else f"policy{int(inf['level'])}"
            hist[inf["opp"]].append(inf); hist[key].append(inf); hist["all"].append(inf)
            if np.random.random() < 0.05: epf.write(json.dumps({**inf, "upd": upd, "phase": phase}) + "\n")
        allr = list(hist["all"]); wr = lambda k: (np.mean([i["result"] == 1 for i in hist[k]]) if len(hist[k]) >= 20 else float("nan"))
        shots = sum(i["shots"] for i in allr); kps = sum(i["kills"] for i in allr) / max(shots, 1)
        changed = False
        if phase == 0 and len(hist["idle"]) >= 300 and wr("idle") >= 0.9 and kps >= 0.15: phase, changed = 1, True
        elif phase == 1 and len(allr) >= 500 and wr("all") >= 0.8: phase, changed = 2, True
        elif phase == 2:
            hum8 = [i for i in hist["human"] if i["level"] >= 0.7]; ac = [i for i in hist["ace"] if i["level"] >= 0.55]
            if len(hum8) >= 100 and len(ac) >= 100 and np.mean([i["result"] == 1 for i in hum8]) >= 0.7 and np.mean([i["result"] == 1 for i in ac]) >= 0.5:
                phase, changed = 3, True
        try:                                                       # manual override: runs/<name>/control.json {"phase": 2}
            ctl = json.load(open(f"{out}/control.json"))
            if "phase" in ctl and ctl["phase"] != phase: phase, changed = int(ctl["phase"]), True
            os.remove(f"{out}/control.json")
        except (OSError, ValueError): pass
        if changed:
            ace_level = ACE_RANGE.get(phase, (0, 0))[0]; hist.clear(); print(f"=== PHASE {phase} at {steps_done / 1e6:.1f}M steps", flush=True)
        if phase >= 2 and len(hist["ace"]) >= 60:                    # adaptive Ace level
            w_ace = np.mean([i["result"] == 1 for i in list(hist["ace"])[-60:]]); lo, hi = ACE_RANGE[phase]
            if w_ace > 0.65: ace_level = min(hi, ace_level + 0.05)
            elif w_ace < 0.40: ace_level = max(lo, ace_level - 0.05)
        if phase >= 2 and steps_done - last_pool >= a.pool_every and os.environ.get("NO_POOL_ADD") != "1":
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
