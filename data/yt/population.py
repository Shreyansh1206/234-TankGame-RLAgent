"""Player-level diversity: per-track press rate and median hold, humans (footage) vs the calibrated bots (sim, one bot per skill draw)."""
import json, sys, numpy as np
sys.path.insert(0, ".")
P = [json.loads(l) for l in open("data/yt/presses.jsonl")]
rows = [(len(r["downs"]) / (r["n_frames"] / r["fps"] / 60), np.median(r["holds"])) for r in P if r["n_frames"] / r["fps"] >= 30 and len(r["downs"]) >= 8]
h = np.array(rows); q = [10, 25, 50, 75, 90]
print(f"HUMAN tracks (>=30 s, >=8 presses): n={len(h)}")
print("  presses/min  p10/25/50/75/90:", np.round(np.percentile(h[:, 0], q), 1)); print("  median hold s p10/25/50/75/90:", np.round(np.percentile(h[:, 1], q), 2))
from sim.bots import HumanBot, History
from sim.mp_env import MPTanksEnv
rng = np.random.default_rng(3); out = []
for i in range(60):
    L = rng.uniform(0, 1)
    env = MPTanksEnv(n_players_p=(0, 1.0, 0), opponent_fn=lambda r, cols: {c: HumanBot(c, r, HumanBot.sample_skill(r, L)) for c in cols}, seed=i)
    env.reset(); seat = HumanBot(env.me, rng, HumanBot.sample_skill(rng, L)); hist = History(); seq = []
    while True:
        hist.push(env.g); a = int(seat.act(env.g, hist)); seq.append(a); _, _, term, trunc, _ = env.step(a)
        if term or trunc: break
    seq = np.array(seq)
    if len(seq) < 900: continue
    downs = [k for k in range(1, len(seq) - 1) if seq[k] == 1 and seq[k - 1] == 0]; holds = []
    for k in downs:
        j = k
        while j < len(seq) and seq[j] == 1: j += 1
        holds.append((j - k) / 30)
    if len(downs) >= 8: out.append((len(downs) / (len(seq) / 30 / 60), np.median(holds)))
b = np.array(out); print(f"BOT episodes (skill uniform): n={len(b)}")
print("  presses/min  p10/25/50/75/90:", np.round(np.percentile(b[:, 0], q), 1)); print("  median hold s p10/25/50/75/90:", np.round(np.percentile(b[:, 1], q), 2))
