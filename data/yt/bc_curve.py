"""Learning-curve experiment: how much data does human press-prediction need?

Model: small MLP on the ego features (data/yt/dataset/ffa.npz) predicting the button state. Baseline: P(press | previous state) only.
Split by VIDEO (test videos never seen in training). Train on nested fractions of the training videos; several seeds.
Metrics on test videos (nats/example and AUC):
  bce            overall binary cross-entropy of the press state
  gain           baseline_bce - model_bce  (information the game state adds beyond "what the button did a frame ago")
  onset AUC      among frames where the button was up: can the model rank the frames where a press starts?
  release AUC    among frames where the button was down: ranking of releases
usage: python data/yt/bc_curve.py [--seeds 3] [--epochs 40]
"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn

dev = "cuda" if torch.cuda.is_available() else "cpu"


def auc(score, label):
    label = np.asarray(label).astype(bool)
    if label.sum() < 5 or (~label).sum() < 5: return float("nan")
    order = np.argsort(score); r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    return float((r[label].sum() - label.sum() * (label.sum() + 1) / 2) / (label.sum() * (~label).sum()))


def bce(p, y): p = np.clip(p, 1e-6, 1 - 1e-6); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def train(Xtr, ytr, Xva, yva, epochs, seed):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    xt, yt_, xv, yv = T((Xtr - mu) / sd), T(ytr), T((Xva - mu) / sd), T(yva)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(xt), 512):
            idx = perm[i:i + 512]; loss = nn.functional.binary_cross_entropy_with_logits(net(xt[idx]).squeeze(1), yt_[idx]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = nn.functional.binary_cross_entropy_with_logits(net(xv).squeeze(1), yv).item()
        if v < best - 1e-4: best, bad = v, 0; best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(best_state); net.eval()
    return lambda X: torch.sigmoid(net(T((X - mu) / sd)).squeeze(1)).detach().cpu().numpy()


def main():
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 40
    d = np.load("data/yt/dataset/ffa.npz"); X, y, prev, vid = d["X"], d["y"].astype(np.float32), d["prev"].astype(np.int8), d["vid"]
    ok = prev >= 0; X, y, prev, vid = X[ok], y[ok], prev[ok], vid[ok]
    nv = len(np.unique(vid)); print(f"{len(y)} examples ({len(y) / 108000:.2f} player-hours), {nv} videos, press rate {y.mean():.3f}")
    fracs = (0.1, 0.25, 0.5, 0.75, 1.0); res = {f: [] for f in fracs}
    for seed in range(seeds):
        rng = np.random.default_rng(seed); vids = rng.permutation(np.unique(vid)); n_te = max(2, int(0.25 * nv)); te = set(vids[:n_te]); pool = list(vids[n_te:])
        te_m = np.isin(vid, list(te)); Xte, yte, pte = X[te_m], y[te_m], prev[te_m]
        for f in fracs:
            sub = pool[:max(2, int(round(f * len(pool))))]; nva = max(1, len(sub) // 6); va_v, tr_v = sub[:nva], sub[nva:]
            if len(tr_v) < 1: continue
            tr_m, va_m = np.isin(vid, tr_v), np.isin(vid, va_v)
            # baseline from the TRAIN videos: P(press | prev)
            b = {s: float(y[tr_m & (prev == s)].mean()) if (tr_m & (prev == s)).any() else 0.5 for s in (0, 1)}
            pb = np.where(pte == 1, b[1], b[0]); base_bce = bce(pb, yte)
            t0 = time.time(); f_pred = train(X[tr_m], y[tr_m], X[va_m], y[va_m], epochs, seed); p = f_pred(Xte)
            HC = [3, 4, 5, 6, 7, 8, 9]                   # history-only ablation: heat, overheat, last 4 presses, time since last press
            ph = train(X[tr_m][:, HC], y[tr_m], X[va_m][:, HC], y[va_m], epochs, seed)(Xte[:, HC])
            r = dict(n_train=int(tr_m.sum()), hours=float(tr_m.sum() / 108000), bce=bce(p, yte), base=base_bce, gain=base_bce - bce(p, yte), gain_hist=base_bce - bce(ph, yte), onset_auc_hist=auc(ph[pte == 0], yte[pte == 0]),
                     onset_auc=auc(p[pte == 0], yte[pte == 0]), release_auc=auc(1 - p[pte == 1], 1 - yte[pte == 1]), secs=time.time() - t0)
            res[f].append(r); print(f"seed {seed} frac {f:.2f}: {r['hours']:.2f} h train  bce {r['bce']:.4f} (baseline {r['base']:.4f}, gain {r['gain']:+.4f}, history-only {r['gain_hist']:+.4f})  onset AUC {r['onset_auc']:.3f} (hist {r['onset_auc_hist']:.3f})  release AUC {r['release_auc']:.3f}", flush=True)
    out = {}
    print("\nLEARNING CURVE (mean over seeds):")
    for f in fracs:
        if not res[f]: continue
        m = {k: float(np.nanmean([r[k] for r in res[f]])) for k in ("hours", "bce", "base", "gain", "gain_hist", "onset_auc", "onset_auc_hist", "release_auc")}; out[f] = m
        print(f"  {f:4.2f}  train {m['hours']:.2f} h   gain {m['gain']:+.4f} (history-only {m['gain_hist']:+.4f}) nats   onset AUC {m['onset_auc']:.3f} (history-only {m['onset_auc_hist']:.3f})   release AUC {m['release_auc']:.3f}")
    json.dump({str(k): v for k, v in out.items()}, open("data/yt/bc_curve.json", "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); h = [out[f]["hours"] for f in out]
        ax[0].plot(h, [out[f]["gain"] for f in out], "o-"); ax[0].set_xlabel("training player-hours"); ax[0].set_ylabel("gain over prev-state baseline (nats)"); ax[0].grid(alpha=.3)
        ax[1].plot(h, [out[f]["onset_auc"] for f in out], "o-", label="press onset"); ax[1].plot(h, [out[f]["release_auc"] for f in out], "s-", label="release"); ax[1].set_xlabel("training player-hours"); ax[1].set_ylabel("test AUC"); ax[1].legend(); ax[1].grid(alpha=.3)
        plt.tight_layout(); plt.savefig("data/yt/bc_curve.png", dpi=110)
    except Exception as e: print("plot skipped:", e)


if __name__ == "__main__":
    main()
