"""Learning curve for a PRESS-TIMING-ONLY human model (no game state): predicts the button state at each frame from the player's own
recent press history + the overheat model. Uses every readable button track (4P and 6P, 10+ player-hours), split by video."""
import json, sys, numpy as np
sys.path.insert(0, "data/yt")
import build_dataset as bd
import bc_curve as bcc

def sequences():
    out = []
    for l in open("data/yt/presses.jsonl"):
        r = json.loads(l); n = r["n_frames"]; fps = r["fps"]; st = np.zeros(n, np.int8)
        for t, h in zip(r["downs"], r["holds"]):
            a = int(round((t - r["start"]) * fps)); b = min(n, a + max(1, int(round(h * fps))))
            if 0 <= a < n: st[a:b] = 1
        out.append((r["video"], r["players"], r["arena"], st, fps))
    return out

def feats(st, fps):
    """Features for predicting st[k] from st[:k] only."""
    n = len(st); heat, oh = bd.heat_model(st, fps); X = np.zeros((n, 16), np.float32)
    run = 0; since_down = 999.0; last_hold = 0.0; cur_hold = 0; downs = []
    for k in range(n):
        prev = st[k - 1] if k else 0
        X[k, 0:8] = [st[k - j] if k - j >= 0 else 0 for j in range(1, 9)]
        X[k, 8] = min(run / fps, 3.0) / 3.0                      # frames the previous state has lasted (ends at k-1)
        X[k, 9] = min(since_down, 5.0) / 5.0; X[k, 10] = min(last_hold, 2.0) / 2.0
        X[k, 11] = sum(1 for d in downs if k - d < 2 * fps) / 6.0
        X[k, 12] = (heat[k - 1] if k else 0.0) / 8.0; X[k, 13] = oh[k - 1] if k else 0.0
        X[k, 14] = prev; X[k, 15] = 1.0
        # advance the state machine with st[k] AFTER the features were written
        if k and st[k] == st[k - 1]: run += 1
        else: run = 1
        if st[k] == 1 and prev == 0: since_down = 0.0; downs.append(k); cur_hold = 1
        elif st[k] == 1: cur_hold += 1; since_down += 1 / fps
        else:
            if prev == 1: last_hold = cur_hold / fps
            since_down += 1 / fps
    return X

def main():
    seqs = sequences(); vids = {}; Xs, ys, ps, vs = [], [], [], []
    for v, pl, ar, st, fps in seqs:
        if len(st) < 90: continue
        X = feats(st, fps); vi = vids.setdefault(v, len(vids))
        Xs.append(X[9:]); ys.append(st[9:]); ps.append(st[8:-1]); vs.append(np.full(len(st) - 9, vi, np.int32))
    X = np.concatenate(Xs); y = np.concatenate(ys).astype(np.float32); prev = np.concatenate(ps).astype(np.int8); vid = np.concatenate(vs)
    np.savez_compressed("data/yt/dataset/press_only.npz", X=X, y=y.astype(np.int8), prev=prev, vid=vid)
    print(f"{len(y)} frames ({len(y) / 108000:.2f} player-hours), {len(vids)} videos, press frac {y.mean():.3f}")
    import types
    sys.argv = [sys.argv[0], "--seeds", "3", "--epochs", "20"]
    # reuse the learning-curve machinery on this dataset
    bcc_main_src = open("data/yt/bc_curve.py").read().replace('"data/yt/dataset/ffa.npz"', '"data/yt/dataset/press_only.npz"').replace("HC = [3, 4, 5, 6, 7, 8, 9]", "HC = list(range(16))").replace('"data/yt/bc_curve.json"', '"data/yt/bc_curve_press.json"')
    exec(compile(bcc_main_src, "bc_curve_press_exec", "exec"), {"__name__": "__main__"})

if __name__ == "__main__":
    main()
