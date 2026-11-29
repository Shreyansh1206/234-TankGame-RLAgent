"""Build the behaviour-cloning dataset from data/yt/states/*.npz (4-corner FFA segments).

One example = (player p, frame k) where p's tank is alive and p's button was readable. Map-independent ego features:
  self (11): cos h, sin h, rot_dir, heat/8, overheated, prev presses (4), time since last press-down (clipped, /3 s)
  enemies (3 x 9, nearest first): present, f/800, r/800, dist/1600, f/d, r/d, cos(aim), sin(aim), 1/(1+d/100)
  shells (6 x 7, most threatening first): present, f/800, r/800, vf/630, vr/630, tca clipped/2, dca/200
  misc (2): alive enemies/3, scale-free count of shells
Label y = button state at the frame (1 pressed). `prev` = previous frame's state. Splits are by video.
usage: python data/yt/build_dataset.py
"""
import glob, json, math, os, sys
import numpy as np

COLS = ("red", "green", "blue", "yellow")
N_E, N_S = 3, 6
DIM = 11 + N_E * 9 + N_S * 7 + 2
V_MAX = 145.0; SHELL_V = 630.0
TAU = int(os.environ.get('BC_TAU', 4))      # frames between the state the player saw and the action label (no visible-effect leakage)


def wrap(a): return (a + 180.0) % 360.0 - 180.0


def clean_heading(h, present, pressed):
    """Robust heading: rejects tracker glitches using the rotation rule (210 deg/s, a press stops rotation and reverses direction)."""
    n = len(h); out = np.full(n, np.nan); rd = np.zeros(n)
    cur = None; d = 1.0; rate = 7.0
    prev_p = 0
    for k in range(n):
        if not present[k]: cur = None; continue
        p = pressed[k] if pressed is not None else -1
        if cur is None:
            cur = h[k]; out[k] = cur; rd[k] = d; prev_p = p; continue
        if pressed is not None and p == 1 and prev_p != 1: d = -d          # a press reverses the rotation direction
        pred = cur + (0.0 if p == 1 else d * rate)
        err = wrap(h[k] - pred)
        if abs(err) < 22.0:
            if pressed is None and abs(wrap(h[k] - cur)) > 3.0: d = 1.0 if wrap(h[k] - cur) > 0 else -1.0
            cur = h[k]
        else:
            cur = pred
        out[k] = cur % 360.0; rd[k] = d; prev_p = p
    return out, rd


def fill_gaps(x, present, maxgap=3):
    x = x.copy(); n = len(x); k = 0
    while k < n:
        if not present[k] and k > 0 and present[k - 1]:
            j = k
            while j < n and not present[j]: j += 1
            if j < n and j - k <= maxgap:
                for m in range(k, j): a = (m - k + 1) / (j - k + 1); x[m] = (1 - a) * x[k - 1] + a * x[j]; present[m] = True
            k = j
        else: k += 1
    return x, present


def link_shells(sh_idx, sh, fps):
    """Moving shells only: candidates matched to the same-colour candidate in an adjacent frame at 5..32 game px distance."""
    n = len(sh_idx) - 1; per = [sh[sh_idx[k]:sh_idx[k + 1]] for k in range(n)]; out = [[] for _ in range(n)]
    for k in range(n - 1):
        a, b = per[k], per[k + 1]
        if len(a) == 0 or len(b) == 0: continue
        for (x, y, c) in a:
            m = b[b[:, 2] == c]
            if len(m) == 0: continue
            d = np.hypot(m[:, 0] - x, m[:, 1] - y); i = np.argmin(np.where((d > 5) & (d < 32), d, 1e9))
            if 5 < d[i] < 32: out[k].append((x, y, (m[i, 0] - x) * fps, (m[i, 1] - y) * fps, int(c)))
    return out


def heat_model(press, fps, heat_decay=2.8, heat_max=8.0, lock_s=1.85):
    n = len(press); heat = np.zeros(n); oh = np.zeros(n); h = 0.0; lock = 0.0; prev = 0
    for k in range(n):
        h = max(0.0, h - heat_decay / fps); lock = max(0.0, lock - 1 / fps)
        if press[k] == 1 and prev != 1 and lock <= 0:
            h += 1.0
            if h >= heat_max - 1e-6: lock = lock_s
        heat[k] = h; oh[k] = float(lock > 0); prev = press[k] if press[k] >= 0 else 0
    return heat, oh


def build_segment(f):
    d = np.load(f); meta = json.loads(str(d["meta"])); fps = meta["fps"]; sc = meta["scale"]
    tank = d["tank"].copy(); press = d["press"]; n = len(tank)
    present = tank[:, :, 0] > 0.5
    if (present.mean(0) > 0.3).sum() < 3: return None                    # not a 4-colour FFA segment
    X = np.zeros((n, 4, 2)); H = np.zeros((n, 4)); RD = np.zeros((n, 4)); P = np.zeros((n, 4), bool)
    for c in range(4):
        x, pr = fill_gaps(tank[:, c, 1], present[:, c].copy())
        y, _ = fill_gaps(tank[:, c, 2], present[:, c].copy())
        hh, _ = fill_gaps(tank[:, c, 3], present[:, c].copy())
        pr2 = pr
        X[:, c, 0], X[:, c, 1] = x, y
        pk = press[:, c] if (press[:, c] >= 0).mean() > 0.9 else None
        H[:, c], RD[:, c] = clean_heading(hh, pr2, pk); P[:, c] = pr2
    # velocities (game px / s), smoothed over 3 frames
    V = np.zeros_like(X)
    for k in range(2, n - 2):
        ok = P[k - 2] & P[k + 2]; V[k][ok] = (X[k + 2][ok] - X[k - 2][ok]) * fps / 4.0
    sh = link_shells(d["shell_idx"], d["shells"], fps)
    rows, labels, prevs = [], [], []
    for c in range(4):
        if press[:, c].min() < 0 and (press[:, c] < 0).mean() > 0.1: continue
        heat, oh = heat_model(np.where(press[:, c] >= 0, press[:, c], 0), fps)
        last_down = -1e9
        for k in range(5 + TAU, n - 1):
            if press[k - 1, c] >= 1 and press[k - 2, c] != 1: last_down = k - 1
            q0 = k - TAU                                    # the (older) frame whose game state the decision at k can depend on
            if not P[q0, c] or np.isnan(H[q0, c]): continue
            hr = math.radians(H[q0, c]); ch, sh_ = math.cos(hr), math.sin(hr)
            me = X[q0, c]; o = np.zeros(DIM, np.float32); i = 0
            o[0:3] = (ch, sh_, RD[q0, c]); o[3] = heat[k - 1] / 8.0; o[4] = oh[k - 1]
            for q in range(4): o[5 + q] = max(0, press[k - 1 - q, c])
            o[9] = min(3.0, (k - last_down) / fps) / 3.0; o[10] = 1.0
            ego = lambda dx, dy: (dx * ch + dy * sh_, -dx * sh_ + dy * ch)
            others = sorted([(np.hypot(*(X[q0, e] - me)), e) for e in range(4) if e != c and P[q0, e] and not np.isnan(H[q0, e])])
            base = 11
            for j, (dist, e) in enumerate(others[:N_E]):
                f_, r_ = ego(*(X[q0, e] - me)); dist = dist + 1e-6; th = math.radians(H[q0, e]); back = math.atan2(-(X[q0, e][1] - me[1]), -(X[q0, e][0] - me[0]))
                aim = th - back; o[base + 9 * j: base + 9 * j + 9] = (1, f_ / 800, r_ / 800, dist / 1600, f_ / dist, r_ / dist, math.cos(aim), math.sin(aim), 1 / (1 + dist / 100))
            base = 11 + N_E * 9; cand = []
            for (x, y, vx, vy, col) in sh[q0]:
                rx, ry = me[0] - x, me[1] - y; v2 = vx * vx + vy * vy + 1e-6; tca = (rx * vx + ry * vy) / v2; dca = abs(rx * vy - ry * vx) / math.sqrt(v2)
                cand.append(((0 if tca > 0 and dca < 60 else 1), rx * rx + ry * ry, x, y, vx, vy, tca, dca, col))
            cand.sort(key=lambda t: (t[0], t[1]))
            for j, (_, _, x, y, vx, vy, tca, dca, col) in enumerate(cand[:N_S]):
                f_, r_ = ego(x - me[0], y - me[1]); vf, vr = ego(vx, vy)
                o[base + 7 * j: base + 7 * j + 7] = (1, f_ / 800, r_ / 800, vf / SHELL_V, vr / SHELL_V, np.clip(tca, -1, 2) / 2, min(dca, 200) / 200)
            o[DIM - 2] = (len(others)) / 3.0; o[DIM - 1] = min(len(cand), 10) / 10.0
            rows.append(o); labels.append(press[k, c]); prevs.append(press[k - 1, c])
    if not rows: return None
    return np.array(rows, np.float32), np.array(labels, np.int8), np.array(prevs, np.int8), meta


def main():
    Xs, ys, ps, vs, ars = [], [], [], [], []; vid_ids = {}
    files = sorted(glob.glob("data/yt/states/*.npz")); used = 0
    for f in files:
        r = build_segment(f)
        if r is None: continue
        X, y, pv, meta = r; used += 1
        Xs.append(X); ys.append(y); ps.append(pv); vs.append(np.full(len(y), vid_ids.setdefault(meta["video"], len(vid_ids)), np.int32)); ars.append([meta["arena"]] * len(y))
        if used % 20 == 0: print(used, "segments", sum(len(a) for a in ys), "examples", flush=True)
    X = np.concatenate(Xs); y = np.concatenate(ys); pv = np.concatenate(ps); vid = np.concatenate(vs); arena = np.concatenate([np.array(a) for a in ars])
    os.makedirs("data/yt/dataset", exist_ok=True)
    np.savez_compressed("data/yt/dataset/ffa.npz", X=X, y=y, prev=pv, vid=vid, arena=arena)
    print(f"{used}/{len(files)} segments -> {len(y)} examples ({len(y) / 30 / 3600:.2f} player-hours), {len(vid_ids)} videos, press rate {(y == 1).mean():.3f}")


if __name__ == "__main__":
    main()
