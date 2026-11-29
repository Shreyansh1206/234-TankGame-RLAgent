import sys, numpy as np
d = sys.argv[1]; S = np.load(f"{d}/state.npz"); t = S["t"]
def clean_heading(h):
    # coarse heading may flip by 180; fix by choosing the branch closest to previous
    out = h.copy(); prev = None
    for i, v in enumerate(h):
        if np.isnan(v): continue
        if prev is not None:
            cands = [v, v + 180, v - 180]
            v = min(cands, key=lambda c: abs((c - prev + 180) % 360 - 180))
        out[i] = (v + 180) % 360 - 180; prev = out[i]
    return out
for c in ["yellow", "blue", "green", "red"]:
    a = S[c]; ok = ~np.isnan(a[:, 0])
    if ok.sum() < 50: continue
    tt, x, y = t[ok], a[ok, 0], a[ok, 1]; h = np.degrees(np.unwrap(np.radians(clean_heading(a[ok, 2]))))
    # smooth over 3 frames
    dt = np.gradient(tt); vx = np.gradient(x) / dt; vy = np.gradient(y) / dt; w = np.gradient(h) / dt
    k = 5; sm = lambda z: np.convolve(z, np.ones(k) / k, mode="same")
    sp, ws = sm(np.hypot(vx, vy)), sm(w)
    drive = (sp > 70) & (np.abs(ws) < 60); rot = (np.abs(ws) > 120) & (sp < 40)
    print(f"--- {c}: frames {ok.sum()}  driving {drive.mean():.0%}  rotating {rot.mean():.0%}  other {1-drive.mean()-rot.mean():.0%}")
    print(f"    drive speed median {np.median(sp[drive]):.0f} px/s (p10 {np.percentile(sp[drive],10):.0f}, p90 {np.percentile(sp[drive],90):.0f})")
    print(f"    rotation |w| median {np.median(np.abs(ws[rot])):.0f} deg/s; cw share {np.mean(ws[rot]>0):.0%}")
    # segment lengths
    def runs(mask):
        r = []; n = 0
        for m in mask:
            if m: n += 1
            elif n: r.append(n); n = 0
        if n: r.append(n)
        return np.array(r) / 30.0
    dr, rr = runs(drive), runs(rot)
    if len(dr): print(f"    drive segments: n={len(dr)} median {np.median(dr):.2f}s mean {dr.mean():.2f}s max {dr.max():.2f}s")
    if len(rr): print(f"    rotate segments: n={len(rr)} median {np.median(rr):.2f}s mean {rr.mean():.2f}s max {rr.max():.2f}s")
    am = a[:, 3]; shots = np.nonzero(np.diff(am) < 0)[0] + 1
    shots = [s for s in shots if am[s] > 0 or am[s-1] == 1]
    print(f"    shots (ammo decrements): {len(shots)} over {t[-1]-t[0]:.0f}s")
