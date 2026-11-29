"""Measure 6-player ammo rules from footage: read each tank's 5-slot ammo bar over time (next to its button) together with the button presses.
usage: python data/yt/ammo_6p.py [arena ...]   (default sand_killing_6p ice_6p)"""
import json, sys, collections, numpy as np, cv2
sys.path.insert(0, "data/yt")
import buttons_calib as bc
arenas = sys.argv[1:] or ["sand_killing_6p", "ice_6p"]
S = [json.loads(l) for l in open("data/yt/segments.jsonl")]
segs = [s for s in S if s["arena"] in arenas and s.get("buttons") and len(s["buttons"]) >= 3]
def bar_slots(img, x, y, r, left_team):
    """V brightness of the 5 slots of the ammo bar next to a button; None if it falls outside the frame."""
    H, W = img.shape[:2]
    xa, xb = (x + 2.15 * r, x + 4.2 * r) if left_team else (x - 4.2 * r, x - 2.15 * r)
    ya, yb = y - 3.0 * r, y + 1.7 * r; x0, x1, y0, y1 = int(min(xa, xb)), int(max(xa, xb)), int(ya), int(yb)
    if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H: return None
    v = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[..., 2].astype(float); h = v.shape[0]
    return np.array([np.percentile(v[int(h * i / 5 + h * 0.08):int(h * (i + 1) / 5 - h * 0.08)], 85) for i in range(5)])
inc_gaps, drops, caps, tot_frames = [], [], [], 0
lagres = {L: [] for L in (3, 6, 9, 15, 24, 36)}
for s in segs:
    cap = cv2.VideoCapture(f"data/yt/raw/{s['video']}.mp4"); W, H, fps = cap.get(3), cap.get(4), cap.get(5) or 30.0
    x0, y0, x1, y1 = s["game_rect"]; box = (int(x0 / 160 * W), int(y0 / 90 * H), int(np.ceil(x1 / 160 * W)), int(np.ceil(y1 / 90 * H)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s["start"] * fps))); n = int(round((s["end"] - s["start"]) * fps))
    ser = {b: [] for b in s["buttons"]}; prs = {b: [] for b in s["buttons"]}
    for k in range(n):
        ok, im = cap.read()
        if not ok: break
        im = im[box[1]:box[3], box[0]:box[2]]; st = bc.classify(im, s["buttons"])
        for b, (x, y, r) in s["buttons"].items():
            sl = bar_slots(im, x, y, r, b.startswith("red")); ser[b].append(sl); prs[b].append(1 if st[b] == "pressed" else (0 if st[b] == "released" else -1))
    cap.release()
    for b in ser:
        V = [v for v in ser[b] if v is not None]
        if len(V) < 100: continue
        V = np.array([v if v is not None else V[0] for v in ser[b]]); lo, hi = np.percentile(V, 5), np.percentile(V, 97)
        if hi - lo < 50: continue
        lit = (V > lo + 0.5 * (hi - lo)); ammo = lit.sum(1).astype(int)   # NOTE: floor at 1 (slot borders) -> per-press drops are unreliable; refill timing is fine
        # smooth with a 5-frame median to kill flicker
        am = np.array([int(np.median(ammo[max(0, k - 2):k + 3])) for k in range(len(ammo))]); P = np.array(prs[b])
        caps.append(am.max()); tot_frames += len(am)
        last_inc = None; k = 1
        while k < len(am):
            if am[k] == am[k - 1] + 1:
                if last_inc is not None and am[k] < 5 and am[k - 1] >= 0 and not (P[last_inc:k] == 1).any() and (k - last_inc) < 5 * fps: inc_gaps.append((k - last_inc) / fps)
                last_inc = k
            k += 1
        for k in range(3, len(am) - 40):
            if P[k] == 1 and P[k - 1] == 0 and am[k - 2] > 0:
                drops.append(int(am[k + 6] - am[k - 2]))
                for L in lagres: lagres[L].append(int(am[k + L] - am[k - 2]))
print(f"{len(segs)} segments, {tot_frames / 30 / 60:.1f} bar-minutes; max ammo observed per bar: {dict(collections.Counter(caps))}")
g = np.array(inc_gaps); print(f"refill: {len(g)} clean +1 intervals (no press between, ammo<5): median {np.median(g):.2f} s, p10 {np.percentile(g, 10):.2f}, p90 {np.percentile(g, 90):.2f}")
print(f"ammo change 0.2 s after a press-down (ammo>0 before): n={len(drops)}; " + ", ".join(f"{k:+d}: {v}" for k, v in sorted(collections.Counter(drops).items())))

for L, v in lagres.items():
    v = np.array(v); print(f"  {L / 30:.2f} s after the press: ammo change <= -1 in {np.mean(v <= -1):.2f} of presses, mean change {v.mean():+.2f}")
