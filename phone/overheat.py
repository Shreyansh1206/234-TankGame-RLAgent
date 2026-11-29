"""Overheat intervals per tank from the white steam puff drawn on top of an overheated tank.
usage: python phone/overheat.py DIR"""
import json, sys, cv2, numpy as np
sys.path.insert(0, 'phone')
from vision import detect_tanks

def steam_series(d, cols):
    L = json.load(open(f'{d}/log.json')); fr = np.array(L['frames'])
    last = {}; out = {c: [] for c in cols}
    for i in range(len(fr)):
        im = cv2.imread(f'{d}/f{i:04d}.jpg'); T = detect_tanks(im)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        for c in cols:
            if c in T: last[c] = T[c][:2]
            if c not in last: out[c].append(0); continue
            x, y = int(last[c][0]), int(last[c][1])
            win = hsv[max(0, y - 40):y + 25, max(0, x - 30):x + 30]
            white = ((win[..., 1] < 25) & (win[..., 2] > 235)).sum()
            out[c].append(white)
    return fr, {c: np.array(v) for c, v in out.items()}

def intervals(fr, s, thr=60, gap=0.25):
    on = s > thr; iv = []
    for i in np.where(on)[0]:
        if iv and fr[i] - iv[-1][1] < gap: iv[-1][1] = fr[i]
        else: iv.append([fr[i], fr[i]])
    return [(a, b) for a, b in iv if b - a > 0.5]

if __name__ == '__main__':
    d = sys.argv[1]; L = json.load(open(f'{d}/log.json')); ev = L['events']
    cols = sorted({e[2] for e in ev if e[1] == 'down'})
    fr, S = steam_series(d, cols)
    for c in cols:
        downs = np.array([e[0] for e in ev if e[1] == 'down' and e[2] == c])
        iv = intervals(fr, S[c])
        print(f'{c}: taps {len(downs)} (period {np.median(np.diff(downs)):.2f}s) from {downs[0]:.2f} to {downs[-1]:.2f}')
        prev_end = downs[0] - 1e-3
        for a, b in iv:
            n = int(((downs > prev_end) & (downs < a - 0.07)).sum())
            print(f'   overheat {a:.2f}-{b:.2f} ({b-a:.2f}s); taps fired since previous: {n}  (over {a-max(prev_end,downs[0]):.2f}s)')
            prev_end = b
