"""Match each tap to a fired shell (or not) for every tank in an exp_mp recording.
A shell counts as launched by tank C if it is seen 35-140 px from C; launch time = t - (dist-28)/630.
usage: python phone/tap_fire.py DIR"""
import json, sys, cv2, numpy as np
sys.path.insert(0, 'phone')
from vision import detect_tanks, detect_bullets

def analyse(d):
    L = json.load(open(f'{d}/log.json')); fr = np.array(L['frames']); ev = L['events']
    cols = sorted({e[2] for e in ev if e[1] == 'down'})
    last, launches = {}, {c: [] for c in cols}
    for i in range(len(fr)):
        im = cv2.imread(f'{d}/f{i:04d}.jpg'); T = detect_tanks(im)
        for c in cols:
            if c in T: last[c] = np.array(T[c][:2])
        B = detect_bullets(im, T)
        for b in B:
            p = np.array([b[1], b[2]])
            dists = {c: np.linalg.norm(p - last[c]) for c in cols if c in last}
            if not dists: continue
            c = min(dists, key=dists.get); dd = dists[c]
            if 35 < dd < 140:
                launches[c].append(fr[i] - (dd - 28) / 630)
    res = {}
    for c in cols:
        ls = np.sort(launches[c]); cl = []
        for t in ls:
            if cl and t - cl[-1][-1] < 0.05: cl[-1].append(t)
            else: cl.append([t])
        shots = np.array([np.median(x) for x in cl if len(x) >= 2])
        downs = np.array([e[0] for e in ev if e[1] == 'down' and e[2] == c])
        fired = np.array([bool(len(shots)) and np.min(np.abs(shots - (t + 0.07))) < 0.06 for t in downs])
        res[c] = (downs, fired, shots)
    return res

if __name__ == '__main__':
    for c, (downs, fired, shots) in analyse(sys.argv[1]).items():
        s = ''.join('|' if f else '.' for f in fired)
        print(f'{c}: {len(downs)} taps, {fired.sum()} fired; first tap {downs[0]:.2f}')
        # runs
        runs, k = [], 0
        while k < len(fired):
            j = k
            while j < len(fired) and fired[j] == fired[k]: j += 1
            runs.append((('FIRE' if fired[k] else 'none'), j - k, round(downs[k], 2), round(downs[j - 1], 2)))
            k = j
        for r in runs: print('   ', r)
