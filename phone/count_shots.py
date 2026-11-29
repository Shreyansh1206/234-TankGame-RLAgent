"""Count shells launched by a tank during burst commands of an exp_mp recording.
usage: python phone/count_shots.py DIR"""
import json, sys, cv2, numpy as np
sys.path.insert(0, 'phone')
from vision import detect_tanks, detect_bullets

def launches(d, cmd, a, col, rmin=45, rmax=200, extra=2.0):
    L = json.load(open(f'{d}/log.json')); fr = np.array(L['frames']); ev = L['events']
    downs = [e[0] for e in ev if e[1] == 'down' and e[3].get('burst') == cmd]
    u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    pos, ls = None, []
    for i in np.where((fr > downs[0] - 0.3) & (fr < downs[-1] + extra))[0]:
        im = cv2.imread(f'{d}/f{i:04d}.jpg'); T = detect_tanks(im)
        if col in T: pos = np.array(T[col][:2])
        if pos is None: continue
        for b in detect_bullets(im, T):
            r = np.array([b[1], b[2]]) - pos; s = np.linalg.norm(r)
            if rmin < s < rmax and r @ u > 0.85 * s:
                ls.append(fr[i] - s / 630)
    ls = np.sort(ls); cl = []
    for t in ls:
        if cl and t - cl[-1][-1] < 0.05: cl[-1].append(t)
        else: cl.append([t])
    return np.array(downs), np.array([np.median(c) for c in cl if len(c) >= 2])

if __name__ == '__main__':
    d = sys.argv[1]
    L = json.load(open(f'{d}/log.json'))
    for cmd, (x, y, a, Lc) in L['meta']['log']:
        if not cmd.startswith('burst'): continue
        col = cmd.split(':')[1]
        downs, lt = launches(d, cmd, a, col)
        t0 = downs[0]
        print(f'{cmd}: {len(downs)} taps over {downs[-1]-t0:.1f}s -> {len(lt)} shells')
        # shells per 1 s window and gaps
        rel = lt - t0
        print('  shells per second:', [int(((rel >= k) & (rel < k + 1)).sum()) for k in range(int(downs[-1] - t0) + 2)])
        gaps = np.diff(rel); big = np.where(gaps > 0.45)[0]
        print('  gaps > 0.45 s:', [(round(rel[g], 2), round(gaps[g], 2)) for g in big])
