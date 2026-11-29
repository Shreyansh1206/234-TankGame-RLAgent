"""Centre-crop thumbnails (arena interior, no corner buttons / side HUD): data/yt/thumbs2/<id>.npz with t, ct (N x 34 x 48 x 3).
Uses the old thumbs' game rect and timestamps order (re-decodes keyframes)."""
import os, re, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import sample as S
OUT = "data/yt/thumbs2"; os.makedirs(OUT, exist_ok=True)
def run(vid):
    out = f"{OUT}/{vid}.npz"; path = f"{S.R}/{vid}.mp4"
    if os.path.exists(out) or not os.path.exists(path): return
    ts, fr = S.keyframes(path)
    if len(fr) < 3: return
    x0, y0, x1, y1 = S.game_rect(fr); ct = []
    for f in fr:
        g = f[y0:y1, x0:x1]; h, w = g.shape[:2]
        c = g[int(0.14 * h):int(0.86 * h), int(0.22 * w):int(0.78 * w)]
        ct.append(cv2.resize(c, (48, 34), interpolation=cv2.INTER_AREA))
    np.savez_compressed(out, t=ts, ct=np.stack(ct))
if __name__ == "__main__":
    ids = sys.argv[1:] or [f[:-4] for f in sorted(os.listdir(S.R)) if re.fullmatch(r"[\w-]{11}\.mp4", f)]
    for v in ids: run(v)
