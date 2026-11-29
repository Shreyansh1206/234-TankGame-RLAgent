"""Pass 1 of labelling: keyframe thumbnails for every downloaded video (fast: only keyframes are decoded).
Writes data/yt/thumbs/<id>.npz with: t (s), th (N x 18 x 32 x 3 uint8, game-rect crop), rect (x0,y0,x1,y1 in 160x90 space), W,H, fps.
usage: python data/yt/sample.py [ID ...]   (default: every raw/*.mp4 without thumbs)"""
import json, os, re, subprocess, sys
import cv2, numpy as np, imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
R = "data/yt/raw"; T = "data/yt/thumbs"; os.makedirs(T, exist_ok=True)
TW, TH = 160, 90

def probe(path):
    r = subprocess.run([FF, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"(\d{2,5})x(\d{2,5})", r[r.find("Video:"):]); f = re.search(r"([\d.]+) fps", r)
    return int(m.group(1)), int(m.group(2)), float(f.group(1)) if f else 30.0

def keyframes(path):
    p = subprocess.Popen([FF, "-hide_banner", "-skip_frame", "nokey", "-i", path, "-vf", f"scale={TW}:{TH},showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    ts = [float(x) for x in re.findall(r"pts_time:([\d.]+)", err.decode("utf8", "ignore"))]
    n = len(out) // (TW * TH * 3)
    fr = np.frombuffer(out[: n * TW * TH * 3], np.uint8).reshape(n, TH, TW, 3)
    return np.array(ts[:n]), fr

def game_rect(fr):
    """Bounding box of non-black content (letterbox bars removed), in thumb coordinates."""
    lum = fr.max(3).mean(0)                    # mean over time of per-pixel max channel
    cols = np.nonzero(lum.mean(0) > 14)[0]; rows = np.nonzero(lum.mean(1) > 14)[0]
    if len(cols) < 20 or len(rows) < 10: return 0, 0, TW, TH
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1

def run(vid):
    path = f"{R}/{vid}.mp4"; out = f"{T}/{vid}.npz"
    if os.path.exists(out) or not os.path.exists(path): return
    W, H, fps = probe(path)
    ts, fr = keyframes(path)
    if len(fr) < 3: return
    x0, y0, x1, y1 = game_rect(fr)
    th = np.stack([cv2.resize(f[y0:y1, x0:x1], (32, 18), interpolation=cv2.INTER_AREA) for f in fr])
    np.savez_compressed(out, t=ts, th=th, rect=np.array([x0, y0, x1, y1]), W=W, H=H, fps=fps)

if __name__ == "__main__":
    ids = sys.argv[1:] or [f[:-4] for f in sorted(os.listdir(R)) if re.fullmatch(r"[\w-]{11}\.mp4", f)]
    for v in ids: run(v)
