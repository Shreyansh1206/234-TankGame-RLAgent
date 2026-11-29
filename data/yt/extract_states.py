"""Extraction step 2: per-frame game state + button presses for 4-corner (4-player FFA) tank segments.

For every corner4 segment with >= 1 readable button: all frames in [start, end] -> data/yt/states/<video>_<start>.npz with
  t       (n,)            video time
  tank    (n, 4, 4)       [present, gx, gy, heading_deg] per colour order (red, green, blue, yellow), game px of the cropped game area
  shells  list of (n,k,3) flattened: shell_idx (n+1,), shell_xyc (m, 3) = [gx, gy, colour_index]
  press   (n, 4) int8     1 pressed, 0 released, -1 unknown (button not readable)
  meta    json string     video, arena, players, fps, scale
usage: python data/yt/extract_states.py [--workers 6] [--limit N]
"""
import json, os, sys, multiprocessing as mp
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import buttons_calib as bc
import tank_track as tt

COLS = ("red", "green", "blue", "yellow")
OUT = "data/yt/states"; os.makedirs(OUT, exist_ok=True)


def do_segment(s):
    name = f"{OUT}/{s['video']}_{int(s['start'] * 10)}.npz"
    if os.path.exists(name): return name, 0
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(f"data/yt/raw/{s['video']}.mp4")
    W, H, fps = cap.get(3), cap.get(4), cap.get(5) or 30.0
    x0, y0, x1, y1 = s["game_rect"]; box = (int(x0 / 160 * W), int(y0 / 90 * H), int(np.ceil(x1 / 160 * W)), int(np.ceil(y1 / 90 * H)))
    crop = lambda im: im[box[1]:box[3], box[0]:box[2]]
    # static HUD mask from frames spread over the segment
    fr = []
    for t in np.linspace(s["start"], s["end"], 24):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = cap.read()
        if ok: fr.append(crop(im))
    if len(fr) < 5: return name, 0
    sc = fr[0].shape[0] / 720.0; static = tt.static_masks(fr)
    use = {b: tuple(v) for b, v in s["buttons"].items() if s["button_vis"].get(b, 0) >= 0.95}
    i0 = int(round(s["start"] * fps)); n = int(round((s["end"] - s["start"]) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    T = np.zeros(n, np.float32); tank = np.zeros((n, 4, 4), np.float32); press = -np.ones((n, 4), np.int8)
    sh_idx = [0]; sh = []; k = 0; prev = {}
    for k in range(n):
        ok, im = cap.read()
        if not ok: break
        im = crop(im); T[k] = (i0 + k) / fps
        tanks, shells = tt.detect(im, sc, static, prev)
        for ci, c in enumerate(COLS):
            if c in tanks: x, y, h, a = tanks[c]; tank[k, ci] = (1, x, y, h); prev[c] = (x, y, 0)
            elif c in prev: prev[c] = (prev[c][0], prev[c][1], prev[c][2] + 1)
        for c, x, y in shells: sh.append((x, y, COLS.index(c)))
        sh_idx.append(len(sh))
        if use:
            st = bc.classify(im, use)
            for b, v in st.items(): press[k, COLS.index(b)] = 1 if v == "pressed" else (0 if v == "released" else -1)
    n = k + 1 if k + 1 < n else n
    np.savez_compressed(name, t=T[:n], tank=tank[:n], press=press[:n], shell_idx=np.array(sh_idx[:n + 1], np.int32), shells=np.array(sh, np.float32).reshape(-1, 3),
                        meta=json.dumps(dict(video=s["video"], arena=s["arena"], players=s["players"], fps=fps, scale=sc, start=s["start"], end=s["end"], buttons=list(use))))
    cap.release(); return name, n


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    S = [json.loads(l) for l in open("data/yt/segments.jsonl")]
    segs = [s for s in S if s["layout"] == "corner4" and s.get("button_vis") and any(v >= 0.95 for v in s["button_vis"].values())]
    if "--limit" in sys.argv: segs = segs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    print(len(segs), "corner4 segments with a readable button;", round(sum(s["dur"] for s in segs) / 3600, 2), "h", flush=True)
    done = 0; frames = 0
    with mp.Pool(workers) as pool:
        for name, n in pool.imap_unordered(do_segment, segs):
            done += 1; frames += n
            if done % 20 == 0: print(done, "segments,", frames, "frames", flush=True)
    print("done:", done, "segments,", frames, "frames ->", OUT)


if __name__ == "__main__":
    main()
