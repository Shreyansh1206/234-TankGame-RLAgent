"""Extraction step 1: press events from the on-screen buttons, for every segment tagged all_buttons_visible.

For each segment: calibrate the buttons of the video (game-rect crop, same as label_all), classify every frame
(pressed / released / occluded), and convert each button's state sequence into press events (down time, hold time).
Output: data/yt/presses.jsonl, one row per (segment, button):
  {video, start, end, arena, layout, players, button, fps, n_frames, occluded_frac, downs:[t...], holds:[s...]}  (t in seconds of video time)
usage: python data/yt/extract_presses.py [--limit N]
"""
import json, os, sys, collections
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import buttons_calib as bc


def crop_box(rect, W, H):
    x0, y0, x1, y1 = rect
    return int(x0 / 160 * W), int(y0 / 90 * H), int(np.ceil(x1 / 160 * W)), int(np.ceil(y1 / 90 * H))


def segment_states(cap, fps, box, t0, t1, buttons):
    """Every frame in [t0, t1] -> (times, {button: array of 'p'/'r'/'o' codes 1/0/-1})"""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t0 * fps)))
    times, st = [], {n: [] for n in buttons}
    i0 = int(round(t0 * fps)); n = int(round((t1 - t0) * fps))
    for k in range(n):
        ok, im = cap.read()
        if not ok: break
        im = im[box[1]:box[3], box[0]:box[2]]
        s = bc.classify(im, buttons); times.append((i0 + k) / fps)
        for b, v in s.items(): st[b].append(1 if v == "pressed" else (0 if v == "released" else -1))
    return np.array(times), {b: np.array(v, np.int8) for b, v in st.items()}


def events(times, s, fps, max_gap=3):
    """State sequence -> press (down, hold) lists. Occluded frames inside a press/release run (<= max_gap) are bridged."""
    s = s.copy()
    # bridge short occlusions with the previous known state
    last = 0
    for i in range(len(s)):
        if s[i] == -1:
            j = i
            while j < len(s) and s[j] == -1: j += 1
            if j - i <= max_gap and i > 0: s[i:j] = s[i - 1]
        last = s[i]
    downs, holds = [], []
    i = 0
    while i < len(s):
        if s[i] == 1 and (i == 0 or s[i - 1] != 1):
            j = i
            while j < len(s) and s[j] == 1: j += 1
            if i > 0 and j < len(s):        # complete presses only (seen both edges)
                downs.append(float(times[i])); holds.append(float((j - i) / fps))
            i = j
        else: i += 1
    return downs, holds


def main():
    S = [json.loads(l) for l in open("data/yt/segments.jsonl")]
    good = [s for s in S if s.get("button_vis") and any(v >= 0.95 for v in s["button_vis"].values())]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    if limit: good = good[:limit]
    by = collections.defaultdict(list)
    for s in good: by[s["video"]].append(s)
    out = open("data/yt/presses.jsonl", "w"); nrows = 0
    for vid, segs in sorted(by.items()):
        cap = cv2.VideoCapture(f"data/yt/raw/{vid}.mp4")
        W, H, fps = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS) or 30.0
        box = crop_box(segs[0]["game_rect"], int(W), int(H))
        for s in segs:
            use = {b: tuple(v) for b, v in s["buttons"].items() if s["button_vis"].get(b, 0) >= 0.95}
            if not use: continue
            times, st = segment_states(cap, fps, box, s["start"], s["end"], use)
            for b, seq in st.items():
                downs, holds = events(times, seq, fps)
                out.write(json.dumps(dict(video=vid, start=s["start"], end=s["end"], arena=s["arena"], layout=s["layout"], players=s["players"], button=b, fps=fps,
                                          n_frames=len(seq), occluded_frac=round(float((seq == -1).mean()), 4), downs=downs, holds=holds)) + "\n"); nrows += 1
        cap.release(); print(vid, len(segs), "segments", flush=True)
    out.close(); print(nrows, "button rows ->", "data/yt/presses.jsonl")


if __name__ == "__main__":
    main()
