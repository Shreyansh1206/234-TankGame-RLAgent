"""Annotated preview clips: tracked tanks (circle+barrel), moving shells, and detected button states, over the real footage."""
import glob, json, sys, numpy as np, cv2
sys.path.insert(0, "data/yt")
import build_dataset as bd
COLS = ("red", "green", "blue", "yellow"); BGR = {"red": (60, 60, 255), "green": (60, 220, 60), "blue": (255, 120, 40), "yellow": (40, 230, 255)}
S = [json.loads(l) for l in open("data/yt/segments.jsonl")]
def make(f, out, seconds=14, skip=3):
    d = np.load(f); meta = json.loads(str(d["meta"])); fps = meta["fps"]; sc = meta["scale"]; n = len(d["t"]); tank = d["tank"]; press = d["press"]
    seg = [s for s in S if s["video"] == meta["video"] and abs(s["start"] - meta["start"]) < 0.2][0]
    cap = cv2.VideoCapture(f"data/yt/raw/{meta['video']}.mp4"); W, H = cap.get(3), cap.get(4); x0, y0, x1, y1 = seg["game_rect"]
    box = (int(x0 / 160 * W), int(y0 / 90 * H), int(np.ceil(x1 / 160 * W)), int(np.ceil(y1 / 90 * H)))
    present = tank[:, :, 0] > 0.5; hd = np.zeros((n, 4))
    for c in range(4):
        _, pr = bd.fill_gaps(tank[:, c, 1], present[:, c].copy()); pk = press[:, c] if (press[:, c] >= 0).mean() > 0.9 else None
        hd[:, c], _ = bd.clean_heading(tank[:, c, 3], pr, pk)
    start = max(0, n // 2 - int(seconds * fps / 2)); end = min(n, start + int(seconds * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(d["t"][start] * fps)))
    vw = None
    for k in range(start, end):
        ok, im = cap.read()
        if not ok: break
        im = im[box[1]:box[3], box[0]:box[2]].copy()
        for c in range(4):
            if present[k, c]:
                p = (int(tank[k, c, 1] * sc), int(tank[k, c, 2] * sc)); cv2.circle(im, p, int(24 * sc), BGR[COLS[c]], 2)
                a = math.radians(hd[k, c]) if False else np.radians(hd[k, c]); cv2.line(im, p, (int(p[0] + 34 * sc * np.cos(a)), int(p[1] + 34 * sc * np.sin(a))), (0, 0, 0), 2)
        for (x, y, col) in d["shells"][d["shell_idx"][k]:d["shell_idx"][k + 1]]:
            cv2.circle(im, (int(x * sc), int(y * sc)), 4, (255, 255, 255), 1)
        for c in range(4):                                                   # button state squares (green = pressed, gray = released, black = unknown)
            col = (0, 255, 0) if press[k, c] == 1 else ((120, 120, 120) if press[k, c] == 0 else (0, 0, 0))
            cv2.rectangle(im, (6 + 22 * c, im.shape[0] - 22), (22 + 22 * c, im.shape[0] - 6), col, -1); cv2.rectangle(im, (6 + 22 * c, im.shape[0] - 22), (22 + 22 * c, im.shape[0] - 6), BGR[COLS[c]], 2)
        cv2.putText(im, f"{meta['arena']} {meta['video']}", (6, 16), 0, 0.5, (0, 0, 0), 3); cv2.putText(im, f"{meta['arena']} {meta['video']}", (6, 16), 0, 0.5, (255, 255, 255), 1)
        if vw is None: vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (im.shape[1], im.shape[0]))
        vw.write(im)
    if vw: vw.release()
import math
files = sorted(glob.glob("data/yt/states/*.npz")); want = {}
for f in files:
    m = json.loads(str(np.load(f)["meta"]))
    if (np.load(f)["tank"][:, :, 0].mean(0) > 0.3).sum() < 3: continue
    if (np.load(f)["press"] >= 0).any(0).sum() < 2: continue
    want.setdefault(m["arena"], f)
for arena, f in want.items():
    make(f, f"data/yt/preview/{arena}.mp4"); print(arena, f)
