"""Pass 2 of labelling: segments of tank-arena footage + button-visibility tags + dataset stats.

Inputs : data/yt/thumbs/*.npz (sample.py), data/yt/cluster_labels.npy + cluster_ids.json (cluster.py),
         data/yt/cluster_names.json  {cluster_id: {kind, game, layout, players, mode, arena}}   (named by review of montages),
         data/yt/selected.json (video metadata), data/yt/raw/*.mp4
Output : data/yt/segments.jsonl (one row per segment), data/yt/videos.jsonl (one row per video), data/yt/stats.txt
usage  : python data/yt/label_all.py
"""
import collections, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import buttons_calib as bc

EXPECT = {"corner4": 4, "side6": 6}
GAP = 12.0            # seconds: samples of the same label closer than this are merged into one segment
MIN_DUR = 8.0         # seconds: shorter segments are dropped
STEP = 0.5            # seconds between frames used for button states


def load():
    ids = json.load(open("data/yt/cluster_ids.json")); sn = json.load(open("data/yt/sample_names.json"))   # per-sample verified arena label (or null)
    meta = {x["id"]: x for x in json.load(open("data/yt/selected.json"))}
    per = collections.defaultdict(list)
    for (vid, t), nm in zip(ids, sn): per[vid].append((t, nm))
    return per, None, meta


def key(nm):
    return (nm.get("game"), nm.get("layout"), nm.get("players"), nm.get("mode"), nm.get("arena"))


def segments(samples, names):
    """samples [(t, cluster)] -> [(t0, t1, namedict)] for tank-arena clusters only; merges same-label runs across small gaps."""
    samples = sorted(samples); segs = []
    for t, nm in samples:
        if not nm: continue
        if segs and key(segs[-1][2]) == key(nm) and t - segs[-1][1] <= GAP: segs[-1][1] = t
        else: segs.append([t, t, nm])
    return [(a, b, nm) for a, b, nm in segs if b - a >= MIN_DUR]


def frames_at(path, t0, t1, step=STEP, rect=None):
    """Frames from t0..t1; `rect` = (x0,y0,x1,y1) in 160x90 thumb coordinates -> crop to the game area (letterbox bars removed)."""
    cap = cv2.VideoCapture(path); out = []
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    box = None
    if rect is not None:
        x0, y0, x1, y1 = rect; box = (int(x0 / 160 * W), int(y0 / 90 * H), int(np.ceil(x1 / 160 * W)), int(np.ceil(y1 / 90 * H)))
    t = t0
    while t <= t1:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, im = cap.read()
        if ok: out.append((t, im[box[1]:box[3], box[0]:box[2]] if box else im))
        t += step
    cap.release(); return out


def main():
    per, names, meta = load(); segs_out, vids_out = [], []
    for vid, samples in sorted(per.items()):
        path = f"data/yt/raw/{vid}.mp4"; m = meta.get(vid, {})
        th = np.load(f"data/yt/thumbs/{vid}.npz"); W, H, fps = int(th["W"]), int(th["H"]), float(th["fps"])
        segs = segments(samples, names); rect = tuple(int(v) for v in th["rect"])
        # calibrate buttons once per (video, layout) from that layout's own arena frames
        calib = {}
        for layout in {nm["layout"] for _, _, nm in segs if nm.get("layout") in EXPECT}:
            fr = []
            for a, b, nm in segs:
                if nm["layout"] == layout: fr += [im for _, im in frames_at(path, a, b, step=max(2.0, (b - a) / 20), rect=rect)]
            if len(fr) >= 3: calib[layout] = bc.find_buttons(fr, layout)
        for a, b, nm in segs:
            row = dict(video=vid, channel=m.get("channel"), title=m.get("title"), start=round(a, 1), end=round(b, 1), dur=round(b - a, 1),
                       res=f"{W}x{H}", game_rect=list(rect), fps=fps, game=nm["game"], layout=nm.get("layout"), players=nm.get("players"), mode=nm.get("mode"), arena=nm.get("arena"))
            lay = nm.get("layout"); exp = EXPECT.get(lay)
            if exp:
                btn = calib.get(lay, {}); row.update(buttons_expected=exp, buttons_found=len(btn))
                if btn:
                    fr = frames_at(path, a, b, rect=rect); tot = 0; allok = 0; pressed = total_states = 0; per = {k: 0 for k in btn}
                    for _, im in fr:
                        st = bc.classify(im, btn); tot += 1
                        allok += (len(btn) == exp) and all(v != "occluded" for v in st.values())
                        pressed += sum(v == "pressed" for v in st.values()); total_states += len(st)
                        for k, v in st.items(): per[k] += (v != "occluded")
                    row.update(visible_frac=round(allok / max(1, tot), 3), pressed_frac=round(pressed / max(1, total_states), 3),
                               button_vis={k: round(v / max(1, tot), 3) for k, v in per.items()}, buttons={k: [round(x, 1) for x in v] for k, v in btn.items()})
                    row["all_buttons_visible"] = bool(len(btn) == exp and row["visible_frac"] >= 0.95)
                else:
                    row.update(visible_frac=0.0, all_buttons_visible=False, button_vis={}, buttons={})
            else:
                row.update(buttons_expected=None, buttons_found=None, visible_frac=None, all_buttons_visible=None)   # layout not calibrated yet
            segs_out.append(row)
        vids_out.append(dict(video=vid, channel=m.get("channel"), title=m.get("title"), dur=m.get("duration"), res=f"{W}x{H}", fps=fps,
                             n_segments=len(segs), tank_seconds=round(sum(b - a for a, b, _ in segs), 1)))
        print(vid, len(segs), "segments", flush=True)
    with open("data/yt/segments.jsonl", "w") as f:
        for r in segs_out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("data/yt/videos.jsonl", "w") as f:
        for r in vids_out: f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
