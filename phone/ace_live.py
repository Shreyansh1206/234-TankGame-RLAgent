"""Live: the Ace bot (sim/ace6.py) drives the 3 BLUE tanks of the real 6P game on the phone; a human plays RED.

Loop at 30 Hz:  latest scrcpy frame -> vision (data/yt/team_track.detect_team: 3 red + 3 blue tanks) -> a "shadow" Game6-like
state -> AceTeam6.act() -> touch down/up on the blue buttons (scrcpy multi-touch, one pointer id per button).
Latency compensation: blue headings are predicted forward by LAT seconds of spin (we know each blue tank's spin direction:
measured start spin + one flip per press of ours). Blue ammo is dead-reckoned (1 shell per press, +1 per 1.5 s).
Round handling: a new round is detected when all 6 tanks sit at their spawn points; the bot only presses during a round.
No shell detection yet -> Ace dodging is off. Bricks are re-read every frame (brown pixels in each brick box).

usage: PHONE_SERIAL=D6WWMFAIGYHY8D7D .venv/bin/python phone/ace_live.py [--level 0.6] [--lat 0.12] [--minutes 10]
"""
import argparse, json, math, os, sys, time
import cv2, numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(ROOT, "data/yt"))
import record                                       # noqa: E402
import vision6 as v6                                # noqa: E402
import team_track as tt                             # noqa: E402
from sim.game6 import ARENA, WALLS, BRICKS0, SPAWN, START_SPIN, PALMS, P, TICK   # noqa: E402
from sim.ace6 import AceTeam6                       # noqa: E402

BTN = [(1480, 100), (1480, 360), (1480, 616)]      # blue buttons (video px, notch-LEFT layout = map frame)
SHIFT = 72                                          # notch-RIGHT layout: game drawn 72 px further left
PID = [21, 22, 23]
RED_BTN = [(190, 100), (190, 360), (190, 616)]      # red buttons (map frame); --keys injects these from the laptop keyboard
RED_PID = [11, 12, 13]


class Layout:
    """Raw video frame (1600x720) <-> map frame: map_x = a * raw_x + b (y unchanged).
    phone, cutout left: a=1, b=0 | phone, cutout right: a=1, b=+72 | emulator (no cutout, game stretched ~5% wider): a=0.9512, b=75.5
    `map_x + layout` gives the RAW x to touch (kept as + so the older code reads naturally)."""
    def __init__(self, a=1.0, b=0.0, name="cutout-left"): self.a, self.b, self.name = a, b, name
    def __radd__(self, x): return int(round((x - self.b) / self.a))
    def __eq__(self, o): return isinstance(o, Layout) and self.name == o.name
    def __repr__(self): return self.name


def layout_offset(img):
    left, right = img[:, :50].mean(), img[:, -50:].mean()
    if left < 40 and left < right: return Layout(1.0, 0.0, "cutout-left")
    if right < 40 and right < left: return Layout(1.0, float(SHIFT), "cutout-right")
    return Layout(0.9512, 75.5, "emulator")


def to_map(img, off):
    if not isinstance(off, Layout): off = Layout(1.0, -float(off), "legacy")
    if off.a == 1.0 and off.b == 0.0: return img
    return cv2.warpAffine(img, np.float32([[off.a, 0, off.b], [0, 1, 0]]), (img.shape[1], img.shape[0]))


class K:   # tank record (the fields Game6 / AceTeam6 read)
    def __init__(self, i):
        self.x, self.y, self.a = SPAWN[i]; self.alive = True; self.ammo = 5; self.rot_dir = START_SPIN[i]
        self.team = 0 if i < 3 else 1; self.pressed = False; self.speed = 0.0; self.reload_t = 0.0; self.seen = 0.0
        self.lock_t = 0.0; self.shield_t = 0.0; self.unl_t = 0.0; self.speed_t = 0.0; self.pen = None


class PolicyTeam:
    """Trained team policy driving BLUE on the real phone, with the same bookkeeping as TeamEnv: a queue of `delay` sent-but-not-yet-
    applied actions (the measured phone latency, ~5 ticks, plays the role of the training delay).
    Vision clean-up before every observation:
      own tanks  : heading dead-reckoned from our own applied presses (spin 210 deg/s, press flips the spin, hold = no spin);
                   vision only nudges it (+-20 deg gate, 180-degree flips ignored); re-synced if vision disagrees for >10 ticks
      enemy tanks: heading jumps > 40 deg/tick and front/back flips are rejected unless they persist 3 ticks; positions gated at 60 px/tick
    """
    def __init__(self, S, ckpt, rng, delay=5):
        import torch
        from collections import deque
        from train.ppo_team import Net
        from sim.team_env import ObsBuilder
        torch.set_num_threads(2); self.torch, self.S = torch, S; self.feature_shooter = ckpt == "feature"
        if not self.feature_shooter:
            from train.ppo_team import load_actor
            ck = torch.load(ckpt, map_location="cpu"); self.net = Net(); load_actor(self.net, ck["net"]); self.net.eval()
        else: ck = {}
        self.steps = ck.get("steps", 0); self.ob = ObsBuilder(1, rng, noise=False); self.delay = delay
        self.q = deque([(False, False, False)] * delay); self.applied = (False, False, False)
        self.dr = None                      # own tanks: [heading, rot_dir, prev_applied, disagree_ticks]
        self.vh = [[], [], []]              # recent raw vision headings of own tanks (released ticks only)
        self.ef = {}                        # enemy filter: idx -> [x, y, a, pending_count]
        self.ab = {}                        # enemy alpha-beta position filter: idx -> [x, y, vx, vy]
        self.stats = dict(own_rejects=0, own_resync=0, en_rejects=0); self.shot_log = []

    @staticmethod
    def _ad(a, b): return (a - b + 180.0) % 360.0 - 180.0

    def _filter(self):
        """Vision headings with outlier rejection, using the real elapsed time between frames:
        prediction = last accepted heading + spin * 210 deg/s * dt (no spin while the button is held);
        a reading within 35 deg of the prediction is accepted as is; otherwise rejected (prediction used) unless
        rejections persist 4 frames (then vision wins). Spin direction: flipped by our own applied presses, corrected from vision."""
        S = self.S; now = S.t; dt = min(0.2, max(1e-3, now - getattr(self, "t_last", now - 1 / 30))); self.t_last = now
        if self.dr is None:
            self.dr = [[S.tanks[3 + j].a, S.tanks[3 + j].rot_dir, False, 0] for j in range(3)]
        for j in range(3):
            k = S.tanks[3 + j]; k.a_raw = k.a; h, rd, prev, dis = self.dr[j]; w = self.applied[j]
            if w and not prev: rd = -rd
            pred = h if w else (h + rd * 210.0 * dt + 180.0) % 360.0 - 180.0
            err = self._ad(k.a, pred)
            fs = getattr(self, "fstreak", None) or {}; self.fstreak = fs
            if abs(err) > 135 and fs.get(3 + j, 0) < 6:           # vision front/back ambiguity (~13% of frames): un-flip
                k.a = (k.a + 360.0) % 360.0 - 180.0; err = self._ad(k.a, pred); self.stats["flip"] = self.stats.get("flip", 0) + 1
                fs[3 + j] = fs.get(3 + j, 0) + 1                  # a persistent "flip" = our anchor was the flipped one: re-anchor
            else: fs[3 + j] = 0
            if abs(err) < 35 or dis >= 4:
                if not w and abs(err) < 35 and dt > 0.02:            # learn the spin direction from accepted motion
                    turn = self._ad(k.a, h)
                    if 3 * dt * 30 < abs(turn) < 20 * dt * 30 and (turn > 0) != (rd > 0): rd = 1 if turn > 0 else -1; self.stats["spin_fix"] = self.stats.get("spin_fix", 0) + 1
                h, dis = k.a, 0
            else:
                h, dis = pred, dis + 1; self.stats["own_rejects"] += 1
            self.dr[j] = [h, rd, w, dis]; k.a = h; k.rot_dir = rd
        for i in range(3):                                    # enemy tanks: outlier rejection
            k = S.tanks[i]
            if not k.alive: self.ef.pop(i, None); self.ab.pop(i, None); continue
            f = self.ef.get(i)
            if f is None: self.ef[i] = [k.x, k.y, k.a, 0]; continue
            fs = self.fstreak
            if abs(self._ad(k.a, f[2])) > 135 and fs.get(i, 0) < 6:
                k.a = (k.a + 360.0) % 360.0 - 180.0; self.stats["flip"] = self.stats.get("flip", 0) + 1; fs[i] = fs.get(i, 0) + 1
            else: fs[i] = 0
            jump = abs(self._ad(k.a, f[2])) > 40 or ((k.x - f[0]) ** 2 + (k.y - f[1]) ** 2) > 60 ** 2
            if jump and f[3] < 3:
                f[3] += 1; self.stats["en_rejects"] += 1; k.x, k.y, k.a = f[0], f[1], f[2]
            else:
                big = ((k.x - f[0]) ** 2 + (k.y - f[1]) ** 2) > 60 ** 2
                f[0], f[1], f[2], f[3] = k.x, k.y, k.a, 0
                ab = self.ab.get(i)                             # alpha-beta smoothing: obs velocity = position delta per tick
                if ab is None or big or os.environ.get("NO_SMOOTH"): self.ab[i] = [k.x, k.y, 0.0, 0.0]
                else:
                    px, py = ab[0] + ab[2] * dt, ab[1] + ab[3] * dt; rx, ry = k.x - px, k.y - py
                    ab[0], ab[1] = px + 0.5 * rx, py + 0.5 * ry
                    ab[2] = float(np.clip(ab[2] + 0.2 * rx / dt, -250, 250)); ab[3] = float(np.clip(ab[3] + 0.2 * ry / dt, -250, 250))
                    k.x, k.y = ab[0], ab[1]
                    if math.hypot(ab[2], ab[3]) > 180: k.speed_t = 1.0            # speed power (normal v_max ~145 px/s)
                    else: k.speed_t = max(0.0, k.speed_t - dt)

    def act(self):
        self._filter()
        o = self.ob.build(self.S, list(self.q), self.delay, self.applied); self.last_obs = o
        if self.feature_shooter:                         # diagnostic: fire exactly when the would-hit feature says so
            hit = o["ene"][:, :, 11].max(1) > 0.5; ammo = o["self"][:, 12] > 0
            a = tuple(bool(h and m) for h, m in zip(hit, ammo))
            for j in range(3):
                if a[j] and not self.q[-1][j]:
                    k = self.S.tanks[3 + j]; m = int(o["ene"][j, :, 11].argmax()); e = self.S.tanks[m]
                    self.shot_log.append(dict(n=getattr(self.S, "nframe", -1), t=round(self.S.t, 3), slot=j, x=round(k.x), y=round(k.y), h_est=round(k.a, 1),
                                              h_raw=round(getattr(k, "a_raw", k.a), 1), rot=k.rot_dir, tgt=m, tx=round(e.x), ty=round(e.y),
                                              bearing=round(math.degrees(math.atan2(e.y - k.y, e.x - k.x)), 1)))
            self.q.append(a); self.applied = self.q.popleft(); return list(a)
        with self.torch.no_grad():
            p = self.torch.sigmoid(self.net.logits({k: self.torch.as_tensor(o[k]).unsqueeze(0) for k in ("self", "ene", "mate", "shell", "crate", "alive")}))[0]
        a = tuple(bool(x) for x in (self.torch.rand(3) < p))
        self.q.append(a); self.applied = self.q.popleft(); return list(a)


class Shadow:
    def __init__(self):
        self.p = P(); self.reset(0.0)
        m = np.zeros((720, 1600), np.uint8); x0, y0, x1, y1 = map(int, ARENA); m[y0:y1, x0:x1] = 255
        for w in WALLS: m[w[1]:w[3], w[0]:w[2]] = 0
        self.mask = {"red": m, "blue": m}
        mh = cv2.resize(m, (800, 360), interpolation=cv2.INTER_NEAREST); self.mask_h = {"red": mh, "blue": mh}

    def reset(self, now):
        self.t = 0.0; self.t0 = now; self.tanks = [K(i) for i in range(6)]; self.bricks = [list(b) for b in BRICKS0]
        self.shells = []; self.score = [0, 0]; self.over = False; self.palms = list(PALMS); self.crates = []
        self.extras = v6.Extras(); self.pens = v6.PenTracker(); self._score_announced = False

    def update(self, img, now):
        small = cv2.resize(img, (800, 360), interpolation=cv2.INTER_AREA); hsv_h = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        d = tt.detect_team(small, 0.5, self.mask_h)
        for team, col in ((0, "red"), (1, "blue")):
            dets = list(d.get(col, []))
            idx = [3 * team + j for j in range(3)]
            # greedy nearest assignment to the previous positions (gate 90 px)
            pairs = sorted(((math.hypot(x - self.tanks[i].x, y - self.tanks[i].y), i, n) for i in idx for n, (x, y, h, a) in enumerate(dets)))
            used_i, used_n = set(), set()
            for dist, i, n in pairs:
                if i in used_i or n in used_n or dist > 90: continue
                k = self.tanks[i]; x, y, h, _ = dets[n]; k.x, k.y = x, y; k.a = h; k.seen = now; used_i.add(i); used_n.add(n)
            # a detection inside our pen that matched nobody = a revived tank: give it the slot unseen the longest
            for n, (x, y, h, _) in enumerate(dets):
                if n in used_n or not v6.in_pen(team, x, y): continue
                free = [i for i in idx if i not in used_i]
                if free:
                    i = min(free, key=lambda i_: self.tanks[i_].seen); k = self.tanks[i]; k.x, k.y, k.a, k.seen = x, y, h, now; used_i.add(i)
        # pens: lock time + kill counting; powers we can see (shield); crates; shells
        for i, k in enumerate(self.tanks):
            k.lock_t = self.pens.update(i, k.team, k.x, k.y, now); k.alive = k.lock_t <= 0
            k.pen = v6.in_pen(k.team, k.x, k.y)
        self._nocr = getattr(self, "_nocr", 0) + 1
        if self._nocr % 10 == 0:                               # HUD score digits = ground truth (two equal reads in a row)
            r = v6.read_score(img)
            if None not in r and r == getattr(self, "_last_ocr", None):
                if list(r) != self.pens.score: self.pens.score = list(r); self.ocr_fix = getattr(self, "ocr_fix", 0) + 1
            self._last_ocr = r
        self.score = list(self.pens.score)
        ex = self.extras.update(img, now, {i: (k.x, k.y) for i, k in enumerate(self.tanks)}, hsv_half=hsv_h)
        for i, k in enumerate(self.tanks): k.shield_t = 3.0 if ex["shield"].get(i) else 0.0
        self.crates = ex["crates"]
        self.shells = [[x, y, vx, vy, 3 * team] for x, y, vx, vy, team in ex["shells"]]
        keep = []
        for b in self.bricks:
            x0, y0 = int((b[0] - b[2] / 2 + 4) / 2), int((b[1] - b[3] / 2 + 4) / 2); x1, y1 = int((b[0] + b[2] / 2 - 4) / 2), int((b[1] + b[3] / 2 - 4) / 2)
            h = hsv_h[y0:y1, x0:x1]; brown = ((h[..., 0] > 8) & (h[..., 0] < 22) & (h[..., 1] > 90) & (h[..., 2] > 120)).mean()
            if brown > 0.35: keep.append(b)
        self.bricks = keep
        return d

    def at_spawn(self, d):
        pts = [(x, y) for x, y, _, _ in d.get("red", []) + d.get("blue", [])]
        near = sum(1 for sx, sy, _ in SPAWN if pts and min(math.hypot(x - sx, y - sy) for x, y in pts) < 22)
        return near >= 5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--level", type=float, default=0.6); ap.add_argument("--lat", type=float, default=0.12)
    ap.add_argument("--minutes", type=float, default=10.0); ap.add_argument("--out", default="captures/ace_live"); ap.add_argument("--win-width", type=int, default=0); ap.add_argument("--policy", default=None, help="checkpoint: the trained agent drives blue instead of the Ace"); ap.add_argument("--delay", type=int, default=5); ap.add_argument("--auto-replay", action="store_true"); ap.add_argument("--save-frames", default=None); ap.add_argument("--red-ace", type=float, default=None, help="Ace level driving RED (fully automatic eval)"); ap.add_argument("--results", default=None); ap.add_argument("--keys", action="store_true", help="human plays RED from the laptop keyboard (Q/A/Z) through the same touch stream"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); log = open(f"{a.out}/log_{int(time.time())}.jsonl", "w")
    rng = np.random.default_rng(); S = Shadow(); S.off = Layout(); red_bot = None; red_held = [False] * 3; ace = None; in_round = False; joined = False; hprev = [None] * 6; held = [False] * 3; last_spawn_seen = -9.0
    with record.client() as c:
        print("connected; waiting for a round to start (all 6 tanks at spawn) ...", flush=True)
        t_end = time.time() + a.minutes * 60; nxt = time.time(); fi = -1; nframe = 0; end_n = 0; t_out = time.time()
        if a.keys:
            import pygame
            pygame.init(); dw = pygame.display.get_desktop_sizes()[0][0]; WW = a.win_width or int(dw * 0.85); WH = WW * 9 // 20
            win = pygame.display.set_mode((WW, WH + 50), pygame.RESIZABLE); pygame.display.set_caption("Tanks 6P live - you are RED: hold Q / A / Z   (P = play/replay, F = fullscreen, ESC = quit)"); full = False
            font = pygame.font.SysFont(None, 34); KEYS = [(pygame.K_q, pygame.K_i, pygame.K_1, pygame.K_UP, pygame.K_LSHIFT), (pygame.K_a, pygame.K_k, pygame.K_SPACE, pygame.K_LEFT, pygame.K_LCTRL), (pygame.K_z, pygame.K_m, pygame.K_RIGHT, pygame.K_DOWN, pygame.K_LALT)]; rheld = [False] * 3
        while time.time() < t_end:
            nxt += TICK; time.sleep(max(0.0, nxt - time.time()))
            if a.keys:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE): t_end = 0
                    if e.type == pygame.VIDEORESIZE and not full:
                        WW = max(400, min(e.w, (e.h - 50) * 20 // 9)); WH = WW * 9 // 20; win = pygame.display.set_mode((WW, WH + 50), pygame.RESIZABLE)
                    if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                        full = not full
                        if full:
                            win = pygame.display.set_mode((0, 0), pygame.FULLSCREEN); fw, fh = win.get_size(); WW = min(fw, (fh - 50) * 20 // 9); WH = WW * 9 // 20
                        else:
                            WW = int(dw * 0.85); WH = WW * 9 // 20; win = pygame.display.set_mode((WW, WH + 50), pygame.RESIZABLE)
                    if e.type == pygame.KEYDOWN and e.key == pygame.K_p:      # tap the end-screen play / replay button
                        px = 976 + S.off; c.down(px, 360, 30); time.sleep(0.12); c.up(px, 360, 30)
                kp = pygame.key.get_pressed()
                for j in range(3):
                    want = any(kp[key] for key in KEYS[j])
                    if want != rheld[j]:
                        (c.down if want else c.up)(RED_BTN[j][0] + S.off, RED_BTN[j][1], RED_PID[j]); rheld[j] = want
                fr, _, _ = c.latest()
                if fr is not None:
                    rgb = cv2.cvtColor(cv2.resize(fr, (WW, WH)), cv2.COLOR_BGR2RGB); win.blit(pygame.image.frombuffer(rgb.tobytes(), (WW, WH), "RGB"), (0, 0))
                pygame.draw.rect(win, (30, 30, 30), (0, WH, win.get_width(), 50))
                for j in range(3): pygame.draw.circle(win, (255, 255, 255) if rheld[j] else (150, 30, 30), (40 + 70 * j, WH + 25), 20); win.blit(font.render("QAZ"[j], True, (0, 0, 0)), (31 + 70 * j, WH + 13))
                names = " ".join(pygame.key.name(i) for i in range(len(kp)) if kp[i])[:60]
                win.blit(font.render((("IN ROUND - " + ("AGENT (blue)" if a.policy else "Ace (blue) level %.1f" % a.level)) if in_round else "waiting - press P to start") + "   keys held: " + names, True, (220, 220, 220)), (260, WH + 13)); pygame.display.flip()
            img, fi_new, _ = c.latest()
            if img is None or fi_new == fi: continue
            fi = fi_new; now = time.time(); nframe += 1
            if img.shape[0] > img.shape[1]: continue                     # portrait (left the game / rotated): skip
            if img.shape[:2] != (720, 1600): img = cv2.resize(img, (1600, 720))
            if nframe % 30 == 1:
                o = layout_offset(img)
                if o != getattr(S, "off", None): S.off = o; print("layout offset", o, flush=True)
            mapimg = to_map(img, S.off); d = S.update(mapimg, now); S.nframe = nframe
            if a.save_frames and nframe % 2 == 0:
                os.makedirs(a.save_frames, exist_ok=True); cv2.imwrite(f"{a.save_frames}/f{nframe:05d}.jpg", mapimg, [cv2.IMWRITE_JPEG_QUALITY, 85])
            first_join = (not a.keys and not joined and len(d.get("red", [])) >= 1 and len(d.get("blue", [])) >= 1)
            if in_round: t_out = now
            elif now - t_out > 8.0:                                  # watchdog: out of a round for 8 s
                h_ = cv2.cvtColor(mapimg[300:420, 560:680], cv2.COLOR_BGR2HSV)
                on_end = ((h_[..., 0] > 80) & (h_[..., 0] < 100) & (h_[..., 1] > 120) & (h_[..., 2] > 150)).mean() > 0.35
                if on_end and a.auto_replay:
                    px = 976 + S.off; c.down(px, 360, 30); time.sleep(0.12); c.up(px, 360, 30); print("  watchdog: replay tapped", flush=True); t_out = now
                elif not on_end and len(d.get("red", [])) >= 2 and len(d.get("blue", [])) >= 2:
                    first_join = True; print("  watchdog: re-joining a running round", flush=True)
            if first_join or (S.at_spawn(d) and now - last_spawn_seen > 3.0 and not in_round):
                joined = True
                S.reset(now)
                for team, col in ((0, "red"), (1, "blue")):          # seed slots from the current detections (y order)
                    for j, (x, y, h, _) in enumerate(sorted(d.get(col, []), key=lambda e: e[1])[:3]):
                        k = S.tanks[3 * team + j]; k.x, k.y, k.a, k.seen = x, y, h, now
                red_bot = AceTeam6(S, 0, rng, level=a.red_ace) if a.red_ace is not None else None; red_held = [False] * 3
                if a.policy: ace = PolicyTeam(S, a.policy, rng, a.delay)
                else: ace = AceTeam6(S, 1, rng, level=a.level); ace.dodge_p = 0.0
                in_round = True; last_spawn_seen = now; hprev = [None] * 6
                for j in range(3):
                    if held[j]: c.up(BTN[j][0] + S.off, BTN[j][1], PID[j]); held[j] = False
                print(f"round start detected ({'agent ' + a.policy if a.policy else 'Ace level %.1f' % a.level})", flush=True)
            if not in_round: continue
            S.t = now - S.t0
            # spin direction of each released blue tank from the observed heading change (self-corrects any desync)
            for j in range(6):
                k = S.tanks[j]
                if hprev[j] is not None and not (j >= 3 and held[j - 3]) and k.alive:
                    dh = (k.a - hprev[j] + 180) % 360 - 180
                    if 2.0 < abs(dh) < 15.0: k.rot_dir = 1 if dh > 0 else -1
                hprev[j] = k.a
            # ammo dead-reckoning for blue
            for j in range(3):
                k = S.tanks[3 + j]
                if k.ammo < 5:
                    k.reload_t += TICK
                    if k.reload_t >= 1.5: k.reload_t -= 1.5; k.ammo += 1
                else: k.reload_t = 0.0
            hud_ammo = v6.read_blue_ammo(mapimg)                    # true ammo from the HUD bars (also right during unlimited ammo)
            for j, n_ in enumerate(v6.read_red_ammo(mapimg)): S.tanks[j].ammo = n_      # enemy ammo is part of the agent's observation
            for j in range(3):
                k = S.tanks[3 + j]
                if hud_ammo[j] > getattr(k, "hud_ammo", hud_ammo[j]): k.reload_t = 0.0
                k.hud_ammo = hud_ammo[j]; k.ammo = hud_ammo[j]
            # latency compensation: blue headings advanced by LAT of spin while released
            raw = [S.tanks[3 + j].a for j in range(3)]
            for j in range(3):
                k = S.tanks[3 + j]
                if not held[j] and not a.policy: k.a = (k.a + k.rot_dir * 210.0 * a.lat + 180) % 360 - 180
            act = ace.act()
            if red_bot is not None:
                ra = red_bot.act()
                for j in range(3):
                    if bool(ra[j]) != red_held[j]:
                        (c.down if ra[j] else c.up)(RED_BTN[j][0] + S.off, RED_BTN[j][1], RED_PID[j]); red_held[j] = bool(ra[j])
            for j in range(3):
                S.tanks[3 + j].a = raw[j]
                k = S.tanks[3 + j]
                if act[j] and not held[j]:
                    c.down(BTN[j][0] + S.off, BTN[j][1], PID[j]); held[j] = True; k.rot_dir = -k.rot_dir
                    if k.ammo > 0: k.ammo -= 1
                elif not act[j] and held[j]:
                    c.up(BTN[j][0] + S.off, BTN[j][1], PID[j]); held[j] = False
            def _cy(y0, y1, x0, x1):
                h_ = cv2.cvtColor(mapimg[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
                return ((h_[..., 0] > 80) & (h_[..., 0] < 100) & (h_[..., 1] > 120) & (h_[..., 2] > 150)).mean()
            # end screen = BOTH big cyan buttons (list + play), 2 frames in a row (a shielded tank alone used to trigger it)
            endc = _cy(300, 420, 560, 680) > 0.35 and max(_cy(300, 420, 880, 1000), _cy(330, 390, 940, 1010)) > 0.2
            end_n = (end_n + 1) if endc else 0
            if end_n >= 2 and S.t > 3.0:
                ocr = v6.read_score(mapimg)
                print(f"end screen at t={S.t:.1f}s  vision score red {S.score[0]} blue {S.score[1]}  HUD {ocr}", flush=True); in_round = False
                if a.results:
                    cv2.imwrite(a.results.replace(".jsonl", "") + f"_end{nframe:06d}.jpg", mapimg)
                    with open(a.results, "a") as rf: rf.write(json.dumps(dict(t_end=round(S.t, 1), red=S.score[0], blue=S.score[1], hud=ocr, red_ace=a.red_ace, policy=a.policy, delay=a.delay)) + "\n")
                if red_bot is not None:
                    for j in range(3):
                        if red_held[j]: c.up(RED_BTN[j][0] + S.off, RED_BTN[j][1], RED_PID[j]); red_held[j] = False
                for j in range(3):
                    if held[j]: c.up(BTN[j][0] + S.off, BTN[j][1], PID[j]); held[j] = False
                if a.policy and hasattr(ace, "stats"): print("  vision clean-up stats:", ace.stats, flush=True)
                if getattr(ace, "shot_log", None) and a.results:
                    with open(a.results.replace(".jsonl", "_shots.jsonl"), "a") as sf:
                        for r_ in ace.shot_log: sf.write(json.dumps(r_) + "\n")
                if a.auto_replay:
                    time.sleep(2.0); px = 976 + S.off; c.down(px, 360, 30); time.sleep(0.12); c.up(px, 360, 30); print("  replay tapped", flush=True)
                continue
            red_alive = sum(k.alive for k in S.tanks[:3]); blue_alive = sum(k.alive for k in S.tanks[3:])
            log.write(json.dumps(dict(t=round(S.t, 3), act=act, tanks=[(round(k.x), round(k.y), round(k.a), k.alive, round(k.lock_t, 1), k.shield_t > 0) for k in S.tanks], bricks=len(S.bricks), crates=len(S.crates), shells=len(S.shells), score=S.score, dr=[[round(v[0], 1), v[1]] for v in (getattr(ace, 'dr', None) or [])], applied=list(getattr(ace, 'applied', ())))) + "\n")
            if max(S.score) >= 3 and S.t > 3.0:
                if not getattr(S, "_score_announced", False): print(f"3 kills reached (vision): red {S.score[0]} blue {S.score[1]} at t={S.t:.1f}s", flush=True); S._score_announced = True
                for j in range(3):
                    if held[j]: c.up(BTN[j][0] + S.off, BTN[j][1], PID[j]); held[j] = False
        for j in range(3):
            if held[j]: c.up(BTN[j][0] + S.off, BTN[j][1], PID[j])
    print("done")


if __name__ == "__main__":
    main()
