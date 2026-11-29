"""Live bridge driven by the EXACT game state exported by the modded game (phone/game_state.py), no vision.

The trained team policy drives BLUE (touch injection via scrcpy, same buttons as ace_live); optionally an Ace bot drives RED
(--red-ace L) or the human plays red on the device. One decision per exported game step (30/s).

usage: PHONE_SERIAL=emulator-5554 python phone/state_live.py --policy runs/t2_aws/ck333.pt --red-ace 0.6 --minutes 10 \
           --auto-replay --results captures/state_live/r1.jsonl
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("SIM6", "x")          # exact geometry / release-flip semantics in the observation code
import numpy as np

sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import record                                                  # noqa: E402
from game_state import StateStream, RED, BLUE, to_map, heading_map, SX   # noqa: E402
from ace_live import K, PolicyTeam, BTN, PID, RED_BTN, RED_PID, layout_offset, Layout   # noqa: E402
from sim.game6 import P, PALMS, BRICKS0, PENS, TICK             # noqa: E402
from sim.ace6 import AceTeam6                                   # noqa: E402

ORDER = list(RED) + list(BLUE)                                  # slot i <-> game object (spawn y order, = button order)
SHIELD_STEPS = 240


ROOM_MAP = {"rmTank6P": "1", "rmTank6P2": "2", "rmTank6P3": "3", "rmTank6P4": "4", "rmTank6P5": "5"}


def set_map(m, ckpt=None):
    """Switch every map-dependent module (exact engine constants, obs code, net dims, aim assist) to map m; the flag
    observation layout follows the checkpoint (pre-navigation checkpoints have a 68-wide self vector)."""
    import importlib, sim.game6x, sim.aimassist, sim.team_env, train.ppo_team
    os.environ["MAP6"] = m
    if ckpt and ckpt != "flagbot" and m in ("3", "4", "5"):
        import torch
        w = torch.load(ckpt, map_location="cpu")["net"]["f_self.0.weight"]
        os.environ["FLAG_NAV"] = "0" if w.shape[1] == 68 else "1"
    import sim.nav, sim.flagbot, sim.safety
    for mod in (sim.game6x, sim.nav, sim.flagbot, sim.aimassist, sim.safety, sim.team_env, train.ppo_team): importlib.reload(mod)


class StateShadow:
    """Game6-like view (map frame) filled from the exported state; geometry from the CURRENT map (sim.game6x)."""
    def __init__(self):
        self.p = P(); self.reset()
        if os.environ.get("SIM6") == "x":                   # obs features with the real shell kinematics (see TeamEnv._sample_params)
            self.p.shell_spawn = 0.0; self.p.shell_speed = 655.0; self.p.palm_mode = "destroy"; self.p.tank_r = 24.0

    @staticmethod
    def gx():
        return sys.modules["sim.game6x"]

    def reset(self):
        gx = self.gx()
        self.tanks = [K(i) for i in range(6)]; self.shells = []; self.crates = []
        self.bricks = [list(b) for b in gx.BRICKS0_MAP]; self.palms = list(gx.PALMS_MAP); self.score = [0, 0]; self.t = 0.0
        self.over = False; self.shield_since = {}; self.n = 0; self.flag_owner = {0: None, 1: None}
        if gx.FLAG:
            self.homes = {t: (gx.to_map_x(gx.FLAG_R[t][0]), gx.FLAG_R[t][1]) for t in (0, 1)}; self.flags = dict(self.homes)

    def update(self, d):
        gx = self.gx()
        self.t = 90.0 - d["time_left"]; self.score = [d["score"][0], d["score"][1]]; self.n = d["step"]
        if gx.FLAG: self.t = d["step"] / 30.0                    # flag rooms have no timer: time since the round started (as in the sim)
        gates = [(to_map(x, y), al) for x, y, al in d["gates"]]
        for i, nm in enumerate(ORDER):
            t = d["tanks"].get(nm)
            if t is None: continue
            k = self.tanks[i]; k.x, k.y = to_map(t["x"], t["y"]); k.a = heading_map(t["rot"]); k.rot_dir = t["rot_dir"]
            k.ammo = t["ammo"]; k.pressed = t["held"]; k.speed = math.hypot(t["vx"] * SX, t["vy"]) * 30.0
            k.reload_t = (1.5 - t["reload"] / 30.0) if t["reload"] >= 0 else 0.0
            k.unl_t = t["power_t"] / 30.0 if t["state"] == 3 and t["power_t"] > 0 else 0.0
            k.speed_t = t["power_t"] / 30.0 if t["state"] == 2 and t["power_t"] > 0 else 0.0
            if t["state"] == 1:
                s0 = self.shield_since.setdefault(i, d["step"]); k.shield_t = max(0.0, (SHIELD_STEPS - (d["step"] - s0)) / 30.0)
            else: self.shield_since.pop(i, None); k.shield_t = 0.0
            k.lock_t = 0.0                                          # locked in a pen: a jail gate stands next to the tank
            for (gx_, gy_), al in gates:
                if al > 0 and abs(gx_ - k.x) < 110 and abs(gy_ - k.y) < 110: k.lock_t = max(k.lock_t, al / 30.0)
            k.alive = not t["dead"] and k.lock_t <= 0.0; k.pen = None; k.seen = time.time()
        sh = []
        for s_ in d["shells"]:
            x, y = to_map(s_["x"], s_["y"]); vx, vy = s_["vx"] * SX * 30.0, s_["vy"] * 30.0
            team = 1 if s_["kind"] in ("PB2", "BR2") else 0          # PB1/BR1 = red's (incl. the red-side turret), PB2/BR2 = blue's
            sh.append([x, y, vx, vy, 3 * team])
        self.shells = sh
        self.crates = [to_map(c["x"], c["y"]) for c in d["crates"]]; self.crate_types = [c["type"] for c in d["crates"]]
        br = []
        for b0 in gx.BRICKS_R:                                      # match each exported brick / metal crate to its start slot
            best = min(d["bricks"], key=lambda b: (b[0] - b0[0]) ** 2 + (b[1] - b0[1]) ** 2, default=None)
            if best is not None: br.append([gx.to_map_x(best[0]), best[1], gx.BRICK_W * SX, gx.BRICK_H])
        self.bricks = br
        self.palms = [gx.PALMS_MAP[k_] for k_, q in enumerate(gx.PALMS_R) if any(abs(x - q[0]) < 4 and abs(y - q[1]) < 4 for x, y in d["palms"])]
        if gx.FLAG:
            for t, key in ((0, "R"), (1, "B")):
                f = d["flags"].get(key)
                if f is None: continue
                self.flags[t] = to_map(f["x"], f["y"])
                self.flag_owner[t] = ORDER.index(f["owner"]) if f["owner"] in ORDER else None


class AimAdapter:
    """Feeds the exact exported state (room coords) into a scratch Game6X so sim/aimassist.certain_hits can run on it."""
    def __init__(self):
        from sim.game6x import Game6X, PEN_R
        self.g = Game6X(seed=0); self.PEN_R = PEN_R

    def update(self, d):
        g = self.g; g.n = int(round((90.0 - d["time_left"]) * 30)); g.score = list(d["score"][:2])
        for i, nm in enumerate(ORDER):
            t = d["tanks"].get(nm)
            if t is None: continue
            k = g.tanks[i]; k.rx, k.ry, k.rho, k.vx, k.vy = t["x"], t["y"], t["rot"], t["vx"], t["vy"]
            k.rot_dir = t["rot_dir"]; k.pressed = t["held"]; k.ammo = t["ammo"]; k.state = t["state"]; k.alive = not t["dead"]
        g.gates = {}
        for gx_, gy_, al in d["gates"]:
            if al > 0:
                slot = min(range(6), key=lambda s_: (self.PEN_R[s_]["gate"][0] - gx_) ** 2 + (self.PEN_R[s_]["gate"][1] - gy_) ** 2)
                g.gates[slot] = al; g.tanks[slot].alive = False
        g._bricks = [[b[0], b[1]] for b in d["bricks"]]; g._palms = [tuple(p_) for p_ in d["palms"]]
        g._crates = [(c["x"], c["y"]) for c in d["crates"]]
        # shells (room coords, px/step) for the safety veto: PB1/BR1 = red's (incl. red turret), PB2/BR2 = blue's
        g._shells = [[s_["x"], s_["y"], s_["vx"], s_["vy"], 0 if s_["kind"] in ("PB1", "BR1") else 3, s_["kind"].startswith("BR")]
                     for s_ in d["shells"]]
        g.n = d["step"]; g.flag_owner = {0: None, 1: None}
        for t, key in ((0, "R"), (1, "B")):
            f = d.get("flags", {}).get(key)
            if f is not None and f["owner"] in ORDER: g.flag_owner[t] = ORDER.index(f["owner"])

    def certain(self, side):
        from sim.aimassist import certain_hits
        a1 = certain_hits(self.g, side, lat=1); a2 = certain_hits(self.g, side, lat=2)
        return [x and y for x, y in zip(a1, a2)]          # robust to the 1-2 step command latency



class BotTeam:
    """Scripted flag team (sim/flagbot.py) driven from the exact exported state via a scratch Game6X."""
    def __init__(self, side, rng, lat=2):
        from sim.flagbot import FlagBot
        self.ad = AimAdapter(); self.bot = FlagBot(self.ad.g, side, rng, level=1.0, lat=lat); self.q = [None]

    def act_from(self, d):
        self.ad.update(d); return self.bot.act()


class KeyPad:
    """Human plays RED from the laptop keyboard (hold Q/A/Z or I/K/M or 1/SPACE/RIGHT...) through the same touch stream,
    with a mirror window of the device screen. P = tap play/replay, F = fullscreen, ESC = quit."""
    KEYS = None

    def __init__(self, c, off, width=0, keys=True):
        import pygame
        self.keys_on = keys
        self.pg, self.c, self.off = pygame, c, off; pygame.init()
        dw = pygame.display.get_desktop_sizes()[0][0]; self.WW = width or int(dw * 0.85); self.WH = self.WW * 9 // 20; self.full = False
        self.win = pygame.display.set_mode((self.WW, self.WH + 50), pygame.RESIZABLE)
        pygame.display.set_caption("Tanks 6P - you are RED: hold Q / A / Z  (P = play/replay, F = fullscreen, ESC = quit)")
        self.font = pygame.font.SysFont(None, 34); self.held = [False] * 3; self.fi = -1; self.quit = False
        K = pygame
        self.KEYS = [(K.K_q, K.K_i, K.K_1, K.K_UP, K.K_LSHIFT), (K.K_a, K.K_k, K.K_SPACE, K.K_LEFT, K.K_LCTRL), (K.K_z, K.K_m, K.K_RIGHT, K.K_DOWN, K.K_LALT)]

    def poll(self, status=""):
        pg, c, off = self.pg, self.c, self.off
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE): self.quit = True
            if e.type == pg.VIDEORESIZE and not self.full:
                self.WW = max(400, min(e.w, (e.h - 50) * 20 // 9)); self.WH = self.WW * 9 // 20; self.win = pg.display.set_mode((self.WW, self.WH + 50), pg.RESIZABLE)
            if e.type == pg.KEYDOWN and e.key == pg.K_f:
                self.full = not self.full
                if self.full:
                    self.win = pg.display.set_mode((0, 0), pg.FULLSCREEN); fw, fh = self.win.get_size(); self.WW = min(fw, (fh - 50) * 20 // 9); self.WH = self.WW * 9 // 20
                else:
                    self.WW = int(pg.display.get_desktop_sizes()[0][0] * 0.85); self.WH = self.WW * 9 // 20; self.win = pg.display.set_mode((self.WW, self.WH + 50), pg.RESIZABLE)
            if e.type == pg.KEYDOWN and e.key == pg.K_p: c.down(976 + off, 360, 30); time.sleep(0.12); c.up(976 + off, 360, 30)
        kp = pg.key.get_pressed()
        for j in range(3 if self.keys_on else 0):
            want = any(kp[k] for k in self.KEYS[j])
            if want != self.held[j]:
                (c.down if want else c.up)(RED_BTN[j][0] + off, RED_BTN[j][1], RED_PID[j]); self.held[j] = want
        if time.time() - getattr(self, "t_draw", 0.0) < 0.066: return       # render <= 15 fps; keys are polled every call
        fr, fi, _ = c.latest()
        if fr is not None and fi != self.fi:
            import cv2
            self.t_draw = time.time()
            self.fi = fi; rgb = cv2.cvtColor(cv2.resize(fr, (self.WW, self.WH), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)
            self.win.blit(pg.image.frombuffer(rgb.tobytes(), (self.WW, self.WH), "RGB"), (0, 0))
            pg.draw.rect(self.win, (30, 30, 30), (0, self.WH, self.win.get_width(), 50))
            for j in range(3):
                pg.draw.circle(self.win, (255, 255, 255) if self.held[j] else (150, 30, 30), (40 + 70 * j, self.WH + 25), 20)
                self.win.blit(self.font.render("QAZ"[j], True, (0, 0, 0)), (31 + 70 * j, self.WH + 13))
            self.win.blit(self.font.render(status, True, (220, 220, 220)), (260, self.WH + 13)); pg.display.flip()

    def release(self):
        for j in range(3):
            if self.held[j]: self.c.up(RED_BTN[j][0] + self.off, RED_BTN[j][1], RED_PID[j]); self.held[j] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--red-ace", type=float, default=None); ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--auto-replay", action="store_true"); ap.add_argument("--results", default=None)
    ap.add_argument("--serial", default=os.environ.get("PHONE_SERIAL", "emulator-5554"))
    ap.add_argument("--keys", action="store_true", help="you play RED from the keyboard (mirror window)")
    ap.add_argument("--agents", default=None, help="per-map checkpoints, e.g. 1=a.pt,2=b.pt,3=f.pt,4=f.pt,5=f.pt (default --policy)")
    ap.add_argument("--aim", action="store_true", help="inescapable-shot aim assist on top of the agent (blue)")
    ap.add_argument("--veto-maps", default="2,3,5", help="maps where --veto applies (600-game checks: no gain on 1 and 4)")
    ap.add_argument("--veto", action="store_true", help="safety veto: flip a press/release that runs into an enemy shell (blue)")
    ap.add_argument("--record", default=None, help="save every exported game step (gzip) for training on human games")
    ap.add_argument("--ingame", action="store_true", help="agent presses its keys INSIDE the modded game (no touch injection; human can touch the phone)")
    ap.add_argument("--mirror", action="store_true", help="mirror window only (no keyboard control), e.g. agent vs agent")
    ap.add_argument("--red-flagbot", action="store_true", help="the scripted flag bot drives RED")
    ap.add_argument("--red-policy", default=None, help="checkpoint: a second agent drives RED (agent vs agent)")
    ap.add_argument("--win-width", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=0, help="stop after this many finished rounds (0 = until --minutes)")
    ap.add_argument("--fresh", action="store_true", help="restart the game app + open the 6P killing map first (clears stuck touches)")
    a = ap.parse_args()
    if a.fresh:
        import subprocess
        adb = ["tools/platform-tools/adb", "-s", a.serial]
        subprocess.run(adb + ["shell", "input", "keyevent", "224"])            # wake the display (emulator)
        subprocess.run(adb + ["shell", "am", "force-stop", "com.ction.playergames"]); time.sleep(1)
        subprocess.run(adb + ["shell", "settings", "put", "system", "accelerometer_rotation", "0"])
        subprocess.run(adb + ["shell", "settings", "put", "system", "user_rotation", "1"]); time.sleep(2)
        import cv2
        for attempt in range(4):                       # the app sometimes comes up squeezed (portrait render): relaunch
            subprocess.run(adb + ["shell", "monkey", "-p", "com.ction.playergames", "-c", "android.intent.category.LAUNCHER", "1"], capture_output=True)
            time.sleep(22)
            png = subprocess.run(adb + ["exec-out", "screencap", "-p"], capture_output=True).stdout
            im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            squeezed = im is None or im.shape[1] < im.shape[0] or im[:, : im.shape[1] // 4].mean() < 8
            if not squeezed: break
            print("app came up squeezed - relaunching", flush=True)
            subprocess.run(adb + ["shell", "am", "force-stop", "com.ction.playergames"]); time.sleep(1)
            subprocess.run(adb + ["shell", "settings", "put", "system", "user_rotation", "0"]); time.sleep(1)
            subprocess.run(adb + ["shell", "settings", "put", "system", "user_rotation", "1"]); time.sleep(3)
        subprocess.run(["tools/gamemod/nav6p.sh"], env=dict(os.environ, SERIAL=a.serial)); time.sleep(1)
    if a.results: os.makedirs(os.path.dirname(a.results) or ".", exist_ok=True)
    rng = np.random.default_rng(); st = StateStream(a.serial, record=a.record)
    import sim.game6x                                           # noqa: F401  (map modules are (re)loaded per room by set_map)
    agents = dict(kv.split("=", 1) for kv in a.agents.split(",")) if a.agents else {}
    agents_spec = dict(agents); ab_queue = {}                  # "2=a.pt|b.pt" = alternate candidates blindly (same obs layout)
    agents = {k: v.split("|")[0] for k, v in agents.items()}
    cur_map = [None]
    S = StateShadow(); agent = None; red = None; held = [False] * 3; red_held = [False] * 3
    run = None; last_step = -1; in_round = False; t_end_round = 0.0; n_dec = 0
    with record.client() as c:
        time.sleep(1.0); img, _, _ = c.latest(); off = layout_offset(img) if img is not None else Layout(0.9512, 75.5, "emulator")
        print("layout", off, flush=True)
        t_stop = time.time() + a.minutes * 60
        done_run = None
        def release_all():
            if a.ingame: return                                   # in-game control injects no touches -> nothing to release
            for j in range(3):
                c.up(BTN[j][0] + off, BTN[j][1], PID[j]); c.up(RED_BTN[j][0] + off, RED_BTN[j][1], RED_PID[j])
        import signal
        stop = [False]; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))     # graceful: release touches first
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
        aim = AimAdapter() if a.aim else None; n_aim = 0; n_veto = 0; vad = [None, None]
        pad = KeyPad(c, off, a.win_width, keys=a.keys) if (a.keys or a.mirror) else None; wins = [0, 0, 0]
        if pad is not None and not a.keys: pad.pg.display.set_caption("Tanks 6P - agent (BLUE) vs " + ("agent (RED)" if a.red_policy else "RED") + "   (P = play/replay, F = fullscreen, ESC = quit)")
        while time.time() < t_stop and not stop[0]:
            if pad is not None:
                pad.poll(f"agent W{wins[0]} L{wins[1]} D{wins[2]}  " + ("IN ROUND" if in_round else "waiting - press P to start"))
                if pad.quit: break
            d = st.latest
            if not in_round and a.auto_replay and time.time() - t_end_round > 5.0 and (d is None or not d["running"]):
                c.down(976 + off, 360, 30); time.sleep(0.12); c.up(976 + off, 360, 30); t_end_round = time.time()
                print("  replay tapped", flush=True)
            if d is None or d["step"] == last_step:
                time.sleep(0.002); continue
            last_step = d["step"]
            if in_round and (not d["running"] or d["run"] != run):          # round over (timer / 3 kills) or a new room
                S.update(d) if d["run"] == run else None
                in_round = False; t_end_round = time.time(); done_run = run
                if a.ingame: st.send_cmd(0b111111, 0)
                for j in range(3):
                    if held[j]: c.up(BTN[j][0] + off, BTN[j][1], PID[j]); held[j] = False
                    if red_held[j]: c.up(RED_BTN[j][0] + off, RED_BTN[j][1], RED_PID[j]); red_held[j] = False
                sc = S.score; res = "win" if sc[1] > sc[0] else ("loss" if sc[0] > sc[1] else "draw")
                if d.get("flags") is not None and cur_map[0] in ("3", "4", "5"):     # flag maps: the captured flag is destroyed
                    fl = d["flags"]; res = "win" if ("R" not in fl and "B" in fl) else ("loss" if ("B" not in fl and "R" in fl) else "draw")
                    sc = [2 if res == "loss" else 0, 2 if res == "win" else 0]
                wins[("win", "loss", "draw").index(res)] += 1
                print(f"round over: red {sc[0]} blue {sc[1]} -> agent {res}  (t={S.t:.1f}s, decisions {n_dec}, shots red {shots[0]} blue {shots[1]}, aim presses {n_aim}, vetoes {n_veto})", flush=True)
                if a.results:
                    with open(a.results, "a") as f: f.write(json.dumps(dict(red=sc[0], blue=sc[1], result=res, shots=shots, aim=bool(a.aim), t=round(S.t, 1), policy=agents.get(cur_map[0], a.policy), red_ace=a.red_ace, delay=a.delay, map=cur_map[0])) + "\n")
                if a.max_rounds and sum(wins) >= a.max_rounds: break
                continue
            if not in_round:
                if not d["running"] or d["run"] == done_run: continue
                run = d["run"]; in_round = True; n_dec = 0; shots = [0, 0]; n_aim = 0; n_veto = 0
                m = ROOM_MAP.get(d.get("room") or "", cur_map[0] or "1")
                if "|" in agents_spec.get(m, ""):                  # blind A/B: balanced random order per map
                    if not ab_queue.get(m): ab_queue[m] = agents_spec[m].split("|"); rng.shuffle(ab_queue[m])
                    agents[m] = ab_queue[m].pop()
                if m != cur_map[0]:                                # tournament: new map -> reload map modules, its agent
                    set_map(m, agents.get(m, a.policy)); cur_map[0] = m; print(f"map {m} ({d.get('room')}) -> agent {agents.get(m, a.policy)}", flush=True)
                S = StateShadow(); S.reset()
                aim = AimAdapter() if a.aim else None              # all maps (adapter carries flags; aimassist knows ovals/turrets)
                ck_ = agents.get(m, a.policy)
                if ck_ == "flagbot": agent = BotTeam(1, rng)
                else: agent = PolicyTeam(S, ck_, rng, a.delay); agent._filter = lambda: None
                red = AceTeam6(S, 0, rng, level=a.red_ace) if a.red_ace is not None else None
                if a.red_flagbot: red = BotTeam(0, rng)
                if a.red_policy:                                   # second agent on RED: same bookkeeping, red-side observations
                    from sim.team_env import ObsBuilder
                    red = PolicyTeam(S, a.red_policy, rng, a.delay); red._filter = lambda: None; red.ob = ObsBuilder(0, rng, noise=False)
                print(f"round start (run {run}, step {d['step']})", flush=True)
            prev_ammo = [k.ammo for k in S.tanks]
            S.update(d)
            for i_, k_ in enumerate(S.tanks):                           # shots = ammo decrements (normal shells)
                if k_.ammo < prev_ammo[i_] and n_dec > 0: shots[k_.team] += 1
            act = agent.act_from(d) if isinstance(agent, BotTeam) else agent.act(); n_dec += 1
            if aim is not None:                                         # aim assist: force a press on certain shots
                aim.update(d); sure = aim.certain(1)
                if any(sure):
                    act = [bool(x) or y for x, y in zip(act, sure)]; agent.q[-1] = tuple(act); n_aim += sum(sure)
            if a.veto and cur_map[0] in a.veto_maps.split(",") and not isinstance(agent, BotTeam):              # safety veto: flip a decision that runs into a shell
                if vad[0] is None or vad[1] != cur_map[0]: vad[0] = AimAdapter(); vad[1] = cur_map[0]
                vad[0].update(d)
                from sim.safety import veto as _veto
                act2, nv = _veto(vad[0].g, 1, act, lat=2)
                if nv: act = act2; agent.q[-1] = tuple(act); n_veto += nv
            ra = (red.act_from(d) if isinstance(red, BotTeam) else red.act()) if red is not None else None
            if a.ingame:                                               # in-game control: one 2-byte command per decision
                mask = 0b111000 | (0b000111 if ra is not None else 0)
                bits = sum(1 << (3 + j) for j in range(3) if act[j]) + (sum(1 << j for j in range(3) if ra[j]) if ra is not None else 0)
                st.send_cmd(mask, bits)
            else:
                for j in range(3):
                    if bool(act[j]) != held[j]:
                        (c.down if act[j] else c.up)(BTN[j][0] + off, BTN[j][1], PID[j]); held[j] = bool(act[j])
                if ra is not None:
                    for j in range(3):
                        if bool(ra[j]) != red_held[j]:
                            (c.down if ra[j] else c.up)(RED_BTN[j][0] + off, RED_BTN[j][1], RED_PID[j]); red_held[j] = bool(ra[j])
        try: release_all(); time.sleep(0.3)
        except OSError: pass                                      # device already gone
        if a.ingame: st.send_cmd(0b111111, 0); time.sleep(0.2); st.send_cmd(0, 0)
        if pad is not None: pad.release()
    st.close()


if __name__ == "__main__":
    main()
