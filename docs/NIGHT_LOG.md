# Night log 2026-11-21 (user AFK, autonomous)

## MORNING SUMMARY (08:40)
- **Vision bottleneck removed.** The game is GameMaker bytecode -> decompiled (docs/gamecode), exact rules read from code, and a
  modded APK on the EMULATOR streams the exact game state (TCP, 30 Hz). New bridge `phone/state_live.py` plays from exact state.
- **Exact simulator** `sim/game6x.py` rebuilt from the game code + room data, physics fitted to a real hold test (matches within
  0.05 px/step). AWS training switched to it (SIM6=x, delay 1-4) at 479M; now 1.0B steps, still improving
  (h2h ck926x vs ck850x .57).
- **Real-game results (emulator, exact state):** ck850x vs Ace 1.0 (hardest bot): **41W 10L (80%)** = exact-sim .78.
  ck1000x (1B): 27W 10L (73%). Sharpened run (lr 1e-4, ent .003 after a plateau) ck1523s: 28W 5L (85%) vs Ace 1.0. Old-sim ckpt (424M) in the same setup: 6W 28L vs Ace 0.6. Exact engine closed the sim-to-real gap.
- **Play against it:** `tools/play_vs_agent.sh` (you = RED on the keyboard, Q/A/Z, P start/replay, F fullscreen; agent = BLUE).
- Open decisions for you: (1) put the modded APK on your phone for the final match (exact state) or keep the store APK and use the
  vision bridge; (2) keep both AWS boxes running (~$12/h) - currently yes.
- Gotchas fixed tonight: stuck touches after a killed bridge (now released on exit, --fresh restarts the app), exporter file growth
  lagged the game to 15 fps (now TCP), emulator EGL crashes (now -gpu swiftshader_indirect), self-play opponents lacked jitter.


Boxes: learner g6e.2xlarge i-0b8f6e406e7480dd2 (<learner-ip>, priv 172.31.81.57), actor c7a.48xlarge i-0491eb8b04b3b5343 (<actor-ip>), us-east-1b. 12 h auto-shutdown cancelled; keep running (user decision).
Health check: `tools/aws_check.sh` (also re-adds SSH ingress when the campus IP rotates; pulls ckpt_latest + log.csv to runs/t2_aws/).

## Timeline (IST)
- 02:25 run t2 resumed on AWS from local 69M (jitter, delay 3-6). ~50k sps. Actor needed `pip3 install torch(cpu) pymunk gymnasium`.
- 02:45 ingress added for 14.139.38.174. 130M steps.
- 02:50 adaptive Ace level sits at its P3 floor 0.50 — not a bug: win vs Ace rose 0.33 (45M) -> 0.46 (128M) after the jitter switch, below the 0.65 raise threshold. win vs pool ~0.35 (PFSP picks the hard ones), vs human bots ~0.99.
- 02:52 emulator eval started: ck130 vs red Ace 0.6 (captures/ace_live/night_130_a06.*).
- 03:00 emulator ck130 vs red Ace 0.6 (6 min, HUD-OCR truth): blue W 3-2, W 3-0, D 2-2 (timer), L 0-3, W 3-2, W 3-2, W 3-0, L 2-3 -> 5W 1D 2L. Vision kill counts were wrong in 4/8 rounds.
  Sim, same ckpt, 100 eps each: idle 1.00, human .3/.6/.9 1.00/.99/.98, ace .2 .60, ace .6 .40, ace 1.0 .22 (episode ~11 s).
- 03:05 NEW phone/vision6.read_score (HUD digit templates phone/digits6.npz, 19/19 end screens right); bridge uses it live (two equal reads -> raise PenTracker score) and logs `hud` in results.
- 03:10 FOUND: raw vision heading flips ~180 deg (front/back) in ~13% of frames (all 3 blue tanks). Filter rejected them but accepted after 4 in a row; agent pressed 6-11.5/s on the real game vs ~4/s in sim; real rounds 19-95 s vs sim ~11 s.
  FIX: un-flip readings >135 deg off the prediction (own + enemy), re-anchor if a flip persists 6 frames. A/B run: night_130_a06_flip.*
- 03:20 flip-fix A/B (ck130 vs Ace 0.6, HUD truth): W 2-1, W 2-1, W 2-0, W 3-1 (3 went to the timer); own_rejects 5x lower. With frames run: L 2-2?/L 1-3/L 2-3 (variance is large; n small). Vision PenTracker over-counts -> HUD score now overrides it both ways.
- 03:40 BUG: h2h self-match ck130 vs ck130 = 0.36 -> the learner side gets input-timing jitter, self-play opponents (PolicyOpp) did not -> agent handicapped vs pool in training (win vs pool ~0.35). FIX: PolicyOpp applies the same jitter (backup train/ppo_team_v3.py). After fix self-match 0.45, ck182 vs ck130 0.55.
- 03:45 AWS restarted from ckpt_before_oppjitter.pt (182M) with the fix.
- 03:50 AWS fair-pool restart OK: win 0.58-0.62 (was ~0.5 with the handicap), 206M.
- 03:55 NEW vision6.read_blue_ammo: blue HUD ammo bars (x 1355-1382, slot centres y = 22/302/582 + 28k) -> bridge uses true ammo instead of dead reckoning (fixes unlimited ammo + press-timing drift). Observed: agent's real ammo is mostly 0-2 (fires as fast as it reloads).
- 03:57 emulator eval ck206 vs Ace 0.6 with HUD ammo: night_206_a06.*
- 04:05 emulator ck206 vs Ace 0.6 (HUD ammo + flip fix): W 2-1 (timer), W 3-2, W 3-1, L 2-3, W 3-1 -> 4W 1L; vision score now = HUD every round; press rate 4-8/s (was 6-11.5).
  Sim ck206: ace .2 .62, ace .6 .51 (ck130 .40), ace 1.0 .25 (.22), human .9 .96.
  Post-flip-fix real total vs Ace 0.6: 8W 1D 3L.
- 04:15 NEW enemy alpha-beta position smoothing in the bridge (obs enemy velocity = position delta per tick; 1-frame vision noise gave 90th pct 70-95 px/s of fake speed). A/B: night_206_a06_ab.* (10 min).
- 04:20 NEW vision6.read_red_ammo (red bars x 290-318, fill from bottom) -> red ammo in shadow state (agent obs + red Ace decisions; before, red ammo was never updated). NOTE: changes the red bridge-Ace for evals after this point.
- TODO next training restart: add velocity noise to enemy obs in sim (bridge velocities are filtered estimates, sim ones exact).
- 04:30 smoothing A/B (first try): L 0-2 (timer), L 0-3, then a FALSE end screen at 7 s (cyan shield tank in the old 70x60 detector patch) -> bridge stopped acting, round idled to a 0-0 draw, eval stalled.
  FIX: end screen = list-button patch >0.35 AND play patch >0.2, 2 frames in a row (19/19 saved end screens pass; 0 false in 608 play frames). Watchdog: 8 s out of a round -> tap replay if on the end screen, else re-join the running round.
- 04:35 interleaved A/B started (smoothing on/off, 3x6 min each, ck206 vs Ace 0.6, red ammo now read in both arms): captures/ace_live/night_ab_{on,off}.*
- 04:40 PREPARED (not deployed yet): sim/team_env.py enemy velocity obs + N(0,30) px/s noise (backup sim/team_env_v2.py); env tests pass. Deploy at the next restart.
- 04:10 (real clock; earlier entries' times were estimates) smoothing A/B done, ck206 vs Ace 0.6, HUD truth: ON 8W 3L 1D, OFF 12W 6L -> no measurable difference; overall 20W 9L 1D (67%) on the real game vs sim .51. Keep smoothing ON.
- 04:15 milestone ck333 (332.8M): h2h vs ck182 0.60 (fair jitter, n=294).
- 04:15 FOUND: the game is GameMaker (libyoyo.so + assets/game.droid with a 4 MB CODE chunk = VM bytecode -> decompilable; names like objAItank2_Step_0, Collision_objBulletRapid, scrTankHitBlue). User approved: (1) decompile for exact rules, (2) inject a state exporter on the emulator. UTMT CLI downloaded to tools/utmt; running it was blocked by the permission classifier -> waiting for user approval.

## Game internals (user approved decompile + modding, 04:15)
- Decompiler: UTMT CLI (tools/utmt, allowed via permission rule); full GML dump in docs/gamecode/utmt/CodeEntries (9,987 files). Own bytecode reader tools/gmdis.py (also parses OBJT physics + ROOM instances).
- Our map = room rmTank6P (killing/DM): 1280x720 room, 0.1 m/px, 30 steps/s, 2 objPowerup, 12 objPcouch (bricks), 6 objTree1 (palms), controller objControl2vs2DM.
  Tanks: red = objTankYellow2vs2 / objTank2vs2red / objTankRed2vs2 (spawn y 191/359/527), blue = objTankBlue2vs2 / objTank2vs2blue / objTankGreen2vs2; parent objPlayerShooter.
- EXACT RULES (code): spin 7 deg/step while button up (Box2D phy_rotation); held = drive (local force 1300; speed power 2700), no spin; spin direction flips on RELEASE (sim flips on press!);
  press fires if ammo>0 (else a dud flare), reload alarm 45 steps = 1.5 s per shell up to 5; recoil force -6000; shell = Box2D bullet (impulse 40, box ~12x7 px, density .5, lin damping .1), destroyed on walls/bricks (objFurneture)/trees; no bounce.
  hit: if state != 1 (shield) -> other team +1, teleport to pen spawn, jail gate 120 steps (4 s) in DM. Score p1 = red's kills, p2 = blue's. First to 3 or timer 1:30, draw if tied.
  crates (objPowerup): type = choose(1,2,3) shield/speed/unlimited, picked only when state==0 (no active power); physics body (pushable, lin damp 2), wraps vertically.
  shield (objShield6vs) 240 steps = 8 s (blinks from 7 s) and blocks/destroys shells; speed + unlimited last alarm[3] = 300 steps = 10 s; unlimited fires objBulletRapid without using ammo.
  NOTE: objShield6vs Alarm_1 sets objTank2vs2blue.state = 0 for ALL instances (game bug: a shield ending cancels teammates' powers).
  Tank physics: circle r~22 px, density 1, linear damping 5, restitution .1. Room x -> map frame: map_x = 1.194*room_x + 71.3 (y same): the SIM IS ANISOTROPIC vs the real physics (angles up to ~5 deg off).
- STATE EXPORTER: tools/gamemod (exporter.gml appended to gml_Object_objControl2vs2DM_Step_0, rebuilt game.droid, re-signed APK game_mod.apk; original APK kept as game_original.apk).
  Installed on emulator-5554 ONLY (store version uninstalled there; menus: tools/gamemod/nav6p.sh). One line per step -> files/state.txt; reader phone/game_state.py (adb tail -f, 30 lines/s).
  Button mapping confirmed (top button = top-spawn tank, both teams). Press -> held flag visible after 1-3 steps (17-80 ms) vs ~5 steps through vision.
- NEW bridge phone/state_live.py: policy drives blue from exact state (no vision), red Ace from the same state. First run s333_a06 (in progress).
- Emulator crashed once (qemu EGL errors) -> relaunched with tools/emu.sh 0.
- 04:40 LAG found + fixed: appending to a growing state.txt every step slowed the game to 15 steps/s (13 MB file). Then switched the exporter to a TCP socket (network_connect_raw 127.0.0.1:7777 + adb reverse): steady 30 lines/s, no file. Builder: tools/gamemod/build.sh; reader phone/game_state.StateStream (TCP server).
- 04:45 state bridge (file version, before socket) ck424 vs Ace 0.6: 5/5 wins (2-0 timer, 3-0 9 s, 3-1 30 s, 3-0 10 s, 3-0 16 s) - but it decided only ~12/s (slow file follower). Socket version eval: captures/state_live/s424_a06_sock.*
- 04:50 NEW sim/game6x.py: exact engine from the GML + room data (room coords internally, map-frame public API = drop-in for Game6). Walls/bricks/palms/crates/spawns from rmTank6P instances; per-tank pens (respawn pos measured for 4 tanks, mirrored for 2); gate 120 steps then a crate at the mouth; recoil; Box2D-style drive/damping; shells 19.95 px/step from tank centre, rapid 30.7; crates block shells; shield 240 steps blocks; speed/unlimited 300 steps; pickup only without a power.
  Fit: recoil phase matches real (3.72/2.47/1.39 vs 3.71/2.32/1.15 px/step); forward accel slightly slow -> refit mass with a controlled hold test. 5.4k ticks/s single core (game6 v2 ~ similar).
- 05:00 socket bridge (30 decisions/s; red Ace ALSO on exact fresh state now -> stronger opponent) ck424 vs Ace 0.6: 5W 7L (sim ck424 vs Ace .6 ~ .5) -> real ~ sim now.
- 05:05 game6x fixes: map heading used the wrong barrel convention (fixed: barrel room = (-sin r, cos r)); ObsBuilder with SIM6=x: shells spawn at centre / 655 px/s, own-heading latency prediction rotates 7 deg/step in ROOM space (map-uniform 210 deg/s overshot ~4-5 deg over the delay), rot_dir shown as "direction after release" while held (game flips on release).
  feature shooter in game6x: idle .74 k/shot win 1.00, human .43 / .95, ace .44 / .70 (old sim: .60/.56/.51).
  state_live now runs with SIM6=x (same obs semantics fix applies to the real bridge - before, held tanks showed the pre-flip spin).
- 05:08 AWS SWITCHED TO THE EXACT ENGINE: learner + actors with SIM6=x, fine-tune from ckpt_before_x.pt (479M on the old sim). Old-sim checkpoints kept.
- 05:15 exact-sim ck424: idle 1.0, human .9 .97, ace .2 .64, ace .6 .56, ace 1.0 .28.  Real (state bridge, SIM6 obs) 12/31 = 39% vs Ace .6 -> BUT see 05:50.
- 05:20 delay range 1-4 for SIM6=x (exact-state bridge: press->effect 1-3 steps) in TeamEnv + PolicyOpp; AWS restarted (ckpt_before_d14 = 586M... ).
- 05:45 controlled hold test on the real game (3x 75-step holds): per-step displacement 0, 3.77, 2.36, 1.15, 0.14, 0.70, 1.40, 1.99, 2.49, ... 4.95 -> press step = recoil only (6000), mass 15.03 (= 22 px circle, density 1), damping factor .843/step (c 5.58), drive 1300 -> game6x refit, matches every step within 0.05 px. AWS restarted with the refit (ckpt_before_fit.pt, 586M).
- 05:50 !!! STUCK TOUCHES: state_live never released held buttons on exit -> the next run started with dead pointers (GameMaker touch slots) -> some agent/red buttons did not register (latency probe: 3/6 buttons dead until an app restart). The 5W7L (socket) and 12/31 (SIM6) evals are compromised; the 5/5 file-version run came right after a fresh launch.
  FIX: state_live releases all buttons on exit (graceful SIGTERM/SIGINT), --fresh restarts the app + opens the map. Clean re-run: captures/state_live/s424_a06_clean.*
- 06:10 clean ck424 vs Ace .6 (fresh app, exact-state, 30 Hz both sides): 6W 28L (red often 3-0 in 5-9 s). vs IDLE red: 7/7 wins 3-0 (~12 s) -> inputs/aim pipeline fine.
  shot counts (11 rounds vs Ace .6): agent 20 kills / 490 shots = .041 k/shot (exact sim .070), red Ace 30 / 391 = .077. Agent fires 2.3/s.
  => ck424 (trained on the OLD sim: map-uniform rotation, delay 3-6) aims worse on the real game than in game6x. The exact-engine run (delay 1-4) is the fix; evaluate its checkpoints with --delay 2.
- NOTE pgrep self-match bit me twice more (wait loops matching their own command line) - use `pgrep -f "python.*state_live"` style patterns that cannot match the bash line, or just sequence commands.
- 06:30 emulator crashed again (EGL with -gpu host) -> relaunched with `tools/emu.sh 0 -gpu swiftshader_indirect` (software GL, stable). --fresh now re-applies the landscape lock before launching (app came up squeezed once).
- 06:45 *** EXACT-ENGINE CHECKPOINT ck677x (677M; ~90M steps on game6x, delay 1-4) vs Ace 0.6 on the real game (exact-state bridge, --delay 2): 13W 1L ***
  agent 38 kills / 739 shots = .051 k/shot; red Ace 18 / 595 = .030 (vs ck424: 6W 28L, .041 / .077). The sim->real gap is closed by the exact engine.
- 06:55 ck677x vs Ace 1.0 (hardest) on the real game: 12W 7L (63%).
- 07:05 h2h (exact engine, fair jitter) ck748x vs ck677x 0.53 (self-baseline 0.48).
- 07:15 NEW: phone/state_live.py --keys (you play RED from the keyboard with a mirror window, agent BLUE from exact state); one-command launcher tools/play_vs_agent.sh [ckpt]. Results -> captures/state_live/human_vs_agent.jsonl
- 07:30 milestone ck774x: real game vs Ace 1.0: 11W 7L (61%; ck677x 63%). Exact sim: human .9 .99, ace .2 .85, ace .6 .78, ace 1.0 .78 (ck424: .64/.56/.28).
  Remaining real-vs-sim gap vs Ace 1.0 ~ 61% vs 78% (n=18, CI ~ +-22%).
- 07:45 accuracy real vs exact-sim (ck774x vs Ace 1.0): real agent .059 k/shot, Ace .056 (18 rounds, mean 18.6 s); sim agent .066, Ace .076 (40 eps, win .78). Both sides a bit less accurate on the real game; real rounds longer. With n=18 the 61% vs 78% gap is within ~1.5 sigma - need more real rounds before chasing it.
- 08:10 *** ck850x vs Ace 1.0 on the real game, 20 min: 41W 10L (80%) - matches the exact sim (.78). agent .075 k/shot, Ace .055. Sim-to-real gap closed. ***
- 08:20 h2h exact engine: ck926x vs ck850x 0.57, vs ck677x 0.58 (self-baseline .48) -> still improving.
- 08:45 1.0B steps (ck1000x saved). train win .715 vs ace 1.0 + pool.
- 09:00 ck1000x vs Ace 1.0 on the real game, 15 min: 27W 10L (73%; ck850x 80% - within noise). agent .066 k/shot, Ace .052.
- 09:10 check: 1075M, healthy, train win .71.
- 09:40 1150M healthy; h2h ck1150x vs ck1000x 0.57 -> still improving.
- 10:10 check: 1225M healthy, train win .725, k/shot .071.
- 10:40 1300M healthy; h2h ck1300x vs ck1150x 0.51 (baseline .48) -> gains flattening; watch next milestone (plateau rule: 2 flat milestones -> new run).
- 11:15 prepared: --lr now overrides the saved optimiser lr on resume (for a sharpening run: lr 1e-4, ent .003, if the next milestone is flat).
- 11:45 1451M: h2h ck1451x vs ck1300x 0.52 -> 2 flat milestones -> SHARPEN run: resume ckpt_before_sharpen.pt with lr 1e-4, ent 0.003.
- 12:15 sharpen works: 1523M ent .25 k/shot .092; h2h ck1523s vs ck1451x 0.59.
- 12:40 1601M (sharpen): train win .753, k/shot .104, ent .20. --fresh now detects a squeezed app launch and relaunches.
- 12:50 *** ck1523s (sharpened) vs Ace 1.0 on the real game, 15 min: 28W 5L (85%); agent .077 k/shot, Ace .045. ***
- 13:10 1679M: h2h ck1679s vs ck1523s 0.50 (baseline .48) -> flat #1 after sharpening. If the next milestone is flat too: options = lr 3e-5 / bigger pool / human-like opponent mix for the final human test.
- 13:40 user playing vs ck1523s on the emulator (tools/play_vs_agent.sh); local evals paused. AWS 1756M healthy, train win .70. Human rounds so far: agent 3-0, 3-1.
- 14:05 user found the emulator laggy: swiftshader (580% CPU) + bridge 355% saturated 16 cores -> emulator back on -gpu host (200% CPU), play session restarted.
- 14:15 USER APPROVED: modded APK installed on the PHONE (store version uninstalled; fresh game data, 6P mode re-enabled in Options). Exact-state stream works on the phone (adb reverse, 30 lines/s; emulator's reverse removed so only one game feeds port 7777). state_live runs on the phone (layout cutout-left), user plays red via --keys. Do NOT use --fresh on the phone (it changes rotation settings).
- 14:15 AWS 1846M healthy, train win .73, k/shot .098.
- 14:40 phone, user (red, keyboard) vs ck1523s: agent 8W 2L so far (user won 3-2 in 57.6 s and 3-1 in 32.6 s). Bridge decides ~21/s on the phone (vs 30 on the emulator). AWS 1909M healthy.
- 15:10 phone user vs ck1523s: agent 34W 6L. Training hit ~1.99B; restarted with --total 4e9 (ckpt_2b.pt, same lr 1e-4 ent .003).
- 15:15 phone session ended: agent 34W 6L vs user (31W 6L in rounds where the user fired). k/shot user .058, agent .066 (agent fires ~2x more). User's wins are long rounds (mean 37 s vs 24 s). TODO: raise phone decision rate (21/s), study late-round behaviour.

## Endgame fine-tune (user request, 15:35)
- User: the agent rushes early and then camps in the spawn corners in the endgame regardless of score (never trained on endgames: sim rounds ~12 s).
- Best model saved: runs/best/best_ck1523s_pre_endgame.pt (also on the learner).
- game6x: save_state/load_state/randomize_state (5-60 s left, scores 0-2, scattered tanks, some in pens / powered, palms destroyed, crates).
  TeamEnv START_MIX env (normal, snapshot, synthetic) = 0.4/0.3/0.3; each env keeps 400 real mid-game snapshots (1/45 steps).
- NEW train/eval_endgame.py (5 fixed scenarios vs Ace 1.0 + camp share). Baseline ck1523s: tied 2-2/15s .40, behind 1-2/20s .17,
  ahead 2-1/30s .72, tied 0-0/30s .42 (camp .45), behind 0-2/45s .07.
- AWS: ENDGAME RUN started from ckpt_before_endgame.pt (2038M), lr 1e-4, ent .003. Target ~300M steps, endgame eval every ~100M.
- 15:55 keys window throttled to 15 fps + nearest-neighbour resize: play-mode decision rate 21/s -> 24/s (30/s without the window). Emulator display had gone to sleep (black screen -> "squeezed" false alarm): --fresh now wakes the display; emulator set stayon.
- 16:15 endgame eval ck2118e (80M into fine-tune) vs baseline ck1523s: tied2-2 .45 (.40), behind1-2 .30 (.17), ahead2-1 .75 (.72), tied0-0 .57 (.42; camp .39 vs .45), behind0-2 .12 (.07). Improving.
- 16:45 ck2194e (156M into endgame fine-tune), normal starts: h2h vs best_ck1523s 0.53; exact-sim ace .2/.6/1.0 = .94/.88/.84 (ck774x .85/.78/.78) -> no regression, stronger.
- 17:15 endgame eval ck2269e (231M in): tied2-2 .42, behind1-2 .30, ahead2-1 .80, tied0-0 .70 (camp .40), behind0-2 .03 (n=40 each, +-.15). Gains concentrated in tied-0-0/ahead; close tied/behind endgames flat since 80M.
- 17:50 endgame eval n=100, ck2342e (304M into fine-tune) vs baseline best_ck1523s: tied2-2 .56 (.51), behind1-2 .18 (.18), ahead2-1 .81 (.70), tied0-0 .72 (.61; camp .33 vs .43), behind0-2 .15 (.09). Moderate gains; comebacks vs Ace 1.0 unchanged. Next: user phone test; candidate = late-round time pressure when tied/behind.
- 18:10 phone test of ck2342e (endgame fine-tune) vs user: 6-0 so far, all 3-0. Phone decision rate only ~16-18/s (keys window) - to investigate after the session. AWS 2416M healthy.
- 18:45 agent-vs-itself on the phone (ck2432e both sides, 46 rounds): BLUE 31W RED 14W 1D -> real-game side asymmetry (exact sim: learner red .55 / blue .49, symmetric). game6x pens corrected to the exact phone+DM Create values (red mid pen was a mirrored guess); a bad edit briefly broke game6x locally (restored, tests pass, AWS copy untouched). Next: per-side touch latency on the phone.
- 18:40 (IST 18:40) AWS 2489M healthy (endgame run, train win .66). Emulator crashed again (host GPU) -> relaunched swiftshader; side-bias test agent-vs-itself on the emulator running.
- 18:55 side-bias on the EMULATOR (same ckpt both sides, 22 rounds): red 13 blue 9, k/shot .060/.065 -> no bias. Phone bias (blue 31-14) likely touch placement with cutout-right (red buttons at the left screen edge = back-gesture zone). TODO when the phone is back: per-button latency in both orientations; move red touch points inward if needed.
- 19:10 AWS 2562M healthy; h2h ck2562e vs ck2342e 0.48 -> endgame run plateau #1. User asked about touch clashes on the phone: proposed in-game control (agent actions over the TCP socket -> GML keyboard_key_press/release of the blue tanks' virtual keys) so the human plays red with real touches and nothing is injected; fallback = web touch-pad on a second device.
- 19:30 IN-GAME AGENT CONTROL (user choice "B"): new events in objControl2vs2DM via a UTMT C# script (tools/gamemod/add_ai.csx, CodeImportGroup):
  Async Networking (Other_68) stores the last 2-byte command [mask, keys]; Begin Step (Step_1) keyboard_key_press/release on the
  virtual keys (red O/Z/U, blue I/X/P) - only for the agent's tanks, only releasing what it pressed. Host: StateStream.send_cmd,
  state_live --ingame. APK tools/gamemod/game_mod_ai.apk (same signing key -> `adb install -r` keeps game data).
  Emulator test vs idle red: 5/5 wins 3-0, ~10 s, zero touch injection. Launcher: tools/play_phone_vs_agent.sh (human plays red by touch).
  (gotcha: `async_load[? "type"]` compiled as an array index -> use ds_map_find_value.)
- 19:40 phone, user plays RED BY TOUCH, agent BLUE in-game (ck2342e): agent 6W 2L so far; no clash issues reported. AWS 2635M healthy (one transient 12k sps update, normal otherwise).
- 20:15 PROTOTYPE sim/aimassist.py (inescapable-shot test on game6x, room coords): shell path with damping + obstacles vs EVERY enemy
  strategy (keep spinning / press at any step with the exact recoil+accel profile / keep driving / stop at any step). 0.36 ms per call.
  Bot test (blue fires ONLY on certain shots, red random): k/shot .90 (lat 0), .96/.89/.88 with 1/2/3-step input delay (RL agent ~.10).
  Phone match (user touch vs ck2342e in-game) meanwhile: agent 13W 4L at 17 rounds.
- 20:20 phone match ended (phone unplugged): user touch vs ck2342e in-game: agent 13W 4L. Fix: --ingame never injects touches (also not at exit); exit cleanup tolerates a vanished device.
- 20:45 phone, user touch vs ck2770e (latest, ~730M into endgame run): user leads 5-2 (vs 4-13 against ck2342e). User very efficient (3 kills / 10 shots). Possible overfit of the long fine-tune to bots/self-play, or user learning its patterns.
- 20:50 the 20:30 phone session was the user's FRIEND (the final opponent). Only per-round summaries saved (full trajectories were NOT recorded - fixed now: state_live --record -> captures/human_games/*.txt.gz, on by default in tools/play_phone_vs_agent.sh).
- 21:05 saved runs/best/ck2770e_vs_friend_5_4.pt. AIM ASSIST LIVE (state_live --aim: AimAdapter feeds the exact exported state into a scratch Game6X; certain_hits at lat 1 AND 2 forces a press; agent's pending queue updated).
  Emulator, ck2770e + aim vs Ace 1.0: 15W 1L (16 rounds, mostly 3-0 in 7-14 s); agent k/shot .119 (no aim ~.066-.077), Ace .025. ~1.75 aim presses / round.
  tools/play_phone_vs_agent.sh now uses --aim (and --record).

## Two parallel runs (user request, 21:30): half the AWS capacity each
- t2 stopped at 2861M (runs/t2/ckpt_end_t2.pt; plateau: h2h .48, humans beat the latest).
- RUN A `t3_aim` (port 5555, 92 actor workers): AIM_ASSIST=1 (TeamEnv ORs the agent's presses with sim/aimassist.certain_hits at lat=delay; forced presses enter the queue), SHOT_COST=.02 (anti-spray), START_MIX .4/.3/.3, resume from t2 end (with pool), lr 1e-4 ent .003. ~40k sps with all workers.
- RUN B `t3_mem` (port 5556, 92 workers): MEMORY=1 -> NetR = Net + GRUCell per tank, output gated by a learnable scalar initialised at 0 (warm start reproduces t2 exactly); rollouts keep hidden state per env/tank, store chunk-start states every 16 steps (h0, fp16); learner ppo_update_recurrent re-runs 16-step chunks (truncated BPTT, reset after done). Pool starts empty (recurrent snapshots). Local smoke test OK.
- Gotcha: remote `pkill -f "[a]ddr ...:5555"` killed its own ssh shell because the same command line launched the new actor with that address -> run A's learner exited with its actor; restarted from t3_aim/ckpt_latest.pt. Actors now launched via ~/actors.sh on the actor box.
- (late) Run B actor could not reach the learner: the security group only allowed 5555 inside the VPC -> opened tcp 5556 for 172.31.0.0/16 only. Both runs then trained (~30k / ~28k sps).
- 00:20 (Nov 22) evals (NEW train/h2h2.py: fair h2h for FF or recurrent ckpts, optional aim per side, identical delay/jitter both sides; self-baseline t2_end vs t2_end .46 for side A):
  RUN A aim_3131 (+255M): +aim vs t2_end+aim .46 (= baseline), +aim vs t2_end plain .50. vs Ace (both +aim): A .93/.85 (k/shot .158/.140, deaths 1.06/1.51) vs t2_end .94/.88 (k/shot .117/.101, deaths .97/1.23) -> A shoots better but does not win more. Between strong agents the aim assist rarely fires.
  RUN B mem_150 (150M): vs t2_end .52 (+6 over baseline). mem_gate only 0.0055 -> memory barely used.
  FIX for B: GRU + gate get 10x lr (param groups; resume tolerates the optimiser-group change); restarted from t3_mem/ckpt_before_memlr.pt via ~/learner_mem.sh + ~/actor_mem.sh.
  Also: slow network tonight (13 MB scp > 10 min) -> use rsync --partial for checkpoints.
- 00:10 (Nov 22) both runs healthy: real throughput ~23k sps each (the printed sps counts rollout time only). A 3177M, B 188.5M (mem_gate now moving: -0.004).

## Second killing map (rmTank6P2) - user request
- Room data: same outer walls + pens as map 1; no centre 2x2 block, extra wall (608,544,2x1); 15 objTree1 palms; 6 objCrateMetal
  (42x42 box, density 1.8, pushable, stop shells via objFurneture); 6 objWallGate on the pen mouths (only stop furniture; tanks + shells pass).
- game6x: MAP6=2 selects it (map 1 default untouched; backup sim/game6x_v1.py). team_env pads/trims brick (12) / palm (6) slots so input
  dims are unchanged -> any map-1 checkpoint loads as-is; geometry features see every palm/crate.
- nav6p.sh: TILE_Y=480 opens map 2 (row 2 col 1).
- Zero-shot ck2342e vs Ace 1.0: exact sim (correct map-2 geometry features) .80 (map 1 ~.84-.88). Emulator benchmark running
  (bridge still uses map-1 geometry features = pure zero-shot): first 6 rounds 5W 1L.
- User decision: separate agent per map (fine-tune a copy on map 2 only).
- DECISIONS (user: stop runs that are not worth it): at +350M RUN A t3_aim+aim vs t2_end+aim .43 (baseline .45; earlier .46) and no gain vs Ace -> STOPPED (ckpt kept: runs/t3_aim/, local runs/t3/t3_aim_now.pt). Aim assist stays as a PLAY-TIME add-on.
  RUN B t3_mem (+~90M incl. 45M after the lr fix) vs t2_end .48 (baseline .45), mem_gate .0106 -> kept one more milestone; moved to the new actor box 2.
- NEW actor box 2: c7a.24xlarge i-0268af23b4df320dd (54.175.26.28 / 172.31.88.144), owner=claude, IAM updated by the user. 96 vCPU -> 88 workers for run B.
- NEW RUN t3_map2 (port 5555, box 1, 184 workers): MAP6=2 exact engine, fine-tune from t2 end with the t2 pool, START_MIX .4/.3/.3.
- Map 2 emulator zero-shot (ck2342e, bridge with map-1 features) vs Ace 1.0 final: see next line.
  -> 30 rounds: 25W 5L (83%), agent k/shot .089, Ace .047 (map 1 ck1523s: 85%).

## Flag maps + tournament plumbing (Nov 22)
- Scoring from the code: 6P Tournament = rooms 105-109; killing maps add the team's kills (0-3), flag maps +2 per capture (no timer).
  Plan + lit review: docs/TOURNAMENT_PLAN.md. Decision: one shared flag agent first (3 maps), per-map fine-tunes later, choose per map by benchmark.
- game6x flag mode (MAP6=3/4/5): flag geometry, ovals, turrets (60-step cycle, team shells), metal crates, power crates, flags/homes,
  pickup/return/capture, 270-step jail + non-DM pens, 3-min training cap (draw). Random starts include carriers (reverse curriculum).
- team_env: +17 flag features (FLAG_MODE), capture +-1, draw -.3, kill +-.05, potential shaping on carrier progress; REWARD=points
  for killing maps (+-.5 per kill, no win bonus). ppo_team: generic warm start for wider self vectors; learner --n-actors (one actor per map).
- AWS: t4_flag learner :5557 (3 actors: maps 3/4 box 1 x60 workers, map 5 box 2 x88); t3_map2 down to 64 workers; run B (memory) stopped
  (+3 over baseline only). SG: 5557-5560 open inside the VPC.
- Game mod v3 (game_mod_all.apk): exporter + in-game control on BOTH controllers (objControl2vs2DM, objTank2vs2Control), adds flags (|F),
  room name (|R), metal crates, objTree2. Parser is now tag-based. Bridge: ROOM_MAP + set_map() reloads map modules per room, --agents per map.
  Emulator plumbing test on rmTank6P4: map detected, flag agent loaded, plays; flag rounds only end on a capture.
- 01:50 flag run 90M: win .017 (43M) -> .087 (85M), ent stable .66; per map (after upd 300): mostly draws; map 5 most captures (closer spawns). Captures rare even from carrier starts -> watch; lever = more reverse-curriculum starts. map2 run 2957M healthy.
- 02:15 FLAG run 211M: win .248 (85M .087), draws .69, kills 17/ep -> it learned to capture. MAP2 run 3000M (+138M on map 2): h2h vs t2_end .50 (baseline ~.45);
  on map 2 vs Ace .6/1.0: .89/.80 (k/shot .128/.103) vs t2_end .88/.71 (.099/.073) -> map-2 fine-tune clearly better on map 2.
- 02:50 FLAG run 329M: train win .73, draws .08, ace level reached 1.0. First emulator test (map 4, vs bridge Ace .6): flag result detection fixed (captured flag object is destroyed -> winner); 20-min eval running.
- 03:20 flag real-game bug: exporter header in flag rooms has no timer (9:00 placeholder) -> bridge fed t_left 5.99 (sim range 0-1) -> agent drove into corners, 1 capture per ~10 min. FIX: StateShadow.t = step/30 in flag rooms. Sim reference (map 4 vs Ace .6, normal start): 10/10 captures, median ~65 s. Re-eval running (flag329_map4_fix).
- 03:40 after fix, map 4 real game vs Ace .6: 6W 0L
- 04:00 flag 565M train win .77 draws .01; map2 3127M healthy. Flag agent vs itself (546M) on emulator map 4 with mirror running for the user.

## Overnight (user AFK 8-9 h, Nov 22 ~04:00): both tracks
- User feedback: flag agent looks bad (no strategy, bumps walls, random shots). Root causes: training opponents never played the flag,
  no wall/route perception, free shots.
- NEW sim/nav.py: occupancy grid (tank-inflated), Dijkstra fields (palms passable at a cost - map 5's palm line seals the map
  otherwise; palms are destroyable), precomputed 3-cell-lookahead flow directions, nearest-free table, 16-dir wall-ray tables.
- NEW sim/flagbot.py: scripted flag team (roles carrier/hunter/attacker/defender/escort, waypoint steering with spin/drive/tap,
  stuck recovery, certain-shot fire, palm shooting). Bot vs bot captures on all 3 maps (14-126 s).
  Sim: RL t4 (546M) vs FlagBot: map3 4-12, map4 12-4, map5 11-5. Emulator map 4: RL 6-0 vs FlagBot (red).
- t5_flag (AWS :5557, maps 3/4/5): + 14 navigation inputs (2 geodesic targets x dir+dist, 8 wall rays), FlagBot 35% of opponents
  (levels .6-1), SHOT_COST .01, warm start t4 (649M). Bugs on the way: priv one-hot grew with 'flagbot' (fixed: flag mode only),
  nav field cache could reach ~380 MB/worker (capped at 300 fields), worker tracebacks now printed.
- Bridge: --agents map=flagbot uses the scripted bot live; --red-flagbot; FLAG_NAV auto-detected from the checkpoint width.
- t6_kill (AWS :5558): killing maps 1+2 jointly (2 actors x 32 workers), REWARD=points, warm start t3_map2 end (kept: t3_map2/ckpt_end_map2.pt).
- BUMP_PEN (wall pushing: held >12 steps and <0.8 px/step) added: t5 .003, t6 .002 (both restarted from ckpt_latest).
  Measured wall pushing: t4 on map 4 sim 37% of driving steps; real-game recordings 52-72% (tools/behaviour.py).
- NEW train/eval_flag.py (ckpt vs FlagBot 1.0 / Ace 1.0, maps 3/4/5, layout from ckpt). Baseline t4 (649M):
  map3 bot 17/1/6 ace 23/1/0 | map4 bot 17/2/5 ace 24/0/0 | map5 bot 21/0/3 ace 24/0/0 -> total net +9.33 pts/game-sum
- t5 throughput fix: nav fields for all coarse targets pinned before fork (308 fields, 11 s), bot uses static nav (palm
  changes no longer rebuild Nav). Env step 3.2 -> 1.1 ms. t5 restarted from ckpt_latest.
- 6P tile positions (emulator 2400x1080, after nav6p's first 2 taps): map1 291,177 | map2 291,480 | map3 291,780 | map4 711,177 | map5 711,480
  (verified by room name in state_live). Real game RL t4 vs FlagBot: map3 1-0 (166 s), map5 2-0, map4 6-0 earlier.
- Killing baseline (t3_map2 end, sim, eval_team): map1 vs ace .2/.6/1.0 win .89/.82/.69 | map2 .95/.86/.80
- Emulator: host-GPU screencap hung -> restarted with EMU_GPU="-gpu swiftshader_indirect" tools/emu.sh 0 (emu.sh now takes EMU_GPU).
- t5_flag 100M eval: PASSIVE COLLAPSE. vs ace 1.0 maps 3/4: 0/14/0 (all 180 s draws, zero driving); vs bot map3 3/5/6, map4 8/2/4,
  map5 13/0/1. Entropy .29 -> .11. Cause: BUMP_PEN .003 + SHOT_COST .01 made "don't drive, don't shoot" safest vs non-flag opponents.
  -> t5b_flag from t4 weights again: nav inputs, NEW geodesic approach potential (closest tank's path distance to the enemy flag,
  up to .15; carrier progress also geodesic), BUMP .0005, SHOT .003, ent .006. Lesson: eval vs ace catches passivity; bump-type
  penalties need a positive progress signal next to them.
- t6_kill +144M (3271M) vs ace (sim, 96 ep): map1 .2/.6/1.0 = .92/.76/.72 (base .89/.82/.69); map2 .85/.81/.73 (base .95/.86/.80).
  Kills/game vs ace 1.0: map1 2.54 (2.45), map2 2.51 (2.70). Roughly flat - continue; h2h vs base at +300M.
- FlagBot dodge() (switch press/release if an enemy shell will hit the planned path): bot deaths 96->93 vs RL, no gain -> off by default. Bot loses on kills (dies ~4x more than RL), not navigation.
- t5b_flag 50M eval (16 ep/opp): map3 bot 15/0/1 ace 16/0/0 (len 39 s, t4: 72 s) | map4 bot 15/0/1 ace 16/0/0 (34 s, t4 60 s) |
  map5 bot 11/0/5 ace 16/0/0. Total +10.25 (t4 +9.33). Wall-push steps/game map3 669 (t4 1669). Approach potential fixed passivity.
- MOCK TOURNAMENT (emulator, real game, tools/mock_tournament.sh) vs Ace 1.0, agents ck2342e / t3map2_end / t4 flag: map1 3-2, map2 3-1, map3 +2, map4 +2 (140 s), map5 +2 -> 12-3 won.
- REAL t5b 50M vs FlagBot, map 5 (emulator): 10-0, mean capture 26 s. But real wall-push share .51 vs sim .31.
  Root cause found in a recording: blue tank held 20+ steps against a POWER CRATE. Real objPowerup is a physics body:
  pickup only with state==0, otherwise the tank must PUSH it (pinned against a wall it blocks). The sim let powered
  tanks drive through crates. FIX game6x._push_crates (overlap split 70/30, pinned crate blocks fully). Backup game6x_v3.py.
  Map 5 starts with 6 crates; killing maps have pen crates -> both runs restarted from ckpt_latest with it.
- tests/test_team_env.py feature-shooter 'idle' assertion fails on the old engine too (stale test on MAP6=2), not a regression.
- t5b 166M eval (14 ep/opp): map3 bot 14/0/0 ace 14/0/0 (29-32 s) | map4 bot 12/0/2 ace 14/0/0 | map5 bot 13/0/1 ace 14/0/0 (20 s). Total +11.14 (50M +10.25, t4 +9.33). bump/game ~150-280 (50M 200-670).
- MOCK 2 (emulator): killing vs Ace 1.0, flag maps vs FlagBot, flag agent t5b 166M: comp1 12-1, comp2 11-3 -> 2/2. All 6 flag games captured (35-86 s real vs ~25-30 s sim; map 4 slowest). Only loss: map1 2-3 vs Ace.
- Real map 4 t5b 166M vs FlagBot (recorded): 10-0, mean capture 30 s (sim ~26 s), wall-push .35 (t4 .52), shots/kill 14 (t4 16.3).
- t5b 290M: eval +11.57/12 (167/168 won, ceiling vs bot/ace). h2h vs 150M: map3 .67/.00/.33, map4 .64/.01/.35, map5 .64/.00/.36 -> still improving.
- t6_kill +125M (3395M) h2h: vs t3map2_end map1 .58 / map2 .44; vs map-1 specialist ck2342e on map1 .39 (t3map2_end: .40).
  Joint training doesn't beat the specialists -> STOPPED. Replaced by two specialists on the same 64 workers:
  t7_m1 (:5559, MAP6=1, from ck2342e) and t7_m2 (:5560, MAP6=2, from t3_map2 end), both REWARD=points, BUMP .002, crate physics.
  Current killing picks: map1 ck2342e, map2 t3map2_end.
- t7 actors raised to 56 workers each (box1 had ~60 idle cores): t7_m1 ~29k sps. (pgrep on the boxes has no -E.)
- Aim assist on flag maps (sim h2h, t5b 300M +aim vs itself): map3 .63/.01/.36, map5 .57/.00/.43 -> use --aim in the tournament on flag maps too.
- t5b 447M h2h vs 300M: map3 .61/.00/.39, map4 .46/.01/.52, map5 .60/.00/.40 (map 4 flat -> candidate for a per-map fine-tune if it stays flat).
- MOCK 3 (aim on, flag t5b 447M; killing vs Ace 1.0, flag vs FlagBot): 12-4, 12-2 -> 2/2, all 10 games won.
  BUT the bridge only built the aim adapter on maps 1/2 (0 aim presses on flag maps). FIXED: aim on all maps, and
  sim/aimassist._blocked now stops shells at ovals (map 5) and turrets (map 4). Live map 4 check: 3-0, 6-8 aim presses/game.
- Emulator died once (host RAM 22 GB: emulator + 14-proc sim evals) -> restarted; keep sim evals <= 8 procs while the emulator runs.
- t7 +70M h2h: m1 vs ck2342e (map1) .46 then .52 on a rerun (kills/game 2.21 vs 2.12); m2 vs t3map2_end (map2) .49 -> flat so far. h2h2 now reports kills/game (tournament points).
- t5b 562M h2h vs 447M: map3 .59, map4 .54 (.04 draws), map5 .54 -> still gaining, smaller steps.
- t7 +110M h2h (160 ep, kills/game): m1 vs ck2342e .46 (2.10 vs 2.21) -> flat over 3 checks, STOPPED (ckpt runs/t7_m1/ckpt_stopped.pt);
  m2 vs t3map2_end .57 (2.32 vs 1.94) -> improving. t7_m2 now gets both killing actor groups (2 x 56 workers).
  (Training with aim assist was already tried as t3_aim and gave nothing; map-1 pick stays ck2342e.)
- Map-2 pick -> runs/t6/t7m2_110.pt (h2h .57 vs t3map2_end).
- MOCK 4 (current picks ck2342e / t7m2_110 / t5b_562M, aim on all maps; killing vs Ace 1.0, flag vs FlagBot): 12-1, 12-2 -> 2/2, 10/10 games, opponents scored 3 points in total.
- t5b 780M h2h vs 562M: map3 .50 (kills 1.00/1.00), map4 .46, map5 .55 -> shared flag run flattening. STOPPED (runs/t5b_flag/ckpt_end.pt)
  and split into per-map specialists from it, lr 1e-4: t8_f3 (:5557, box1 60 w), t8_f4 (:5558, box1 60 w), t8_f5 (:5559, box2 88 w).
  Pick per map = best of {t5b_562M, t5b_780M, t8_fM} by h2h.
- t7_m2 3432M (+235M) h2h vs t7m2_110: .52 (kills 2.23 vs 2.18) -> flat (1st). Keep pick t7m2_110 for now.
- t8 flag specialists ~13k effective sps each (learner box idle; actors split 3 ways; box1 232 workers on 192 cores) - total throughput same as before, just divided.
- t7_m2 3496M (+190M) h2h vs t7m2_110: .54 (kills 2.29 vs 2.12), but vs Ace 1.0 (120 ep): 3496M .72 / 2.60 kills vs t7m2_110 .83 / 2.78.
  -> plateau (2 checks without a clear gain); map-2 pick stays t7m2_110. Run left going as a candidate source.
- Flag specialists (+90/+90/+145M) h2h vs shared t5b_780M on own map: f3 .57, f4 .57, f5 .59 (kills ~1.15 vs 0.85) -> new flag picks runs/t5/t8_fM_pick1.pt.
- Emulator went bad again (app 'squeezed', all mock-5 games timed out; then a restart hung with adb ports closed). Hard kill (-9) + lock cleanup + swiftshader restart fixed it; mock 5 rerun.
- MOCK 5 (flag specialists t8_fM_pick1, ck2342e, t7m2_110, aim on): 12-3, 12-1 -> 2/2, 10/10 games; flag captures 21-35 s (one 79 s on map 4), fewer shots (21-33 vs 39-70 before).
- t8_f5 1089M h2h vs t8_f5_pick1 (925M): .49 -> flat (1st).
- t7_m2 STOPPED (plateau; ckpt runs/t7_m2/ckpt_stopped.pt). Its 112 workers now run t9_x1 = EXPLOITER on map 1 (AlphaStar-style):
  warm start ck2342e, opponents = ONLY frozen ck2342e (OPP_POLICY_ONLY=1, NO_POOL_ADD=1, new env switches in ppo_team), REWARD=points.
  If it finds a large edge vs our map-1 pick quickly, the pick has a hole a human could find -> fine-tune the pick vs exploiter + pool.
- t9_x1 exploiter at lr 2e-4 COLLAPSED (kl .05-.09, entropy up, win vs frozen ck2342e .51 -> .25 in 20M). Restarted fresh from ck2342e at lr 5e-5, ent .003.
- t9_x1 exploiter (lr 5e-5) still degraded vs frozen ck2342e (.49 -> .41 in 30M) -> STOPPED. No cheap exploit of the map-1 pick found
  (weak evidence it has no glaring hole); exploiting a converged agent with this reward/critic setup is not quick.
- Flag specialists: f3 997M vs pick1 .55 (kills 1.10/0.88) still gaining; f4 1009M vs pick1 .47 (flat); f5 flat earlier.
  f3 restarted with 2 actors (60 + 100 workers, took t9_x1's share).
- Map-3 pick -> runs/t5/t8_f3_pick2.pt.
- t8_f5 1209M vs pick1 .49 (2nd flat) -> STOPPED (runs/t8_f5/ckpt_stopped.pt); map-5 pick stays t8_f5_pick1. t8_f3 now has 3 actors (60+100+88 workers).
- t8_f3 1173M vs pick2 .55 (kills 1.10/0.90) -> map-3 pick = runs/t5/t8_f3_pick3.pt.
- t8_f4 1091M vs pick1 .56 (kills 1.12/0.82) -> map-4 pick = runs/t5/t8_f4_pick2.pt; f4 continues.
- t8_f3 1282M: vs pick3 .56, vs pick1 .61, vs t5b_562M .56 (some non-transitivity; real gains modest) -> map-3 pick = t8_f3_pick4.pt.
- t8_f3 1389M vs pick4 .50 (kills 1.00/1.00) -> flat (1st). f4 at 1166M.
- t8_f3 1533M vs pick4 .42 (kills .83/1.17) -> past its peak. Restarted from pick4 (1282M) at lr 3e-5 / ent .004 (polish), same 3 actors.
- t8_f4 1220M vs pick2 .52 -> flat (1st).
- MOCK 6 (latest picks: ck2342e / t7m2_110 / f3 pick4 / f4 pick2 / f5 pick1, aim on): 12-0, 11-3 -> 2/2; only loss map1 2-3 vs Ace 1.0. All 6 flag games captured.
- LOW-LR POLISH WORKS: t8_f3 restarted from pick4 at lr 3e-5 -> 1472M vs pick4 .68 (kills 1.35/0.65), vs t5b_562M .67.
  Map-3 pick = runs/t5/t8_f3_pick5.pt. Same recipe now on all flag maps: f3 continues (100 w), f4 from pick2 (2x60 w),
  f5 from pick1 (88 w, resumed), all lr 3e-5 ent .004.
- NEW t10_m1 (:5560, 48 spare workers on box1): map-1 low-LR polish of ck2342e, lr 3e-5, default win reward (avoids the points/critic mismatch seen in t7_m1/t9_x1).
- Low-LR polish: f4 1165M vs pick2 .66 (kills 1.32/0.67), f5 1001M vs pick1 .57 (1.13/0.87) -> picks t8_f4_pick3, t8_f5_pick2.
- MOCK 7 (low-LR flag picks f3 pick5 / f4 pick3 / f5 pick2 + ck2342e / t7m2_110, aim on): 12-4, 12-2 -> 2/2, 10/10 games; flag captures 24-35 s.
- t8_f3 1591M vs pick5 .50 (kills 1.00/1.00) -> flat (1st at low LR); pick stays t8_f3_pick5.
- f5 1084M vs pick2 .57 (1.13/0.87) -> map-5 pick t8_f5_pick3; f4 1258M vs pick3 .53 (flat-ish, 1st).

## Nov 22 afternoon (user back)
- User played on the phone (modded APK upgraded to game_mod_all.apk, same signing key, data kept) and reported: on map 4 the agent ignores the turret shells.
- Recording analysis: 5/14 blue deaths on map 4 were red-turret shells (BR1) in the turret column x 404-446. Real turret shells: 60-step cadence
  (matches sim) but speed 12.84 px/step at spawn with the same .99668/step damping; SIM HAD RAPID_V = 30.7 (2.4x too fast, taken from a
  normal-shell launch transient). Tank 'unlimited' rapid shells are the same object (12.8 measured). Normal shells 19.7-20.0 (sim 19.95 OK).
  FIX: game6x RAPID_V = 12.84 (sim trajectory now within ~1 step of the real one). Affects map 4 (turrets), map 5 + killing maps (unlimited power).
  -> f4 (from pick3), f5 (from pick3), t10_m1 (latest) restarted on the fixed sim; f3 unaffected.
- User asked about external algorithms on top of RL. Built:
  * nav: map-3 metal crates (objCrateMetal) now costly cells + block rays; map-4 DANGER-AWARE paths: enemy-turret lane cells a
    volley reaches within 12 steps get +40 cells cost, 15 phase buckets x 2 sides precomputed (prewarm 368 fields, 14 s);
    the obs path inputs use them (same dims). Verified: around volley time routes across the lane lengthen / turn away.
  * sim/safety.py veto(): flips a press/release that runs into an enemy shell (tank or turret, exact damped kinematics) when the
    opposite action avoids it. h2h2 --veto-a. Value test running.
- rsync of checkpoints hung (0 bytes after 15 min); scp works in seconds -> code now pushed as a tarball via scp.
- All 4 runs restarted on the corrected sim: f3 from pick5 (crate nav), f4 from pick3 (rapid fix + danger nav), f5 from pick3
  (rapid fix), t10_m1 from latest (rapid fix).
- SAFETY VETO value (sim h2h, both sides +aim, 120 ep): map4 pick3 +veto vs pick3 .57 (kills 1.13 vs 0.83), map3 pick5 .53 (1.07/0.93)
  -> use it. Bridge: state_live.py --veto (own adapter per map; logs 'vetoes' per round).
- HUMAN ANALYSIS (user's phone games, current picks + aim): per game agent vs human points: map1 ~2.6/1.5, map2 2.2/2.3, map3 2/0,
  map4 0/1 (human captured 2 of 4), map5 1.9/0.1. Shots per kill agent 17-19 vs human 5-8 (maps 2/4); per-shot aim quality is
  similar (aimed within target width: agent 11-19%, human 17-23%), but the agent fires ~2x the shells (every drive press fires),
  is EMPTY 10-13% of the time (human 1%), drives 60-80% (human ~20%), and its aimed shots convert ~half as well.
- sim/sniper.py (human-style stationary shooter, + dodging): agent still beats it 39/40, 7.8 shots/kill -> does NOT reproduce
  the human; scripted human models are not good enough. Friend games are the missing data.
- NEW EMPTY_PEN (per live tank-step at zero ammo). t10_m1 (map-1 polish) STOPPED; its 48 workers run t11_m2 = ammo discipline
  on map 2 from t7m2_110: SHOT_COST .015, EMPTY_PEN .002, REWARD=points, lr 3e-5, corrected sim. Watch for passivity.
- Map 4 on corrected sim (+92M from pick3): vs pick3 .58 (1.17/0.82); +aim+veto vs pick3+aim .63 (1.27/0.72) -> map-4 pick = t8_f4_pick4.pt.
- t11_m2 (+51M ammo discipline) vs t7m2_110: .48 (kills 2.26/2.26), +aim both .46 (2.17/2.29) -> equal strength in sim with
  ~30% more kills per shot in training (k/shot .128 -> .178). Its value is vs humans -> needs a phone A/B on map 2.
- f3 corrected-sim 1585M vs pick5 .46 -> 2nd flat -> plateau (pick5 stays). f5 1237M vs pick3 .47 (1st flat).
- t8_f3 STOPPED (plateau); t11_m2 now 2 actors (48 + 100 workers).
- f4 1383M vs pick4 .52 (1.03/0.95) -> flat (1st); pick4 stays.
- BUG: live AimAdapter never set g._shells -> safety veto was inert on the phone (0 vetoes). Fixed (shells from export, PB1/BR1 -> red, BR = rapid); replay of the map-4 human game: 5 flips / 1020 decisions. Needs a bridge restart.
- f5 1435M vs pick3 .55 (1.10/0.90) -> map-5 pick t8_f5_pick4. t11_m2 3572M +aim vs t7m2_110+aim .53 (2.25/2.23) with fewer shells -> map-2 pick t11m2_pick.pt (marginal; human A/B still wanted).
- f4 1570M vs pick4 .47 -> 2nd flat -> STOPPED (pick4 stays). f5 now 2 actors (88 + 60), t11_m2 3 actors (48 + 100 + 60).
- f5 1551M vs pick4 .52 (1st flat). t11_m2 3779M +aim vs t11m2_pick +aim .48 (2.20/2.26) (1st flat). fetch_ckpt.sh now uses scp (rsync flaky).
- t8_f5 1715M vs pick4 .44 -> 2nd flat -> STOPPED (pick4 stays). All flag maps final. NEW t12_m1 (:5559, 60+88 w): ammo discipline on map 1 from ck2342e (win reward, SHOT_COST .015, EMPTY_PEN .002, lr 3e-5).
- t11_m2 3950M +aim vs t11m2_pick +aim .61 (2.36/2.08) -> map-2 pick t11m2_pick2.pt.
- HUMAN SESSION 2 (user, picks + aim + working veto): map1 3-0 (9-3), map2 t11m2_pick2 5-0 (15-5; was 3-3 13-14 with t7m2_110), map3 4-0, map4 pick4 1-0 (was 0-2-2), map5 3-0. Vetoes 3-18/game.
- START ROBUSTNESS (train/eval_starts.py, 40 ep): normal vs synthetic random mid/end-game starts - map1 vs Ace 31/0/9 vs 34/0/6; map2 35/0/5 vs 31/0/9; flag maps vs FlagBot 40/40/40 normal, 39/40/40 random. No meaningful drop (training uses START_MIX .4/.3/.3 everywhere). Points-after-start counting on random killing starts looks too high (~2.8/game) - not yet checked; W/D/L reliable.
- t11_m2 4154M +aim vs pick2 +aim .54 (2.35/2.20, marginal; keep pick2 pending next check). t12_m1 2523M +aim vs ck2342e +aim .49 (2.13/2.21) 1st check, flat.

## Nov 22-23 night: FRIEND played (the actual tournament opponent), current picks + aim + veto
- Results: map5 1W + 1 draw (66 s, 3 agent pickups, no capture), map1 W 3-2, W 3-2, L 1-3 (points 7-7), map3 W (132 s), map4 99 s unfinished.
- Fights: friend OUT-KILLS the agent: map1 6-4, map3 16-8, map4 9-10, map5 15-9. Shots/kill agent 16-36 vs friend 5-14; agent drives
  69-84% (friend 14-23%), agent empty 12-14% (friend 3-4%). Same picks vs the user: agent won fights 13-2 (map3), 9-2 (map5) -> the
  friend is much stronger than the user.
- Flag style: friend DEFENDS (tanks rarely in our half; one tank raids ~20% on maps 3/4; he picked up our flag once on 3 and on 4).
  Agent needs 2-3 pickups per capture (carrier killed). Risk in the final: draws (0-0) on flag maps if he defends better.
- Action: the only measured fix vs a human = ammo discipline (map 2: driving .59 -> .46, user 3-3 -> 0-5). t11_m2 stopped (pick2 kept);
  NEW t13_f3/f4/f5 (:5557/5558/5560, 70/70/68 w): flag specialists from picks with SHOT_COST .015 + EMPTY_PEN .002 (approach .15 kept
  against passivity), lr 3e-5. t12_m1 (map-1 ammo) continues.
- h2h2 now reports side-A drive share / empty share / shots per game. Map 2 (+aim both, 60 ep): t7m2_110 drive .49 empty .04 shots 23.9; t11m2_pick2 drive .34 empty .02 shots 18.2 and wins .58 -> ammo discipline measurably changes the behaviour the friend exploits.
- t12_m1 2666M +aim vs ck2342e+aim .51 (2.21/2.14), drive .77->.68, empty .06->.02, shots 22.3->18.5 -> map-1 pick t12m1_pick.pt (ck2342e = fallback).
- t13 flag ammo discipline (SHOT_COST .015, EMPTY_PEN .002) FAILED: h2h vs picks (aim both, 120 ep): f3 .20, f4 .11, f5 .36
  (drive .38/.32/.73, i.e. it drove less but stopped winning). STOPPED. NEW t14_f3/4/5: mild version (SHOT_COST .005, EMPTY_PEN .0005).
- METRIC ERROR (correct earlier notes): on flag maps the h2h 'kills/game' column is the game score = capture POINTS (2 x win rate),
  not kills. All flag-map 'kills' figures in this log are 2x win rate. Killing-map figures are real kills.

## AUDIT (Nov 23) - corrections to earlier notes/reports
- aim/veto counts in state_live logs were CUMULATIVE over a session, not per game (never reset); fixed. Earlier 'vetoes 3-18/game' and
  multi-round 'aim presses/game' figures are wrong (mocks ran 1 round per process, so those are per game).
- Friend map 1: the game's score says 7-7 over 3 games, not 'out-killed 6-4': tools counting deaths by teleport miss the round-ending kill.
  All recording-derived kills on killing maps (incl. the user's map-2 9-11, and shots/kill there) are undercounted the same way.
- User's 19:13 session: 0 wins for the user, 8 agent wins + 1 empty draw (I reported '1 of 9').
- User map 2 (5 games, t11m2_pick2): shells per game agent 18.6 vs user 16.6 (I claimed the agent fired fewer).
- Mocks 1-7: 13 competitions, 65 games, 63 won; map-1 losses 2 of 13 (I reported 14 competitions / 3 losses, and '2 of 12').
- Selection noise: picks were chosen by repeated n=120-160 checks (95% CI about +-.09/.08). Single results .52-.57 are not
  individually significant; map-1 t12m1_pick (.51) was adopted on behaviour, not strength. User sessions are few games each.
- 600-GAME RECHECKS (fresh seeds 9000+, aim both, no veto; CI +-.04): map1 t12m1_pick vs ck2342e .47 -> REVERTED to ck2342e; map2 t11m2_pick2 vs t7m2_110 .53 (inconclusive, drive .34 kept); map3 pick5 vs t5b_562M .71; map4 pick4 vs pick3 .55; map5 pick4 vs pick3 .54. (flag 'kills' = 2 x win rate)
- Bridge: --agents '2=a.pt|b.pt' = blind balanced A/B per round (results log the checkpoint actually used). phone_play.sh now A/Bs map 1 (ck2342e|t12m1_pick) and map 2 (t11m2_pick2|t7m2_110) -> captures/state_live/human_ab.jsonl.
- 600-game checks (aim both, seeds 20000+, CI +-.04): t14 mild flag ammo f3 .51, f4 .42 (worse), f5 .47; t12_m1 3045M vs ck2342e .48 (2nd, also .47).
  -> none adopted, all four STOPPED. Ammo discipline closed: no strength gain on any map in the sim.
  NEW: t15_f3/4/5 (lr 1e-5, original flag settings, from picks) and t10_m1 RESUMED (plain low-LR polish of ck2342e; was never evaluated).
  Adoption rule from now on: 600 games, win rate > .54.
- USER: make sure there is no unnecessary training -> ALL runs stopped (t10_m1 2480M+, t15_f3/4/5 only ~10M in; ckpt_stopped2.pt saved). Remaining: one 600-game check of t10_m1 (local CPU). No new training without a specific reason.
- Deleted the twice-hourly 'Overnight watch' session timer (it told me to keep boxes busy). AWS boxes are idle but still RUNNING (learner g6e.2xlarge, actors c7a.48xlarge + c7a.24xlarge) pending the user's decision to stop them.
- AWS: user asked to stop; i-0b8f6e406e7480dd2, i-0491eb8b04b3b5343, i-0268af23b4df320dd STOPPED (EBS kept; nothing of ours running). g7 (other agent's) was already stopped, untouched. New public IPs on restart.
- 600-GAME VETO CHECK (pick+aim+veto vs pick+aim, seeds 30000+, CI +-.04): map1 .49, map2 .53, map3 .54, map4 .51, map5 .55. The earlier
  .57 on map 4 (120 games) did NOT replicate. Bridge: --veto now applies on maps 2,3,5 only (--veto-maps).
- t10_m1 2516M vs ck2342e .50 (600 games) -> no gain; map-1 pick stays ck2342e.
- Nov 25 friend session (final setup): map3 3-0 captures (28-75 s), map1 one 0-0 aborted round. Too few games to change picks. TOURNAMENT: tools/play_phone_final.sh (180 min, logs human_tournament.*).
