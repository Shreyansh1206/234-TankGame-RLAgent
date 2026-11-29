# 234-agent: a reinforcement-learning team for the Tanks minigame in "2 3 4 Player Games"

The goal was an agent for the **6-player 3v3 Tanks mode** of the Android game *2 3 4 Player Games* (a GameMaker app,
package `com.ction.playergames`). It had to beat a friend, a human controlling three tanks, in a tournament of
10 competitions across 5 maps.

**Outcome: we lost the final 5–2.** The agent was strong against every bot we could build, and it beat the author's own
play 16/16, but it lost to a patient, defensive human on the two maps that mattered most (map 2 and map 3). This
README covers the whole path (measuring the game, building an exact simulator, training, play-time tooling, the tournament)
and what went wrong, so that the next attempt can start from here.

- [1. The game and the task](#1-the-game-and-the-task)
- [2. Timeline](#2-timeline-how-the-approach-evolved)
- [3. Phase 1: measuring the game](#3-phase-1-measuring-the-game)
- [4. Phase 2: human data from YouTube](#4-phase-2-human-data-from-youtube)
- [5. Phase 3: the exact simulator](#5-phase-3-the-exact-simulator-from-decompiling-the-game)
- [6. Phase 4: the agent: architecture and training](#6-phase-4-the-agent-architecture-and-training)
- [7. Phase 5: flag maps](#7-phase-5-flag-maps)
- [8. Phase 6: play-time tooling](#8-phase-6-play-time-tooling-aim-assist-safety-veto-blind-ab)
- [9. The tournament and why we lost](#9-the-tournament-and-why-we-lost)
- [10. Lessons](#10-lessons)
- [11. Repo layout and how to run things](#11-repo-layout-and-how-to-run-things)

---

## 1. The game and the task

**Controls: one button per tank.** Released, the tank rotates in place (about 210°/s). Every press *reverses* the
rotation direction. Held, the tank drives forward (about 145 px/s) and stops instantly on release. Each press also fires
a shell if the tank has ammo. So there are only two actions per tank (press or release), and aiming means timing
presses so the barrel lines up. One shell kills.

**6P Tournament.** Two teams of three tanks. The agent controls all three tanks of one team and a human controls the other
three (the human has three on-screen buttons). The tournament is five maps; each is a "competition":

| # | map | mode | points to a team |
|---|---|---|---|
| 1 | `rmTank6P` (house map) | killing | the team's kills (0–3), win or lose |
| 2 | `rmTank6P2` (palms, pushable metal crates) | killing | its kills (0–3) |
| 3 | `rmTank6P3` (crates, wall gates) | capture the flag | 2 if it captures, else 0 |
| 4 | `rmTank6P4` (two firing turrets) | capture the flag | 2 / 0 |
| 5 | `rmTank6P5` (power crates, palms, oval walls) | capture the flag | 2 / 0 |

The scoring rules came from the decompiled game code (`docs/TOURNAMENT_PLAN.md`). On killing maps the objective is the
*kill difference*, not winning: a 3–2 loss still banks 2 points. Flag maps are worth half of all points, and each is a
±2 swing.

## 2. Timeline: how the approach evolved

```mermaid
flowchart LR
  A["Measure the game<br/>(phone + scrcpy video)"] --> B["Pymunk simulator<br/>vision-based eval"]
  B --> C["YouTube human data<br/>(calibrate bots)"]
  C --> D["Decompile the game<br/>exact state export"]
  D --> E["Exact engine game6x<br/>PPO self-play on AWS"]
  E --> F["Flag maps: nav fields,<br/>FlagBot, geodesic shaping"]
  F --> G["Play-time assists:<br/>aim + safety veto"]
  G --> H["Tournament vs human<br/>lost 5-2"]
```

The biggest turn was step D. A vision-based bridge (reading the game from video) was the sim-to-real bottleneck. Decompiling
the GameMaker bytecode gave us the exact rules *and* a way to read the exact game state from the real game, and
everything after that was much cleaner.

## 3. Phase 1: measuring the game

Documentation of the game's rules didn't exist, so we measured it. All measured rules are in `docs/mechanics.md`
(with confidence markers), and constants are in `sim/params.py`.

- **Phone control** (`phone/scrcpy_client.py`): the game ignores `adb shell input tap` (taps shorter than about 50 ms), so
  we built a scrcpy client that streams video and injects real multi-touch with device timestamps.
- **Measurements** (`phone/exp_*.py`, `phone/rules6_*.py`, `phone/probe6.py`): rotation and drive speed, press-reverses-rotation,
  ammo (5 slots, refill 1 shell per 1.5 s in 6P), heat, spiked walls on the 4-player arena, shell physics, input latency
  (a 1–3 step delay, which we later trained for).
- **Emulators**: the game ran in up to three parallel Android emulators (`tools/emu.sh`), which gave us a safe place
  to run real-game evaluations unattended.

## 4. Phase 2: human data from YouTube

We tried to learn from human footage (`data/yt/`, pipeline described there). It was a large effort and a useful negative result.

1. Catalogue and download about 1,480 videos (349 hours); keep the tank-arena segments (about 9.8 h in 1,106 segments).
2. Classify arenas by clustering keyframes, with manual review. Other minigames with a similar HUD (Sushi, Snake, a soldier game,
   racing) had to be filtered out. This was a major source of bad labels.
3. **Press recovery**: the on-screen buttons light up when pressed, so presses can be read from video. We validated this
   against emulator ground truth at 99.9% frame accuracy.
4. Human statistics: about 35–45 presses per player-minute; median hold 0.20 s; footage players aim well only slightly
   above chance (barrel within 10° of an enemy at 18% of presses vs 14.6% by chance). Most footage players are button-mashers.

**Verdict.** Footage was good for calibrating *timing* (bots with human press rates and reaction delays), but it could not
teach state-dependent play, and a learning curve showed it would need roughly 5–10 hours of clean tracked data for that.
The final test is also *one* human driving *three* tanks, which no footage shows. So YouTube data was used to calibrate bots
(`sim/bots.py`), not to train the agent by imitation.

## 5. Phase 3: the exact simulator, from decompiling the game

- **Decompile.** The game is GameMaker (`assets/game.droid` VM bytecode). We decompiled it with UndertaleModTool and read all the
  GML (`docs/gamecode/`, `tools/gmdis.py`). This gave the exact scoring, flag, turret, shield and respawn rules.
- **State exporter (the mod).** `tools/gamemod/exporter.gml` is appended to the game's controller step event and streams the
  exact world state (tanks, shells, flags, crates, scores) over TCP port 7777 (through `adb reverse`) at 30 Hz. The same mod
  accepts key-driven control for the agent's team. The user authorized running the modded game on their own phone.
- **Exact engine.** `sim/game6x.py` is a pure-Python re-implementation in the game's own room coordinates: physics fitted
  to a real hold test (mass, damping, recoil), shell speeds measured in the real game, crate pushing, palms and bricks,
  both the killing rules and the flag rules, power crates, turrets.
- **Result of exactness.** The first exact-engine checkpoint (677M steps) beat the scripted "Ace" team 13–1 at difficulty 0.6 and
  12–7 at 1.0 in the *real game*. The checkpoint trained on the old approximate sim went 6–28.

(The earlier `sim/game6.py` and the pymunk `sim/game.py` are kept for history.)

## 6. Phase 4: the agent: architecture and training

```mermaid
flowchart TB
  subgraph OBS["Per-tank observation (egocentric, from exact state)"]
    S["self: pos, heading, ammo, power, pen, flag, ...<br/>+ nav vector (flag maps)"]
    E["3 enemies: bearing, range, lead-point aim error,<br/>would-a-shot-hit, clear line of sight"]
    M["2 teammates"]
    H["K nearest shells: relative pos, velocity,<br/>time to impact"]
    C["K nearest crates / obstacles"]
  end
  S --> fs["MLP"]
  E --> fe["shared MLP per enemy<br/>+ masked mean/max pool"]
  M --> fm["MLP + pool"]
  H --> fh["MLP + pool"]
  C --> fc["MLP + pool"]
  fs & fe & fm & fh & fc --> T["trunk: 2 x Linear(256) + ReLU"]
  T --> TM["team context =<br/>mean over alive own tanks"]
  T --> HD["head"]
  TM --> HD
  HD --> L["1 Bernoulli logit per tank<br/>(press / release)"]
  PRIV["Critic only: privileged full state<br/>(all tanks, shells, flags, opponent kind)"] --> V["value (centralised critic)"]
```

- **One shared actor for the three tanks.** Each tank gets its own egocentric observation, the weights are shared, and
  a team-context vector (the mean of the tanks' hidden states) lets them coordinate. The joint log-probability is the
  sum over alive tanks. Entity encoders with masked pooling avoid the permutation problem of "enemy slot 1, 2, 3 sorted by
  distance".
- **Centralised critic** on privileged state (the actor never sees it), as in standard asymmetric actor-critic PPO.
  An optional GRU memory variant exists (`NetR`, `MEMORY=1`) but the final picks are the feed-forward net.
- **Raw 1-bit control.** No macro actions. The agent learns aiming by itself; the observation provides lead-point aim error
  and ticks-to-align, which were the fixes agreed after the first failures (below).
- **PPO self-play league** (`train/ppo_team.py`): actors run the exact engine on AWS CPU boxes (180 workers, about 90k
  steps/s after precomputing navigation tables), and the learner trains on a GPU box. Start-state mix: 40% normal starts,
  30% snapshots from real play, 30% synthetic random mid/end-game states (random positions, headings, ammo, powers, flag
  carriers), which removed any weakness from unusual positions (measured, `train/eval_starts.py`).
- **Curriculum and opponents.** Targets → easy → medium + self-play pool → strong scripted Ace team + league
  (`sim/ace6.py`, `sim/opp6.py`), with human-calibrated bots and, on flag maps, a scripted FlagBot.
- **Rewards.** Killing maps: reward = points (kill difference), not win/loss, once we understood the scoring. Small
  shot cost, empty-press penalty and bump penalty to reduce spraying and wall-hugging. Flag maps: potential-based
  shaping with a *geodesic* distance to the flag.

**First failures that shaped this** (`agent-learning-problems` in our notes): the first 4-player agent "won" only because the
bots were weak; it sat still, sprayed 2–3 shots/s at 1.4–1.9% kills per shot, and its skill knob had no effect on results. The
fixes were aim features in the observation, shared entity encoders, an asymmetric critic, a properly calibrated bot ladder,
and kill-per-shot metrics.

## 7. Phase 5: flag maps

The first flag agent (`t4`) was judged "very bad" by playing against it: no strategy, wall bumping, random shots. Flag play
is mostly **navigation** (tanks only drive along their heading and turn while stopped), which the killing agent never learned.

```mermaid
flowchart LR
  MAP["Map grid<br/>(walls, palms, crates)"] --> DJ["Dijkstra distance fields<br/>(48 px coarse cells)"]
  DJ --> NAVOBS["+14 nav features in obs<br/>(geodesic direction to flag/home)"]
  DJ --> SHAPE["geodesic potential<br/>FLAG_APPROACH reward"]
  DJ --> BOT["FlagBot (scripted roles)<br/>35% of opponents"]
  TUR["Map 4: turret danger fields<br/>15 phase buckets x 2 sides"] --> NAVOBS
  TUR --> BOT
```

- `sim/nav.py` computes Dijkstra fields with palms and metal crates as costly cells, precomputed ray and nearest-cell tables, and
  **map-4 turret danger fields** (after the user noticed the agent standing still in front of turret fire).
- A throughput bug was found and fixed along the way: nav-field misses (about 70 ms each) dropped training to 10k steps/s;
  pinning all coarse fields before forking workers restored about 90k steps/s.
- Crates are *pushable* in the real game; making them passable in the sim was a bug, fixed with push physics.
  A measured shell speed of 12.84 px/step replaced an earlier value taken from a launch transient.
- Per-map fine-tunes with low-LR polish, then picks by head-to-head matches (`train/h2h2.py`), adopting a candidate only if it won more
  than 54% over 600 games (95% CI about ±0.04).
- Tried and dropped: an "exploiter" opponent (collapsed or degraded the policy), and strict ammo discipline on flag maps
  (win rates fell to 0.20 / 0.11 / 0.36).

## 8. Phase 6: play-time tooling (aim assist, safety veto, blind A/B)

Because the state is exact, we layered **non-learned helpers** on top of the policy at play time (`phone/state_live.py`):

- **Aim assist** (`sim/aimassist.py`): if a press is certain to hit an enemy within the assumed delay, force it.
- **Safety veto** (`sim/safety.py`): if a shell is about to hit a tank, flip that tank's action to dodge. It helped on maps 2, 3 and 5
  (600-game win rates 0.53 / 0.54 / 0.55 with it vs 0.49 / 0.51 for maps 1 and 4, where it was left off).
- **Blind A/B** (`--agents "2=a.pt|b.pt"`): alternate two checkpoints round by round without telling the human which is which.
- **Human play** (`phone/state_live.py --ingame`, `tools/play_phone_final.sh`): the agent plays BLUE inside the modded game
  while a human plays RED by touch, with the full-state recording saved.

## 9. The tournament and why we lost

Final picks, one agent per map (the bridge switches model when a map opens):

| map | agent | aim | veto |
|---|---|---|---|
| 1 | `runs/best/ck2342e_endgame.pt` | on | off |
| 2 | `runs/t6/t11m2_pick2.pt` | on | on |
| 3 | `runs/t5/t8_f3_pick5.pt` | on | on |
| 4 | `runs/t5/t8_f4_pick4.pt` | on | off |
| 5 | `runs/t5/t8_f5_pick4.pt` | on | on |

**Result: lost 5–2 in competitions** (30 real rounds, from `captures/state_live/human_tournament.jsonl`):

| map | rounds (agent W–L) | points (agent–friend) |
|---|---|---|
| 1 (kills) | 4–3 | 15–17 |
| 2 (kills) | **0–7** | 11–21 |
| 3 (flag) | **1–6** | 2–12 |
| 4 (flag) | 2–2 | 4–4 |
| 5 (flag) | 3–2 | 6–4 |

**What went wrong**
- **Map 2 was never measured against him.** Our pick had a 0.53 sim win rate against the previous model, and that said nothing about how it
  would play a human. It lost 7 of 7, always close (3–2, 3–1).
- **Map 3 was our strongest sim result (0.71 vs another agent) and lost 6 of 7.** The rounds ran 50–250 s: he sat on defence and the
  agent kept firing about twice as many shells as he did without capturing.
- **Earlier sessions had warned us.** Over 6 finished rounds, the friend out-killed the agent on flag maps 3 and 5 using a
  turret style: he drives only 14–23% of the time and fires about 5–8 shells per kill, while the agent drove 69–84% of the time
  and fired 16–26. Our fix, ammo discipline, helped in sim on killing maps but wrecked the flag agents, and a "Sniper"
  bot built to imitate him was beaten 39/40, so it wasn't a useful partner.
- **Self-play and scripted bots measured the wrong opponent.** Every adoption decision (600-game head-to-head tests) was against
  other agents or bots, never a patient human.

## 10. Lessons

1. **Test against the real opponent type early.** The adoption rule (600 games, win rate above 0.54) was statistically careful but
   measured the wrong thing. A few dozen recorded games against the friend on every map would have been worth more than
   thousands of self-play evaluations.
2. **Exactness paid off.** Decompiling the game and exporting its exact state turned the sim-to-real gap from the main problem into a
   solved one (6–28 → 13–1 against the same scripted team).
3. **Hand-built bots are hard to make human-like.** Both our Ace team and the Sniper were poor stand-ins for a real human's
   patience, positioning and shot economy.
4. **Reward design mattered most on the objective, not just the win.** Switching killing-map reward to kill difference matched the
   scoring rules; flag shaping needed geodesic distance, not Euclidean.
5. **Measure your reports.** Several early numbers were wrong (kills counted from teleports missed round-ending kills; flag
   "kills" were really points; a "6–4" was actually 7–7). These were caught in an audit and fixed in `docs/NIGHT_LOG.md`.
6. **Possible next steps:** train directly against recorded human games (behaviour cloning of him, or a league that includes his
   style), a defensive/turret-style opponent in the league, and a reward that penalises wasted shots on killing maps while
   keeping the flag maps' aggression.

## 11. Repo layout and how to run things

```
sim/       simulators and opponents
  game6x.py      exact 6P engine (room coordinates)  <- the one used for everything final
  team_env.py    Gym-like team environment, observations, rewards, start mixes
  nav.py         Dijkstra fields, turret danger fields, prewarm
  flagbot.py     scripted flag bot + dodge;   ace6.py / opp6.py   scripted killing opponents;   sniper.py   human-style bot
  aimassist.py, safety.py   play-time helpers
  game6.py, game.py, params.py, bots.py, mp_env.py   older sims (6P approximate, pymunk 1P/4P) and calibrated bots
train/     ppo_team.py (PPO learner/actors), h2h2.py (head-to-head), eval_flag.py, eval_starts.py
phone/     state_live.py (exact-state bridge to the modded game), scrcpy client, measurement experiments, vision tools
tools/     emu.sh, play_phone_final.sh, mock_tournament.sh, fetch_ckpt.sh, gamemod/ (mod sources: exporter.gml, csx, build.sh)
data/yt/   YouTube human-data pipeline, dataset, id lists
docs/      mechanics.md, RULES_6P.md, TOURNAMENT_PLAN.md, TRAINING_PLAN.md, NIGHT_LOG.md (full log), gamecode/ (decompiled GML)
captures/  small kept recordings: human_games/ (including tournament games), state_live/ (results)
runs/      checkpoints (only the final picks and runs/best are tracked in git)
```

**Set up**

```bash
uv venv --python 3.10 && uv pip install -r requirements.txt     # torch 2.14 (CUDA), numpy, pygame, pymunk, ...
```

**Play against the final agent in the simulator** (no phone needed): see `sim/play6.py` and `train/h2h2.py`.

```bash
SIM6=x MAP6=3 .venv/bin/python -m train.eval_flag runs/t5/t8_f3_pick5.pt          # flag map vs the scripted bots
SIM6=x MAP6=2 .venv/bin/python -m train.eval_starts runs/t6/t11m2_pick2.pt --opp ace:1.0   # robustness to random starts
```

**Train** (the final runs used AWS; adjust workers to your machine):

```bash
SIM6=x MAP6=3 .venv/bin/python -m train.ppo_team --name myrun --workers 14 --envs-per-worker 8
```

**Phone** (needs the *modded* APK, which is not in this repo; see `tools/gamemod/` and the notes below):

1. Build the mod yourself: decompile the original game with UndertaleModTool, apply `tools/gamemod/*.csx` and `exporter.gml`, re-sign (`build.sh`).
   The original and modded APKs are not redistributable and are git-ignored.
2. `adb reverse tcp:7777 tcp:7777`, then `bash tools/play_phone_final.sh` (it waits for the phone, then starts the bridge).
3. Open *Team vs Team 6P*; the agent plays BLUE and you play RED by touch. Results are saved to `captures/state_live/`.

**Not in the repo** (download or rebuild yourself): the Android SDK, JDK, scrcpy and platform-tools, UndertaleModTool, the game APKs,
the YouTube videos (ids are in `data/yt/selected_ids*.txt`), emulator images, intermediate checkpoints and large raw recordings.
`tools/aws_check.sh` and `tools/fetch_ckpt.sh` expect `LEARNER_IP` (and related variables) in the environment.
