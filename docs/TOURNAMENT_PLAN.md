# Tournament plan: beat the friend over 10 competitions × 5 tank maps

Written 2026-11-22. Facts marked **[code]** come from the decompiled game (docs/gamecode); citations at the end.

---

## 0. Current picks (600-game rechecks, fresh seeds, aim both: map2 .53 vs t7m2_110 [inconclusive], map3 .71 vs t5b_562M, map4 .55 vs pick3, map5 .54 vs pick3; CI +-.04)
### Picks (updated Nov 22, overnight)
| map | agent | aim | evidence |
|---|---|---|---|
| 1 rmTank6P (kill) | runs/best/ck2342e_endgame.pt | on | t12m1_pick (ammo discipline) is .47 vs it over 600 games (95% CI .43-.51): not stronger; kept only as a candidate for an A/B vs the friend |
| 2 rmTank6P2 (kill) | runs/t6/t11m2_pick2.pt (t11_m2 ammo discipline, 3950M) | on | +aim vs previous pick .61 (2.36/2.08); previous pick +aim vs t7m2_110 .53, ~30% fewer shells per kill in training; vs human: untested |
| 3 / 4 / 5 (flag) | runs/t5/t8_f3_pick5.pt / t8_f4_pick4.pt (corrected turret speed + danger paths; .58 vs pick3, .63 with aim+veto) / t8_f5_pick4.pt (per-map fine-tunes, low-LR polish 3e-5) | on | vs previous picks .68 / .66 / .57 then f5 pick3 .57 vs pick2 (120 ep); f3 .67 vs t5b_562M; mocks 2/2 every time |
Run: `tools/mock_tournament.sh` (EXTRA="--aim", per-map AGENTS); tiles map1 291,177 | map2 291,480 | map3 291,780 | map4 711,177 | map5 711,480.
Training: t5b_flag (:5557), t7_m1 (:5559), t7_m2 (:5560) - replace picks when h2h (with kills/game) beats them.

## 1. How points actually work (and what that means)

The competition is the game's own **6P Tournament** (`global.gamemode == 2`): rooms 105–109 = the five 6P tank maps.

| # | Room | Mode | Points to a team **[code]** |
|---|---|---|---|
| 1 | rmTank6P (house map) | killing | its **kills** in that game (0–3), win or lose |
| 2 | rmTank6P2 (palms + metal crates) | killing | its kills (0–3) |
| 3 | rmTank6P3 (metal crates, wall gates) | flag | **2** if it captures, else 0 |
| 4 | rmTank6P4 (two turrets) | flag | 2 / 0 |
| 5 | rmTank6P5 (6 power crates, palms, oval walls) | flag | 2 / 0 |

- Killing: the game ends at 3 kills or after 1:30; `p1cupscore += player1` adds the kill count **[code]**. A 3–2 *loss* still banks 2 points.
- Flag: carrying the enemy flag into your own home ends the game at once with +2 for the carriers **[code]**. There is **no timer** in flag rooms (no step event in objTank2vs2Control), so a flag game lasts until someone captures.
- Competition winner = higher total (max 12). Tournament winner = more competitions won out of 10.

**Consequences:**
1. **Every kill on a killing map is one point either way.** The objective there is the *kill difference*, not winning. Our current reward (win ±1, kill ±0.3) is misaligned: it rewards protecting a lead, which is exactly the late-round camping you saw. Fix: reward ±1 per kill (zero-sum), no win bonus.
2. **Flag maps are worth half of all points (6 of 12), and each one is a ±2 swing.** We currently have *zero* capability there. That is the biggest risk to the tournament.
3. Series maths (best of 10, ties possible). P(win series) by per-competition win probability p:

   | p | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
   |---|---|---|---|---|---|---|
   | win series | 0.50 | 0.63 | 0.75 | **0.85** | 0.92 | 0.97 |

   Target **p ≥ 0.75 per competition**. With killing maps alone we can't get there; we must also win most flag games.

---

## 2. Flag domain: what the code says

**Rules [code]:**
- Each team's flag and **home sit on its middle tank's spawn**: red (256, 360), blue (1024, 360). Distance between them is 768 room px, so a capture run is at least ~5 s at top speed (152 px/s), more with turning.
- Touching the enemy flag picks it up (only if alive and the flag is free), and it then follows the carrier.
- If the carrier is hit, the **flag teleports back to its base instantly**. No dropped flag, no return mechanic.
- Reaching your own home while carrying = capture. Your own flag does **not** need to be at home.
- Kills score nothing directly but lock the victim in its pen for **270 steps = 9 s** (killing mode: 4 s), at far-corner pens (non-DM respawn positions). Removing a defender or attacker is a long tempo swing.
- Shields, powers and recoil work as in killing mode. On map 5, the 6 power crates are critical: a **shield lasts 8 s, longer than a capture run, so a shielded carrier is uncatchable**; speed doubles drive force.
- **Map 4 turrets:** each fires two rapid shells in opposite directions every 60 steps (2 s) along a fixed line. The left turret's shells only hurt blue and the right one's only hurt red, so each guards its own side like a timed gate.
- **Map 3:** 8 pushable metal crates (cover that stops shells) plus wall gates. **Map 5:** 12 palms, 2 big palms, 7 oval walls, 6 crates.

**Strategic shape:**
- The game is a race. Flags are only safe while their carrier lives, so the real skills are: escorting your carrier home, killing the enemy carrier (instant flag return), and keeping enough defence near your own flag.
- Tanks only drive along their heading and turn only while stopped, so carrying the flag home is a **navigation problem** the killing agent never learned.
- One capture decides the game, so variance is high. A disciplined, consistent policy beats a flashy one.

---

## 3. Flag plan

**Infrastructure (reuse almost everything):**
1. **Exact simulator:** port maps 3/4/5 into `game6x` (MAP6=3/4/5): flags, homes, pickup/return/capture, 9 s jail and non-DM respawns, turrets (60-step cycle, team-specific shells), metal crates, oval walls, power crates. Validate against recorded real games, as done for the movement fit.
2. **Game mod:** flag rooms use a different controller (`objTank2vs2Control`), so add the exporter and in-game control events there too. Export flag positions/owners, turret phase and the **room name**, so the bridge knows which map it's on during a tournament and loads the right agent.
3. **Bridge:** map-aware `state_live` that switches agent per room automatically, so it can play a whole tournament unattended.

**Learning setup:**
- **One flag agent for all three maps,** with a map id input. They share the core skills (grab, escort, intercept, defend), and per-map fine-tunes are possible if needed. Warm-start the aiming and dodging layers from the killing agent.
- **Inputs:** flag positions and carriers, vectors to own home and to the enemy flag, "I carry", "teammate carries", the turret timer, and time since the last capture attempt.
- **Reward:** +1 capture / −1 enemy capture (zero-sum, matching tournament points). Add **potential-based shaping** Φ = (our carrier's progress home) − (enemy carrier's progress home) + pickup term. That shaping provably leaves the optimal policy unchanged (Ng et al. 1999) and gets annealed. Kills get a small reward early, then go to 0. No timer, so cap episodes at ~3 min as a draw with a small penalty, to discourage stalling.
- **Curriculum, reverse-curriculum style (Florensa et al. 2017):** start some episodes with our tank already carrying near home, then farther out; also with the enemy carrying, so it learns to intercept. This is the same start-state machinery we built for endgames.
- **Opponents:**
  - scripted flag bots (rusher, defender, carrier hunter), plus the Ace adapted to flags
  - a self-play league with PFSP
  - **exploiter agents**, AlphaStar-style (Vinyals et al. 2019)
  - a **human-imitation opponent** from recorded games
- **Roles:** three tanks with one shared policy. Slot id is already an input, so attacker/defender roles can emerge (as studied in ROMA, Wang et al. 2020). Add explicit role conditioning only if they don't.

**Estimated effort:** about 1 day of engineering (simulator port, exporter, bridge), then 1–2 days of AWS training per iteration.

---

## 4. Killing-map improvements (literature + our data)

Ordered by expected value for *this* tournament:

1. **Reward = tournament points.** ±1 per kill, zero-sum, no win bonus, and no reward for protecting a lead. Directly fixes the late-game camping and matches the score. Cheap.
2. **Aim assist at play time** (already built): 12–3 vs you with it, 5–2 against you without. Keep it on in the tournament for killing maps. Training with it gave no gain (stopped).
3. **League with exploiters** (AlphaStar; DeepMind CTF used a 30-agent population, Jaderberg et al. 2019). Exploiters find the weaknesses a human finds (your friend beat the agent 5–4), so the main agent learns to close them. Costs extra compute; the box-2 slot is the natural place.
4. **Human data:** train an imitation policy from recorded games (you and your friend, every step is logged now), and use it as a training opponent. Optionally KL-regularise toward human-like play (piKL, Jacob et al. 2022; Bakhtin et al. 2023) to stay robust against human styles. Your friend's games are the most valuable data we can get.
5. **Memory** (run B, live): keep only if the next head-to-head shows a clear gain.
6. **Decision-time search:** we have an exact simulator, so short rollouts can be run before committing to risky presses (the aim assist is the simplest case). Needs a faster simulator core (Numba/C, 10–50×) to fit 30 Hz. A larger project; only if time allows.
7. **Population-based tuning of reward weights and hyperparameters** (FTW used PBT). Useful once the flag agent exists.

---

## 5. Priorities and schedule

| Order | Work | Why |
|---|---|---|
| 1 | Flag infrastructure: sim port of maps 3–5, exporter on the flag controller, room-aware bridge | 6 of 12 points currently at zero |
| 2 | Start flag training (all 3 maps), with shaping + reverse curriculum + scripted bots | |
| 3 | Killing reward → ±1 per kill; continue the map-2 run with it | Aligns with points, fixes camping |
| 4 | Human-imitation opponents from recorded games; more recorded friend games | Robustness vs humans |
| 5 | League/exploiters on box 2 (replacing run B if memory shows no gain) | |
| 6 | Full mock tournaments on the emulator (all 5 maps, scored like the cup) | The metric that matters |

**Open questions for you:** when is the tournament? Will it run on your phone with the modded APK? (Needed for exact state on all five maps.)

---

## Sources
- Jaderberg et al., *Human-level performance in 3D multiplayer games with population-based RL* (Capture the Flag), Science 2019. https://arxiv.org/abs/1807.01281, https://deepmind.google/blog/capture-the-flag-science/
- AlphaStar league (main agents, main/league exploiters, PFSP). https://deepmind.google/research/breakthroughs/alphastar/, replication notes: https://arxiv.org/pdf/2011.13729
- Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO), NeurIPS 2022. https://arxiv.org/abs/2103.01955
- Florensa et al., *Reverse Curriculum Generation for RL*, CoRL 2017. https://arxiv.org/abs/1707.05300
- Ng, Harada, Russell, *Policy invariance under reward transformations* (potential-based shaping), ICML 1999. https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html
- Jacob et al., *Modeling Strong and Human-Like Gameplay with KL-Regularized Search* (piKL), ICML 2022. https://arxiv.org/abs/2112.07544 ; Bakhtin et al., *Mastering No-Press Diplomacy via Human-Regularized RL and Planning*, ICLR 2023. https://iclr.cc/virtual/2023/poster/11320
- Lanctot et al., *A Unified Game-Theoretic Approach to Multiagent RL* (PSRO), 2017; survey https://arxiv.org/html/2403.02227v2
- OpenAI Five, *Dota 2 with Large Scale Deep RL* (zero-sum reward, team spirit, γ annealing), 2019. https://arxiv.org/abs/1912.06680
- Wang et al., *ROMA: Multi-Agent RL with Emergent Roles*, ICML 2020. https://arxiv.org/abs/2003.08039
