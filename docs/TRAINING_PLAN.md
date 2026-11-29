# Training plan: one agent driving 3 tanks in the 6P killing mode (draft for approval, 2026-11-20)

Goal: a policy that controls all 3 tanks of one team in the real 6P sand map (killing variant) and beats a human who
controls the other 3. Training happens in `sim/game6.py`; the policy is then run on the phone through the live bridge
(`phone/ace_live.py`, generalised to a policy).

## 0. What we have now
| piece | state |
|---|---|
| simulator `sim/game6.py` | measured rules (1 shell/press, 5-shell bar, 1.5 s refill, 1:30 round, 1 pt/kill, no respawn, ends on wipe-out, no friendly fire), measured map + start spins. ~16k ticks/s/core bare, ~7k with the Ace opponent |
| opponents | `HumanTeam6` (one human, 3 tanks, attention-limited, footage-calibrated, level 0-1), `AceTeam6` (all 3 tanks, sharp, level 0-1) |
| real-phone bridge | `phone/ace_live.py`: vision (6 tanks, bricks), latency compensation, touch injection, human plays via keyboard, logging |
| real-world check | Ace L1.0 on the real phone wins most rounds vs you (wipe-outs in ~9-11 s); the bot approach transfers |
| old trainer `train/ppo_mp.py` | PPO + MLP for 1 tank in 4P FFA: reusable for the PPO core/worker plumbing only |

## 1. Environment (`sim/team_env.py`, new)
**Control.** Every tick (30 Hz) the agent outputs 3 independent bits (one per own tank: button held or not), exactly like
the real buttons. No frame-skip: the barrel turns 7 deg/tick and good shots need tick precision.

**Sides.** The agent plays red or blue at random each episode (the map is not symmetric: palms differ; start spins differ).
Observations are always written in "own-team frame" so one network serves both sides.

**Latency.** The real loop has ~4-5 ticks (130-170 ms) from frame capture to touch effect. In training each episode draws
an action delay of 3-6 ticks; the observation includes the actions already sent but not yet applied (the queue), so the
policy can predict where its barrels will be when the press lands.

**Observation (per own tank, egocentric, + shared context):**
- own tank i: slot id, alive, x/y, heading (sin/cos), spin direction, held now, held-ticks, ammo, reload progress,
  pending actions in the delay queue
- for each enemy j (set, attention-pooled; hidden if dead or under a palm): relative position (distance, bearing relative
  to own heading), relative velocity, **lead bearing** (where to aim given shell flight time), **ticks until the barrel
  reaches the lead bearing** in the current spin direction and after a flip, **line-of-fire clear** (no wall/brick/crate/palm),
  **would a shot fired now hit** (cheap sim ray test with the target's current velocity)
- for each enemy shell (up to 12 nearest): relative position/velocity, time to closest approach and miss distance for
  this tank (threat)
- teammates (2): relative position, heading, alive, ammo (so they don't block each other's lines)
- map: 12 brick bits, 6 palm bits
- game: time left, score difference, own/enemy alive counts

These "aim / threat" features are the main fix for the old agent, which had to discover geometry from raw positions and
ended up spraying (1.4-1.9% kills/shot).

**Sim-to-real randomisation (each episode):** rotation speed +-3%, drive speed +-5%, shell speed +-5%, reload +-3%,
observation noise (position +-3 px, heading +-3 deg), occasional missed detections (5%), palm behaviour (blocks shells:
50/50, since it is unmeasured), start spin pattern (90% measured, 10% random). This keeps the policy from overfitting
details we have not measured.

## 2. Network (`train/ppo_team.py`, new)
- **Per-tank actor with shared weights**: the same network runs once per own tank on that tank's egocentric
  view -> 1 Bernoulli logit. Three tanks = three samples per tick from one set of weights (3x data efficiency, and it
  does not matter which slot a tank is in).
- **Entity encoder**: enemies, shells and teammates go through small shared MLPs + attention pooling (handles 0-3 alive
  enemies and any number of shells without slot permutation problems, which hurt the old MLP).
- **Team context**: the 3 tank embeddings are pooled and fed back into each actor so the tanks can coordinate (spread
  targets, not block each other, focus fire).
- **Memory**: start with the explicit history features above (delay queue, held-ticks, velocities). Add a GRU in phase 3
  only if the memoryless policy plateaus (it helps with palms/occlusion and opponent habits but makes PPO slower).
- **Centralised critic** (training only): sees the full true state (no noise, hidden tanks, opponent type/level) and
  predicts the team value. Allowed because it is not used at play time.
- Size: ~0.3-0.5 M parameters. Inference on the phone loop costs < 2 ms.

## 3. Reward (team reward, shared by the 3 tanks)
| event | reward | why |
|---|---|---|
| win (more kills at 0:00, or wipe-out) | **+1.0** | the actual objective |
| loss | **-1.0** | |
| draw | **-0.2** | a draw against a beatable human is a failure; stops "hide and wait" |
| enemy tank destroyed | **+0.3** | the score IS kills, so this is aligned with winning, and gives credit 1-2 s after the shot instead of at the end |
| own tank destroyed | **-0.3** | symmetric; teaches dodging and not exposing tanks |
| shell fired | **-0.01** (annealed to 0 after phase 2) | discourages pure spraying early; ammo scarcity takes over later |
| time | 0 | no per-tick penalty (wipe-outs already end rounds early and gamma prefers fast kills) |

- Discount gamma = 0.997 (half-life ~7.7 s; kills are credited ~1-2 s after the shot), GAE lambda = 0.95.
- No aim/approach shaping: it biases behaviour. The aim features in the observation do that job without changing the objective.
- Check: summed over an episode, kills/deaths terms equal 0.3 x final score difference, so the shaping cannot disagree
  with the outcome (verified by a unit test).

## 4. Opponents and curriculum (easy first, as requested)
Every episode the opponent team is sampled from a mix. The mix shifts by **automatic gates**, not by the clock:

| phase | opponents | goal / gate to the next phase |
|---|---|---|
| **P0 targets** (warm-up) | static or slowly spinning blue tanks; random-press team | learn to aim and shoot: kills/shot > 25%, wipe-out in < 20 s |
| **P1 easy** | HumanTeam6 levels 0.0-0.4 (70%), Ace levels 0.0-0.2 (20%), random/spam (10%) | win >= 80% vs this mix over 500 evaluation episodes |
| **P2 medium** | HumanTeam6 0.3-0.8 (40%), Ace 0.2-0.6 (30%), **self-play pool** (30%) | win >= 70% vs HumanTeam6 0.8 and >= 50% vs Ace 0.6 |
| **P3 hard** | Ace 0.5-1.0 (30%), self-play league with prioritised sampling of opponents we lose to (50%), HumanTeam6 0.2-0.9 (20%, keeps it robust to sloppy humans) | win >= 60% vs Ace 1.0; Elo still rising |

- Inside each phase, the Ace level is adapted per worker: raise it when the agent wins > 65%, lower it when < 40%.
- Self-play pool: a frozen snapshot every ~2M steps; sample with prioritised fictitious self-play (more often the ones we
  beat least), plus the latest policy 20% of the time.
- HumanTeam6 is kept in the mix to the end: the real tester is a human juggling 3 tanks, not an Ace.

## 5. Evaluation (every ~5M steps, fixed seeds)
- Benchmarks: HumanTeam6 L .3/.6/.9, Ace L .2/.6/1.0, best previous checkpoint. Both sides.
- Metrics: win/draw/loss, kills per shot (old agent 1.4-1.9%; Ace ~?), survival time, time to wipe-out, Elo.
- Replays rendered as video + playable `sim/play6.py --opp policy` so you can play against any checkpoint.
- Real-phone eval at each phase gate: the policy drives one team through the live bridge vs you (and vs the Ace bot
  driving the other team, fully automatic, for many rounds).

## 6. Compute and schedule
- Throughput estimate: ~4-5k agent ticks/s per core including the opponent and observation building ->
  ~50k/s on this laptop (14 workers), ~400-600k/s on the 192-vCPU AWS box.
- Budget: P0 ~5M ticks, P1 ~50M, P2 ~200M, P3 0.5-1B+. Laptop: P0-P1 in hours; P2-P3 need the AWS box (days on the laptop).
- **AWS access is still blocked** (no key/SSH, no console): needs one of: the h100_claude private key + your IP on the
  SG, or CreateKeyPair/CreateSecurityGroup/CreateTags, or an SSM/S3 instance role. Until then everything runs locally.

## 7. Work before the first run (what I will build after approval)
1. `sim/game6.py`: palms hide tanks (they are drawn above tanks), palm-blocks-shell switch, randomised physics, event log
   (shots/kills per tank), side swap. Unit tests: rules, mirror consistency, reward accounting.
2. `sim/team_env.py`: observation builder (features above), delay queue, rewards, opponent sampler.
3. `train/ppo_team.py`: entity-attention actor + centralised critic, PPO, curriculum gates, self-play pool, eval loop, logs.
4. Quick checks: (a) the network can overfit P0 in < 30 min; (b) a scripted policy that uses the "would hit now" feature
   reaches the Ace's kill rate (proves the features are right).
5. Generalise the live bridge to run a policy (`--policy runs/.../latest.pt`), log presses and outcomes.

Estimated build time: ~1 day of my work before training starts; P0-P1 results the same day.

## 8. Open questions for you
1. In the real test, which side will the agent play (red/left or blue/right)? Default: train both sides.
2. OK with the reward table (especially draw = -0.2 and the small shot cost)?
3. Phone test of palms (do shells stop at palms? does a tank under a palm stay hidden?) - 5 minutes, removes a randomisation.
4. AWS access fix (see 6) before P2.

## 9. Real-game share of training (emulators) - added after approval discussion
Confirmed 2026-11-20: the emulator runs the 6P mode once **Options -> "6P Mode"** is switched on (it is off by default on
devices that do not report >5-finger multi-touch). The 6P sand map starts and plays on the emulator.

**How the real game enters training (from phase P2 on, once the agent is decent):**
- Emulator workers run the real game with the same pipeline as the phone bridge: frame -> vision state -> the SAME
  observation builder as the sim -> current policy -> touches. The opponent team is the Ace (or a frozen policy) driven
  through the same touch stream, so no human is needed. Rounds restart by tapping replay; network off (no ads).
- Their rollouts go into the same PPO batches, flagged "real". Real data is tiny in count (~30 ticks/s per emulator vs
  ~1M/s from the sim), so it gets a fixed share of each update's gradient (start 5%, up to 20% in the final phase) instead
  of being drowned out; PPO's clipping handles the slight policy lag of the emulator workers.
- The critic for real samples uses the observed (vision) state, since privileged state does not exist there.
- **Sim calibration loop**: the same presses are replayed in sim and emulator; differences (tank speed, spin, shells,
  palms, bricks) automatically refit the sim parameters / narrow the randomisation ranges.
- **Automatic real-game evaluation** at every phase gate: hundreds of agent-vs-Ace rounds on emulators.

**Needs:** (1) emulators on AWS need hardware virtualisation (KVM); normal EC2 types usually do not have it ->
add **`c7a.metal-48xl`** (bare-metal, same 192 vCPU) to the allow-list, or run the emulators on this laptop
(3 at most, RAM-bound) and stream their rollouts to the AWS learner. (2) Emulator screen set to the phone's 20:9
resolution so the vision/map coordinates match (the AVD is 764x360 now). (3) ~1-2 days of extra build (emulator
worker, vision state at emulator scale, batch mixing).
