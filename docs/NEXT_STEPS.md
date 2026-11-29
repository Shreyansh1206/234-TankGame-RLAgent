# Where we stand and what to do next (written 2026-11-20 night)

## What the human footage told us
1. **Press timing is easy to model, game-state dependence is not learnable from this footage.** ~1 h of data saturates a timing-only model; game state adds nothing at 2.7 h of free-for-all data (also not on incoming-shell / enemy-lined-up subsets).
2. **The players in the footage are mostly button-mashers.** Barrel within 10 deg of an enemy at only ~17% of presses (14.5% by chance). Median human ~ bot skill level 0.3; the best tracks reach ~57% aimed. A real tester who aims will be sharper than most of them.
3. **My earlier bots were precision aimbots** (79% aimed). They are now calibrated (`sim/bots.py`, skill ladder in `MORNING_REPORT.md`). The old policy (`runs/mp_b1`) beats the calibrated bots easily (2p 96%, 4p sole 71%) - it is a spammer beating spammers, which says little about humans who aim.
4. **The current simulator and environment are for a different task.** `MPTanksEnv` is a 4-player free-for-all with one controlled tank and an overheat gun. The final test is 6-player 3 v 3: our agent drives 3 tanks, ONE human drives the other 3, 5-shell ammo bars (refill 1 shell / 1.5 s), different maps. The sim has no 6-player map and no team logic.

## Proposed plan
| # | step | needs | rough effort |
|---|---|---|---|
| 1 | **DONE (core rules): see docs/RULES_6P.md** (shell cost, refill, no start lock, scoring, round end). Remaining: speeds, ricochet, other maps |
| 2 | **STARTED: `sim/game6.py`** (3v3 sand map, rules from docs/RULES_6P.md, ~26k ticks/s per core). Next: gym env with one policy driving 3 tanks, render check vs captured frames, human-like opponent driving 3 tanks |
| 3 | **Opponent = one human driving 3 tanks**: a scripted "human" with a limited attention budget (it cannot press 3 buttons at 43/min each), skill ladder from the footage, plus a strong "Ace" for the top of the ladder | calibrated bots (done) | 1 day |
| 4 | **Agent improvements agreed earlier** (see `agent-learning-problems` memory): aim/lead/would-hit observation features, per-entity encoder + GRU, privileged critic, reward with elimination + per-shot cost, gamma 0.999, reaction delay 3-6 ticks | steps 2-3 | 1-2 days |
| 5 | **Train at scale** (GPU on AWS: standard quota is now 192 vCPU; the G/VT 192 request is still open; P-instance quota 96 approved) and evaluate on the real game (emulator cannot show the 6-player option; phone only) | policy allow-list for c7a.48xlarge / g6e.48xlarge | days |
| 6 | **Real-device bridge for 3 tanks**: 3 touch pointers per side, vision for 6 tanks with identity, latency compensation (4-5 ticks measured) | step 2 | 1-2 days |

## Decisions needed from you
1. Which 6-player killing map first: the sand map with the house icon (most footage-visible, `sand_killing_6p`) or an ice map?
2. How strong is the human tester likely to be? (casual / decent / strong) - this sets which end of the skill ladder we weight in training.
3. OK to proceed with step 1 as soon as the phone is connected, and to spend AWS compute in step 5?

## What is still open in the data work
- More footage: the EAQ Gaming channel is ~80-90% harvested; other uploaders crop the buttons. The 6-player killing map has only ~0.4 h of footage in total.
- Per-shot ammo cost and other 6-player rules were not measurable from the footage (bar reader floor) - phone needed.
- Arena 1 (rocks and bushes, 4-player): 0.39 h of footage, ~0.19 h with all buttons visible.
