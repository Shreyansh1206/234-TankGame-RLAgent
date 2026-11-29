# Overnight report: human data from YouTube

## Data collected
VIDEOS: selected 1524, downloaded 1480 (47.7 GB), failed 46; labelled 1480 (349.4 h of video)
resolutions: 688x480: 537, 686x480: 156, 640x360: 147, 640x480: 135, 854x480: 88, 480x360: 81
videos containing at least one tank-arena segment: 576 of 1480; tank-arena footage 9.79 h in 1106 segments (median segment 21 s)

BY ARENA / PLAYERS:
  ice_arena_4p           4P   369 segments    3.25 h
  sand_barriers          4P   329 segments    2.85 h
  ice_6p                 6P   125 segments    1.93 h
  sand_bricks_bushes     4P    94 segments    0.56 h
  sand_rocks_bushes      4P    70 segments    0.50 h
  sand_killing_6p        6P    65 segments    0.47 h
  sand_gray_maze         4P    54 segments    0.23 h

BUTTON VISIBILITY BY ARENA (segments all-visible / total, hours all-visible / total):
  ice_arena_4p                  90/369 segments    0.47 /  3.25 h
  sand_barriers                127/329 segments    0.67 /  2.85 h
  ice_6p                         1/125 segments    0.01 /  1.93 h
  sand_bricks_bushes            38/ 94 segments    0.17 /  0.56 h
  sand_rocks_bushes             48/ 70 segments    0.29 /  0.50 h
  sand_killing_6p                2/ 65 segments    0.01 /  0.47 h
  sand_gray_maze                36/ 54 segments    0.14 /  0.23 h

BUTTON VISIBILITY TAG (all expected buttons found and visible in >=95% of frames):
  calibrated segments 1106: ALL VISIBLE 342 (1.77 h), NOT all visible 764 (8.02 h)
    layout corner4 : 916 segments, visible 339 / not 577  (1.75 h visible, 5.64 h not)
    layout side6   : 190 segments, visible 3 / not 187  (0.02 h visible, 2.37 h not)
  not-visible breakdown (found/expected buttons): 0/4: 90, 0/6: 9, 1/4: 130, 1/6: 1, 2/4: 203, 3/4: 123, 3/6: 6, 4/4: 31, 4/6: 7, 5/6: 151, 6/6: 13
  among fully-visible segments: mean visible fraction 1.000; mean fraction of button-frames pressed 0.284


TOP CHANNELS by tank-arena hours: EAQ Gaming 6.7h, rgtime 0.2h, MR SEBITA 2.0 0.2h, ATRI FF 0.2h, وليد - Gaming 0.2h, Eduardo Vallejos 0.1h


## Readable-button footage (what the press extraction can use)
- (segment, button) pairs readable in >=95% of frames: 2924; player-hours: 22.70
- by arena (player-hours): ice_6p 8.84, ice_arena_4p 3.74, sand_barriers 4.52, sand_bricks_bushes 1.23, sand_gray_maze 0.73, sand_killing_6p 2.20, sand_rocks_bushes 1.44

## Human press statistics
- 2924 readable button tracks, **22.70 player-hours**, 52122 complete presses, 38.3 presses per player-minute
- hold time: median 0.20 s (10-90%: 0.07-1.17); under 0.1 s: 14%; over 0.5 s: 24%
- gap between presses: median 0.53 s (10-90%: 0.17-2.13); under 0.25 s: 24%
- presses/min by arena: ice_arena_4p 29, sand_barriers 34, sand_bricks_bushes 34, ice_6p 41, sand_rocks_bushes 38, sand_killing_6p 46, sand_gray_maze 63

## Aiming (model-free)
```
press-downs analysed: 9279; random frames: 9474
  barrel within  5 deg of an enemy: at presses 0.093   at random frames 0.079   (ratio 1.17x)
  barrel within 10 deg of an enemy: at presses 0.183   at random frames 0.152   (ratio 1.21x)
  barrel within 20 deg of an enemy: at presses 0.334   at random frames 0.287   (ratio 1.16x)
  barrel within 45 deg of an enemy: at presses 0.546   at random frames 0.483   (ratio 1.13x)
  median |aim error| at presses 38.5 deg (random 47.7); median distance to that enemy 338 game px
  presses with an enemy within 450 px: n=6668, within 10 deg: 0.171

```

## Learning curve: press timing only (history features, all readable tracks)
```

LEARNING CURVE (mean over seeds):
  0.10  train 1.21 h   gain +0.0298 (history-only +0.0299) nats   onset AUC 0.858 (history-only 0.858)   release AUC 0.733
  0.25  train 3.08 h   gain +0.0312 (history-only +0.0312) nats   onset AUC 0.860 (history-only 0.860)   release AUC 0.739
  0.50  train 6.17 h   gain +0.0319 (history-only +0.0316) nats   onset AUC 0.862 (history-only 0.860)   release AUC 0.743
  0.75  train 9.63 h   gain +0.0324 (history-only +0.0326) nats   onset AUC 0.863 (history-only 0.863)   release AUC 0.744
  1.00  train 13.62 h   gain +0.0329 (history-only +0.0329) nats   onset AUC 0.864 (history-only 0.864)   release AUC 0.747
plot skipped: No module named 'matplotlib'

```

## Learning curve: game state + presses (4-colour free-for-all segments only)
```

LEARNING CURVE (mean over seeds):
  0.10  train 0.23 h   gain +0.0104 (history-only +0.0276) nats   onset AUC 0.743 (history-only 0.801)   release AUC 0.673
  0.25  train 0.67 h   gain +0.0232 (history-only +0.0292) nats   onset AUC 0.789 (history-only 0.802)   release AUC 0.739
  0.50  train 1.31 h   gain +0.0277 (history-only +0.0308) nats   onset AUC 0.798 (history-only 0.804)   release AUC 0.759
  0.75  train 1.96 h   gain +0.0288 (history-only +0.0309) nats   onset AUC 0.804 (history-only 0.805)   release AUC 0.764
  1.00  train 2.63 h   gain +0.0305 (history-only +0.0317) nats   onset AUC 0.811 (history-only 0.806)   release AUC 0.767
plot skipped: No module named 'matplotlib'

```

## Tracking quality fix
- the first tracker took the largest blob per colour: 10.1% of tracked frame pairs had impossible jumps (>450 px/s; yellow 16%). It now follows the track (nearest candidate inside a speed gate): 0.2% jumps. All state-based numbers above were recomputed after the fix.

## Verdict on "is it enough data?"
- press timing model: yes (saturates by ~1 h; 13.6 h gives +0.033 nats)
- state-conditioned human model: not yet. At 2.6 h of free-for-all training data the state model's onset AUC (0.811) has just edged past history-only (0.806) and its gain is still rising (+0.010 -> +0.031 nats) while history-only is flat, so state signal is only starting to appear; we only have ~4.2 h of usable free-for-all data and almost none for the 6-player maps.
