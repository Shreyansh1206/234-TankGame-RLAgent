# 6P killing mode (3 v 3), sand map with house icon - measured on the phone 2026-11-20
Method: `phone/rules6_exp.py` (scrcpy timed touches + frame log), `phone/rules6_ammo.py` (ammo-bar reader). Raw frames in captures/rules6/e2, e3.
- **Ammo**: 5-shell bar per tank, **each press (tap) costs exactly 1 shell**, refill **1 shell / 1.5 s** (intervals 1.53, 1.54, 1.49 s). At 0 shells a press does not fire. Holding a button does NOT auto-fire (3 s hold = 1 shell).
- **No overheat** seen (limit is only the bar). 5 taps in 0.6 s emptied the bar.
- **No start lock**: a press 0.6 s after the round starts already fires/moves. A "START!" banner shows ~2 s.
- **Round**: timer 1:30 (counts down); ends at 0:00 (equal score = DRAW, higher kills wins) OR as soon as one team has no tanks left (timer freezes, WINNER banner). Round-end screen: menu / play-again buttons, +75 coins.
- **Score**: 1 point per kill. No respawn observed (a whole team was eliminated, round ended instantly at 3-0 with 0:28 left).
- **Map objects**: brick walls are destructible (debris after shells); crates exist; bushes (palms) drawn above tanks; centre house tile. Start: red tanks left column, blue right, 3 per side, one button per tank on that side (button i controls the tank at the same screen row).
- **Phone gotchas**: layout shifts with the notch (button x ~190 in 1600x720 video px, y 100/360/616; blue x 1480); always screenshot-verify the screen before blind tap scripts; clock alarms pop up over the game; Options has a **6P Mode toggle** (likely why the emulator lacks the 6P option - untested).
- Still unmeasured: tank speed / turn rate (derive from frames), shell speed + ricochet, crate behaviour, tie-break rules, other 6P killing maps (ice).
