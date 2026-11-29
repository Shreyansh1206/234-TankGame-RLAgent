# Tanks — measured mechanics (2-3-4 Player Games)

**Final target (2026-11-19): local multiplayer vs humans, arena 1 (rocks & bushes)** — see the multiplayer section.
The 1-player mission (level 5 map vs 3 bots) was modelled first; core tank/shell mechanics are shared.

Coordinates: 1600x720 video space (phone 2400x1080; ×1.5). Left 72 px = camera-cutout black bar,
so the playfield is x∈[72,1600], y∈[0,720]. Angles in degrees, screen coords (y down):
0 = facing right, +angle = clockwise on screen. The game updates/renders at ~30 fps (1 tick ≈ 33.3 ms).

Legend: ✅ measured · 🟡 approximate / tuned / assumed · ❓ unknown.
All numbers live in `sim/params.py`.

## Controls (one button per tank)
- ✅ Released: rotate in place at **~210 °/s** (≈7°/tick). Red starts each round facing 90° (down), rotating clockwise.
- ✅ Every press **reverses** the rotation direction (confirmed for taps 0.6 s apart and for long holds).
- ✅ Held: no rotation, drive forward. Top speed **~145 px/s**; ramps up over ~0.5 s
  (🟡 modelled as linear 300 px/s², tuned against a real drive); **stops within one tick** on release.
- ✅ Every press fires one shell if ammo > 0.
- ✅ Latency phone-side: press-send → game reacts ≈ 60–80 ms; captured frame reaches the host ≈ 40–70 ms after render.

## Shells, ammo, damage
- ✅ Speed **~630 px/s**, straight line, no bounce, no observed max range. Spawn at barrel tip (~28 px ahead).
- ✅ Explode on: arena edge, rocks, bricks, barriers, tanks, bushes.
- ✅ **One hit kills.** The dead tank leaves a dark wreck (🟡 assumed to be an obstacle).
- ✅ **Ammo 5 max; +1 every 1.51 s** while below max. The timer starts when ammo first drops below full and
  is not reset by further shots (verified on 6+ reload cycles, bots and red).
- ✅ 1P mode has **no intro firing lock** (bots fire at ~0.4 s; red's first press at 3.5 s fired).

## Physics / bodies
- ✅ Tank collision body ≈ **40 (along heading) × 46 px**; the barrel (~7 px) does not collide.
- ✅ Arena edges are the screen edges; tanks slide along an edge with the tangential part of their velocity
  (🟡 friction tuned to 0.05).
- 🟡 Turning against a wall is resisted more in the real game than in the sim (sim pushes the tank off the wall).
- ✅ The corner button / HUD panels are **not** obstacles — tanks can drive underneath (and become invisible to vision).
- ✅ **Bricks**: 24 dynamic bodies (4 L-walls × 6; horizontal 37.5×20.5, vertical 25×31.7), pushed by tanks and
  knocked by shells, never destroyed. (🟡 mass/damping/shell impulse guessed.)
- ✅ **Bushes**: 8, destroyed by one shell (leave a scorch mark). 🟡 Assumed to block tanks while alive.
- ✅ **Moving barriers** (kinematic, yellow/black with metal frame; outer size vertical 70×140, horizontal 163×62),
  triangle waves:
  - Vertical pair at x=835.4: top centre y ∈ [120, 264] at 59.6 px/s (period 4.83 s); bottom = 720 − top.
  - Horizontal pair at y=359.8: left centre x ∈ [415, 702] at 71.1 px/s (period 8.06 s); right = 1671 − left.
  - At round start: vertical at inner extreme (top=264) moving out; horizontal at outer extreme (left=415) moving in.

## Round
- ✅ Spawns (symmetric about (836, 361)): red (340, 597), yellow (338, 125), blue (1332, 124), green (1332, 597).
  Red/yellow/blue start at ~90°; green's initial heading varied between rounds (🟡 random in sim).
- ✅ No time limit or closing walls in 1P (a round ran > 150 s).
- ✅ If red dies, the round continues until one bot is left. If red is last → "WINNER".
- ✅ Round-over screen: menu (690,360), replay (980,360) in 1600x720 coords. Replay restarts the same level.

## Bots
- ✅ Bots obey the **same one-button rules** (verified visually: press → shot + drive).
- ✅ Bots **do not aim**: heading-vs-enemy-bearing at shot time is indistinguishable from random (217 shots).
- ✅ Timing (196 inter-shot intervals): press every ~2.1 s on average (median 1.8 s);
  hold after a press median 0.72 s (p10 0.14, p90 2.55); rotate before next press median 0.86 s (p10 0.47, p90 2.15).
  The sim samples these empirical durations (`sim/bot_samples.json`).
- ✅ Shot rate ≈ 0.45–0.52 /s per bot (sim: ≈ 0.4–0.5 /s).

## Multiplayer arena 1 (rocks & bushes) — TARGET for play vs humans (decided 2026-11-19)
Local multiplayer: one human per tank on the same phone, 2–4 tanks. Same tank/shell physics as above.
Time below is measured from round start = when the last tank has dropped in (~2.3 s after tapping replay).
Map geometry (12 rocks as polygons, 17 big bushes, 4 sprouts, 4 spawn points) is in `sim/maps/mp_rocks.json`,
segmented from `captures/mp_clean.png`.
- ✅ Four fixed spawn points: (340,158), (1255,96), (413,608), (1292,639); colours shuffled between rounds
  (🟡 assumed uniformly random; which points are used with 2–3 players ❓).
- ✅ Tanks drop in one by one 0.3 s apart (~1.2–2.2 s after replay); they spin during the intro, so the start heading
  is effectively random (🟡). Rotation direction at start 🟡 clockwise.
- ✅ **No ammo count, but an overheat**: no short-term rate limit (10 taps/s → 10 shells/s), but sustained spam
  locks the gun. Fitted model (🟡): +1 heat per shot, heat cools 2.8/s continuously, at 8 heat the gun locks for
  ~1.85 s (tank flashes solid red with a white steam puff; it still turns and drives), heat keeps cooling meanwhile.
  Measured: 10 taps/s → ~11 shots then lock; 5 taps/s → 16–17 shots then lock, then 11 between locks (locks every 4.0 s);
  3.3 taps/s → no lock within 14 s (model: ~15 s). Data: captures/m4_heat, m5_heat (phone/tap_fire.py, overheat.py).
- 🟡 At 10 taps/s (60 ms hold / 40 ms gap) some taps don't fire even when not overheated — the game samples input
  at ~30 fps and can miss a short release. Human-rate tapping is unaffected.
- ✅ **Intro firing lock**: presses turn the tank but don't fire until the "START!" banner, ~3.3 s after tapping
  replay/arena ≈ 1.1 s after the last tank has landed (sim: 1.1 s).
- ✅ **Rocks**: static, stop shells (no bounce), block tanks. 🟡 collision shape = drawn outline.
- ✅ **Sprouts** (small 3-leaf plants): destroyed by one shell. ❓ whether they block tanks (sim: no).
- ✅ **Big bushes** stop a shell and are destroyed by it (leave a scorch mark; later shells pass) — seen on the phone
  2026-11-19 (an earlier note saying they were indestructible was wrong). ❓ whether they block tanks (sim: no).
- ✅ **Spiked walls**: warning triangles at ~57 s, then a 59 px grey bar with spikes on its inner face enters from
  each side at **17.76 px/s** (~62.8 s), sliding over rocks. They stop with the core inner edge at x=370 (left) /
  1302 (right) at **~80.1 s**. A tank dies when its box (body + barrel) crosses the spike base (core + ~10 px);
  fitted on an idle round where the tanks at (340,158) and (1292,639) died and (413,608), (1255,96) survived.
- ✅ **Round end**: when ≤1 tank is alive, or when the walls stop (~80.1 s): every survivor gets "WINNER".
- ❓ Wrecks blocking, shell–shell collisions, self-hits, bushes hiding tanks.

## Phone/automation notes
- Network for the game is blocked (`adb shell cmd connectivity set-package-networking-enabled false com.ction.playergames`)
  to suppress ads. Undo with `true`. Resets on reboot.
- `adb shell input tap` is too short for the game; hold ≥ ~50 ms (our scrcpy client does this).
