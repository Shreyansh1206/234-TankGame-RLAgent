"""All game constants for the Tanks minigame, measured on the real game.

Two modes share the tank/shell physics:
  * "p1": 1-player mission vs 3 bots (level 5 map: bricks, sliding barriers, 5-shell ammo)  -> Params()
  * "mp": local multiplayer, 1 human per tank, arena 1 (rocks & bushes)                    -> mp_params()

Units: pixels in 1600x720 video space, seconds, degrees (screen coords, y down,
+angle = clockwise). See docs/mechanics.md for how each value was measured.
Fields marked "# ~" are approximate / assumed and are the first candidates for tuning.
"""
from dataclasses import dataclass, field

TICK = 1.0 / 30.0  # the game renders/updates at ~30 fps


@dataclass
class Params:
    mode: str = "p1"             # "p1" (1-player mission) or "mp" (multiplayer arena 1)
    # --- arena ---
    x_min: float = 72.0          # left edge (camera-cutout bar ends here)
    x_max: float = 1600.0
    y_min: float = 0.0
    y_max: float = 720.0

    # --- tank ---
    tank_len: float = 40.0       # body length along heading (collision box)
    tank_wid: float = 46.0       # body width
    barrel: float = 7.0          # barrel protrusion beyond body (visual only)
    rot_speed: float = 210.0     # deg/s while released
    v_max: float = 145.0         # px/s top speed while held
    accel: float = 300.0         # ~ px/s^2 (tuned vs real drive test)
    decel_instant: bool = True   # release -> stops within one tick
    initial_rot_dir: int = +1    # clockwise at round start

    # --- shells / ammo ---
    shell_speed: float = 630.0
    shell_radius: float = 5.0
    shell_spawn: float = 28.0    # spawn distance ahead of tank centre (barrel tip)
    ammo_max: int | None = 5     # None = unlimited (multiplayer)
    fire_lock_s: float = 0.0     # firing disabled for this long after round start (turning still works)
    # overheat (multiplayer): +1 heat per shot, heat cools continuously; at heat_max the gun locks
    # for overheat_s (tank flashes red with a steam puff, still turns/drives), heat keeps cooling meanwhile.
    overheat: bool = False
    heat_decay: float = 2.8      # ~ heat/s  (sustainable fire rate ~2.8 shots/s)
    heat_max: float = 8.0        # ~ shots of heat that trigger the lock
    overheat_s: float = 1.85     # ~ lock duration
    reload_s: float = 1.51       # +1 shell every reload_s while below max (timer not reset by shots)
    brick_impulse: float = 40.0  # ~ impulse (mass*px/s) given to a brick hit by a shell

    # --- bricks (dynamic rigid bodies) ---
    brick_mass: float = 1.0      # ~
    brick_damping: float = 8.0   # ~ 1/s, ground friction (linear & angular)
    tank_mass: float = 20.0      # ~
    drive_force: float = 2e4   # ~ max force of the drive joint
    turn_torque: float = 1e8   # ~ max torque of the turning joint
    tank_friction: float = 0.05  # ~ tank-vs-anything friction (tuned: real tanks slide along walls)

    # --- moving barriers (kinematic), triangle waves ---
    vbar_x: float = 835.4
    vbar_size: tuple = (70.0, 140.0)
    vbar_range: tuple = (120.0, 264.0)   # top barrier centre y; bottom = 720 - top
    vbar_speed: float = 59.6
    hbar_y: float = 359.8
    hbar_size: tuple = (163.0, 62.0)
    hbar_range: tuple = (415.0, 702.0)   # left barrier centre x; right = 1671 - left
    hbar_speed: float = 71.1
    hbar_mirror: float = 1671.0
    vbar_mirror: float = 720.0

    # --- bushes (static until shot) ---
    bush_radius: float = 22.0
    bushes_block_tanks: bool = True      # ~ unverified
    wrecks_block: bool = True            # ~ unverified

    # --- spawns: (x, y, heading or None=random) ---
    spawns: dict = field(default_factory=lambda: {
        "red": (340.3, 597.1, 90.0),
        "yellow": (338.2, 124.9, 90.0),
        "blue": (1331.5, 124.2, 90.0),
        "green": (1332.5, 597.5, None),
    })

    # --- multiplayer arena 1 (rocks & bushes); only used when mode == "mp" ---
    map_file: str = "mp_rocks.json"
    players: tuple = ("red", "yellow", "blue", "green")   # tanks present (2-4 in multiplayer)
    shuffle_spawns: bool = True  # colours are assigned to the 4 fixed spawn points at random
    mp_bushes_destructible: bool = True   # measured: a big bush is destroyed by one shell (stops it)
    mp_bush_blocks_shells: bool = True    # (only used if not destructible)
    mp_bush_blocks_tanks: bool = False    # ? unmeasured
    sprout_blocks_tanks: bool = False     # ? sprouts are destroyed by one shell (measured)
    # spiked walls (left + mirrored right). Positions are the x of the left wall's KILL LINE
    # (= grey core inner edge + ~10 px, the base of the spikes). A tank dies when its box
    # (body + barrel) crosses it. Fitted on an idle round: green died / blue+yellow survived at the end.
    walls: bool = False
    wall_t0: float = 62.8        # ~ kill line enters the field (x = x_min), seconds after round start
    wall_speed: float = 17.76    # px/s inward
    wall_stop: float = 380.0     # left kill-line x where the walls stop (core inner edge 370)
    wall_mirror: float = 1672.0  # right kill-line x = wall_mirror - left
    end_after_walls: float = 0.0 # round ends (all survivors win) when the walls stop (~80.1 s)

    # --- episode ---
    max_time: float = 180.0      # no time limit observed in 1P (>150 s); cap for training


def mp_params(**kw) -> "Params":
    """Multiplayer arena 1: unlimited ammo, intro firing lock, spiked walls, ~80 s rounds."""
    base = dict(mode="mp", ammo_max=None, fire_lock_s=1.1, overheat=True, walls=True, max_time=90.0, initial_rot_dir=+1)
    base.update(kw)
    return Params(**base)


# 24 bricks: (x, y, w, h) axis-aligned at round start (6 per L-wall, mirrored)
def default_bricks():
    vb = (25.0, 31.7)    # vertical-column bricks
    hb = (37.5, 20.5)    # horizontal-row bricks
    out = []
    for xc in (395.5, 1274.5):
        for ys in ((79.8, 111.5, 143.2), (575.8, 607.5, 639.2)):
            for y in ys:
                out.append((xc, y, *vb))
    for xs in ((299.5, 338.75, 376.25), (1293.75, 1331.25, 1370.5)):
        for y in (175.5, 543.5):
            for x in xs:
                out.append((x, y, *hb))
    return out


# bush centres measured from a clean frame
DEFAULT_BUSHES = [(701, 48), (1064, 111), (263, 255), (1245, 272), (1427, 448), (492, 463), (1027, 607), (625, 655)]
