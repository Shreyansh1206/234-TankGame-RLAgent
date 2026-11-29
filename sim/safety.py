"""Safety veto (defensive mirror of sim/aimassist): flip a tank's press/release decision when the chosen action leads into
an enemy shell (tank or turret, exact damped kinematics, walls stop shells) and the opposite action avoids it.

    acts = veto(g, side, acts, lat)     # g: Game6X (room coords), acts: [bool] x3 for our tanks, lat: steps until it lands
"""
from sim.flagbot import dodge


def veto(g, side, acts, lat=1):
    out = list(acts); n = 0
    for j in range(3):
        k = g.tanks[3 * side + j]
        if not k.alive: continue
        a = dodge(g, k, bool(acts[j]), lat)
        if a != bool(acts[j]): out[j] = a; n += 1
    return out, n
