"""Human-style 'sniper' team (exact engine, room coords): modelled on recorded human play (Nov 22, map 2/4 human vs agent:
human drives only ~20% of the time, fires ~2-3x fewer shells per kill than the agent).

Each tank mostly stays released (spinning in place) and presses only when
  * the aim assist says the shot is certain (sim/aimassist.certain_hits), or
  * an enemy lies within `cone` degrees of the barrel, within range, line of sight clear, and ammo > reserve, or
  * it decides to reposition (rarely): a short drive burst toward cover / a better spot, or toward the enemy flag
    in flag mode when the path is safe (one 'runner' at a time).
level in [0, 1]: cone width / reaction / reserve (diversity for training).
"""
import math

from sim import game6x as gx


class Sniper:
    def __init__(self, g, side, rng, level=1.0, lat=2):
        self.g, self.side, self.rng, self.level, self.lat = g, side, rng, float(level), lat
        self.is_policy = False; self.burst = {}; self.tap = {}

    def _clear(self, x0, y0, x1, y1):
        from sim.aimassist import _blocked
        n = int(math.hypot(x1 - x0, y1 - y0) / 12) + 1
        return not any(_blocked(x0 + (x1 - x0) * t / n, y0 + (y1 - y0) * t / n, self.g) for t in range(1, n))

    def act(self):
        from sim.aimassist import certain_hits
        g = self.g; s = self.side; out = []
        sure = certain_hits(g, s, lat=self.lat)
        enemies = [k for k in g.tanks if k.team != s and k.alive and k.state != 1]
        cone = 6.0 + 10.0 * (1.0 - self.level); reserve = 1 if self.level > 0.5 else 0
        runner = None
        if gx.FLAG and g.flag_owner.get(1 - s) is None:          # flag mode: the tank closest to the enemy flag may run
            fx, fy = gx.FLAG_R[1 - s]
            alive = [k for k in g.tanks[3 * s:3 * s + 3] if k.alive]
            if alive: runner = min(alive, key=lambda k: math.hypot(k.rx - fx, k.ry - fy)).slot
        for j in range(3):
            k = g.tanks[3 * s + j]
            if not k.alive: out.append(False); continue
            b = self.burst.get(k.slot, 0)
            if b > 0: self.burst[k.slot] = b - 1; out.append(True); continue           # finishing a drive burst
            if self.tap.get(k.slot, 0) > 0: self.tap[k.slot] -= 1; out.append(False); continue
            if k.pressed: out.append(False); continue                                # release after a press
            if sure[j]: out.append(True); self.tap[k.slot] = 1; continue
            have = k.rho + 90.0; shoot = False
            if k.ammo > reserve:
                for e in enemies:
                    dx, dy = e.rx - k.rx, e.ry - k.ry; dist = math.hypot(dx, dy)
                    if dist > 520: continue
                    err = (math.degrees(math.atan2(dy, dx)) - have + 180.0) % 360.0 - 180.0
                    if abs(err) < cone * (1.0 + 60.0 / max(dist, 60.0)) and self._clear(k.rx, k.ry, e.rx, e.ry):
                        shoot = self.rng.random() < 0.35 + 0.5 * self.level; break
            if shoot: out.append(True); self.tap[k.slot] = 1; continue
            # reposition: rare short bursts; the flag runner drives when its barrel points along its path
            go = False
            if runner == k.slot:
                from sim.flagbot import get_nav
                nav = get_nav(None); f = nav.field(*gx.FLAG_R[1 - s]); ux, uy = nav.direction(f, k.rx, k.ry)
                err = (math.degrees(math.atan2(uy, ux)) - have + 180.0) % 360.0 - 180.0
                if abs(err) < 12 and self.rng.random() < 0.25: go = True; self.burst[k.slot] = int(self.rng.integers(10, 30)) if hasattr(self.rng, 'integers') else self.rng.randint(10, 30)
            elif self.rng.random() < 0.006:
                go = True; n = int(self.rng.integers(6, 18)) if hasattr(self.rng, 'integers') else self.rng.randint(6, 18); self.burst[k.slot] = n
            out.append(go)
        # human-style evasion: a short drive (or stop) when an enemy shell is about to hit, at human reaction rates
        from sim.flagbot import dodge
        for j in range(3):
            k = g.tanks[3 * s + j]
            if k.alive and self.rng.random() < 0.55 + 0.4 * self.level:
                a = dodge(g, k, out[j], self.lat + 2)
                if a != out[j]:
                    out[j] = a
                    if a: self.burst[k.slot] = 4 + int(4 * self.rng.random())
        return out
