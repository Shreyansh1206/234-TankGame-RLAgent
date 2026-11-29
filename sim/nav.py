"""Navigation on the exact maps (sim/game6x.py, ROOM coordinates), precomputed for O(1) lookups:
occupancy grid of static obstacles inflated by the tank radius (palms are passable at a cost: they can be shot away),
Dijkstra geodesic distance fields to target points with a gradient flow-direction field, nearest-free-cell table and
wall-ray distances in 16 fixed directions.

    nav = Nav()                         # current map (MAP6)
    f = nav.field(x, y)                 # cached Field to (x, y)
    d = nav.dist(f, x, y)               # geodesic distance (px) from (x, y) to the field's target
    ux, uy = nav.direction(f, x, y)     # unit vector along the shortest path
    r = nav.ray(x, y, ux, uy)           # free distance along a direction (nearest of 16 precomputed directions)
"""
from collections import deque
import heapq, math

import numpy as np

from sim import game6x as gx

CELL = 8.0
NDIR = 16


class Field:
    __slots__ = ("D", "ux", "uy")


class Nav:
    PALM_COST = 12.0                                         # extra cost (in cells) to pass a destroyable palm (shoot it first)

    def __init__(self, inflate=None, palms=None):
        x0, y0, x1, y1 = gx.ROOM_BOUNDS
        self.x0, self.y0 = x0 - 32, y0 - 32
        self.W = int((x1 - x0 + 64) / CELL) + 1; self.H = int((y1 - y0 + 64) / CELL) + 1
        r = gx.TANK_R - 2 if inflate is None else inflate
        xs = self.x0 + (np.arange(self.W) + 0.5) * CELL; ys = self.y0 + (np.arange(self.H) + 0.5) * CELL
        X, Y = np.meshgrid(xs, ys)                          # (H, W)
        occ = (X < x0 + r) | (X > x1 - r) | (Y < y0 + r) | (Y > y1 - r)
        for (a, b, c, d) in gx.WALLS_R: occ |= (X > a - r) & (X < c + r) & (Y > b - r) & (Y < d + r)
        for (qx, qy) in gx.OVALS_R: occ |= (X - qx) ** 2 + (Y - qy) ** 2 < (gx.OVAL_R + r) ** 2
        for (qx, qy, _t) in gx.TURRETS_R: occ |= (X - qx) ** 2 + (Y - qy) ** 2 < (gx.TURRET_R + r) ** 2
        soft = np.zeros_like(occ)
        for (qx, qy) in (gx.PALMS_R if palms is None else palms): soft |= (X - qx) ** 2 + (Y - qy) ** 2 < (gx.PALM_R + r) ** 2
        for (bx, by) in gx.BRICKS_R:                         # metal crates (map 3): pushable but heavy -> costly, block rays
            soft |= (np.abs(X - bx) < gx.BRICK_W / 2 + r) & (np.abs(Y - by) < gx.BRICK_H / 2 + r)
        self.occ = occ; self.soft = soft & ~occ; self.cache = {}; self.static = {}; self.xs, self.ys = xs, ys
        self._nearest_table()
        self._ray_tables()

    # ---------------------------------------------------------------- precomputation
    def _nearest_table(self):
        """For every cell the nearest free cell (multi-source BFS from free cells)."""
        H, W = self.H, self.W; NI = np.full((H, W), -1, np.int32); NJ = np.full((H, W), -1, np.int32)
        dq = deque()
        for i, j in zip(*np.nonzero(~self.occ)): NI[i, j] = i; NJ[i, j] = j; dq.append((i, j))
        while dq:
            i, j = dq.popleft()
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                a, b = i + di, j + dj
                if 0 <= a < H and 0 <= b < W and NI[a, b] < 0: NI[a, b] = NI[i, j]; NJ[a, b] = NJ[i, j]; dq.append((a, b))
        self.NI, self.NJ = NI, NJ

    def _ray_tables(self, maxd=240.0):
        """R[k, i, j] = free distance (px) from cell (i, j) along direction k*360/NDIR (static obstacles incl. palms)."""
        blocked = self.occ | self.soft; H, W = self.H, self.W; R = np.full((NDIR, H, W), maxd, np.float32)
        steps = int(maxd / 4.0)
        for k in range(NDIR):
            ang = 2 * math.pi * k / NDIR; dx, dy = math.cos(ang), math.sin(ang)
            done = blocked.copy(); Rk = np.where(blocked, 0.0, maxd).astype(np.float32)
            ii, jj = np.mgrid[0:H, 0:W]
            for s in range(1, steps + 1):
                di = np.rint((dy * s * 4.0) / CELL).astype(int); dj = np.rint((dx * s * 4.0) / CELL).astype(int)
                a = np.clip(ii + di, 0, H - 1); b = np.clip(jj + dj, 0, W - 1)
                hit = blocked[a, b] & ~done
                Rk[hit] = s * 4.0; done |= hit
                if done.all(): break
            R[k] = Rk
        self.R = R

    # ---------------------------------------------------------------- lookups
    def cell(self, x, y):
        i = int((y - self.y0) / CELL); j = int((x - self.x0) / CELL)
        return min(max(i, 0), self.H - 1), min(max(j, 0), self.W - 1)

    def free_cell(self, x, y):
        i, j = self.cell(x, y); return int(self.NI[i, j]), int(self.NJ[i, j])

    # ---------------------------------------------------------------- turret danger (map 4)
    HOT_COST = 40.0                                          # extra cost (cells) to cross a turret lane a volley is about to sweep
    HOT_AHEAD = 12                                           # steps: a lane cell is hot if a shell reaches it within this horizon

    @staticmethod
    def turret_bucket(n):
        """Volley phase bucket (4-step buckets of the 60-step cycle) or None when no volley comes within a cycle."""
        if not gx.TURRETS_R: return None
        if n < gx.TURRET_FIRST:
            d = gx.TURRET_FIRST - n
            if d >= gx.TURRET_PERIOD: return None
            p = gx.TURRET_PERIOD - d
        else: p = (n - gx.TURRET_FIRST) % gx.TURRET_PERIOD
        return p // 4

    def _hot(self, side, bucket):
        """Extra-cost array: enemy-turret lane cells that a shell reaches within HOT_AHEAD steps (phase = bucket*4+2)."""
        H, W = self.H, self.W; extra = np.zeros((H, W), np.float32); p = bucket * 4 + 2
        X, Y = np.meshgrid(self.xs, self.ys); lane_w = gx.TANK_R + gx.RAPID_R + 2
        f = 1.0 / (1.0 + gx.DT * gx.SHELL_DAMP)
        for tx, ty, team in gx.TURRETS_R:
            if team == side: continue                        # own turret's shells don't hurt us
            # steps for a shell to travel from the muzzle (ty +- 38) to |dy| (damped): solve sum v f^k ~ dist
            dist = np.maximum(np.abs(Y - ty) - 38.0, 0.0); t_arr = np.zeros_like(dist); v = gx.RAPID_V; trav = 0.0
            arr = np.full_like(dist, 1e9); step = 0
            while trav < 800 and step < 120:
                step += 1; v *= f; trav += v; arr = np.where((arr > 1e8) & (dist <= trav), step, arr)
            wait = (arr - p) % gx.TURRET_PERIOD                 # steps until the next shell reaches that row
            extra += np.where((np.abs(X - tx) < lane_w) & (wait <= self.HOT_AHEAD), self.HOT_COST, 0.0).astype(np.float32)
        return extra

    def field_turret(self, x, y, side, bucket):
        """Danger-aware field to (x, y) for `side` at volley phase `bucket` (falls back to the static field)."""
        if bucket is None: return self.field(x, y)
        key = (int(x // CELL), int(y // CELL), side, bucket)
        fo = self.static.get(key) or self.cache.get(key)
        if fo is not None: return fo
        if not hasattr(self, "_hotc"): self._hotc = {}
        hk = (side, bucket)
        if hk not in self._hotc: self._hotc[hk] = self._hot(side, bucket)
        fo = self._field(x, y, self._hotc[hk]); self.cache[key] = fo; return fo

    def field(self, x, y):
        key = (int(x // CELL), int(y // CELL))
        fo = self.static.get(key) or self.cache.get(key)
        if fo is not None: return fo
        fo = self._field(x, y, None)
        if len(self.cache) > 300: self.cache.clear()             # ~125 KB per field: keep memory per worker small
        self.cache[key] = fo; return fo

    def _field(self, x, y, extra):
        si, sj = self.free_cell(x, y)
        D = np.full((self.H, self.W), np.inf, np.float32); D[si, sj] = 0.0
        occ, soft = self.occ, self.soft; pq = [(0.0, si, sj)]
        nb = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while pq:                                            # Dijkstra; palms are passable at a cost (they can be shot away)
            dcur, i, j = heapq.heappop(pq)
            if dcur > D[i, j]: continue
            for di, dj, c in nb:
                a, b = i + di, j + dj
                if 0 <= a < self.H and 0 <= b < self.W and not occ[a, b]:
                    if di and dj and (occ[i + di, j] or occ[i, j + dj]): continue      # no corner cutting
                    nd = dcur + c + (self.PALM_COST / 4 if soft[a, b] else 0.0) + (extra[a, b] if extra is not None else 0.0)
                    if nd < D[a, b]: D[a, b] = nd; heapq.heappush(pq, (nd, a, b))
        # flow: follow the best 8-neighbour (no corner cutting) 3 cells ahead, vectorised; direction to that cell
        H, W = self.H, self.W; ii, jj = np.mgrid[0:H, 0:W]; Dp = np.pad(D, 1, constant_values=np.inf); Op = np.pad(occ, 1, constant_values=True)
        bestv = D.copy(); bi = ii.copy(); bj = jj.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if not di and not dj: continue
                v = Dp[1 + di:1 + di + H, 1 + dj:1 + dj + W].copy()
                if di and dj: v[Op[1 + di:1 + di + H, 1:1 + W] | Op[1:1 + H, 1 + dj:1 + dj + W]] = np.inf
                better = v < bestv; bestv = np.where(better, v, bestv); bi = np.where(better, ii + di, bi); bj = np.where(better, jj + dj, bj)
        ci, cj = ii, jj
        for _ in range(3): ci, cj = bi[ci, cj], bj[ci, cj]
        dx = (cj - jj).astype(np.float32); dy = (ci - ii).astype(np.float32); n = np.hypot(dx, dy); n[n < 1e-9] = 1.0
        fo = Field(); fo.D = D * CELL; fo.ux = dx / n; fo.uy = dy / n
        return fo

    def prewarm(self, step=48, extra=()):
        """Compute and pin the fields for every coarse grid point (the bot's moving targets are rounded to it) and the
        given extra points; call before forking workers so they share the tables copy-on-write."""
        x0, y0, x1, y1 = gx.ROOM_BOUNDS; pts = list(extra)
        for gx_ in range(int(x0 // step) * step, int(x1) + step, step):
            for gy_ in range(int(y0 // step) * step, int(y1) + step, step): pts.append((gx_, gy_))
        for (px, py) in pts:
            key = (int(px // CELL), int(py // CELL))
            if key not in self.static: self.static[key] = self.field(px, py); self.cache.pop(key, None)
        if gx.TURRETS_R:                                     # danger-aware fields to both flags, every side x phase bucket
            for (px, py) in list(extra)[:2]:
                for side in (0, 1):
                    for b in range(gx.TURRET_PERIOD // 4):
                        k = (int(px // CELL), int(py // CELL), side, b)
                        if k not in self.static: self.static[k] = self.field_turret(px, py, side, b); self.cache.pop(k, None)
        return len(self.static)

    def dist(self, f, x, y):
        i, j = self.free_cell(x, y); v = f.D[i, j]
        return float(v) if np.isfinite(v) else 5000.0

    def direction(self, f, x, y, look=None):
        i, j = self.free_cell(x, y); return float(f.ux[i, j]), float(f.uy[i, j])

    def ray(self, x, y, ux, uy, maxd=240.0, step=None):
        k = int(round((math.atan2(uy, ux) % (2 * math.pi)) / (2 * math.pi) * NDIR)) % NDIR
        i, j = self.cell(x, y); return min(float(self.R[k, i, j]), maxd)
