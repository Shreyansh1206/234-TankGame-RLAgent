"""Simple top-down renderer for the simulator (plain shapes, for debugging/comparison)."""
from __future__ import annotations

import math

import cv2
import numpy as np

BGR = {"red": (40, 40, 230), "yellow": (30, 200, 235), "blue": (220, 120, 40), "green": (40, 190, 40)}
SAND = (175, 215, 235)


def _rect(img, cx, cy, w, h, ang_deg, color, s, thickness=-1, edge=None):
    box = cv2.boxPoints(((cx * s, cy * s), (w * s, h * s), ang_deg))
    pts = np.int32(np.round(box))
    cv2.fillPoly(img, [pts], color) if thickness < 0 else cv2.polylines(img, [pts], True, color, thickness)
    if edge is not None:
        cv2.polylines(img, [pts], True, edge, 1, cv2.LINE_AA)


def render(game, scale: float = 0.5, hud: bool = True) -> np.ndarray:
    p = game.p
    W, H = int(1600 * scale), int(720 * scale)
    img = np.full((H, W, 3), SAND, np.uint8)
    img[:, : int(p.x_min * scale)] = 0
    snap = game.snapshot()
    mp = p.mode == "mp"
    for poly in game.rocks:
        pts = np.int32(np.round(np.array(poly) * scale))
        cv2.fillPoly(img, [pts], (200, 195, 165), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (130, 130, 115), max(1, int(3 * scale)), cv2.LINE_AA)
    for (x, y) in game.big_bushes:   # indestructible decoration (blocking unmeasured)
        cv2.circle(img, (int(x * scale), int(y * scale)), int(game.map["bush_radius"] * scale), (60, 175, 40), -1, cv2.LINE_AA)
    for (x, y, alive, br) in snap["bushes"]:   # destructible bushes / sprouts
        if alive:
            col = (90, 200, 120) if (mp and br < 20) else (80, 170, 60)
            cv2.circle(img, (int(x * scale), int(y * scale)), int(br * scale), col, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (int(x * scale), int(y * scale)), int(br * scale * 0.8), (140, 170, 180), -1, cv2.LINE_AA)
    for (b, _, (w, h)) in game.bricks:
        _rect(img, b.position.x, b.position.y, w, h, math.degrees(b.angle), (70, 120, 180), scale, edge=(40, 70, 110))
    for name, b, _, size in game.barriers:
        _rect(img, b.position.x, b.position.y, *size, 0, (190, 190, 170), scale)
        _rect(img, b.position.x, b.position.y, size[0] - 20, size[1] - 17, 0, (30, 30, 30), scale)
    for c, tk in game.tanks.items():
        if tk.alive:
            x, y, a = tk.body.position.x, tk.body.position.y, math.degrees(tk.body.angle)
            _rect(img, x, y, p.tank_len, p.tank_wid, a, (45, 45, 45), scale)
            _rect(img, x, y, p.tank_len, p.tank_wid * 0.55, a, BGR[c], scale)
            tip = (x + math.cos(math.radians(a)) * (p.tank_len / 2 + p.barrel), y + math.sin(math.radians(a)) * (p.tank_len / 2 + p.barrel))
            cv2.line(img, (int(x * scale), int(y * scale)), (int(tip[0] * scale), int(tip[1] * scale)), BGR[c], max(1, int(8 * scale)), cv2.LINE_AA)
        else:
            x, y, a = tk.wreck_pose
            _rect(img, x, y, p.tank_len, p.tank_wid, a, (40, 40, 40), scale)
    if snap.get("wall_x") is not None:
        lx, rx = snap["wall_x"], p.wall_mirror - snap["wall_x"]
        cv2.rectangle(img, (int(p.x_min * scale), 0), (int(lx * scale), H), (120, 120, 120), -1)
        cv2.rectangle(img, (int(rx * scale), 0), (W, H), (120, 120, 120), -1)
        for yy in range(0, H, max(4, int(22 * scale))):
            cv2.line(img, (int(lx * scale), yy), (int(lx * scale), yy + max(2, int(11 * scale))), (40, 40, 40), 2)
            cv2.line(img, (int(rx * scale), yy), (int(rx * scale), yy + max(2, int(11 * scale))), (40, 40, 40), 2)
    for (owner, x, y, vx, vy) in snap["shells"]:
        cv2.circle(img, (int(x * scale), int(y * scale)), max(2, int(p.shell_radius * scale * 1.4)), BGR[owner], -1, cv2.LINE_AA)
        cv2.circle(img, (int(x * scale), int(y * scale)), max(2, int(p.shell_radius * scale * 1.4)), (30, 30, 30), 1, cv2.LINE_AA)
    if hud:
        ammo = lambda tk: "" if tk.ammo is None else f":{tk.ammo}"
        txt = f"t={game.t:5.1f}s  " + "  ".join(f"{c[0].upper()}{ammo(tk)}{'' if tk.alive else 'X'}" for c, tk in game.tanks.items())
        cv2.putText(img, txt, (int(80 * scale) + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img
