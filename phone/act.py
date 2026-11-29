"""Tiny CLI for navigation: python phone/act.py [tap X Y] [wait S] [shot NAME] ... (coords in 1600x720 space)."""
import sys, time, cv2
sys.path.insert(0, "phone")
from scrcpy_client import ScrcpyClient
args = sys.argv[1:]
with ScrcpyClient(max_size=1600, max_fps=60, bit_rate=8_000_000) as c:
    i = 0
    while i < len(args):
        a = args[i]
        if a == "tap": c.tap(float(args[i+1]), float(args[i+2]), hold=0.12); i += 3
        elif a == "wait": time.sleep(float(args[i+1])); i += 2
        elif a == "shot":
            img, _, _ = c.latest(); cv2.imwrite(f"captures/{args[i+1]}.png", img)
            cv2.imwrite(f"captures/{args[i+1]}_s.png", cv2.resize(img, None, fx=0.5, fy=0.5)); i += 2
        elif a == "fps":
            _, n0, _ = c.latest(); t0 = time.time(); time.sleep(float(args[i+1])); _, n1, _ = c.latest()
            print(f"{c.width}x{c.height} {(n1-n0)/(time.time()-t0):.1f} fps"); i += 2
