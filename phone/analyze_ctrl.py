import json, cv2, numpy as np, sys
d = sys.argv[1] if len(sys.argv) > 1 else "captures/ctrl"
lg = json.load(open(f"{d}/log.json")); ft = lg["frames"]
img0 = cv2.imread(f"{d}/f0000.png")
for i, t in enumerate(ft):
    img = cv2.imread(f"{d}/f{i:04d}.png"); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = (((hsv[...,0] < 8) | (hsv[...,0] > 172)) & (hsv[...,1] > 150) & (hsv[...,2] > 150)).astype(np.uint8)
    red[:, :100] = 0; red[230:, :150] = 0           # mask HUD: ammo panel + button
    n, lab, st, cen = cv2.connectedComponentsWithStats(red)
    blobs = [(st[k, 4], cen[k]) for k in range(1, n) if st[k, 4] > 25]
    pos = max(blobs, key=lambda b: b[0])[1] if blobs else None
    btn = img[295:310, 93:108].mean()               # button icon brightness
    panel = hsv[195:270, 50:88]; ammo = int(((panel[...,1] < 90) & (panel[...,2] > 200)).sum())
    if i % 3 == 0:
        p = f"({pos[0]:5.1f},{pos[1]:5.1f})" if pos is not None else "   none    "
        print(f"t={t:5.2f} tank={p} btn={btn:5.1f} ammo_px={ammo}")
print("events:", [(round(a, 2), b) for a, b in lg["events"]])
