import sys, json, cv2, numpy as np
d = sys.argv[1]; times = [float(x) for x in sys.argv[2].split(",")]; outp = sys.argv[3]
lg = json.load(open(f"{d}/log.json")); ft = np.array(lg["frames"])
tiles = []
for t in times:
    i = int(np.abs(ft - t).argmin()); img = cv2.imread(f"{d}/f{i:04d}.png")
    img = cv2.resize(img, None, fx=0.5, fy=0.5)
    cv2.putText(img, f"t={ft[i]:.2f}", (25, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
    cv2.putText(img, f"t={ft[i]:.2f}", (25, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    tiles.append(img)
cols = 3; rows = [np.hstack(tiles[r*cols:(r+1)*cols]) for r in range(len(tiles)//cols)]
cv2.imwrite(outp, np.vstack(rows))
