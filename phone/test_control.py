import sys, time, json, threading, cv2, os
sys.path.insert(0, "phone")
from scrcpy_client import ScrcpyClient
out = "captures/ctrl"; os.makedirs(out, exist_ok=True)
for f in os.listdir(out): os.remove(os.path.join(out, f))
frames, log = [], []
def ev(name): log.append((time.time(), name))
with ScrcpyClient(max_size=800, max_fps=60) as c:
    BTN = (100, 302)              # red player's button (video coords)
    c.tap(487, 176, hold=0.12)    # replay
    time.sleep(3.5)
    stop = False
    def rec():
        last = -1
        while not stop:
            if c.wait_frame(after=last, timeout=0.5):
                img, last, t = c.latest(); frames.append((t, img))
    th = threading.Thread(target=rec); th.start()
    ev("idle"); time.sleep(1.0)
    ev("down"); c.down(*BTN); time.sleep(1.5)
    ev("up"); c.up(*BTN); time.sleep(1.0)
    for i in range(5):
        ev(f"tap{i}_down"); c.down(*BTN); time.sleep(0.08); ev(f"tap{i}_up"); c.up(*BTN); time.sleep(0.4)
    time.sleep(1.0); stop = True; th.join()
t0 = frames[0][0]
for i, (t, img) in enumerate(frames): cv2.imwrite(f"{out}/f{i:04d}.png", img)
json.dump({"frames": [t - t0 for t, _ in frames], "events": [(t - t0, n) for t, n in log]}, open(f"{out}/log.json", "w"), indent=1)
print(len(frames), "frames over", round(frames[-1][0] - t0, 2), "s")
print([(round(t - t0, 2), n) for t, n in log])
