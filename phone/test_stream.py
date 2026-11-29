import sys, time, cv2
sys.path.insert(0, "phone")
from scrcpy_client import ScrcpyClient
with ScrcpyClient(max_size=800, max_fps=60) as c:
    _, n0, _ = c.latest(); t0 = time.time()
    time.sleep(5)
    img, n1, _ = c.latest()
    print(f"video {c.width}x{c.height}, {(n1-n0)/(time.time()-t0):.1f} fps decoded")
    cv2.imwrite("captures/stream_frame.png", img)
