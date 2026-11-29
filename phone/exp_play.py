import sys; sys.path.insert(0, "phone")
from record import client, run_script
out, dur, x, y = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
with client() as c:
    n = run_script(c, [], dur, out, pre_tap=(x, y), keep_every=1, quality=90)
print(n, "frames")
