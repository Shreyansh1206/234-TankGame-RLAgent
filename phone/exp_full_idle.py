import sys; sys.path.insert(0, "phone")
from record import client, run_script
with client() as c:
    n = run_script(c, [], 100, "captures/exp_full_idle", pre_tap=(980, 360), pre_wait=0.0, keep_every=3, quality=88)
print(n, "frames")
