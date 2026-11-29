"""6P rule experiments: timed touches + frame recording. usage: python phone/rules6_exp.py OUT DUR 'json [[t,"down"|"up",slot],...]'
slots: R0..R2 (red left top->bottom), B0..B2 (blue right). Video 1600x720."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import record
XY = {"R0": (190, 100), "R1": (190, 360), "R2": (190, 616), "B0": (1480, 100), "B1": (1480, 360), "B2": (1480, 616), "PLAY": (976, 360)}
PIDS = {k: i + 1 for i, k in enumerate(XY)}
record.BUTTONS.update(XY); record.PID.update(PIDS)
out, dur, script = sys.argv[1], float(sys.argv[2]), json.loads(sys.argv[3])
with record.client() as c:
    n = record.run_script(c, [tuple(e) for e in script], dur, out, keep_every=1, quality=90)
print(n, "frames ->", out)
