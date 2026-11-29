"""Run a named experiment: python phone/exp.py NAME DURATION 'script-json' [replay]"""
import sys, json; sys.path.insert(0, "phone")
from record import client, run_script
name, dur, script = sys.argv[1], float(sys.argv[2]), json.loads(sys.argv[3])
replay = len(sys.argv) > 4 and sys.argv[4] == "replay"
with client() as c:
    n = run_script(c, script, dur, f"captures/{name}", pre_tap=(980, 360) if replay else None)
print(n, "frames")
