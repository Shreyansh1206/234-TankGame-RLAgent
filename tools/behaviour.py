"""Behaviour-quality metrics from recorded real games (phone/state_live.py --record file.txt.gz), per team:
  bump   share of alive tank-steps spent holding (driving) while moving < 0.8 px/step after the first 12 held steps
         (= pushing into a wall / obstacle)
  shots  shots fired (ammo decrements) per kill and per minute
  kills, deaths per minute; captures; mean time to capture (flag rooms)

usage: python tools/behaviour.py captures/flagdbg/x.txt.gz [...]
"""
import gzip, math, sys
from collections import defaultdict

sys.path.insert(0, "phone")
from game_state import parse, RED, BLUE  # noqa: E402

TEAMS = {"red": RED, "blue": BLUE}


def analyse(path):
    rows = []
    for line in gzip.open(path, "rt"):
        d = parse(line.split("|", 1)[1])
        if d: rows.append(d)
    st = {t: defaultdict(float) for t in TEAMS}; held = defaultdict(int); prev = None; rounds = []; r0 = None
    for d in rows:
        if prev is not None and d["run"] != prev["run"]: prev = None
        if prev is not None and d["step"] == prev["step"]: continue          # duplicate export of the same game step
        if not d["running"]:
            if prev is not None and prev["running"] and r0 is not None:
                fl = d["flags"]; win = "blue" if ("R" not in fl and "B" in fl) else ("red" if ("B" not in fl and "R" in fl) else None)
                rounds.append((win, (d["step"] - r0) / 30.0))
            prev = d; r0 = None; continue
        if r0 is None: r0 = d["step"]
        if prev is not None and prev["running"]:
            for team, names in TEAMS.items():
                s = st[team]
                for nm in names:
                    t, p = d["tanks"].get(nm), prev["tanks"].get(nm)
                    if t is None or p is None: continue
                    jump = math.hypot(t["x"] - p["x"], t["y"] - p["y"])
                    ds = max(1, d["step"] - prev["step"]); jump /= ds                   # per game step (frames can be skipped)
                    if jump * ds > 80: s["deaths"] += 1; held[nm] = 0; continue
                    s["steps"] += 1
                    if t["held"]:
                        held[nm] += 1
                        if held[nm] > 12:
                            s["drive"] += 1
                            if jump < 0.8: s["bump"] += 1
                    else: held[nm] = 0
                    if t["ammo"] < p["ammo"]: s["shots"] += 1
        prev = d
    mins = {t: max(st[t]["steps"] / 3 / 30 / 60, 1e-6) for t in TEAMS}
    out = {}
    for team in TEAMS:
        s = st[team]; kills = st["blue" if team == "red" else "red"]["deaths"]
        caps = [r for r in rounds if r[0] == team]
        out[team] = dict(bump=s["bump"] / max(s["drive"], 1), shots_per_min=s["shots"] / mins[team], shots_per_kill=s["shots"] / max(kills, 1),
                         kills_per_min=kills / mins[team], captures=len(caps), mean_cap_s=(sum(r[1] for r in caps) / len(caps)) if caps else None)
    return out, rounds


if __name__ == "__main__":
    for p in sys.argv[1:]:
        out, rounds = analyse(p)
        print(f"== {p}  ({len(rounds)} finished rounds)")
        for team, m in out.items():
            print(f"  {team:5s} bump {m['bump']:.2f}  shots/min {m['shots_per_min']:.1f}  shots/kill {m['shots_per_kill']:.1f}  "
                  f"kills/min {m['kills_per_min']:.2f}  captures {m['captures']}  mean capture {m['mean_cap_s']}")
