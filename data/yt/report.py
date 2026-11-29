"""Assemble data/yt/MORNING_REPORT.md from the latest pipeline outputs."""
import json, os, collections, subprocess, numpy as np
R = lambda p: open(p).read() if os.path.exists(p) else "(missing)"
S = [json.loads(l) for l in open("data/yt/segments.jsonl")]
P = [json.loads(l) for l in open("data/yt/presses.jsonl")]
holds = np.array([h for r in P for h in r["holds"]]); secs = sum(r["n_frames"] / r["fps"] for r in P)
gaps = np.concatenate([np.diff(r["downs"]) for r in P if len(r["downs"]) > 1])
rows = [f"- {len(P)} readable button tracks, **{secs / 3600:.2f} player-hours**, {len(holds)} complete presses, {len(holds) / (secs / 60):.1f} presses per player-minute"]
rows.append(f"- hold time: median {np.median(holds):.2f} s (10-90%: {np.percentile(holds, 10):.2f}-{np.percentile(holds, 90):.2f}); under 0.1 s: {np.mean(holds < .1):.0%}; over 0.5 s: {np.mean(holds > .5):.0%}")
rows.append(f"- gap between presses: median {np.median(gaps):.2f} s (10-90%: {np.percentile(gaps, 10):.2f}-{np.percentile(gaps, 90):.2f}); under 0.25 s: {np.mean(gaps < .25):.0%}")
byp = collections.defaultdict(lambda: [0, 0.0])
for r in P: byp[r["arena"]][0] += len(r["downs"]); byp[r["arena"]][1] += r["n_frames"] / r["fps"] / 60
rd = [(s, k) for s in S if s.get("button_vis") for k, v in s["button_vis"].items() if v >= 0.95]
txt = f"""# Overnight report: human data from YouTube

## Data collected
{R('data/yt/stats_latest.txt')}

## Readable-button footage (what the press extraction can use)
- (segment, button) pairs readable in >=95% of frames: {len(rd)}; player-hours: {sum(s['dur'] for s, k in rd) / 3600:.2f}
- by arena (player-hours): {', '.join(f"{a} {sum(s['dur'] for s, k in rd if s['arena'] == a) / 3600:.2f}" for a in sorted({s['arena'] for s, k in rd}))}

## Human press statistics
""" + "\n".join(rows) + "\n- presses/min by arena: " + ", ".join(f"{a} {x / y:.0f}" for a, (x, y) in byp.items()) + f"""

## Aiming (model-free)
```
{R('data/yt/aim_latest.txt')}
```

## Learning curve: press timing only (history features, all readable tracks)
```
{R('data/yt/bc_curve_press_latest.txt')}
```

## Learning curve: game state + presses (4-colour free-for-all segments only)
```
{R('data/yt/bc_curve_latest.txt')}
```
"""
open("data/yt/MORNING_REPORT.md", "w").write(txt); print(txt[:3000])
