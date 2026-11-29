#!/bin/bash
# Mock tournament on the emulator: N competitions x 5 maps (one game each, tournament tiles), our agents BLUE vs RED opponent.
# Points: killing maps = our kills (0-3), flag maps = +2 for a capture. Prints per-competition totals and the tally.
# usage: AGENTS="1=a.pt,2=b.pt,3=f.pt,4=f.pt,5=f.pt" RED="--red-ace 1.0" N=3 tools/mock_tournament.sh OUT.jsonl
cd "$(dirname "$0")/.."
OUT=${1:-captures/state_live/mock_$(date +%m%d_%H%M).jsonl}; N=${N:-2}; RED=${RED:---red-ace 1.0}; RED_FLAG=${RED_FLAG:-$RED}   # RED_FLAG: opponent on flag maps
TILES=("1 291 177" "2 291 480" "3 291 780" "4 711 177" "5 711 480")
for c in $(seq 1 $N); do
  for t in "${TILES[@]}"; do
    set -- $t; R="$RED"; [ $1 -ge 3 ] && R="$RED_FLAG"
    TILE_X=$2 TILE_Y=$3 PHONE_SERIAL=${SERIAL:-emulator-5554} timeout -s TERM 420 .venv/bin/python -u phone/state_live.py --fresh --ingame \
      --policy ${AGENTS##*=} --agents "$AGENTS" $R --delay 2 --minutes 6 --max-rounds 1 $EXTRA --results "$OUT" > "${OUT%.jsonl}_c${c}_m$1.log" 2>&1
    grep "round over" "${OUT%.jsonl}_c${c}_m$1.log" | tail -1 | sed "s/^/comp $c map $1: /"
  done
done
.venv/bin/python - "$OUT" <<'E'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
comp = {}; per = 5
for i, r in enumerate(rows):
    c = i // per; us, them = (r["blue"], r["red"])
    comp.setdefault(c, [0, 0]); comp[c][0] += us; comp[c][1] += them
w = sum(1 for a, b in comp.values() if a > b); l = sum(1 for a, b in comp.values() if a < b)
for c, (a, b) in comp.items(): print(f"competition {c + 1}: us {a} - them {b}")
print(f"competitions won {w}, lost {l}, tied {len(comp) - w - l}")
E
