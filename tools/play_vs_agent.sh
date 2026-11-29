#!/bin/bash
# You (RED, keyboard: hold Q / A / Z, P = start/replay, F = fullscreen, ESC = quit) vs the trained agent (BLUE) on the
# emulator running the modded game, agent driven by exact game state.  usage: tools/play_vs_agent.sh [checkpoint]
cd "$(dirname "$0")/.."
CK=${1:-$(ls -t runs/t2_aws/ck*x.pt | head -1)}
echo "agent checkpoint: $CK"
PHONE_SERIAL=emulator-5554 .venv/bin/python -u phone/state_live.py --fresh --keys --policy "$CK" --delay 2 --minutes 60 --results captures/state_live/human_vs_agent.jsonl
