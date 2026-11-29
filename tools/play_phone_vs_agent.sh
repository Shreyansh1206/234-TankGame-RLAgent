#!/bin/bash
# You play RED with your fingers on the phone; the agent plays BLUE by pressing its keys INSIDE the modded game
# (no touch injection -> no clashes). Mirror window on the monitor is view-only. usage: tools/play_phone_vs_agent.sh [ckpt]
cd "$(dirname "$0")/.."
PHONE=${PHONE:-D6WWMFAIGYHY8D7D}
CK=${1:-runs/best/ck2342e_endgame.pt}
tools/platform-tools/adb -s emulator-5554 reverse --remove-all >/dev/null 2>&1      # only the phone may feed port 7777
echo "agent checkpoint: $CK   (phone $PHONE)"
PHONE_SERIAL=$PHONE .venv/bin/python -u phone/state_live.py --serial $PHONE --ingame --aim --mirror --policy "$CK" --delay 2 --minutes 60 \
    --results captures/state_live/human_touch_vs_agent.jsonl --record captures/human_games/$(date +%Y%m%d_%H%M%S).txt.gz
