#!/bin/bash
# Tournament setup on the phone: final per-map picks, aim on all maps, safety veto on maps 2,3,5 (state_live default),
# agent plays BLUE inside the modded game, human plays RED by touch. Results + full-state recording are saved.
cd "$(dirname "$0")/.."
for p in $(pgrep -f "python -u phone/state_live"); do kill $p; done; sleep 2
P=${PHONE:-D6WWMFAIGYHY8D7D}
timeout 600 bash -c "until tools/platform-tools/adb devices | grep -q \"$P[[:space:]]*device\"; do sleep 2; done" && echo "phone connected" || { echo "no phone"; exit 1; }
AG="1=runs/best/ck2342e_endgame.pt,2=runs/t6/t11m2_pick2.pt,3=runs/t5/t8_f3_pick5.pt,4=runs/t5/t8_f4_pick4.pt,5=runs/t5/t8_f5_pick4.pt"
nohup env PHONE_SERIAL=$P .venv/bin/python -u phone/state_live.py --serial $P --ingame --aim --veto --mirror \
  --policy runs/t5/t8_f3_pick5.pt --agents "$AG" --delay 2 --minutes 180 \
  --results captures/state_live/${TAG:-human_tournament}.jsonl \
  --record captures/human_games/$(date +%Y%m%d_%H%M%S)_${TAG:-tournament}.txt.gz > captures/state_live/${TAG:-human_tournament}.log 2>&1 &
sleep 12; tail -3 captures/state_live/${TAG:-human_tournament}.log
