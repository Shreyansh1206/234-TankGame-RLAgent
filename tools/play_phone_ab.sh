#!/bin/bash
cd /home/shrey/Documents/234-agent
for p in $(pgrep -f "python -u phone/state_live"); do kill $p; done
timeout 600 bash -c 'until tools/platform-tools/adb devices | grep -q "D6WWMFAIGYHY8D7D[[:space:]]*device"; do sleep 2; done' && echo "phone connected" || { echo "no phone"; exit 1; }
P=D6WWMFAIGYHY8D7D
AG="1=runs/best/ck2342e_endgame.pt|runs/t6/t12m1_pick.pt,2=runs/t6/t11m2_pick2.pt|runs/t6/t7m2_110.pt,3=runs/t5/t8_f3_pick5.pt,4=runs/t5/t8_f4_pick4.pt,5=runs/t5/t8_f5_pick4.pt"
nohup env PHONE_SERIAL=$P .venv/bin/python -u phone/state_live.py --serial $P --ingame --aim --veto --mirror \
  --policy runs/t5/t8_f3_pick5.pt --agents "$AG" --delay 2 --minutes 90 \
  --results captures/state_live/human_ab.jsonl \
  --record captures/human_games/$(date +%Y%m%d_%H%M%S)_ab.txt.gz > captures/state_live/human_ab.log 2>&1 &
sleep 12; tail -3 captures/state_live/human_ab.log
