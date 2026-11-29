#!/bin/bash
# usage: tools/fetch_ckpt.sh RUN LOCAL_PATH   -- consistent snapshot of runs/RUN/ckpt_latest.pt on the learner box, then rsync
set -e
RUN=$1; DST=$2; O="-i $HOME/.ssh/claude-234 -o BatchMode=yes -o ConnectTimeout=10"; LP=${LEARNER_IP:?set LEARNER_IP}
timeout 60 ssh -n $O ubuntu@$LP "cd ~/234 && for i in 1 2 3 4 5; do cp runs/$RUN/ckpt_latest.pt runs/$RUN/snap.pt && python3 -c 'import zipfile,sys; zipfile.ZipFile(\"runs/$RUN/snap.pt\").testzip()' && exit 0; sleep 3; done; exit 1"
rm -f "$DST"; timeout 900 scp -q $O ubuntu@$LP:~/234/runs/$RUN/snap.pt "$DST"
cd "$(dirname "$0")/.." && .venv/bin/python -c "import torch,sys; c=torch.load('$DST',map_location='cpu'); print('$DST', 'steps %.0fM' % (c['steps']/1e6), 'upd', c['upd'])"
