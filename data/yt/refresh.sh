#!/bin/bash
# Re-run the whole labelling/extraction pipeline on everything downloaded so far.
cd /home/shrey/Documents/234-agent
PY=.venv/bin/python
echo "[$(date +%H:%M)] sample";   $PY data/yt/sample.py && $PY data/yt/sample2.py
echo "[$(date +%H:%M)] extend2";  $PY data/yt/extend2.py
echo "[$(date +%H:%M)] orange"; $PY data/yt/orange_scan.py > /dev/null && $PY data/yt/apply_orange.py
echo "[$(date +%H:%M)] label_all"; $PY data/yt/label_all.py > data/yt/label_run.log 2>&1
echo "[$(date +%H:%M)] stats";    $PY data/yt/stats.py | sed '/RESOLUTION x VISIBLE/d' > data/yt/stats_latest.txt
echo "[$(date +%H:%M)] presses";  $PY data/yt/extract_presses.py > data/yt/presses_run.log 2>&1
echo "[$(date +%H:%M)] states";   $PY data/yt/extract_states.py --workers 12 > data/yt/states_run.log 2>&1
echo "[$(date +%H:%M)] dataset";  $PY data/yt/build_dataset.py 2>&1 | tail -1
echo "[$(date +%H:%M)] curve ffa"; $PY data/yt/bc_curve.py --seeds 3 --epochs 25 2>&1 | tail -8 > data/yt/bc_curve_latest.txt
echo "[$(date +%H:%M)] curve press"; $PY data/yt/bc_curve_press.py 2>&1 | tail -8 > data/yt/bc_curve_press_latest.txt
echo "[$(date +%H:%M)] aim";      $PY data/yt/aim_stats.py > data/yt/aim_latest.txt 2>&1
echo "[$(date +%H:%M)] DONE"
