#!/bin/bash
# Tarot-B8 encode settings in our own pipeline, side/rear cams of the 21 step2_min scenes (single encode after gv3).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
O=outputs/single; IDS=outputs/step2_min/ids.txt
run() { systemd-run --user --scope -q -p MemoryMax=16G $PY .venv/bin/python scripts/warp_gv3_single.py --ids $IDS --out $O/$1 "${@:2}" || echo "$1 FAILED"; echo "$1 done $(date +%T)"; }
run crf18_medium --crf 18 --preset medium
run crf15_slow --crf 15 --preset slow
run crf15_slow_sh24 --crf 15 --preset slow --sharp 0.24
until grep -q "ANCHOR RUN DONE" logs/anchor_run.log; do sleep 15; done
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
du -sh $O/* | sed 's/^/size /'
echo "SINGLE RUN DONE $(date '+%F %T')"
