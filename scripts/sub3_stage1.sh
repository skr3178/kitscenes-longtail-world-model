#!/bin/bash
# Stage 1 of the overnight run (4 Dec): rate the full inf render + levels maps + fronts, choose the best clip per camera,
# print the local prediction. Pass 1 starts when the first render half ends (rater + one render fit on the card).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
RATE() { systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/sub3/ratings.json outputs/sub3 2>&1 | tail -1; }
CHOOSE() { $PY .venv/bin/python scripts/sub3_choose.py --front outputs/sub3/front_plain outputs/sub3/front_auto outputs/sub3/front_clahe \
  outputs/sub3/fw_inf outputs/sub3/fw_inf_auto outputs/sub3/fw_inf_clahe outputs/sub3/fw_road10 outputs/sub3/fw_road10_auto outputs/sub3/fw_road10_clahe \
  --side outputs/sub2/sides outputs/sub3/inf outputs/sub3/inf_auto outputs/sub3/inf_clahe \
  --ratings outputs/sub2/side_ratings.json outputs/sub3/ratings.json "$@"; }
while kill -0 3174981 2>/dev/null; do sleep 20; done
echo "inf_a done $(date +%T)"
RATE; echo "pass 1 rated $(date +%T)"
until grep -q "INF B DONE" logs/s24_round2.log; do sleep 20; done
until grep -q "LEVELS LOOP DONE" logs/sub3_levels_loop.log; do sleep 20; done
RATE; echo "pass 2 rated $(date +%T)"
CHOOSE > outputs/sub3/STAGE1.txt 2>&1
cat outputs/sub3/STAGE1.txt
echo "STAGE1 DONE $(date +%T)"
