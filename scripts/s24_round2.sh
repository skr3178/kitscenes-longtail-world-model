#!/bin/bash
# Round 2 on s24 (4 Dec ~02:00), the 60 clips still under the bar with background at infinity:
#   inf00 / inf30 = camera translation frozen (yaw only) / at 0.3;  road6 / road10 = e8's road-only ground (band of 6 / 10 m
#   around the path moves, everything else at infinity), full speed.
# Then rate (with the A14B fronts if they are in), then the second half of the full 400-scene inf render.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/s24/ids.txt --crf 18 --preset medium --wall-height -10"
until grep -q "HOLDENH RATED" logs/s24_rate.log; do sleep 10; done
systemd-run --user --scope -q -p MemoryMax=14G $S --wall 40 --out outputs/s24/inf00 --clips-file outputs/s24/under_inf_f00.csv > logs/s24_inf00.log 2>&1 &
systemd-run --user --scope -q -p MemoryMax=14G $S --wall 40 --out outputs/s24/inf30 --clips-file outputs/s24/under_inf_f03.csv > logs/s24_inf30.log 2>&1 &
systemd-run --user --scope -q -p MemoryMax=14G $S --wall 6 --road-only --out outputs/s24/road6 --clips-file outputs/s24/under_inf_f10.csv > logs/s24_road6.log 2>&1 &
systemd-run --user --scope -q -p MemoryMax=14G $S --wall 10 --road-only --out outputs/s24/road10 --clips-file outputs/s24/under_inf_f10.csv > logs/s24_road10.log 2>&1 &
wait; echo "round2 rendered $(date +%T)"
bash scripts/a14b_f2_process.sh 2>&1 | tail -2
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/s24/ratings.json outputs/s24 2>&1 | tail -1
ls -d outputs/hfrun_a14b_f2/gv3_seed* > /dev/null 2>&1 && systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/hfrun_a14b_f2/ratings.json outputs/hfrun_a14b_f2/gv3_seed* 2>&1 | tail -1
echo "ROUND2 RATED $(date +%T)"
systemd-run --user --scope -q -p MemoryMax=14G $PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub3/ids_b.txt --out outputs/sub3/inf --crf 18 --preset medium --wall 40 --wall-height -10 > logs/sub3_inf_b.log 2>&1
echo "INF B DONE $(date +%T)"
