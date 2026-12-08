#!/bin/bash
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/s24/ids.txt --crf 18 --preset medium"
run2() { systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/$1 ${@:3} > logs/s24_$1.log 2>&1 &
         systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/$2 ${@:4} > logs/s24_$2.log 2>&1 & wait; }
( systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/sp60 --wall 40 --speed 0.6 > logs/s24_sp60.log 2>&1 ) &
( systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/sp80 --wall 40 --speed 0.8 > logs/s24_sp80.log 2>&1 ) &
wait; echo "sp done $(date +%T)"
( systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/w60 --wall 60 > logs/s24_w60.log 2>&1 ) &
( systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/w100 --wall 100 > logs/s24_w100.log 2>&1 ) &
wait; echo "walls done $(date +%T)"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/s24/ratings.json outputs/s24 2>&1 | tail -1
$PY .venv/bin/python scripts/s24_summary.py
systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/w20 --wall 20 > logs/s24_w20.log 2>&1
systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/sp60w100 --wall 100 --speed 0.6 > logs/s24_sp60w100.log 2>&1
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/s24/ratings.json outputs/s24 2>&1 | tail -1
$PY .venv/bin/python scripts/s24_summary.py
echo "S24 DONE $(date +%T)"
