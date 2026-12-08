#!/bin/bash
# e8's variants on s24: V1 background at infinity (wall_height -10), V2 = V1 + speed 0.7. Starts when the Difix sample is done.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/s24/ids.txt --crf 18 --preset medium"
while pgrep -f "scripts/difix_sides.py" > /dev/null; do sleep 5; done
( systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/inf --wall 40 --wall-height -10 > logs/s24_inf.log 2>&1 ) &
( systemd-run --user --scope -q -p MemoryMax=14G $S --out outputs/s24/inf70 --wall 40 --wall-height -10 --speed 0.7 > logs/s24_inf70.log 2>&1 ) &
wait; echo "INF DONE $(date +%T)"
