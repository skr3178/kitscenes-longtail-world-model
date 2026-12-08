#!/bin/bash
# Calibration submission #2 (user 3 Dec ~19:55: "submit one now for calibration"): wall-40 warp + gv3 sides, CRF 18 medium,
# all 400 scenes, two halves in parallel. Stops by 22:50; resumable.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
left=$(( $(date -d 'today 22:50' +%s) - $(date +%s) ))
for h in a b; do
  timeout $left systemd-run --user --scope -q -p MemoryMax=14G $PY .venv/bin/python scripts/warp_gv3_single.py \
    --ids outputs/sub2/ids_$h.txt --out outputs/sub2/sides --crf 18 --preset medium --wall 40 > logs/sub2_sides_$h.log 2>&1 &
done
wait
echo "SUB2 SIDES DONE $(ls outputs/sub2/sides/*/*.mp4 | grep -v tmp | wc -l) clips $(date +%T)"
