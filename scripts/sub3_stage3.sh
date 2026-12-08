#!/bin/bash
# Stage 3: frozen-camera candidates (inf00 = yaw only, + maps) for the side clips still short after free + road10.
# Reads the short list from a fresh sub3_choose2.py run (no frozen). Idempotent.
cd "$(dirname "$0")/.."
exec 9> logs/sub3_stage3.lock; flock -n 9 || { echo "another sub3_stage3 is running, exit"; exit 1; }
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1"
$PY .venv/bin/python scripts/sub3_choose2.py --quiet --out outputs/sub3/tmp_choice > /dev/null
awk -F, 'NR > 1 && $2 != "front" && $5 + 0 < 100 {print $1 "," $2 ",0.0"}' outputs/sub3/tmp_choice/choice.csv > outputs/sub3/short3.csv
cut -d, -f1 outputs/sub3/short3.csv | sort -u > outputs/sub3/short3_ids.txt
systemd-run --user --scope -q -p MemoryMax=14G $PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub3/short3_ids.txt --crf 18 --preset medium \
  --clips-file outputs/sub3/short3.csv --wall 40 --wall-height -10 --out outputs/sub3/inf00 > logs/sub3_inf00.log 2>&1
for m in auto clahe auto_soft; do $PY .venv/bin/python scripts/levels_clips.py --clips-file outputs/sub3/short3.csv --src outputs/sub3/inf00 --out outputs/sub3/inf00_$m --mode $m | tail -1; done
echo "STAGE3 DONE $(date +%T) short3 $(wc -l < outputs/sub3/short3.csv) clips in $(wc -l < outputs/sub3/short3_ids.txt) scenes"
