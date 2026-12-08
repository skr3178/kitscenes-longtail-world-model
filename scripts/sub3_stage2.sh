#!/bin/bash
# Stage 2 for the clips in outputs/sub3/short.csv: extra maps on inf, maps on the sub2 clip, and new renders (wall 100,
# road-only 10 m) with maps. Idempotent (existing files are skipped). Renders run as one extra GPU process each.
cd "$(dirname "$0")/.."
exec 9> logs/sub3_stage2.lock; flock -n 9 || { echo "another sub3_stage2 is running, exit"; exit 1; }
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1"
L="$PY .venv/bin/python scripts/levels_clips.py --clips-file outputs/sub3/short.csv"
cut -d, -f1 outputs/sub3/short.csv | sort -u > outputs/sub3/short_ids.txt
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub3/short_ids.txt --crf 18 --preset medium --clips-file outputs/sub3/short.csv"
( systemd-run --user --scope -q -p MemoryMax=14G $S --wall 10 --wall-height -10 --road-only --out outputs/sub3/road10 > logs/sub3_road10.log 2>&1
  systemd-run --user --scope -q -p MemoryMax=14G $S --wall 100 --out outputs/sub3/w100 > logs/sub3_w100.log 2>&1 ) &
for m in auto_soft soft_clahe auto_clahe clahe100 auto_wide sat dehaze; do $L --src outputs/sub3/inf --out outputs/sub3/x_$m --mode $m | tail -1; done
for m in auto clahe; do $L --src outputs/sub2/sides --out outputs/sub3/base_$m --mode $m | tail -1; done
wait
for d in road10 w100; do for m in auto clahe auto_soft; do $L --src outputs/sub3/$d --out outputs/sub3/${d}_$m --mode $m | tail -1; done; done
echo "STAGE2 DONE $(date +%T) short $(wc -l < outputs/sub3/short.csv)"
