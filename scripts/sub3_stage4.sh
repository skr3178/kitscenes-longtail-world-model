#!/bin/bash
# Stage 4: a wider set of maps for the side clips still short after free + road10 (list from a fresh chooser run),
# on every render family that has the clip (inf, sub2 base, w100, road10, inf00). CPU only, idempotent.
cd "$(dirname "$0")/.."
exec 9> logs/sub3_stage4.lock; flock -n 9 || { echo "another sub3_stage4 is running, exit"; exit 1; }
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1"
$PY .venv/bin/python scripts/sub3_choose2.py --quiet --out outputs/sub3/tmp_choice > /dev/null
awk -F, 'NR > 1 && $2 != "front" && $5 + 0 < 100.5 {print $1 "," $2}' outputs/sub3/tmp_choice/choice.csv > outputs/sub3/short4.csv
L="$PY .venv/bin/python scripts/levels_clips.py --clips-file outputs/sub3/short4.csv"
for m in clahe3 auto2 auto_sat auto_sh gam_auto clahe_sat dehaze_auto; do
  $L --src outputs/sub3/inf --out outputs/sub3/x_$m --mode $m | tail -1
  $L --src outputs/sub2/sides --out outputs/sub3/base_$m --mode $m | tail -1
  for d in w100 road10 inf00; do $L --src outputs/sub3/$d --out outputs/sub3/${d}_$m --mode $m | tail -1; done
done
for m in soft_clahe auto_clahe clahe100 auto_wide sat dehaze; do
  for d in w100 road10 inf00; do $L --src outputs/sub3/$d --out outputs/sub3/${d}_$m --mode $m | tail -1; done
done
echo "STAGE4 DONE $(date +%T) short4 $(wc -l < outputs/sub3/short4.csv)"
