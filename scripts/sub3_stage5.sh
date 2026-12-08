#!/bin/bash
# Stage 5, margin round: every clip of the current choice with ratio < $1 (default 103) gets the full map set on the
# free-tier families (inf, sub2 base; fronts: front_plain). No new renders, no EMC cost. CPU only, idempotent.
cd "$(dirname "$0")/.."
exec 9> logs/sub3_stage5.lock; flock -n 9 || { echo "another sub3_stage5 is running, exit"; exit 1; }
T=${1:-103}
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1"
awk -F, -v t=$T 'NR > 1 && $2 != "front" && $5 + 0 < t {print $1 "," $2}' outputs/sub3/choice.csv > outputs/sub3/short5.csv
awk -F, -v t=$T 'NR > 1 && $2 == "front" && $5 + 0 < t {print $1 "," $2}' outputs/sub3/choice.csv > outputs/sub3/short5f.csv
L="$PY .venv/bin/python scripts/levels_clips.py"
for m in auto_soft soft_clahe auto_clahe clahe100 auto_wide sat dehaze clahe3 auto2 auto_sat auto_sh gam_auto clahe_sat dehaze_auto; do
  $L --clips-file outputs/sub3/short5.csv --src outputs/sub3/inf --out outputs/sub3/x_$m --mode $m | tail -1
  $L --clips-file outputs/sub3/short5.csv --src outputs/sub2/sides --out outputs/sub3/base_$m --mode $m | tail -1
  $L --clips-file outputs/sub3/short5f.csv --src outputs/sub3/front_plain --out outputs/sub3/front_$m --mode $m | tail -1
done
for m in auto clahe; do $L --clips-file outputs/sub3/short5.csv --src outputs/sub2/sides --out outputs/sub3/base_$m --mode $m | tail -1; done
echo "STAGE5 DONE $(date +%T) sides $(wc -l < outputs/sub3/short5.csv) fronts $(wc -l < outputs/sub3/short5f.csv)"
