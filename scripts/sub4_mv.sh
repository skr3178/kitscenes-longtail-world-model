#!/bin/bash
# 4 Dec: bring the side cameras back to the wall-40 (moving background) family that scored EMC 0.98 on lf017, at PQ >= bar.
#   maps : 10 post maps on the lf017 clip (outputs/sub2/sides -> outputs/sub3/base_<mode>) for outputs/sub4/mv_fix.csv (CPU)
#   pre  : wall-40 re-render with levels (+ NLM) before gv3 -> outputs/sub3/mv_pan, mv_pa for outputs/sub4/mv_pre_{0,1}.csv (GPU)
# Usage: sub4_mv.sh maps | pre
exec 9>/tmp/claude-1000/sub4_mv_$1.lock; flock -n 9 || { echo "already running"; exit 1; }
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
if [ "$1" = maps ]; then
  for m in auto clahe auto_clahe soft_clahe auto_sh clahe100 clahe3 auto_wide auto_soft auto_sat; do
    $PY .venv/bin/python scripts/levels_clips.py --src outputs/sub2/sides --out outputs/sub3/base_$m --mode $m --clips-file outputs/sub4/mv_fix.csv | tail -n 1
  done; echo "MV MAPS DONE $(date +%T)"
else
  for V in "mv_pan auto_nlm" "mv_pa auto"; do set -- $V; D=$1; P=$2
    for h in 0 1; do
      systemd-run --user --scope -q -p MemoryMax=10G $PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub4/mv_pre_${h}_ids.txt \
        --clips-file outputs/sub4/mv_pre_${h}.csv --out outputs/sub3/$D --crf 18 --preset medium --wall 40 --pre $P > logs/sub4_${D}_${h}.log 2>&1 &
    done
  done; wait; echo "MV PRE DONE $(date +%T)"
fi
