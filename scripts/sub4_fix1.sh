#!/bin/bash
# 4 Dec fix 1: more margin for the side clips of package A within 2 % of the bar (outputs/sub4/f1.csv):
# road-only band + levels before the upscaler, x4plus instead of gv3, post maps on inf_pa / inf_pan. Then local rating.
exec 9>/tmp/claude-1000/sub4_fix1.lock; flock -n 9 || { echo "already running"; exit 1; }
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub4/f1_ids.txt --clips-file outputs/sub4/f1.csv --crf 18 --preset medium --wall-height -10"
R() { systemd-run --user --scope -q -p MemoryMax=10G $S --out outputs/sub3/$1 "${@:2}" > logs/fix1_$1.log 2>&1; echo "$1 done $(date +%T)"; }
R road10_pan --wall 10 --road-only --pre auto_nlm &
R road10_pa --wall 10 --road-only --pre auto &
( R inf_pax --wall 40 --pre auto --up x4p; R inf_x4 --wall 40 --up x4p ) &
# post maps (CPU) on the t1 clips already rendered with levels before gv3
for v in inf_pan inf_pa; do for m in auto_clahe clahe auto_sh; do
  $PY .venv/bin/python scripts/levels_clips.py --src outputs/sub3/$v --out outputs/sub3/${v}_$m --mode $m --clips-file outputs/sub4/f1.csv > logs/fix1_${v}_$m.log 2>&1
done; done; echo "maps done $(date +%T)"
wait
D=""; for d in road10_pan road10_pa inf_pax inf_x4 inf_pan_auto_clahe inf_pan_clahe inf_pan_auto_sh inf_pa_auto_clahe inf_pa_clahe inf_pa_auto_sh; do [ -d outputs/sub3/$d ] && D="$D outputs/sub3/$d"; done
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/sub3/r_fix1.json $D > logs/fix1_rate.log 2>&1
echo "FIX1 RATED $(date +%T)"
