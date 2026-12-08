#!/bin/bash
# 4 Dec 14:08 (for #5, margin round): lift the side clips that keep scenes below 4 wall-40 side cams (outputs/sub4/mv4_blk.csv, 131 clips):
# wall-40 re-render with levels before gv3 for the 69 that have none, 6 post maps on every mv_pan / mv_pa blocker clip, cloud rating.
exec 9>/tmp/claude-1000/sub4_mv4.lock; flock -n 9 || { echo "already running"; exit 1; }
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
M() { for v in mv_pan mv_pa; do for m in auto_clahe clahe auto_sh soft_clahe clahe100 auto; do
  $PY .venv/bin/python scripts/levels_clips.py --src outputs/sub3/$v --out outputs/sub3/${v}_$m --mode $m --clips-file outputs/sub4/mv4_blk.csv > /dev/null 2>&1; done; done; }
M &                                                   # maps on the 62 clips already rendered (CPU)
for V in "mv_pan auto_nlm" "mv_pa auto"; do set -- $V; for h in 0 1; do
  systemd-run --user --scope -q -p MemoryMax=10G $PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub4/mv4_${h}_ids.txt \
    --clips-file outputs/sub4/mv4_${h}.csv --out outputs/sub3/$1 --crf 18 --preset medium --wall 40 --pre $2 > logs/sub4_mv4_$1_$h.log 2>&1 &
done; done; wait; echo "MV3 RENDER DONE $(date +%T)"
M; echo "MV3 MAPS DONE $(date +%T)"                   # maps on the new renders (existing files are skipped)
D="outputs/sub3/mv_pan outputs/sub3/mv_pa"; for v in mv_pan mv_pa; do for m in auto_clahe clahe auto_sh soft_clahe clahe100 auto; do D="$D outputs/sub3/${v}_$m"; done; done
bash scripts/hf_rate.sh mv4 2 $D 2>&1 | sed -u -E 's/hf_[A-Za-z0-9]{20,}/hf_***/g'
echo "MV3 LAUNCHED $(date +%T)"
