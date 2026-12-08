#!/bin/bash
# 4 Dec 14:28: wall-40 re-render at a steady 0.8x path speed (yaw at true time) for the blocker clips of scenes with <= 2 wall-40
# side cams (outputs/sub4/mv08.csv). Variants: plain, levels before gv3, levels + NLM before gv3; 6 maps on each; local rating.
exec 9>/tmp/claude-1000/sub4_mv08.lock; flock -n 9 || { echo "already running"; exit 1; }
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub4/mv08_ids.txt --clips-file outputs/sub4/mv08.csv --crf 18 --preset medium --wall 40 --speed 0.8"
systemd-run --user --scope -q -p MemoryMax=10G $S --out outputs/sub3/mv08_pan --pre auto_nlm > logs/mv08_pan.log 2>&1 &
systemd-run --user --scope -q -p MemoryMax=10G $S --out outputs/sub3/mv08_pa --pre auto > logs/mv08_pa.log 2>&1 &
systemd-run --user --scope -q -p MemoryMax=10G $S --out outputs/sub3/mv08_plain > logs/mv08_plain.log 2>&1 &
wait; echo "MV08 RENDER DONE $(date +%T)"
D="outputs/sub3/mv08_pan outputs/sub3/mv08_pa outputs/sub3/mv08_plain"
for v in mv08_pan mv08_pa mv08_plain; do for m in auto_clahe clahe auto_sh soft_clahe clahe100 auto; do
  $PY .venv/bin/python scripts/levels_clips.py --src outputs/sub3/$v --out outputs/sub3/${v}_$m --mode $m > /dev/null 2>&1; D="$D outputs/sub3/${v}_$m"; done; done
echo "MV08 MAPS DONE $(date +%T)"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/sub3/r_mv08.json $D > logs/mv08_rate.log 2>&1
echo "MV08 RATED $(date +%T)"
