#!/bin/bash
# 4 Dec: levels (and denoise) BEFORE the upscaler, full-speed background-at-infinity warp, for the side clips near the bar
# (tier list outputs/sub4/<T>_{0,1}.csv). Writes outputs/sub3/inf_pan (auto_nlm) and outputs/sub3/inf_pa (auto). Usage: sub4_near.sh t1
exec 9>/tmp/claude-1000/sub4_near_$1.lock; flock -n 9 || { echo "already running"; exit 1; }
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
for V in "inf_pan auto_nlm" "inf_pa auto"; do set -- $V $1x; D=$1; P=$2; T=${3%x}
  for h in 0 1; do
    systemd-run --user --scope -q -p MemoryMax=12G $PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/sub4/${T}_${h}_ids.txt \
      --clips-file outputs/sub4/${T}_${h}.csv --out outputs/sub3/$D --crf 18 --preset medium --wall 40 --wall-height -10 --pre $P \
      > logs/sub4_${T}_${D}_${h}.log 2>&1 &
  done; wait; echo "$D $T done $(date +%T)"
  set -- $T
done
echo "SUB4 NEAR $1 DONE $(date +%T)"
