#!/bin/bash
# Follow the full inf render: every 4 min apply the two levels maps to the inf side clips that exist (CPU, resumable).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1"
while true; do
  n=$(find outputs/sub3/inf -name '*.mp4' ! -name '*.tmp.mp4' | wc -l)
  for m in auto clahe; do $PY .venv/bin/python scripts/levels_clips.py --src outputs/sub3/inf --out outputs/sub3/inf_$m --mode $m 2>&1 | tail -1; done
  echo "$(date +%T) inf $n auto $(find outputs/sub3/inf_auto -name '*.mp4' | wc -l) clahe $(find outputs/sub3/inf_clahe -name '*.mp4' | wc -l)"
  [ "$n" -ge 2000 ] && [ "$(find outputs/sub3/inf_clahe -name '*.mp4' ! -name '*.tmp.mp4' | wc -l)" -ge 2000 ] && break
  sleep 240
done
echo "LEVELS LOOP DONE $(date +%T)"
