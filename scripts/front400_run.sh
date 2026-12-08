#!/bin/bash
# Front camera for all 400 test scenes: camera-path Wan2.2 on our sub1 path, seed 0, worst-scored scenes first
# (outputs/front400_order.txt). Stops at 22:50 before the 23:00 night-suspend (a suspend mid-job crashed the GPU on 30 Nov)
# and resumes after 08:00; camctrl_multi.py skips finished clips. Poses made first on CPU.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet
O=outputs/front400
mkdir -p $O/poses
for s in $(cat outputs/front400_order.txt); do [ -f $O/poses/$s/front.txt ] || echo $s; done | \
  xargs -P 6 -I{} $PY .venv/bin/python scripts/make_camera_poses.py --parquet $P --sid {} \
     --traj-jsonl outputs/sub1_warp/trajectories.jsonl --out $O/poses/{} > /dev/null
echo "poses $(ls $O/poses | wc -l) $(date '+%T')"
while true; do
  n=$(ls $O/cam/seed0/*/front.mp4 2>/dev/null | wc -l)
  [ "$n" -ge 400 ] && break
  h=$(date +%-H); m=$(date +%-M)
  if [ $h -ge 23 ] || [ $h -lt 8 ] || { [ $h -eq 22 ] && [ $m -ge 50 ]; }; then sleep 60; continue; fi
  left=$(( $(date -d 'today 22:50' +%s) - $(date +%s) ))
  echo "run $(date '+%F %T'), $n done, ${left}s window"
  timeout $left systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/camctrl_multi.py --parquet $P \
    --sids $(cat outputs/front400_order.txt) --poses $O/poses --cameras front --out $O/cam
  sleep 5
done
echo "FRONT400 DONE $(date '+%F %T')"
