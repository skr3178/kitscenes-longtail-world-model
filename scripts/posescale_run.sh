#!/bin/bash
# Wan side clips barely move (EMC v2: ~1 m/s recovered vs 10-21 planned). Test the camera-pose translation scale:
# 0.05 (current) x3, x10, x30 on 0000005 front_left + rear_right, 20 steps, seed 0; gv3; rate; EMC v2 per scale.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet
O=outputs/posescale; SID=0000005
for s in 0.15 0.5 1.5; do
  $PY .venv/bin/python scripts/make_camera_poses.py --parquet $P --sid $SID --traj-jsonl outputs/sub1_warp/trajectories.jsonl \
    --scale $s --out $O/poses_s$s/$SID > /dev/null
done
until grep -q "SINGLE RUN DONE" logs/single_run.log; do sleep 15; done
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
for s in 0.15 0.5 1.5; do
  systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/camctrl_multi.py --parquet $P --sids $SID \
    --poses $O/poses_s$s --cameras front_left rear_right --steps 20 --out $O/cam_s$s || echo "s$s FAILED"
  $PY .venv/bin/python scripts/esrgan_test.py --src $O/cam_s$s/seed0 --out $O/gv3_s$s --ids $SID --cams front_left rear_right \
    --variants gv3 --crf 18 > /dev/null || echo "gv3 s$s FAILED"
  echo "scale $s done $(date +%T)"
done
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
echo "front resumed $(date '+%T')"
for s in 0.15 0.5 1.5; do
  $PY .venv/bin/python scripts/emc_v2.py score --videos outputs/sub1_warp/videos --cam-dir front_left=$O/cam_s$s/seed0 \
    --cam-dir rear_right=$O/cam_s$s/seed0 --cam-dir front=outputs/front400/cam/seed0 --traj outputs/sub1_warp/trajectories.jsonl \
    --ids $SID --H 1.9 --json $O/emc_s$s.json --tag s$s 2>&1 | tail -4
done
echo "POSESCALE DONE $(date '+%F %T')"
