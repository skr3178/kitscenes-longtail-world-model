#!/bin/bash
# Side/rear cameras with camera-path Wan2.2 (user 2 Dec: "can you render the sides with Wan as a test?").
# 4 worst-side scenes of step2_min, 5 side/rear cams, seed 0, 20 steps, our sub1 path poses (front400/poses), + gv3, rated.
# Baseline = flat warp + gv3 (step2_min gv3_on_sub1). Pauses the front run while it runs.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet
O=outputs/sidewan; IDS=$(cat $O/ids.txt); CAMS="front_left front_right rear rear_left rear_right"
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/camctrl_multi.py --parquet $P --sids $IDS \
  --poses outputs/front400/poses --cameras $CAMS --steps 20 --out $O/cam || echo "camctrl FAILED"
systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src $O/cam/seed0 --out $O/cam_gv3 \
  --ids $IDS --cams $CAMS --variants gv3 --crf 18 || echo "gv3 FAILED"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
echo "front resumed $(date '+%T')"
echo "SIDEWAN DONE $(date '+%F %T')"
