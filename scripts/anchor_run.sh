#!/bin/bash
# Photometric anchoring test on side/rear cameras: warp+gv3 (21 step2_min scenes) and Wan+gv3 (4 sidewan scenes).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python"
O=outputs/anchor; SIDE="front_left front_right rear rear_left rear_right"
$PY scripts/anchor_clips.py --src outputs/step2_min/gv3_on_sub1/gv3 --out $O/warp_a08_s03 --ids-file outputs/step2_min/ids.txt --cams $SIDE --alpha 0.8 --sharp 0.3 &
$PY scripts/anchor_clips.py --src outputs/step2_min/gv3_on_sub1/gv3 --out $O/warp_a08_s0 --ids-file outputs/step2_min/ids.txt --cams $SIDE --alpha 0.8 --sharp 0 &
$PY scripts/anchor_clips.py --src outputs/step2_min/gv3_on_sub1/gv3 --out $O/warp_a0_s03 --ids-file outputs/step2_min/ids.txt --cams $SIDE --alpha 0 --sharp 0.3 &
$PY scripts/anchor_clips.py --src outputs/sidewan/cam_gv3/gv3 --out $O/wan_a08_s03 --ids-file outputs/sidewan/ids.txt --cams $SIDE --alpha 0.8 --sharp 0.3 &
wait
echo "anchoring done $(date +%T)"
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
echo "ANCHOR RUN DONE $(date '+%T')"
