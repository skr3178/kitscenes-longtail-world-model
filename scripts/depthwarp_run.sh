#!/bin/bash
# Depth warp test for the side/rear cameras (user 1 Dec: "we will do everything on this pc itself"). 21 step2_min scenes,
# our sub1 path at full speed, ss1 + ss2, CRF 18, then gv3; then pause the front run (PAUSE file), rate, resume.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
O=outputs/recipe/depthwarp
systemd-run --user --scope -q -p MemoryMax=20G $PY .venv/bin/python scripts/depth_warp_test.py --ids outputs/step2_min/ids.txt --out $O
for s in ss1 ss2; do
  systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src $O/$s/videos --out $O/${s}_gv3 \
    --ids $(cat outputs/step2_min/ids.txt) --variants gv3 --crf 18
done
n=$(ls $O/ss1_gv3/gv3/*/*.mp4 $O/ss2_gv3/gv3/*/*.mp4 2>/dev/null | wc -l)
if [ "$n" -lt 252 ]; then echo "only $n of 252 upscaled clips: NOT pausing the front run, stopping"; exit 1; fi
echo "render+gv3 done $(date '+%T'); pausing front run"
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/recipe/ratings.json $O
rm -f outputs/front400/PAUSE
echo "DEPTHWARP RUN DONE $(date '+%F %T') (front resumed)"
