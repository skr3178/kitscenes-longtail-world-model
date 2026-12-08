#!/bin/bash
# Speed levers for camera-path Wan2.2 (user 1 Dec: "can we test these 2"): 20 steps; TeaCache 0.10; both. 6 recipe scenes,
# front, seed 0, + gv3, rated; baseline = cam s0 (30 steps, wan14). Runs after the depth-warp rating; pauses the front run.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet
O=outputs/recipe; IDS=$(cat $O/ids.txt)
echo "waiting for the depth-warp run $(date '+%T')"
until grep -q -E "DEPTHWARP RUN DONE|NOT pausing" logs/depthwarp.log; do sleep 15; done
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
gen() { local name=$1; shift; local t=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/camctrl_multi.py --parquet $P --sids $IDS \
    --poses outputs/wan14/poses --cameras front --out $O/$name "$@" || echo "$name FAILED"
  systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src $O/$name/seed0 --out $O/${name}_gv3 \
    --ids $IDS --cams front --variants gv3 --crf 18 || echo "$name gv3 FAILED"
  echo "$name done $(( $(date +%s) - t )) s $(date '+%T')"; }
gen T20 --steps 20
gen TC10 --teacache 0.10
gen T20TC10 --steps 20 --teacache 0.10
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
echo "front resumed $(date '+%T')"
$PY .venv/bin/python scripts/recipe_compare.py > /dev/null
echo "SPEED TEST DONE $(date '+%F %T')"
