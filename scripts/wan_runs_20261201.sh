#!/bin/bash
# 1 Dec GPU queue (user: sample, then "we need to check the others as well"):
#   1) Wan2.2 sample on 0000106, six cameras (wan_sample_queue.sh)
#   2) 14 dev scenes, front camera: FastWan (3-step) -> camera-path Wan2.2 on our sub1 path -> plain Wan2.2; rate; compare
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet
O=outputs/wan14; mkdir -p $O
echo "0000316 0000270 0000381 0000390 0000147 0000231 0000186 0000121 0000001 0000182 0000062 0000087 0000150 0000122" > $O/ids.txt
IDS=$(cat $O/ids.txt)
bash scripts/wan_sample_queue.sh >> logs/wan_sample_0000106.log 2>&1
echo "wan14 start $(date '+%F %T')"
t=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/wan_multi.py --parquet $P --sids $IDS --mode fast --out $O/fast
echo "fast $(( $(date +%s) - t )) s  $(date '+%T')"
t=$(date +%s)
for s in $IDS; do
  $PY .venv/bin/python scripts/make_camera_poses.py --parquet $P --sid $s --traj-jsonl outputs/sub1_warp/trajectories.jsonl --out $O/poses/$s
  systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/camctrl_scene.py --parquet $P --sid $s \
    --poses $O/poses/$s --cameras front --out $O/camctrl || echo "camctrl $s FAILED"
done
echo "camctrl $(( $(date +%s) - t )) s  $(date '+%T')"
t=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/wan_multi.py --parquet $P --sids $IDS --mode plain --out $O/plain
echo "plain $(( $(date +%s) - t )) s  $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O/fast $O/camctrl/seed0 $O/plain
$PY .venv/bin/python scripts/wan14_compare.py
echo "WAN14 DONE $(date '+%F %T')"
