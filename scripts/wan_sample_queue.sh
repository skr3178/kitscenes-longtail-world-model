#!/bin/bash
# Queued Wan2.2 sample (user 1 Dec ~06:50: "queue up to run wan 2.2 model. i need to check a sample").
# Waits for step2_min.sh to finish, then Wan2.2-TI2V-5B (same recipe as wan6_0000903: full121, 30 steps, seed 0)
# on test scene 0000106 (overtake; one of our worst daytime front clips, sub1 ratio to bar 0.823), front camera first.
# Then rates the 6 clips and builds side-by-side views: our sub1 warp | Wan2.2, per camera.
set -e
cd "$(dirname "$0")/.."
SID=0000106; O=outputs/wan_sample_$SID; PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
echo "queued $(date '+%F %T'), waiting for step2_min"
# (step2_min already finished at 06:51:22; the old pgrep wait matched its own launcher shell)
echo "start $(date '+%F %T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/wan_scene.py \
  --parquet data/KITScenes-LongTail/data/test-00000-of-00001.parquet --sid $SID \
  --cameras front front_left front_right rear rear_left rear_right --seeds 0 --config full121 --steps 30 --out $O
echo "wan done $(date '+%F %T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O/seed0
mkdir -p $O/view
for c in front front_left front_right rear rear_left rear_right; do
  ffmpeg -loglevel error -y -i outputs/sub1_warp/videos/$SID/$c.mp4 -i $O/seed0/$SID/$c.mp4 \
    -filter_complex "[0]drawtext=text='ours (warp)':x=10:y=10:fontsize=28:fontcolor=yellow[a];[1]drawtext=text='Wan2.2':x=10:y=10:fontsize=28:fontcolor=yellow[b];[a][b]hstack" \
    -c:v libx264 -crf 18 -pix_fmt yuv420p $O/view/${SID}_${c}_ours_vs_wan.mp4
done
echo "WAN SAMPLE DONE $(date '+%F %T')"
