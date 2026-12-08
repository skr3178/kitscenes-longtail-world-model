#!/bin/bash
# Step 2, minimal test on the 21 calibration scenes (126 clips): does CRF 18 and/or the gv3 upscaler lift our clips
# to the real footage's rating? Variants (all in outputs/step2_min/, sub1 and default scripts untouched):
#   V1 crf18      : re-render with make_submission.py defaults + --firm, --crf 18 (sub1 recipe except CRF)
#   V2 crf18_gv3  : realesr-general-x4v3 on V1, re-encoded at CRF 18
#   V3 sub1_gv3   : realesr-general-x4v3 on the uploaded sub1 clips, re-encoded at CRF 18 (no re-render)
# Then Q-Align ratings of V1–V3 into outputs/step2_min/ratings.json and the comparison (step2_min_compare.py).
# Run only when the GPU is free.
set -e
cd "$(dirname "$0")/.."
O=outputs/step2_min
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
mkdir -p $O
cut -f1 outputs/calib/scenes.tsv > $O/ids.txt
IDS=$(cat $O/ids.txt)
echo "start $(date '+%F %T')"
t=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=24G $PY .venv/bin/python -I scripts/make_submission.py $O/crf18 \
  data/KITScenes-LongTail/data/test-00000-of-00001.parquet --firm --crf 18 --ids $O/ids.txt --no-zip
echo "V1 render $(( $(date +%s) - t )) s"
mkdir -p $O/src_sub1
for s in $IDS; do ln -sfn ../../sub1_warp/videos/$s $O/src_sub1/$s; done
t=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=16G $PY .venv/bin/python scripts/esrgan_test.py --src $O/crf18/videos \
  --out $O/gv3_on_crf18 --ids $IDS --variants gv3 --crf 18
systemd-run --user --scope -q -p MemoryMax=16G $PY .venv/bin/python scripts/esrgan_test.py --src $O/src_sub1 \
  --out $O/gv3_on_sub1 --ids $IDS --variants gv3 --crf 18
echo "V2+V3 upscale $(( $(date +%s) - t )) s"
t=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json \
  $O/crf18/videos $O/gv3_on_crf18/gv3 $O/gv3_on_sub1/gv3
echo "rating $(( $(date +%s) - t )) s"
$PY .venv/bin/python -I scripts/step2_min_compare.py
echo "STEP2_MIN DONE $(date '+%F %T')"
