#!/bin/bash
# PQ-100 recipe search (user 1 Dec: "any sampler that can give us 100 pq first"). Starts when logs/wan14.log says WAN14 DONE.
# 6 hardest dev scenes, front camera, camera-path Wan2.2 on our sub1 path. Each setting + gv3 upscale, rated right after.
#   S3 quality prompt | S2 1152x736 | S1 seeds 1,2 (best-of-3 with seed 0 from wan14) | S4 50 steps
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet
O=outputs/recipe; mkdir -p $O
IDS="0000316 0000381 0000147 0000186 0000001 0000062"; echo $IDS > $O/ids.txt
Q="High quality, 4K, crisp focus, highly detailed, professional photography."
echo "waiting for WAN14 DONE $(date '+%T')"
until grep -q "WAN14 DONE" logs/wan14.log; do sleep 30; done
echo "start $(date '+%F %T')"
rate() {  # rate everything new under outputs/recipe + wan_gv3 (rate_videos skips already-rated paths if it supports it; cheap anyway)
  systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O outputs/wan_gv3
  echo "rated $1 $(date '+%T')"
}
gen() {  # name, extra args
  local name=$1; shift; local t=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=28G $PY .venv/bin/python scripts/camctrl_multi.py --parquet $P --sids $IDS \
    --poses outputs/wan14/poses --cameras front --out $O/$name "$@" || echo "$name FAILED"
  local seeddir=$(ls -d $O/$name/seed* | head -1)
  systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src $seeddir --out $O/${name}_gv3 \
    --ids $IDS --cams front --variants gv3 --crf 18 || echo "$name gv3 FAILED"
  echo "$name done $(( $(date +%s) - t )) s $(date '+%T')"
}
# gv3 on all wan14 front clips (plain + camctrl; camctrl ones done at 08:27 are skipped by name only if identical -> just redo, ~1 min)
systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src outputs/wan14/plain \
  --out outputs/wan_gv3/plain --ids $(cat outputs/wan14/ids.txt) --cams front --variants gv3 --crf 18
systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src outputs/wan14/camctrl/seed0 \
  --out outputs/wan_gv3/camctrl --ids $(cat outputs/wan14/ids.txt) --cams front --variants gv3 --crf 18
rate wan_gv3
gen S3_prompt --prompt-extra "$Q"; rate S3
gen S2_1152 --size 1152x736; rate S2
gen S1_seed1 --seed 1; gen S1_seed2 --seed 2; rate S1
gen S4_50steps --steps 50; rate S4
$PY .venv/bin/python scripts/recipe_compare.py
echo "RECIPE SEARCH DONE $(date '+%F %T')"
