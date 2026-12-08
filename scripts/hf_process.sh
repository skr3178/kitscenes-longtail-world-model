#!/bin/bash
# Every 10 min: pull HF clips (fronts1, a14b_test), gv3-upscale new ones (small GPU footprint, safe next to the local tests);
# rate only once pq100_local.sh has finished (two raters do not fit in 24 GB). Stops GPU work by 22:50. Ends when all
# HF jobs are finished and everything is rated.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
RUNS="fronts1 a14b_test"
while true; do
  h=$(date +%-H); m=$(date +%-M)
  if [ $h -ge 23 ] || [ $h -lt 8 ] || { [ $h -eq 22 ] && [ $m -ge 50 ]; }; then sleep 300; continue; fi
  active=$(hfjob/hfx.sh jobs ps 2>/dev/null | grep -cE "run.sh (fronts1|a14b_test)")
  bash scripts/hf_pull.sh $RUNS
  for RUN in $RUNS; do D=outputs/hfrun_$RUN
    for S in $D/seed*; do [ -d $S ] || continue; k=$(basename $S)
      ids=$(for x in $S/*/front.mp4; do s=$(basename $(dirname $x)); [ -f $D/gv3_$k/gv3/$s/front.mp4 ] || echo $s; done | tr '\n' ' ')
      [ -n "${ids// }" ] && systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py \
        --src $S --out $D/gv3_$k --ids $ids --cams front --variants gv3 --crf 18 2>&1 | grep -E "DONE|rror"
    done
  done
  if grep -q "PQ100 LOCAL DONE" logs/pq100_local.log && ! pgrep -f "scripts/rate_videos.py" > /dev/null; then
    for RUN in $RUNS; do D=outputs/hfrun_$RUN
      ls -d $D/gv3_seed* >/dev/null 2>&1 && systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python \
        scripts/rate_videos.py $D/ratings.json $D/gv3_seed* 2>&1 | grep -E "videos|RATING DONE|rror"
    done
    $PY .venv/bin/python scripts/hf_compare.py 2>&1 | tail -30
    rated=1
  else rated=0; fi
  if [ "$active" -eq 0 ] && [ "$rated" -eq 1 ]; then echo "HF PROCESS DONE $(date +%T)"; break; fi
  sleep 600
done
