#!/bin/bash
# Pull the a14b_f2 fronts, gv3-upscale them (CRF 18). Rating is started separately (one rater at a time).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
D=outputs/hfrun_a14b_f2
bash scripts/hf_pull.sh a14b_f2
for S in $D/seed*; do [ -d $S ] || continue; k=$(basename $S)
  ids=$(for x in $S/*/front.mp4; do s=$(basename $(dirname $x)); [ -f $D/gv3_$k/gv3/$s/front.mp4 ] || echo $s; done | tr '\n' ' ')
  [ -n "${ids// }" ] && systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py \
    --src $S --out $D/gv3_$k --ids $ids --cams front --variants gv3 --crf 18 2>&1 | grep -E "DONE|Error"
done
echo "A14B_F2 GV3 $(ls $D/gv3_seed*/gv3/*/front.mp4 2>/dev/null | wc -l) clips $(date +%T)"
