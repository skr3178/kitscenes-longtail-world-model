#!/bin/bash
# PQ-100 local tests (3 Dec): gv3 on all seed-0 fronts, side variant bank on the 21 step2_min scenes, rate, summarise,
# then resume the front400 loop. Every GPU step stops by 22:50 (night suspend 23:00); all steps are resumable.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
win() { echo $(( $(date -d 'today 22:50' +%s) - $(date +%s) )); }
run() { local w=$(win); [ $w -gt 60 ] || { echo "SKIP (night) $*"; return; }; timeout $w systemd-run --user --scope -q -p MemoryMax=$1 "${@:2}"; }
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "GPU free $(date '+%T')"
IDS=$(ls outputs/front400/cam/seed0 | tr '\n' ' ')
run 8G $PY .venv/bin/python scripts/esrgan_test.py --src outputs/front400/cam/seed0 --out outputs/front400/gv3 --ids $IDS \
  --cams front --variants gv3 --crf 18 | tail -2
echo "fronts gv3 $(ls outputs/front400/gv3/gv3/*/front.mp4 | wc -l) $(date '+%T')"
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/step2_min/ids.txt --crf 18 --preset medium"
run 12G $S --out outputs/sidebank/sh24 --sharp 0.24 | tail -1
run 12G $S --out outputs/sidebank/sh40 --sharp 0.40 | tail -1
run 12G $S --out outputs/sidebank/g19 --ground 1.9 | tail -1
run 12G $S --out outputs/sidebank/g30 --ground 3.0 | tail -1
run 12G $S --out outputs/sidebank/w40 --wall 40 | tail -1
echo "sides rendered $(date '+%T')"
run 28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/front400/gv3_ratings.json outputs/front400/gv3 | tail -1
run 28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/sidebank/ratings.json outputs/sidebank | tail -1
$PY .venv/bin/python scripts/pq100_summary.py > /dev/null; echo "SUMMARY written $(date '+%T')"
run 12G $S --out outputs/sidebank/x4p --up x4p | tail -1
run 28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/sidebank/ratings.json outputs/sidebank | tail -1
$PY .venv/bin/python scripts/pq100_summary.py > /dev/null
rm -f outputs/front400/PAUSE
nohup bash scripts/front400_run2.sh >> logs/front400.log 2>&1 &
echo "PQ100 LOCAL DONE, front400 loop resumed $(date '+%T')"
