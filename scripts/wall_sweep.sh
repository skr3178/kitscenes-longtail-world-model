#!/bin/bash
# Side wall sweep (3 Dec evening): w40 won the side bank (+1.8). Try wall 60 / 100 and w40 + sharpen 0.24 on the 21 step2_min scenes.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
win() { echo $(( $(date -d 'today 22:50' +%s) - $(date +%s) )); }
run() { local w=$(win); [ $w -gt 60 ] || { echo "SKIP (night) $*"; return; }; timeout $w systemd-run --user --scope -q -p MemoryMax=$1 "${@:2}"; }
S="$PY .venv/bin/python scripts/warp_gv3_single.py --ids outputs/step2_min/ids.txt --crf 18 --preset medium"
run 12G $S --out outputs/sidebank/w60 --wall 60 | tail -1
run 12G $S --out outputs/sidebank/w100 --wall 100 | tail -1
run 12G $S --out outputs/sidebank/w40sh24 --wall 40 --sharp 0.24 | tail -1
run 28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/sidebank/ratings.json outputs/sidebank | tail -1
$PY .venv/bin/python scripts/pq100_summary.py | sed -n '/Sides/,$p'
echo "WALL SWEEP DONE $(date +%T)"
