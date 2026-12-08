#!/bin/bash
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
O=outputs/hfsmoke
$PY .venv/bin/python scripts/esrgan_test.py --src $O/seed0 --out $O/gv3 --ids 0000005 --cams front_left rear rear_right --variants gv3 --crf 18 || echo "gv3 FAILED"
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
echo "HFSMOKE RATE DONE $(date '+%T')"
