#!/bin/bash
# Follow-up to sidewan_run.sh: own-car paste on the Wan side clips (+gv3), rated (front run paused for ~5 min).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
O=outputs/sidewan; IDS=$(cat $O/ids.txt)
until grep -q "SIDEWAN DONE" logs/sidewan.log; do sleep 20; done
$PY .venv/bin/python scripts/paste_own.py --src $O/cam_gv3/gv3 --out $O/cam_gv3_paste --ids $IDS || echo "paste FAILED"
touch outputs/front400/PAUSE
while pgrep -f "scripts/camctrl_multi.py" > /dev/null; do sleep 10; done
echo "front paused $(date '+%T')"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py $O/ratings.json $O
rm -f outputs/front400/PAUSE
echo "front resumed $(date '+%T')"
echo "SIDEWAN PASTE DONE $(date '+%F %T')"
