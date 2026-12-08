#!/bin/bash
# One overnight round: cloud-rate every unrated clip in outputs/sub3 (and s24 leftovers), merge, list the clips still
# short, build stage-2 candidates for them, print the local picture. Usage: sub3_round.sh TAG [NSHARDS]
cd "$(dirname "$0")/.."
exec 9> logs/sub3_round.lock; flock -n 9 || { echo "another sub3_round is running, exit"; exit 1; }
TAG=$1; NS=${2:-2}
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
bash scripts/hf_rate.sh $TAG $NS outputs/sub3 outputs/s24 2>&1 | sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***/g' | grep -E "clips to rate|bytes tar|^id=|LAUNCHED"
sleep 200
until [ "$(bash hfjob/hfx.sh jobs ps 2>/dev/null | grep -c "rate_job.sh $TAG ")" -eq 0 ]; do sleep 30; done
bash hfjob/hfx.sh jobs ps -a 2>/dev/null | grep "rate_job.sh $TAG " | awk -F'\t' '{print $1, $(NF-1), $NF}'
bash scripts/hf_rate_pull.sh $TAG | tail -3
echo "rated $(date +%T)"
$PY .venv/bin/python scripts/sub3_choose2.py --no-write --quiet
$PY .venv/bin/python scripts/sub3_choose2.py --no-write --quiet --frozen 90
$PY .venv/bin/python scripts/sub3_short.py
bash scripts/sub3_stage2.sh | tail -1
echo "ROUND $TAG DONE $(date +%T) inf $(find outputs/sub3/inf -name '*.mp4' | wc -l)"
