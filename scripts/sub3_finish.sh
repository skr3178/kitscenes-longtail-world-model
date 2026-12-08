#!/bin/bash
# Overnight tail (4 Dec): stage 3 now; when the full inf render and its maps are complete: round r4 (rates the rest,
# stage 2 for new short clips), stage 3, round r5 (rates those), stage 3 again, round r6, then the chooser at 0/20/40/60 frozen.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
bash scripts/sub3_stage3.sh | tail -1
until grep -q "LEVELS LOOP DONE" logs/sub3_levels_loop.log; do sleep 30; done
echo "inf + maps complete $(date +%T)"
for r in r4 r5 r6; do
  bash scripts/sub3_round.sh $r 2 2>&1 | sed -E 's/hf_[A-Za-z0-9]{20,}/hf_***/g' | grep -E "clips to rate|rated|scenes \||scenes rated|STAGE2|ROUND"
  bash scripts/sub3_stage3.sh | tail -1
done
bash scripts/hf_rate.sh r7 1 outputs/sub3 2>&1 | grep -E "clips to rate|LAUNCHED"
sleep 200; until [ "$(bash hfjob/hfx.sh jobs ps 2>/dev/null | grep -c "rate_job.sh r7 ")" -eq 0 ]; do sleep 30; done
bash scripts/hf_rate_pull.sh r7 | tail -1
for n in 0 20 40 60; do echo "--frozen $n"; $PY .venv/bin/python scripts/sub3_choose2.py --no-write --quiet --frozen $n; done
echo "FINISH DONE $(date +%T)"
