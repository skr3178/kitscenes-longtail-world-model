#!/bin/bash
# Submission #1: 3 render shards in parallel (MemoryMax 10G each), then final pass (paths + zip) and the page's checks.
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; P=data/KITScenes-LongTail/data/test-00000-of-00001.parquet; OUT=outputs/sub1_warp
export PYTHONNOUSERSITE=1; unset PYTHONPATH
echo "start $(date '+%F %T')"
for k in 0 1 2; do
  systemd-run --user --scope -q -p MemoryMax=10G $PY scripts/make_submission.py $OUT $P --firm --shard $k/3 > logs/sub1_shard$k.log 2>&1 &
done
wait
echo "shards done $(date '+%F %T')"; tail -n 2 logs/sub1_shard*.log
$PY scripts/make_submission.py $OUT $P --firm 2>&1 | tail -4
$PY -I scripts/official_validate.py $OUT
ls -la $OUT/videos.zip $OUT/trajectories.jsonl; ls $OUT/videos | wc -l
echo "end $(date '+%F %T')"
