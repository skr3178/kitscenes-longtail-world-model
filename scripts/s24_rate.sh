#!/bin/bash
# Rate the s24 variants and the held-frame enhancer sweep, one rater at a time, once the two inf renders are done.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
while kill -0 2964625 2>/dev/null || kill -0 2964626 2>/dev/null; do sleep 10; done
echo "inf done $(date +%T)"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/s24/ratings.json outputs/s24 2>&1 | tail -1
$PY .venv/bin/python scripts/s24_summary.py
echo "S24 RATED $(date +%T)"
systemd-run --user --scope -q -p MemoryMax=28G $PY .venv_rater/bin/python scripts/rate_videos.py outputs/holdenh/ratings.json outputs/holdenh 2>&1 | tail -1
echo "HOLDENH RATED $(date +%T)"
