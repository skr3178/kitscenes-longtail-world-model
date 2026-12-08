#!/bin/bash
# Pull finished clips of HF runs into outputs/hfrun_<run>/repo (keeps the repo layout: outputs/<run>/shard<i>of<n>/seed<k>/<sid>/<cam>.mp4),
# then link them into flat folders outputs/hfrun_<run>/seed<k>/<sid>/<cam>.mp4 for the gv3/rating scripts.
cd "$(dirname "$0")/.."
R=${JOB_REPO:?set JOB_REPO to your HF dataset repo, e.g. user/kitscenes-wan-job}
for RUN in "$@"; do
  D=outputs/hfrun_$RUN
  hfjob/hfx.sh download $R --repo-type dataset --include "outputs/$RUN/*" --local-dir $D/repo > /dev/null
  for f in $D/repo/outputs/$RUN/shard*/seed*/*/*.mp4; do
    [ -f "$f" ] || continue
    rel=${f#$D/repo/outputs/$RUN/shard*/}; mkdir -p $D/$(dirname $rel); ln -sf "$(realpath $f)" $D/$rel
  done
  echo "$RUN: $(ls $D/seed*/*/*.mp4 2>/dev/null | wc -l) clips $(date +%T)"
done
