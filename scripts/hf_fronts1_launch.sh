#!/bin/bash
# HF run "fronts1" (user go 3 Dec): 53 missing seed-0 fronts + seed 1 for all 400 fronts (worst first), 4 H200 shards, 20 steps.
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
RUN=fronts1; R=${JOB_REPO:?set JOB_REPO to your HF dataset repo, e.g. user/kitscenes-wan-job}
systemd-run --user --scope -q -p MemoryMax=16G $PY .venv/bin/python scripts/make_hfjob_inputs.py --run $RUN \
  --clips-file outputs/hfrun_fronts1/clips.txt --poses outputs/front400/poses | tail -2
echo "inputs: $(ls hfjob/inputs/$RUN/start | wc -l) start images, $(wc -l < hfjob/inputs/$RUN/manifest.jsonl) manifest lines"
hfjob/hfx.sh upload $R hfjob/inputs/$RUN inputs/$RUN --repo-type dataset --commit-message "inputs $RUN" | tail -1
hfjob/hfx.sh upload $R hfjob/code code --repo-type dataset --commit-message "code" | tail -1
for i in 0 1 2 3; do
  hfjob/hfx.sh jobs run --flavor h200 --timeout 3h --secrets HF_TOKEN --env JOB_REPO=$R -d ghcr.io/astral-sh/uv:python3.11-bookworm \
    bash -c "uvx --from huggingface_hub==2.4.0 hf download $R code/run.sh --repo-type dataset --local-dir /tmp/j >/dev/null && bash /tmp/j/code/run.sh $RUN $i/4 --steps 20"
done
echo "LAUNCHED $(date +%T)"
