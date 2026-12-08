#!/bin/bash
# HF run a14b_f2 (4 Dec): A14B, two seeds, for the 17 fronts under the board-fitted bar. 3 H200 shards, 30 steps, guidance 6.
cd "$(dirname "$0")/.."
RUN=a14b_f2; R=${JOB_REPO:?set JOB_REPO to your HF dataset repo, e.g. user/kitscenes-wan-job}
systemd-run --user --scope -q -p MemoryMax=16G env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/make_hfjob_inputs.py \
  --run $RUN --clips-file outputs/hfrun_$RUN/clips.txt --poses outputs/front400/poses | tail -1
hfjob/hfx.sh upload $R hfjob/inputs/$RUN inputs/$RUN --repo-type dataset --commit-message "inputs $RUN" | tail -1
for i in 0 1 2; do
  hfjob/hfx.sh jobs run --flavor h200 --timeout 2h --secrets HF_TOKEN --env JOB_REPO=$R \
    --env MODEL_REPO=alibaba-pai/Wan2.2-Fun-A14B-Control-Camera -d ghcr.io/astral-sh/uv:python3.11-bookworm \
    bash -c "uvx --from huggingface_hub==2.4.0 hf download $R code/run.sh --repo-type dataset --local-dir /tmp/j >/dev/null && bash /tmp/j/code/run.sh $RUN $i/3 --arch a14b --steps 30 --guidance 6.0" | grep -E "^id="
done
echo "LAUNCHED $(date +%T)"
