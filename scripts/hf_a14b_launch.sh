#!/bin/bash
# HF A14B test (3 Dec): 16 hardest scenes, seed 0, 30 steps, guidance 6.0, 2 H200 shards.
cd "$(dirname "$0")/.."
RUN=a14b_test; R=${JOB_REPO:?set JOB_REPO to your HF dataset repo, e.g. user/kitscenes-wan-job}
hfjob/hfx.sh upload $R hfjob/inputs/$RUN inputs/$RUN --repo-type dataset --commit-message "inputs $RUN" | tail -1
hfjob/hfx.sh upload $R hfjob/code code --repo-type dataset --commit-message "code: --arch a14b, MODEL_REPO" --exclude "*.5b_only" | tail -1
for i in 0 1; do
  hfjob/hfx.sh jobs run --flavor h200 --timeout 2h --secrets HF_TOKEN --env JOB_REPO=$R \
    --env MODEL_REPO=alibaba-pai/Wan2.2-Fun-A14B-Control-Camera -d ghcr.io/astral-sh/uv:python3.11-bookworm \
    bash -c "uvx --from huggingface_hub==2.4.0 hf download $R code/run.sh --repo-type dataset --local-dir /tmp/j >/dev/null && bash /tmp/j/code/run.sh $RUN $i/2 --arch a14b --steps 30 --guidance 6.0"
done
echo "LAUNCHED $(date +%T)"
