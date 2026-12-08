#!/bin/bash
# HF run a14b_f3 (4 Dec 02:30): A14B, more seeds for the two fronts still under the bar after a14b_f2
# (0000082 seeds 2-5, 0000120 seeds 2-3). One H200 shard, 30 steps, guidance 6.
cd "$(dirname "$0")/.."
RUN=a14b_f3; R=${JOB_REPO:?set JOB_REPO to your HF dataset repo, e.g. user/kitscenes-wan-job}
systemd-run --user --scope -q -p MemoryMax=16G env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/make_hfjob_inputs.py \
  --run $RUN --clips-file outputs/hfrun_$RUN/clips.txt --poses outputs/front400/poses | tail -1
hfjob/hfx.sh upload $R hfjob/inputs/$RUN inputs/$RUN --repo-type dataset --commit-message "inputs $RUN" | tail -1
hfjob/hfx.sh jobs run --flavor h200 --timeout 90m --secrets HF_TOKEN --env JOB_REPO=$R \
  --env MODEL_REPO=alibaba-pai/Wan2.2-Fun-A14B-Control-Camera -d ghcr.io/astral-sh/uv:python3.11-bookworm \
  bash -c "uvx --from huggingface_hub==2.4.0 hf download $R code/run.sh --repo-type dataset --local-dir /tmp/j >/dev/null && bash /tmp/j/code/run.sh $RUN 0/1 --arch a14b --steps 30 --guidance 6.0" | grep -E "^id="
echo "LAUNCHED $(date +%T)"
