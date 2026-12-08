#!/bin/bash
# Entry point of a rating job (image ghcr.io/astral-sh/uv:python3.11-bookworm). Args: <tag> <shard i/n>
# Clips come as tar files in the dataset repo under rate/<tag>/ (paths inside = paths relative to the project root);
# the result goes back as rate/<tag>/ratings_<i>of<n>.json (also every 4 minutes while running).
set -e
TAG=$1; SHARD=$2
REPO=${JOB_REPO:?}
HF="uvx --from huggingface_hub==2.4.0 hf"
cd /tmp
uv venv -q /tmp/venv --python 3.11
uv pip install -q --python /tmp/venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
uv pip install -q --python /tmp/venv/bin/python transformers==4.36.1 accelerate==1.16.0 av==18.1.1 pillow==13.0.0 sentencepiece==0.2.3 \
  numpy==1.26.4 icecream==2.2.0 tokenizers==0.15.2 huggingface_hub==0.36.2 safetensors==0.8.0 protobuf==7.36.2
for try in 1 2 3 4 5 6; do   # a tar fetched right after its upload can come back short: retry
  $HF download $REPO --repo-type dataset --include "code/rate_videos_job.py" --include "rate/$TAG/*.tar" --local-dir job > /dev/null 2>/tmp/dl.err && break
  tail -1 /tmp/dl.err; rm -rf job/rate; sleep 30
done
$HF download q-future/one-align --local-dir one-align > /dev/null
mkdir -p w && for t in job/rate/$TAG/*.tar; do tar -xf $t -C w; done
echo "setup done $(date +%T), $(find w -name '*.mp4' | wc -l) clips"
N=ratings_${SHARD/\//of}.json
cd w
( while sleep 240; do [ -f $N ] && cp $N /tmp/up_$N && $HF upload $REPO /tmp/up_$N rate/$TAG/$N --repo-type dataset > /dev/null 2>&1; done ) &
BG=$!
/tmp/venv/bin/python /tmp/job/code/rate_videos_job.py /tmp/one-align $N $SHARD outputs 2>&1 | grep -v -i "warn" || true
kill $BG 2>/dev/null || true
$HF upload $REPO $N rate/$TAG/$N --repo-type dataset > /dev/null
echo "uploaded $N $(date +%T)"
