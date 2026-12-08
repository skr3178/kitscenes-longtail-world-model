#!/bin/bash
# Entry point inside the HF job (image ghcr.io/astral-sh/uv:python3.11-bookworm). Args: <run-name> <shard i/n> [extra camctrl_job args]
set -e
RUN=$1; SHARD=$2; shift 2
REPO=${JOB_REPO:?}
cd /tmp
apt-get update -qq && apt-get install -y -qq ffmpeg git > /dev/null
uv pip install --system -q --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
uv pip install --system -q diffusers==0.43.0 transformers==5.23.0 accelerate==1.16.0 tokenizers==0.23.3 sentencepiece==0.2.3 \
  ftfy==6.3.1 safetensors==0.8.0 omegaconf==2.4.0 einops==0.8.2 numpy==2.4.6 pillow opencv-python-headless scipy tqdm \
  imageio av huggingface_hub==2.4.0 protobuf soundfile numba
git clone -q https://github.com/aigc-apps/VideoX-Fun.git && git -C VideoX-Fun checkout -q 98fffa9
hf download $REPO --repo-type dataset --include "code/*" --include "inputs/$RUN/*" --local-dir job > /dev/null
hf download ${MODEL_REPO:-alibaba-pai/Wan2.2-Fun-5B-Control-Camera} --local-dir model > /dev/null
echo "setup done $(date +%T)"
python job/code/camctrl_job.py --vxf VideoX-Fun --model model --inputs job/inputs/$RUN --manifest job/inputs/$RUN/manifest.jsonl \
  --out out --shard $SHARD --repo $REPO --repo-prefix outputs/$RUN/shard${SHARD/\//of} "$@"
