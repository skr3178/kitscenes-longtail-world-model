#!/usr/bin/env bash
# Create/refresh the project venv for Wan2.2-TI2V-5B video generation (Blackwell GPU -> CUDA 12.8 PyTorch).
# Re-runnable: uv skips packages that are already installed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export UV_HTTP_TIMEOUT=900          # pypi.nvidia.com timed out at the default on 2026-11-19
export VIRTUAL_ENV="$ROOT/.venv"

[ -x .venv/bin/python ] || uv venv --python 3.11 .venv

echo "[$(date '+%T')] torch (cu128)"
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "[$(date '+%T')] generation + data stack"
uv pip install diffusers transformers accelerate ftfy sentencepiece protobuf \
  imageio imageio-ffmpeg av pyarrow pandas pillow numpy opencv-python-headless tqdm

mkdir -p env
uv pip freeze > env/requirements.lock
echo "[$(date '+%T')] installed; lock written to env/requirements.lock"

.venv/bin/python -I scripts/check_env.py
