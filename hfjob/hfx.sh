#!/bin/bash
# Run the Hugging Face CLI (`hf`) from the repo root, with HF_TOKEN taken from the environment.
# Hugging Face Jobs need a token with job permissions and an account with credit or a payment method.
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?export HF_TOKEN first}"
hf "$@" 2>&1 | grep -v Hint | sed -E 's/hf_[A-Za-z0-9]+/hf_***/g'
