#!/usr/bin/env bash
# Download the full KITScenes-LongTail dataset (most useful splits first) and Wan2.2-TI2V-5B weights.
# Safe to re-run: hf download resumes and skips files that are already complete.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DS_DIR="$ROOT/data/KITScenes-LongTail"
MODEL_DIR="$ROOT/models/Wan2.2-TI2V-5B-Diffusers"
what="${1:-all}"

dl_dataset() {
  for pat in "README.md" "data/train_few_shot-*" "data/test-*" "data/val-*" "data/val_future-*" \
             "data/test_raw-*" "data/train-*" "data/train_future-*"; do
    echo "[$(date '+%F %T')] dataset: $pat"
    hf download KIT-MRT/KITScenes-LongTail --repo-type dataset --include "$pat" --local-dir "$DS_DIR" || echo "FAILED: $pat"
  done
  echo "[$(date '+%F %T')] dataset: final full pass (catches anything missed)"
  hf download KIT-MRT/KITScenes-LongTail --repo-type dataset --local-dir "$DS_DIR" && echo "DATASET DONE"
}
dl_model() {
  echo "[$(date '+%F %T')] model: Wan-AI/Wan2.2-TI2V-5B-Diffusers"
  hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir "$MODEL_DIR" && echo "MODEL DONE"
}
case "$what" in
  dataset) dl_dataset ;;
  model)   dl_model ;;
  all)     dl_model & dl_dataset; wait ;;
esac
