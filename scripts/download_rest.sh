#!/bin/bash
# User 3 Dec: "download the other remaining datasets". val_future → NVMe (used now); everything else (~187 GB) → Seagate.
cd "$(dirname "$0")/.."
H="env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/hf"
R=KIT-MRT/KITScenes-LongTail
dl() { local dest=$1; shift; echo "start $* $(date +%T)"; for i in 1 2 3; do
  systemd-run --user --scope -q -p MemoryMax=8G $H download $R --repo-type dataset --local-dir $dest "$@" > /dev/null && break
  echo "retry $i $(date +%T)"; sleep 30; done; echo "done $* $(date +%T)"; df -h $dest | tail -1; }
dl data/KITScenes-LongTail --include "data/val_future-*"
S=${BULK_DIR:?set BULK_DIR to a disk with ~190 GB free}
dl $S --include "data/val_raw-*" --include "data/train_raw_few_shot-*"
dl $S --include "data/test_raw-*"
dl $S --include "data/train-*"
dl $S --include "data/train_future-*"
dl $S --include "data/train_raw-*"
echo "ALL DOWNLOADS DONE $(date '+%F %T')"
