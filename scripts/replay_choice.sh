#!/bin/bash
# Replay the final per-clip choice of lf020 from the released ratings: no GPU and no video clips needed, only the
# dataset's test parquet (data/KITScenes-LongTail/data/test-00000-of-00001.parquet).
# Copies results/ into outputs/ (never overwrites), recreates the candidate family folders the chooser lists, runs the
# final chooser with lf020's options and compares the result with lf020's choice.csv.
# Usage: scripts/replay_choice.sh   (PYTHON=... to pick the interpreter)
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p outputs
cp -rn results/. outputs/
while read -r d; do mkdir -p "outputs/sub3/$d"; done < results/sub3_families.txt
$PY scripts/sub4h_choose2.py --lo 101 --ms 1.5 --fronts-same --pa-only --out outputs/replay_lf020
$PY - <<'EOF'
import csv
a = {(r["sid"], r["cam"]): r["path"] for r in csv.DictReader(open("results/sub4h5e/choice.csv"))}
b = {(r["sid"], r["cam"]): r["path"] for r in csv.DictReader(open("outputs/replay_lf020/choice.csv"))}
d = [k for k in a if a[k] != b.get(k)]
print(f"{len(b)} clips chosen; {len(d)} differ from lf020's choice.csv")
EOF
