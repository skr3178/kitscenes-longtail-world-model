#!/bin/bash
# Merge HF rating results into the local ratings files. Usage: hf_rate_pull.sh TAG
# A key outputs/<x>/... goes to outputs/<x>/ratings.json.
cd "$(dirname "$0")/.."
TAG=$1
hfjob/hfx.sh download "${JOB_REPO:?set JOB_REPO to your HF dataset repo}" --repo-type dataset --include "rate/$TAG/ratings_*.json" --local-dir hfjob/rate/$TAG/dl > /dev/null
python3 - hfjob/rate/$TAG/dl/rate/$TAG hfjob/rate/$TAG/list.txt <<'PY'
import collections, json, sys
from pathlib import Path
d, want = Path(sys.argv[1]), [l for l in open(sys.argv[2]).read().split("\n") if l]
new = {}
for f in sorted(d.glob("ratings_*.json")):
    new.update(json.loads(f.read_text()))
by = collections.defaultdict(dict)
for k, v in new.items():
    by[k.split("/")[1]][k] = v
for x, kv in by.items():
    j = Path(f"outputs/{x}/ratings.json")
    res = json.loads(j.read_text()) if j.exists() else {}
    n0 = len(res); res.update(kv)
    j.write_text(json.dumps(res, indent=0))
    print(f"{j}: {n0} -> {len(res)}")
print(f"{len(new)} of {len(want)} clips of this tag rated")
PY
