#!/bin/bash
# Rate clips on HF GPUs. Usage: hf_rate.sh TAG NSHARDS DIR [DIR ...]
# Packs every *.mp4 under the DIRs that has no local rating yet (links followed) into one tar, uploads it to
# rate/TAG/clips.tar in the job repo and starts NSHARDS H200 jobs. Results: scripts/hf_rate_pull.sh TAG JSON.
cd "$(dirname "$0")/.."
TAG=$1; NS=$2; shift 2
R=${JOB_REPO:?set JOB_REPO to your HF dataset repo, e.g. user/kitscenes-wan-job}
mkdir -p hfjob/rate/$TAG
python3 - hfjob/rate/$TAG/list.txt "$@" <<'PY'
import json, sys
from pathlib import Path
lst, dirs = sys.argv[1], sys.argv[2:]
K = set()
for known in list(Path("outputs").glob("*/ratings.json")) + [Path("outputs/hf_ratings.json")]:
    if known.exists():
        K |= {k.split("kitscenes-longtail-challenge/")[-1] for k in json.load(open(known))}
for other in Path("hfjob/rate").glob("*/list.txt"):          # clips already sent in another tag
    if other != Path(lst):
        K |= set(other.read_text().split("\n"))
fs = sorted(str(p) for d in dirs for p in Path(d).rglob("*.mp4") if ".tmp" not in p.name and str(p) not in K)
open(lst, "w").write("\n".join(fs) + "\n")
print(len(fs), "clips to rate")
PY
tar -h -cf hfjob/rate/$TAG/clips.tar -T hfjob/rate/$TAG/list.txt
ls -la hfjob/rate/$TAG/clips.tar | awk '{print $5, "bytes tar"}'
hfjob/hfx.sh upload $R hfjob/code/rate_job.sh code/rate_job.sh --repo-type dataset --commit-message "rate job" | tail -1
hfjob/hfx.sh upload $R hfjob/code/rate_videos_job.py code/rate_videos_job.py --repo-type dataset --commit-message "rate job" | tail -1
hfjob/hfx.sh upload $R hfjob/rate/$TAG/clips.tar rate/$TAG/clips.tar --repo-type dataset --commit-message "clips $TAG" | tail -1
echo "uploaded $(date +%T)"
sleep 45
for i in $(seq 0 $((NS - 1))); do
  hfjob/hfx.sh jobs run --flavor h200 --timeout 90m --secrets HF_TOKEN --env JOB_REPO=$R -d ghcr.io/astral-sh/uv:python3.11-bookworm \
    bash -c "uvx --from huggingface_hub==2.4.0 hf download $R code/rate_job.sh --repo-type dataset --local-dir /tmp/j >/dev/null && bash /tmp/j/code/rate_job.sh $TAG $i/$NS" | grep -E "^id="
done
echo "LAUNCHED $TAG $(date +%T)"
