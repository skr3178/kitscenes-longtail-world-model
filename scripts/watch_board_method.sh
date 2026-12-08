#!/bin/bash
# Poll the World Modeling leaderboard until a row with Method == $1 appears (or $2 minutes pass); save the snapshot.
METHOD="${1:-lf018}"; MAXMIN="${2:-150}"
B=https://kit-mrt-kitscenes-longtail-challenge.hf.space/gradio_api
L="$(cd "$(dirname "$0")/.." && pwd)/challenge/leaderboard"
T=$(mktemp)
end=$(( $(date +%s) + MAXMIN * 60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  EID=$(curl -s -m 30 -X POST $B/call/refresh_leaderboard -H 'Content-Type: application/json' -d '{"data":[]}' | python3 -I -c "import json,sys;print(json.load(sys.stdin)['event_id'])" 2>/dev/null)
  if [ -n "$EID" ]; then
    curl -s -m 90 $B/call/refresh_leaderboard/$EID -o $T
    if python3 -I - "$METHOD" "$L" "$T" <<'PY'
import json, sys, csv, datetime
raw = open(sys.argv[3]).read()
line = [l for l in raw.splitlines() if l.startswith("data: ")][0][6:]
t = json.loads(line)[0]; h, d = t["headers"], t["data"]; I = {x: i for i, x in enumerate(h)}
hit = [r for r in d if str(r[I["Method"]]).strip().lower() == sys.argv[1].lower()]
if not hit: sys.exit(1)
stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
json.dump(t, open(f"{sys.argv[2]}/world_modeling_{stamp}.json", "w"), indent=1)
with open(f"{sys.argv[2]}/world_modeling_{stamp}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(h); w.writerows(d)
for r in hit: print("FOUND", dict(zip(h, r)))
pq = I["PQ"]; top = [r for r in d if abs(float(r[pq]) - 100) < 1e-9]
print("PQ-100 entries:", len(top))
for i, r in enumerate(d[:12]): print(i + 1, r[I["Method"]][:40], "|", r[I["Team"]], "|", r[pq], r[I["EMC × MMS"]] if "EMC × MMS" in I else "")
print("our rank:", [i + 1 for i, r in enumerate(d) if str(r[I["Method"]]).strip().lower() == sys.argv[1].lower()])
PY
    then exit 0; fi
  fi
  echo "$(date '+%T') not yet"
  sleep 180
done
echo "TIMEOUT after $MAXMIN min"
