#!/bin/bash
# Poll the World Modeling leaderboard until an entry for TEAM appears (or MAXMIN minutes pass); save the snapshot.
TEAM="${1:-Lucifer AI}"; MAXMIN="${2:-75}"
B=https://kit-mrt-kitscenes-longtail-challenge.hf.space/gradio_api
L="$(cd "$(dirname "$0")/.." && pwd)/challenge/leaderboard"
end=$(( $(date +%s) + MAXMIN * 60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  EID=$(curl -s -m 30 -X POST $B/call/refresh_leaderboard -H 'Content-Type: application/json' -d '{"data":[]}' | python3 -I -c "import json,sys;print(json.load(sys.stdin)['event_id'])" 2>/dev/null)
  if [ -n "$EID" ]; then
    curl -s -m 90 $B/call/refresh_leaderboard/$EID -o /tmp/claude-1000/wm_poll.txt
    if python3 -I - "$TEAM" "$L" <<'PY'
import json, sys, csv, datetime
raw = open("/tmp/claude-1000/wm_poll.txt").read()
line = [l for l in raw.splitlines() if l.startswith("data: ")][0][6:]
t = json.loads(line)[0]; h, d = t["headers"], t["data"]; I = {x: i for i, x in enumerate(h)}
hit = [r for r in d if r[I["Team"]].strip().lower() == sys.argv[1].lower()]
if not hit: sys.exit(1)
stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
json.dump(t, open(f"{sys.argv[2]}/world_modeling_{stamp}.json", "w"), indent=1)
with open(f"{sys.argv[2]}/world_modeling_{stamp}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(h); w.writerows(d)
for r in hit: print("FOUND", dict(zip(h, r)))
PY
    then exit 0; fi
  fi
  echo "$(date '+%T') not yet"
  sleep 120
done
echo "TIMEOUT after $MAXMIN min"
