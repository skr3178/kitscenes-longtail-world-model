"""Front pick from outputs/sub3 ratings: best of plain / auto / clahe per scene; warp fronts (fw_*) listed for the weak scenes."""
import json, collections
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
R = {}
for f in ("outputs/ref400/ratings.json", "outputs/sub3/ratings.json"):
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
V = ["front_plain", "front_auto", "front_clahe"]
FW = sorted(d.name for d in (ROOT / "outputs/sub3").iterdir() if d.name.startswith("fw_"))
rows = {}
for s in sorted(types):
    bar = kc[types[s]] * (R[f"outputs/ref400/hold/{s}/front.mp4"] + R[f"outputs/ref400/real/{s}/front.mp4"]) / 2
    c = {v: 100 * R[f"outputs/sub3/{v}/{s}/front.mp4"] / bar for v in V + FW if f"outputs/sub3/{v}/{s}/front.mp4" in R}
    rows[s] = c
m = lambda v: sum(r[v] for r in rows.values() if v in r) / sum(v in r for r in rows.values())
print("mean ratio:", {v: round(m(v), 2) for v in V})
for name, vs in (("plain", V[:1]), ("best of 3", V)):
    b = [max(r[v] for v in vs if v in r) for r in rows.values()]
    print(f"{name}: under bar {sum(x < 100 for x in b)}, front pts lost {sum(0.5 * max(0, 100 - x) for x in b):.2f}, min {min(b):.1f}")
print("winners:", collections.Counter(max((v for v in V if v in r), key=lambda v: r[v]) for r in rows.values()))
for s in ("0000082", "0000120"):
    print(s, {k: round(x, 1) for k, x in rows[s].items()})
print("lowest best-of-3:", sorted(((round(max(r[v] for v in V if v in r), 1), s) for s, r in rows.items()))[:8])
