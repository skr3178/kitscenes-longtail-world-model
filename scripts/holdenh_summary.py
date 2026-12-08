"""Held-frame enhancer sweep (rain + snow, static clips): mean q and ratio against the per-category bar, per variant."""
import json
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
R = {}
for f in ("outputs/ref400/ratings.json", "outputs/holdenh/ratings.json"):
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
V = sorted(d.name for d in (ROOT / "outputs/holdenh").iterdir() if d.is_dir())
keys = {v: {tuple(k.split("/")[3:5]) for k in R if k.startswith(f"outputs/holdenh/{v}/")} for v in V}
bar = lambda s, c: kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{c}"] + R[f"outputs/ref400/real/{s}/{c}"]) / 2
print("variant      clips  ratio (g on same clips)  at bar (g)  pts lost (g) | rain ratio (at bar)  snow ratio (at bar)")
rows = []
for v in V:
    common = keys[v] & keys.get("g", set())
    if not common:
        continue
    r = {k: 100 * R[f"outputs/holdenh/{v}/{k[0]}/{k[1]}"] / bar(*k) for k in common}
    g = {k: 100 * R[f"outputs/holdenh/g/{k[0]}/{k[1]}"] / bar(*k) for k in common}
    m = lambda d: sum(d.values()) / len(d)
    part = lambda t: [x for k, x in r.items() if types[k[0]].startswith(t)]
    rn, sn = part("heavy"), part("snow")
    lost = lambda d: sum(max(0, 100 - x) * 0.1 for x in d.values())
    rows.append((m(r) - m(g), f"{v:11s} {len(r):4d}   {m(r):6.2f} ({m(g):6.2f})   {sum(x >= 100 for x in r.values()):4d} ({sum(x >= 100 for x in g.values())})   "
                 f"{lost(r):5.1f} ({lost(g):.1f}) | {sum(rn)/max(1,len(rn)):6.2f} ({sum(x >= 100 for x in rn)}/{len(rn)})"
                 f"      {sum(sn)/max(1,len(sn)):6.2f} ({sum(x >= 100 for x in sn)}/{len(sn)})"))
for _, l in sorted(rows, reverse=True):
    print(l)
