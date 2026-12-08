"""Front choice for the next package (4 Dec): highest q per scene over every rated front source (all gv3 + CRF 18).
Ratio shown against the per-category board bar (outputs/sub2/k_cat.json, ref = mean(hold, real past)).
Writes outputs/front_best/best2.csv (sid, source, q, ratio, path) and prints what changes against best.csv (submission #2)."""
import csv, json
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
Q = {}
for f in ("outputs/ref400/ratings.json", "outputs/front400/gv3_ratings.json", "outputs/hfrun_fronts1/ratings.json",
          "outputs/hfrun_a14b_test/ratings.json", "outputs/hfrun_a14b_f2/ratings.json"):
    p = ROOT / f
    if p.exists():
        Q.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads(p.read_text()).items()})
SRC = {"5b_s0_local": "outputs/front400/gv3/gv3/{s}/front.mp4",
       "5b_s0_hf": "outputs/hfrun_fronts1/gv3_seed0/gv3/{s}/front.mp4",
       "5b_s1_hf": "outputs/hfrun_fronts1/gv3_seed1/gv3/{s}/front.mp4",
       "a14b_s0": "outputs/hfrun_a14b_test/gv3_seed0/gv3/{s}/front.mp4",
       "a14b_f2_s0": "outputs/hfrun_a14b_f2/gv3_seed0/gv3/{s}/front.mp4",
       "a14b_f2_s1": "outputs/hfrun_a14b_f2/gv3_seed1/gv3/{s}/front.mp4"}
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
old = {r["sid"]: r for r in csv.DictReader(open(ROOT / "outputs/front_best/best.csv"))}
rows, ch = [], []
for s in sorted(types):
    bar = kc[types[s]] * (Q[f"outputs/ref400/hold/{s}/front.mp4"] + Q[f"outputs/ref400/real/{s}/front.mp4"]) / 2
    c = {n: Q[p.format(s=s)] for n, p in SRC.items() if p.format(s=s) in Q}
    n = max(c, key=c.get)
    rows.append((s, n, c[n], 100 * c[n] / bar, SRC[n].format(s=s)))
    o = old[s]["path"]
    if o != rows[-1][4]:
        ch.append((s, old[s]["source"], 100 * Q[o] / bar, n, rows[-1][3]))
lost = lambda v: sum(max(0, 100 - x) * 0.5 for x in v)
print(f"fronts: {len(rows)} scenes; under bar {sum(r[3] < 100 for r in rows)}; scene points lost {lost([r[3] for r in rows]):.2f}")
print(f"changed against submission #2: {len(ch)}")
for s, a, x, b, y in ch:
    print(f"  {s} {a} {x:.2f} -> {b} {y:.2f}")
for s, n, q, r, p in sorted(rows, key=lambda t: t[3])[:12]:
    print(f"  worst {s} {types[s][:12]:12s} {n} {r:.2f}")
(ROOT / "outputs/front_best/best2.csv").write_text("sid,source,q,ratio,path\n" + "".join(
    f"{s},{n},{q:.4f},{r:.2f},{p}\n" for s, n, q, r, p in rows))
