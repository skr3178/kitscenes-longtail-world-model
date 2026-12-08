"""s24 sample: side variants vs the per-category board bar (k_cat, ref = mean(hold, real)). Ratio = 100 q / (k ref).
Every variant is compared with the baseline (outputs/sub2/sides: wall 40, full speed, default GOP) on the clips it has."""
import json
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]
R = {}
for f in ("outputs/ref400/ratings.json", "outputs/sub2/side_ratings.json", "outputs/s24/ratings.json"):
    p = ROOT / f
    if p.exists():
        R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads(p.read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
ids = (ROOT / "outputs/s24/ids.txt").read_text().split()
bar = lambda s, c: kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{c}.mp4"] + R[f"outputs/ref400/real/{s}/{c}.mp4"]) / 2
rat = lambda d: {(s, c): 100 * R[f"{d}/{s}/{c}.mp4"] / bar(s, c) for s in ids for c in SIDE if f"{d}/{s}/{c}.mp4" in R}
base = rat("outputs/sub2/sides")
mean = lambda v: sum(v) / max(1, len(v))
lost = lambda c: sum(max(0, 100 - x) * 0.1 for x in c.values())
out = ["| variant | clips | mean ratio (base on same clips) | at bar (base) | scene pts lost (base) | Δ FL | Δ FR | Δ R | Δ RL | Δ RR | Δ rain |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
cols = {}
for d in sorted((ROOT / "outputs/s24").iterdir()):
    if not d.is_dir():
        continue
    c = rat(f"outputs/s24/{d.name}")
    if not c:
        continue
    cols[d.name] = c
    b = {k: base[k] for k in c}
    dc = lambda cam: mean([c[k] - b[k] for k in c if k[1] == cam])
    dr = mean([c[k] - b[k] for k in c if types[k[0]].startswith("heavy")])
    out.append(f"| {d.name} | {len(c)} | {mean(list(c.values())):.2f} ({mean(list(b.values())):.2f}) | "
               f"{sum(x >= 100 for x in c.values())} ({sum(x >= 100 for x in b.values())}) | {lost(c):.1f} ({lost(b):.1f}) | "
               + " | ".join(f"{dc(cam):+.1f}" for cam in SIDE) + f" | {dr:+.1f} |")
full = {n: c for n, c in cols.items() if len(c) == len(ids) * 5 and not n.startswith("hold")}   # hold* = ceiling probes, not candidates
if full:
    bo = {k: max([base[k]] + [c[k] for c in full.values()]) for k in base}
    fs = {k: max([base[k]] + [c[k] for n, c in full.items() if not n.startswith(("sp", "inf70"))]) for k in base}
    out += ["", f"Baseline on all 120: mean {mean(list(base.values())):.2f}, at bar {sum(x >= 100 for x in base.values())}, lost {lost(base):.1f}",
            f"Best-of all complete variants + base: mean {mean(list(bo.values())):.2f}, at bar {sum(x >= 100 for x in bo.values())}, lost {lost(bo):.1f}",
            f"Best-of full-speed variants + base: mean {mean(list(fs.values())):.2f}, at bar {sum(x >= 100 for x in fs.values())}, lost {lost(fs):.1f}"]
txt = "\n".join(out) + "\n"
(ROOT / "outputs/s24/RESULTS.md").write_text(txt)
print(txt)
