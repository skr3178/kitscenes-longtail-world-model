"""Per-clip choice for the next package (4 Dec): highest local q among the candidate folders, per camera.
Prints the local picture against the per-category bar (outputs/sub2/k_cat.json, ref = mean(hold, real past)) and writes
<out>/choice.csv (sid,cam,variant,q,ratio,path) for scripts/pack_sub3.py.
Usage: python sub3_choose.py --front DIR ... --side DIR ... --ratings JSON ... [--ids F] [--out outputs/sub3]"""
import argparse, collections, json
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]
CATS = ["specifically selected", "heavy rain", "construction zone", "overtake or lane change", "intersection", "nighttime", "snow & wintry mix"]
ap = argparse.ArgumentParser()
ap.add_argument("--front", nargs="+", required=True)
ap.add_argument("--side", nargs="+", required=True)
ap.add_argument("--ratings", nargs="+", required=True)
ap.add_argument("--ids")
ap.add_argument("--out", default="outputs/sub3")
ap.add_argument("--no-write", action="store_true")
a = ap.parse_args()
R = {}
for f in ["outputs/ref400/ratings.json"] + a.ratings:
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
ids = sorted(open(a.ids).read().split()) if a.ids else sorted(types)
rows, miss = [], []
for s in ids:
    for cam in ["front"] + SIDE:
        bar = kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{cam}.mp4"] + R[f"outputs/ref400/real/{s}/{cam}.mp4"]) / 2
        c = {d: R[f"{d}/{s}/{cam}.mp4"] for d in (a.front if cam == "front" else a.side) if f"{d}/{s}/{cam}.mp4" in R}
        if not c:
            miss.append((s, cam))
            continue
        d = max(c, key=c.get)
        rows.append((s, cam, d, c[d], 100 * c[d] / bar, f"{d}/{s}/{cam}.mp4"))
print(f"{len(rows)} clips chosen, {len(miss)} without a rated candidate {miss[:4]}")
w = lambda cam: 0.5 if cam == "front" else 0.1
sc_clip, sc_scene = collections.defaultdict(float), collections.defaultdict(float)
for s, cam, d, q, r, p in rows:
    sc_clip[s] += w(cam) * min(100, r)
    sc_scene[s] += w(cam) * r
print("category            scenes  PQ per-clip cap  PQ per-scene cap  clips under bar")
for c in CATS + ["ALL"]:
    ss = [s for s in sc_clip if c == "ALL" or types[s] == c]
    if ss:
        print(f"{c[:18]:18s} {len(ss):5d}   {sum(sc_clip[s] for s in ss)/len(ss):9.3f}       {sum(min(100, sc_scene[s]) for s in ss)/len(ss):9.3f}"
              f"        {sum(r < 100 for s, cam, d, q, r, p in rows if s in set(ss))}")
fl = sum(0.5 * max(0, 100 - r) for s, cam, d, q, r, p in rows if cam == "front")
sl = sum(0.1 * max(0, 100 - r) for s, cam, d, q, r, p in rows if cam != "front")
print(f"scene points lost: fronts {fl:.1f}, sides {sl:.1f}, total {fl + sl:.1f}  (board shows 100.00 at ≤ ~2 over 400 scenes)")
for kind in ("front", "side"):
    n = collections.Counter(d for s, cam, d, q, r, p in rows if (cam == "front") == (kind == "front"))
    print(f"{kind} choice: " + ", ".join(f"{Path(d).name} {v}" for d, v in n.most_common()))
print("worst clips:")
for s, cam, d, q, r, p in sorted(rows, key=lambda t: t[4])[:15]:
    print(f"  {s} {cam:11s} {types[s][:12]:12s} {Path(d).name:12s} {r:6.1f}")
if not a.no_write and not miss:
    (ROOT / a.out).mkdir(parents=True, exist_ok=True)
    (ROOT / a.out / "choice.csv").write_text("sid,cam,variant,q,ratio,path\n" + "".join(
        f"{s},{cam},{Path(d).name},{q:.4f},{r:.2f},{p}\n" for s, cam, d, q, r, p in rows))
    print("written", a.out + "/choice.csv")
