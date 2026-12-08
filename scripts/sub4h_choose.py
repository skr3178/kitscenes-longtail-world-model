"""4 Dec: mixed package after lf018 (PQ 100.00, EMC 0.31). Start from package A2 (outputs/sub4a2/choice.csv) and put the side
cameras back on wall-40 geometry (EMC 0.98 on lf017) wherever such a clip clears the PQ bar.
Moving family = outputs/sub2/sides, outputs/sub3/base_* (maps of it), outputs/sub3/mv_* (wall-40 re-render with levels before gv3).
Per scene (4 side cams FL, FR, RL, RR): take every moving clip >= HI %; if fewer than 3, add clips >= LO % (best first) up to 3;
if the scene then has fewer than MIN moving cams, swap nothing. Rear: moving only if >= HI %. Fronts unchanged.
Usage: python sub4h_choose.py [--lo 100.5] [--hi 101] [--min 2] [--out outputs/sub4h] [--no-write]"""
import argparse, collections, csv, json, pathlib
import pyarrow.parquet as pq
ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--lo", type=float, default=100.5); ap.add_argument("--hi", type=float, default=101.0)
ap.add_argument("--min", type=int, default=2); ap.add_argument("--out", default="outputs/sub4h"); ap.add_argument("--no-write", action="store_true")
ap.add_argument("--base", default="outputs/sub4a2/choice.csv")
a = ap.parse_args()
R = {}
for f in ["outputs/ref400/ratings.json", "outputs/sub2/side_ratings.json", "outputs/sub3/ratings.json"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "outputs/sub3").glob("r_mv*.json")):
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
MOV = ["outputs/sub2/sides"] + sorted(f"outputs/sub3/{d.name}" for d in (ROOT / "outputs/sub3").iterdir() if d.is_dir() and d.name.startswith(("base_", "mv_")))
S4 = ["front_left", "front_right", "rear_left", "rear_right"]
rows = list(csv.DictReader(open(ROOT / a.base))); by = {(r["sid"], r["cam"]): r for r in rows}
def best(s, c):
    bar = kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{c}.mp4"] + R[f"outputs/ref400/real/{s}/{c}.mp4"]) / 2
    x = {d: R[f"{d}/{s}/{c}.mp4"] for d in MOV if f"{d}/{s}/{c}.mp4" in R}
    d = max(x, key=x.get); return 100 * x[d] / bar, d, x[d]
def put(s, c, b):
    by[(s, c)].update(variant="mv:" + b[1].split("/")[-1], q=f"{b[2]:.4f}", ratio=f"{b[0]:.2f}", path=f"{b[1]}/{s}/{c}.mp4", tier="moving")
nmov = {}
for s in sorted(types):
    cand = sorted(((best(s, c), c) for c in S4), reverse=True)
    take = [(b, c) for b, c in cand if b[0] >= a.hi]
    for b, c in cand:
        if len(take) >= 3: break
        if a.lo <= b[0] < a.hi: take.append((b, c))
    if len(take) < a.min: take = []
    for b, c in take: put(s, c, b)
    nmov[s] = len(take)
    b = best(s, "rear")
    if b[0] >= a.hi: put(s, "rear", b)
k = collections.Counter(nmov.values()); rt = [float(r["ratio"]) for r in rows]
lost = sum((0.5 if r["cam"] == "front" else 0.1) * max(0, 100 - x) for r, x in zip(rows, rt))
print(f"lo {a.lo} hi {a.hi} min {a.min} | scenes with 4/3/2/1/0 wall-40 side cams: {[k[i] for i in (4, 3, 2, 1, 0)]} (>=3: {k[4] + k[3]}) | rear moving {sum(by[(s, 'rear')]['tier'] == 'moving' for s in types)}")
print(f"  local PQ: pts lost {lost:.2f}, short {sum(x < 100 for x in rt)}, lowest {min(rt):.2f}; < 100.5: {sum(x < 100.5 for x in rt)}, < 101: {sum(x < 101 for x in rt)}, < 102: {sum(x < 102 for x in rt)}, < 103: {sum(x < 103 for x in rt)}")
for name, n in (("only 4-of-4 pass", k[4]), ("4 + 3 pass", k[4] + k[3]), ("4 + 3 + 2 pass", k[4] + k[3] + k[2])):
    e = (n * 0.98 + (400 - n) * 0.31) / 400; print(f"  EMC if {name}: {e:.3f} -> tie-break {e * 4.78:.2f}")
bc = collections.defaultdict(lambda: [0, 0])
for s in types: bc[types[s]][1] += 1; bc[types[s]][0] += nmov[s] >= 3
print("  >=3 by category:", {c[:12]: v for c, v in bc.items()})
mv = [r for r in rows if r["tier"] == "moving"]
print("  moving clips:", len(mv), "| the lf017 file itself:", sum("outputs/sub2/sides/" in r["path"] for r in mv), "| map of the lf017 file:", sum("/base_" in r["path"] for r in mv), "| wall-40 re-render:", sum("/mv_" in r["path"] for r in mv))
print("  families:", dict(collections.Counter(r["variant"].split(":")[1].split("_")[0] if r["tier"] == "moving" else r["tier"] for r in rows if r["cam"] != "front")))
if not a.no_write:
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    w = csv.DictWriter(open(out / "choice.csv", "w", newline=""), list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    json.dump(nmov, open(out / "nmov.json", "w"))
