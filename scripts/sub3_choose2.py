"""Tiered per-clip choice for the package (4 Dec). Candidates are every rated folder in outputs/sub3 plus the sub2 sides.
  free   : sub2 sides, inf*, x_*, base_*, w100*     (full speed, EMC-free by e8's estimator)   → best q, always
  road   : road10*                                    (≈ −10 % of a scene's classes)             → only if the free best is < bar + margin
  frozen : inf00*                                     (scene counted as lost for EMC)            → only in the --frozen N scenes that gain most
Fronts: front_plain / front_auto / front_clahe; fw_inf* (warp front) only where those stay under the bar.
Writes <out>/choice.csv (sid,cam,variant,q,ratio,path) and prints the local picture.
Usage: python sub3_choose2.py [--frozen 0] [--no-road] [--margin 0] [--ids F] [--out outputs/sub3] [--no-write]"""
import argparse, collections, json
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]
CATS = ["specifically selected", "heavy rain", "construction zone", "overtake or lane change", "intersection", "nighttime", "snow & wintry mix"]
ap = argparse.ArgumentParser()
ap.add_argument("--frozen", type=int, default=0)
ap.add_argument("--no-road", action="store_true")
ap.add_argument("--margin", type=float, default=0.0)
ap.add_argument("--ids")
ap.add_argument("--out", default="outputs/sub3")
ap.add_argument("--no-write", action="store_true")
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
R = {}
for f in ("outputs/ref400/ratings.json", "outputs/sub2/side_ratings.json", "outputs/sub3/ratings.json"):
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
sub3 = sorted(d.name for d in (ROOT / "outputs/sub3").iterdir() if d.is_dir())
FREE = ["outputs/sub2/sides"] + [f"outputs/sub3/{n}" for n in sub3 if n.startswith(("inf", "x_", "base_", "w100")) and not n.startswith("inf00")]
ROAD = [f"outputs/sub3/{n}" for n in sub3 if n.startswith("road10")]
FROZ = [f"outputs/sub3/{n}" for n in sub3 if n.startswith("inf00")]
FRONT = [f"outputs/sub3/{n}" for n in sub3 if n.startswith("front_")]
FW = [f"outputs/sub3/{n}" for n in sub3 if n.startswith("fw_inf") and not n.startswith("fw_inf00")]
ids = sorted(open(a.ids).read().split()) if a.ids else sorted(types)
ids = [s for s in ids if all(f"outputs/sub3/{v}/{s}/{c}.mp4" in R for c in SIDE for v in ("inf", "inf_auto", "inf_clahe"))]
def best(dirs, s, cam, bar):
    c = {d: R[f"{d}/{s}/{cam}.mp4"] for d in dirs if f"{d}/{s}/{cam}.mp4" in R}
    if not c:
        return None
    d = max(c, key=c.get)
    return (100 * c[d] / bar, d, c[d])
ch, froz_gain = {}, collections.defaultdict(float)
thr = 100 + a.margin
for s in ids:
    for cam in ["front"] + SIDE:
        bar = kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{cam}.mp4"] + R[f"outputs/ref400/real/{s}/{cam}.mp4"]) / 2
        if cam == "front":
            b = best(FRONT, s, cam, bar)
            if b[0] < thr:
                w = best(FW, s, cam, bar)
                b = w if w and w[0] > b[0] else b
            ch[(s, cam)] = b + ("front",)
            continue
        b = best(FREE, s, cam, bar)
        tier = "free"
        if b[0] < thr and not a.no_road:
            r = best(ROAD, s, cam, bar)
            if r and r[0] > b[0]:
                b, tier = r, "road"
        ch[(s, cam)] = b + (tier,)
        if b[0] < thr:
            z = best(FROZ, s, cam, bar)
            if z and z[0] > b[0]:
                froz_gain[s] += 0.1 * (min(100, z[0]) - min(100, b[0]))
fs = sorted(froz_gain, key=froz_gain.get, reverse=True)[:a.frozen]
for s in fs:
    for cam in SIDE:
        bar = kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{cam}.mp4"] + R[f"outputs/ref400/real/{s}/{cam}.mp4"]) / 2
        z = best(FROZ, s, cam, bar)
        if ch[(s, cam)][0] < thr and z and z[0] > ch[(s, cam)][0]:
            ch[(s, cam)] = z + ("frozen",)
w = lambda cam: 0.5 if cam == "front" else 0.1
clip, scene = collections.defaultdict(float), collections.defaultdict(float)
for (s, cam), (r, d, q, t) in ch.items():
    clip[s] += w(cam) * min(100, r); scene[s] += w(cam) * r
tot = sum(clip.values()) / len(clip)
lostf = sum(0.5 * max(0, 100 - v[0]) for k, v in ch.items() if k[1] == "front")
losts = sum(0.1 * max(0, 100 - v[0]) for k, v in ch.items() if k[1] != "front")
road_sc = {k[0] for k, v in ch.items() if v[3] == "road"}
print(f"{len(ids)} scenes | PQ per-clip cap {tot:.3f} | per-scene cap {sum(min(100, v) for v in scene.values())/len(scene):.3f} | "
      f"pts lost fronts {lostf:.2f} sides {losts:.2f} | clips short {sum(v[0] < 100 for v in ch.values())} in "
      f"{len({k[0] for k, v in ch.items() if v[0] < 100})} scenes | road10 in {len(road_sc)} scenes, frozen in {len(fs)} scenes "
      f"(frozen could still gain {sum(froz_gain[s] for s in froz_gain if s not in fs):.2f} pts in {len(froz_gain) - len(fs)} more scenes)")
if not a.quiet:
    for c in CATS:
        ss = [s for s in ids if types[s] == c]
        if ss:
            print(f"  {c[:22]:22s} {len(ss):3d} scenes  {sum(clip[s] for s in ss)/len(ss):8.3f}   short {sum(v[0] < 100 for k, v in ch.items() if types[k[0]] == c)}")
    n = collections.Counter(Path(v[1]).name for k, v in ch.items() if k[1] != "front")
    print("  side winners: " + ", ".join(f"{k} {v}" for k, v in n.most_common(14)))
    print("  worst: " + "; ".join(f"{k[0]} {k[1]} {v[0]:.1f} [{Path(v[1]).name}]" for k, v in sorted(ch.items(), key=lambda t: t[1][0])[:10]))
if not a.no_write:
    (ROOT / a.out / "choice.csv").write_text("sid,cam,variant,q,ratio,path,tier\n" + "".join(
        f"{s},{cam},{Path(d).name},{q:.4f},{r:.2f},{d}/{s}/{cam}.mp4,{t}\n" for (s, cam), (r, d, q, t) in sorted(ch.items())))
    (ROOT / a.out / "frozen_scenes.txt").write_text("\n".join(fs) + ("\n" if fs else ""))
    (ROOT / a.out / "road_scenes.txt").write_text("\n".join(sorted(road_sc)) + ("\n" if road_sc else ""))
