"""Clips still under the bar after the free tier (every rated full-speed candidate in outputs/sub3 + sub2 sides).
Only scenes whose five inf side clips are rated. Writes outputs/sub3/short.csv (sid,cam,1.0) and short_f00.csv (sid,cam,0.0).
Usage: python sub3_short.py [--margin 0]   (margin: also list clips with ratio < 100 + margin)"""
import argparse, json
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]
ap = argparse.ArgumentParser(); ap.add_argument("--margin", type=float, default=0.0); a = ap.parse_args()
R = {}
for f in ("outputs/ref400/ratings.json", "outputs/sub2/side_ratings.json", "outputs/sub3/ratings.json"):
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
FREE = ["outputs/sub2/sides"] + [f"outputs/sub3/{d.name}" for d in sorted((ROOT / "outputs/sub3").iterdir()) if d.is_dir()
        and (d.name.startswith(("inf", "x_", "base_", "w100")) and not d.name.startswith("inf00"))]
short, n = [], 0
for s in sorted(types):
    if not all(f"outputs/sub3/{v}/{s}/{c}.mp4" in R for c in SIDE for v in ("inf", "inf_auto", "inf_clahe")):
        continue
    n += 1
    for c in SIDE:
        bar = kc[types[s]] * (R[f"outputs/ref400/hold/{s}/{c}.mp4"] + R[f"outputs/ref400/real/{s}/{c}.mp4"]) / 2
        b = max(100 * R[f"{d}/{s}/{c}.mp4"] / bar for d in FREE if f"{d}/{s}/{c}.mp4" in R)
        if b < 100 + a.margin:
            short.append((s, c, b))
(ROOT / "outputs/sub3/short.csv").write_text("".join(f"{s},{c},1.0\n" for s, c, b in short))
(ROOT / "outputs/sub3/short_f00.csv").write_text("".join(f"{s},{c},0.0\n" for s, c, b in short))
print(f"{n} scenes rated; {len(short)} clips short in {len({s for s, c, b in short})} scenes; pts lost {sum(max(0, 100 - b) for s, c, b in short) * 0.1:.2f}; free dirs {len(FREE)}")
