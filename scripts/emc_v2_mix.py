"""Per-clip mixes of side variants on the s24 sample: quality from existing ratings, and symlink trees for the EMC run.

Policies (start from `inf`, swap single cameras to the held real frame `holdgv3` only where that rates higher):
  inf        : inf everywhere
  rr         : rear_right may go static
  rr_r       : rear_right and rear may go static
  one_r      : the single side camera (FL/FR/RL/RR) with the largest gain may go static, plus rear
  two_r      : the two side cameras with the largest gains may go static, plus rear
  all        : every camera may go static (upper bound for quality)
Writes outputs/emc_v2/mix/<policy>/<sid>/<cam>.mp4 symlinks and prints the quality table.
"""
import json, os, re, collections
from pathlib import Path
import numpy as np, pyarrow.parquet as pq

R = Path(__file__).resolve().parents[1]
CAMS = ("front_left", "front_right", "rear", "rear_left", "rear_right")
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
K = {"specifically selected": 0.90, "nighttime": 0.91, "intersection": 0.978, "overtake or lane change": 0.9925,
     "construction zone": 1.009, "snow & wintry mix": 1.027, "heavy rain": 1.0495}       # b2's per-category fit on lf017
strip = lambda d: {k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in d.items()}
rat = strip(json.load(open(R / "outputs/s24/ratings.json")))
ref = strip(json.load(open(R / "outputs/ref400/ratings.json")))
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    R / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
ids = open(R / "outputs/s24/ids.txt").read().split()
bar = lambda s, c: K[types[s]] * (ref[f"outputs/ref400/real/{s}/{c}.mp4"] + ref[f"outputs/ref400/hold/{s}/{c}.mp4"]) / 2
ratio = lambda v, s, c: 100 * rat[f"outputs/s24/{v}/{s}/{c}.mp4"] / bar(s, c)


def choose(policy, s):
    pick = {c: "inf" for c in CAMS}
    gain = {c: ratio("holdgv3", s, c) - ratio("inf", s, c) for c in CAMS}
    # only swap a clip that is under the bar with inf and better when static
    want = {c for c in CAMS if ratio("inf", s, c) < 100 and gain[c] > 0}
    if policy == "inf":
        allowed = set()
    elif policy == "rr":
        allowed = {"rear_right"}
    elif policy == "rr_r":
        allowed = {"rear_right", "rear"}
    elif policy in ("one_r", "two_r"):
        n = 1 if policy == "one_r" else 2
        best = sorted((c for c in SIDE if c in want), key=lambda c: -min(gain[c], 100 - ratio("inf", s, c)))[:n]
        allowed = set(best) | {"rear"}
    else:
        allowed = set(CAMS)
    for c in want & allowed:
        pick[c] = "holdgv3"
    return pick


out = R / "outputs/emc_v2/mix"
print(f"{'policy':7s} {'mean':>7s} {'at bar':>6s} {'pts lost':>8s} {'static clips':>12s}")
for policy in ("inf", "rr", "rr_r", "one_r", "two_r", "all"):
    r, n_static = [], 0
    for s in ids:
        pick = choose(policy, s)
        for c in CAMS:
            r.append(ratio(pick[c], s, c))
            n_static += pick[c] == "holdgv3"
            d = out / policy / s
            d.mkdir(parents=True, exist_ok=True)
            link = d / f"{c}.mp4"
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(R / f"outputs/s24/{pick[c]}/{s}/{c}.mp4", link)
    r = np.array(r)
    print(f"{policy:7s} {r.mean():7.2f} {int((r >= 100).sum()):6d} {np.maximum(0, 100 - r).sum() * 0.1:8.1f} {n_static:12d}")
