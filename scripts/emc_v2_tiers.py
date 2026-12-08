#!/usr/bin/env python3
"""Per-tier EMC bounds for a package choice.csv, with the side-camera geometry MEASURED on the chosen clips.

A chosen side clip counts as "lf017 motion" if its dense-flow statistics (whole frame, upper half, lower half; segment means,
moving segments only) are within +-TOL of the lf017 clip of the same scene and camera (lf017 = board-proven wall-40 setup).
Scenes are binned by how many of the 4 side cams carry lf017 motion. Board-only bounds: credited scenes ≈ 0.98 (lf017),
others ≈ 0.31 (lf018 average). Usage: emc_v2_tiers.py --choice CSV --flow JSON [--tol 0.2] [--mms 4.78]
"""
import argparse, csv, json, collections
import numpy as np

SIDE = ("front_left", "front_right", "rear_left", "rear_right")
SEG = ((0, 14), (14, 24))
ap = argparse.ArgumentParser()
ap.add_argument("--choice", required=True); ap.add_argument("--flow", required=True)
ap.add_argument("--tol", type=float, default=0.2); ap.add_argument("--mms", type=float, default=4.78)
a = ap.parse_args()
F17 = json.load(open("outputs/emc_v2/flowstat/lf017.json"))
FX = json.load(open(a.flow))
EX = json.load(open("outputs/emc_v2/sub2_exact.json"))["scenes"]
rows = {(r["sid"], r["cam"]): r for r in csv.DictReader(open(a.choice))}


def seg(F, s, c, i, k):
    x, y = SEG[i]
    return float(np.mean([p[k] for p in F[s][c][x:y]]))


def same_motion(s, c):
    """1 = lf017 motion, 0 = not, None = cannot tell (stopped in both segments)"""
    r, n = [], 0
    for i in (0, 1):
        for k in (0, 1, 2):
            f17 = seg(F17, s, c, i, k)
            if f17 < 0.3:
                continue
            r.append(seg(FX, s, c, i, k) / f17)
    if not r:
        return None
    r = np.array(r)
    return int(np.all(np.abs(r - 1) <= a.tol)), float(np.median(r))


tiers, labels, ratios = {}, collections.Counter(), []
lab_vs_meas = collections.Counter()
for s in sorted({k[0] for k in rows}):
    n, unk = 0, 0
    for c in SIDE:
        res = same_motion(s, c)
        lab = rows[(s, c)].get("tier", "")
        if res is None:
            unk += 1
            continue
        ok, med = res
        n += ok
        ratios.append(med)
        lab_vs_meas[(lab, ok)] += 1
    tiers[s] = (n, unk)
print("label vs measured (label, lf017-motion):", dict(lab_vs_meas))
cnt = collections.Counter()
for s, (n, unk) in tiers.items():
    key = "stopped" if unk == 4 else (n + unk if n + unk >= 0 else n)
    cnt[key] += 1
print("scenes by number of side cams with lf017 motion (stopped-in-both-segments cams count as fine):", dict(sorted(cnt.items(), key=str)))
N = len(tiers)
n4 = cnt.get(4, 0) + cnt.get("stopped", 0)
n3, n2 = cnt.get(3, 0), cnt.get(2, 0)
for name, cred in (("4 of 4 only", n4), ("4 + 3 of 4", n4 + n3), ("4 + 3 + 2 of 4", n4 + n3 + n2)):
    e = (0.98 * cred + 0.31 * (N - cred)) / N
    print(f"  credited = {name:15s} {cred:3d} scenes -> EMC {e:.3f}, tie-break {e * a.mms:.2f}")
