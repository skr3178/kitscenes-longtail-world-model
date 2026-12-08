#!/usr/bin/env python3
"""Fit a flow-based stand-in for the board's EMC speed check to two board points (lf017 = 0.98, lf018 = 0.31).

Model: the board reads lf017 (all wall-40 sides) at about the planned speed. A lf018 camera then reads
v_plan * F18 / F17, where F is the mean dense-flow statistic of that camera over the segment. The 4 side cameras
are combined (median / mean / ...), and the segment passes the speed check if (min+0.5)/(max+0.5) >= 0.5.
Class matches when the speed passes are taken from my lf017 run (sub2_exact.json). Predicted board EMC =
0.98 * matches(lf018) / matches(lf017).
"""
import csv, json, sys
from collections import Counter, defaultdict

import numpy as np

D = "outputs/emc_v2/"
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
SEG = ((0, 14), (14, 24))  # frame-pair indices for 0.2-3.0 s and 3.0-5.0 s
STATS = {"all": 0, "up": 1, "low": 2}
F17 = json.load(open(D + "flowstat/lf017.json"))
F18 = json.load(open(D + "flowstat/lf018.json"))
EX = json.load(open(D + "sub2_exact.json"))["scenes"]
VAR = {(r["sid"], r["cam"]): r["variant"] for r in csv.DictReader(open("outputs/sub3/choice.csv"))}


def geo(v):
    for p, g in (("base", "w40"), ("sides", "w40"), ("w100", "w100"), ("road10", "road10"), ("inf00", "frozen")):
        if v.startswith(p):
            return g
    return "inf"


def seg_flow(F, sid, cam, s, k):
    a, b = SEG[s]
    return float(np.mean([p[k] for p in F[sid][cam][a:b]]))


COMB = {"median": np.median, "mean": np.mean, "min": np.min, "max": np.max,
        "mid2": lambda x: float(np.mean(sorted(x)[1:3]))}


def ratios(sid, s, k):
    out = {}
    for c in SIDE:
        f17, f18 = seg_flow(F17, sid, c, s, k), seg_flow(F18, sid, c, s, k)
        out[c] = 1.0 if f17 < 0.3 else f18 / f17
    return out


def predict(k, comb):
    m17 = m18 = 0
    per = {}
    for sid, sc in EX.items():
        if sid not in F17 or sid not in F18:
            continue
        ok_n = 0
        for s, det in enumerate(sc["detail"]):
            base = int(det["steer_ok"]) + int(det["acc_ok"])
            m17 += base
            vp = det["planned"]["speed"]
            r = COMB[comb](list(ratios(sid, s, k).values()))
            vr = vp * r
            ok = (min(vp, vr) + 0.5) / (max(vp, vr) + 0.5) >= 0.5
            m18 += base * ok
            ok_n += ok
        per[sid] = ok_n
    return 0.98 * m18 / max(m17, 1), per


print("predicted board EMC for lf018 (target 0.31):")
best = None
for sname, k in STATS.items():
    line = []
    for comb in COMB:
        p, per = predict(k, comb)
        line.append(f"{comb} {p:.3f}")
        if best is None or abs(p - 0.31) < abs(best[0] - 0.31):
            best = (p, sname, comb, per)
    print(f"  stat {sname:3s}: " + "  ".join(line))
p, sname, comb, per = best
k = STATS[sname]
print(f"\nclosest: stat={sname}, combine={comb}, predicted {p:.3f}")

# flow ratio lf018/lf017 by geometry (moving segments only)
byg = defaultdict(list)
for sid in F18:
    if sid not in F17:
        continue
    for c in SIDE:
        for s in (0, 1):
            f17 = seg_flow(F17, sid, c, s, k)
            if f17 >= 1.0:
                byg[geo(VAR[(sid, c)])].append(seg_flow(F18, sid, c, s, k) / f17)
print("\nflow ratio lf018/lf017 per side camera segment (moving, F17 >= 1 px):")
for g, v in sorted(byg.items(), key=lambda x: -len(x[1])):
    v = np.array(v)
    print(f"  {g:7s} n={len(v):5d}  median {np.median(v):.2f}  p10 {np.percentile(v, 10):.2f}  p90 {np.percentile(v, 90):.2f}  share>=0.5 {np.mean(v >= 0.5):.2f}")

# scenes: segments passing vs number of wall-40 side cams
tab = defaultdict(Counter)
for sid, n in per.items():
    nw = sum(geo(VAR[(sid, c)]) == "w40" for c in SIDE)
    tab[nw][n] += 1
print("\nsegments passing the speed check per scene (0/1/2) by number of wall-40 side cams:")
for nw in sorted(tab):
    print(f"  {nw} wall-40 cams: {dict(sorted(tab[nw].items()))}")

# what a k-of-4 rule would give if non-w40 cams read the median inf ratio
r_inf = float(np.median(byg["inf"])) if byg["inf"] else 0.0
print(f"\nmedian inf ratio {r_inf:.2f}; scene speed reading with n good cams (others at {r_inf:.2f}), combine={comb}:")
for n in range(5):
    x = [1.0] * n + [r_inf] * (4 - n)
    print(f"  {n} good cams -> reading {COMB[comb](x):.2f} x plan")
json.dump({"stat": sname, "combine": comb, "pred": float(p), "per_scene_ok_segments": {k_: int(v_) for k_, v_ in per.items()}}, open(D + "flowstat/fit.json", "w"))
