#!/usr/bin/env python3
"""E1 (real-footage-calibrated whole-frame flow speed, see emc_v2_realcal.py) for one package: overall and per label tier.
Usage: emc_v2_e1pkg.py --choice CSV --flow JSON"""
import argparse, json, pickle, csv, collections
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--choice", required=True); ap.add_argument("--flow", required=True); a = ap.parse_args()
SIDE = ("front_left", "front_right", "rear_left", "rear_right"); SEG = ((0, 14), (14, 24)); RSEG = ((0, 10), (10, 20))
R = json.load(open("outputs/emc_v2/flowstat/realpast.json"))
T = {r["scenario_id"]: np.asarray(r["past"], float) for r in pickle.load(open("outputs/mms/test400.pkl", "rb"))}
EX = json.load(open("outputs/emc_v2/sub2_exact.json"))["scenes"]
F = json.load(open(a.flow))
ok = lambda x, y: (min(x, y) + 0.5) / (max(x, y) + 0.5) >= 0.5
kc = {}
for c in SIDE:
    rat = []
    for s, p in T.items():
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.2; f = np.array([q[0] for q in R[s][c]]); m = (v > 3) & (f > 0.2); rat += list(v[m] / f[m])
    kc[c] = float(np.median(rat))
rows = {(r["sid"], r["cam"]): r for r in csv.DictReader(open(a.choice))}
tier = collections.defaultdict(list)
for s in {k[0] for k in rows}:
    if s in EX and s in F: tier[sum(rows[(s, c)]["tier"] == "moving" for c in SIDE)].append(s)
print("label tiers 4/3/2/1/0:", "/".join(str(len(tier[n])) for n in (4, 3, 2, 1, 0)))
for cn, comb in (("median", np.median), ("mean", np.mean)):
    for sc in (1.0, 0.8, 0.6):
        pr = []
        for s, p in T.items():
            v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.2
            for x, y in RSEG: pr.append(ok(sc * comb([kc[c] * np.mean([q[0] for q in R[s][c][x:y]]) for c in SIDE]), v[x:y].mean()))
        pre = np.mean(pr)
        def sh(ss):
            return np.mean([ok(sc * comb([kc[c] * np.mean([q[0] for q in F[s][c][SEG[i][0]:SEG[i][1]]]) for c in SIDE]), EX[s]["detail"][i]["planned"]["speed"]) for s in ss for i in (0, 1)])
        allp = sh([s for n in tier for s in tier[n]])
        print(f"  {cn:6s} s={sc:.1f}: overall {min(1, allp / pre):.2f}  | " + "  ".join(f"{n}-of-4 {min(1, sh(tier[n]) / pre):.2f}" for n in (4, 3, 2, 1, 0) if tier[n]))
