#!/usr/bin/env python3
"""Organiser-style speed reading calibrated on REAL footage only (no board point used), then tested on lf016 / lf017 / lf018.

Estimator E1: speed of a side camera = k_c * (dense-flow statistic), k_c = median of true speed / flow on the real past clips
of the 400 test scenes (outputs/ref400/real, 21 frames at 5 Hz, true speed from trajectory.past). Scene reading = median (or
mean) over the 4 side cameras. Speed check per segment as on the site. EMC proxy = pass share of the package / pass share on
real footage (the site normalises by real reference videos), clamped at 1. Classes are assumed to match when the speed passes.
"""
import json, pickle
import numpy as np

SIDE = ("front_left", "front_right", "rear_left", "rear_right")
SEG = ((0, 14), (14, 24))
RSEG = ((0, 10), (10, 20))
R = json.load(open("outputs/emc_v2/flowstat/realpast.json"))
T = {r["scenario_id"]: np.asarray(r["past"], float) for r in pickle.load(open("outputs/mms/test400.pkl", "rb"))}
EX = json.load(open("outputs/emc_v2/sub2_exact.json"))["scenes"]
PK = {t: json.load(open(f"outputs/emc_v2/flowstat/{t}.json")) for t in ("lf016", "lf017", "lf018", "sub4h1")}
BOARD = {"lf016": 1.00, "lf017": 0.98, "lf018": 0.31, "sub4h1": None}


def ok(a, b):
    return (min(a, b) + 0.5) / (max(a, b) + 0.5) >= 0.5


for kname, k in (("whole", 0), ("upper", 1), ("lower", 2)):
    kc, spread = {}, []
    for c in SIDE:
        rat = []
        for s, p in T.items():
            if s not in R or c not in R[s]:
                continue
            v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.2
            f = np.array([q[k] for q in R[s][c]])
            m = (v > 3) & (f > 0.2)
            rat += list(v[m] / f[m])
        kc[c] = float(np.median(rat))
    for comb_name, comb in (("median", np.median), ("mean", np.mean)):
        # real footage: two 2 s segments of the past
        pr = []
        for s, p in T.items():
            if s not in R:
                continue
            v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.2
            for a, b in RSEG:
                est = comb([kc[c] * np.mean([q[k] for q in R[s][c][a:b]]) for c in SIDE])
                pr.append(ok(est, v[a:b].mean()))
                if v[a:b].mean() > 3:
                    spread.append(est / v[a:b].mean())
        p_real = float(np.mean(pr))
        line = []
        for t, F in PK.items():
            ps = []
            for s, sc in EX.items():
                if s not in F:
                    continue
                for i, det in enumerate(sc["detail"]):
                    vp = det["planned"]["speed"]
                    a, b = SEG[i]
                    est = comb([kc[c] * np.mean([q[k] for q in F[s][c][a:b]]) for c in SIDE])
                    ps.append(ok(est, vp))
            emc = min(1.0, float(np.mean(ps)) / p_real)
            line.append(f"{t} {emc:.2f}" + (f" (board {BOARD[t]:.2f})" if BOARD[t] is not None else ""))
        sp = np.array(spread)
        print(f"{kname:5s} {comb_name:6s} real pass {p_real:.3f}, real est/true p10 {np.percentile(sp,10):.2f} p50 {np.median(sp):.2f} p90 {np.percentile(sp,90):.2f} | " + "  ".join(line))
