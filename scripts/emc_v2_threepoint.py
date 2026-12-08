#!/usr/bin/env python3
"""Test the flow stand-in for the board's EMC speed check against three board points (same paths in all three):
lf016 wall-20 sides 1.00, lf017 wall-40 sides 0.98, lf018 mostly background-at-infinity sides 0.31.

Absolute model: camera c reads speed v_c = r * F_c / g_c, where F_c = segment mean of the per-frame-pair flow statistic
(upper-half or whole-frame median |u|) and g_c = median over lf017 moving segments of F17_c / v_plan (flow per m/s of a
wall-40 render at that camera position). r = board reading of a typical wall-40 camera relative to the plan (unknown).
The 4 side cameras are combined (median or mean); a segment passes if (min+0.5)/(max+0.5) >= 0.5 against the plan.
P_X(r) = share of segments that pass; board EMC ~ M * P_X with M ~ 1 (lf016 shows 1.00).
Usage: emc_v2_threepoint.py [--cand flowstat.json]   (prints the r range consistent with the three board points)
"""
import argparse, json
import numpy as np

D = "outputs/emc_v2/"
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
SEG = ((0, 14), (14, 24))
K = {"up": 1, "all": 0}
EX = json.load(open(D + "sub2_exact.json"))["scenes"]
F = {t: json.load(open(D + f"flowstat/{t}.json")) for t in ("lf016", "lf017", "lf018")}
BOARD = {"lf016": 1.00, "lf017": 0.98, "lf018": 0.31}
SIDS = sorted(s for s in EX if all(s in F[t] and all(c in F[t][s] for c in SIDE) for t in F))
VP = {s: [EX[s]["detail"][i]["planned"]["speed"] for i in (0, 1)] for s in SIDS}


def segF(FX, s, c, i, k):
    a, b = SEG[i]
    return float(np.mean([p[k] for p in FX[s][c][a:b]]))


def gains(k):
    g = {}
    for c in SIDE:
        v = [segF(F["lf017"], s, c, i, k) / VP[s][i] for s in SIDS for i in (0, 1) if VP[s][i] > 3.0]
        g[c] = float(np.median(v))
    return g


def readings(FX, k, g):
    """unscaled reading (r = 1) per scene and segment, per camera"""
    return {s: [[segF(FX, s, c, i, k) / g[c] for c in SIDE] for i in (0, 1)] for s in SIDS if s in FX}


def ok(v, vp):
    return (min(v, vp) + 0.5) / (max(v, vp) + 0.5) >= 0.5


COMB = {"median": np.median, "mean": np.mean}


def pass_share(R, r, comb, w=None):
    n = t = 0.0
    for s, segs in R.items():
        for i in (0, 1):
            wt = 1.0
            n += wt * ok(r * COMB[comb](segs[i]), VP[s][i])
            t += wt
    return n / t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs", default="0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,1.00,1.05,1.10,1.20,1.30")
    a = ap.parse_args()
    rs = [float(x) for x in a.rs.split(",")]
    print(f"{len(SIDS)} scenes with all three packages measured")
    for kname, k in K.items():
        g = gains(k)
        R = {t: readings(F[t], k, g) for t in F}
        # flow ratio wall-20 / wall-40 per camera segment (moving)
        rat = [segF(F["lf016"], s, c, i, k) / segF(F["lf017"], s, c, i, k) for s in SIDS for c in SIDE for i in (0, 1)
               if VP[s][i] > 3.0 and segF(F["lf017"], s, c, i, k) > 0.3]
        spread = [segF(F["lf017"], s, c, i, k) / VP[s][i] / g[c] for s in SIDS for c in SIDE for i in (0, 1) if VP[s][i] > 3.0]
        print(f"\n== stat {kname}: flow per m/s g = { {c: round(v, 3) for c, v in g.items()} }")
        print(f"   wall-20 / wall-40 flow ratio: median {np.median(rat):.2f}, p10 {np.percentile(rat, 10):.2f}, p90 {np.percentile(rat, 90):.2f}")
        print(f"   lf017 per-camera reading / plan at r=1 (moving): p5 {np.percentile(spread, 5):.2f} p50 {np.median(spread):.2f} p95 {np.percentile(spread, 95):.2f}")
        for comb in COMB:
            print(f"   combine {comb}:   r   P16    P17    P18   (board 1.00 / 0.98 / 0.31)")
            for r in rs:
                p = [pass_share(R[t], r, comb) for t in ("lf016", "lf017", "lf018")]
                okall = p[0] >= 0.99 and p[1] >= 0.97 and abs(p[2] - 0.31) <= 0.05
                print(f"            {r:4.2f}  {p[0]:.3f}  {p[1]:.3f}  {p[2]:.3f}  {'<-- consistent' if okall else ''}")


if __name__ == "__main__":
    main()
