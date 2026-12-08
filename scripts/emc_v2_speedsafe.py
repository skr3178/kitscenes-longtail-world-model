"""How much can the side cameras be slowed per scene before EMC classes flip?  (planned paths only, no video)

Recovered path = g x planned path (translation scaled, heading at true time).  For each candidate f the scene is safe when,
for every g in [0.85 f, 1.15 f] (estimator error band), all four classes equal the planned ones and the speed rule holds
with margin: (min(v_a, v_b) + 0.5) / (max(v_a, v_b) + 0.5) >= 0.6 (the official bar is 0.5).

Columns: scenario_id, f_safe (smallest safe f of 1.0/0.9/0.8/0.7/0.6; 1.0 when nothing is safe),
         f_noloss (smallest f whose worst case over the band keeps as many classes as full speed does),
         m100..m60 (worst-case matching classes over the band at each f), speed (planned mean, m/s).

Usage: emc_v2_speedsafe.py --traj outputs/sub1_warp/trajectories.jsonl --out outputs/emc_v2/speed_safe.csv
"""
import argparse, collections, json
import numpy as np
import emc_v2 as E

FS = (1.0, 0.9, 0.8, 0.7, 0.6)
BAND = np.linspace(0.85, 1.15, 13)


def worst(xy, f, ratio_bar=0.6):
    plan = E.segment_classes(xy)
    low = 4
    for g in f * BAND:
        rec = E.segment_classes(xy * g)
        n = 0
        for p, r in zip(plan, rec):
            ok = (min(p["speed"], r["speed"]) + 0.5) / (max(p["speed"], r["speed"]) + 0.5) >= ratio_bar
            n += (ok and p["steer"] == r["steer"]) + (ok and p["acc"] == r["acc"])
        low = min(low, n)
    return low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    traj = {}
    for line in open(a.traj):
        d = json.loads(line)
        traj[d["scenario_id"]] = np.array(d["future_trajectory"], float)
    rows, c_safe, c_noloss = [], collections.Counter(), collections.Counter()
    for sid in sorted(traj):
        xy = traj[sid]
        m = {f: worst(xy, f) for f in FS}
        safe = min([f for f in FS if m[f] == 4], default=1.0)
        noloss = min(f for f in FS if m[f] >= m[1.0])
        speed = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() / 4.8)
        rows.append((sid, safe, noloss, *[m[f] for f in FS], speed))
        c_safe[safe] += 1
        c_noloss[noloss] += 1
    with open(a.out, "w") as f:
        f.write("scenario_id,f_safe,f_noloss,m100,m90,m80,m70,m60,speed\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.1f},{r[2]:.1f},{r[3]},{r[4]},{r[5]},{r[6]},{r[7]},{r[8]:.2f}\n")
    n = len(rows)
    print(f"{n} scenes -> {a.out}")
    print("f_safe   (all 4 classes over the band):", {f: c_safe[f] for f in FS},
          "| of the f_safe = 1.0 scenes, not safe even at full speed:", sum(1 for r in rows if r[3] < 4))
    print("f_noloss (no worse than full speed)   :", {f: c_noloss[f] for f in FS})
    print("worst-case matching classes, mean over scenes:", {f: round(float(np.mean([r[3 + i] for r in rows])), 3) for i, f in enumerate(FS)})
    for lo, hi in ((0, 2.5), (2.5, 8), (8, 15), (15, 25), (25, 99)):
        rr = [r for r in rows if lo <= r[8] < hi]
        print(f"  speed {lo:>4}-{hi:<4} n={len(rr):3d}  mean worst-case matches at f=1.0/0.9/0.8/0.7/0.6: "
              + " ".join(f"{np.mean([r[3 + i] for r in rr]):.2f}" for i in range(5)))


if __name__ == "__main__":
    main()
