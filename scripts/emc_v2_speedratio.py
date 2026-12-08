"""Per-variant summary for slower-side-camera tests: recovered / planned speed per segment and matching classes.

Usage: emc_v2_speedratio.py NAME=score.json [NAME=score.json ...]   (first one is the baseline)
"""
import json, sys
import numpy as np

runs = [(a.split("=", 1)[0], json.load(open(a.split("=", 1)[1]))["scenes"]) for a in sys.argv[1:]]
common = sorted(set.intersection(*[set(s) for _, s in runs]))
print(f"{len(common)} common scenes")


def ratios(scene):
    out = []
    for seg in scene["detail"]:
        p, r = seg["planned"]["speed"], seg["recovered"]["speed"]
        out.append(r / p if p > 0.5 else np.nan)
    return out


print(f"{'run':10s} {'raw':>5s} {'steer':>6s} {'accel':>6s} {'speed-ok':>8s}  speed read/planned: median 0-3 s, 3-5 s | p10 | p90 | share in [0.5, 2]")
for name, sc in runs:
    m = np.mean([sc[s]["matches"] for s in common]) / 4
    seg = [g for s in common for g in sc[s]["detail"]]
    st, ac, so = (np.mean([g[k] for g in seg]) for k in ("steer_ok", "acc_ok", "speed_ok"))
    r = np.array([ratios(sc[s]) for s in common], float)
    ok = np.isfinite(r)
    inband = np.mean((r[ok] >= 0.5) & (r[ok] <= 2.0))
    print(f"{name:10s} {m:5.3f} {st:6.2f} {ac:6.2f} {so:8.2f}  {np.nanmedian(r[:, 0]):.2f}, {np.nanmedian(r[:, 1]):.2f} | "
          f"{np.nanpercentile(r, 10):.2f} | {np.nanpercentile(r, 90):.2f} | {inband:.2f}")
base = runs[0][1]
print("\nper scene: planned speed (m/s) | read/planned 0-3 s for each run | matches for each run")
for s in common:
    p = base[s]["detail"][0]["planned"]["speed"]
    print(f"  {s} {p:5.1f} | " + " ".join(f"{ratios(sc[s])[0]:5.2f}" for _, sc in runs) + " | " + " ".join(str(sc[s]["matches"]) for _, sc in runs))
