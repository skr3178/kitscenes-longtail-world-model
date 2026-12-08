"""Compare emc_v2 score files on their common scenes: matches, steering and acceleration hits, front/rear yaw agreement."""
import json
import sys

import numpy as np

files = sys.argv[1:]
runs = [json.load(open(f)) for f in files]
common = sorted(set.intersection(*[set(k for k, v in r["scenes"].items() if "detail" in v) for r in runs]))
print(f"{len(common)} common scenes")
print(f"{'run':28s} raw   strict  steer  accel  speed-ok  yaw-agree  |front-rear| deg (median)")
for f, r in zip(files, runs):
    m = st = ac = sp = ya = 0
    diffs = []
    for sid in common:
        s = r["scenes"][sid]
        for seg in s["detail"]:
            st += seg["steer_ok"]; ac += seg["acc_ok"]; sp += seg["speed_ok"]; ya += seg["yaw_agree"]
        m += s["matches"]
        yf = np.nansum(np.array(s["diag"]["yaw_front"], float)); yr = np.nansum(np.array(s["diag"]["yaw_rear"], float))
        diffs.append(abs(np.degrees(yf - yr)))
    n = len(common)
    strict = sum((seg["steer_ok"] and seg["yaw_agree"]) + seg["acc_ok"] for sid in common for seg in r["scenes"][sid]["detail"])
    print(f"{r.get('tag', f)[:28]:28s} {m / (4 * n):.3f} {strict / (4 * n):.3f}   {st / (2 * n):.2f}   {ac / (2 * n):.2f}   {sp / (2 * n):.2f}      {ya / (2 * n):.2f}       {np.median(diffs):.1f}")
if len(runs) == 2:
    print("\nscenes where the two differ (matches a -> b):")
    for sid in common:
        a, b = runs[0]["scenes"][sid]["matches"], runs[1]["scenes"][sid]["matches"]
        if a != b:
            print(" ", sid, a, "->", b)
