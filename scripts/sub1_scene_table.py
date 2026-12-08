"""Scene table for submission #1: local Q-Align ratings x path motion x category, checked against the board.

Inputs : outputs/sub1_rating/ratings.json   {path: {"q", "norm"}} for outputs/sub1_warp/videos/<sid>/<cam>.mp4
         outputs/sub1_warp/trajectories.jsonl, test parquet (scenario_type)
Outputs: outputs/sub1_rating/scene_table.csv (one row per scene, sorted by estimated points lost)
         stdout: raw rating by category / camera / motion flag, and board-conversion candidates vs the 7 board numbers.

Conversion candidates (video score s from raw rating r = 100(q-1)/4; scene = 0.5 front + 0.1 x 5 others):
  A  s = min(100, 100 r / C)                    one scale
  B  s = min(100, 100 r / C_front or C_other)   front and other cameras scaled separately
  S  A, with scenes travelling < T metres scored 0 (the hidden static check)
Usage: python sub1_scene_table.py
"""
import collections
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
W = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
BOARD = {"specifically selected": 99.38, "heavy rain": 88.10, "construction zone": 89.50, "overtake or lane change": 90.67,
         "intersection": 90.21, "nighttime": 98.53, "snow & wintry mix": 94.94}
BOARD_ALL = 92.35

rat = json.loads((ROOT / "outputs/sub1_rating/ratings.json").read_text())
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
raw = collections.defaultdict(dict)
for p, v in rat.items():
    p = Path(p)
    if p.stem in CAMS:
        raw[p.parts[-2]][p.stem] = v["norm"]
motion = {}
for line in open(ROOT / "outputs/sub1_warp/trajectories.jsonl"):
    r = json.loads(line)
    p = np.asarray(r["future_trajectory"], float)
    step = p[-1] - p[-2]
    motion[r["scenario_id"]] = (float(np.linalg.norm(p[-1])), float(abs(p[-1, 1])), float(abs(np.degrees(np.arctan2(step[1], step[0])))))

sids = sorted(s for s in raw if len(raw[s]) == 6)
print(f"{len(sids)} scenes with all 6 clips rated ({len(rat)} ratings)")
R = np.array([[raw[s][c] for c in CAMS] for s in sids])                # scenes x cams, raw
cat = np.array([types[s] for s in sids])
M = np.array([motion[s] for s in sids])                                 # travel, |lateral|, |turn|
cats = sorted(BOARD, key=lambda k: BOARD[k])


def by_cat(scene_scores):
    return {k: float(scene_scores[cat == k].mean()) for k in cats}


def report(name, scene_scores):
    b = by_cat(scene_scores)
    err = np.array([b[k] - BOARD[k] for k in cats])
    print(f"{name:34s} all {scene_scores.mean():6.2f} (board {BOARD_ALL})  | " +
          "  ".join(f"{k[:6]} {b[k]:5.1f}" for k in cats) + f"  | mean abs err {np.abs(err).mean():.2f}, max {np.abs(err).max():.2f}")
    return np.abs(err).mean()


print("\nraw rating (0-100) by category, front / other cameras, and board score")
for k in cats:
    m = cat == k
    print(f"  {k:26s} n={m.sum():3d}  front {R[m, 0].mean():5.1f}  others {R[m, 1:].mean():5.1f}  weighted {(R[m] @ W).mean():5.1f}  board {BOARD[k]:.2f}")
print("  by camera: " + "  ".join(f"{c} {R[:, i].mean():.1f}" for i, c in enumerate(CAMS)))

print("\nboard:" + " " * 46 + "  ".join(f"{k[:6]} {BOARD[k]:5.1f}" for k in cats))
best = None
for C in np.arange(50, 80.01, 0.5):                                     # model A
    s = np.minimum(100, 100 * R / C) @ W
    e = np.abs(np.array([by_cat(s)[k] - BOARD[k] for k in cats])).mean()
    if best is None or e < best[0]:
        best = (e, C)
CA = best[1]
SA = np.minimum(100, 100 * R / CA) @ W
report(f"A  one scale C={CA:.1f}", SA)
report("A  old scale C=62.2", np.minimum(100, 100 * R / 62.2) @ W)
best = None
for Cf in np.arange(50, 80.01, 1.0):                                    # model B
    for Co in np.arange(50, 90.01, 1.0):
        s = np.minimum(100, 100 * R / np.array([Cf] + [Co] * 5)) @ W
        e = np.abs(np.array([by_cat(s)[k] - BOARD[k] for k in cats])).mean()
        if best is None or e < best[0]:
            best = (e, Cf, Co)
SB = np.minimum(100, 100 * R / np.array([best[1]] + [best[2]] * 5)) @ W
report(f"B  front C={best[1]:.0f}, others C={best[2]:.0f}", SB)
best = None
for T in (0.6, 1, 2, 3, 5, 8):                                          # model S
    for C in np.arange(50, 80.01, 0.5):
        s = np.where(M[:, 0] < T, 0.0, np.minimum(100, 100 * R / C) @ W)
        e = np.abs(np.array([by_cat(s)[k] - BOARD[k] for k in cats])).mean()
        if best is None or e < best[0]:
            best = (e, T, C)
SS = np.where(M[:, 0] < best[1], 0.0, np.minimum(100, 100 * R / best[2]) @ W)
report(f"S  static<{best[1]} m -> 0, C={best[2]:.1f}", SS)

print("\nraw weighted rating vs motion (Spearman rank correlation; negative = more motion, lower rating)")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


wr = R @ W
for i, name in enumerate(("travel", "sideways shift", "turn")):
    print(f"  {name:15s} all {spearman(M[:, i], wr):+.2f}   front {spearman(M[:, i], R[:, 0]):+.2f}   others {spearman(M[:, i], R[:, 1:].mean(1)):+.2f}")
for name, m in (("moves < 1 m", M[:, 0] < 1), ("travel > 100 m", M[:, 0] > 100), ("sideways > 3 m", M[:, 1] > 3),
                ("turn > 20 deg", M[:, 2] > 20), ("none of these", (M[:, 0] >= 1) & (M[:, 0] <= 100) & (M[:, 1] <= 3) & (M[:, 2] <= 20))):
    print(f"  {name:15s} n={m.sum():3d}  front {R[m, 0].mean():5.1f}  others {R[m, 1:].mean():5.1f}  weighted {wr[m].mean():5.1f}")

out = ROOT / "outputs/sub1_rating/scene_table.csv"
order = np.argsort(SA)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario_id", "category", "travel_m", "sideways_m", "turn_deg"] + [f"raw_{c}" for c in CAMS] +
               ["raw_weighted", f"est_A_C{CA:.1f}", "est_points_lost_A"])
    for i in order:
        w.writerow([sids[i], cat[i], f"{M[i, 0]:.1f}", f"{M[i, 1]:.1f}", f"{M[i, 2]:.0f}"] + [f"{x:.1f}" for x in R[i]] +
                   [f"{wr[i]:.1f}", f"{SA[i]:.1f}", f"{(100 - SA[i]) / len(sids):.3f}"])
print(f"\n{out}  (sorted, worst scene first)")
print("20 lowest scenes:")
for i in order[:20]:
    print(f"  {sids[i]} {cat[i][:14]:14s} travel {M[i, 0]:6.1f} m  side {M[i, 1]:5.1f}  turn {M[i, 2]:4.0f}  front {R[i, 0]:5.1f}  others {R[i, 1:].mean():5.1f}  est {SA[i]:5.1f}")
