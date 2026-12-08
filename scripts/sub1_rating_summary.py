"""Summarise local Q-Align ratings of submission #1 (outputs/sub1_warp/videos) against the board.

Board model (fitted 28 Nov): per video min(100, 100 * raw / C), C = 62.2, raw = 100 (q - 1) / 4;
scene = 0.5 front + 0.1 each other camera; category = mean of scenes; PQ = mean of all 400 scenes.
Usage: python sub1_rating_summary.py RATINGS.json OUT_DIR
Writes OUT_DIR/SUMMARY.md (tables) and OUT_DIR/below_cap.csv (every clip under the cap, worst first).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
C = 62.2
W = {"front": 0.5, "front_left": 0.1, "front_right": 0.1, "rear": 0.1, "rear_left": 0.1, "rear_right": 0.1}
BOARD = {"0 specifically selected": 99.38, "1 heavy rain": 88.10, "2 construction zone": 89.50,
         "3 overtake or lane change": 90.67, "4 intersection": 90.21, "5 nighttime": 98.53,
         "6 snow & wintry mix": 94.94}
BOARD_PQ = 92.35

ratings, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
types = {r["scenario_id"]: r["scenario_type"] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet",
    columns=["scenario_id", "scenario_type"]).to_pylist()}

clips = {}  # (sid, cam) -> raw
for p, v in ratings.items():
    pp = Path(p)
    if "replaced_" in p or pp.parent.parent.name != "videos":
        continue
    clips[(pp.parent.name, pp.stem)] = v["norm"]
missing = [(s, c) for s in types for c in W if (s, c) not in clips]

scene = {}
for s in types:
    if all((s, c) in clips for c in W):
        scene[s] = sum(W[c] * min(100.0, 100 * clips[(s, c)] / C) for c in W)

bycat = defaultdict(list)
for s, v in scene.items():
    bycat[types[s]].append(v)
pq_est = sum(scene.values()) / max(1, len(scene))

below = sorted(((r, s, c, types[s]) for (s, c), r in clips.items() if r < C), key=lambda x: x[0])
below_by = defaultdict(lambda: defaultdict(int))
for r, s, c, t in below:
    below_by[t][c] += 1

out.mkdir(parents=True, exist_ok=True)
with open(out / "below_cap.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["raw", "gap_to_cap", "scenario_id", "camera", "category"])
    for r, s, c, t in below:
        w.writerow([f"{r:.2f}", f"{C - r:.2f}", s, c, t])

L = [f"# Submission #1, local ratings vs board", "",
     f"Clips rated: {len(clips)} of 2400; scenes complete: {len(scene)} of 400; missing clips: {len(missing)}", "",
     f"Estimated PQ (cap C = {C}): **{pq_est:.2f}**, board {BOARD_PQ}", "",
     "| Category | Scenes | Local est. | Board | Diff |", "|---|---:|---:|---:|---:|"]
for t in sorted(BOARD):
    v = bycat.get(t, [])
    m = sum(v) / len(v) if v else float("nan")
    L.append(f"| {t} | {len(v)} | {m:.2f} | {BOARD[t]:.2f} | {m - BOARD[t]:+.2f} |")
L += ["", f"Clips below the cap: {len(below)} of {len(clips)}", "",
      "| Category | " + " | ".join(W) + " | Total |", "|---|" + "---:|" * (len(W) + 1)]
for t in sorted(BOARD):
    row = [below_by[t][c] for c in W]
    L.append(f"| {t} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
tot = [sum(below_by[t][c] for t in BOARD) for c in W]
L.append("| all | " + " | ".join(map(str, tot)) + f" | {sum(tot)} |")
# points lost per camera (share of the 100 - PQ gap)
lost = defaultdict(float)
for (s, c), r in clips.items():
    if s in scene:
        lost[c] += W[c] * (100 - min(100.0, 100 * r / C)) / len(scene)
L += ["", "PQ points lost per camera: " + ", ".join(f"{c} {lost[c]:.2f}" for c in W),
      f"(sum {sum(lost.values()):.2f} = 100 - estimate)"]
(out / "SUMMARY.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
