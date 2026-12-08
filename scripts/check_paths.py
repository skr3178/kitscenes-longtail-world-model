"""Regenerate the 400 test paths with the submitted planner (firm first step) and compare with a trajectories.jsonl.

CPU only, reads only the path columns of the test parquet. Default reference = lf020's submitted file in results/.
Usage: python scripts/check_paths.py [--test data/KITScenes-LongTail/data/test-00000-of-00001.parquet]
                                     [--ref results/sub1_warp/trajectories.jsonl]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import plan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--test", default=str(ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"))
ap.add_argument("--ref", default=str(ROOT / "results/sub1_warp/trajectories.jsonl"))
a = ap.parse_args()

ref = {}
for line in open(a.ref):
    r = json.loads(line)
    ref[r["scenario_id"]] = np.asarray(r["future_trajectory"], float)
t = pq.read_table(a.test, columns=["scenario_id", "driving_instruction", "trajectory"]).to_pylist()
worst = 0.0
for r in t:
    ours = np.round(plan(np.asarray(r["trajectory"]["past"], float), r["driving_instruction"], firm=True), 3)
    worst = max(worst, float(np.abs(ours - ref[r["scenario_id"]]).max()))
print(f"{len(t)} scenes, reference {len(ref)} paths; largest difference {worst:.4f} m")
