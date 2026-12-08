"""Pack calibration submission #2 (3 Dec): front = best rated front per scene (outputs/front_best/best.csv: 5B seed 0/1 or
A14B, all gv3 CRF 18); five other cameras = wall-40 warp + gv3 (outputs/sub2/sides). trajectories.jsonl = sub1's file
(checked: equals the planner path the sides and the front camera paths were made from).
Writes outputs/sub2/videos.zip + trajectories.jsonl + manifest.csv. Usage: python pack_sub2.py
"""
import csv
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import plan  # noqa: E402
from video_io import check_mp4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/sub2"
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]
P = ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"

traj = {json.loads(l)["scenario_id"]: np.array(json.loads(l)["future_trajectory"])
        for l in open(ROOT / "outputs/sub1_warp/trajectories.jsonl")}
t = pq.read_table(P, columns=["scenario_id", "driving_instruction", "trajectory"]).to_pylist()
worst = 0.0
for r in t:
    fut = plan(np.array(r["trajectory"]["past"], dtype=float), r["driving_instruction"], firm=True)
    worst = max(worst, float(np.abs(np.round(fut, 3) - traj[r["scenario_id"]]).max()))
print(f"trajectory check: {len(t)} scenes, max |plan - sub1 jsonl| = {worst:.4f} m")
assert worst < 0.01, "planner path differs from trajectories.jsonl"

best = {r["sid"]: r for r in csv.DictReader(open(ROOT / "outputs/front_best/best.csv"))}
files = []
for sid in sorted(traj):
    files.append((ROOT / best[sid]["path"], f"{sid}/front.mp4"))
    files += [(OUT / "sides" / sid / f"{c}.mp4", f"{sid}/{c}.mp4") for c in SIDE]
missing = [str(p) for p, _ in files if not p.exists()]
print(f"{len(files)} videos, {len(missing)} missing", missing[:5])
assert not missing and len(files) == 2400
with ThreadPoolExecutor(12) as ex:
    bad = [(a, pr) for (p, a), (_, pr) in zip(files, ex.map(lambda f: check_mp4(f[0]), files)) if pr]
print("format check bad:", len(bad), bad[:3])
assert not bad
with zipfile.ZipFile(OUT / "videos.zip", "w", zipfile.ZIP_STORED) as z:
    for p, a in files:
        z.write(p.resolve(), a)
(OUT / "trajectories.jsonl").write_bytes((ROOT / "outputs/sub1_warp/trajectories.jsonl").read_bytes())
with open(OUT / "manifest.csv", "w") as f:
    f.write("sid,front_source,front_score,front_path\n")
    for sid in sorted(traj):
        b = best[sid]
        f.write(f"{sid},{b['source']},{b['score']},{b['path']}\n")
size = (OUT / "videos.zip").stat().st_size
h = hashlib.sha256(open(OUT / "videos.zip", "rb").read()).hexdigest()
print(f"videos.zip {size/2**30:.3f} GiB (limit 3 GiB), sha256 {h[:12]}…; trajectories.jsonl copied; manifest.csv written")
