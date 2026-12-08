"""Pack the next package (4 Dec) from a per-clip choice file: outputs/sub3/choice.csv (sid,cam,variant,q,ratio,path), 2,400 rows.
Checks: planner path == trajectories.jsonl (sub1's file), every clip present and in the required format.
Writes outputs/sub3/videos.zip + trajectories.jsonl. Usage: python pack_sub3.py [--out outputs/sub3]"""
import argparse, csv, hashlib, json, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import plan  # noqa: E402
from video_io import check_mp4  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/sub3")
a = ap.parse_args()
OUT = ROOT / a.out
CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]
traj = {json.loads(l)["scenario_id"]: np.array(json.loads(l)["future_trajectory"])
        for l in open(ROOT / "outputs/sub1_warp/trajectories.jsonl")}
t = pq.read_table(ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet",
                  columns=["scenario_id", "driving_instruction", "trajectory"]).to_pylist()
worst = max(float(np.abs(np.round(plan(np.array(r["trajectory"]["past"], dtype=float), r["driving_instruction"], firm=True), 3)
                         - traj[r["scenario_id"]]).max()) for r in t)
print(f"trajectory check: {len(t)} scenes, max |plan - sub1 jsonl| = {worst:.4f} m")
assert worst < 0.01
ch = {(r["sid"], r["cam"]): r["path"] for r in csv.DictReader(open(OUT / "choice.csv"))}
files = [(ROOT / ch[(s, c)], f"{s}/{c}.mp4") for s in sorted(traj) for c in CAMS]
missing = [str(p) for p, _ in files if not p.exists()]
print(f"{len(files)} videos, {len(missing)} missing", missing[:5])
assert not missing and len(files) == 2400
with ThreadPoolExecutor(12) as ex:
    bad = [(n, pr[1]) for (p, n), pr in zip(files, ex.map(lambda f: check_mp4(f[0]), files)) if pr[1]]
print("format check bad:", len(bad), bad[:3])
assert not bad
with zipfile.ZipFile(OUT / "videos.zip", "w", zipfile.ZIP_STORED) as z:
    for p, n in files:
        z.write(p.resolve(), n)
(OUT / "trajectories.jsonl").write_bytes((ROOT / "outputs/sub1_warp/trajectories.jsonl").read_bytes())
size = (OUT / "videos.zip").stat().st_size
h = hashlib.sha256(open(OUT / "videos.zip", "rb").read()).hexdigest()
print(f"videos.zip {size/2**30:.3f} GiB (limit 3 GiB), sha256 {h[:12]}…")
assert size < 3 * 2**30
