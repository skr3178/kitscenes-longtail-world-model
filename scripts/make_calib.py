"""Calibration clips for the local rater: real past footage and held last frames, per camera.

For N test scenes per category: real.mp4 = the 21 real past frames (4 s at 5 fps), hold.mp4 = last frame x 25.
Usage: python make_calib.py OUTDIR test.parquet [--per-cat 3]
"""
import argparse
import collections
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_io import OUT_H, OUT_W, write_mp4

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")

ap = argparse.ArgumentParser()
ap.add_argument("outdir", type=Path)
ap.add_argument("parquet")
ap.add_argument("--per-cat", type=int, default=3)
args = ap.parse_args()

pf = pq.ParquetFile(args.parquet)
meta = pf.read(columns=["scenario_id", "scenario_type"]).to_pylist()
by_cat = collections.defaultdict(list)
for i, r in enumerate(meta):
    by_cat[r["scenario_type"]].append(i)
pick = set()
for cat, idx in sorted(by_cat.items()):
    step = max(1, len(idx) // args.per_cat)
    pick.update(idx[::step][: args.per_cat])
print(f"{len(pick)} scenes picked from {len(by_cat)} categories", flush=True)

lines = []
row = 0
for rg in range(pf.num_row_groups):
    n = pf.metadata.row_group(rg).num_rows
    want = [i for i in range(row, row + n) if i in pick]
    if want:
        t = pf.read_row_group(rg, columns=["scenario_id", "scenario_type"] + [f"frames_camera_{c}" for c in CAMS]).to_pylist()
        for i in want:
            r = t[i - row]
            sid = r["scenario_id"]
            for c in CAMS:
                frs = [np.asarray(Image.open(io.BytesIO(f["bytes"])).convert("RGB").resize((OUT_W, OUT_H), Image.LANCZOS))
                       for f in r[f"frames_camera_{c}"]]
                write_mp4(frs, args.outdir / "real" / sid / f"{c}.mp4", crf=18)
                write_mp4([frs[-1]] * 25, args.outdir / "hold" / sid / f"{c}.mp4", crf=18)
            lines.append(f"{sid}\t{r['scenario_type']}")
            print(sid, r["scenario_type"], flush=True)
    row += n
(args.outdir / "scenes.tsv").write_text("\n".join(lines) + "\n")
print("CALIB CLIPS DONE", flush=True)
