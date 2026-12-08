"""Reference clips for every test scene: real past footage (21 frames) and held last frame (25 frames), all 6 cameras.

Same recipe as make_calib.py (full decode, LANCZOS to 876x568, CRF 18). Parallel over parquet row groups.
Writes <out>/real/<sid>/<cam>.mp4 and <out>/hold/<sid>/<cam>.mp4; skips clips that exist.
Usage: python make_ref400.py OUT test.parquet [--procs 8]
"""
import argparse
import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_io import OUT_H, OUT_W, write_mp4

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")


def one_group(job):
    parquet, rg, out = job
    t0 = time.time()
    pf = pq.ParquetFile(parquet)
    done = 0
    for c in CAMS:                                   # one camera column at a time keeps RAM low
        t = pf.read_row_group(rg, columns=["scenario_id", f"frames_camera_{c}"]).to_pylist()
        for r in t:
            sid = r["scenario_id"]
            a, b = out / "real" / sid / f"{c}.mp4", out / "hold" / sid / f"{c}.mp4"
            if a.exists() and b.exists():
                continue
            frs = [np.asarray(Image.open(io.BytesIO(f["bytes"])).convert("RGB").resize((OUT_W, OUT_H), Image.LANCZOS))
                   for f in r[f"frames_camera_{c}"]]
            write_mp4(frs, a, crf=18)
            write_mp4([frs[-1]] * 25, b, crf=18)
            done += 1
        del t
    return rg, done, round(time.time() - t0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("parquet")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    n = pq.ParquetFile(a.parquet).metadata.num_row_groups
    t0 = time.time()
    with Pool(a.procs) as pool:
        for rg, done, dt in pool.imap_unordered(one_group, [(a.parquet, g, a.out) for g in range(n)]):
            print(f"row group {rg}: {done} scene-cameras in {dt} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    print("REF400 CLIPS DONE", flush=True)
