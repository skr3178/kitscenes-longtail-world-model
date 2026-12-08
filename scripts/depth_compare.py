"""Render variants on a few scenes for side-by-side comparison (and later local rating).

Usage: python depth_compare.py OUTDIR parquet [parquet ...]
Writes OUTDIR/<variant>/videos/<sid>/<cam>.mp4 and OUTDIR/sheet_<sid>.jpg
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_render import DepthScene, limited
from ego_mask import masks
from planner import plan
from video_io import write_mp4
from warp_render import CAMS, OUT_H, OUT_W, decode_sources, headings, to_uint8

VARIANTS = {"depth_full": None, "depth_D25": 25.0, "depth_D10": 10.0, "hold": "hold"}
SHEET_CAMS = ("front", "front_left", "rear")

out = Path(sys.argv[1])
cols = ["scenario_id", "driving_instruction", "trajectory.past"] + [f"frames_camera_{c}" for c in CAMS]
rows = [r for f in sys.argv[2:] for b in pq.ParquetFile(f).iter_batches(batch_size=1, columns=cols) for r in b.to_pylist()]
mk = masks(scale=1, grow=4)
own_t = {c: torch.from_numpy(mk[c].astype(np.float32)).cuda()[None, None] for c in CAMS}

for r in rows:
    sid = r["scenario_id"]
    past = np.array(r["trajectory"]["past"], dtype=float)
    fut = plan(past, r["driving_instruction"])
    path = np.vstack([past, fut])
    yaw = headings(path)
    yaw = yaw - yaw[len(past) - 1]
    t0 = time.time()
    src = decode_sources(r)
    scene = DepthScene(src, path, yaw, mk)
    t_depth = time.time() - t0
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[len(past) - 1:], axis=0), axis=1))]
    yaw_f = yaw[len(past) - 1:]
    stills = {c: F.interpolate(src[(c, 20)].float(), size=(OUT_H, OUT_W), mode="area")[0] for c in CAMS}
    sheet_rows = []
    for name, D in VARIANTS.items():
        t1, holes = time.time(), []
        for cam in CAMS:
            if D == "hold":
                frames = [to_uint8(stills[cam])] * len(fut)
            else:
                xy, s = limited(path, len(past), D)
                yw = np.interp(s, seg, yaw_f)
                frames = []
                for k in range(len(fut)):
                    img, h = scene.render(cam, xy[k], yw[k], stills[cam], own_t[cam])
                    frames.append(to_uint8(img))
                    holes.append(h)
            write_mp4(frames, out / name / "videos" / sid / f"{cam}.mp4", crf=23)
            if cam in SHEET_CAMS:
                strip = np.concatenate([frames[0], frames[12], frames[24]], 1)
                im = Image.fromarray(strip)
                ImageDraw.Draw(im).text((8, 8), f"{name} {cam}", fill=(255, 0, 0))
                sheet_rows.append(np.asarray(im))
        print(f"{sid} {name}: {time.time() - t1:.1f} s for 6 cameras, mean hole fraction "
              f"{np.mean(holes) if holes else 0:.3f}", flush=True)
    print(f"{sid}: depth + points {t_depth:.1f} s, moves {seg[-1]:.0f} m in 5 s", flush=True)
    Image.fromarray(np.concatenate(sheet_rows, 0)).save(out / f"sheet_{sid}.jpg", quality=88)
