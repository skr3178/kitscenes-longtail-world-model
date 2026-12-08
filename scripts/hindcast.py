"""Fit the proxy geometry: render the known t0 view from an older frame and the recorded motion, compare.

Usage: python hindcast.py OUTDIR parquet [parquet ...]
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allows `python -I`
from ego_mask import masks
from warp_render import CAMS, OUT_H, OUT_W, Corridor, Renderer, decode_sources, headings, to_uint8

NOW, THEN = 15, 20   # render the t0 frame (index 20) using only frames up to 1 s earlier (index 15)

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rows = [r for f in sys.argv[2:] for r in pq.read_table(f).to_pylist()]

scenes = []
for r in rows[:6]:
    past = np.array(r["trajectory"]["past"])
    moved = np.linalg.norm(past[THEN] - past[NOW])
    print(r["scenario_id"], f"moves {moved:.1f} m in the test second", flush=True)
    if moved > 2:
        scenes.append((r, past, headings(past), decode_sources(r, past_idx=(NOW, 10, 5, THEN))))


def score(ground, wall, save=False):
    rend = Renderer(masks=masks(), ground=ground, wall=wall)
    errs = {c: [] for c in CAMS}
    for r, past, yaw, src in scenes:
        corr = Corridor(past, wall, "cuda")
        use = {k: v for k, v in src.items() if k[1] != THEN}
        for cam in CAMS:
            pred = rend.render(cam, use, past, yaw, past[THEN], yaw[THEN], corr, now=NOW)
            true = torch.nn.functional.interpolate(src[(cam, THEN)].float(), size=(OUT_H, OUT_W), mode="area")[0]
            lower = slice(OUT_H // 3, int(OUT_H * 0.75))   # skip sky and own vehicle
            errs[cam].append(float((pred[:, lower] - true[:, lower]).abs().mean()))
            if save and cam in ("front", "rear", "front_left"):
                Image.fromarray(np.concatenate([to_uint8(pred), to_uint8(true)], 1)).save(
                    out / f"hind_{r['scenario_id']}_{cam}.jpg", quality=90)
    return {c: float(np.mean(v)) for c, v in errs.items()}


results = []
for ground in (1.8, 2.1, 2.4, 2.7):
    for wall in (12.0, 20.0, 30.0):
        e = score(ground, wall)
        results.append((float(np.mean(list(e.values()))), ground, wall))
        print(f"ground {ground} wall {wall}: mean abs err {results[-1][0]:.4f} ", {c: round(v, 3) for c, v in e.items()}, flush=True)
best = min(results)
print("BEST ground", best[1], "wall", best[2], "err", round(best[0], 4))
score(best[1], best[2], save=True)
