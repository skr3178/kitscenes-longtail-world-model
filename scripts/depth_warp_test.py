"""Depth warp (DA3 metric depth per source frame -> points -> splat; depth_render.DepthScene) on OUR sub1 path at full speed
(no motion limit, so the side cameras keep the true speed for EMC), all six cameras, CRF 18. Variants: --ss 1 and/or 2.
Same scenes/path as step2_min V1 (planner --firm). Writes <out>/ss<k>/videos/<sid>/<cam>.mp4 and <out>/run.json.

Usage: python depth_warp_test.py --ids outputs/step2_min/ids.txt --out outputs/recipe/depthwarp [--ss 1 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_render  # noqa: E402
from depth_render import DepthScene  # noqa: E402

_metric_depth = depth_render.metric_depth


def _chunked_metric_depth(images_uint8, process_res=504, chunk=6):
    """DA3 in groups of 6 (one time step, all cameras) so it fits next to the 15-18 GB Wan2.2 job."""
    out = []
    for i in range(0, len(images_uint8), chunk):
        out += _metric_depth(images_uint8[i:i + chunk], process_res)
        torch.cuda.empty_cache()
    return out


depth_render.metric_depth = _chunked_metric_depth
from ego_mask import masks  # noqa: E402
from make_submission import rows  # noqa: E402
from planner import plan  # noqa: E402
from video_io import check_mp4, write_mp4  # noqa: E402
from warp_render import CAMS, OUT_H, OUT_W, decode_sources, headings, to_uint8  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ss", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()
    only = {l.split()[0] for l in open(a.ids) if l.strip()}
    mk = masks(scale=1, grow=4)
    own_t = {c: torch.from_numpy(mk[c].astype(np.float32)).cuda()[None, None] for c in CAMS}
    log = {"crf": a.crf, "ss": a.ss, "clips": []}
    t_all = time.time()
    for r in rows([ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"]):
        sid = r["scenario_id"]
        if sid not in only:
            continue
        if all((a.out / f"ss{s}" / "videos" / sid / f"{c}.mp4").exists() for s in a.ss for c in CAMS):
            continue
        past = np.array(r["trajectory"]["past"], dtype=float)
        fut = plan(past, r["driving_instruction"], firm=True)
        path = np.vstack([past, fut])
        yaw = headings(path)
        yaw = yaw - yaw[len(past) - 1]
        t0 = time.time()
        src = decode_sources(r)
        scene = DepthScene(src, path, yaw, mk)
        t_depth = time.time() - t0
        stills = {c: F.interpolate(src[(c, 20)].float(), size=(OUT_H, OUT_W), mode="area")[0] for c in CAMS}
        n = len(past)
        for ss in a.ss:
            for cam in CAMS:
                frames, holes = [], []
                for k in range(len(fut)):
                    img, h = scene.render(cam, path[n + k], yaw[n + k], stills[cam], own_t[cam], ss=ss)
                    frames.append(to_uint8(img))
                    holes.append(h)
                dst = a.out / f"ss{ss}" / "videos" / sid / f"{cam}.mp4"
                tmp = dst.with_name(dst.stem + ".tmp.mp4")
                write_mp4(frames, tmp, crf=a.crf)
                tmp.rename(dst)
                _, probs = check_mp4(dst)
                log["clips"].append({"sid": sid, "ss": ss, "cam": cam, "hole_mean": round(float(np.mean(holes)), 4),
                                     "problems": probs})
        print(f"{sid}: depth {t_depth:.1f} s, total {time.time() - t_all:.0f} s, "
              f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        del scene
        torch.cuda.empty_cache()
        (a.out / "run.json").write_text(json.dumps(log, indent=1))
    print("DEPTH WARP DONE", flush=True)


if __name__ == "__main__":
    main()
